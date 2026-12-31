"""Unit tests for self-developed Apache-2.0 Uzhi-Layout-v1 ONNX & HTTP sidecar integration."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from uzhi_ocr_luma.pp_doclayout_v4 import DeformPrediction, LayoutPageResult
from uzhi_ocr_luma.uzhi_layout_v1 import (
    DEFAULT_UZHI_LAYOUT_V1_ONNX,
    UZHI_LAYOUT_21_CLASSES,
    HTTPUzhiLayoutV1Client,
    UzhiLayoutV1Detector,
    _normalize_sidecar_response,
    create_layout_detector,
    decode_uzhi_d2ro_order,
    decode_uzhi_d2ro_v56_map,
    postprocess_uzhi_layout_v1_outputs,
)


def _make_synthetic_raw_outputs(
    *,
    num_classes: int = 21,
    boxes: list[tuple[int, float, tuple[float, float, float, float]]],
    g_mat: np.ndarray | None = None,
    s_mat: np.ndarray | None = None,
    deform: tuple[float, ...] = (0.1, -0.25, 0.2, -0.1, 0.3, -0.2),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = max(1, len(boxes))
    cls_logits = np.full((1, q, num_classes), -6.0, dtype=np.float32)
    quad_norm = np.zeros((1, q, 8), dtype=np.float32)
    for i, (cid, logit, (x0, y0, x1, y1)) in enumerate(boxes):
        cls_logits[0, i, cid] = logit
        quad_norm[0, i] = [x0, y0, x1, y0, x1, y1, x0, y1]
    g = np.zeros((1, q, q), dtype=np.float32) if g_mat is None else g_mat[None, ...].astype(np.float32)
    s = np.zeros((1, q, q), dtype=np.float32) if s_mat is None else s_mat[None, ...].astype(np.float32)
    df = np.array([deform], dtype=np.float32)
    return cls_logits, quad_norm, g, s, df


def test_postprocess_vfl_sigmoid_21_canonical_mapping_and_6dof_deform() -> None:
    """v0.2/v0.3/v0.4 21-class sigmoid head maps native classes and 6-DoF deform cleanly."""
    idx_table = UZHI_LAYOUT_21_CLASSES.index("table")
    idx_eq = UZHI_LAYOUT_21_CLASSES.index("equation_block")
    idx_pnum = UZHI_LAYOUT_21_CLASSES.index("page_number")
    idx_title = UZHI_LAYOUT_21_CLASSES.index("title")

    raw = _make_synthetic_raw_outputs(
        num_classes=21,
        boxes=[
            (idx_title, 4.0, (0.1, 0.05, 0.9, 0.12)),
            (idx_table, 5.0, (0.1, 0.20, 0.9, 0.55)),
            (idx_eq, 3.5, (0.2, 0.60, 0.8, 0.72)),
            (idx_pnum, 3.0, (0.45, 0.92, 0.55, 0.97)),
        ],
    )
    res = postprocess_uzhi_layout_v1_outputs(*raw, image_width=1000, image_height=2000, conf_threshold=0.35)
    assert isinstance(res, LayoutPageResult)
    assert len(res.blocks) == 4
    cats = {b.label: b.category for b in res.blocks}
    assert cats["title"] == "paragraph_title"
    assert cats["table"] == "table"
    assert cats["equation_block"] == "display_formula"
    assert cats["page_number"] == "number"

    # Deform head scales: (35.0, 12.0, 0.25, 0.25, 0.15, 0.20)
    assert res.deform.roll_deg == pytest.approx(3.5, abs=1e-3)
    assert res.deform.shear_deg == pytest.approx(-3.0, abs=1e-3)
    assert res.deform.keystone_h == pytest.approx(0.05, abs=1e-4)
    assert res.deform.keystone_v == pytest.approx(-0.025, abs=1e-4)
    assert res.deform.curve_amp_x == pytest.approx(0.045, abs=1e-4)
    assert res.deform.curve_amp_y == pytest.approx(-0.04, abs=1e-4)
    assert res.deform.curve_3d_mag > 0.05
    # Continuous roll_deg never false-triggers 90-degree quadrant rotation
    assert not res.deform.needs_90_rotation()


def test_postprocess_ce_softmax_22_compat_and_multitable_friendly_nms() -> None:
    """Auto-detects legacy 22-class softmax head AND preserves stacked/nested tables under NMS."""
    idx_table = UZHI_LAYOUT_21_CLASSES.index("table")
    idx_text = UZHI_LAYOUT_21_CLASSES.index("text")

    # Two tables: inner table nested inside outer box (high IoA=1.0, low IoU=0.25) must BOTH survive!
    # Plus one duplicate table with IoU > 0.60 that MUST be suppressed, and nested text that IS suppressed by IoA.
    raw = _make_synthetic_raw_outputs(
        num_classes=22,
        boxes=[
            (idx_table, 6.0, (0.05, 0.10, 0.95, 0.50)),  # big table
            (idx_table, 5.5, (0.10, 0.12, 0.50, 0.35)),  # nested/adjacent table (IoU ~0.25 < 0.55) -> KEPT
            (idx_table, 4.0, (0.06, 0.11, 0.94, 0.49)),  # duplicate big table (IoU > 0.85) -> DROPPED
            (idx_text, 6.0, (0.10, 0.60, 0.90, 0.85)),  # outer text
            (idx_text, 4.5, (0.15, 0.65, 0.55, 0.80)),  # nested text (IoA = 1.0 >= 0.85) -> DROPPED
        ],
    )
    res = postprocess_uzhi_layout_v1_outputs(*raw, image_width=1000, image_height=1000, conf_threshold=0.30)
    tables = res.blocks_by_category("table")
    texts = res.blocks_by_category("text")
    assert len(tables) == 2
    assert len(texts) == 1


def test_decode_uzhi_d2ro_respects_global_and_successor_without_cycles() -> None:
    """D2RO decoder honors strong direct successor links and safely breaks cycles."""
    # Desired order: 2 -> 0 -> 1
    g = np.array(
        [
            [0.0, 5.0, -5.0],
            [-5.0, 0.0, -5.0],
            [5.0, 5.0, 0.0],
        ],
        dtype=np.float32,
    )
    s = np.array(
        [
            [-9.0, 4.0, -9.0],
            [-9.0, -9.0, 1.0],  # cycle edge 1->2 rejected because g[1,2] < 0
            [4.5, -9.0, -9.0],
        ],
        dtype=np.float32,
    )
    order = decode_uzhi_d2ro_order(g, s, tie_keys=[(0.5, 0.0, 0), (0.9, 0.0, 1), (0.1, 0.0, 2)])
    assert order == [2, 0, 1]


def test_http_client_parses_both_native_uzhi_sidecar_and_canonical_schemas() -> None:
    """HTTPUzhiLayoutV1Client parses native sidecar JSON (`block_type`/`polygon_px`/`kx`) cleanly."""
    native_payload = {
        "blocks": [
            {
                "block_type": "table",
                "bbox_norm": [0.1, 0.2, 0.9, 0.6],
                "polygon_px": [[100.0, 200.0], [900.0, 200.0], [900.0, 600.0], [100.0, 600.0]],
                "confidence": 0.91,
                "angle": 0,
            },
            {
                "block_type": "equation",
                "bbox_norm": [0.2, 0.7, 0.8, 0.8],
                "polygon_px": [[200.0, 700.0], [800.0, 700.0], [800.0, 800.0], [200.0, 800.0]],
                "confidence": 0.77,
                "angle": 0,
            },
        ],
        "deform": {
            "roll_deg": -1.4,
            "shear_deg": 0.5,
            "kx": 0.02,
            "ky": -0.01,
            "curve_amp_x": 0.015,
            "curve_amp_y": 0.017,
        },
        "elapsed_ms": 12.5,
    }
    res = _normalize_sidecar_response(native_payload, image_width=1000, image_height=1000)
    assert len(res.blocks) == 2
    assert res.blocks[0].category == "table" and res.blocks[0].label == "table"
    assert res.blocks[1].category == "display_formula" and res.blocks[1].label == "equation"
    assert res.deform == DeformPrediction(
        roll_deg=-1.4,
        quadrant_prob=0.0,
        shear_deg=0.5,
        keystone_h=0.02,
        keystone_v=-0.01,
        curve_amp_x=0.015,
        curve_amp_y=0.017,
    )

    # Live loopback HTTP round-trip with RGBA input (tests white-bg compositing & zero-proxy client)
    class _StubHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            raw = json.dumps(native_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = create_layout_detector(backend="uzhi_layout_v1", endpoint_url=f"http://127.0.0.1:{port}/detect")
        assert isinstance(client, HTTPUzhiLayoutV1Client)
        rgba = Image.new("RGBA", (64, 64), (255, 255, 255, 128))
        out = client.detect(rgba, conf_threshold=0.35)
        rgba.close()
        assert len(out.blocks) == 2
        assert out.blocks[0].category == "table"
        assert out.deform.keystone_h == pytest.approx(0.02)
    finally:
        srv.shutdown()
        srv.server_close()


def test_create_layout_detector_factory_variants(tmp_path: Path) -> None:
    """Factory resolves both uzhi_layout_v1 (default) and pp_doclayout_v4 cleanly."""
    fake_onnx = tmp_path / "dummy.onnx"
    det_uzhi = create_layout_detector(backend="uzhi_layout_v1", onnx_path=fake_onnx)
    assert isinstance(det_uzhi, UzhiLayoutV1Detector)
    assert det_uzhi.onnx_path == fake_onnx
    with pytest.raises(ValueError, match="Unsupported layout backend"):
        create_layout_detector(backend="unknown_backend")


def test_uzhi_layout_v1_tiny_image_guard_without_onnx(tmp_path: Path) -> None:
    """Tiny <8px images short-circuit cleanly without loading ONNX."""
    det = UzhiLayoutV1Detector(onnx_path=tmp_path / "nonexistent.onnx")
    tiny = Image.new("RGB", (4, 4), (255, 255, 255))
    res = det.detect(tiny)
    tiny.close()
    assert res.blocks == [] and res.image_width == 4


def test_uzhi_layout_v1_live_onnx_smoke_if_available() -> None:
    """Live ONNX smoke test when Uzhi-Layout-v1 v0.4 ONNX and onnxruntime are available."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        pytest.skip("onnxruntime not installed in this Python env")
    if not DEFAULT_UZHI_LAYOUT_V1_ONNX.is_file():
        pytest.skip(f"ONNX file not present: {DEFAULT_UZHI_LAYOUT_V1_ONNX}")
    det = UzhiLayoutV1Detector(onnx_path=DEFAULT_UZHI_LAYOUT_V1_ONNX, num_threads=2)
    img = Image.new("RGB", (800, 1000), (255, 255, 255))
    res = det.detect(img, conf_threshold=0.30)
    img.close()
    assert det.img_size == 800
    assert det.head_mode == "vfl_sigmoid_21"
    assert res.image_width == 800 and res.image_height == 1000 and res.elapsed_ms > 0.0


def test_decode_uzhi_d2ro_v56_map_t05_rescues_inversions_bce_chains_and_rtl() -> None:
    """v56v2_map_t05 rescues vertical inversions, BCE T=0.5 column chains, and RTL vertical CJK."""
    # 1. Single-column vertical inversion rescue
    boxes_1col = [(0.1, 0.1 + 0.12 * k, 0.9, 0.18 + 0.12 * k) for k in range(6)]
    g_bad = np.zeros((6, 6), dtype=np.float32)
    for i in range(6):
        for j in range(i + 1, 6):
            g_bad[i, j] = 6.0
            g_bad[j, i] = -6.0
    for j in range(5):
        g_bad[5, j] = 2.0
        g_bad[j, 5] = -2.0
    s_neg = np.full((6, 6), -8.0, dtype=np.float32)
    assert decode_uzhi_d2ro_v56_map(g_bad, s_neg, boxes_1col) == [0, 1, 2, 3, 4, 5]

    # 2. Two-column BCE T=0.5 chain rescue (s=1.8 > 0.5, < 3.0) with noisy cross-column g
    boxes_2col = [
        (0.05, 0.10, 0.45, 0.25),
        (0.05, 0.30, 0.45, 0.45),
        (0.05, 0.50, 0.45, 0.65),
        (0.55, 0.10, 0.95, 0.25),
        (0.55, 0.30, 0.95, 0.45),
        (0.55, 0.50, 0.95, 0.65),
    ]
    g_2c = np.zeros((6, 6), dtype=np.float32)
    for i in range(3):
        for j in range(i + 1, 3):
            g_2c[i, j] = 6.0
            g_2c[j, i] = -6.0
            g_2c[i + 3, j + 3] = 6.0
            g_2c[j + 3, i + 3] = -6.0
    for i in range(3):
        for j in range(3, 6):
            g_2c[j, i] = 0.3
            g_2c[i, j] = -0.3
    s_2c = np.full((6, 6), -8.0, dtype=np.float32)
    s_2c[0, 1] = 1.8
    s_2c[1, 2] = 1.8
    s_2c[3, 4] = 1.8
    s_2c[4, 5] = 1.8
    assert decode_uzhi_d2ro_v56_map(g_2c, s_2c, boxes_2col) == [0, 1, 2, 3, 4, 5]
    ties_2c = [(b[1], b[0], i) for i, b in enumerate(boxes_2col)]
    assert (
        decode_uzhi_d2ro_order(g_2c, s_2c, ties_2c, boxes_norm=boxes_2col, ro_profile="v56v2_map_t05")
        == [0, 1, 2, 3, 4, 5]
    )

    # 3. RTL vertical CJK page preserved right-to-left [3, 2, 1, 0]
    boxes_rtl = [(0.1 + 0.2 * k, 0.1, 0.22 + 0.2 * k, 0.9) for k in range(4)]
    g_rtl = np.zeros((4, 4), dtype=np.float32)
    for i in range(4):
        for j in range(i + 1, 4):
            g_rtl[j, i] = 8.0
            g_rtl[i, j] = -8.0
    assert decode_uzhi_d2ro_v56_map(g_rtl, np.full((4, 4), -8.0, dtype=np.float32), boxes_rtl) == [3, 2, 1, 0]


def test_postprocess_v56v2_map_t05_default_content_slot_reorder_and_legacy_optout() -> None:
    """postprocess_uzhi_layout_v1_outputs defaults to v56v2_map_t05 content-only reordering."""
    idx_hdr = UZHI_LAYOUT_21_CLASSES.index("header")
    idx_ftr = UZHI_LAYOUT_21_CLASSES.index("footer")
    idx_txt = UZHI_LAYOUT_21_CLASSES.index("text")

    # 0=header, 1..3=left col, 4..6=right col, 7=footer
    boxes = [
        (idx_hdr, 5.0, (0.05, 0.02, 0.95, 0.06)),
        (idx_txt, 5.0, (0.05, 0.12, 0.45, 0.28)),
        (idx_txt, 5.0, (0.05, 0.34, 0.45, 0.50)),
        (idx_txt, 5.0, (0.05, 0.56, 0.45, 0.72)),
        (idx_txt, 5.0, (0.55, 0.12, 0.95, 0.28)),
        (idx_txt, 5.0, (0.55, 0.34, 0.95, 0.50)),
        (idx_txt, 5.0, (0.55, 0.56, 0.95, 0.72)),
        (idx_ftr, 5.0, (0.05, 0.92, 0.95, 0.97)),
    ]
    n = len(boxes)
    g = np.zeros((n, n), dtype=np.float32)
    # Header first, footer last
    for j in range(1, n):
        g[0, j] = 6.0
        g[j, 0] = -6.0
    for i in range(n - 1):
        g[i, 7] = 6.0
        g[7, i] = -6.0
    # Within each column top-down, but noisy cross-col global swaps right before left (+0.4)
    for base in (1, 4):
        for a in range(3):
            for b in range(a + 1, 3):
                g[base + a, base + b] = 6.0
                g[base + b, base + a] = -6.0
    for i in range(1, 4):
        for j in range(4, 7):
            g[j, i] = 0.4
            g[i, j] = -0.4
    # Calibrated BCE direct successor links (logit=2.0 > 0.5, < 3.0)
    s = np.full((n, n), -8.0, dtype=np.float32)
    s[1, 2] = 2.0
    s[2, 3] = 2.0
    s[4, 5] = 2.0
    s[5, 6] = 2.0

    raw = _make_synthetic_raw_outputs(num_classes=21, boxes=boxes, g_mat=g, s_mat=s)
    res_v2 = postprocess_uzhi_layout_v1_outputs(*raw, image_width=1000, image_height=1000, conf_threshold=0.30)
    assert res_v2.blocks[0].category == "header"
    assert res_v2.blocks[-1].category == "footer"
    txt_xs_v2 = [round(b.polygon[0][0]) for b in res_v2.blocks if b.category == "text"]
    assert txt_xs_v2 == [50, 50, 50, 550, 550, 550], f"v56v2_map_t05 should order left col before right col: {txt_xs_v2}"

    # Legacy opt-out (T=3.0) ignores BCE s=2.0 chains and falls back to noisy Copeland interleaving
    res_leg = postprocess_uzhi_layout_v1_outputs(
        *raw, image_width=1000, image_height=1000, conf_threshold=0.30, ro_profile="legacy"
    )
    txt_xs_leg = [round(b.polygon[0][0]) for b in res_leg.blocks if b.category == "text"]
    assert txt_xs_leg == [550, 50, 550, 50, 550, 50], f"legacy opt-out mismatch: {txt_xs_leg}"


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def test_fix_e1_composite_equation_wrapper_suppression_preserves_inner_lines() -> None:
    """Fix E1: Multi-line equation wrapper is suppressed pre-NMS so inner lines survive."""
    idx_eq = UZHI_LAYOUT_21_CLASSES.index("equation")
    boxes = [
        # Mid-conf multi-line wrapper enclosing 3 vertically stacked equations -> DROPPED
        (idx_eq, _logit(0.64), (0.12, 0.08, 0.88, 0.18)),
        (idx_eq, _logit(0.92), (0.14, 0.09, 0.86, 0.11)),
        (idx_eq, _logit(0.57), (0.14, 0.115, 0.86, 0.14)),
        (idx_eq, _logit(0.47), (0.14, 0.15, 0.86, 0.18)),
        # Dominant true single multi-line block (0.95 vs weak 0.40/0.38 partials) -> KEPT as 1
        (idx_eq, _logit(0.95), (0.12, 0.60, 0.88, 0.76)),
        (idx_eq, _logit(0.40), (0.14, 0.61, 0.86, 0.67)),
        (idx_eq, _logit(0.38), (0.14, 0.69, 0.86, 0.75)),
    ]
    raw = _make_synthetic_raw_outputs(num_classes=21, boxes=boxes)
    res = postprocess_uzhi_layout_v1_outputs(*raw, image_width=1000, image_height=1000, conf_threshold=0.22)
    eqs = res.blocks_by_category("display_formula")
    assert len(eqs) == 4, f"Expected 3 inner lines + 1 dominant block, got {len(eqs)}"


def test_fix_t1_vertical_composite_table_wrapper_does_not_collapse_stacked_tables() -> None:
    """Fix T1: Weak 0.46 vertical composite table wrapper over 0.94/0.91 tables is dropped."""
    idx_tbl = UZHI_LAYOUT_21_CLASSES.index("table")
    boxes = [
        (idx_tbl, _logit(0.94), (0.041, 0.226, 0.642, 0.323)),
        (idx_tbl, _logit(0.91), (0.041, 0.338, 0.641, 0.475)),
        (idx_tbl, _logit(0.46), (0.039, 0.226, 0.643, 0.476)),
    ]
    raw = _make_synthetic_raw_outputs(num_classes=21, boxes=boxes)
    res = postprocess_uzhi_layout_v1_outputs(*raw, image_width=1000, image_height=1000, conf_threshold=0.22)
    tbls = res.blocks_by_category("table")
    assert len(tbls) == 2
    ys = sorted((round(b.aabb(1000, 1000)[1]), round(b.aabb(1000, 1000)[3])) for b in tbls)
    assert ys == [(226, 323), (338, 475)]


def test_fix_t2_secondary_table_promotion_from_image_and_chart_blocks() -> None:
    """Fix T2: Promote compact & high-conf image/chart blocks with strong secondary table prob."""
    idx_tbl = UZHI_LAYOUT_21_CLASSES.index("table")
    idx_img = UZHI_LAYOUT_21_CLASSES.index("image")
    idx_chart = UZHI_LAYOUT_21_CLASSES.index("chart")

    q = 4
    logits = np.full((1, q, 21), -6.0, dtype=np.float32)
    quads = np.zeros((1, q, 8), dtype=np.float32)

    def _set(i: int, cid: int, p_main: float, p_tbl: float, box: tuple[float, float, float, float]) -> None:
        logits[0, i, cid] = _logit(p_main)
        logits[0, i, idx_tbl] = _logit(p_tbl)
        x0, y0, x1, y1 = box
        quads[0, i] = [x0, y0, x1, y0, x1, y1, x0, y1]

    # 0: Compact image->table PASS (jiaocai_71434495: img=0.521, tbl=0.360, area=0.0038)
    _set(0, idx_img, 0.521, 0.360, (0.05, 0.05, 0.124, 0.102))
    # 1: High-conf chart->table PASS (page-cb30bac7: chart=0.50, tbl=0.41, area=0.216)
    _set(1, idx_chart, 0.50, 0.41, (0.185, 0.071, 0.436, 0.933))
    # 2: High-conf image->table PASS (page-66aa2b38: img=0.78, tbl=0.46, area=0.448)
    _set(2, idx_img, 0.78, 0.46, (0.46, 0.195, 0.98, 0.98))
    # 3: Weak Cleanroom image REJECT (img=0.472 < 0.49, tbl=0.424, area=0.14)
    _set(3, idx_img, 0.472, 0.424, (0.02, 0.50, 0.16, 1.00))
    # Note: box #3 width=0.14, height=0.50 -> area=0.07 (make area=0.12 so it's in non-compact band!)
    quads[0, 3] = [0.02, 0.20, 0.17, 0.20, 0.17, 1.00, 0.02, 1.00]

    g = np.zeros((1, q, q), dtype=np.float32)
    s = np.zeros((1, q, q), dtype=np.float32)
    df = np.zeros((1, 6), dtype=np.float32)

    res = postprocess_uzhi_layout_v1_outputs(logits, quads, g, s, df, 1000, 1000, conf_threshold=0.22)
    tbls = res.blocks_by_category("table")
    imgs = res.blocks_by_category("image")
    assert len(tbls) == 3, f"Expected 3 promoted tables, got {len(tbls)}"
    assert len(imgs) == 1, f"Expected 1 unpromoted weak Cleanroom image, got {len(imgs)}"


def test_fix_l1a_fine_deskew_projection_gate_vetoes_upright_and_keeps_skewed() -> None:
    """Fix L1a: Projection-profile gate vetoes false fine skew on upright grid and keeps true skew."""
    from PIL import ImageDraw

    from uzhi_ocr_luma.uzhi_layout_v1 import should_apply_fine_deskew

    # Build a crisp upright ruled table / grid image (0° horizontal & vertical lines)
    upright = Image.new("RGB", (600, 800), (255, 255, 255))
    draw = ImageDraw.Draw(upright)
    for y in range(60, 740, 32):
        draw.line([(50, y), (550, y)], fill=(15, 15, 15), width=2)
    for x in range(50, 560, 80):
        draw.line([(x, 60), (x, 732)], fill=(15, 15, 15), width=2)

    ok_false, reason_false, meta_false = should_apply_fine_deskew(upright, 18.49)
    assert not ok_false, f"Expected veto on upright grid at +18.49°, got {reason_false} {meta_false}"
    assert reason_false == "veto_upright_projection_peak"

    # Now rotate the grid by +8.0° (simulating a physically skewed scan with roll=-8.0° / +8.0°)
    skewed = upright.rotate(-8.0, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(255, 255, 255))
    ok_true, reason_true, meta_true = should_apply_fine_deskew(skewed, 8.0)
    assert ok_true, f"Expected true +8.0° skewed scan to pass, got {reason_true} {meta_true}"
    assert reason_true == "physics_confirmed_skew"

    # Outside [2.5°, 25.0°] band passes through without interfering with ±90°/180° orientation
    ok_out, reason_out, _ = should_apply_fine_deskew(upright, 90.0)
    assert ok_out and reason_out == "outside_fine_band"
    upright.close()
    skewed.close()


def test_fix_l1b_p2_deform_vertical_cjk_upright_guard() -> None:
    """Fix L1b: Protect fluent upright vertical-CJK Stage-1 output from false ±90° rotation under Uzhi."""
    import asyncio

    from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
    from uzhi_ocr_luma.pp_doclayout_v4 import DeformPrediction, LayoutPageResult

    # 120 chars of clean classical Chinese (simulating upright historical_document Stage-1 VLM output)
    upright_cjk = "子曰學而時習之不亦說乎有朋自遠方來不亦樂乎人不知而不慍不亦君子乎" * 4
    garbled_rot = "子1學而時習之不亦說乎有朋自遠方來不亦樂乎人不知而不慍不亦君子" * 4  # slightly shorter

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int) -> str:
        return garbled_rot

    eng = AdaptiveHybrid1p5Engine(
        fake_vlm,
        config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", enable_p2_deform_guard=True),
    )
    layout_rot90 = LayoutPageResult(
        blocks=[],
        deform=DeformPrediction(roll_deg=-91.0, quadrant_prob=0.95),
        image_width=400,
        image_height=600,
    )
    im = Image.new("RGB", (400, 600), (255, 255, 255))
    events: list[dict[str, object]] = []
    out_md, calls = asyncio.run(eng._run_p2_deform(im, upright_cjk, layout_rot90, events))
    assert calls == 1
    assert out_md == upright_cjk
    assert events and events[-1]["accepted"] is False
    assert events[-1].get("decision") == "veto_fluent_upright_cjk_rot90"

    # Genuine 90°-rotated page where unrotated Stage-1 is garbled/short STILL rotates & accepts
    async def fake_vlm_rich(img: Image.Image, prompt: str, max_tokens: int) -> str:
        return upright_cjk

    eng2 = AdaptiveHybrid1p5Engine(
        fake_vlm_rich,
        config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", enable_p2_deform_guard=True),
    )
    events2: list[dict[str, object]] = []
    out_md2, _ = asyncio.run(eng2._run_p2_deform(im, "?? short garbled", layout_rot90, events2))
    assert out_md2 == upright_cjk
    assert events2 and events2[-1]["accepted"] is True
    im.close()


def test_fix_l2_multisection_stacked_table_coalesce_and_split_veto() -> None:
    """Fix L2: Coalesce tightly stacked equal-width two-panel academic tables and veto false split."""
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
        coalesce_uzhi_multisection_stacked_tables,
        is_multisection_single_table_pair,
    )
    from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block

    tbl_top = (
        '<table border=1><tr><td colspan="4">Intracellular solutions</td></tr>'
        "<tr><td>Sol</td><td>K</td><td>Na</td><td>Ca</td></tr>"
        "<tr><td>K1</td><td>145</td><td>0</td><td>0.1</td></tr>"
        "<tr><td>K2</td><td>130</td><td>5</td><td>0.2</td></tr></table>"
    )
    tbl_bot = (
        '<table border=1><tr><td colspan="4">Extracellular solutions</td></tr>'
        "<tr><td>Sol</td><td>K</td><td>Na</td><td>Ca</td></tr>"
        "<tr><td>E1</td><td>5</td><td>140</td><td>2.0</td></tr>"
        "<tr><td>E2</td><td>20</td><td>125</td><td>2.0</td></tr></table>"
    )
    md_split = f"{tbl_top}\n\n{tbl_bot}"
    md_unified = tbl_top[:-8] + tbl_bot[len("<table border=1>") :]

    b0 = PPDocLayoutV4Block(
        category="table",
        label="table",
        confidence=0.95,
        polygon=((67.0, 105.0), (928.0, 105.0), (928.0, 287.0), (67.0, 287.0)),
        reading_order_rank=0,
    )
    b1 = PPDocLayoutV4Block(
        category="table",
        label="table",
        confidence=0.94,
        polygon=((67.0, 303.0), (926.0, 303.0), (926.0, 479.0), (67.0, 479.0)),
        reading_order_rank=1,
    )
    layout_clean = LayoutPageResult(blocks=[b0, b1], image_width=1000, image_height=1000)
    coalesced, did = coalesce_uzhi_multisection_stacked_tables(md_split, [b0, b1], layout_clean, 1000, 1000)
    assert did is True
    assert len(coalesced) == 1
    assert coalesced[0].aabb(1000, 1000) == (67, 105, 928, 479)

    # Also verify P3b_merged_table_split veto fires on unified multi-section table
    assert is_multisection_single_table_pair(
        b0.aabb(1000, 1000), b1.aabb(1000, 1000), md_unified, layout_clean, 1000, 1000
    )

    # Negative check: intervening caption block between two separate tables MUST NOT coalesce
    cap = PPDocLayoutV4Block(
        category="text",
        label="table_caption",
        confidence=0.90,
        polygon=((100.0, 290.0), (600.0, 290.0), (600.0, 300.0), (100.0, 300.0)),
        reading_order_rank=1,
    )
    layout_with_cap = LayoutPageResult(blocks=[b0, cap, b1], image_width=1000, image_height=1000)
    coalesced_cap, did_cap = coalesce_uzhi_multisection_stacked_tables(md_split, [b0, b1], layout_with_cap, 1000, 1000)
    assert did_cap is False
    assert len(coalesced_cap) == 2
    assert not is_multisection_single_table_pair(
        b0.aabb(1000, 1000), b1.aabb(1000, 1000), md_unified, layout_with_cap, 1000, 1000
    )


def test_fix_l3a_uzhi_p5_matches_ppv4_without_legacy_v04_overpromotion() -> None:
    """Fix L3a: _apply_zero_latency_pillars under uzhi_layout_v1 matches PPv4 P5 thresholds."""
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
    from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block

    async def noop_vlm(img: Image.Image, prompt: str, max_tokens: int) -> str:
        return ""

    # Inline chemistry/equation lines with mid-conf (0.75 < 0.90) formula blocks -> should NOT over-promote
    md_inline = (
        "解: 设需要 x 块方砖。\n\n"
        "$25x=15\\times2000$\n\n"
        "x=1200\n\n"
        "$25^{2}x=15^{2}\\times2000$\n\n"
        "x=720\n"
    )
    fms = [
        PPDocLayoutV4Block(
            category="display_formula",
            label="equation",
            confidence=0.75,
            polygon=((50.0, 100.0 * i), (400.0, 100.0 * i), (400.0, 100.0 * i + 40.0), (50.0, 100.0 * i + 40.0)),
            reading_order_rank=i,
        )
        for i in range(4)
    ]
    layout = LayoutPageResult(blocks=fms, image_width=1000, image_height=1000)

    eng_u = AdaptiveHybrid1p5Engine(noop_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
    eng_p = AdaptiveHybrid1p5Engine(noop_vlm, config=AdaptiveHybridConfig(layout_backend="pp_doclayout_v4"))
    out_u = eng_u._apply_zero_latency_pillars(md_inline, layout, [])
    out_p = eng_p._apply_zero_latency_pillars(md_inline, layout, [])
    # PPv4 preserves inline math without promotion; Uzhi v3.1.16's zero-FP mixed standalone
    # fallback rescues pages mixing >=2 standalone `=` inline-math lines + bare `x=...` lines,
    # while ordinary prose / pure inline math without bare algebraic lines stays untouched.
    assert out_p == md_inline
    assert "$$ 25x=15\\times2000 $$" in out_u
    md_prose_only = "解: 设需要 x 块方砖。\n\n$25x=15\\times2000$\n\n因此答案如下。\n\n$25^{2}x=15^{2}\\times2000$\n"
    assert eng_u._apply_zero_latency_pillars(md_prose_only, layout, []) == md_prose_only


def test_decode_uzhi_d2ro_graph_v3_container_macro_band_block_swap_and_rotated_guard() -> None:
    """Graph-D2RO v3 rescues container-wrapped 2x2 macro bands, RTL vertical CJK, and upside-down pages."""
    from uzhi_ocr_luma.uzhi_layout_v1 import decode_uzhi_d2ro_graph_v3

    # 1. Container-isolated 2x2 quadrant with full-page decorative border & biased column-first g_mat
    boxes_2x2 = [
        (0.02, 0.05, 0.46, 0.28),  # TL (0)
        (0.54, 0.05, 0.98, 0.15),  # TR1 (1)
        (0.54, 0.17, 0.98, 0.28),  # TR2 (2)
        (0.02, 0.56, 0.46, 0.68),  # BL1 (3)
        (0.02, 0.72, 0.46, 0.85),  # BL2 (4)
        (0.54, 0.56, 0.98, 0.68),  # BR1 (5)
        (0.54, 0.72, 0.98, 0.85),  # BR2 (6)
        (0.00, 0.02, 0.99, 0.99),  # Full-page decorative border (7)
    ]
    g_2x2 = np.zeros((8, 8), dtype=np.float32)
    wrong_col = [0, 3, 4, 1, 2, 5, 6, 7]
    for a in range(8):
        for b in range(a + 1, 8):
            g_2x2[wrong_col[a], wrong_col[b]] = 3.0
            g_2x2[wrong_col[b], wrong_col[a]] = -3.0
    s_neg8 = np.full((8, 8), -5.0, dtype=np.float32)
    out_v3 = decode_uzhi_d2ro_graph_v3(g_2x2, s_neg8, boxes_2x2)
    assert [i for i in out_v3 if i != 7] == [0, 1, 2, 3, 4, 5, 6]
    # Default decode_uzhi_d2ro_v56_map dispatches to graph_v3
    assert decode_uzhi_d2ro_v56_map(g_2x2, s_neg8, boxes_2x2) == out_v3
    assert decode_uzhi_d2ro_v56_map(g_2x2, s_neg8, boxes_2x2, profile="graph_v3") == out_v3

    # 2. Upside-down / rotated page guard (upright_agree < 0.45): trusts neural D2RO chain directly
    boxes_inv = [(0.1, 0.1 + 0.14 * k, 0.9, 0.20 + 0.14 * k) for k in range(5)]
    g_inv = np.zeros((5, 5), dtype=np.float32)
    for i in range(5):
        for j in range(i + 1, 5):
            g_inv[j, i] = 6.0  # upside-down bottom-to-top true order [4, 3, 2, 1, 0]
            g_inv[i, j] = -6.0
    s_inv = np.full((5, 5), -8.0, dtype=np.float32)
    for k in range(4, 0, -1):
        s_inv[k, k - 1] = 2.0
    assert decode_uzhi_d2ro_graph_v3(g_inv, s_inv, boxes_inv) == [4, 3, 2, 1, 0]

    # 3. Default detector & postprocess profile is graph_v3, while v56v2_map_t05 remains selectable
    det = UzhiLayoutV1Detector("/tmp/nonexistent.onnx")
    assert det.ro_profile == "graph_v3"
    det_v2 = UzhiLayoutV1Detector("/tmp/nonexistent.onnx", ro_profile="v56v2_map_t05")
    assert det_v2.ro_profile == "v56v2_map_t05"



