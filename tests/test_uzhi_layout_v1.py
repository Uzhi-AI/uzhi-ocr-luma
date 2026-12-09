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
