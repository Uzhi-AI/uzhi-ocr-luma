"""Unit & integration tests for zero-dependency Pillar-2 ``d2ro_v3`` reading-order decoder."""

from __future__ import annotations

import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import pytest

from uzhi_ocr_luma import __version__, decode_d2ro_v3, resolve_uzhi_ro_profile
from uzhi_ocr_luma import d2ro_v3 as dv3
from uzhi_ocr_luma.uzhi_layout_v1 import (
    DEFAULT_UZHI_RO_DECODER,
    UZHI_LAYOUT_21_CLASSES,
    UZHI_LAYOUT_RO_DECODER_ENV,
    UzhiLayoutV1Detector,
    create_layout_detector,
    decode_uzhi_d2ro_order,
    decode_uzhi_d2ro_v56_map,
    postprocess_uzhi_layout_v1_outputs,
)


def _make_ideal_gs(gt_order: list[int], g_mag: float = 5.0, s_mag: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    n = len(gt_order)
    rank = [0] * n
    for pos, idx in enumerate(gt_order):
        rank[idx] = pos
    g = np.zeros((n, n), dtype=np.float64)
    s = np.full((n, n), -4.0, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                g[i, j] = 0.0
                s[i, j] = -10.0
            elif rank[i] < rank[j]:
                g[i, j] = g_mag
                if rank[j] == rank[i] + 1:
                    s[i, j] = s_mag
            else:
                g[i, j] = -g_mag
    return g, s


class TestDecodeD2ROv3(unittest.TestCase):
    def test_01_trivial_and_edge_cases(self) -> None:
        self.assertEqual(dv3.decode_d2ro_v3(np.zeros((0, 0)), np.zeros((0, 0)), []), [])
        self.assertEqual(dv3.decode_d2ro_v3(np.zeros((1, 1)), np.zeros((1, 1)), [(0.1, 0.1, 0.9, 0.2)]), [0])
        g, s = _make_ideal_gs([1, 0])
        boxes = [(0.1, 0.5, 0.9, 0.6), (0.1, 0.1, 0.9, 0.2)]
        self.assertEqual(dv3.decode_d2ro_v3(g, s, boxes, roll_deg=float("nan")), [1, 0])
        ord_out, meta = dv3.decode_d2ro_v3(g, s, boxes, deform_norm=np.array([0.0, 0.0]), return_meta=True)
        self.assertEqual(ord_out, [1, 0])
        self.assertIn("chosen", meta)

    def test_02_single_column_with_vertical_noise(self) -> None:
        boxes = [(0.1, 0.05 + 0.11 * i, 0.9, 0.13 + 0.11 * i) for i in range(8)]
        gt = list(range(8))
        g, s = _make_ideal_gs(gt, g_mag=3.0, s_mag=2.0)
        # Corrupt 2 same-column pairs with vertical inversions
        g[3, 2] = 2.5
        g[2, 3] = -2.5
        s[3, 2] = 3.5
        out = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.1)
        self.assertEqual(out, gt)

    def test_03_double_column_prose(self) -> None:
        left = [(0.05, 0.05 + 0.14 * i, 0.46, 0.16 + 0.14 * i) for i in range(6)]
        right = [(0.54, 0.05 + 0.14 * i, 0.95, 0.16 + 0.14 * i) for i in range(6)]
        boxes = left + right
        gt = list(range(12))
        g, s = _make_ideal_gs(gt, g_mag=4.0, s_mag=3.0)
        # Inject noisy row-wise confusion in middle
        g[7, 2] = 1.5
        g[2, 7] = -1.5
        out = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.0)
        self.assertEqual(out, gt)

    def test_04_three_column_layout(self) -> None:
        c1 = [(0.04, 0.08 + 0.15 * i, 0.30, 0.20 + 0.15 * i) for i in range(5)]
        c2 = [(0.36, 0.08 + 0.15 * i, 0.62, 0.20 + 0.15 * i) for i in range(5)]
        c3 = [(0.68, 0.08 + 0.15 * i, 0.94, 0.20 + 0.15 * i) for i in range(5)]
        boxes = c1 + c2 + c3
        # Permute input indices to ensure no index-order bias
        perm = [10, 0, 5, 11, 1, 6, 12, 2, 7, 13, 3, 8, 14, 4, 9]
        p_boxes = [boxes[i] for i in perm]
        gt = [perm.index(i) for i in range(15)]
        g, s = _make_ideal_gs(gt, g_mag=3.5, s_mag=2.5)
        out = dv3.decode_d2ro_v3(g, s, p_boxes, roll_deg=0.0)
        self.assertEqual(out, gt)

    def test_05_one_and_more_spanning_banner_and_table(self) -> None:
        banner = [(0.05, 0.02, 0.95, 0.12)]
        left = [(0.05, 0.15 + 0.15 * i, 0.46, 0.27 + 0.15 * i) for i in range(4)]
        right = [(0.54, 0.15 + 0.15 * i, 0.95, 0.27 + 0.15 * i) for i in range(4)]
        wide_tbl = [(0.05, 0.78, 0.95, 0.96)]
        boxes = banner + left + right + wide_tbl
        gt = list(range(len(boxes)))
        g, s = _make_ideal_gs(gt, g_mag=4.0, s_mag=3.0)
        out = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.2)
        self.assertEqual(out, gt)

    def test_06_multi_band_broadsheet(self) -> None:
        # Upper 2-col band (y=0.04..0.44), clean horizontal band cut, lower 2-col band (y=0.52..0.92)
        b1_l = [(0.05, 0.04 + 0.13 * i, 0.46, 0.14 + 0.13 * i) for i in range(3)]
        b1_r = [(0.54, 0.04 + 0.13 * i, 0.95, 0.14 + 0.13 * i) for i in range(3)]
        b2_l = [(0.05, 0.52 + 0.13 * i, 0.46, 0.62 + 0.13 * i) for i in range(3)]
        b2_r = [(0.54, 0.52 + 0.13 * i, 0.95, 0.62 + 0.13 * i) for i in range(3)]
        boxes = b1_l + b1_r + b2_l + b2_r
        gt = list(range(12))
        g, s = _make_ideal_gs(gt, g_mag=4.5, s_mag=3.5)
        out = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.0)
        self.assertEqual(out, gt)

    def test_07_legalized_clean_chains_veto_cross_col_leaks(self) -> None:
        # 28-block 4-column dense layout with a false premature cross-column s_mat leak
        boxes = []
        for col in range(4):
            x0, x1 = 0.02 + 0.245 * col, 0.235 + 0.245 * col
            for row in range(7):
                boxes.append((x0, 0.04 + 0.13 * row, x1, 0.14 + 0.13 * row))
        gt = list(range(28))
        g, s = _make_ideal_gs(gt, g_mag=4.0, s_mag=3.5)
        # Corrupt block 2 (mid col 0, has block 3 directly below) to leak into col 2 block 14
        s[2, 14] = 4.2
        s[2, 3] = 3.6  # margin = 0.6 < 1.2 and has_close_below=True
        # Corrupt block 10 to vertically invert into block 9
        s[10, 9] = 5.0
        g[10, 9] = 0.5
        g[9, 10] = -0.5
        out = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.0)
        self.assertEqual(out, gt)

    def test_08_dense_aligned_row_grid(self) -> None:
        # 15 rows x 3 columns = 45 short items read row-by-row (like a vocabulary / formula table)
        boxes = []
        for r in range(15):
            y0 = 0.04 + 0.06 * r
            y1 = y0 + 0.022
            for c in range(3):
                boxes.append((0.05 + 0.31 * c, y0, 0.30 + 0.31 * c, y1))
        gt = list(range(45))
        g, s = _make_ideal_gs(gt, g_mag=4.5, s_mag=3.5)
        out = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.0)
        self.assertEqual(out, gt)

    def test_09_container_border_isolation(self) -> None:
        # 1 full-page decorative border box (idx 0) wrapping 8 interior 2-column blocks
        border = [(0.02, 0.02, 0.98, 0.98)]
        left = [(0.06, 0.08 + 0.20 * i, 0.46, 0.24 + 0.20 * i) for i in range(4)]
        right = [(0.54, 0.08 + 0.20 * i, 0.94, 0.24 + 0.20 * i) for i in range(4)]
        boxes = border + left + right
        gt = list(range(9))
        g, s = _make_ideal_gs(gt, g_mag=3.5, s_mag=2.5)
        # Add mild noise so fastpath isn't taken and container isolation is exercised
        g[1, 5] = 0.5
        g[5, 1] = -0.5
        g[2, 6] = 0.3
        g[6, 2] = -0.3
        out = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.0)
        self.assertEqual(out, gt)

    def test_10_vertical_cjk_rtl_and_roll_protection(self) -> None:
        # Tall vertical CJK strips (h/w > 4.0) ordered right-to-left
        boxes = [(0.86 - 0.12 * i, 0.08, 0.94 - 0.12 * i, 0.92) for i in range(7)]
        gt = list(range(7))  # rightmost is index 0
        g, s = _make_ideal_gs(gt, g_mag=4.5, s_mag=3.5)
        self.assertTrue(dv3.detect_rtl_vertical_page(boxes, dv3._sigmoid(g)))
        # Even with roll_deg=-91.5 (vertical text orientation), RTL must NOT be overridden!
        out, meta = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=-91.5, return_meta=True)
        self.assertTrue(meta["rtl"])
        self.assertEqual(out, gt)

    def test_11_certified_upright_vs_rotated_guard(self) -> None:
        # 6 stacked blocks in a single column
        boxes = [(0.1, 0.05 + 0.14 * i, 0.9, 0.15 + 0.14 * i) for i in range(6)]
        # Adversarial inverted neural logits (up_agree = 0.0 < 0.35)
        inv_gt = list(reversed(range(6)))
        g_inv, s_inv = _make_ideal_gs(inv_gt, g_mag=4.0, s_mag=3.0)
        # (a) Certified upright (roll_deg=0.0) -> MUST NOT trigger rotated guard -> rescues [0..5] via penalty!
        out_up, meta_up = dv3.decode_d2ro_v3(g_inv, s_inv, boxes, roll_deg=0.0, return_meta=True)
        self.assertNotEqual(meta_up["chosen"], "d2ro_rotated_guard")
        self.assertEqual(out_up, list(range(6)))
        # (b) Genuine 180-deg inverted (deform_norm[0] * 35 = 178 deg) -> trusts neural o_d2!
        out_180, meta_180 = dv3.decode_d2ro_v3(
            g_inv, s_inv, boxes, deform_norm=np.array([178.0 / 35.0, 0.0]), return_meta=True
        )
        self.assertEqual(meta_180["chosen"], "d2ro_inverted_180")
        self.assertEqual(out_180, inv_gt)
        # (c) Uncertified (roll_deg=None) with up_agree=0.0 -> triggers rotated_guard!
        out_none, meta_none = dv3.decode_d2ro_v3(g_inv, s_inv, boxes, roll_deg=None, return_meta=True)
        self.assertEqual(meta_none["chosen"], "d2ro_rotated_guard")
        self.assertEqual(out_none, inv_gt)

    def test_12_chrome_separation_headers_and_footers(self) -> None:
        boxes = [
            (0.10, 0.93, 0.90, 0.97),  # 0: footer
            (0.54, 0.15, 0.95, 0.45),  # 1: right col 1
            (0.05, 0.15, 0.46, 0.45),  # 2: left col 1
            (0.10, 0.02, 0.90, 0.06),  # 3: header
            (0.05, 0.50, 0.46, 0.85),  # 4: left col 2
            (0.54, 0.50, 0.95, 0.85),  # 5: right col 2
            (0.45, 0.97, 0.55, 0.99),  # 6: page_number
        ]
        labels = ["footer", "text", "text", "header", "text", "text", "page_number"]
        gt = [3, 2, 4, 1, 5, 0, 6]
        g, s = _make_ideal_gs(gt, g_mag=3.0, s_mag=2.0)
        # Corrupt header/footer logits to prove chrome anchoring protects them
        g[0, 3] = 5.0
        g[3, 0] = -5.0
        out, meta = dv3.decode_d2ro_v3(
            g, s, boxes, labels=labels, roll_deg=0.0, separate_chrome=True, return_meta=True
        )
        self.assertEqual(out, gt)
        self.assertEqual(meta["chrome_top"], 1)
        self.assertEqual(meta["chrome_bottom"], 2)

    def test_13_drop_in_signature_compatibility(self) -> None:
        boxes = [(0.05, 0.10 * i, 0.45, 0.08 + 0.10 * i) for i in range(4)] + [
            (0.55, 0.10 * i, 0.95, 0.08 + 0.10 * i) for i in range(4)
        ]
        gt = list(range(8))
        g, s = _make_ideal_gs(gt)
        tie = [(b[1], b[0], i) for i, b in enumerate(boxes)]
        # 1. Exact 3-arg uzhi_layout/detector.py legacy call
        self.assertEqual(dv3.decode_d2ro_order(g, s, tie), gt)
        # 2. Upgraded call with boxes_norm + deform_norm
        self.assertEqual(dv3.decode_d2ro_order(g, s, tie, boxes_norm=boxes, deform_norm=np.zeros(6)), gt)
        # 3. Exact uzhi_ocr_luma/uzhi_layout_v1.py alias & ro_profile keywords
        self.assertEqual(dv3.decode_uzhi_d2ro_order(g, s, tie, boxes_norm=boxes, ro_profile="d2ro_v3"), gt)
        self.assertEqual(dv3.decode_uzhi_d2ro_order(g, s, tie, boxes_norm=boxes, ro_profile="legacy"), gt)

    def test_14_permutation_validity_and_determinism(self) -> None:
        rng = np.random.default_rng(42)
        for n in (3, 12, 35, 90):
            x0 = rng.uniform(0.0, 0.7, size=n)
            y0 = rng.uniform(0.0, 0.85, size=n)
            x1 = np.minimum(1.0, x0 + rng.uniform(0.05, 0.3, size=n))
            y1 = np.minimum(1.0, y0 + rng.uniform(0.02, 0.1, size=n))
            boxes = [(float(x0[i]), float(y0[i]), float(x1[i]), float(y1[i])) for i in range(n)]
            g = rng.normal(0.0, 2.5, size=(n, n))
            s = rng.normal(-1.0, 2.5, size=(n, n))
            o1 = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.0)
            o2 = dv3.decode_d2ro_v3(g, s, boxes, roll_deg=0.0)
            self.assertEqual(o1, o2)
            self.assertEqual(sorted(o1), list(range(n)))

    def test_15_latency_sla_under_2ms_median(self) -> None:
        # Realistic mixed batch (typical clean + noisy double-column 18-24 block pages): median < 2.0 ms
        rng = np.random.default_rng(123)
        boxes_20 = [(0.04, 0.04 + 0.09 * i, 0.47, 0.11 + 0.09 * i) for i in range(10)] + [
            (0.53, 0.04 + 0.09 * i, 0.96, 0.11 + 0.09 * i) for i in range(10)
        ]
        g_base, s_base = _make_ideal_gs(list(range(20)), g_mag=4.0, s_mag=3.0)
        times_mixed = []
        times_hard = []
        for idx in range(20):
            noise_std = 0.6 if idx < 12 else 2.0
            g = g_base + rng.normal(0.0, noise_std, size=(20, 20))
            s = s_base + rng.normal(0.0, noise_std, size=(20, 20))
            t0 = time.perf_counter()
            out = dv3.decode_d2ro_v3(g, s, boxes_20, roll_deg=0.0)
            dt = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(len(out), 20)
            times_mixed.append(dt)
            if idx >= 12:
                times_hard.append(dt)
        med_ms = float(np.median(times_mixed))
        hard_med_ms = float(np.median(times_hard))
        self.assertLess(med_ms, 2.0, f"Mixed median latency {med_ms:.2f}ms exceeded 2.0ms SLA")
        self.assertLess(hard_med_ms, 10.0, f"Worst-case noisy 20-block median {hard_med_ms:.2f}ms exceeded 10.0ms")

    def test_16_zero_external_dependency_isolated_import(self) -> None:
        # Load src/uzhi_ocr_luma/d2ro_v3.py directly without importing uzhi_ocr_luma, PIL, cv2, or ort
        d2ro_path = Path(dv3.__file__).resolve()
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('d2ro_v3_iso', {str(d2ro_path)!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(mod); "
            "import numpy as np; "
            "assert 'PIL' not in sys.modules and 'cv2' not in sys.modules and 'onnxruntime' not in sys.modules; "
            "assert mod.decode_d2ro_v3(np.zeros((2,2)), np.zeros((2,2)), [(0,0,1,0.4),(0,0.5,1,0.9)]) == [0, 1]; "
            "print('ISOLATED_OK')"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("ISOLATED_OK", res.stdout)


def test_uzhi_layout_v1_ro_decoder_env_and_profile_switching(monkeypatch: pytest.MonkeyPatch) -> None:
    """UZHI_LAYOUT_RO_DECODER=d2ro_v3 switches Uzhi-Layout smoothly while keeping graph_v3 default."""
    monkeypatch.delenv(UZHI_LAYOUT_RO_DECODER_ENV, raising=False)
    assert DEFAULT_UZHI_RO_DECODER == "graph_v3"
    assert resolve_uzhi_ro_profile() == "graph_v3"
    assert UzhiLayoutV1Detector("/tmp/nonexistent.onnx").ro_profile == "graph_v3"

    # Explicit d2ro_v3 works even when env var is unset
    assert UzhiLayoutV1Detector("/tmp/nonexistent.onnx", ro_profile="d2ro_v3").ro_profile == "d2ro_v3"

    # Setting UZHI_LAYOUT_RO_DECODER=d2ro_v3 activates d2ro_v3 across factory & detector
    monkeypatch.setenv(UZHI_LAYOUT_RO_DECODER_ENV, "d2ro_v3")
    assert resolve_uzhi_ro_profile() == "d2ro_v3"
    det_env = UzhiLayoutV1Detector("/tmp/nonexistent.onnx")
    assert det_env.ro_profile == "d2ro_v3"
    det_factory = create_layout_detector(backend="uzhi_layout_v1", onnx_path="/tmp/nonexistent.onnx")
    assert isinstance(det_factory, UzhiLayoutV1Detector)
    assert det_factory.ro_profile == "d2ro_v3"
    # Explicit ro_profile argument overrides env var
    assert UzhiLayoutV1Detector("/tmp/nonexistent.onnx", ro_profile="graph_v3").ro_profile == "graph_v3"

    # Direct decode_uzhi_d2ro_v56_map & decode_uzhi_d2ro_order dispatch cleanly to d2ro_v3
    boxes = [(0.1, 0.05 + 0.14 * i, 0.9, 0.15 + 0.14 * i) for i in range(6)]
    inv_gt = list(reversed(range(6)))
    g_inv, s_inv = _make_ideal_gs(inv_gt, g_mag=4.0, s_mag=3.0)
    ties = [(b[1], b[0], i) for i, b in enumerate(boxes)]

    # Env var active: decode_uzhi_d2ro_v56_map(profile=None) uses d2ro_v3 + roll_deg=0.0 certified upright guard
    assert decode_uzhi_d2ro_v56_map(g_inv, s_inv, boxes, roll_deg=0.0) == list(range(6))
    assert decode_uzhi_d2ro_order(g_inv, s_inv, ties, boxes_norm=boxes, ro_profile="d2ro_v3", roll_deg=0.0) == list(
        range(6)
    )
    assert decode_uzhi_d2ro_order(g_inv, s_inv, ties, boxes_norm=boxes, ro_profile="auto", roll_deg=0.0) == list(
        range(6)
    )
    # Explicit profile="graph_v3" keeps graph_v3 rotated-guard behavior even when env var is set
    assert decode_uzhi_d2ro_v56_map(g_inv, s_inv, boxes, profile="graph_v3") == inv_gt


def test_postprocess_uzhi_layout_v1_d2ro_v3_deform_roll_certification(monkeypatch: pytest.MonkeyPatch) -> None:
    """postprocess_uzhi_layout_v1_outputs forwards deform_norm to d2ro_v3 for upright vs 180-deg certification."""
    txt_id = UZHI_LAYOUT_21_CLASSES.index("text")
    n = 6
    logits = np.full((1, n, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    quads = np.zeros((1, n, 8), dtype=np.float32)
    for i in range(n):
        logits[0, i, txt_id] = 6.0
        y0 = 0.05 + 0.14 * i
        y1 = 0.15 + 0.14 * i
        quads[0, i] = [0.1, y0, 0.9, y0, 0.9, y1, 0.1, y1]

    inv_gt = list(reversed(range(n)))
    g_inv, s_inv = _make_ideal_gs(inv_gt, g_mag=4.0, s_mag=3.0)
    g32 = g_inv[None, :, :].astype(np.float32)
    s32 = s_inv[None, :, :].astype(np.float32)

    # 1. Default (graph_v3) on adversarial inverted logits with upright deform_norm=0 -> keeps inverted order
    monkeypatch.delenv(UZHI_LAYOUT_RO_DECODER_ENV, raising=False)
    res_g3 = postprocess_uzhi_layout_v1_outputs(
        logits, quads, g32, s32, np.zeros((1, 6), dtype=np.float32), 1000, 1000, conf_threshold=0.30
    )
    ys_g3 = [b.aabb(1000, 1000)[1] for b in res_g3.blocks]
    assert ys_g3 == sorted(ys_g3, reverse=True)

    # 2. UZHI_LAYOUT_RO_DECODER=d2ro_v3 with upright deform_norm=0 -> certifies upright and rescues top-to-bottom!
    monkeypatch.setenv(UZHI_LAYOUT_RO_DECODER_ENV, "d2ro_v3")
    res_v3_up = postprocess_uzhi_layout_v1_outputs(
        logits, quads, g32, s32, np.zeros((1, 6), dtype=np.float32), 1000, 1000, conf_threshold=0.30
    )
    ys_v3_up = [b.aabb(1000, 1000)[1] for b in res_v3_up.blocks]
    assert ys_v3_up == sorted(ys_v3_up)

    # 3. Genuine 180-deg inverted deform_norm -> d2ro_v3 preserves neural inverted reading order!
    deform_180 = np.array([[178.0 / 35.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    res_v3_180 = postprocess_uzhi_layout_v1_outputs(
        logits, quads, g32, s32, deform_180, 1000, 1000, conf_threshold=0.30, ro_profile="d2ro_v3"
    )
    ys_v3_180 = [b.aabb(1000, 1000)[1] for b in res_v3_180.blocks]
    assert ys_v3_180 == sorted(ys_v3_180, reverse=True)


def test_v3112_version_and_top_level_d2ro_exports() -> None:
    assert __version__ == "3.4.0"
    assert decode_d2ro_v3 is dv3.decode_d2ro_v3
    assert callable(resolve_uzhi_ro_profile)
