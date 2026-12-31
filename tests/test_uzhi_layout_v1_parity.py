"""Unit tests for Uzhi-Layout-v1 parity fixes (Track 1 & Track 1b)."""
from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from PIL import Image

from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    _is_spurious_mcq_cloze_table,
    _p3b_slice_violates_formula_lock,
    _p3b_slice_violates_prose_or_code_lock,
    analyze_table_grid,
    can_run_uzhi_multicol_column_recovery,
    evaluate_split_table_unify_gate,
    find_img_overlapping_tables,
    flatten_zero_table_page_spurious_tables,
    is_dot_leader_truncated_output,
    is_zero_alnum_stage1_output,
    restore_display_formula_delimiters,
    scrub_isolated_cjk_on_latin_page,
    unwrap_prose_trapped_display_math,
)
from uzhi_ocr_luma.pp_doclayout_v4 import (
    DeformPrediction,
    LayoutPageResult,
    PPDocLayoutV4Block,
    decode_d2ro_order,
)
from uzhi_ocr_luma.uvdoc_dewarp import (
    _extract_layout_counts,
    evaluate_uvdoc_gate,
)
from uzhi_ocr_luma.uzhi_layout_v1 import (
    UZHI_LAYOUT_21_CLASSES,
    decode_uzhi_d2ro_order,
    postprocess_uzhi_layout_v1_outputs,
)
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    FormulaRenderBackMetrics,
    check_stage4b_bbox_bleed_and_col0_clip,
    check_stage4c_sibling_formula_guard,
    run_v150_formula_visual_rescue,
    run_v150_renderback_table_rescue,
    select_and_evaluate_formula_bestofn,
)


def _make_quad(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def _make_tilted_quad_px(x0: float, y0: float, w: float, h: float, deg: float) -> tuple[tuple[float, float], ...]:
    rad = np.deg2rad(deg)
    dx, dy = float(w * np.cos(rad)), float(w * np.sin(rad))
    return ((x0, y0), (x0 + dx, y0 + dy), (x0 + dx, y0 + dy + h), (x0, y0 + h))


def _make_camera_noisy_image(w: int = 320, h: int = 440) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = rng.integers(195, 225, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_nested_table_containment_nms_upgrades_subfragment_and_keeps_stacked_tables() -> None:
    tbl_id = UZHI_LAYOUT_21_CLASSES.index("table")
    q_n = 4
    logits = np.full((1, q_n, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    for i, p in enumerate([0.77, 0.65, 0.55, 0.85]):
        logits[0, i, tbl_id] = float(np.log(p / (1.0 - p)))
    quads = np.array(
        [[
            _make_quad(0.06, 0.31, 0.93, 0.48),  # bottom half
            _make_quad(0.05, 0.10, 0.93, 0.48),  # full table
            _make_quad(0.06, 0.11, 0.93, 0.29),  # top half
            _make_quad(0.05, 0.55, 0.93, 0.85),  # separate stacked table
        ]],
        dtype=np.float32,
    )
    g = np.zeros((1, q_n, q_n), dtype=np.float32)
    s = np.zeros((1, q_n, q_n), dtype=np.float32)
    d = np.zeros((1, 6), dtype=np.float32)

    res = postprocess_uzhi_layout_v1_outputs(logits, quads, g, s, d, 1000, 1000, apply_nms=True)
    tbls = [b for b in res.blocks if b.category == "table"]
    assert len(tbls) == 2
    ys = sorted((min(p[1] for p in b.polygon), max(p[1] for p in b.polygon)) for b in tbls)
    assert ys[0][0] <= 105.0 and ys[0][1] >= 475.0
    assert ys[1][0] >= 545.0 and ys[1][1] >= 845.0


def test_p5_mixed_standalone_fallback_promotes_equations_and_ignores_prose() -> None:
    md_eq = (
        "解: 设需要 x 块方砖。\n\n"
        "$25x=15\\times2000$\n\n"
        "x=1200\n\n"
        "$25^{2}x=15^{2}\\times2000$\n\n"
        "x=720\n"
    )
    out, n, _ = restore_display_formula_delimiters(md_eq, [], allow_mixed_standalone_fallback=True)
    assert n == 4
    assert "$$ 25x=15\\times2000 $$" in out
    assert "$$ x=1200 $$" in out

    out_off, n_off, _ = restore_display_formula_delimiters(md_eq, [], allow_mixed_standalone_fallback=False)
    assert n_off == 0 and out_off == md_eq

    md_prose = "Notes:\n\n$a + b = c$\n\n$d + e = f$\n\nRegular text.\n"
    out_p, n_p, _ = restore_display_formula_delimiters(md_prose, [], allow_mixed_standalone_fallback=True)
    assert n_p == 0 and out_p == md_prose


# ---------------------------------------------------------------------------
# Track 1b Fix 1: P5 Worksheet-Line Precision Guard
# ---------------------------------------------------------------------------


def test_p5_worksheet_guard_vetoes_mc_circles_blanks_and_value_lists() -> None:
    pp_fms = [
        PPDocLayoutV4Block(
            category="display_formula",
            label="equation",
            confidence=0.82,
            polygon=((50.0, 100.0 * i), (400.0, 100.0 * i), (400.0, 100.0 * i + 40.0), (50.0, 100.0 * i + 40.0)),
            reading_order_rank=i,
        )
        for i in range(6)
    ]
    md_worksheet = (
        "3. $0.8 = \\frac{4}{(\\quad)} = \\frac{12}{(\\quad)} = (\\quad) \\div 10$\n\n"
        "$\\frac{3}{4}$ ○ $\\frac{3}{5}$ $\\frac{11}{11}$ ○ $\\frac{29}{29}$\n\n"
        "$\\frac{3}{8}$ $\\frac{4}{9}$ 0.625 0.5 0.37 $\\frac{9}{10}$\n\n"
        "A. $\\frac{3}{7}$ B. $\\frac{26}{39}$ C. $\\frac{13}{25}$ D. $\\frac{15}{47}$\n\n"
        "$\\frac{48}{70}$ $\\frac{32}{76}$ $\\frac{68}{136}$ $\\frac{70}{56}$ $\\frac{121}{99}$\n"
    )
    out, n, _ = restore_display_formula_delimiters(
        md_worksheet,
        pp_fms,
        pp_max_conf_thresh=0.65,
        allow_mixed_standalone_fallback=True,
    )
    assert n == 0
    assert out == md_worksheet

    # Genuine numbered algebra exercises must STILL promote cleanly at 0.65 threshold
    md_algebra = (
        "35. $-3x^{2} + 17x - 1$\n\n"
        "37. $2m^{2} - 7m + 4$\n\n"
        "39. $3x^{2} - x + 4$\n\n"
        "41. $5y^{2} + 2y - 8$\n"
    )
    out_alg, n_alg, _ = restore_display_formula_delimiters(
        md_algebra,
        pp_fms,
        pp_max_conf_thresh=0.65,
        allow_mixed_standalone_fallback=True,
    )
    assert n_alg == 4
    assert "$$ -3x^{2} + 17x - 1 $$" in out_alg


# ---------------------------------------------------------------------------
# Track 1b Fix 2: Canonical-Class NMS, Priority Cross-Class NMS & Component D2RO
# ---------------------------------------------------------------------------


def test_canon_class_nms_priority_cross_class_and_roll_wraparound_clamp() -> None:
    eq_id = UZHI_LAYOUT_21_CLASSES.index("equation")
    eqb_id = UZHI_LAYOUT_21_CLASSES.index("equation_block")
    tbl_id = UZHI_LAYOUT_21_CLASSES.index("table")
    txt_id = UZHI_LAYOUT_21_CLASSES.index("text")
    img_id = UZHI_LAYOUT_21_CLASSES.index("image")

    # 5 queries:
    #  q0: equation (0.90) & q1: equation_block (0.75) overlapping IoU ~0.60 -> same canon_cls -> merge to 1!
    #  q2: table (0.92) & q3: text (0.80) fully inside q2 (IoA=1.0, prio 2<=5) -> text suppressed!
    #  q4: image (0.95) containing a smaller table? Put image separate from q2, test non-overlapping table survives
    q_n = 5
    logits = np.full((1, q_n, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    specs = [
        (eq_id, 0.90, (0.10, 0.05, 0.80, 0.15)),
        (eqb_id, 0.75, (0.12, 0.06, 0.78, 0.17)),  # IoU ~0.65 with q0, different raw_cls, same canon_cls
        (tbl_id, 0.92, (0.10, 0.25, 0.90, 0.60)),
        (txt_id, 0.80, (0.15, 0.30, 0.50, 0.40)),  # inside table -> dropped via prio 2 <= 5
        (img_id, 0.95, (0.05, 0.65, 0.95, 0.95)),  # outer image
    ]
    quads = np.zeros((1, q_n, 8), dtype=np.float32)
    for i, (cid, p, box) in enumerate(specs):
        logits[0, i, cid] = float(np.log(p / (1.0 - p)))
        quads[0, i] = _make_quad(*box)

    g = np.zeros((1, q_n, q_n), dtype=np.float32)
    s = np.zeros((1, q_n, q_n), dtype=np.float32)
    # dv[0] = 5.1137 -> raw roll = 178.98 deg (v2.0 fused 180-deg CCW quadrant + -1.02 deg residual!)
    d = np.array([[5.1137, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    res = postprocess_uzhi_layout_v1_outputs(logits, quads, g, s, d, 1000, 1000, apply_nms=True)
    fms = res.blocks_by_category("display_formula")
    txts = res.blocks_by_category("text")
    tbls = res.blocks_by_category("table")
    assert len(fms) == 1
    assert len(txts) == 0
    assert len(tbls) == 1
    assert abs(res.deform.roll_deg - 178.9795) < 0.02
    assert res.deform.quadrant_deg == 180
    assert abs(res.deform.quadrant_prob - 0.95) < 1e-5
    assert res.deform.needs_90_rotation()
    assert not res.deform.needs_skew_correction()


def test_connected_component_d2ro_prevents_two_column_interleaving() -> None:
    """Two-column chains (0->1->2) and (3->4->5) stay contiguous instead of interleaving."""
    # Col 1: 0->1->2; Col 2: 3->4->5.
    # Global precedence favors Col 1 overall, except node 3 (top of col 2) has slightly higher
    # Copeland score than node 2 (bottom of col 1) — flat Kahn would interleave [0, 1, 3, 2, 4, 5],
    # while connected-component D2RO keeps [0, 1, 2, 3, 4, 5] strictly contiguous!
    g = np.array(
        [
            [0.0, 4.0, 4.0, 3.0, 3.0, 3.0],
            [-4.0, 0.0, 4.0, 1.0, 2.0, 3.0],
            [-4.0, -4.0, 0.0, -2.0, 1.0, 2.0],
            [-3.0, -1.0, 2.0, 0.0, 4.0, 4.0],
            [-3.0, -2.0, -1.0, -4.0, 0.0, 4.0],
            [-3.0, -3.0, -2.0, -4.0, -4.0, 0.0],
        ],
        dtype=np.float32,
    )
    s = np.full((6, 6), -9.0, dtype=np.float32)
    s[0, 1] = 5.0
    s[1, 2] = 5.0
    s[3, 4] = 5.0
    s[4, 5] = 5.0
    ties = [(0.1, 0.1, 0), (0.4, 0.1, 1), (0.8, 0.1, 2), (0.1, 0.6, 3), (0.4, 0.6, 4), (0.8, 0.6, 5)]
    assert decode_uzhi_d2ro_order(g, s, ties) == [0, 1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Track 1b Fix 3: UVDoc Uzhi-Layout Parity Fix (Zero PPv4 Regression)
# ---------------------------------------------------------------------------


def test_uvdoc_extract_counts_and_gate_parity_without_ppv4_regression() -> None:
    im = _make_camera_noisy_image()
    try:
        # 1) _extract_layout_counts recognizes Uzhi native `equation` & `equation_block` labels
        uz_fm_blocks = [
            PPDocLayoutV4Block("display_formula", 0.90, _make_tilted_quad_px(30, 50 + 80 * i, 200, 30, 0.5), i, label="equation")
            for i in range(3)
        ] + [
            PPDocLayoutV4Block("display_formula", 0.88, _make_tilted_quad_px(30, 300, 200, 40, 2.0), 3, label="equation_block")
        ]
        uz_fm_layout = LayoutPageResult(
            blocks=uz_fm_blocks,
            deform=DeformPrediction(roll_deg=0.4, quadrant_prob=0.0, shear_deg=0.02, keystone_h=0.002, keystone_v=0.001),
            image_width=im.width,
            image_height=im.height,
        )
        nt, nf = _extract_layout_counts(uz_fm_layout)
        assert nt == 0 and nf == 4
        dec_fm = evaluate_uvdoc_gate(im, layout_result=uz_fm_layout)
        assert dec_fm.should_unwarp is False
        assert dec_fm.reason == "formula_dense_zero_table_guard"
        assert dec_fm.layout_formula_count == 4

        # 2) Uzhi quad corner jitter (~4.0 deg) on flat page does NOT false-trigger UVDoc,
        #    while PPv4 (quadrant_prob=1.0) with 4.0 deg angle range STILL triggers geo_3d_deform!
        angles = [-2.0, -1.8, 0.0, 1.9, 2.1]
        uz_flat_blocks = [
            PPDocLayoutV4Block("text", 0.92, _make_tilted_quad_px(30, 40 + 60 * i, 220, 30, a), i, label="text")
            for i, a in enumerate(angles)
        ]
        uz_flat_layout = LayoutPageResult(
            blocks=uz_flat_blocks,
            deform=DeformPrediction(roll_deg=0.31, quadrant_prob=0.0, shear_deg=0.05, keystone_h=-0.0006, keystone_v=-0.0002),
            image_width=im.width,
            image_height=im.height,
        )
        dec_uz_flat = evaluate_uvdoc_gate(im, layout_result=uz_flat_layout)
        assert dec_uz_flat.should_unwarp is False

        pp_tilted_layout = LayoutPageResult(
            blocks=uz_flat_blocks,
            deform=DeformPrediction(roll_deg=0.31, quadrant_prob=1.0, shear_deg=0.05, keystone_h=-0.0006, keystone_v=-0.0002),
            image_width=im.width,
            image_height=im.height,
        )
        dec_pp_tilted = evaluate_uvdoc_gate(im, layout_result=pp_tilted_layout)
        assert dec_pp_tilted.should_unwarp is True
        assert dec_pp_tilted.reason == "geo_3d_deform"

        # 3) Skewed page under Uzhi (roll=2.2, dead shear=0.1, ang_rng=9.5 deg) prefers rigid deskew
        skew_angles = [-4.5, -2.0, 0.0, 3.0, 5.5]
        uz_skew_blocks = [
            PPDocLayoutV4Block("table", 0.90, _make_tilted_quad_px(30, 40 + 60 * i, 220, 30, a), i, label="table")
            for i, a in enumerate(skew_angles)
        ]
        uz_skew_layout = LayoutPageResult(
            blocks=uz_skew_blocks,
            deform=DeformPrediction(roll_deg=2.17, quadrant_prob=0.0, shear_deg=0.17, keystone_h=0.007, keystone_v=0.005),
            image_width=im.width,
            image_height=im.height,
        )
        dec_uz_skew = evaluate_uvdoc_gate(im, layout_result=uz_skew_layout)
        assert dec_uz_skew.should_unwarp is False
        assert dec_uz_skew.reason == "rigid_skew_prefer_deskew"
    finally:
        im.close()


# ---------------------------------------------------------------------------
# Track 1b Fix 4: Guarded P7 Zero-Table Flatten under Uzhi-Layout
# ---------------------------------------------------------------------------


def test_guarded_p7_flattens_spurious_table_on_low_conf_uzhi_noise_and_keeps_real_table() -> None:
    spurious_md = "Intro.\n\n<table><tr><td>Item</td><td>Val</td></tr><tr><td>A</td><td>1</td></tr></table>\n"
    low_noise_blocks = [
        PPDocLayoutV4Block("text", 0.95, ((10, 10), (500, 10), (500, 50), (10, 50)), 0, label="text"),
        PPDocLayoutV4Block("table", 0.34, ((10, 80), (500, 80), (500, 200), (10, 200)), 1, label="table"),
    ]
    real_tbl_blocks = [
        PPDocLayoutV4Block("table", 0.85, ((10, 80), (500, 80), (500, 200), (10, 200)), 0, label="table"),
    ]

    # Direct helper with min_table_conf=0.45 flattens spurious table when max table conf < 0.45
    flat_md, n_flat = flatten_zero_table_page_spurious_tables(spurious_md, low_noise_blocks, min_table_conf=0.45)
    assert n_flat == 1 and "<table" not in flat_md and "Item Val" in flat_md

    # Default min_table_conf=0.0 (PPv4 behavior) stays unchanged when any table block exists
    unchanged_pp, n_pp = flatten_zero_table_page_spurious_tables(spurious_md, low_noise_blocks)
    assert n_pp == 0 and unchanged_pp == spurious_md

    # Default uzhi_layout_v1 enables guarded callout-only P7 (protects real 2-col borderless tables
    # even at conf=0.34, while opt-in p7_uzhi_callout_only_mode=False flattens conf=0.34 < 0.38 and keeps conf=0.85)
    eng_default = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _m: spurious_md,
        config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", enable_layout_sidecar=True),
    )
    ev0: list[dict[str, Any]] = []
    out0 = eng_default._apply_zero_latency_pillars(spurious_md, LayoutPageResult(blocks=low_noise_blocks), ev0)
    assert "<table" in out0

    eng = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _m: spurious_md,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v1",
            enable_layout_sidecar=True,
            p7_allow_under_uzhi_layout=True,
            p7_uzhi_min_table_conf=0.38,
            p7_uzhi_callout_only_mode=False,
        ),
    )
    ev1: list[dict[str, Any]] = []
    out1 = eng._apply_zero_latency_pillars(spurious_md, LayoutPageResult(blocks=low_noise_blocks), ev1)
    assert "<table" not in out1
    assert any(e.get("pillar") == "p7_zero_table_flatten" for e in ev1)

    ev2: list[dict[str, Any]] = []
    out2 = eng._apply_zero_latency_pillars(spurious_md, LayoutPageResult(blocks=real_tbl_blocks), ev2)
    assert "<table" in out2


# ---------------------------------------------------------------------------
# Track 1b Fix 5: Stage 4B Bleed/Col0/Partial-Pair & Stage 4C Non-1to1 Guards
# ---------------------------------------------------------------------------


def test_stage4b_bleed_and_col0_clip_guards() -> None:
    outside_prose = "1. 投资建议的比较标准\n\n投资评级分为股票评级和行业评级，以报告发布后的6个月内的市场表现为比较标准。\n"
    v1_tbl = (
        "<table><tr><td></td><td>评级</td><td>说明</td></tr>"
        "<tr><td rowspan='2'>股票投资评级</td><td>买入</td><td>相对沪深300指数涨幅15%以上</td></tr>"
        "<tr><td>增持</td><td>相对沪深300指数涨幅5%-15%</td></tr></table>"
    )
    bleed_tbl = (
        "<table><tr><td>1. 投资建议的比较标准</td><td>评级</td><td>说明</td></tr>"
        "<tr><td rowspan='2'>投资评级分为股票评级和行业评级，以报告发布后的6个月内的市场表现为比较标准</td>"
        "<td>买入</td><td>相对沪深300指数涨幅15%以上</td></tr>"
        "<tr><td>增持</td><td>相对沪深300指数涨幅5%-15%</td></tr></table>"
    )
    ok_b, why_b = check_stage4b_bbox_bleed_and_col0_clip(v1_tbl, bleed_tbl, outside_prose)
    assert not ok_b and why_b == "reject_G4_outside_prose_bleed"

    # Severe col-0 truncation (>40% col-0 text vanished from healthy Stage-1 table)
    v1_col0 = (
        "<table><tr><td>端对端数字平台</td><td>发票业务</td><td>自动导入分类</td></tr>"
        "<tr><td>供应链金融</td><td>应收账款</td><td>在线融资审批</td></tr>"
        "<tr><td>财资管理系统</td><td>资金归集</td><td>多银行直连</td></tr></table>"
    )
    clipped_col0 = (
        "<table><tr><td>发票业务</td><td>自动导入分类</td></tr>"
        "<tr><td>应收账款</td><td>在线融资审批</td></tr>"
        "<tr><td>资金归集</td><td>多银行直连</td></tr></table>"
    )
    ok_c, why_c = check_stage4b_bbox_bleed_and_col0_clip(v1_col0, clipped_col0, "")
    assert not ok_c and why_c == "reject_G4_col0_truncation"

    # Legitimate colspan consolidation passes cleanly
    clean_upgrade = (
        "<table><tr><td>主要财务指标</td><td>2022A</td><td>2023E</td></tr>"
        "<tr><td colspan='3'>每股指标（元）</td></tr>"
        "<tr><td>EPS</td><td>1.20</td><td>1.50</td></tr></table>"
    )
    v1_unmerged = (
        "<table><tr><td>主要财务指标</td><td>2022A</td><td>2023E</td></tr>"
        "<tr><td>每股指标（元）</td><td></td><td></td></tr>"
        "<tr><td>EPS</td><td>1.20</td><td>1.50</td></tr></table>"
    )
    ok_u, why_u = check_stage4b_bbox_bleed_and_col0_clip(v1_unmerged, clean_upgrade, "财务摘要报告")
    assert ok_u and why_u == "ok"


def test_stage4b_partial_page_pairing_rescues_section_divider_when_counts_differ() -> None:
    v1_t0 = (
        "<table><tr><td>指标</td><td>2022A</td><td>2023E</td><td>2024E</td></tr>"
        "<tr><td>利润表</td><td></td><td></td><td></td></tr>"
        "<tr><td>营收</td><td>100</td><td>120</td><td>140</td></tr>"
        "<tr><td>毛利</td><td>40</td><td>50</td><td>60</td></tr>"
        "<tr><td>净利</td><td>10</td><td>15</td><td>20</td></tr>"
        "<tr><td>每股指标（元）</td><td></td><td></td><td></td></tr>"
        "<tr><td>EPS</td><td>1.0</td><td>1.5</td><td>2.0</td></tr></table>"
    )
    v1_t1 = (
        "<table><tr><td>比率</td><td>2022A</td><td>2023E</td></tr>"
        "<tr><td>ROE</td><td>12%</td><td>15%</td></tr></table>"
    )
    repaired_t0 = (
        "<table><tr><td>指标</td><td>2022A</td><td>2023E</td><td>2024E</td></tr>"
        "<tr><td colspan='4'>利润表</td></tr>"
        "<tr><td>营收</td><td>100</td><td>120</td><td>140</td></tr>"
        "<tr><td>毛利</td><td>40</td><td>50</td><td>60</td></tr>"
        "<tr><td>净利</td><td>10</td><td>15</td><td>20</td></tr>"
        "<tr><td colspan='4'>每股指标（元）</td></tr>"
        "<tr><td>EPS</td><td>1.0</td><td>1.5</td><td>2.0</td></tr></table>"
    )
    cur_md = f"Header\n\n{v1_t0}\n\n{v1_t1}\n"
    layout = LayoutPageResult(
        blocks=[PPDocLayoutV4Block("table", 0.91, ((40, 60), (600, 60), (600, 350), (40, 350)), 0, label="table")],
        image_width=800,
        image_height=1000,
    )

    async def fake_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return repaired_t0

    def fake_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.48,
                "cand_rb": 0.72,
                "rb_delta": 0.24,
                "raw_rb_delta": 0.20,
                "v1_topo": 0.50,
                "cand_topo": 0.80,
                "delta_topo": 0.30,
                "v1_hyb": 0.45,
                "cand_hyb": 0.75,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
                "cand_span_balance_ok": True,
                "v1_struct_factor": 0.90,
                "cand_struct_factor": 1.0,
            }
            for _ in cands
        ]

    img = Image.new("RGB", (800, 1000), (255, 255, 255))
    events: list[dict[str, Any]] = []
    try:
        out_md, _calls = asyncio.run(
            run_v150_renderback_table_rescue(
                img,
                cur_md,
                layout,
                fake_vlm,
                events,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=False,
            )
        )
        assert 'colspan="4"' in out_md or "colspan='4'" in out_md
        assert v1_t1 in out_md

        # Negative guard: mismatched crop table (low token F1) MUST be rejected under partial pairing!
        wrong_tbl = (
            "<table><tr><td>City</td><td>Pop</td><td>Area</td><td>GDP</td></tr>"
            "<tr><td colspan='4'>Region A</td></tr>"
            "<tr><td>Alpha</td><td>999</td><td>888</td><td>777</td></tr>"
            "<tr><td>Beta</td><td>666</td><td>555</td><td>444</td></tr>"
            "<tr><td>Gamma</td><td>333</td><td>222</td><td>111</td></tr>"
            "<tr><td colspan='4'>Region B</td></tr>"
            "<tr><td>Delta</td><td>9</td><td>8</td><td>7</td></tr></table>"
        )

        async def wrong_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
            return wrong_tbl

        # Negative guard: mismatched crop table (low token F1) MUST NEVER overwrite existing v1_t0/v1_t1!
        ev_bad: list[dict[str, Any]] = []
        out_bad, _ = asyncio.run(
            run_v150_renderback_table_rescue(
                img,
                cur_md,
                layout,
                wrong_vlm,
                ev_bad,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=False,
            )
        )
        assert v1_t0 in out_bad and v1_t1 in out_bad
        assert not any(e.get("pillar") == "v150_renderback_bestof4_table" and e.get("accepted") for e in ev_bad)

        # Below v3.1.8+ omitted-table high-conf gate (0.85), mismatched box leaves markdown completely unchanged
        layout_mid = LayoutPageResult(
            blocks=[PPDocLayoutV4Block("table", 0.72, ((40, 60), (600, 60), (600, 350), (40, 350)), 0, label="table")],
            image_width=800,
            image_height=1000,
        )
        ev_bad_mid: list[dict[str, Any]] = []
        out_bad_mid, _ = asyncio.run(
            run_v150_renderback_table_rescue(
                img,
                cur_md,
                layout_mid,
                wrong_vlm,
                ev_bad_mid,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=False,
            )
        )
        assert out_bad_mid == cur_md
    finally:
        img.close()


def test_stage4c_non_1to1_low_sim_guard_and_heading_bleed_veto() -> None:
    # 1) Bold heading bleed inside formula (e.g. `\mathbf{E i g e n v a l u e t e s t}`) is vetoed
    v1_tex = r"\lambda_1 = 2 - \sqrt{2}, \quad \lambda_2 = 2, \quad \lambda_3 = 2 + \sqrt{2}."
    bleed_tex = r"\mathbf{E i g e n v a l u e t e s t} \qquad \lambda_1 = 2 - \sqrt{2}, \quad \lambda_2 = 2, \quad \lambda_3 = 2 + \sqrt{2}."
    rb_v1 = FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.50, aspect_log_err=0.20)
    rb_c = FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.80, aspect_log_err=0.05)
    ok_h, why_h, _, _ = select_and_evaluate_formula_bestofn(
        v1_latex=v1_tex,
        rb_v1=rb_v1,
        candidates=[("v0", bleed_tex, rb_c), ("v1", bleed_tex, rb_c)],
    )
    assert not ok_h and why_h == "reject_G4_heading_prose_bleed"

    # 2) Non-1to1 formula rescue MUST reject mispaired different equation even when v1 fails pdflatex
    cur_md = "Intro.\n\n$$ & -\\phi(\\left(\\sum_{i=2}^{p+1} x_i f_i) $$\n"
    layout = LayoutPageResult(
        blocks=[
            PPDocLayoutV4Block("display_formula", 0.90, ((50, 80), (500, 80), (500, 140), (50, 140)), 0, label="equation"),
            PPDocLayoutV4Block("display_formula", 0.88, ((50, 160), (500, 160), (500, 220), (50, 220)), 1, label="equation"),
        ],
        image_width=600,
        image_height=400,
    )
    wrong_eq = r"\int_{0}^{\infty} e^{-t^2} \cos(\omega t) \, dt = \frac{\sqrt{\pi}}{2} e^{-\omega^2/4}"

    async def fake_fm_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return f"$$ {wrong_eq} $$"

    fake_ink = np.ones((40, 120), dtype=np.float32)

    def fake_renderer(tex: str) -> tuple[bool, int, Any | None, list[str]]:
        if tex.strip().startswith("&"):
            return False, 1, None, ["compile_failed"]
        return True, 0, fake_ink, []

    img = Image.new("RGB", (600, 400), (255, 255, 255))
    events: list[dict[str, Any]] = []
    try:
        out_md, _calls = asyncio.run(
            run_v150_formula_visual_rescue(
                img,
                cur_md,
                layout,
                fake_fm_vlm,
                events,
                formula_renderer=fake_renderer,
            )
        )
    finally:
        img.close()
    assert wrong_eq not in out_md
    assert any("reject_G4_non_1to1_low_token_sim" in str(e.get("reason", "")) for e in events)


# ---------------------------------------------------------------------------
# Track 1c: Roll-Gated Strict-Priority Cross-Class NMS & D2RO T=3.0 Parity
# ---------------------------------------------------------------------------


def test_track1c_nms_roll_gate_and_strict_priority_preserves_tilted_and_equal_prio_blocks() -> None:
    tbl_id = UZHI_LAYOUT_21_CLASSES.index("table")
    txt_id = UZHI_LAYOUT_21_CLASSES.index("text")
    tit_id = UZHI_LAYOUT_21_CLASSES.index("title")
    eq_id = UZHI_LAYOUT_21_CLASSES.index("equation")

    # 4 queries:
    #  q0: table (prio=5, conf=0.92)
    #  q1: text strictly inside q0 (prio=2 < 5, IoA=1.0, IoU ~0.10)
    #  q2: outer text (prio=2, conf=0.90)
    #  q3: title strictly inside q2 (prio=2 == 2, IoA=1.0, IoU ~0.12)
    q_n = 4
    logits = np.full((1, q_n, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    specs = [
        (tbl_id, 0.92, (0.10, 0.05, 0.90, 0.45)),
        (txt_id, 0.80, (0.15, 0.10, 0.45, 0.20)),
        (txt_id, 0.90, (0.10, 0.55, 0.90, 0.95)),
        (tit_id, 0.82, (0.15, 0.60, 0.50, 0.70)),
    ]
    quads = np.zeros((1, q_n, 8), dtype=np.float32)
    for i, (cid, p, box) in enumerate(specs):
        logits[0, i, cid] = float(np.log(p / (1.0 - p)))
        quads[0, i] = _make_quad(*box)
    g = np.zeros((1, q_n, q_n), dtype=np.float32)
    s = np.zeros((1, q_n, q_n), dtype=np.float32)

    # 1) Near-upright (roll=0.5 deg < 5.0): strict prio 2 < 5 drops text inside table,
    #    while equal prio (title prio=2 inside text prio=2) MUST survive!
    d_upright = np.array([[0.5 / 35.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    res_up = postprocess_uzhi_layout_v1_outputs(logits, quads, g, s, d_upright, 1000, 1000, apply_nms=True)
    assert len(res_up.blocks_by_category("table")) == 1
    assert len(res_up.blocks_by_category("text")) == 1  # q1 dropped, q2 kept
    assert len(res_up.blocks_by_category("paragraph_title")) == 1  # equal-prio q3 kept!

    # 2) Tilted WILD page (roll=12.0 deg >= 5.0): cross-class AABB IoA suppression is disabled
    #    so BOTH q1 (text near tilted table) and q3 (title) survive!
    d_tilted = np.array([[12.0 / 35.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    res_tilt = postprocess_uzhi_layout_v1_outputs(logits, quads, g, s, d_tilted, 1000, 1000, apply_nms=True)
    assert len(res_tilt.blocks_by_category("table")) == 1
    assert len(res_tilt.blocks_by_category("text")) == 2  # q1 survives on tilted page!
    assert len(res_tilt.blocks_by_category("paragraph_title")) == 1

    # 3) Same-class non-table IoU=0.47 (<0.50) survives (recovers adjacent WILD equations)
    logits_eq = np.full((1, 2, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    logits_eq[0, 0, eq_id] = float(np.log(0.90 / 0.10))
    logits_eq[0, 1, eq_id] = float(np.log(0.85 / 0.15))
    # Two equal boxes shifted horizontally so IoU = (0.32)/(0.68) = 0.4706 (< 0.50, IoA = 0.64 < 0.85)
    quads_eq = np.array([[_make_quad(0.10, 0.10, 0.60, 0.20), _make_quad(0.28, 0.10, 0.78, 0.20)]], dtype=np.float32)
    res_eq = postprocess_uzhi_layout_v1_outputs(
        logits_eq, quads_eq, np.zeros((1, 2, 2), dtype=np.float32), np.zeros((1, 2, 2), dtype=np.float32), d_tilted, 1000, 1000, apply_nms=True
    )
    assert len(res_eq.blocks_by_category("display_formula")) == 2


def test_track1c_d2ro_succ_logit_thresh_3_filters_noisy_edges_while_ppv4_default_unchanged() -> None:
    """decode_uzhi_d2ro_order defaults to succ_logit_thresh=3.0; pp_doclayout_v4 default stays 0.0."""
    # Node 0 -> Node 1 has strong global order [0, 1, 2], except a noisy weak succ edge 0->2 (logit=1.5)
    # with g[0,2]>0 would wrongly chain [0, 2] ahead of 1 when T=0.0, whereas T=3.0 ignores logit=1.5
    # and recovers exact global order [0, 1, 2]!
    g = np.array(
        [
            [0.0, 4.0, 4.0],
            [-4.0, 0.0, 4.0],
            [-4.0, -4.0, 0.0],
        ],
        dtype=np.float32,
    )
    s = np.array(
        [
            [-9.0, -9.0, 1.5],  # weak noisy edge 0 -> 2 (below T=3.0, above T=0.0)
            [-9.0, -9.0, -9.0],
            [-9.0, -9.0, -9.0],
        ],
        dtype=np.float32,
    )
    ties = [(0.1, 0.1, 0), (0.4, 0.1, 1), (0.8, 0.1, 2)]
    # Uzhi default T=3.0 ignores noisy 1.5 edge -> [0, 1, 2]
    assert decode_uzhi_d2ro_order(g, s, ties) == [0, 1, 2]
    # PP-DocLayoutV4 default T=0.0 unchanged -> chains 0->2 as component [0, 2] before [1]
    assert decode_d2ro_order(g, s, ties) == [0, 2, 1]


# ---------------------------------------------------------------------------
# Track 1d: P7 15-Row Parity, Extreme CJK Prose-Math Unwrap, P5 Proof/Rubric Veto, P1 has_tbls Conf Gate
# ---------------------------------------------------------------------------


def test_track1d_fix_a_p7_flattens_12_row_spurious_table_under_uzhi_layout() -> None:
    """Fix A: Uzhi-Layout P7 uses full zero_table_max_rows=15 when max table conf < 0.45."""
    rows = "".join(f"<tr><td>Row {i}</td><td>Email note content {i}</td></tr>" for i in range(12))
    md = f"Part 8 Practice\n\n<table>{rows}</table>\n\nBye for now!\n"
    low_conf_tbl = PPDocLayoutV4Block(
        category="table",
        confidence=0.325,
        polygon=((50.0, 200.0), (550.0, 200.0), (550.0, 500.0), (50.0, 500.0)),
        reading_order_rank=1,
        label="table",
    )
    layout_low = LayoutPageResult(blocks=(low_conf_tbl,), image_width=600, image_height=800)

    async def dummy_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return ""

    eng = AdaptiveHybrid1p5Engine(
        dummy_vlm,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v1",
            p7_allow_under_uzhi_layout=True,
            p7_uzhi_min_table_conf=0.38,
            p7_uzhi_callout_only_mode=False,
        ),
    )
    events: list[dict[str, Any]] = []
    out_low = eng._apply_zero_latency_pillars(md, layout_low, events)
    assert "<table>" not in out_low
    assert "Email note content 11" in out_low
    assert any(e.get("pillar") == "p7_zero_table_flatten" for e in events)

    # Real table with conf >= 0.45 remains protected
    hi_conf_tbl = PPDocLayoutV4Block(
        category="table",
        confidence=0.72,
        polygon=((50.0, 200.0), (550.0, 200.0), (550.0, 500.0), (50.0, 500.0)),
        reading_order_rank=1,
        label="table",
    )
    layout_hi = LayoutPageResult(blocks=(hi_conf_tbl,), image_width=600, image_height=800)
    out_hi = eng._apply_zero_latency_pillars(md, layout_hi, [])
    assert "<table>" in out_hi


def test_track1d_fix_b_unwrap_extreme_cjk_prose_trapped_math_even_when_pp_fm_nonzero() -> None:
    """Fix B: Extreme CJK prose-trapped $$...$$ blocks (len>=450, cjk>=35) unwrap even when pp_fm_count > 0."""
    giant_prose_body = (
        r" \left\{\begin{aligned}"
        r"&(1)\text{ 卡形式：对称轴 } x=p \text{，对称中心 } (t,0) \Rightarrow \text{当函数满足该条件时可得周期关系，}"
        r"\\&(2)\text{ 证明过程如下：由题意可知函数在区间内单调递增且连续可导，根据对称性可直接推导出如下结论：}"
        r"\\&(3)\text{ 代入边界条件并化简得到最终通项表达式，注意区分奇偶性与定义域限制，避免漏解或增根。}"
        r"\\&(4)\text{ 综合上述所有步骤，我们可以得到完整的解析式与对应图像特征，题目要求的所有条件均已验证完毕，}"
        r"\\&(5)\text{ 进一步结合单调区间、极值点分布与零点存在性定理，逐项核对题干给出的充分必要条件与约束范围，}"
        r"\\&(6)\text{ 最后在坐标系中画出周期与对称轴对应的草图，验证端点函数值及导数符号变化完全一致无误，}"
        r"\text{因此最终答案为区间端点处的极值点集合，其中参数满足 } a > 0, b \in \mathbb{R}, f(x+2T)=f(x)."
        r"\end{aligned}\right. "
    )
    assert len(giant_prose_body) >= 450
    normal_math_body = r"\int_{0}^{\infty} e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2} \quad (\text{高斯积分})"
    md = f"Header\n\n$${giant_prose_body}$$\n\n$${normal_math_body}$$\n"

    out, changed = unwrap_prose_trapped_display_math(md, pp_fm_count=8)
    assert changed == 1
    assert "卡形式：对称轴" in out
    assert f"$${normal_math_body}$$" in out  # legitimate formula with short CJK note stays untouched


def test_track1d_fix_c_p5_vetoes_geometry_proof_steps_and_grading_rubric_lines() -> None:
    """Fix C: P5 vetoes \\because/\\therefore proof narrative lines and grading-rubric …… N lines."""
    pp_fms = [
        PPDocLayoutV4Block(
            category="display_formula",
            label="equation",
            confidence=0.92,
            polygon=((50.0, 100.0 * i), (400.0, 100.0 * i), (400.0, 100.0 * i + 40.0), (50.0, 100.0 * i + 40.0)),
            reading_order_rank=i,
        )
        for i in range(6)
    ]
    md = "\n\n".join(
        [
            "证明：",
            r"$\because AD \perp BC, \therefore AD \perp DE.$",
            r"$\therefore A'D \perp DE.$",
            r"∴ $DG \perp EF$ …… 1",
            r"$= \frac{1}{3} \times 2\sqrt{3} \times \sqrt{3} + \frac{1}{3} \times \sqrt{3} \times \sqrt{3}$ …… 12",
            r"$\frac{x^2}{a^2} + \frac{y^2}{b^2} = 1$",
            r"$\frac{x^2}{b^2} + \frac{y^2}{a^2} = 1$",
        ]
    )
    out, promoted, _ = restore_display_formula_delimiters(
        md,
        pp_fms,
        pp_max_conf_thresh=0.65,
        allow_mixed_standalone_fallback=True,
    )
    # Only the 2 legitimate standalone equations are promoted; all 4 proof/rubric lines stay inline
    assert promoted == 2
    assert r"$$ \frac{x^2}{a^2} + \frac{y^2}{b^2} = 1 $$" in out
    assert r"$$ \because" not in out
    assert r"$$ \therefore" not in out
    assert "…… 12" not in out.split("$$")[1]


def test_track1d_fix_d_p1_loop_clusters_filters_low_conf_uzhi_table_boxes() -> None:
    """Fix D: _run_p1_loop d2ro clusters flattens spurious VLM tables under Uzhi when layout table conf < 0.45."""
    # Build >= 8 reading blocks forming 2 distinct clusters + 1 low-conf noise table (0.34 < 0.45)
    blocks: list[PPDocLayoutV4Block] = []
    for i in range(5):
        y = 40.0 + i * 70.0
        blocks.append(
            PPDocLayoutV4Block(
                category="text",
                confidence=0.90,
                polygon=((20.0, y), (260.0, y), (260.0, y + 50.0), (20.0, y + 50.0)),
                reading_order_rank=i,
                label="text",
            )
        )
    for i in range(5):
        y = 40.0 + i * 70.0
        blocks.append(
            PPDocLayoutV4Block(
                category="text",
                confidence=0.90,
                polygon=((340.0, y), (580.0, y), (580.0, y + 50.0), (340.0, y + 50.0)),
                reading_order_rank=5 + i,
                label="text",
            )
        )
    blocks.append(
        PPDocLayoutV4Block(
            category="table",
            confidence=0.34,
            polygon=((340.0, 420.0), (580.0, 420.0), (580.0, 520.0), (340.0, 520.0)),
            reading_order_rank=10,
            label="table",
        )
    )
    layout = LayoutPageResult(blocks=tuple(blocks), image_width=600, image_height=800)
    img = Image.new("RGB", (600, 800), (255, 255, 255))

    async def fake_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return "<table><tr><td>Col A</td><td>Col B</td></tr><tr><td>News 1</td><td>News 2</td></tr></table>"

    try:
        # Under uzhi_layout_v1: 0.34 < 0.45 -> has_tbls=False -> spurious VLM table is flattened!
        eng_uz = AdaptiveHybrid1p5Engine(
            fake_vlm,
            config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", loop_dense_min_blocks=8),
        )
        out_uz, _ = asyncio.run(eng_uz._run_p1_loop(img, "<table>unclosed", layout, [], finish_reason="length"))
        assert "<table>" not in out_uz
        assert "News 1" in out_uz

        # Under pp_doclayout_v4: bit-for-bit unchanged (any table box sets has_tbls=True)
        eng_pp = AdaptiveHybrid1p5Engine(
            fake_vlm,
            config=AdaptiveHybridConfig(layout_backend="pp_doclayout_v4", loop_dense_min_blocks=8),
        )
        out_pp, _ = asyncio.run(eng_pp._run_p1_loop(img, "<table>unclosed", layout, [], finish_reason="length"))
        assert "<table>" in out_pp
    finally:
        img.close()


# ---------------------------------------------------------------------------
# Track 1e: P7 0.38+Pre-UVDoc Guard, Stage-4B Row-Growth+LaTeX Bleed Guard, UVDoc Curvature Veto
# ---------------------------------------------------------------------------


def test_track1e_fix1_p7_protects_0p416_and_pre_uvdoc_table_while_flattening_0p325() -> None:
    """Fix 1: P7 threshold=0.38 + pre_uvdoc_max_tbl_conf protects handwritten tables while flattening 0.325 noise."""
    md = "<table><tr><td>灾害类型</td><td>危害</td><td>成因</td><td>措施</td></tr><tr><td>洪涝</td><td>损失</td><td>暴雨</td><td>治理</td></tr></table>\n"

    async def dummy_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return ""

    eng = AdaptiveHybrid1p5Engine(
        dummy_vlm,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v1",
            p7_allow_under_uzhi_layout=True,
            p7_uzhi_min_table_conf=0.38,
            p7_uzhi_callout_only_mode=False,
        ),
    )

    # 1) Post-UVDoc table at 0.416 >= 0.38 is protected (notes_96 pattern)
    blk_416 = PPDocLayoutV4Block("table", 0.416, ((40, 100), (560, 100), (560, 500), (40, 500)), 0, label="table")
    out_416 = eng._apply_zero_latency_pillars(md, LayoutPageResult(blocks=(blk_416,), image_width=600, image_height=800), [])
    assert "<table>" in out_416

    # 2) Even if post-UVDoc drops to 0.0 (only text blocks), pre_uvdoc_max_tbl_conf=0.942 protects the real table!
    blk_txt = PPDocLayoutV4Block("text", 0.90, ((40, 40), (560, 40), (560, 90), (40, 90)), 0, label="text")
    out_pre = eng._apply_zero_latency_pillars(
        md,
        LayoutPageResult(blocks=(blk_txt,), image_width=600, image_height=800),
        [],
        pre_uvdoc_max_tbl_conf=0.942,
    )
    assert "<table>" in out_pre

    # 3) Genuine low-conf spurious table (0.325 < 0.38, pre_uvdoc=0.0) still flattens cleanly (KET_003 pattern)
    blk_325 = PPDocLayoutV4Block("table", 0.325, ((40, 100), (560, 100), (560, 500), (40, 500)), 0, label="table")
    out_325 = eng._apply_zero_latency_pillars(md, LayoutPageResult(blocks=(blk_325,), image_width=600, image_height=800), [])
    assert "<table>" not in out_325


def test_track1e_fix2_stage4b_bleed_guard_allows_same_row_math_recovery_and_catches_prose_bleed() -> None:
    """Fix 2: LaTeX-stripped + row-growth bleed guard accepts ceat_3 math recovery while catching eastmoney bleed."""
    outside_prose = (
        r"The transport equation uses $\frac{\partial \rho}{\partial t} + \frac{\partial u}{\partial x} = 0$. "
        "公司核心盈利预测与估值分析表明营业收入保持稳健增长趋势且毛利率持续改善现金流充裕资产负债结构健康。"
    )
    # 1) Same-row (5 -> 5) scientific table recovering missing LaTeX math cells (\frac, \partial): MUST PASS!
    v1_sci = (
        "<table>"
        "<tr><td>Eq</td><td>Term</td></tr>"
        "<tr><td>1</td><td>$a$</td></tr>"
        "<tr><td>2</td><td>$b$</td></tr>"
        "<tr><td>3</td><td>$c$</td></tr>"
        "<tr><td>4</td><td>$d$</td></tr>"
        "</table>"
    )
    cand_sci = (
        "<table>"
        "<tr><td>Eq</td><td>Term</td></tr>"
        r"<tr><td>1</td><td>$\frac{\partial \rho}{\partial t}$</td></tr>"
        r"<tr><td>2</td><td>$\frac{\partial u}{\partial x}$</td></tr>"
        r"<tr><td>3</td><td>$\frac{\partial v}{\partial y}$</td></tr>"
        "<tr><td>4</td><td>$d$</td></tr>"
        "</table>"
    )
    ok_sci, why_sci = check_stage4b_bbox_bleed_and_col0_clip(v1_sci, cand_sci, outside_prose)
    assert ok_sci and why_sci == "ok"

    # 2) Same-row massive CJK prose bleed (eastmoney_a2542ccf pattern, >=10 added & >=6 bled & >=0.45): MUST REJECT!
    v1_fin = "<table>" + "".join(f"<tr><td>202{i}</td><td>100.{i}</td></tr>" for i in range(6)) + "</table>"
    cand_fin = (
        "<table>"
        "<tr><td>2020</td><td>100.0 公司核心盈利预测与估值分析表明营业收入保持稳健增长趋势</td></tr>"
        "<tr><td>2021</td><td>100.1 且毛利率持续改善现金流充裕资产负债结构健康</td></tr>"
        + "".join(f"<tr><td>202{i}</td><td>100.{i}</td></tr>" for i in range(2, 6))
        + "</table>"
    )
    ok_fin, why_fin = check_stage4b_bbox_bleed_and_col0_clip(v1_fin, cand_fin, outside_prose)
    assert (not ok_fin) and why_fin == "reject_G4_outside_prose_bleed"

    # 3) Extra-row prose bleed (row count grows 2 -> 3 with >=3 outside prose tokens): MUST REJECT!
    v1_small = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"
    cand_grow = (
        "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr>"
        "<tr><td>The transport equation</td><td>uses</td></tr></table>"
    )
    ok_grow, why_grow = check_stage4b_bbox_bleed_and_col0_clip(v1_small, cand_grow, outside_prose)
    assert (not ok_grow) and why_grow == "reject_G4_outside_prose_bleed"


def test_track1e_fix3_uvdoc_rigid_skew_veto_respects_uzhi_curve_amp_and_bg_luma_without_ppv4_change() -> None:
    """Fix 3: Uzhi 3D curvature (curve_amp>=0.008 or bg_luma>=75 & ang>=6) overrides rigid_skew_prefer_deskew."""
    im_flat = _make_camera_noisy_image(320, 440)
    # Build warped lighting gradient image (inner 4x4 bg_luma_range > 100)
    rng = np.random.default_rng(7)
    grad = np.linspace(75, 245, 320, dtype=np.float32)[None, :, None]
    arr_grad = np.clip(grad + rng.integers(-6, 7, size=(440, 320, 3)), 0, 255).astype(np.uint8)
    im_grad = Image.fromarray(arr_grad, mode="RGB")
    try:
        tilted_blks = [
            PPDocLayoutV4Block("table", 0.95, _make_tilted_quad_px(30, 80, 220, 120, -2.5), 0, label="table"),
            PPDocLayoutV4Block("text", 0.90, _make_tilted_quad_px(30, 240, 220, 120, 7.9), 1, label="title"),
        ]
        # 1) Rigidly skewed flat Uzhi page (curve_amp=0.0013 < 0.008, flat lighting): keeps rigid_skew_prefer_deskew!
        lay_skew = LayoutPageResult(
            blocks=tilted_blks,
            deform=DeformPrediction(
                roll_deg=2.37, quadrant_prob=0.0, shear_deg=0.14, keystone_h=0.0076, keystone_v=0.0053,
                curve_amp_x=-0.0011, curve_amp_y=-0.0013,
            ),
            image_width=im_flat.width,
            image_height=im_flat.height,
        )
        dec_skew = evaluate_uvdoc_gate(im_flat, layout_result=lay_skew)
        assert (not dec_skew.should_unwarp) and dec_skew.reason == "rigid_skew_prefer_deskew"

        # 2) Genuinely 3D-warped Uzhi page (curve_amp=0.0178 >= 0.008, PPT_Catalysis pattern): runs UVDoc!
        lay_warp = LayoutPageResult(
            blocks=tilted_blks,
            deform=DeformPrediction(
                roll_deg=-2.88, quadrant_prob=0.0, shear_deg=-0.10, keystone_h=-0.0070, keystone_v=-0.0038,
                curve_amp_x=0.0112, curve_amp_y=0.0178,
            ),
            image_width=im_flat.width,
            image_height=im_flat.height,
        )
        dec_warp = evaluate_uvdoc_gate(im_flat, layout_result=lay_warp)
        assert dec_warp.should_unwarp and dec_warp.reason == "geo_3d_deform"

        # 3) High bg_luma_range (>=75) + ang_rng >= 6.0 on Uzhi page even with small curve_amp: runs UVDoc!
        lay_grad = LayoutPageResult(
            blocks=tilted_blks,
            deform=DeformPrediction(
                roll_deg=-2.50, quadrant_prob=0.0, shear_deg=0.05, keystone_h=0.005, keystone_v=0.004,
                curve_amp_x=0.002, curve_amp_y=0.003,
            ),
            image_width=im_grad.width,
            image_height=im_grad.height,
        )
        dec_grad = evaluate_uvdoc_gate(im_grad, layout_result=lay_grad)
        assert dec_grad.should_unwarp and dec_grad.reason == "geo_3d_deform"

        # 4) PP-DocLayoutV4 (quadrant_prob>0) remains 100% unchanged (rigid_skew_max=6.0, shear>=1.8)
        pp_blks = [
            PPDocLayoutV4Block("table", 0.95, _make_tilted_quad_px(30, 80, 220, 120, -2.5), 0, label="table"),
            PPDocLayoutV4Block("text", 0.90, _make_tilted_quad_px(30, 240, 220, 120, 2.0), 1, label="text"),
        ]
        lay_pp = LayoutPageResult(
            blocks=pp_blks,
            deform=DeformPrediction(roll_deg=2.5, quadrant_prob=0.99, shear_deg=2.1, keystone_h=0.005, keystone_v=0.004),
            image_width=im_grad.width,
            image_height=im_grad.height,
        )
        dec_pp = evaluate_uvdoc_gate(im_grad, layout_result=lay_pp)
        assert (not dec_pp.should_unwarp) and dec_pp.reason == "rigid_skew_prefer_deskew"
    finally:
        im_flat.close()
        im_grad.close()


# ---------------------------------------------------------------------------
# Track 1g: Composite Table Wrapper Suppression, Sibling-Table Bleed & P3c Bleed Guard
# ---------------------------------------------------------------------------


def test_track1g_fix1_p3a_repeated_header_guard_and_horizontal_wrapper_suppression() -> None:
    """Fix 1: P3a refuses merging 2 distinct stacked tables with repeated col headers; NMS drops horizontal wrappers."""
    # 1) P3a refuses merging 2 independent financial tables (a822e4cc_2 pattern)
    tbl_a = (
        "<table>"
        "<tr><td>(百万元)</td><td>2021A</td><td>2022A</td><td>2023E</td><td>2024E</td><td>2025E</td></tr>"
        "<tr><td>主营收入</td><td>303.8</td><td>397.7</td><td>549.0</td><td>738.1</td><td>980.0</td></tr>"
        "<tr><td>净利润</td><td>81.1</td><td>140.8</td><td>188.7</td><td>247.4</td><td>322.1</td></tr>"
        "<tr><td>每股收益</td><td>0.76</td><td>1.32</td><td>1.77</td><td>2.32</td><td>3.02</td></tr>"
        "</table>"
    )
    tbl_b = (
        "<table>"
        "<tr><td>盈利和估值</td><td>2021A</td><td>2022A</td><td>2023E</td><td>2024E</td><td>2025E</td></tr>"
        "<tr><td>市盈率</td><td>128.93</td><td>70.66</td><td>48.61</td><td>37.08</td><td>28.48</td></tr>"
        "<tr><td>市净率</td><td>7.51</td><td>6.69</td><td>5.64</td><td>5.03</td><td>4.38</td></tr>"
        "<tr><td>ROIC</td><td>34.3%</td><td>32.9%</td><td>42.9%</td><td>44.1%</td><td>43.7%</td></tr>"
        "</table>"
    )
    merged_ab = tbl_a.replace("</table>", "") + tbl_b.replace("<table>", "")
    ok_ab, why_ab = evaluate_split_table_unify_gate([tbl_a, tbl_b], merged_ab, analyze_table_grid(merged_ab))
    assert (not ok_ab) and why_ab == "reject_unify_distinct_repeated_headers"

    # 2) P3a STILL unifies genuinely split single tables with colspan section banners (scihub_jneurosci_2 pattern)
    jn_1 = (
        "<table>"
        "<tr><td colspan='3'>Intracellular solutions</td></tr>"
        "<tr><td>CsCl</td><td>140</td><td>mM</td></tr>"
        "<tr><td>HEPES</td><td>10</td><td>mM</td></tr>"
        "</table>"
    )
    jn_2 = (
        "<table>"
        "<tr><td colspan='3'>Extracellular solutions</td></tr>"
        "<tr><td>NaCl</td><td>135</td><td>mM</td></tr>"
        "<tr><td>KCl</td><td>5</td><td>mM</td></tr>"
        "</table>"
    )
    merged_jn = jn_1.replace("</table>", "") + jn_2.replace("<table>", "")
    ok_jn, why_jn = evaluate_split_table_unify_gate([jn_1, jn_2], merged_jn, analyze_table_grid(merged_jn))
    assert ok_jn and why_jn == "accept_split_table_unified"

    # 3) Horizontal side-by-side 2 tables + lower-conf wrapper (eastmoney_7f55aa122_2 pattern): drops wrapper, keeps BOTH!
    tbl_id = UZHI_LAYOUT_21_CLASSES.index("table")
    d_flat = np.zeros((1, 6), dtype=np.float32)
    specs = [
        (0.513, (0.040, 0.742, 0.986, 0.914)),  # horizontal composite wrapper
        (0.396, (0.037, 0.744, 0.531, 0.906)),  # left table
        (0.902, (0.569, 0.746, 0.963, 0.909)),  # right table (x_gap = 0.038 >= 0.010, conf 0.902 > 0.513)
    ]
    n = len(specs)
    logits = np.full((1, n, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    quads = np.zeros((1, n, 8), dtype=np.float32)
    for i, (p, box) in enumerate(specs):
        logits[0, i, tbl_id] = float(np.log(p / (1.0 - p)))
        quads[0, i] = _make_quad(*box)
    res = postprocess_uzhi_layout_v1_outputs(
        logits, quads, np.zeros((1, n, n), dtype=np.float32), np.zeros((1, n, n), dtype=np.float32), d_flat, 1655, 2340, apply_nms=True
    )
    assert len(res.blocks_by_category("table")) == 2


def test_track1g_fix2_sibling_table_bleed_guard_blocks_side_by_side_merge() -> None:
    """Fix 2: check_stage4b_bbox_bleed_and_col0_clip rejects candidate swallowing a sibling table."""
    sib_cashflow = (
        "<table>"
        "<tr><td>现金流量表</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td></tr>"
        "<tr><td>净利润</td><td>443.5</td><td>736.8</td><td>722.4</td><td>890.4</td></tr>"
        "<tr><td>经营活动产生现金流量</td><td>512.0</td><td>801.2</td><td>790.5</td><td>910.1</td></tr>"
        "<tr><td>投资活动产生现金流量</td><td>-403.5</td><td>152.1</td><td>40.0</td><td>41.0</td></tr>"
        "<tr><td>融资活动产生现金流量</td><td>-535.9</td><td>-1113.0</td><td>725.4</td><td>-233.8</td></tr>"
        "</table>"
    )
    v1_valuation = (
        "<table>"
        "<tr><td>业绩和估值指标</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td></tr>"
        "<tr><td>EPS</td><td>0.52</td><td>0.92</td><td>0.93</td><td>1.15</td></tr>"
        "<tr><td>BVPS</td><td>2.41</td><td>2.76</td><td>3.40</td><td>3.94</td></tr>"
        "<tr><td>PE</td><td>16.7</td><td>9.4</td><td>9.3</td><td>7.5</td></tr>"
        "</table>"
    )
    merged_bleed = (
        "<table>"
        "<tr><td colspan='5'>现金流量表</td><td colspan='5'>业绩和估值指标</td></tr>"
        "<tr><td>净利润</td><td>443.5</td><td>736.8</td><td>722.4</td><td>890.4</td><td>EPS</td><td>0.52</td><td>0.92</td><td>0.93</td><td>1.15</td></tr>"
        "<tr><td>经营活动产生现金流量</td><td>512.0</td><td>801.2</td><td>790.5</td><td>910.1</td><td>BVPS</td><td>2.41</td><td>2.76</td><td>3.40</td><td>3.94</td></tr>"
        "<tr><td>投资活动产生现金流量</td><td>-403.5</td><td>152.1</td><td>40.0</td><td>41.0</td><td>PE</td><td>16.7</td><td>9.4</td><td>9.3</td><td>7.5</td></tr>"
        "<tr><td>融资活动产生现金流量</td><td>-535.9</td><td>-1113.0</td><td>725.4</td><td>-233.8</td><td>PB</td><td>3.1</td><td>2.7</td><td>2.2</td><td>1.9</td></tr>"
        "</table>"
    )
    ok_b, why_b = check_stage4b_bbox_bleed_and_col0_clip(
        v1_valuation, merged_bleed, "", sibling_tables_md=[sib_cashflow]
    )
    assert (not ok_b) and why_b == "reject_G4_sibling_table_bleed"

    # Normal independent column recovery (no sibling overlap) still passes!
    cand_ok = (
        "<table>"
        "<tr><td>业绩和估值指标</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td><td>2024E</td></tr>"
        "<tr><td>EPS</td><td>0.52</td><td>0.92</td><td>0.93</td><td>1.15</td><td>1.40</td></tr>"
        "<tr><td>BVPS</td><td>2.41</td><td>2.76</td><td>3.40</td><td>3.94</td><td>5.57</td></tr>"
        "<tr><td>PE</td><td>16.7</td><td>9.4</td><td>9.3</td><td>7.5</td><td>6.2</td></tr>"
        "</table>"
    )
    ok_clean, why_clean = check_stage4b_bbox_bleed_and_col0_clip(
        v1_valuation, cand_ok, "", sibling_tables_md=[sib_cashflow]
    )
    assert ok_clean and why_clean == "ok"


def test_track1g_fix3_p3c_crop_upgrade_rejects_above_table_prose_bleed() -> None:
    """Fix 3: _run_p3c_crop_upgrade blocks crop replacements that bleed outside-table prose into Row 0."""
    prose_above = (
        "Supporting information used to prepare these findings is available for public inspection "
        "by appointment during normal business hours."
    )
    # 10-row ragged 2-col table (triggers P3c crop upgrade, and adding 1 bled row stays within len_ratio<=1.4)
    extra_rows = "".join(
        f"<tr><td>Species Item {i}</td><td>Regional Office Contact Person {i}, Ecological Services, 512-490-00{i:02d}</td></tr>"
        for i in range(7)
    )
    v1_tbl = (
        "<table>"
        "<tr><td>Species</td><td>Contact information</td></tr>"
        "<tr><td>Arizona treefrog</td><td>Nathan Allan, Southwest Regional Office</td><td>512-490-0057</td></tr>"
        "<tr><td>Arkansas darter</td><td>Jason Luginbill, Kansas Field Office</td></tr>"
        + extra_rows
        + "</table>"
    )
    bled_tbl = (
        "<table>"
        f"<tr><td>{prose_above}</td><td>FOR FURTHER INFORMATION CONTACT</td></tr>"
        "<tr><td>Species</td><td>Contact information</td></tr>"
        "<tr><td>Arizona treefrog</td><td>Nathan Allan, Southwest Regional Office 512-490-0057</td></tr>"
        "<tr><td>Arkansas darter</td><td>Jason Luginbill, Kansas Field Office</td></tr>"
        + extra_rows
        + "</table>"
    )
    cur_md = f"{prose_above}\n\n{v1_tbl}\n"
    tbl_blk = PPDocLayoutV4Block(
        category="table",
        confidence=0.936,
        polygon=((100.0, 100.0), (1500.0, 100.0), (1500.0, 800.0), (100.0, 800.0)),
        reading_order_rank=1,
        label="table",
    )
    layout = LayoutPageResult(blocks=(tbl_blk,), image_width=1700, image_height=2200)
    img = Image.new("RGB", (1700, 2200), (255, 255, 255))

    async def fake_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return bled_tbl

    try:
        eng = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
        events: list[dict[str, Any]] = []
        out_md, _calls = asyncio.run(eng._run_p3c_crop_upgrade(img, cur_md, layout, [tbl_blk], events))
        assert out_md == cur_md
        assert any(e.get("decision") == "reject_G4_outside_prose_bleed" and not e.get("accepted") for e in events)
    finally:
        img.close()


# ---------------------------------------------------------------------------
# Track 1h: P3b FormulaLock, Stage-4C Sibling Guard, Low-Conf NMS/P1 Filter, UVDoc Corroboration
# ---------------------------------------------------------------------------


def test_track1h_fix1_p3b_formula_lock_protects_equations_and_allows_real_tables() -> None:
    """Fix 1: P3b refuses overwriting >=2 or >=50% display-formula blocks while still splicing real detabulated tables."""
    # 1) Pure helper checks
    eq_slice = [
        r"$$ \frac{1}{5}-\frac{1}{6}= $$",
        r"$$ \frac{6}{7}-\frac{1}{2}+\frac{1}{7}= $$",
        r"$$ \frac{1}{5}+\frac{3}{5}= $$",
    ]
    viol_eq, n_eq = _p3b_slice_violates_formula_lock(eq_slice)
    assert viol_eq and n_eq == 3

    # Real detabulated table with 0 or 1 display formula across 4 blocks still splices!
    tbl_slice_0 = ["ColA ColB ColC", "Row1 10 20", "Row2 30 40"]
    viol_0, n_0 = _p3b_slice_violates_formula_lock(tbl_slice_0)
    assert (not viol_0) and n_0 == 0
    tbl_slice_1 = ["ColA ColB ColC", "Row1 10 20", r"$$ x = 1 $$", "Row3 30 40"]
    viol_1, n_1 = _p3b_slice_violates_formula_lock(tbl_slice_1)
    assert (not viol_1) and n_1 == 1

    # 2) End-to-end _run_p3_tables P3b guard (en_999 pattern: 1 real table + 1 false table box over 4 display equations)
    cur_md = (
        "<table><tr><td>A</td><td>B</td><td>C</td></tr><tr><td>1</td><td>2</td><td>3</td></tr></table>\n\n"
        "Direct calculation:\n\n"
        r"$$ \frac{1}{5}-\frac{1}{6}= $$" + "\n\n"
        r"$$ \frac{6}{7}-\frac{1}{2}+\frac{1}{7}= $$" + "\n\n"
        r"$$ \frac{1}{5}+\frac{3}{5}= $$" + "\n\n"
        r"$$ \frac{11}{12}-\frac{1}{3}= $$"
    )
    fake_eq_tbl = (
        "<table><tr><td>1/5-1/6=</td><td>6/7-1/2+1/7=</td><td>1/5+3/5=</td><td>11/12-1/3=</td></tr>"
        "<tr><td>1/30</td><td>1/2</td><td>4/5</td><td>7/12</td></tr></table>"
    )
    blks = (
        PPDocLayoutV4Block("table", 0.95, ((100.0, 100.0), (800.0, 100.0), (800.0, 300.0), (100.0, 300.0)), 0, label="table"),
        PPDocLayoutV4Block("table", 0.78, ((100.0, 500.0), (900.0, 500.0), (900.0, 750.0), (100.0, 750.0)), 1, label="table"),
    )
    layout = LayoutPageResult(blocks=blks, image_width=1000, image_height=1000)
    img = Image.new("RGB", (1000, 1000), (255, 255, 255))

    async def fake_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return fake_eq_tbl

    try:
        eng = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
        events: list[dict[str, Any]] = []
        out_md, _calls = asyncio.run(eng._run_p3_tables(img, cur_md, layout, events))
        assert out_md == cur_md
        assert any(e.get("decision") == "reject_p3b_formula_lock" and not e.get("accepted") for e in events)
    finally:
        img.close()


def test_track1h_fix2_stage4c_sibling_and_merged_formula_guards() -> None:
    """Fix 2: Stage-4C blocks sibling-equation overwrite and merged-box duplication while keeping valid 1-to-1 repairs."""
    # 1) Non-1to1 sibling overwrite (page-57d5842c pattern: eq[2] overwritten with eq[3])
    v1_eq2 = r"\begin{aligned}\xi^{p+1}(\delta^{p}(f))_{\lambda_1,\lambda_2}(x_1,x_2) =& (\delta^p f)_{\lambda_1,\lambda_2}(Px_1,Px_2)\end{aligned}"
    sib_eq3 = r"\begin{aligned}\partial_{AO}^{p}(\xi^{p}(f))_{\lambda_1,\lambda_2}(x_1,x_2) =& \sum_{i=1}^{p+1}(-1)^{i+1}\rho(P(x_i))_{\lambda_i}(\xi^p f)_{\lambda_1}(x_1)\end{aligned}"
    cand_wrong_sib = r"\begin{aligned}=& \sum_{i=1}^{p+1}(-1)^{i+1}\rho(P(x_i))_{\lambda_i}(\xi^p f)_{\lambda_1}(x_1)\end{aligned}"
    ok_sib, why_sib = check_stage4c_sibling_formula_guard(v1_eq2, cand_wrong_sib, [sib_eq3], is_1to1=False)
    assert (not ok_sib) and why_sib.startswith("reject_G4_sibling_formula_collision")

    # 2) Merged 2-into-1 box duplicating both equations (page-8c21f73a pattern)
    eq0 = r"\mathrm{If} \quad \frac{19}{270}\frac{|y_{k+1} - p_{k+1}|}{|y_{k+1}| + \mathrm{Small}} > \mathrm{RelEr}, \quad \mathrm{then\ set\ } h = \frac{h}{2}."
    eq1 = r"\mathrm{If} \quad \frac{19}{270}\frac{|y_{k+1} - p_{k+1}|}{|y_{k+1}| + \mathrm{Small}} < \frac{\mathrm{RelErr}}{100}, \quad \mathrm{then\ set\ } h = 2h."
    merged_01 = r"\begin{array}{lll} " + eq0 + r" \\ " + eq1 + r" \end{array}"
    ok_m0, why_m0 = check_stage4c_sibling_formula_guard(eq0, merged_01, [eq1], is_1to1=False)
    ok_m1, why_m1 = check_stage4c_sibling_formula_guard(eq1, merged_01, [eq0], is_1to1=False)
    assert not ok_m0 and ("sibling_formula" in why_m0)
    assert not ok_m1 and ("sibling_formula" in why_m1)

    # 3) Legitimate 1-to-1 repair (fixes missing denominator without swallowing sibling) MUST pass!
    v1_broken = r"\frac{19}{270}\frac{|y_{k+1} - p_{k+1}|}{|y_{k+1}| + \mathrm{Small}} > \mathrm{RelEr}"
    cand_fixed = r"\mathrm{If}\quad \frac{19}{270}\frac{|y_{k+1} - p_{k+1}|}{|y_{k+1}| + \mathrm{Small}} > \mathrm{RelErr}, \quad h = \frac{h}{2}"
    ok_good, why_good = check_stage4c_sibling_formula_guard(v1_broken, cand_fixed, [eq1], is_1to1=True)
    assert ok_good and why_good == "ok"


def test_track1h_fix3_low_conf_table_does_not_wipe_text_in_nms_or_p1_clusters() -> None:
    """Fix 3: Low-conf (<0.50) table never suppresses contained text in NMS, and P1 filters <0.45 Uzhi tables."""
    tbl_id = UZHI_LAYOUT_21_CLASSES.index("table")
    txt_id = UZHI_LAYOUT_21_CLASSES.index("text")
    d_flat = np.zeros((1, 6), dtype=np.float32)

    # 1) Low-conf (0.35) giant table evaluated BEFORE lower-conf (0.31) text blocks -> BOTH text blocks MUST survive NMS!
    specs_lo = [
        (tbl_id, 0.35, (0.05, 0.05, 0.90, 0.95)),
        (txt_id, 0.31, (0.10, 0.10, 0.45, 0.25)),
        (txt_id, 0.30, (0.50, 0.30, 0.85, 0.50)),
    ]
    n = len(specs_lo)
    logits = np.full((1, n, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    quads = np.zeros((1, n, 8), dtype=np.float32)
    for i, (cid, p, box) in enumerate(specs_lo):
        logits[0, i, cid] = float(np.log(p / (1.0 - p)))
        quads[0, i] = _make_quad(*box)
    res_lo = postprocess_uzhi_layout_v1_outputs(
        logits, quads, np.zeros((1, n, n), dtype=np.float32), np.zeros((1, n, n), dtype=np.float32), d_flat, 2000, 3000, apply_nms=True
    )
    assert len(res_lo.blocks_by_category("text")) == 2

    # 2) High-conf (>=0.50) real table STILL suppresses contained text blocks!
    logits_hi = logits.copy()
    logits_hi[0, 0, tbl_id] = float(np.log(0.92 / 0.08))
    res_hi = postprocess_uzhi_layout_v1_outputs(
        logits_hi, quads, np.zeros((1, n, n), dtype=np.float32), np.zeros((1, n, n), dtype=np.float32), d_flat, 2000, 3000, apply_nms=True
    )
    assert len(res_hi.blocks_by_category("table")) == 1
    assert len(res_hi.blocks_by_category("text")) == 0


def test_track1h_fix4_uvdoc_uzhi_geo_angle_requires_physical_corroboration() -> None:
    """Fix 4: Uzhi ang_rng-only geo_3d_deform requires curve_amp>=0.004, kmax>=0.012, or bg_luma>=60; PPv4 unchanged."""
    im_flat = _make_camera_noisy_image(320, 440)
    rng = np.random.default_rng(11)
    grad = np.linspace(80, 240, 320, dtype=np.float32)[None, :, None]
    im_grad = Image.fromarray(np.clip(grad + rng.integers(-6, 7, size=(440, 320, 3)), 0, 255).astype(np.uint8), mode="RGB")
    try:
        noisy_ang_blks = [
            PPDocLayoutV4Block("table", 0.94, _make_tilted_quad_px(30, 80, 220, 120, -1.0), 0, label="table"),
            PPDocLayoutV4Block("text", 0.90, _make_tilted_quad_px(30, 240, 220, 120, 6.2), 1, label="title"),
        ]
        # 1) Flat Uzhi page (Skew/notes_96 & Warping/en_2211 pattern: roll=1.56, c=0.0003, k=0.0031, flat luma) -> NO unwarp!
        lay_flat_uz = LayoutPageResult(
            blocks=noisy_ang_blks,
            deform=DeformPrediction(
                roll_deg=1.56, quadrant_prob=0.0, shear_deg=-0.04, keystone_h=0.0031, keystone_v=0.0025,
                curve_amp_x=-0.0003, curve_amp_y=-0.0002,
            ),
            image_width=im_flat.width,
            image_height=im_flat.height,
        )
        dec_flat = evaluate_uvdoc_gate(im_flat, layout_result=lay_flat_uz)
        assert not dec_flat.should_unwarp

        # 2) Corroborated by curve_amp >= 0.004 (PPT_Catalysis_016 pattern) -> STILL unwarps!
        lay_curved_uz = LayoutPageResult(
            blocks=noisy_ang_blks,
            deform=DeformPrediction(
                roll_deg=1.10, quadrant_prob=0.0, shear_deg=0.02, keystone_h=0.004, keystone_v=0.003,
                curve_amp_x=0.005, curve_amp_y=0.006,
            ),
            image_width=im_flat.width,
            image_height=im_flat.height,
        )
        dec_curved = evaluate_uvdoc_gate(im_flat, layout_result=lay_curved_uz)
        assert dec_curved.should_unwarp and dec_curved.reason == "geo_3d_deform"

        # 3) Corroborated by bg_luma_range >= 60 (Warping/ceat_3 / shadow warp pattern) -> STILL unwarps!
        dec_grad = evaluate_uvdoc_gate(im_grad, layout_result=lay_flat_uz)
        assert dec_grad.should_unwarp and dec_grad.reason == "geo_3d_deform"

        # 4) PP-DocLayoutV4 (quadrant_prob > 0) remains 100% unchanged (still triggers geo_3d_deform on ang_rng >= 3.5)!
        pp_blks = [
            PPDocLayoutV4Block("table", 0.95, _make_tilted_quad_px(30, 80, 220, 120, -1.0), 0, label="table"),
            PPDocLayoutV4Block("text", 0.90, _make_tilted_quad_px(30, 240, 220, 120, 6.2), 1, label="text"),
        ]
        lay_pp = LayoutPageResult(
            blocks=pp_blks,
            deform=DeformPrediction(roll_deg=1.10, quadrant_prob=0.99, shear_deg=0.1, keystone_h=0.003, keystone_v=0.002),
            image_width=im_flat.width,
            image_height=im_flat.height,
        )
        dec_pp = evaluate_uvdoc_gate(im_flat, layout_result=lay_pp)
        assert dec_pp.should_unwarp and dec_pp.reason == "geo_3d_deform"
    finally:
        im_flat.close()
        im_grad.close()


# ---------------------------------------------------------------------------
# Track 1i: P1 Cluster Table Preservation & P3b/P7 Code/MCQ Cloze Precision Guards
# ---------------------------------------------------------------------------


def test_track1i_fix1_p1_loop_preserves_low_conf_tables_in_d2ro_clusters() -> None:
    """Fix 1: _run_p1_loop keeps <0.45 Uzhi table boxes in D2RO cluster tiling (Chicago Tribune_019) while gating has_tbls."""
    # Paint a distinct non-white marker inside the low-conf (0.31) sub-table region at bottom-right
    img = Image.new("RGB", (600, 800), (255, 255, 255))
    for x in range(360, 560):
        for y in range(560, 740):
            img.putpixel((x, y), (10, 20, 30))

    blocks: list[PPDocLayoutV4Block] = []
    # Top-left cluster: 4 text + 1 high-conf table (0.88)
    for i in range(4):
        y = 40.0 + i * 70.0
        blocks.append(
            PPDocLayoutV4Block("text", 0.90, ((20.0, y), (260.0, y), (260.0, y + 50.0), (20.0, y + 50.0)), i, label="text")
        )
    blocks.append(
        PPDocLayoutV4Block("table", 0.88, ((20.0, 340.0), (260.0, 340.0), (260.0, 500.0), (20.0, 500.0)), 4, label="table")
    )
    # Right-side cluster: 4 text + 1 low-conf sub-table (0.31 < 0.45, covering the dark marker at y=560..740)
    for i in range(4):
        y = 40.0 + i * 70.0
        blocks.append(
            PPDocLayoutV4Block("text", 0.90, ((340.0, y), (580.0, y), (580.0, y + 50.0), (340.0, y + 50.0)), 5 + i, label="text")
        )
    blocks.append(
        PPDocLayoutV4Block("table", 0.31, ((350.0, 550.0), (570.0, 550.0), (570.0, 750.0), (350.0, 750.0)), 9, label="table")
    )
    layout = LayoutPageResult(blocks=tuple(blocks), image_width=600, image_height=800)

    saw_low_conf_table_pixels = False

    async def fake_vlm(im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        nonlocal saw_low_conf_table_pixels
        arr = np.asarray(im)
        if int((arr[:, :, 0] < 40).sum()) > 500:
            saw_low_conf_table_pixels = True
            return "<table><tr><td>SubTeam</td><td>W</td><td>L</td></tr><tr><td>Bulls</td><td>50</td><td>32</td></tr></table>"
        return "<table><tr><td>Team</td><td>W</td><td>L</td></tr><tr><td>Cubs</td><td>90</td><td>72</td></tr></table>"

    try:
        eng = AdaptiveHybrid1p5Engine(
            fake_vlm,
            config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", loop_dense_min_blocks=8),
        )
        out_md, _ = asyncio.run(eng._run_p1_loop(img, "<table>unclosed", layout, [], finish_reason="length"))
        assert saw_low_conf_table_pixels, "Low-conf table region must NOT be dropped from P1 D2RO cluster tiling!"
        assert "Bulls" in out_md and "Cubs" in out_md
        assert "<table>" in out_md  # high-conf table (0.88 >= 0.45) keeps has_tbls=True
    finally:
        img.close()


def test_track1i_fix2_p3b_protects_c_struct_code_and_mcq_cloze_while_allowing_real_tables() -> None:
    """Fix 2: P3b refuses table splice over C/code structs (chap08_12) & MCQ cloze lists (en_669); real tables still splice."""
    # 1) C struct code block (docstructbench chap08_12 pattern) -> blocked!
    c_struct_slice = [
        "struct DialogRecord\n{\n"
        "    WindowRecord window; // Dialog's window record.\n"
        "    Handle items; // Item list resource.\n"
        "    TEHandle textH; // Current editable text item.\n"
        "    SInt16 editField; // Editable text item number minus 1.\n"
        "};\ntypedef struct DialogRecord DialogRecord;"
    ]
    viol_c, why_c = _p3b_slice_violates_prose_or_code_lock(c_struct_slice)
    assert viol_c and why_c == "reject_p3b_code_block_lock"

    # 2) Numbered MCQ cloze option lines (en_669 pattern) -> blocked!
    mcq_slice = [
        "16. A. if B. what C. that D. whether",
        "17. A. ears B. eyes C. body D. head",
        "18. A. feel B. stop C. keep D. forget",
        "19. A. worried B. visited C. died D. came",
    ]
    viol_m, why_m = _p3b_slice_violates_prose_or_code_lock(mcq_slice)
    assert viol_m and why_m == "reject_p3b_mcq_cloze_lock"

    # 3) Real detabulated table (even with http:// URLs and semicolons!) -> MUST NOT be blocked!
    real_tbl_slice = [
        "Endpoint Protocol Reference",
        "auth; https://api.example.com/v1/auth; active",
        "billing; https://api.example.com/v1/billing; active",
        "orders; https://api.example.com/v1/orders; active",
    ]
    viol_ok, _ = _p3b_slice_violates_prose_or_code_lock(real_tbl_slice)
    assert not viol_ok

    # 4) End-to-end _run_p3_tables P3b guard on chap08_12 pattern
    cur_md = (
        "<table><tr><td>Constant</td><td>Value</td><td>Meaning</td></tr>"
        "<tr><td>kOK</td><td>1</td><td>OK button</td></tr></table>\n\n"
        "## The Dialog Structure\n\n"
        + c_struct_slice[0]
        + "\n\nNote that the dialog structure includes a window structure field."
    )
    fake_code_tbl = (
        '<table><tr><td>WindowRecord</td><td>window;</td><td>// Dialog\'s window record.</td></tr>'
        "<tr><td>Handle</td><td>items;</td><td>// Item list resource.</td></tr>"
        "<tr><td>TEHandle</td><td>textH;</td><td>// Current editable text item.</td></tr>"
        "<tr><td>SInt16</td><td>editField;</td><td>// Editable text item number minus 1.</td></tr></table>"
    )
    blks = (
        PPDocLayoutV4Block("table", 0.95, ((100.0, 50.0), (900.0, 50.0), (900.0, 220.0), (100.0, 220.0)), 0, label="table"),
        PPDocLayoutV4Block("table", 0.74, ((100.0, 550.0), (900.0, 550.0), (900.0, 800.0), (100.0, 800.0)), 1, label="table"),
    )
    layout = LayoutPageResult(blocks=blks, image_width=1000, image_height=1000)
    img = Image.new("RGB", (1000, 1000), (255, 255, 255))

    async def fake_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return fake_code_tbl

    try:
        eng = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
        events: list[dict[str, Any]] = []
        out_md, _ = asyncio.run(eng._run_p3_tables(img, cur_md, layout, events))
        assert out_md == cur_md
        assert "struct DialogRecord" in out_md
        assert any(e.get("decision") == "reject_p3b_code_block_lock" and not e.get("accepted") for e in events)
    finally:
        img.close()


def test_track1i_fix2b_p7_flattens_spurious_mcq_cloze_table_under_uzhi_only() -> None:
    """Fix 2b: P7 flattens spurious numbered MCQ cloze tables under Uzhi even if conf>=0.38; real tables & PPv4 untouched."""
    mcq_tbl = (
        '<table border="1">'
        "<tr><td>16.</td><td>A. if</td><td>B. what</td><td>C. that</td><td>D. whether</td></tr>"
        "<tr><td>17.</td><td>A. ears</td><td>B. eyes</td><td>C. body</td><td>D. head</td></tr>"
        "<tr><td>18.</td><td>A. feel</td><td>B. stop</td><td>C. keep</td><td>D. forget</td></tr>"
        "<tr><td>19.</td><td>A. worried</td><td>B. visited</td><td>C. died</td><td>D. came</td></tr>"
        "</table>"
    )
    real_tbl = (
        "<table><tr><td>Year</td><td>2022</td><td>2023</td></tr>"
        "<tr><td>Revenue</td><td>100</td><td>125</td></tr>"
        "<tr><td>Profit</td><td>12</td><td>18</td></tr></table>"
    )
    assert _is_spurious_mcq_cloze_table(mcq_tbl)
    assert not _is_spurious_mcq_cloze_table(real_tbl)

    hi_tbl_blk = PPDocLayoutV4Block("table", 0.97, ((50.0, 50.0), (550.0, 50.0), (550.0, 300.0), (50.0, 300.0)), 0, label="table")
    md = f"Header\n\n{mcq_tbl}\n\n{real_tbl}\n"

    # Under uzhi_layout_v1 (min_table_conf=0.38): MCQ cloze table is flattened; real table stays untouched!
    out_uz, n_uz = flatten_zero_table_page_spurious_tables(md, (hi_tbl_blk,), min_table_conf=0.38)
    assert n_uz == 1
    assert "16. A. if B. what C. that D. whether" in out_uz
    assert "<table><tr><td>Year</td>" in out_uz

    # Under pp_doclayout_v4 (min_table_conf=0.0): bit-for-bit unchanged!
    out_pp, n_pp = flatten_zero_table_page_spurious_tables(md, (hi_tbl_blk,), min_table_conf=0.0)
    assert n_pp == 0 and out_pp == md


# ---------------------------------------------------------------------------
# Track 1j: Zero-Table <img> Rescue, Script-Consistency & 0-Alnum Guard,
#           Dot-Leader Multi-Col Recovery, & Opt-In Uzhi Chrome Masking
# ---------------------------------------------------------------------------


def test_track1j_fix1_p3b_zero_table_img_overlap_rescues_uzhi_tables_without_ppv4_change() -> None:
    """Fix 1: Rescues high-conf Uzhi tables hidden inside Stage-1 <img src='images/bbox_...'/> (c8c85869_pg4)."""
    w, h = 1654, 2174
    cur_md = (
        '<img src="images/bbox_218_66_926_633.jpg" />\n\n'
        "Figure 1. Classifier metrics for DNN models."
    )
    blks = (
        PPDocLayoutV4Block("table", 0.79, ((1070.0, 179.0), (1505.0, 179.0), (1505.0, 515.0), (1070.0, 515.0)), 0, label="table"),
        PPDocLayoutV4Block("table", 0.76, ((1075.0, 607.0), (1506.0, 607.0), (1506.0, 929.0), (1075.0, 929.0)), 1, label="table"),
        PPDocLayoutV4Block("table", 0.78, ((1077.0, 1001.0), (1509.0, 1001.0), (1509.0, 1337.0), (1077.0, 1337.0)), 2, label="table"),
    )
    groups = find_img_overlapping_tables(cur_md, blks, w, h)
    assert len(groups) == 1 and len(groups[0][2]) == 3

    layout = LayoutPageResult(blocks=blks, image_width=w, image_height=h)
    img = Image.new("RGB", (w, h), (255, 255, 255))
    call_idx = 0

    async def fake_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        nonlocal call_idx
        call_idx += 1
        return f"<table><tr><td>Metric</td><td>M{call_idx}</td></tr><tr><td>Accuracy</td><td>9{call_idx}%</td></tr></table>"

    try:
        eng_uz = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
        ev_uz: list[dict[str, Any]] = []
        out_uz, _ = asyncio.run(eng_uz._run_p3_tables(img, cur_md, layout, ev_uz))
        assert out_uz.count("<table>") == 3
        assert "M1" in out_uz and "M2" in out_uz and "M3" in out_uz
        assert '<img src="images/bbox_218_66_926_633.jpg" />' in out_uz  # co-located figure preserved (<70% area)
        assert any(e.get("pillar") == "p3b_zero_table_img_rescue" and e.get("tables") == 3 for e in ev_uz)

        # PP-DocLayoutV4 path remains 100% unchanged!
        eng_pp = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(layout_backend="pp_doclayout_v4"))
        out_pp, calls_pp = asyncio.run(eng_pp._run_p3_tables(img, cur_md, layout, []))
        assert out_pp == cur_md and calls_pp == 0
    finally:
        img.close()


def test_track1j_fix2_uzhi_cjk_scrub_and_zero_alnum_retry() -> None:
    """Fix 2: Scrubs isolated 1-4 char CJK hallucinations on Latin pages (protecting dates/CJK) & retries 0-alnum '___'."""
    latin_body = (
        "Who lukes to the左侧 syde, whenne his horse launches, with the light of the sun men might see clearly "
        "across the entire valley where travelers gathered before dawn to prepare their wagons and horses."
    )
    cleaned, n_rem = scrub_isolated_cjk_on_latin_page(latin_body)
    assert n_rem == 1 and "左侧" not in cleaned and "to the syde" in cleaned

    # CJK date on English magazine (TheEconomist_030 pattern) MUST NOT be scrubbed!
    econ_date = latin_body.replace("左侧", "") + "\n\n2023年1月1日\n"
    cleaned_e, n_e = scrub_isolated_cjk_on_latin_page(econ_date)
    assert n_e == 0 and cleaned_e == econ_date

    # Genuine Chinese document MUST NOT be touched!
    zh_doc = "这是一份完整的中文财务分析报告，包含营业收入、净利润和现金流等核心指标。" * 5
    cleaned_z, n_z = scrub_isolated_cjk_on_latin_page(zh_doc)
    assert n_z == 0 and cleaned_z == zh_doc

    # 0-alnum Stage-1 output ('___') triggers retry under uzhi_layout_v1, NOT under pp_doclayout_v4!
    assert is_zero_alnum_stage1_output("___\n\n___")
    assert not is_zero_alnum_stage1_output("Hello world")

    img = Image.new("RGB", (800, 1000), (255, 255, 255))

    async def retry_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return "Recovered page heading and paragraph text."

    try:
        eng_uz = AdaptiveHybrid1p5Engine(retry_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
        out_uz, calls_uz = asyncio.run(eng_uz._run_p1_loop(img, "___\n\n___", None, []))
        assert calls_uz == 1 and "Recovered page heading" in out_uz

        eng_pp = AdaptiveHybrid1p5Engine(retry_vlm, config=AdaptiveHybridConfig(layout_backend="pp_doclayout_v4"))
        out_pp, calls_pp = asyncio.run(eng_pp._run_p1_loop(img, "___\n\n___", None, []))
        assert calls_pp == 0 and out_pp == "___\n\n___"
    finally:
        img.close()


def test_track1j_fix3_p1_dot_leader_truncation_recovers_2_to_7_large_columns() -> None:
    """Fix 3: Dot-leader truncated Stage-1 (<400ch) with 2-7 large multi-column blocks triggers Uzhi per-column recovery."""
    trunc_md = (
        "Handelsdünger s. Düngung, Dünger (einschl. Verteilung) II\n\n"
        "Heizung, Lüftung, Klimatisierung\n\n"
        "- Untersuchungen mit Wärmepumpen-Heizungsanlagen . . . . . . . ."
    )
    assert is_dot_leader_truncated_output(trunc_md)
    assert not is_dot_leader_truncated_output("Normal paragraph ending with period.")

    blks = (
        PPDocLayoutV4Block("text", 0.95, ((40.0, 80.0), (740.0, 2100.0), (740.0, 2100.0), (40.0, 2100.0)), 0, label="text"),
        PPDocLayoutV4Block("text", 0.95, ((820.0, 80.0), (1540.0, 80.0), (1540.0, 2100.0), (820.0, 2100.0)), 1, label="text"),
    )
    # Use proper rectangular 4-corner quads
    blks = (
        PPDocLayoutV4Block("text", 0.95, ((40.0, 80.0), (740.0, 80.0), (740.0, 2100.0), (40.0, 2100.0)), 0, label="text"),
        PPDocLayoutV4Block("text", 0.95, ((820.0, 80.0), (1540.0, 80.0), (1540.0, 2100.0), (820.0, 2100.0)), 1, label="text"),
    )
    assert can_run_uzhi_multicol_column_recovery(blks, 1580, 2307)
    layout = LayoutPageResult(blocks=blks, image_width=1580, image_height=2307)
    img = Image.new("RGB", (1580, 2307), (255, 255, 255))
    col_n = 0

    async def col_vlm(_im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        nonlocal col_n
        col_n += 1
        return f"Column {col_n} recovered index entries: " + ("Landtechnik Bd. 38 entry item. " * 14)

    try:
        eng_uz = AdaptiveHybrid1p5Engine(col_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
        ev_uz: list[dict[str, Any]] = []
        out_uz, calls_uz = asyncio.run(eng_uz._run_p1_loop(img, trunc_md, layout, ev_uz))
        assert calls_uz == 2
        assert "Column 1 recovered" in out_uz and "Column 2 recovered" in out_uz
        assert any(e.get("pillar") == "p1_uzhi_multicol_dot_recovery" and e.get("accepted") for e in ev_uz)

        # PP-DocLayoutV4 path remains 100% unchanged!
        eng_pp = AdaptiveHybrid1p5Engine(col_vlm, config=AdaptiveHybridConfig(layout_backend="pp_doclayout_v4"))
        out_pp, calls_pp = asyncio.run(eng_pp._run_p1_loop(img, trunc_md, layout, []))
        assert calls_pp == 0 and out_pp == trunc_md
    finally:
        img.close()


def test_track1j_fix4_opt_in_uzhi_strip_chrome_bands_default_off_and_masks_aside_text() -> None:
    """Fix 4: uzhi_strip_chrome_bands defaults False; when enabled under uzhi_layout_v1, masks aside_text + header/footer."""
    assert AdaptiveHybridConfig().uzhi_strip_chrome_bands is False

    img = Image.new("RGB", (600, 800), (255, 255, 255))
    # Draw dark ink inside an aside_text vertical margin watermark (left edge)
    for x in range(10, 25):
        for y in range(200, 500):
            img.putpixel((x, y), (10, 10, 10))
    aside_blk = PPDocLayoutV4Block(
        category="aside_text",
        confidence=0.95,
        polygon=((8.0, 195.0), (28.0, 195.0), (28.0, 505.0), (8.0, 505.0)),
        reading_order_rank=0,
        label="aside_text",
    )
    body_blk = PPDocLayoutV4Block(
        category="text",
        confidence=0.96,
        polygon=((80.0, 120.0), (540.0, 120.0), (540.0, 700.0), (80.0, 700.0)),
        reading_order_rank=1,
        label="text",
    )
    layout = LayoutPageResult(blocks=(aside_blk, body_blk), image_width=600, image_height=800)

    class _FakeDet:
        def detect(self, _im: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
            return layout

    seen_dark_px: list[int] = []

    async def inspect_vlm(im: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        arr = np.asarray(im)
        seen_dark_px.append(int((arr[:, :35, 0] < 40).sum()))
        return "Clean body paragraph."

    try:
        # 1) Default (uzhi_strip_chrome_bands=False, strip_running_headers_footers=False): NOT masked!
        eng_off = AdaptiveHybrid1p5Engine(
            inspect_vlm, layout_detector=_FakeDet(), config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1")
        )
        asyncio.run(eng_off.process_page(img))
        assert seen_dark_px[-1] > 1000

        # 2) Opt-in uzhi_strip_chrome_bands=True under uzhi_layout_v1: aside_text IS masked!
        eng_on = AdaptiveHybrid1p5Engine(
            inspect_vlm,
            layout_detector=_FakeDet(),
            config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", uzhi_strip_chrome_bands=True),
        )
        res_on = asyncio.run(eng_on.process_page(img))
        assert seen_dark_px[-1] == 0
        assert any(e.get("pillar") == "chrome_mask" and "aside_text" in e.get("categories", []) for e in res_on.events)
    finally:
        img.close()


def test_track1j_fix5a_and_5b_uvdoc_uzhi_flat_rigid_skew_and_strong_curve_luma_triggers() -> None:
    """Fix A: Flat rigid-skew Uzhi pages (bg<55, c_amp<0.004) relax rigid-skew angle cap to 15° (TheEconomist_076).
    Fix B: Strong Uzhi 3D curve + shadow (c_amp>=0.008, bg>=75) triggers geo_3d_deform even when ang_rng<5.5° (PPT_Catalysis_016).
    PP-DocLayoutV4 remains 100% unchanged."""
    im_flat = _make_camera_noisy_image(320, 440)
    rng = np.random.default_rng(19)
    grad = np.linspace(70, 235, 320, dtype=np.float32)[None, :, None]
    im_grad = Image.fromarray(np.clip(grad + rng.integers(-6, 7, size=(440, 320, 3)), 0, 255).astype(np.uint8), mode="RGB")
    try:
        # 1) Fix A (Skew/TheEconomist_076 pattern): roll=6.2°, ang_rng≈13.2° (in 12.5..15.0°), bg<55, c_amp=0.0003
        skew_blks = [
            PPDocLayoutV4Block("table", 0.96, _make_tilted_quad_px(30, 60, 220, 120, 0.0), 0, label="table"),
            PPDocLayoutV4Block("table", 0.96, _make_tilted_quad_px(30, 220, 220, 120, 13.2), 1, label="table"),
        ]
        lay_uz_skew = LayoutPageResult(
            blocks=skew_blks,
            deform=DeformPrediction(
                roll_deg=6.2, quadrant_prob=0.0, shear_deg=0.23, keystone_h=0.0143, keystone_v=0.0105,
                curve_amp_x=-0.0003, curve_amp_y=-0.0001,
            ),
            image_width=im_flat.width,
            image_height=im_flat.height,
        )
        dec_uz_skew = evaluate_uvdoc_gate(im_flat, layout_result=lay_uz_skew)
        assert (not dec_uz_skew.should_unwarp) and dec_uz_skew.reason == "rigid_skew_prefer_deskew"

        # PP-DocLayoutV4 with identical roll/ang_rng (quadrant_prob=0.99) is NOT relaxed (still unwarps!)
        lay_pp_skew = LayoutPageResult(
            blocks=skew_blks,
            deform=DeformPrediction(
                roll_deg=6.2, quadrant_prob=0.99, shear_deg=0.23, keystone_h=0.0143, keystone_v=0.0105,
            ),
            image_width=im_flat.width,
            image_height=im_flat.height,
        )
        dec_pp_skew = evaluate_uvdoc_gate(im_flat, layout_result=lay_pp_skew)
        assert dec_pp_skew.should_unwarp and dec_pp_skew.reason == "geo_3d_deform"

        # 2) Fix B (Warping/PPT_Catalysis_016 pattern): tight quads ang_rng≈4.2° (<5.5°), cy=0.0101 (>=0.008), bg>=75
        tight_blks = [
            PPDocLayoutV4Block("table", 0.94, _make_tilted_quad_px(30, 80, 220, 120, -2.0), 0, label="table"),
            PPDocLayoutV4Block("text", 0.92, _make_tilted_quad_px(30, 240, 220, 100, 2.2), 1, label="title"),
        ]
        lay_uz_warp = LayoutPageResult(
            blocks=tight_blks,
            deform=DeformPrediction(
                roll_deg=-2.6, quadrant_prob=0.0, shear_deg=-0.03, keystone_h=-0.0102, keystone_v=-0.0095,
                curve_amp_x=0.0061, curve_amp_y=0.0101,
            ),
            image_width=im_grad.width,
            image_height=im_grad.height,
        )
        dec_uz_warp = evaluate_uvdoc_gate(im_grad, layout_result=lay_uz_warp)
        assert dec_uz_warp.should_unwarp and dec_uz_warp.reason == "geo_3d_deform"

        # Flat lighting (im_flat, bg<75) with tight quads ang_rng<5.5° does NOT falsely trigger Fix B!
        dec_uz_flat_skip = evaluate_uvdoc_gate(im_flat, layout_result=lay_uz_warp)
        assert not dec_uz_flat_skip.should_unwarp
    finally:
        im_flat.close()
        im_grad.close()


# ---------------------------------------------------------------------------
# Uzhi-Layout v2.0: 4-Quadrant Orientation Passthrough (0 / +90 / +180 / -90 CCW)
# ---------------------------------------------------------------------------


def test_v20_four_quadrant_orientation_passthrough_and_needs_90_rotation() -> None:
    """Verify Uzhi-Layout v2.0 fused 4-quadrant angles pass through cleanly with quadrant_prob=0.95."""
    from uzhi_ocr_luma.uzhi_layout_v1 import UZHI_DEFORM_SCALES

    roll_scale = float(UZHI_DEFORM_SCALES[0])
    logits = np.full((1, 2, len(UZHI_LAYOUT_21_CLASSES)), -10.0, dtype=np.float32)
    logits[0, 0, 0] = 3.0  # text
    quads = np.zeros((1, 2, 8), dtype=np.float32)
    quads[0, 0] = _make_quad(0.10, 0.10, 0.80, 0.30)
    g = np.zeros((1, 2, 2), dtype=np.float32)
    s = np.zeros((1, 2, 2), dtype=np.float32)

    cases = [
        # (raw_roll_deg, exp_roll_deg, exp_qprob, exp_qdeg, exp_needs_90, exp_needs_skew)
        (0.0, 0.0, 0.0, 0, False, False),
        (3.5, 3.5, 0.0, 0, False, False),
        (-14.2, -14.2, 0.0, 0, False, True),
        (90.0, 90.0, 0.95, 90, True, False),
        (93.4, 93.4, 0.95, 90, True, False),
        (85.2, 85.2, 0.95, 90, True, False),
        (180.0, 180.0, 0.95, 180, True, False),
        (176.8, 176.8, 0.95, 180, True, False),
        (-180.0, 180.0, 0.95, 180, True, False),
        (-90.0, -90.0, 0.95, 270, True, False),
        (-86.5, -86.5, 0.95, 270, True, False),
        (-94.8, -94.8, 0.95, 270, True, False),
        # Ambiguous mid-band (44 < |raw| < 65) and 45-deg diagonal (>25 from quadrant) -> zeroed safely
        (55.0, 0.0, 0.0, 0, False, False),
        (-52.0, 0.0, 0.0, 0, False, False),
        (135.0, 0.0, 0.0, 0, False, False),
    ]
    for raw_roll, exp_roll, exp_qp, exp_qdeg, exp_rot90, exp_skew in cases:
        d = np.array([[raw_roll / roll_scale, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        res = postprocess_uzhi_layout_v1_outputs(logits, quads, g, s, d, 1000, 1000, apply_nms=True)
        assert abs(res.deform.roll_deg - exp_roll) < 0.01, f"raw={raw_roll}: got roll={res.deform.roll_deg}"
        assert abs(res.deform.quadrant_prob - exp_qp) < 1e-5, f"raw={raw_roll}: got qp={res.deform.quadrant_prob}"
        assert res.deform.quadrant_deg == exp_qdeg, f"raw={raw_roll}: got qdeg={res.deform.quadrant_deg}"
        assert res.deform.needs_90_rotation() is exp_rot90, f"raw={raw_roll}: needs_90={res.deform.needs_90_rotation()}"
        assert res.deform.needs_skew_correction() is exp_skew, f"raw={raw_roll}: needs_skew={res.deform.needs_skew_correction()}"




