"""Comprehensive unit tests for 1.7-Stage High-Res On-Demand Table & Formula upgrades."""

from __future__ import annotations

import asyncio

from PIL import Image

from uzhi_ocr_luma import UzhiOCRLumaConfig
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_display_formula_p9c
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    _build_v150_highres_ondemand_view,
    _compute_safe_horizontal_pads,
    _probe_table_pair_visual_triggers,
    build_v148_four_views,
    cluster_clean_table_views,
    evaluate_v148_table_candidate_gate,
    run_v14plus_multiview_consensus,
)


def _rect_block(cat: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.95) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=cat,
        confidence=conf,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        reading_order_rank=0,
    )


def test_profile_enables_highres_ondemand_only_in_high_precision_table() -> None:
    std = UzhiOCRLumaConfig(serve_profile="standard")
    lean = UzhiOCRLumaConfig(serve_profile="lean_fast")
    hp = UzhiOCRLumaConfig(serve_profile="high_precision_table")
    assert std.enable_v150_highres_ondemand_recovery is False
    assert lean.enable_v150_highres_ondemand_recovery is False
    assert hp.enable_v150_highres_ondemand_recovery is True


def test_compute_safe_horizontal_pads_expands_isolated_and_clamps_neighbor() -> None:
    target = (200, 100, 1400, 1000)
    # Isolated table (only itself in layout): expands proportionally to 0.05 * 1200 = 60px
    pad_l, pad_r = _compute_safe_horizontal_pads(target, [_rect_block("table", 200, 100, 1400, 1000)], 1700, 2200)
    assert pad_l == 60 and pad_r == 60

    # Neighboring text column 16px to the right: clamps right pad safely, leaves left pad expanded
    neighbor_r = _rect_block("text", 1416, 150, 1680, 900)
    pad_l2, pad_r2 = _compute_safe_horizontal_pads(target, [neighbor_r], 1700, 2200)
    assert pad_l2 == 60
    assert pad_r2 == 12


def test_build_v148_four_views_uses_native_prompt_and_large_crop_cap_when_enabled() -> None:
    # Large 2400x2000 (4.8MP) crop on a 3000x2600 page: preserved >3.5MP when enabled
    im = Image.new("RGB", (3000, 2600), (255, 255, 255))
    try:
        views_off, rb_off = build_v148_four_views(
            im,
            (200, 200, 2600, 2200),
            v1_html="<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>",
            default_prompt="NATIVE_DOC_PROMPT",
            highres_ondemand_enabled=False,
        )
        views_on, rb_on = build_v148_four_views(
            im,
            (200, 200, 2600, 2200),
            v1_html="<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>",
            default_prompt="NATIVE_DOC_PROMPT",
            highres_ondemand_enabled=True,
        )
        try:
            v3_off = views_off[2]
            v3_on = views_on[2]
            assert v3_off["prompt"] != "NATIVE_DOC_PROMPT"
            assert v3_on["prompt"] == "NATIVE_DOC_PROMPT"
            # With large_crop_max_pixels=6MP, the 4.8MP crop retains >4.2MP instead of shrinking to 3.5MP
            assert v3_on["image"].width * v3_on["image"].height > v3_off["image"].width * v3_off["image"].height
        finally:
            rb_off.close()
            rb_on.close()
            for v in views_off + views_on:
                v["image"].close()
    finally:
        im.close()


def test_highres_ondemand_single_view_builder() -> None:
    im = Image.new("RGB", (2000, 3000), (255, 255, 255))
    try:
        views, rb = _build_v150_highres_ondemand_view(im, (100, 100, 1200, 1800), default_prompt="DOC_P")
        try:
            assert len(views) == 1
            assert views[0]["view_id"] == "v1_highres_ondemand_t0"
            assert views[0]["prompt"] == "DOC_P"
            assert views[0]["temperature"] == 0.0
        finally:
            rb.close()
            for v in views:
                v["image"].close()
    finally:
        im.close()


def test_t2d_silent_dropped_column_recovery_and_empty_cell_guard() -> None:
    # 5-row, 6-col table missing its 7th column; candidate recovers 7th column with 1 blank header cell (+1 empty)
    v1 = (
        "<table>"
        "<tr><td>Item</td><td>C1</td><td>C2</td><td>C3</td><td>C4</td><td>C5</td></tr>"
        "<tr><td>A</td><td>10</td><td>20</td><td>30</td><td>40</td><td>50</td></tr>"
        "<tr><td>B</td><td>11</td><td>21</td><td>31</td><td>41</td><td>51</td></tr>"
        "<tr><td>C</td><td>12</td><td>22</td><td>32</td><td>42</td><td>52</td></tr>"
        "<tr><td>D</td><td>13</td><td>23</td><td>33</td><td>43</td><td>53</td></tr>"
        "</table>"
    )
    cand = (
        "<table>"
        "<tr><td>Item</td><td>C1</td><td>C2</td><td>C3</td><td>C4</td><td>C5</td><td></td></tr>"
        "<tr><td>A</td><td>10</td><td>20</td><td>30</td><td>40</td><td>50</td><td>60</td></tr>"
        "<tr><td>B</td><td>11</td><td>21</td><td>31</td><td>41</td><td>51</td><td>61</td></tr>"
        "<tr><td>C</td><td>12</td><td>22</td><td>32</td><td>42</td><td>52</td><td>62</td></tr>"
        "<tr><td>D</td><td>13</td><td>23</td><td>33</td><td>43</td><td>53</td><td>63</td></tr>"
        "</table>"
    )
    vm_good = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.70,
        "cand_rb": 0.69,
        "rb_delta": -0.010,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.52,
        "cand_topo": 0.59,
        "delta_topo": 0.070,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1, cand, n_agree=1, vis_metrics=vm_good, enable_highres_ondemand_gates=True
    )
    assert ok is True
    assert why == "ACCEPT_V148_T2D_LOSSLESS_COL_RECOVERY"

    # Negative guard: without strong topology gain, single-view column addition must be rejected
    vm_weak = {**vm_good, "cand_topo": 0.53, "delta_topo": 0.010}
    ok_bad, _, _ = evaluate_v148_table_candidate_gate(
        v1, cand, n_agree=1, vis_metrics=vm_weak, enable_highres_ondemand_gates=True
    )
    assert ok_bad is False


def test_tier2b_three_view_colspan_consolidation() -> None:
    v1 = (
        "<table>"
        "<tr><td>Metric</td><td>Y1</td><td>Y2</td><td>Y3</td><td>Y4</td></tr>"
        "<tr><td>Section A</td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>Alpha</td><td>100</td><td>110</td><td>120</td><td>130</td></tr>"
        "<tr><td>Section B</td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>Beta</td><td>200</td><td>210</td><td>220</td><td>230</td></tr>"
        "</table>"
    )
    cand = (
        "<table>"
        "<tr><td>Metric</td><td>Y1</td><td>Y2</td><td>Y3</td><td>Y4</td></tr>"
        '<tr><td colspan="5">Section A</td></tr>'
        "<tr><td>Alpha</td><td>100</td><td>110</td><td>120</td><td>130</td></tr>"
        '<tr><td colspan="5">Section B</td></tr>'
        "<tr><td>Beta</td><td>200</td><td>210</td><td>220</td><td>230</td></tr>"
        "</table>"
    )
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.62,
        "cand_rb": 0.59,
        "rb_delta": -0.030,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.60,
        "cand_topo": 0.57,
        "delta_topo": -0.030,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1, cand, n_agree=2, vis_metrics=vm, enable_highres_ondemand_gates=True
    )
    assert ok is True
    assert why == "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION"


def test_downscaled_samegrid_cell_recovery_and_digit_drop_veto() -> None:
    v1 = (
        "<table>"
        "<tr><td>Country</td><td>GDP</td><td>CPI</td></tr>"
        "<tr><td>Alpha</td><td>3.6</td><td>2.1</td></tr>"
        "<tr><td>Beta</td><td>1.8</td><td>4.5</td></tr>"
        "</table>"
    )
    cand_fix = (
        "<table>"
        "<tr><td>Country</td><td>GDP</td><td>CPI</td></tr>"
        "<tr><td>Alpha</td><td>3.8</td><td>2.1</td></tr>"
        "<tr><td>Beta</td><td>1.8</td><td>4.5</td></tr>"
        "</table>"
    )
    cand_drop = (
        "<table>"
        "<tr><td>Country</td><td>GDP</td><td>CPI</td></tr>"
        "<tr><td>Alpha</td><td>3</td><td>2.1</td></tr>"
        "<tr><td>Beta</td><td>1.8</td><td>4.5</td></tr>"
        "</table>"
    )
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.58,
        "cand_rb": 0.62,
        "rb_delta": 0.040,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.55,
        "cand_topo": 0.58,
        "delta_topo": 0.030,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1, cand_fix, n_agree=1, vis_metrics=vm, is_downscaled_page=True, enable_highres_ondemand_gates=True
    )
    assert ok is True
    assert why == "ACCEPT_V150_DOWNSCALED_HIGHRES_CELL_RECOVERY"

    # Must reject if candidate drops any digit
    ok_drop, _, _ = evaluate_v148_table_candidate_gate(
        v1, cand_drop, n_agree=2, vis_metrics=vm, is_downscaled_page=True, enable_highres_ondemand_gates=True
    )
    assert ok_drop is False


def test_severely_broken_v1_near_clean_column_rescue() -> None:
    # Ragged 3-col broken v1 missing its 4th column; candidate recovers 4th column with 1 ragged row out of 8 (12.5%)
    v1 = (
        "<table>"
        "<tr><td>Name</td><td>V1</td><td>V2</td></tr>"
        "<tr><td>R1</td><td>10</td><td>20</td></tr>"
        "<tr><td>R2</td><td>11</td></tr>"
        "<tr><td>R3</td><td>12</td><td>22</td></tr>"
        "<tr><td>R4</td><td>13</td><td>23</td></tr>"
        "<tr><td>R5</td><td>14</td><td>24</td></tr>"
        "<tr><td>R6</td><td>15</td><td>25</td></tr>"
        "<tr><td>R7</td><td>16</td><td>26</td></tr>"
        "</table>"
    )
    cand = (
        "<table>"
        "<tr><td>Name</td><td>V1</td><td>V2</td><td>V3</td></tr>"
        "<tr><td>R1</td><td>10</td><td>20</td><td>30</td></tr>"
        "<tr><td>R2</td><td>11</td><td>21</td><td>31</td></tr>"
        "<tr><td>R3</td><td>12</td><td>22</td><td>32</td></tr>"
        "<tr><td>R4</td><td>13</td><td>23</td><td>33</td></tr>"
        "<tr><td>R5</td><td>14</td><td>24</td><td>34</td></tr>"
        "<tr><td>R6</td><td>15</td><td>25</td><td>35</td></tr>"
        "<tr><td>R7</td><td>16</td><td>26</td></tr>"
        "</table>"
    )
    clusters, status = cluster_clean_table_views(v1, {"v3_ctx1p5x_t0": cand}, allow_near_clean_broken_rescue=True)
    assert len(clusters) == 1
    assert status["v3_ctx1p5x_t0"] == "near_clean_col_rescue"

    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.21,
        "cand_rb": 0.23,
        "rb_delta": 0.020,
        "v1_struct_factor": 0.90,
        "cand_struct_factor": 0.90,
        "v1_topo": 0.10,
        "cand_topo": 0.12,
        "delta_topo": 0.020,
        "v1_col_collapse": True,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1, cand, n_agree=1, vis_metrics=vm, enable_highres_ondemand_gates=True
    )
    assert ok is True
    assert why == "ACCEPT_V150_T1_NEAR_CLEAN_COL_RESCUE"


def test_p9c_formula_unwrap_bordered_array_pair_and_idempotence() -> None:
    raw = (
        r"$$m_{e}=\frac{\left|\begin{array}{cccc}e e&s s&r^{2}r^{2}&s r^{2}s r^{2}\end{array}\right|}"
        r"{e\left|\begin{array}{cccc}1&1&-1&1\end{array}\right|}$$"
    )
    fixed, rules = normalize_display_formula_p9c(raw)
    assert "fm_unwrap_bordered_array_pair" in rules
    assert r"\begin{array}{c|cccc}" in fixed
    assert r"\hline e & 1&1&-1&1" in fixed
    # Strictly idempotent
    fixed2, rules2 = normalize_display_formula_p9c(fixed)
    assert fixed2 == fixed
    assert not rules2

    # Multi-row determinant ratio MUST NOT be touched
    det_ratio = (
        r"$$\frac{\left|\begin{array}{cc}a&b\\c&d\end{array}\right|}"
        r"{k\left|\begin{array}{cc}1&0\\0&1\end{array}\right|}$$"
    )
    same, rules_det = normalize_display_formula_p9c(det_ratio)
    assert same == det_ratio
    assert "fm_unwrap_bordered_array_pair" not in rules_det


def test_probe_triggers_ondemand_single_view_and_stage3_downscaled_skip() -> None:
    im = Image.new("RGB", (3600, 3200), (255, 255, 255))  # 11.52MP > 8.29MP
    tbl = (
        "<table>"
        "<tr><td>A</td><td>B</td><td>C</td><td>D</td><td>E</td><td>F</td></tr>"
        "<tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>6</td></tr>"
        "<tr><td>7</td><td>8</td><td>9</td><td>10</td><td>11</td><td>12</td></tr>"
        "<tr><td>13</td><td>14</td><td>15</td><td>16</td><td>17</td><td>18</td></tr>"
        "</table>"
    )
    layout = LayoutPageResult(blocks=[_rect_block("table", 100, 100, 1800, 900)], image_width=3600, image_height=3200, elapsed_ms=1.0)

    def _mock_scorer(_crop, _v1, cands):
        return [{
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.70,
            "v1_topo": 0.52,
            "v1_hyb": 0.63,
            "v1_col_collapse": False,
            "cand_span_balance_ok": True,
        } for _ in cands]

    async def _run() -> None:
        from uzhi_ocr_luma.zero_lora_v14plus_refiner import analyze_table_html_dom

        dom = analyze_table_html_dom(tbl)
        probe = await _probe_table_pair_visual_triggers(
            im,
            tbl,
            dom,
            False,
            (100, 100, 1800, 900),
            seal_boxes=(),
            n_layout_tbls=1,
            n_span_tbls=1,
            table_visual_scorer=_mock_scorer,
            enable_broadsheet_highres_trigger=False,
            require_low_rb_or_dom_trigger=True,
            enable_highres_ondemand_recovery=True,
            max_input_pixels=8_294_400,
        )
        assert probe is not None
        assert "V150_WIDE_TOPO_COL_DEFICIT" in probe["reasons"]
        assert probe["ondemand_single_view_only"] is True
        assert probe["is_downscaled_page"] is True

        # Stage-3 skips redundant full-page views on >8.29MP intact pages when enabled
        called = 0

        async def _never_call(*_args, **_kwargs):
            nonlocal called
            called += 1
            return tbl

        out_md, c = await run_v14plus_multiview_consensus(
            im,
            tbl,
            layout,
            _never_call,
            [],
            default_prompt="P",
            enable_table_consensus=True,
            enable_formula_mbr=False,
            skip_downscaled_fullpage_views=True,
            max_input_pixels=8_294_400,
            table_visual_scorer=_mock_scorer,
        )
        assert c == 0
        assert called == 0
        assert out_md == tbl

    try:
        asyncio.run(_run())
    finally:
        im.close()


def test_deterministic_section_divider_consolidation_accepts_and_guards_sparse_tables() -> None:
    # 16-row table with 4 unmerged section-divider rows (16 empty filler cells -> 4 colspans)
    rows_v1 = ["<tr><td>Metric</td><td>Q1</td><td>Q2</td><td>Q3</td><td>Q4</td></tr>"]
    rows_c = ["<tr><td>Metric</td><td>Q1</td><td>Q2</td><td>Q3</td><td>Q4</td></tr>"]
    names = ["Operating Activities", "Investing Activities", "Financing Activities", "Summary Total"]
    for s, sec_name in enumerate(names):
        rows_v1.append(f"<tr><td>{sec_name}</td><td></td><td></td><td></td><td></td></tr>")
        rows_c.append(f'<tr><td colspan="5">{sec_name}</td></tr>')
        for r in range(3):
            v = 10 * s + r + 1
            row = f"<tr><td>Item {s}-{r}</td><td>{v}</td><td>{v+1}</td><td>{v+2}</td><td>{v+3}</td></tr>"
            rows_v1.append(row)
            rows_c.append(row)
    v1 = "<table>" + "".join(rows_v1) + "</table>"
    cand = "<table>" + "".join(rows_c) + "</table>"
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.90,
        "cand_rb": 0.87,
        "rb_delta": -0.030,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.89,
        "cand_topo": 0.86,
        "delta_topo": -0.030,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1, cand, n_agree=1, vis_metrics=vm, enable_highres_ondemand_gates=True
    )
    assert ok is True
    assert why == "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION"

    # Guard: if numbers are dropped, must reject even on section-divider tables
    cand_bad = cand.replace("<td>12</td>", "<td>99</td>", 1)
    ok_bad, _, _ = evaluate_v148_table_candidate_gate(
        v1, cand_bad, n_agree=1, vis_metrics=vm, enable_highres_ondemand_gates=True
    )
    assert ok_bad is False


def test_t2d_single_view_merged_header_and_downscaled_full_col_recovery() -> None:
    # 1) Same-row merged-header table (10 rows, recovers +1 col with 6 populated cells + 1 empty header cell)
    v1_rows = [
        '<tr><td rowspan="2">Region</td><td colspan="3">Metrics</td></tr>',
        "<tr><td>A</td><td>B</td><td>C</td></tr>",
    ]
    c_rows = [
        '<tr><td rowspan="2">Region</td><td colspan="3">Metrics</td><td>Extra</td></tr>',
        "<tr><td>A</td><td>B</td><td>C</td><td></td></tr>",
    ]
    for i in range(8):
        v1_rows.append(f"<tr><td>R{i}</td><td>{i+1}.1</td><td>{i+2}.2</td><td>{i+3}.3</td></tr>")
        extra_cell = f"{i+4}.4" if i < 7 else ""
        c_rows.append(f"<tr><td>R{i}</td><td>{i+1}.1</td><td>{i+2}.2</td><td>{i+3}.3</td><td>{extra_cell}</td></tr>")
    v1 = "<table>" + "".join(v1_rows) + "</table>"
    cand = "<table>" + "".join(c_rows) + "</table>"
    vm_topo = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.70,
        "cand_rb": 0.69,
        "rb_delta": -0.010,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.52,
        "cand_topo": 0.555,
        "delta_topo": 0.035,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1, cand, n_agree=1, vis_metrics=vm_topo, enable_highres_ondemand_gates=True
    )
    assert ok is True
    assert why == "ACCEPT_V148_T2D_LOSSLESS_COL_RECOVERY"

    # 2) Downscaled dense table recovering dropped 4th column with 1 merged header row (orig_tr - 1)
    d_v1_rows = ["<tr><td>Fund</td><td>NAV</td><td>CHG</td></tr>", "<tr><td>Subtitle</td><td>USD</td><td>1D</td></tr>"]
    d_c_rows = ["<tr><td>Fund Subtitle</td><td>NAV USD</td><td>CHG 1D</td><td>YTD</td></tr>"]
    for i in range(18):
        d_v1_rows.append(f"<tr><td>Fund {i}</td><td>{10+i}.25</td><td>+0.{i}</td></tr>")
        d_c_rows.append(f"<tr><td>Fund {i}</td><td>{10+i}.25</td><td>+0.{i}</td><td>+{i+5}.4%</td></tr>")
    d_v1 = "<table>" + "".join(d_v1_rows) + "</table>"
    d_c = "<table>" + "".join(d_c_rows) + "</table>"
    vm_ds = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.69,
        "cand_rb": 0.705,
        "rb_delta": 0.015,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.68,
        "cand_topo": 0.64,
        "delta_topo": -0.040,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok_ds, why_ds, _ = evaluate_v148_table_candidate_gate(
        d_v1, d_c, n_agree=1, vis_metrics=vm_ds, is_downscaled_page=True, enable_highres_ondemand_gates=True
    )
    assert ok_ds is True
    assert why_ds == "ACCEPT_V148_T2D_LOSSLESS_COL_RECOVERY"


def test_ondemand_view_keeps_tight_horizontal_padding() -> None:
    from uzhi_ocr_luma.zero_lora_v150_pipeline import _build_v150_highres_ondemand_view

    im = Image.new("RGB", (2000, 1200), (255, 255, 255))
    try:
        views, rb_crop = _build_v150_highres_ondemand_view(
            im, (400, 200, 1400, 700), default_prompt="DEFAULT", layout_blocks=[]
        )
        # Raw width=1000 + 2*max_pad_x(<=24) = <=1048 -> scaled 1.5x <= 1572 + 48 border = <= 1620
        assert len(views) == 1
        assert views[0]["image"].width <= 1624
        views[0]["image"].close()
        rb_crop.close()
    finally:
        im.close()


def test_residual_pairing_does_not_suppress_omitted_table_when_duplicate_or_shifted() -> None:
    from uzhi_ocr_luma.table_multitable_pairing import (
        pair_residual_truncated_spans,
        solve_bipartite_table_matching,
    )

    t_a = "<table><tr><td>Alpha</td><td>101</td></tr><tr><td>Beta</td><td>202</td></tr></table>"
    t_b = "<table><tr><td>Gamma</td><td>303</td></tr><tr><td>Delta</td><td>404</td></tr></table>"
    t_omitted = "<table><tr><td>Nikkei</td><td>40083</td></tr><tr><td>FTSE</td><td>8245</td></tr></table>"

    # Equal count (3 boxes vs 3 spans), where Stage-1 duplicated t_b and omitted t_omitted,
    # and reading order shifted (swap_count > 0). Box 1 (t_omitted) MUST remain unmatched!
    boxes = [t_a, t_omitted, t_b]
    spans = [t_a, t_b, t_b]
    raw = solve_bipartite_table_matching(boxes, spans, min_f1=0.40)
    refined = pair_residual_truncated_spans(raw, boxes, spans)
    assert 1 in refined.unmatched_box_idxs

    # Same-slot unshifted truncated table (swap_count == 0, non-duplicate) MUST still pair cleanly
    t_b_garbled = "<table><tr><td>Noise</td><td>999</td></tr></table>"
    boxes2 = [t_a, t_b]
    spans2 = [t_a, t_b_garbled]
    raw2 = solve_bipartite_table_matching(boxes2, spans2, min_f1=0.40)
    refined2 = pair_residual_truncated_spans(raw2, boxes2, spans2)
    assert refined2.span_to_box.get(1) == 1


def test_build_v148_four_views_preserves_table_crop_prompt_on_section_divider_rows() -> None:
    """Guard: tables with empty-padded section divider rows keep TABLE_CROP_PROMPT on v3 for colspan consensus."""
    sec_div_html = (
        "<table>"
        "<tr><td>Metric</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td><td>2024E</td></tr>"
        "<tr><td>Growth</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>Revenue</td><td>10.0%</td><td>12.0%</td><td>14.0%</td><td>15.0%</td><td>16.0%</td></tr>"
        "<tr><td>Profit</td><td>8.0%</td><td>9.5%</td><td>11.0%</td><td>12.5%</td><td>13.0%</td></tr>"
        "<tr><td>Margin</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>Gross</td><td>30.0%</td><td>31.0%</td><td>32.0%</td><td>33.0%</td><td>34.0%</td></tr>"
        "<tr><td>Net</td><td>14.0%</td><td>14.5%</td><td>15.0%</td><td>15.5%</td><td>16.0%</td></tr>"
        "</table>"
    )
    im = Image.new("RGB", (1655, 2340), (255, 255, 255))
    try:
        views, rb = build_v148_four_views(
            im,
            (100, 100, 1500, 900),
            v1_html=sec_div_html,
            default_prompt="NATIVE_DOC_PROMPT",
            highres_ondemand_enabled=True,
        )
        try:
            assert views[0]["prompt"] != "NATIVE_DOC_PROMPT"
            assert views[2]["prompt"] == views[0]["prompt"]
        finally:
            rb.close()
            for v in views:
                v["image"].close()
    finally:
        im.close()


def test_v3110_package_version() -> None:
    from uzhi_ocr_luma import __version__

    assert __version__ == "3.4.0"
