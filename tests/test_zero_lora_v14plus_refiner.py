"""Full unit & integration test suite for Zero-LoRA v1.4+ refiner, P9c normalizer, and engine wiring."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

from PIL import Image

import uzhi_ocr_luma
from uzhi_ocr_luma import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    TableCandidateView,
    TableMbrRecord,
    UzhiOCRLumaConfig,
    ZeroLoraTableRecord,
    analyze_table_html_dom,
    apply_span_locked_refinement,
    evaluate_zero_lora_v14plus_table_consensus,
    extract_locked_spans,
    gate_cached_table_upgrade_zero_lora,
    has_table_repetition_loop_pure,
    normalize_display_formula_p9c,
    normalize_table_html_p9c,
    should_accept_table_free_lowres_p6_upgrade,
    should_allow_stage0_geometry_mutation,
    splice_refined_spans_with_byte_lock,
    verify_prose_byte_lock,
)
from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    are_table_boxes_cleanly_separated,
    evaluate_merged_table_split_gate,
    merge_lowres_upscaled_output,
    restore_display_formula_delimiters,
)
from uzhi_ocr_luma.cli import build_parser
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block


def _mk_table(rows: list[list[str]]) -> str:
    return "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


# ---------------------------------------------------------------------------
# Pure-Stdlib Core Install & Public Export Guarantees
# ---------------------------------------------------------------------------


def test_zero_lora_v14plus_module_is_100pct_pure_stdlib() -> None:
    mod_path = Path(uzhi_ocr_luma.__file__).resolve().parent / "zero_lora_v14plus_refiner.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    forbidden = {"numpy", "cv2", "onnxruntime", "PIL", "lxml", "apted", "torch", "httpx"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Non-stdlib imports detected: {imported & forbidden}"


# ---------------------------------------------------------------------------
# Module A: Strict Prose/RO Byte-Lock Wrapper Tests
# ---------------------------------------------------------------------------


def test_prose_byte_lock_preserves_every_prose_byte_and_inline_img() -> None:
    base_md = (
        "# 优质标题\n\n"
        "第一段正文含行内公式 $x^2 + y^2 = 1$ 和图片标签：\n\n"
        '<img src="images/bbox_100_200_300_400.jpg" />\n\n'
        "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>\n\n"
        "中间段落必须逐字节不变。\n\n"
        "$$ E = mc^2 $$\n\n"
        "结尾段落 31 普华永道。\n"
    )
    out = apply_span_locked_refinement(
        base_md,
        table_replacements={0: "<table><tr><td>A</td><td>10</td></tr><tr><td>B</td><td>20</td></tr></table>"},
        formula_replacements={0: "$$ E = m c^{2} $$"},
    )
    assert verify_prose_byte_lock(base_md, out) is True
    assert '<img src="images/bbox_100_200_300_400.jpg" />' in out
    assert "31 普华永道" in out
    assert "<td>10</td>" in out
    assert "$$ E = m c^{2} $$" in out


def test_prose_byte_lock_rejects_corrupted_span_replacement() -> None:
    base_md = "Intro\n\n<table><tr><td>A</td><td>1</td></tr></table>\n\nOutro"
    bad_tbl = "<table><tr><td>A</td></tr></table> extra prose leak <table><tr><td>B</td></tr></table>"
    out = apply_span_locked_refinement(base_md, table_replacements={0: bad_tbl})
    assert out == base_md
    assert verify_prose_byte_lock(base_md, out) is True


def test_prose_byte_lock_formula_inside_table_not_double_counted() -> None:
    base_md = (
        "Before\n\n"
        "<table><tr><td>$$a+b$$</td><td>1</td></tr></table>\n\n"
        "$$x = y$$\n\n"
        "After"
    )
    tbls, fms, all_s = extract_locked_spans(base_md)
    assert len(tbls) == 1
    assert len(fms) == 1
    assert fms[0].text == "$$x = y$$"
    assert len(all_s) == 2

    out = apply_span_locked_refinement(base_md, formula_replacements={0: "$$x = z$$"})
    assert "<td>$$a+b$$</td>" in out
    assert "$$x = z$$" in out
    assert verify_prose_byte_lock(base_md, out) is True


def test_splice_refined_spans_blocks_uvdoc_prose_corruption_while_keeping_formula_upgrade() -> None:
    base_v1 = "优质标题\n\n31 普华永道\n\n$$ \\int_0^1 x dx $$\n"
    drifted = "## 质标题\n\n31 英化永道\n\n$$ \\int_{0}^{1} x \\, dx $$\n\n[优质标题]\n"
    spliced, stats = splice_refined_spans_with_byte_lock(base_v1, drifted)
    assert verify_prose_byte_lock(base_v1, spliced) is True
    assert "优质标题" in spliced and "31 普华永道" in spliced and "英化永道" not in spliced
    assert r"$$ \int_{0}^{1} x \, dx $$" in spliced
    assert stats["formulas_upgraded"] == 1


def test_stage0_geometry_guard_blocks_colored_digital_slides() -> None:
    ok_slide, reason_slide = should_allow_stage0_geometry_mutation(
        is_digital_clean_flag=False, med_sat=33.0, rgb_p50=144.0, bg_range=104.0
    )
    assert ok_slide is False
    assert reason_slide == "colored_slide_or_poster_protected"

    ok_cam, reason_cam = should_allow_stage0_geometry_mutation(
        is_digital_clean_flag=False, med_sat=4.2, rgb_p50=210.0, bg_range=85.0
    )
    assert ok_cam is True
    assert reason_cam == "allow_camera_restore"


# ---------------------------------------------------------------------------
# Module B: P9c Universal Table HTML Grid & Hygiene Normalizer Tests
# ---------------------------------------------------------------------------


def test_p9c_leaves_clean_table_byte_identical() -> None:
    clean = "<table border=1><tr><td>Item</td><td>2024</td></tr><tr><td>Rev</td><td>100</td></tr></table>"
    assert normalize_table_html_p9c(clean) == (clean, [])


def test_p9c_empty_tr_collapse_trailing_and_body_preserves_header_empty_tr() -> None:
    trailing_ghost = (
        "<table>"
        "<tr><td>Cat</td><td>Sub</td><td>Val</td></tr>"
        '<tr><td rowspan="3">A</td><td>x</td><td>1</td></tr>'
        '<tr><td rowspan="2">y</td><td rowspan="2">2</td></tr>'
        "<tr></tr>"
        "</table>"
    )
    out, rules = normalize_table_html_p9c(trailing_ghost)
    assert "p9c_empty_tr_collapse" in rules
    assert "<tr></tr>" not in out
    assert 'rowspan="2">A</td>' in out
    assert ">y</td>" in out and 'rowspan="2">y' not in out
    assert normalize_table_html_p9c(out) == (out, [])

    hdr_empty = (
        "<table>"
        '<tr><td rowspan="2">Metric</td><td rowspan="2">2024</td><td rowspan="2">2025</td></tr>'
        "<tr></tr>"
        "<tr><td>Rev</td><td>10</td><td>20</td></tr>"
        "</table>"
    )
    assert normalize_table_html_p9c(hdr_empty) == (hdr_empty, [])


def test_p9c_rowspan_clamp_and_banner_colspan_fixes() -> None:
    overflow = '<table><tr><td rowspan="5">Grp</td><td>r1</td></tr><tr><td>r2</td></tr></table>'
    out_ov, rules_ov = normalize_table_html_p9c(overflow)
    assert "p9c_rowspan_clamp" in rules_ov
    assert 'rowspan="2">Grp</td>' in out_ov
    assert normalize_table_html_p9c(out_ov) == (out_ov, [])

    ragged_banner = (
        "<table>"
        '<tr><td rowspan="2"></td><td colspan="5">Diet group</td></tr>'
        "<tr><td>Control</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td>Wt</td><td>3.9</td><td>3.8</td><td>3.7</td><td>3.6</td><td>3.5</td><td>3.4</td></tr>"
        "<tr><td>Gain</td><td>10</td><td>11</td><td>12</td><td>13</td><td>14</td><td>15</td></tr>"
        "</table>"
    )
    out_b, rules_b = normalize_table_html_p9c(ragged_banner)
    assert "p9c_single_banner_colspan_fix" in rules_b
    assert 'colspan="6">Diet group</td>' in out_b
    assert analyze_table_html_dom(out_b).is_ragged is False
    assert normalize_table_html_p9c(out_b) == (out_b, [])

    ragged_single = (
        "<table>"
        '<tr><td colspan="5">FUTURES</td></tr>'
        "<tr><td>A</td><td>B</td><td>C</td><td>D</td><td>E</td><td>F</td><td>G</td><td>H</td></tr>"
        "<tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>6</td><td>7</td><td>8</td></tr>"
        "<tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>6</td><td>7</td><td>8</td></tr>"
        "</table>"
    )
    out_s, rules_s = normalize_table_html_p9c(ragged_single)
    assert "p9c_single_cell_banner_colspan_fix" in rules_s
    assert 'colspan="8">FUTURES</td>' in out_s
    assert analyze_table_html_dom(out_s).is_ragged is False
    assert normalize_table_html_p9c(out_s) == (out_s, [])


def test_p9c_trailing_blank_filler_flat_row_only_and_preserves_forms_and_rowspans() -> None:
    ragged_flat = (
        "<table>"
        "<tr><td>Region</td><td>A</td><td>B</td><td>C</td><td>D</td><td>E</td></tr>"
        "<tr><td>North</td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>City1</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td>City2</td><td>6</td><td>7</td><td>8</td><td>9</td><td>10</td></tr>"
        "<tr><td>City3</td><td>11</td><td>12</td><td>13</td><td>14</td><td>15</td></tr>"
        "</table>"
    )
    out, rules = normalize_table_html_p9c(ragged_flat)
    assert "p9c_trailing_blank_filler_pad" in rules
    assert analyze_table_html_dom(out).is_ragged is False
    assert normalize_table_html_p9c(out) == (out, [])

    # Balanced fillable form must remain untouched
    form_tbl = "<table><tr><td>Name</td><td></td></tr><tr><td>Age</td><td></td></tr><tr><td></td><td></td></tr></table>"
    assert normalize_table_html_p9c(form_tbl) == (form_tbl, [])

    # Row inside active vertical rowspan block (occ_above > 0) must NOT be padded
    rowspan_tbl = (
        "<table>"
        "<tr><td>Cat</td><td>Sub</td><td>A</td><td>B</td><td>C</td></tr>"
        '<tr><td rowspan="2">G1</td><td>s1</td><td>1</td><td>2</td><td>3</td></tr>'
        "<tr><td>s2</td><td></td><td></td></tr>"
        "<tr><td>G2</td><td>s3</td><td>4</td><td>5</td><td>6</td></tr>"
        "<tr><td>G3</td><td>s4</td><td>7</td><td>8</td><td>9</td></tr>"
        "<tr><td>G4</td><td>s5</td><td>10</td><td>11</td><td>12</td></tr>"
        "</table>"
    )
    assert normalize_table_html_p9c(rowspan_tbl) == (rowspan_tbl, [])


def test_p9c_malformed_hygiene_and_display_formula_hygiene() -> None:
    dirty = (
        '<table><tr><td colspan="1">a\\nb $x \\neq y$ \\nu</td>'
        '<td rowspan="0">val<img src="images/bbox_1_2_3_4.jpg" /></td></tr>'
    )
    out, rules = normalize_table_html_p9c(dirty)
    assert "p9c_close_missing_table_tag" in rules
    assert "p9c_strip_bbox_img_in_table" in rules
    assert "p9c_sanitize_span_attrs" in rules
    assert "p9c_fix_literal_backslash_n" in rules
    assert r"\neq" in out and r"\nu" in out and "a b" in out and "images/bbox_" not in out
    assert normalize_table_html_p9c(out) == (out, [])

    fm_out, fm_rules = normalize_display_formula_p9c(r"$$ A \rarr B \quad 50% \\ $$")
    assert r"\rightarrow" in fm_out and r"50\%" in fm_out
    assert "fm_normalize_arrow_alias" in fm_rules and "fm_escape_bare_percent" in fm_rules


# ---------------------------------------------------------------------------
# Module C: Zero-LoRA Consensus & Engine Integration Tests
# ---------------------------------------------------------------------------


def test_zero_lora_bans_blind_pa_v3_echo_and_unlocks_genuine_rescues() -> None:
    v1 = _mk_table(
        [
            ["Team", "W", "L", "Pct", "GB", "Pts"],
            ["Calgary", "23", "10", "1", "0", "47"],
            ["San Jose", "19", "11", "0", "2", "40"],
            ["Ontario", "19", "9", "0", "1", "39"],
        ]
    )
    bad_empty = _mk_table(
        [
            ["", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
            ["Calgary", "23", "10", "1", "0", "47", "", "", "", ""],
            ["San Jose", "19", "11", "0", "2", "40", "", "", "", ""],
            ["Ontario", "19", "9", "0", "1", "39", "", "", "", ""],
        ]
    )
    ok, why = gate_cached_table_upgrade_zero_lora(
        v1, bad_empty, decision_reason="PA_v3", n_pp_tables=10, n_md_tables=10, table_crop_lora_name=""
    )
    assert ok is False and why == "h4_empty_cell_explosion"

    ok_echo, why_echo = gate_cached_table_upgrade_zero_lora(
        v1, bad_empty, decision_reason="MBR_v2c_v3_v3", n_pp_tables=1, n_md_tables=1, table_crop_lora_name=""
    )
    assert ok_echo is False and why_echo == "H7_block_same_scale_crop_echo"

    v1_missing_col = _mk_table(
        [
            ["Fund", "NAV", "CHG"],
            ["FundA", "43.04", "-0.53"],
            ["FundB", "34.51", "-0.25"],
            ["FundC", "55.28", "-0.18"],
            ["FundD", "64.01", "-0.41"],
        ]
    )
    v3_rescued = _mk_table(
        [
            ["Fund", "NAV", "CHG", "1YR"],
            ["FundA", "43.04", "-0.53", "+25.4"],
            ["FundB", "34.51", "-0.25", "+16.9"],
            ["FundC", "55.28", "-0.18", "+15.5"],
            ["FundD", "64.01", "-0.41", "+18.2"],
        ]
    )
    ok_res, why_res = gate_cached_table_upgrade_zero_lora(
        v1_missing_col, v3_rescued, decision_reason="PA_v3", n_pp_tables=10, n_md_tables=10, table_crop_lora_name=""
    )
    assert ok_res is False and why_res == "zl_dense_no_proven_gain"

    v3_header = _mk_table(
        [
            ["Summary", "Asset", "Delta"],
            ["Fund", "NAV", "CHG"],
            ["FundA", "43.04", "-0.53"],
            ["FundB", "34.51", "-0.25"],
            ["FundC", "55.28", "-0.18"],
            ["FundD", "64.01", "-0.41"],
        ]
    )
    ok_hdr, why_hdr = gate_cached_table_upgrade_zero_lora(
        v1_missing_col, v3_header, decision_reason="PA_v3", n_pp_tables=10, n_md_tables=10, table_crop_lora_name=""
    )
    assert ok_hdr is True and why_hdr == "ZL_dense_header_row_rescue"


def test_live_multiview_consensus_damaged_v1_clean_guard_and_crossmodal() -> None:
    v1_ragged = (
        "<table>"
        "<tr><td>Metric</td><td>2021</td><td>2022</td><td>2023</td></tr>"
        "<tr><td>Rev</td><td>100</td><td>200</td></tr>"
        "<tr><td>Cost</td><td>50</td><td>80</td></tr>"
        "<tr><td>Net</td><td>50</td><td>120</td><td>180</td></tr>"
        "</table>"
    )
    clean_cand = _mk_table(
        [
            ["Metric", "2021", "2022", "2023"],
            ["Rev", "100", "200", "300"],
            ["Cost", "50", "80", "120"],
            ["Net", "50", "120", "180"],
        ]
    )
    dec = evaluate_zero_lora_v14plus_table_consensus(
        ZeroLoraTableRecord(
            v1_html=v1_ragged,
            views={"v2f": v1_ragged, "v2h": clean_cand, "v3": clean_cand, "v3s": clean_cand},
            n_pp_tables=1,
            n_md_tables=1,
        ),
        table_crop_lora_name="",
    )
    assert dec.upgraded is True and dec.winner_html == clean_cand and "ZL_damaged_v1_structural_rescue" in dec.reason

    # Clean Single-Table Anti-Drift Guard protects healthy v1 when v2f + v2h agree
    alt_style = _mk_table(
        [
            ["Metric", "2021", "2022", "2023", "Extra"],
            ["Rev", "100", "200", "300", "10%"],
            ["Cost", "50", "80", "120", "20%"],
            ["Net", "50", "120", "180", "30%"],
        ]
    )
    dec_guard = evaluate_zero_lora_v14plus_table_consensus(
        ZeroLoraTableRecord(
            v1_html=clean_cand,
            views={"v2f": clean_cand, "v2h": clean_cand, "v3": alt_style, "v3s": alt_style},
            pair_sim={"v1_v2f": 1.0, "v1_v2h": 1.0, "v3_v3s": 1.0, "v1_v3": 0.80, "v1_v3s": 0.80},
            n_pp_tables=1,
            n_md_tables=1,
        ),
        table_crop_lora_name="",
    )
    assert dec_guard.upgraded is False and dec_guard.winner_view == "v1"


def test_engine_config_cli_and_zero_lora_v14plus_wiring_backward_compat(tmp_path: Path) -> None:
    # Default config uses unified adaptive_1p5 with opt-in v14plus legacy flags False
    default_cfg = UzhiOCRLumaConfig()
    assert default_cfg.pipeline_mode == "adaptive_1p5"
    assert default_cfg.enable_zero_lora_v14plus_hardening is False
    assert default_cfg.enable_p9c_table_html_normalizer is False

    args = build_parser().parse_args(
        [
            "parse",
            str(tmp_path / "doc.png"),
            "--pipeline-mode",
            "adaptive_1p5",
            "--enable-multiview-table-mbr",
            "--enable-p9c-table-html-normalizer",
            "--enable-zero-lora-v14plus-hardening",
        ]
    )
    assert args.enable_p9c_table_html_normalizer is True
    assert args.enable_zero_lora_v14plus_hardening is True

    # Auto-activates zero-LoRA hardening when enable_multiview_table_mbr=True and table_crop_lora_name==""
    v1_md = (
        "# 标题\n\n正文保持逐字节不变。\n\n"
        '<table><tr><td rowspan="2"></td><td colspan="3">Group</td></tr>'
        "<tr><td>A</td><td>B</td><td>C</td><td>D</td></tr>"
        "<tr><td>R1</td><td>1</td><td>2</td><td>3</td><td>4</td></tr>"
        "<tr><td>R2</td><td>5</td><td>6</td><td>7</td><td>8</td></tr></table>\n\n"
        "$$ A \\rarr B $$\n"
    )
    eng_zl = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _m: v1_md,
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=False,
            enable_multiview_table_mbr=True,
            table_crop_lora_name="",
            enable_multiview_formula_mbr=True,
        ),
    )
    assert eng_zl._zero_lora_v14plus_active() is True

    # Stage-0 colored-slide guard blocks med_sat >= 15.0 in zero-LoRA mode
    ev_slide: list[dict[str, object]] = []
    assert (
        eng_zl._should_accept_stage0_flat_field(
            {"rgb_p50": 144.0, "bg_range": 104.0, "med_sat": 33.0},
            is_digital_clean_flag=False,
            events=ev_slide,
        )
        is False
    )
    assert ev_slide and ev_slide[0]["reason"] == "colored_slide_or_poster_protected"

    # P9c + formula hygiene run under strict Prose/RO Byte-Lock in process_page_sync
    res = eng_zl.process_page_sync(Image.new("RGB", (800, 1000), (255, 255, 255)), base_markdown=v1_md)
    assert verify_prose_byte_lock(v1_md, res.markdown) is True
    assert 'colspan="4">Group</td>' in res.markdown
    assert r"\rightarrow" in res.markdown

    # refine_multiview_tables_and_formulas_v14plus preserves LoRA path when table_crop_lora_name != ""
    v1_tbl = _mk_table([[f"r{r}c{c}" for c in range(4)] for r in range(16)])
    v3_tbl = _mk_table([[f"R{r}c{c}" for c in range(4)] for r in range(16)])
    rec_lora = TableMbrRecord(
        v1_html=v1_tbl,
        table_idx=0,
        n_pp_tbls=5,
        n_md_tbls=5,
        orig_cells=64,
        orig_toks=64,
        views={"v3": TableCandidateView(html=v3_tbl, cand_toks=64, char_pres=1.0, num_pres=1.0, rvis_delta=0.05)},
    )
    eng_lora = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _m: "",
        config=AdaptiveHybridConfig(
            enable_multiview_table_mbr=True,
            table_crop_lora_name="f10_real_table_crop",
        ),
    )
    assert eng_lora._zero_lora_v14plus_active() is False
    ev_lora: list[dict[str, object]] = []
    out_lora = eng_lora.refine_multiview_tables_and_formulas_v14plus(
        f"Header\n\n{v1_tbl}\n\nFooter",
        table_records=[rec_lora],
        events=ev_lora,
    )
    assert v3_tbl in out_lora
    assert any(e.get("pillar") == "table_mbr_v134_lora" for e in ev_lora)
    assert verify_prose_byte_lock(f"Header\n\n{v1_tbl}\n\nFooter", out_lora) is True


def test_v141_dense_collapsed_rescue_crossmodal_and_loop_block() -> None:
    v1_collapsed = _mk_table([
        ["Fund", "NAV", "CHG"],
        ["Alpha", "12.5", "+0.1"],
        ["Beta", "14.2", "-0.2"],
    ])
    v3_rescued = _mk_table([
        ["Fund", "NAV", "CHG", "YTD"],
        ["Alpha", "12.5", "+0.1", "+5.2%"],
        ["Beta", "14.2", "-0.2", "+3.8%"],
        ["Gamma", "21.0", "+0.4", "+9.1%"],
        ["Delta", "18.7", "+0.3", "+7.4%"],
        ["Epsilon", "33.1", "-0.5", "+11.0%"],
        ["Zeta", "45.6", "+0.9", "+14.2%"],
        ["Eta", "29.4", "-0.1", "+6.6%"],
        ["Theta", "19.8", "+0.2", "+4.5%"],
    ])
    ok, why = gate_cached_table_upgrade_zero_lora(
        v1_collapsed, v3_rescued, decision_reason="PA_v3", n_pp_tables=8, n_md_tables=8
    )
    assert ok is True and why == "ZL_dense_collapsed_v1_rescue"

    v3_loop = _mk_table(
        [["Fund", "NAV", "CHG", "YTD"], ["Alpha", "12.5", "+0.1", "+5.2%"], ["Beta", "14.2", "-0.2", "+3.8%"]]
        + [["LoopRowName", "99.9", "+1.0", "+10.0%"]] * 7
    )
    assert has_table_repetition_loop_pure(v3_loop) is True
    assert gate_cached_table_upgrade_zero_lora(v1_collapsed, v3_loop, decision_reason="PA_v3", n_pp_tables=8, n_md_tables=8) == (False, "cand_repetition_loop")

    # Zero-text column-splitting on clean v1 MUST be blocked
    v1_m = _mk_table([["1st first", "9th ninth", "17th seventeenth", "21st twenty-first"]] * 5)
    c_u = _mk_table([["1st", "first", "9th", "ninth", "17th", "seventeenth", "21st", "twenty-first"]] * 5)
    assert gate_cached_table_upgrade_zero_lora(v1_m, c_u, decision_reason="MBR_v2h_v3_v2h", n_pp_tables=2, n_md_tables=2)[0] is False

    # Pure horizontal colspan section-banner consolidation (-20 empty cells, 0 new rowspans) ACCEPTED
    v1_f = (
        "<table><tr><td>M</td><td>A</td><td>B</td><td>C</td><td>D</td><td>E</td></tr>"
        "<tr><td>S1</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>R1</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td>S2</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>R2</td><td>6</td><td>7</td><td>8</td><td>9</td><td>10</td></tr>"
        "<tr><td>S3</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>R3</td><td>11</td><td>12</td><td>13</td><td>14</td><td>15</td></tr>"
        "<tr><td>S4</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>R4</td><td>16</td><td>17</td><td>18</td><td>19</td><td>20</td></tr></table>"
    )
    c_f = (
        "<table><tr><td>M</td><td>A</td><td>B</td><td>C</td><td>D</td><td>E</td></tr>"
        '<tr><td colspan="6">S1</td></tr>'
        "<tr><td>R1</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        '<tr><td colspan="6">S2</td></tr>'
        "<tr><td>R2</td><td>6</td><td>7</td><td>8</td><td>9</td><td>10</td></tr>"
        '<tr><td colspan="6">S3</td></tr>'
        "<tr><td>R3</td><td>11</td><td>12</td><td>13</td><td>14</td><td>15</td></tr>"
        '<tr><td colspan="6">S4</td></tr>'
        "<tr><td>R4</td><td>16</td><td>17</td><td>18</td><td>19</td><td>20</td></tr></table>"
    )
    ok_c, why_c = gate_cached_table_upgrade_zero_lora(v1_f, c_f, decision_reason="MBR_v2h_v3_v3", n_pp_tables=1, n_md_tables=1)
    assert ok_c is True and "ZL_crossmodal_colspan_consolidation" in why_c


def test_v141_rule2_lowres_p6_and_bbox_img_guard() -> None:
    v1 = "线路参数：\n\n$$ a = b + c $$\n\n说明文本。\n"
    cand = "线路参数：\n\n$$ a = b + c $$\n\n$$ d = e + f $$\n\n说明文本。\n"
    assert should_accept_table_free_lowres_p6_upgrade(v1, cand, width=843, height=596, n_pp_tables=0) == (
        True,
        "accept_table_free_lowres_p6_formula_recovery",
    )
    v1_img = '图例：\n\n<img src="images/bbox_10_20_30_40.jpg" />\n\n正文内容保持完整。\n'
    cand_drop = "图例：\n\n正文内容保持完整。\n"
    assert should_accept_table_free_lowres_p6_upgrade(v1_img, cand_drop, width=614, height=864, n_pp_tables=0)[0] is False
    merged, rsn, _ = merge_lowres_upscaled_output(v1_img, cand_drop)
    assert merged == v1_img and "bbox_10_20_30_40.jpg" in merged and rsn != "accept_lowres_fullpage_guarded"


def test_v141_rule4_p5_partial_display_formula_promotion() -> None:
    pp_fm_12 = [
        PPDocLayoutV4Block(
            category="display_formula",
            confidence=0.97,
            polygon=((0.1, 0.05 * i), (0.4, 0.05 * i), (0.4, 0.05 * i + 0.03), (0.1, 0.05 * i + 0.03)),
        )
        for i in range(12)
    ]
    md_list = (
        "Answer Key\n\n"
        "$$ x = 1 $$\n\n"
        "49.  $w^{2} + 3w + 4$\n"
        "55.  $10m^{2} + 3mn - 8n^{2}$\n"
        "61.  $x^{3} + 2x^{2}y - 5xy^{2} + y^{3}$\n"
        "63.  $a^{2} - 4b^{2}$\n"
        "65.  $3k^{2} + 7k - 6$\n"
        "67. The height is 11 feet.\n"
        "69. The revenue is $10,800.\n"
        "73.  $\\textcircled{a}$  $(f + g)(x) = 7x^{2} + 4x + 4$\n"
        "75.  $p^{2} - 9q^{2}$\n"
        "77.  $2m^{3} + 5m - 1$\n"
        "<table><tr><td>$a + b$</td><td>$c + d$</td></tr></table>\n"
    )
    out, changed, rsn = restore_display_formula_delimiters(md_list, pp_fm_12)
    assert changed == 8
    assert "visual_confirmed_math_list_partial" in rsn
    assert "49.\n\n$$ w^{2} + 3w + 4 $$" in out
    assert "67. The height is 11 feet." in out
    assert "69. The revenue is $10,800." in out
    assert "<table><tr><td>$a + b$</td><td>$c + d$</td></tr></table>" in out

    # Unnumbered inline fill-in-the-blank lines on a page with existing $$ MUST NOT be disturbed!
    md_unnumbered = (
        "## 一、填空\n\n"
        "$$ 9\\sqrt{74} $$\n\n"
        "$\\square \\div 8 = \\square$\n"
        "$\\square \\div 5 = \\square$\n"
        "$\\square \\div 3 = \\square$\n"
        "$\\square \\div 6 = \\square$\n"
        "$\\square \\div 9 = \\square$\n"
        "$\\square \\div 7 = \\square$\n"
    )
    out_un, ch_un, _ = restore_display_formula_delimiters(md_unnumbered, pp_fm_12)
    assert out_un == md_unnumbered and ch_un == 0

    # When PP-DocLayoutV4 deficit < 4 (e.g. 3 pp blocks vs 1 existing $$), MUST NOT mutate
    out_keep, ch_keep, rsn_keep = restore_display_formula_delimiters(md_list, pp_fm_12[:3])
    assert out_keep == md_list and ch_keep == 0 and rsn_keep == "has_display_math"


def test_v143_clean_bans_all_crop_only_pairs_and_major_content_rescue() -> None:
    v1 = _mk_table([["ColA", "ColB", "ColC"], ["A", "10", "20"], ["B", "30", "40"], ["C", "50", "60"]])
    cand = _mk_table([["ColA", "ColB", "ColC", "ColD"], ["A", "10", "20", "1"], ["B", "30", "40", "2"], ["C", "50", "60", "3"]])
    assert gate_cached_table_upgrade_zero_lora(v1, cand, decision_reason="MBR_v3_v3s_v3s", table_crop_lora_name="") == (
        False,
        "H7_block_crop_only_echo",
    )
    assert gate_cached_table_upgrade_zero_lora(v1, cand, decision_reason="MBR_v2c_v3s_v3s", table_crop_lora_name="") == (
        False,
        "H7_block_same_scale_crop_echo",
    )
    dec_zl = evaluate_zero_lora_v14plus_table_consensus(
        ZeroLoraTableRecord(
            v1_html=v1,
            views={"v2f": v1, "v3": cand, "v3s": cand},
            pair_sim={"v3_v3s": 1.0, "v1_v3": 0.78, "v1_v3s": 0.78, "v1_v2f": 0.90},
            n_pp_tables=1,
            n_md_tables=1,
        ),
        table_crop_lora_name="",
    )
    assert dec_zl.upgraded is False and dec_zl.winner_view == "v1"


def test_v144_p3b_merged_table_split_gate_positive_and_rejections() -> None:
    # Box separation checks
    ok_v, iou_v, gap_v = are_table_boxes_cleanly_separated((50, 50, 450, 220), (50, 250, 450, 420))
    assert ok_v is True and iou_v == 0.0 and gap_v == 30
    ok_h, iou_h, gap_h = are_table_boxes_cleanly_separated((20, 50, 220, 300), (240, 50, 440, 300))
    assert ok_h is True and iou_h == 0.0 and gap_h == 20
    # Negative: overlapping boxes or tiny gap < 12px rejected
    assert are_table_boxes_cleanly_separated((50, 50, 450, 250), (50, 200, 450, 420))[0] is False
    assert are_table_boxes_cleanly_separated((50, 50, 450, 220), (50, 225, 450, 420))[0] is False

    # Gate checks: positive split of 1 genuinely broken/ragged merged table (3-col + 4-col) into 2 valid >=2-row tables
    merged = _mk_table(
        [
            ["Item", "2022A", "2023E"],
            ["Revenue", "303.8", "412.5"],
            ["NetProfit", "45.2", "61.0"],
            ["Metric", "2022A", "2023E", "2024E"],
            ["PE", "128.9", "95.4", "72.1"],
            ["PB", "12.1", "9.8", "7.5"],
        ]
    )
    t1 = _mk_table([["Item", "2022A", "2023E"], ["Revenue", "303.8", "412.5"], ["NetProfit", "45.2", "61.0"]])
    t2 = _mk_table([["Metric", "2022A", "2023E", "2024E"], ["PE", "128.9", "95.4", "72.1"], ["PB", "12.1", "9.8", "7.5"]])
    assert evaluate_merged_table_split_gate(merged, t1, t2) == (True, "accept_merged_table_split")

    # Negative (anti-loss guard A): healthy homogeneous non-ragged multi-panel table (zero col discontinuity) REJECTED!
    healthy_uniform = _mk_table(
        [
            ["Item", "2022A", "2023E"],
            ["Revenue", "303.8", "412.5"],
            ["NetProfit", "45.2", "61.0"],
            ["Metric", "2022A", "2023E"],
            ["PE", "128.9", "95.4"],
            ["PB", "12.1", "9.8"],
        ]
    )
    t2_same_w = _mk_table([["Metric", "2022A", "2023E"], ["PE", "128.9", "95.4"], ["PB", "12.1", "9.8"]])
    assert evaluate_merged_table_split_gate(healthy_uniform, t1, t2_same_w) == (
        False,
        "reject_split_healthy_no_col_discontinuity",
    )

    # Negative (anti-loss guard B): healthy non-ragged table padded with colspan losing visible chars (char_pres < 0.99) REJECTED!
    healthy_colspan_merged = (
        "<table>"
        '<tr><td>Item</td><td>2022A</td><td colspan="2">2023E</td></tr>'
        '<tr><td>Revenue</td><td>303.8</td><td colspan="2">412.5</td></tr>'
        '<tr><td>NetProfit</td><td>45.2</td><td colspan="2">61.0</td></tr>'
        "<tr><td>Metric</td><td>2022A</td><td>2023E</td><td>2024E</td></tr>"
        "<tr><td>PE</td><td>128.9</td><td>95.4</td><td>72.1</td></tr>"
        "<tr><td>PB</td><td>12.1</td><td>9.8</td><td>7.5</td></tr>"
        "</table>"
    )
    t1_lossy = _mk_table([["Item", "2022A", "2023E"], ["Rev", "303.8", "412.5"], ["NP", "45.2", "61.0"]])
    assert evaluate_merged_table_split_gate(healthy_colspan_merged, t1_lossy, t2) == (
        False,
        "reject_split_healthy_char_loss",
    )
    # Positive: exact lossless split (char_pres == 1.0 >= 0.99) of colspan-padded heterogeneous merge ACCEPTED!
    assert evaluate_merged_table_split_gate(healthy_colspan_merged, t1, t2) == (True, "accept_merged_table_split")

    # Negative: 1-row candidate rejected
    t2_1row = _mk_table([["Metric", "2022A", "2023E", "2024E"]])
    assert evaluate_merged_table_split_gate(merged, t1, t2_1row) == (False, "reject_split_cand2_invalid")

    # Negative: low char/num recall rejected
    t2_low = _mk_table([["Metric", "X", "Y", "Z"], ["Other", "0.0", "0.0", "0.0"]])
    assert evaluate_merged_table_split_gate(merged, t1, t2_low)[0] is False

    # Negative: length inflation > 1.35x rejected
    t2_inflated = _mk_table(
        [
            ["Metric", "2022A", "2023E", "2024E"],
            ["PE", "128.9", "95.4", "72.1"],
            ["PB", "12.1", "9.8", "7.5"],
            ["ExtraHallucinatedRowWithVeryLongDescriptionToExceedBudget", "999.9", "888.8", "1.0"],
            ["ExtraHallucinatedRowTwoWithVeryLongDescriptionToExceedBudget", "777.7", "666.6", "2.0"],
            ["ExtraHallucinatedRowThreeWithVeryLongDescriptionToExceedBudget", "555.5", "444.4", "3.0"],
        ]
    )
    assert evaluate_merged_table_split_gate(merged, t1, t2_inflated) == (False, "reject_split_len_inflation")

    # Negative: duplicate crops rejected
    assert evaluate_merged_table_split_gate(merged, t1, t1) == (False, "reject_split_duplicate_crops")


def test_v144_p3_bytelock_preserves_p3a_p3b_and_merged_split_under_zero_lora() -> None:
    """ProseLock MUST NEVER revert structural table-count fixes (p3a, p3b_missed, p3b_merged_split)."""
    img = Image.new("RGB", (1000, 1000), (255, 255, 255))

    class _StaticLayout:
        def __init__(self, blocks: list[PPDocLayoutV4Block]) -> None:
            self._blocks = blocks

        def detect(self, _img: Image.Image, *, conf_threshold: float = 0.25) -> LayoutPageResult:
            return LayoutPageResult(blocks=self._blocks, image_width=1000, image_height=1000, elapsed_ms=1.0)

    # Case 1: P3a split-table unification preserved under enable_zero_lora_v14plus_hardening=True
    t_part1 = _mk_table([["ColA", "ColB"], ["R1", "10"], ["R2", "20"]])
    t_part2 = _mk_table([["R3", "30"], ["R4", "40"], ["R5", "50"]])
    t_unified = _mk_table([["ColA", "ColB"], ["R1", "10"], ["R2", "20"], ["R3", "30"], ["R4", "40"], ["R5", "50"]])
    init_p3a = f"# Title\n\n{t_part1}\n\n{t_part2}\n\nFooter prose.\n"

    async def _vlm_p3a(_im: Image.Image, _prompt: str, _max_tok: int) -> str:
        return t_unified

    cfg = AdaptiveHybridConfig(
        enable_zero_lora_v14plus_hardening=True,
        enable_prose_byte_lock=True,
        enable_uvdoc_dewarp=False,
        enable_optical_deskew=False,
        enable_flat_field_shadow_restore=False,
        enable_p6_lowres_upscale=False,
        enable_p3c_crop_upgrade=False,
        enable_p3c_broadsheet_clusters=False,
        enable_p3e_rotated_table_upright=False,
        enable_p5b_formula_refinement=False,
    )
    blk_one = [PPDocLayoutV4Block(category="table", confidence=0.95, polygon=((50.0, 100.0), (950.0, 100.0), (950.0, 800.0), (50.0, 800.0)))]
    eng_a = AdaptiveHybrid1p5Engine(vlm_fn=_vlm_p3a, layout_detector=_StaticLayout(blk_one), config=cfg)
    res_a = asyncio.run(eng_a.process_page(img, base_markdown=init_p3a))
    assert res_a.markdown.count("<table>") == 1
    assert "# Title" in res_a.markdown and "Footer prose." in res_a.markdown
    assert not any(e.get("pillar") == "prose_byte_lock_guard" for e in res_a.events)

    # Case 1b: P3b_missed_splice ALSO preserved under ProseLock!
    t_existing = _mk_table([["Dept", "Q1", "Q2"], ["Sales", "110", "125"], ["Ops", "80", "90"]])
    t_missed = _mk_table([["Region", "Units", "Revenue"], ["North", "42", "510"], ["South", "38", "490"]])
    init_p3b = f"{t_existing}\n\nRegion Units Revenue\nNorth 42 510\nSouth 38 490\n\nClosing remarks.\n"
    missed_resps = [t_existing, t_missed]

    async def _vlm_p3b(_im: Image.Image, _prompt: str, _max_tok: int) -> str:
        return missed_resps.pop(0) if missed_resps else ""

    blk_p3b = [
        PPDocLayoutV4Block(category="table", confidence=0.92, polygon=((50.0, 50.0), (950.0, 50.0), (950.0, 350.0), (50.0, 350.0))),
        PPDocLayoutV4Block(category="table", confidence=0.91, polygon=((50.0, 500.0), (950.0, 500.0), (950.0, 800.0), (50.0, 800.0))),
    ]
    eng_b = AdaptiveHybrid1p5Engine(vlm_fn=_vlm_p3b, layout_detector=_StaticLayout(blk_p3b), config=cfg)
    res_b = asyncio.run(eng_b.process_page(img, base_markdown=init_p3b))
    assert res_b.markdown.count("<table>") == 2 and "Closing remarks." in res_b.markdown
    assert any(e.get("pillar") == "p3b_missed_splice" and e.get("accepted") for e in res_b.events)
    assert not any(e.get("pillar") == "prose_byte_lock_guard" for e in res_b.events)

    # Case 2: P3b_merged_table_split splits 1 genuinely broken/ragged merged HTML table into 2 separated tables and is NOT reverted!
    merged = _mk_table(
        [
            ["Item", "2022A", "2023E"],
            ["Revenue", "303.8", "412.5"],
            ["NetProfit", "45.2", "61.0"],
            ["Metric", "2022A", "2023E", "2024E"],
            ["PE", "128.9", "95.4", "72.1"],
            ["PB", "12.1", "9.8", "7.5"],
        ]
    )
    t1 = _mk_table([["Item", "2022A", "2023E"], ["Revenue", "303.8", "412.5"], ["NetProfit", "45.2", "61.0"]])
    t2 = _mk_table([["Metric", "2022A", "2023E", "2024E"], ["PE", "128.9", "95.4", "72.1"], ["PB", "12.1", "9.8", "7.5"]])
    init_split = f"Header intro.\n\n{merged}\n\nTail note.\n"
    responses = [t1, t2]

    async def _vlm_split(_im: Image.Image, _prompt: str, _max_tok: int) -> str:
        return responses.pop(0) if responses else ""

    blk_two = [
        PPDocLayoutV4Block(category="table", confidence=0.92, polygon=((50.0, 100.0), (950.0, 100.0), (950.0, 400.0), (50.0, 400.0))),
        PPDocLayoutV4Block(category="table", confidence=0.91, polygon=((50.0, 550.0), (950.0, 550.0), (950.0, 850.0), (50.0, 850.0))),
    ]
    eng_s = AdaptiveHybrid1p5Engine(vlm_fn=_vlm_split, layout_detector=_StaticLayout(blk_two), config=cfg)
    res_s = asyncio.run(eng_s.process_page(img, base_markdown=init_split))
    assert res_s.markdown == f"Header intro.\n\n{t1}\n\n{t2}\n\nTail note.\n"
    assert any(e.get("pillar") == "p3b_merged_table_split" and e.get("accepted") for e in res_s.events)
    assert not any(e.get("pillar") == "prose_byte_lock_guard" for e in res_s.events)

    # Case 3: Overlapping boxes MUST NOT trigger p3b_merged_table_split
    blk_overlap = [
        PPDocLayoutV4Block(category="table", confidence=0.92, polygon=((50.0, 100.0), (950.0, 100.0), (950.0, 600.0), (50.0, 600.0))),
        PPDocLayoutV4Block(category="table", confidence=0.91, polygon=((50.0, 400.0), (950.0, 400.0), (950.0, 850.0), (50.0, 850.0))),
    ]
    responses_ov = [t1, t2]

    async def _vlm_ov(_im: Image.Image, _prompt: str, _max_tok: int) -> str:
        return responses_ov.pop(0) if responses_ov else ""

    eng_ov = AdaptiveHybrid1p5Engine(vlm_fn=_vlm_ov, layout_detector=_StaticLayout(blk_overlap), config=cfg)
    res_ov = asyncio.run(eng_ov.process_page(img, base_markdown=init_split))
    assert res_ov.markdown == init_split
    assert not any(e.get("pillar") == "p3b_merged_table_split" for e in res_ov.events)




