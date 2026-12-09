"""Unit tests for v1.3.3 zero-GT canonical-HTML multi-view table MBR consensus."""

from __future__ import annotations

import pytest

from uzhi_ocr_luma import (
    DEFAULT_KNOCKOUT_V5_STAGES,
    DEFAULT_V134_STAGES,
    TABLE_CROP_PROMPT,
    AdaptiveHybridConfig,
    MbrDecision,
    TableCandidateView,
    TableMbrRecord,
    UzhiOCRLumaConfig,
    VisualJudgeCandidateScore,
    build_knockout_v5_stages,
    build_v134_stages,
    canonicalize_table_html,
    check_table_candidate_safety,
    count_raw_tr,
    evaluate_mbr_cascade,
    evaluate_mbr_stage,
    has_empty_tr,
    resolve_crop_fallback,
)


def _make_html(n_rows: int, *, with_empty_row: bool = False) -> str:
    rows = [f"<tr><td>R{i}</td><td>{i * 10}</td></tr>" for i in range(n_rows - (1 if with_empty_row else 0))]
    if with_empty_row:
        rows.insert(1, "<tr></tr>")
    return f"<table>{''.join(rows)}</table>"


def _healthy_cand(n_rows: int = 4, **overrides: object) -> TableCandidateView:
    base: dict[str, object] = {
        "html": _make_html(n_rows),
        "best_sim": 0.90,
        "sim_margin": 0.30,
        "is_sibling_dup": False,
        "cand_span_balance_ok": True,
        "cand_is_ragged": False,
        "cand_toks": 40,
        "char_pres": 0.98,
        "num_pres": 0.98,
        "p_nums": 10,
        "len_ratio": 1.02,
        "cand_col_collapse": False,
        "rvis_delta": 0.02,
    }
    base.update(overrides)
    return TableCandidateView(**base)  # type: ignore[arg-type]


def _base_record(n_rows: int = 4, **overrides: object) -> TableMbrRecord:
    base: dict[str, object] = {
        "v1_html": _make_html(n_rows),
        "table_idx": 0,
        "n_pp_tbls": 1,
        "n_md_tbls": 1,
        "orig_cells": 30,
        "orig_strict_syn": True,
        "orig_is_ragged": False,
        "orig_toks": 40,
        "orig_col_collapse": False,
    }
    base.update(overrides)
    return TableMbrRecord(**base)  # type: ignore[arg-type]


def test_table_crop_prompt_and_raw_tr_counting() -> None:
    assert "<table>...</table>" in TABLE_CROP_PROMPT
    assert "Output only the HTML table." in TABLE_CROP_PROMPT

    assert count_raw_tr("") == 0
    assert count_raw_tr("<table><tr><td>A</td></tr><TR class='x'><td>B</td></TR></table>") == 2

    all_rowspan_hdr = (
        "<table>"
        "<tr><th rowspan='2'>Metric</th><th colspan='2'>Period</th></tr>"
        "<tr></tr>"
        "<tr><td>Rev</td><td>10</td><td>20</td></tr>"
        "</table>"
    )
    assert count_raw_tr(all_rowspan_hdr) == 3
    assert has_empty_tr(all_rowspan_hdr) is True
    assert has_empty_tr("<table><tr><td>A</td></tr></table>") is False


def test_canonicalize_table_html_strips_cosmetic_noise_and_preserves_structure() -> None:
    noisy_a = """
    <table border="1" class="report-tbl" style="width: 100%; border-collapse: collapse">
      <thead>
        <tr class="hdr" align="center">
          <th rowspan="2" width="120" style="font-weight:bold">Item<br/>Name</th>
          <th colspan="2" valign="middle">FY&nbsp;&nbsp;2025</th>
        </tr>
        <tr></tr>
      </thead>
      <tbody>
        <tr>
          <td colspan="1" rowspan="1">Revenue<br> (USD)</td>
          <td style="color:black">100.5</td>
          <td>a &lt; b &amp; c</td>
        </tr>
      </tbody>
      <tfoot><tr><td colspan="3">Total</td></tr></tfoot>
    </table>
    """
    noisy_b = (
        "<table border=1><tr><th rowspan=2>Item Name</th><th colspan=2>FY 2025</th></tr>"
        "<tr></tr><tr><td>Revenue (USD)</td><td>100.5</td><td>a &lt; b &amp; c</td></tr>"
        "<tr><td colspan=3>Total</td></tr></table>"
    )
    canon_a = canonicalize_table_html(noisy_a)
    canon_b = canonicalize_table_html(noisy_b)

    assert canon_a == canon_b
    assert canon_a == (
        '<table><tr><th rowspan="2">Item Name</th><th colspan="2">FY 2025</th></tr>'
        "<tr></tr>"
        "<tr><td>Revenue (USD)</td><td>100.5</td><td>a &lt; b &amp; c</td></tr>"
        '<tr><td colspan="3">Total</td></tr></table>'
    )
    assert count_raw_tr(canon_a) == 4
    assert canonicalize_table_html(canon_a) == canon_a
    assert canonicalize_table_html("   ") == ""
    assert canonicalize_table_html("plain   text\tline") == "plain text line"


def test_check_table_candidate_safety_all_locks() -> None:
    rec = _base_record(n_rows=10, orig_cells=30, n_md_tbls=2)
    cand = _healthy_cand(n_rows=10)
    gate = {
        "min_orig_cells": 20,
        "min_sim": 0.40,
        "min_margin": 0.12,
        "min_char_pres": 0.90,
        "min_num_pres": 0.90,
        "max_len_ratio": 1.40,
        "min_rvis_delta": -0.02,
    }
    assert check_table_candidate_safety(rec, cand, gate) == (True, "ok")
    assert check_table_candidate_safety(rec, None, gate) == (False, "none")

    assert check_table_candidate_safety(_base_record(n_rows=10, orig_cells=10), cand, gate) == (False, "small_cells")
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, best_sim=0.20), gate) == (False, "low_sim")
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, sim_margin=0.05), gate) == (
        False,
        "ambig_margin",
    )
    assert check_table_candidate_safety(
        _base_record(n_rows=10, n_md_tbls=1), _healthy_cand(n_rows=10, sim_margin=0.0), gate
    ) == (True, "ok")

    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, is_sibling_dup=True), gate) == (
        False,
        "sibling_dup",
    )
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, cand_span_balance_ok=False), gate) == (
        False,
        "span_unbal",
    )
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, cand_is_ragged=True), gate) == (
        False,
        "cand_ragged",
    )
    assert check_table_candidate_safety(
        _base_record(n_rows=10, orig_strict_syn=False), _healthy_cand(n_rows=10, cand_is_ragged=True), gate
    ) == (True, "ok")

    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=9), gate) == (False, "row_drop")
    huge_rec = _base_record(n_rows=60, orig_cells=120)
    assert check_table_candidate_safety(huge_rec, _healthy_cand(n_rows=59), gate) == (True, "ok")
    assert check_table_candidate_safety(huge_rec, _healthy_cand(n_rows=57), gate) == (False, "row_drop")

    empty_tr_rec = _base_record(v1_html=_make_html(6, with_empty_row=True), orig_cells=30)
    assert check_table_candidate_safety(empty_tr_rec, _healthy_cand(n_rows=5), gate) == (False, "empty_tr_row_drop")

    assert check_table_candidate_safety(
        rec, _healthy_cand(n_rows=6), {**gate, "no_row_drop": False, "min_row_ratio": 0.85}
    ) == (False, "trunc_rows")
    assert check_table_candidate_safety(
        rec, _healthy_cand(n_rows=7), {**gate, "no_row_drop": False, "min_row_ratio": 0.70}
    ) == (True, "ok")

    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, cand_toks=20), gate) == (False, "trunc_toks")
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, char_pres=0.80), gate) == (False, "low_cp")
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, num_pres=0.80, p_nums=6), gate) == (
        False,
        "low_np",
    )
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, len_ratio=1.60), gate) == (False, "high_lr")
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, cand_col_collapse=True), gate) == (
        False,
        "new_col_collapse",
    )
    assert check_table_candidate_safety(rec, _healthy_cand(n_rows=10, rvis_delta=-0.05), gate) == (False, "low_rvis")


def test_knockout_v5_pillar_a_dense_p3fv2() -> None:
    rec_large = _base_record(
        n_rows=12,
        n_pp_tbls=5,
        n_md_tbls=5,
        orig_cells=90,
        views={"v3": _healthy_cand(n_rows=12, rvis_delta=-0.05, num_pres=0.90)},
    )
    decs = evaluate_mbr_cascade([rec_large])
    assert len(decs) == 1
    assert isinstance(decs[0], MbrDecision)
    r_out, winner, reason = decs[0]
    assert r_out is rec_large
    assert winner == "v3"
    assert reason == "PA_v3"
    assert decs[0].winner_html == rec_large.views["v3"].html

    rec_med_ok = _base_record(
        n_rows=10,
        n_pp_tbls=4,
        n_md_tbls=4,
        orig_cells=65,
        views={"v3": _healthy_cand(n_rows=10, rvis_delta=-0.01, num_pres=0.90)},
    )
    rec_med_bad_rvis = _base_record(
        n_rows=10,
        n_pp_tbls=4,
        n_md_tbls=4,
        orig_cells=65,
        views={"v3": _healthy_cand(n_rows=10, rvis_delta=-0.05, num_pres=0.90)},
    )
    assert [d.reason for d in evaluate_mbr_cascade([rec_med_ok, rec_med_bad_rvis])] == ["PA_v3"]

    custom_stages = build_knockout_v5_stages(dense_min_tables=6)
    assert evaluate_mbr_cascade([rec_large], stages=custom_stages) == []


def test_knockout_v5_pillar_b0_severe_collapse_and_3view_unanimous() -> None:
    rec_collapse = _base_record(
        n_rows=8,
        orig_cells=32,
        views={
            "v2f": _healthy_cand(n_rows=7, char_pres=0.80, num_pres=0.82),
            "v2h": _healthy_cand(n_rows=7, char_pres=0.80, num_pres=0.82),
            "v3": _healthy_cand(n_rows=7, char_pres=0.82, num_pres=0.85, rvis_delta=0.08),
        },
        canon_T={
            "v1_v2f": 0.55,
            "v1_v2h": 0.58,
            "v1_v3": 0.60,
            "v2f_v2h": 0.85,
            "v2f_v3": 0.82,
            "v2h_v3": 0.84,
        },
    )
    decs = evaluate_mbr_cascade([rec_collapse])
    assert [(d.winner_view, d.reason) for d in decs] == [("v3", "MBR_severe_collapse_v3")]

    rec_unanimous = _base_record(
        n_rows=8,
        orig_cells=32,
        views={
            "v2f": _healthy_cand(n_rows=8, char_pres=0.97, num_pres=0.98),
            "v2h": _healthy_cand(n_rows=8, char_pres=0.97, num_pres=0.98),
            "v3": _healthy_cand(n_rows=8, char_pres=0.97, num_pres=0.98, rvis_delta=0.01),
        },
        canon_T={
            "v1_v2f": 0.82,
            "v1_v2h": 0.81,
            "v1_v3": 0.80,
            "v2f_v2h": 0.97,
            "v2f_v3": 0.96,
            "v2h_v3": 0.97,
        },
    )
    decs_u = evaluate_mbr_cascade([rec_unanimous])
    assert [(d.winner_view, d.reason) for d in decs_u] == [("v2f", "MBR_3view_unanimous_v2f")]


def test_knockout_v5_pillar_b1a_b1b_crop_veto_and_b2() -> None:
    rec_b1a = _base_record(
        n_rows=6,
        orig_cells=24,
        views={"v2h": _healthy_cand(n_rows=6), "v3": _healthy_cand(n_rows=6)},
        canon_T={"v1_v2h": 0.82, "v1_v3": 0.83, "v2h_v3": 0.92},
    )
    assert [(d.winner_view, d.reason) for d in evaluate_mbr_cascade([rec_b1a])] == [("v3", "MBR_v2h_v3_v3")]

    rec_b1b = _base_record(
        n_rows=6,
        orig_cells=24,
        views={
            "v2f": _healthy_cand(n_rows=6, num_pres=0.90),
            "v2h": _healthy_cand(n_rows=6, num_pres=0.98),
            "v2c": _healthy_cand(n_rows=6),
        },
        pair_T={"v1_v2f": 0.78, "v1_v2h": 0.77, "v2f_v2h": 0.94, "v1_v2c": 0.75, "v2f_v2c": 0.85, "v2h_v2c": 0.86},
    )
    assert [(d.winner_view, d.reason) for d in evaluate_mbr_cascade([rec_b1b])] == [("v2h", "MBR_iso_v2h")]

    rec_vetoed = _base_record(
        n_rows=6,
        orig_cells=24,
        views={
            "v2f": _healthy_cand(n_rows=6),
            "v2h": _healthy_cand(n_rows=6),
            "v2c": _healthy_cand(n_rows=6),
        },
        pair_T={"v1_v2f": 0.78, "v1_v2h": 0.77, "v2f_v2h": 0.94, "v1_v2c": 0.95, "v2f_v2c": 0.78, "v2h_v2c": 0.79},
    )
    assert evaluate_mbr_stage(rec_vetoed, DEFAULT_KNOCKOUT_V5_STAGES[5]) == (None, "crop_veto_v2c")
    assert evaluate_mbr_cascade([rec_vetoed]) == []

    rec_b2 = _base_record(
        n_rows=5,
        orig_cells=16,
        views={"v2c": _healthy_cand(n_rows=5, num_pres=0.97), "v3": _healthy_cand(n_rows=5, num_pres=0.98)},
        canon_T={"v1_v2c": 0.82, "v1_v3": 0.81, "v2c_v3": 0.91},
    )
    assert [(d.winner_view, d.reason) for d in evaluate_mbr_cascade([rec_b2])] == [("v3", "MBR_v2c_v3_v3")]


def test_dict_mapping_input_and_optin_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    raw_dict = {
        "v1_html": _make_html(5),
        "n_pp_tbls": 1,
        "n_md_tbls": 1,
        "orig_cells": 16,
        "orig_strict_syn": True,
        "orig_is_ragged": False,
        "orig_toks": 30,
        "v2c": {
            "html": _make_html(5),
            "best_sim": 0.9,
            "sim_margin": 0.5,
            "cand_toks": 30,
            "char_pres": 0.96,
            "num_pres": 0.98,
            "p_nums": 6,
            "len_ratio": 1.0,
        },
        "v3": {
            "html": _make_html(5),
            "best_sim": 0.92,
            "sim_margin": 0.5,
            "cand_toks": 30,
            "char_pres": 0.97,
            "num_pres": 0.99,
            "p_nums": 6,
            "len_ratio": 1.0,
            "rvis_delta": 0.01,
        },
        "canon_T": {"v1_v2c": 0.80, "v1_v3": 0.81, "v2c_v3": 0.92},
    }
    decs = evaluate_mbr_cascade([raw_dict])
    assert len(decs) == 1
    assert decs[0].winner_view == "v3"
    assert decs[0].reason == "MBR_v2c_v3_v3"

    eng_cfg = AdaptiveHybridConfig()
    assert eng_cfg.enable_multiview_table_mbr is False
    assert eng_cfg.table_crop_lora_name == ""
    assert eng_cfg.table_crop_fallback_lora_name == ""
    assert eng_cfg.vjudge_lora_name == ""
    assert eng_cfg.mbr_dense_min_tables == 4
    assert eng_cfg.enable_multiview_formula_mbr is False

    for key in (
        "UZHI_OCR_LUMA_PIPELINE_MODE",
        "UZHI_OCR_LUMA_ENABLE_MULTIVIEW_TABLE_MBR",
        "UZHI_OCR_LUMA_TABLE_CROP_LORA_NAME",
        "UZHI_OCR_LUMA_TABLE_CROP_FALLBACK_LORA_NAME",
        "UZHI_OCR_LUMA_VJUDGE_LORA_NAME",
        "UZHI_OCR_LUMA_MBR_DENSE_MIN_TABLES",
        "UZHI_OCR_LUMA_ENABLE_MULTIVIEW_FORMULA_MBR",
    ):
        monkeypatch.delenv(key, raising=False)
    luma_cfg = UzhiOCRLumaConfig()
    assert luma_cfg.pipeline_mode == "adaptive_1p5"
    assert luma_cfg.enable_multiview_table_mbr is False
    assert luma_cfg.table_crop_lora_name == ""
    assert luma_cfg.table_crop_fallback_lora_name == ""
    assert luma_cfg.vjudge_lora_name == ""
    assert luma_cfg.mbr_dense_min_tables == 4
    assert luma_cfg.enable_multiview_formula_mbr is False

    monkeypatch.setenv("UZHI_OCR_LUMA_PIPELINE_MODE", "adaptive_1p5")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_MULTIVIEW_TABLE_MBR", "true")
    monkeypatch.setenv("UZHI_OCR_LUMA_TABLE_CROP_LORA_NAME", "f10_real_table_crop")
    monkeypatch.setenv("UZHI_OCR_LUMA_TABLE_CROP_FALLBACK_LORA_NAME", "f11_soup35")
    monkeypatch.setenv("UZHI_OCR_LUMA_VJUDGE_LORA_NAME", "vjudge_real7k")
    monkeypatch.setenv("UZHI_OCR_LUMA_MBR_DENSE_MIN_TABLES", "5")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_MULTIVIEW_FORMULA_MBR", "true")
    luma_cfg_on = UzhiOCRLumaConfig()
    assert luma_cfg_on.pipeline_mode == "adaptive_1p5"
    assert luma_cfg_on.enable_multiview_table_mbr is True
    assert luma_cfg_on.table_crop_lora_name == "f10_real_table_crop"
    assert luma_cfg_on.table_crop_fallback_lora_name == "f11_soup35"
    assert luma_cfg_on.vjudge_lora_name == "vjudge_real7k"
    assert luma_cfg_on.mbr_dense_min_tables == 5
    assert luma_cfg_on.enable_multiview_formula_mbr is True


def test_v134_h3_row_inflation_guard_and_veto() -> None:
    rec8 = _base_record(n_rows=8, orig_cells=32)
    gate = {"max_tr_ratio": 1.25}
    assert check_table_candidate_safety(rec8, _healthy_cand(n_rows=10), gate) == (True, "ok")
    assert check_table_candidate_safety(rec8, _healthy_cand(n_rows=11), gate) == (False, "row_inflation")
    assert check_table_candidate_safety(_base_record(n_rows=2, orig_cells=8), _healthy_cand(n_rows=4), gate) == (
        True,
        "ok",
    )

    rec_inflated = _base_record(
        n_rows=8,
        orig_cells=32,
        views={
            "v2f": _healthy_cand(n_rows=10),
            "v2h": _healthy_cand(n_rows=10),
            "v3": _healthy_cand(n_rows=11),
        },
        canon_T={"v1_v2f": 0.65, "v1_v2h": 0.65, "v1_v3": 0.55, "v2f_v2h": 0.99, "v2h_v3": 0.82},
        pair_T={"v1_v2f": 0.65, "v1_v2h": 0.65, "v1_v3": 0.55, "v2f_v2h": 0.99, "v2h_v3": 0.82},
    )
    assert evaluate_mbr_stage(rec_inflated, DEFAULT_V134_STAGES[4]) == (None, "row_inflation_veto")
    assert evaluate_mbr_cascade([rec_inflated], stages=DEFAULT_V134_STAGES) == []
    assert [(d.winner_view, d.reason) for d in evaluate_mbr_cascade([rec_inflated])] == [("v3", "MBR_v2h_v3_v3")]


def test_v134_stage7_precision_band_true_mbr_vjudge() -> None:
    rec_pass = _base_record(
        n_rows=6,
        orig_cells=24,
        views={
            "v2f": _healthy_cand(n_rows=6),
            "v2h": _healthy_cand(n_rows=6),
            "v3": _healthy_cand(n_rows=6),
        },
        canon_T={
            "v1_v2f": 0.93,
            "v1_v2h": 0.94,
            "v1_v3": 0.92,
            "v2f_v2h": 0.97,
            "v2f_v3": 0.94,
            "v2h_v3": 0.96,
        },
        vjudge_scores={
            "v2h": VisualJudgeCandidateScore(sym_margin=4.50, both_agree_cand=True, eligible=True),
        },
    )
    decs = evaluate_mbr_cascade([rec_pass], stages=DEFAULT_V134_STAGES)
    assert [(d.winner_view, d.reason) for d in decs] == [("v2h", "S7_MBR_VJ_v2h")]

    rec_low_margin = _base_record(
        n_rows=6,
        orig_cells=24,
        views=rec_pass.views,
        canon_T=rec_pass.canon_T,
        vjudge_scores={"v2h": VisualJudgeCandidateScore(sym_margin=3.95, both_agree_cand=True, eligible=True)},
    )
    assert evaluate_mbr_cascade([rec_low_margin], stages=DEFAULT_V134_STAGES) == []

    rec_row_diff = _base_record(
        n_rows=6,
        orig_cells=24,
        views={
            "v2f": _healthy_cand(n_rows=6),
            "v2h": _healthy_cand(n_rows=7),
            "v3": _healthy_cand(n_rows=6),
        },
        canon_T=rec_pass.canon_T,
        vjudge_scores=rec_pass.vjudge_scores,
    )
    assert evaluate_mbr_cascade([rec_row_diff], stages=DEFAULT_V134_STAGES) == []

    rec_low_t1c = _base_record(
        n_rows=6,
        orig_cells=24,
        views=rec_pass.views,
        canon_T={**rec_pass.canon_T, "v1_v2h": 0.88, "v2f_v2h": 0.91, "v2h_v3": 0.90},
        vjudge_scores=rec_pass.vjudge_scores,
    )
    assert evaluate_mbr_stage(rec_low_t1c, DEFAULT_V134_STAGES[-1]) == (None, "none")

    rec_fp_veto = _base_record(
        n_rows=6,
        orig_cells=24,
        views=rec_pass.views,
        canon_T={
            "v1_v2f": 0.96,
            "v1_v2h": 0.96,
            "v1_v3": 0.92,
            "v2f_v2h": 0.97,
            "v2f_v3": 0.97,
            "v2h_v3": 0.97,
        },
        vjudge_scores={"v3": VisualJudgeCandidateScore(sym_margin=5.20, both_agree_cand=True, eligible=True)},
    )
    assert evaluate_mbr_stage(rec_fp_veto, DEFAULT_V134_STAGES[-1]) == (None, "none")

    no_s7 = build_v134_stages(enable_stage7_vjudge=False)
    assert len(no_s7) == len(DEFAULT_KNOCKOUT_V5_STAGES)
    assert evaluate_mbr_cascade([rec_pass], stages=no_s7) == []


def test_v134_resolve_crop_fallback_only_when_primary_missing() -> None:
    raw_missing_v3 = {
        "v1_html": _make_html(5),
        "orig_cells": 20,
        "orig_toks": 30,
        "v2c": {
            "html": _make_html(5),
            "best_sim": 0.9,
            "sim_margin": 0.5,
            "cand_toks": 30,
            "char_pres": 0.96,
            "num_pres": 0.98,
            "p_nums": 6,
            "len_ratio": 1.0,
        },
        "v3_fallback": {
            "html": _make_html(5),
            "best_sim": 0.93,
            "sim_margin": 0.5,
            "cand_toks": 30,
            "char_pres": 0.98,
            "num_pres": 0.99,
            "p_nums": 6,
            "len_ratio": 1.0,
            "rvis_delta": 0.02,
        },
        "canon_T": {"v1_v2c": 0.80, "v1_v3_fallback": 0.81, "v2c_v3_fallback": 0.93},
    }
    assert evaluate_mbr_cascade([raw_missing_v3], stages=DEFAULT_V134_STAGES, use_crop_fallback=False) == []
    decs = evaluate_mbr_cascade([raw_missing_v3], stages=DEFAULT_V134_STAGES, use_crop_fallback=True)
    assert len(decs) == 1
    assert decs[0].winner_view == "v3"
    assert decs[0].reason == "MBR_v2c_v3_v3"
    assert decs[0].record.metadata["v3_source"] == "v3_fallback"

    rec_has_v3 = _base_record(
        n_rows=5,
        views={
            "v3": _healthy_cand(n_rows=5, html="<table><tr><td>PRIMARY</td></tr></table>"),
            "v3_fallback": _healthy_cand(n_rows=5, html="<table><tr><td>FB</td></tr></table>"),
        },
    )
    resolved = resolve_crop_fallback(rec_has_v3)
    assert "PRIMARY" in resolved.get_view_html("v3")
