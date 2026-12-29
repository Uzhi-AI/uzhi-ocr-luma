"""Unit tests for v3.1.8 general multi-table pairing, swap recovery, omitted-table recovery, and table gate fixes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from PIL import Image

from uzhi_ocr_luma.cli import build_config_from_args, build_parser
from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.prose_rejoin_v2 import extract_tables_verbatim
from uzhi_ocr_luma.table_multitable_pairing import (
    collect_bipartite_candidate_table_blocks,
    dedup_overlapping_table_blocks,
    drop_tiny_degenerate_table_blocks,
    insert_omitted_tables_preserving_locks,
    pair_residual_truncated_spans,
    resolve_table_layout_pairs,
    should_accept_omitted_layout_table,
    solve_bipartite_table_matching,
    strip_leaked_caption_row0,
)
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    _select_best_table_cluster,
    compute_pairwise_teds_pair,
    evaluate_v148_table_candidate_gate,
    run_v150_renderback_table_rescue,
)


@dataclass
class _FakeBlock:
    bbox: tuple[int, int, int, int]
    confidence: float = 0.95
    reading_order_rank: int = 0
    category: str = "table"

    def aabb(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        return self.bbox


class _FakeLayout:
    def __init__(self, blocks: list[_FakeBlock]) -> None:
        self._blocks = blocks

    def blocks_by_category(self, cat: str, *, min_conf: float = 0.0) -> list[_FakeBlock]:
        return [b for b in self._blocks if b.category == cat and b.confidence >= min_conf]


def _make_html_table(rows: list[list[str]], *, colspans: dict[tuple[int, int], int] | None = None) -> str:
    cs = colspans or {}
    parts = ["<table>"]
    for ri, row in enumerate(rows):
        parts.append("<tr>")
        for ci, val in enumerate(row):
            span = cs.get((ri, ci), 1)
            attr = f' colspan="{span}"' if span > 1 else ""
            parts.append(f"<td{attr}>{val}</td>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 1. Overlap dedup, tiny-sliver pruning & conservative pairing
# ---------------------------------------------------------------------------


def test_dedup_and_resolve_table_layout_pairs_nested_and_conf_sweep() -> None:
    outer = _FakeBlock((100, 100, 900, 500), confidence=0.92, reading_order_rank=1)
    inner_nested = _FakeBlock((120, 120, 880, 480), confidence=0.95, reading_order_rank=2)
    sliver = _FakeBlock((10, 10, 20, 400), confidence=0.70, reading_order_rank=3)
    low_fp = _FakeBlock((100, 600, 900, 900), confidence=0.50, reading_order_rank=4)

    deduped = dedup_overlapping_table_blocks([outer, inner_nested], img_w=1000, img_h=1200)
    assert deduped == [outer]

    pruned = drop_tiny_degenerate_table_blocks([outer, sliver], img_w=1000, img_h=1200)
    assert pruned == [outer]

    lay = _FakeLayout([outer, inner_nested, sliver, low_fp])
    pairs, mode = resolve_table_layout_pairs([object()], lay, img_w=1000, img_h=1200)
    assert len(pairs) == 1
    assert pairs[0][1] == (100, 100, 900, 500)
    assert mode.startswith("conf_thresh_")

    # Pathological fragmentation (>24 boxes) returns empty cleanly for bipartite candidates.
    frag = _FakeLayout([_FakeBlock((10 + i * 35, 10, 42 + i * 35, 100), confidence=0.95) for i in range(30)])
    assert collect_bipartite_candidate_table_blocks(frag, img_w=2000, img_h=2000, max_boxes=24) == []


# ---------------------------------------------------------------------------
# 2. Hardened strip_leaked_caption_row0 (works for +1 AND +2 rows, case/markdown insensitive)
# ---------------------------------------------------------------------------


def test_strip_leaked_caption_row0_case_markdown_and_multi_row_gain() -> None:
    v1 = _make_html_table([["Item", "Q1", "Q2"], ["Alpha", "10", "20"]])
    cand_plus2 = (
        "<table>"
        "<tr><td colspan='3'>TABLE 2: QUARTERLY REVENUE</td></tr>"
        "<tr><td>Item</td><td>Q1</td><td>Q2</td></tr>"
        "<tr><td>Alpha</td><td>10</td><td>20</td></tr>"
        "<tr><td>Beta</td><td>30</td><td>40</td></tr>"
        "</table>"
    )
    ctx = "Previous prose.\n\n**Table 2: Quarterly Revenue**\n\n"
    stripped = strip_leaked_caption_row0(v1, cand_plus2, ctx)
    assert "QUARTERLY REVENUE" not in stripped
    assert stripped.count("<tr>") == 3

    # Must NOT strip a genuine section row that is NOT in ctx_before.
    unchanged = strip_leaked_caption_row0(v1, cand_plus2, "Unrelated preceding paragraph.")
    assert unchanged == cand_plus2


# ---------------------------------------------------------------------------
# 3. Bipartite matching + omitted-table recovery gate + lock-preserving insertion
# ---------------------------------------------------------------------------


def test_solve_bipartite_table_matching_fixes_reading_order_swap() -> None:
    t_a = _make_html_table([["Metric", "Value"], ["Revenue", "1234"], ["Margin", "56.7"]])
    t_b = _make_html_table([["City", "Temp"], ["Boston", "42"], ["Chicago", "38"]])
    t_c = _make_html_table([["Index", "Close", "Chg"], ["Shanghai", "3229", "+22"], ["Nikkei", "40083", "+776"], ["Stoxx600", "514", "+1.7"]])

    match = solve_bipartite_table_matching([t_b, t_c, t_a], [t_a, t_b], min_f1=0.40)
    assert match.span_to_box == {0: 2, 1: 0}
    assert match.unmatched_box_idxs == [1]
    assert match.swap_count == 2


def test_should_accept_omitted_layout_table_accepts_true_omission_and_blocks_fps() -> None:
    existing_t = _make_html_table(
        [["Stock", "Close", "Chg"], ["Abbott Labs", "113.40", "+0.36"], ["Allstate Corp", "186.04", "+0.13"], ["Exelon Corp", "37.53", "-0.27"]]
    )
    existing_t2 = _make_html_table(
        [["Stock", "Close", "Chg"], ["Ford Motor", "10.12", "-0.05"], ["Home Depot", "389.10", "+1.20"], ["Paychex Inc", "140.22", "+0.80"]]
    )
    omitted_t = _make_html_table(
        [
            ["Stock", "Close", "Chg"],
            ["SRIVARU Holding", "0.08", "+0.04"],
            ["CERO Therapeutics", "0.05", "+0.01"],
            ["Algorithm Holdings", "0.23", "+0.08"],
            ["Hoth Therapeutics", "2.15", "+0.44"],
        ]
    )
    cur_md = f"Market Summary\n\n{existing_t}\n\n{existing_t2}\n\n$$x^2 + y^2 = 1$$"
    good_vm = {
        "rb_available": True,
        "topo_available": True,
        "cand_rb": 0.72,
        "cand_topo": 0.68,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "cand_col_collapse": False,
    }

    ok, why, _ = should_accept_omitted_layout_table(
        omitted_t, cur_md, [existing_t, existing_t2], box_conf=0.96, box_area=90_000, vis_metrics=good_vm
    )
    assert ok and why == "ACCEPT_V150_OMITTED_LAYOUT_TABLE_RECOVERY"

    # Negative control 1: already present as prose in cur_md -> MUST REJECT!
    prose_md = cur_md + "\n\nSRIVARU Holding 0.08 +0.04\nCERO Therapeutics 0.05 +0.01\nAlgorithm Holdings 0.23 +0.08\nHoth Therapeutics 2.15 +0.44"
    ok_p, why_p, _ = should_accept_omitted_layout_table(
        omitted_t, prose_md, [existing_t, existing_t2], box_conf=0.96, box_area=90_000, vis_metrics=good_vm
    )
    assert (not ok_p) and why_p == "reject_omitted_already_in_markdown"

    # Negative control 2: low confidence -> MUST REJECT!
    ok_c, why_c, _ = should_accept_omitted_layout_table(
        omitted_t, cur_md, [existing_t, existing_t2], box_conf=0.72, box_area=90_000, vis_metrics=good_vm
    )
    assert (not ok_c) and why_c == "reject_omitted_low_conf"

    # Negative control 3: low visual Render-Back -> MUST REJECT!
    bad_vm = {**good_vm, "cand_rb": 0.42}
    ok_v, why_v, _ = should_accept_omitted_layout_table(
        omitted_t, cur_md, [existing_t, existing_t2], box_conf=0.96, box_area=90_000, vis_metrics=bad_vm
    )
    assert (not ok_v) and why_v == "reject_omitted_low_visual_score"

    # Lock-preserving insertion at anchor 0 preserves formulas and existing tables verbatim.
    new_md, n_ins = insert_omitted_tables_preserving_locks(cur_md, insertions=[(0, omitted_t)])
    assert n_ins == 1
    assert existing_t in new_md and existing_t2 in new_md and omitted_t in new_md
    assert "$$x^2 + y^2 = 1$$" in new_md
    assert new_md.index(existing_t) < new_md.index(omitted_t) < new_md.index(existing_t2)


# ---------------------------------------------------------------------------
# 4. Gate G1 cand_tr != orig_tr bugfix + high-consensus same-grid upgrade + Tier 2b span_struct_n_agree
# ---------------------------------------------------------------------------


def test_gate_g1_does_not_block_single_row_fix_on_long_table() -> None:
    rows_36 = [["Country", "Index", "OneWeek", "YearToDate"]] + [
        [f"Country_{i:02d}", f"IDX_{i:02d}", f"{100 + i}.5", f"{200 + i}.2"] for i in range(1, 36)
    ]
    v1 = _make_html_table([["% change on:"] + ["", "", ""]] + rows_36[1:])
    cand = _make_html_table(rows_36[1:])  # 36 -> 35 rows, v1_teds_s >= 0.985!
    assert compute_pairwise_teds_pair(v1, cand)[1] >= 0.985
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.65,
        "cand_rb": 0.72,
        "rb_delta": 0.070,
        "v1_topo": 0.68,
        "cand_topo": 0.71,
        "delta_topo": 0.030,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(v1, cand, n_agree=3, vis_metrics=vm)
    assert ok, f"Expected single-row fix on 36-row table to pass Gate G1, got {why}"
    assert why == "ACCEPT_V148_T2_CONSENSUS_STRUCTURAL"

    # Negative control: negative visual delta must stay rejected even on single-row change.
    vm_bad = {**vm, "rb_delta": -0.020, "delta_topo": -0.015}
    ok_bad, _, _ = evaluate_v148_table_candidate_gate(v1, cand, n_agree=3, vis_metrics=vm_bad)
    assert not ok_bad


def test_tier4_blocks_header_shredding_row_inflation_with_text_loss() -> None:
    v1 = _make_html_table(
        [
            ["Item", "Start", "FairValueChangeGainLoss", "EquityFairValueAccum", "ImpairmentLoss", "End"],
            ["BondA", "151", "28", "-", "-", "103"],
            ["BondB", "1866", "163", "-", "-", "2218"],
            ["BondC", "32845", "-", "163", "-", "29234"],
        ]
    )
    cand_shredded = (
        "<table>"
        '<tr><td rowspan="2">Item</td><td rowspan="2">Start</td><td colspan="4">FairValueChange</td></tr>'
        "<tr><td>Loss</td><td>Accum</td><td>Impairment</td><td>End</td></tr>"
        "<tr><td>BondA</td><td>151</td><td>28</td><td>-</td><td>-</td><td>103</td></tr>"
        "<tr><td>BondB</td><td>1866</td><td>163</td><td>-</td><td>-</td><td>2218</td></tr>"
        "<tr><td>BondC</td><td>32845</td><td>-</td><td>163</td><td>-</td><td>29234</td></tr>"
        "</table>"
    )
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.46,
        "cand_rb": 0.56,
        "rb_delta": 0.100,
        "v1_topo": 0.43,
        "cand_topo": 0.57,
        "delta_topo": 0.140,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(v1, cand_shredded, n_agree=3, vis_metrics=vm)
    assert not ok, f"Expected Tier 4 to reject row-inflating header text loss, got {why}"


def test_gate_g1_high_consensus_visual_cell_upgrade_and_negative_control() -> None:
    v1 = _make_html_table([["Col1", "Col2", "Col3"], ["Alpha", "100", "200"], ["Beta", "300", "400"]])
    cand = _make_html_table([["Col1", "Col2", "Col3"], ["Alpha Co", "100", "200"], ["Beta Inc", "300", "400"]])
    vm_good = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.58,
        "cand_rb": 0.64,
        "rb_delta": 0.060,
        "v1_topo": 0.60,
        "cand_topo": 0.63,
        "delta_topo": 0.030,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(v1, cand, n_agree=3, vis_metrics=vm_good)
    assert ok and why == "ACCEPT_V150_HIGH_CONSENSUS_VISUAL_CELL_UPGRADE"

    # Negative control: negative delta_topo MUST stay rejected!
    vm_bad = {**vm_good, "delta_topo": -0.005}
    ok_bad, why_bad, _ = evaluate_v148_table_candidate_gate(v1, cand, n_agree=3, vis_metrics=vm_bad)
    assert (not ok_bad) and why_bad == "reject_G1_identical_structure_churn"


def test_tier2b_span_struct_n_agree_stabilizes_section_divider_colspan() -> None:
    # 5 section divider rows with 4 empty filler cells each = 20 empty cells consolidated into 5 colspans.
    v1_rows = [["Item", "2024", "2023", "2022", "2021"]]
    c1_rows: list[str] = ["<tr><td>Item</td><td>2024</td><td>2023</td><td>2022</td><td>2021</td></tr>"]
    c2_rows: list[str] = ["<tr><td>Item</td><td>2024</td><td>2023</td><td>2022</td><td>2021</td></tr>"]
    for s in range(5):
        v1_rows.append([f"Section {s}:", "", "", "", ""])
        c1_rows.append(f'<tr><td colspan="5">Section {s}:</td></tr>')
        c2_rows.append(f'<tr><td colspan="5">Section {s}：</td></tr>')  # minor colon variant splits cluster
        for r in range(3):
            row = [f"Line {s}_{r}", f"{100+s+r}", f"{200+s+r}", f"{300+s+r}", f"{400+s+r}"]
            v1_rows.append(row)
            tr = "<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>"
            c1_rows.append(tr)
            c2_rows.append(tr)

    v1 = _make_html_table(v1_rows)
    c1 = "<table>" + "".join(c1_rows) + "</table>"
    c2 = "<table>" + "".join(c2_rows) + "</table>"
    clusters = [
        {"cand_html": c1, "n_agree": 1, "agree_views": ["v1_tight2x_t0"], "rep_view": "v1_tight2x_t0"},
        {"cand_html": c2, "n_agree": 1, "agree_views": ["v2_pad1p6x_t0"], "rep_view": "v2_pad1p6x_t0"},
    ]
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.90,
        "cand_rb": 0.87,
        "rb_delta": -0.030,
        "v1_topo": 0.91,
        "cand_topo": 0.88,
        "delta_topo": -0.030,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
    }
    ok, why, _, _ = _select_best_table_cluster(v1, clusters, [vm, vm], ctx_before="", ctx_after="")
    assert ok and why == "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION"


# ---------------------------------------------------------------------------
# 5. End-to-end Stage-4B swap detection + omitted table recovery test
# ---------------------------------------------------------------------------


def test_renderback_table_rescue_detects_swap_and_recovers_omitted_table() -> None:
    t_a_v1 = _make_html_table([["Metric", "Q1", "Q2"], ["Alpha", "10", "20"], ["Beta", "30", "40"]])
    t_b_v1 = _make_html_table([["City", "High", "Low"], ["Boston", "55", "40"], ["Miami", "78", "68"]])
    t_omitted = _make_html_table(
        [
            ["Index", "Close", "Change"],
            ["Shanghai", "3229.64", "+22.7"],
            ["Stoxx600", "514.67", "+1.7"],
            ["Nikkei", "40083.30", "+776.3"],
            ["MSCI-EAFE", "2292.84", "+17.1"],
        ]
    )
    # Stage-1 emitted [t_a_v1, t_b_v1] + a display formula, completely omitting t_omitted.
    cur_md = f"Intro prose.\n\n{t_a_v1}\n\nMiddle prose.\n\n{t_b_v1}\n\n$$E = mc^2$$"

    # PP-DocLayout emits 3 boxes where boxes are SWAPPED relative to Stage-1 AND include t_omitted!
    lay = _FakeLayout(
        [
            _FakeBlock((50, 50, 450, 250), confidence=0.96, reading_order_rank=1),    # box 0 -> t_b_v1
            _FakeBlock((50, 300, 450, 500), confidence=0.97, reading_order_rank=2),   # box 1 -> t_omitted
            _FakeBlock((50, 550, 450, 750), confidence=0.95, reading_order_rank=3),   # box 2 -> t_a_v1
        ]
    )
    im = Image.new("RGB", (600, 800), (255, 255, 255))
    # Draw distinct dark bands per box so crop intensity identifies which box VLM received.
    for y in range(60, 240):
        for x in range(60, 440):
            im.putpixel((x, y), (200, 200, 200))
    for y in range(310, 490):
        for x in range(60, 440):
            im.putpixel((x, y), (140, 140, 140))
    for y in range(560, 740):
        for x in range(60, 440):
            im.putpixel((x, y), (80, 80, 80))

    async def fake_vlm(crop: Image.Image, prompt: str, max_tokens: int, **kwargs: Any) -> str:
        px = crop.getpixel((crop.width // 2, crop.height // 2))
        val = int(px[0]) if isinstance(px, tuple) else (int(px) if isinstance(px, (int, float)) else 0)
        if val >= 170:
            return t_b_v1
        if val >= 110:
            return t_omitted
        return t_a_v1

    def fake_scorer(rb_crop: Image.Image, v1_p9c: str, cand_htmls: Any) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.72,
                "cand_rb": 0.72,
                "rb_delta": 0.0,
                "v1_topo": 0.70,
                "cand_topo": 0.70,
                "delta_topo": 0.0,
                "v1_hyb": 0.70,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
                "cand_span_balance_ok": True,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
            }
            for _ in cand_htmls
        ]

    events: list[dict[str, Any]] = []
    try:
        out_md, calls = asyncio.run(
            run_v150_renderback_table_rescue(
                im,
                cur_md,
                lay,
                fake_vlm,
                events,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=False,
            )
        )
    finally:
        im.close()
    assert calls == 3  # exactly 1 v0 call per layout box, zero wasted calls!
    assert t_a_v1 in out_md and t_b_v1 in out_md and t_omitted in out_md
    assert "$$E = mc^2$$" in out_md
    assert any(e.get("pillar") == "v150_omitted_layout_table_recovery" and e.get("accepted") for e in events)


# ---------------------------------------------------------------------------
# 6. CR R1 regression tests (B1, B2, M1, M3, M4, M5)
# ---------------------------------------------------------------------------


def _make_two_band_image() -> Image.Image:
    im = Image.new("RGB", (600, 600), (255, 255, 255))
    for y in range(60, 240):
        for x in range(60, 440):
            im.putpixel((x, y), (200, 200, 200))
    for y in range(320, 500):
        for x in range(60, 440):
            im.putpixel((x, y), (90, 90, 90))
    return im


def test_b1_swap_on_equal_count_remaps_bipartite() -> None:
    t_a_v1 = _make_html_table([["Metric", "Q1", "Q2"], ["Alpha", "10", "20"], ["Beta", "30", "40"]])
    t_b_v1 = _make_html_table([["City", "High", "Low"], ["Boston", "55", "40"], ["Miami", "78", "68"]])
    cur_md = f"Header\n\n{t_a_v1}\n\nMid\n\n{t_b_v1}"
    lay = _FakeLayout(
        [
            _FakeBlock((50, 50, 450, 250), confidence=0.96, reading_order_rank=1),  # box 0 -> t_b_v1
            _FakeBlock((50, 310, 450, 510), confidence=0.95, reading_order_rank=2),  # box 1 -> t_a_v1
        ]
    )
    im = _make_two_band_image()

    async def fake_vlm(crop: Image.Image, prompt: str, max_tokens: int, **kwargs: Any) -> str:
        px = crop.getpixel((crop.width // 2, crop.height // 2))
        val = int(px[0]) if isinstance(px, tuple) else (int(px) if isinstance(px, (int, float)) else 0)
        return t_b_v1 if val >= 150 else t_a_v1

    def fake_scorer(rb_crop: Image.Image, v1_p9c: str, cand_htmls: Any) -> list[dict[str, Any]]:
        px = rb_crop.getpixel((rb_crop.width // 2, rb_crop.height // 2))
        val = int(px[0]) if isinstance(px, tuple) else (int(px) if isinstance(px, (int, float)) else 0)
        box_is_b = val >= 150
        v1_is_b = "Boston" in v1_p9c
        matched_box = box_is_b == v1_is_b
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.74 if matched_box else 0.45,
                "cand_rb": 0.74,
                "rb_delta": 0.0 if matched_box else 0.29,
                "v1_topo": 0.72 if matched_box else 0.45,
                "cand_topo": 0.72,
                "delta_topo": 0.0 if matched_box else 0.27,
                "v1_hyb": 0.74 if matched_box else 0.45,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
                "cand_span_balance_ok": True,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
            }
            for _ in cand_htmls
        ]

    events: list[dict[str, Any]] = []
    try:
        out_md, calls = asyncio.run(
            run_v150_renderback_table_rescue(
                im,
                cur_md,
                lay,
                fake_vlm,
                events,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=False,
            )
        )
    finally:
        im.close()
    assert calls == 2  # box 0 cached from swap trigger, box 1 probed once in bipartite!
    bip_ev = [e for e in events if e.get("pillar") == "v150_multitable_bipartite_pairing"]
    assert len(bip_ev) == 1
    assert bip_ev[0]["trigger"] == "swap_detected"
    assert bip_ev[0]["mode"] == "bipartite"
    assert bip_ev[0]["swaps"] == 2
    assert len(extract_tables_verbatim(out_md)) == 2


def test_b1_truncated_non_swapped_equal_count_falls_back_positionally_without_duplicating() -> None:
    t_ok = _make_html_table([["Metric", "Q1", "Q2"], ["Alpha", "10", "20"], ["Beta", "30", "40"]])
    full_rows = [["Ticker", "Close", "Volume"]] + [[f"Corp_{i:02d}", f"{100 + i}.50", f"{5000 + i}"] for i in range(1, 15)]
    t_full = _make_html_table(full_rows)
    # Ragged + truncated Stage-1 table (F1 < 0.25 vs full, v1_broken=True so Tier 1 rescues in-place!)
    t_trunc = (
        "<table>"
        "<tr><td>Ticker</td><td>Close</td><td>Volume</td></tr>"
        "<tr><td>Corp_01</td><td>101.50</td></tr>"
        "</table>"
    )

    cur_md = f"Report\n\n{t_ok}\n\nDetail\n\n{t_trunc}"
    lay = _FakeLayout(
        [
            _FakeBlock((50, 50, 450, 250), confidence=0.96, reading_order_rank=1),  # box 0 -> t_ok
            _FakeBlock((50, 310, 450, 510), confidence=0.97, reading_order_rank=2),  # box 1 -> t_full
        ]
    )
    im = _make_two_band_image()

    async def fake_vlm(crop: Image.Image, prompt: str, max_tokens: int, **kwargs: Any) -> str:
        px = crop.getpixel((crop.width // 2, crop.height // 2))
        val = int(px[0]) if isinstance(px, tuple) else (int(px) if isinstance(px, (int, float)) else 0)
        return t_ok if val >= 150 else t_full

    def fake_scorer(rb_crop: Image.Image, v1_p9c: str, cand_htmls: Any) -> list[dict[str, Any]]:
        is_trunc = v1_p9c.count("<tr>") <= 2
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.40 if is_trunc else 0.78,
                "cand_rb": 0.76,
                "rb_delta": 0.36 if is_trunc else 0.0,
                "v1_topo": 0.42 if is_trunc else 0.76,
                "cand_topo": 0.74,
                "delta_topo": 0.32 if is_trunc else 0.0,
                "v1_hyb": 0.40 if is_trunc else 0.78,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
                "cand_span_balance_ok": True,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
            }
            for _ in cand_htmls
        ]

    events: list[dict[str, Any]] = []
    try:
        out_md, _calls = asyncio.run(
            run_v150_renderback_table_rescue(
                im,
                cur_md,
                lay,
                fake_vlm,
                events,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=False,
            )
        )
    finally:
        im.close()
    bip_ev = [e for e in events if e.get("pillar") == "v150_multitable_bipartite_pairing"]
    assert len(bip_ev) == 1
    assert bip_ev[0]["mode"] == "positional_fallback"
    assert bip_ev[0]["swaps"] == 0
    # Must rescue t_trunc IN PLACE and emit exactly 2 tables (NEVER duplicate as a 3rd omitted table!).
    out_tables = extract_tables_verbatim(out_md)
    assert len(out_tables) == 2
    assert "Corp_14" in out_tables[1]
    assert not any(e.get("pillar") == "v150_omitted_layout_table_recovery" for e in events)

    # Also verify omitted-table gate rejects a superset of an existing truncated table.
    ok_sup, why_sup, _ = should_accept_omitted_layout_table(
        t_full,
        cur_md,
        [t_ok, t_trunc],
        box_conf=0.97,
        box_area=90_000,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "cand_rb": 0.76,
            "cand_topo": 0.74,
            "cand_struct_factor": 1.0,
            "cand_span_balance_ok": True,
            "cand_col_collapse": False,
        },
    )
    assert (not ok_sup) and why_sup == "reject_omitted_duplicates_existing_table"


def test_b2_long_table_row_drop_with_numeric_loss_blocked_by_g1() -> None:
    # 70-row table dropping 1 data row containing 6 numeric tokens (>5% numeric loss on short num set or 1.4%):
    # Make numeric tokens concentrated so dropping 1 row yields num_pres ~ 0.92 (passes Tier 4 >=0.85 if G1 were bypassed!).
    rows_70 = [["Item", "Code", "Note", "Flag"]] + [[f"Label_{i:02d}", f"Tag_{i:02d}", "OK", "Y"] for i in range(1, 69)]
    rows_70.append(["Totals", "101 202 303 404", "505 606", "707"])
    rows_70.append(["Footer", "808 909 111 222", "333 444", "555"])
    v1 = _make_html_table(rows_70)
    cand_drop_num = _make_html_table(rows_70[:-2] + [rows_70[-1]])  # drops Totals row (50% num loss) -> wait test ~93% num_pres!
    # Construct exact ~93% numeric preservation (14 numeric tokens across 14 rows, drop 1 row with 1 numeric token => 13/14 = 92.86%):
    rows_b2 = [["Item", "Val", "Note", "Flag"]]
    for i in range(1, 70):
        val = f"{1000 + i}" if i <= 14 else f"Text_{i:02d}"
        rows_b2.append([f"Row_{i:02d}", val, "Stable", "OK"])
    v1_b2 = _make_html_table(rows_b2)
    cand_b2 = _make_html_table(rows_b2[:1] + rows_b2[2:])  # drops Row_01 (value 1001) => num_pres = 13/14 = 0.9286
    assert compute_pairwise_teds_pair(v1_b2, cand_b2)[1] >= 0.985
    vm_t4 = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.55,
        "cand_rb": 0.68,
        "rb_delta": 0.130,
        "v1_topo": 0.50,
        "cand_topo": 0.62,
        "delta_topo": 0.120,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(v1_b2, cand_b2, n_agree=3, vis_metrics=vm_t4)
    assert (not ok) and why == "reject_G1_identical_structure_churn", f"Expected B2 G1 block, got ok={ok} why={why}"
    assert v1 != cand_drop_num


def test_m1_config_client_and_cli_wire_multitable_bipartite_pairing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_MULTITABLE_BIPARTITE_PAIRING", "0")
    cfg_env = UzhiOCRLumaConfig()
    assert cfg_env.enable_multitable_bipartite_pairing is False

    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_MULTITABLE_BIPARTITE_PAIRING", raising=False)
    parser = build_parser()
    args = parser.parse_args(["parse", "dummy.png", "--disable-multitable-bipartite-pairing"])
    cfg_cli = build_config_from_args(args)
    assert cfg_cli.enable_multitable_bipartite_pairing is False

    import uzhi_ocr_luma.adaptive_hybrid_1p5 as ah_mod

    captured_cfgs: list[Any] = []

    class _StubEngine:
        def __init__(self, _vlm_fn: Any, *, config: Any, **_kw: Any) -> None:
            captured_cfgs.append(config)

        async def process_page(self, image: Any) -> Any:
            raise RuntimeError("stop_after_config_capture")

    monkeypatch.setattr(ah_mod, "AdaptiveHybrid1p5Engine", _StubEngine)
    client = UzhiOCRLumaClient(cfg_cli)
    monkeypatch.setattr(client, "_resolve_hybrid_components", lambda: (None, None, "none"))
    im = Image.new("RGB", (64, 64), (255, 255, 255))
    try:
        with pytest.raises(RuntimeError, match="stop_after_config_capture"):
            asyncio.run(client._parse_page_adaptive_1p5_async(None, asyncio.Semaphore(1), im, "prompt"))  # type: ignore[arg-type]
    finally:
        im.close()
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0].enable_multitable_bipartite_pairing is False


def test_m4_high_consensus_samegrid_rejects_digit_drop() -> None:
    v1 = _make_html_table([["Col1", "Col2", "Col3"], ["Alpha", "100", "200"], ["Beta", "300", "400"]])
    # Subtle digit drop ("400" -> "40") padded with extra letters so vis_char_delta >= 0 and char_pres >= 0.96.
    cand_drop = _make_html_table([["Col1", "Col2", "Col3"], ["Alpha Corp", "100", "200"], ["Beta Inc", "300", "40"]])
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.58,
        "cand_rb": 0.65,
        "rb_delta": 0.070,
        "v1_topo": 0.60,
        "cand_topo": 0.64,
        "delta_topo": 0.040,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
    }
    ok, why, _ = evaluate_v148_table_candidate_gate(v1, cand_drop, n_agree=4, vis_metrics=vm)
    assert (not ok) and why == "reject_G1_identical_structure_churn"


def test_m5_insert_omitted_offset0_prose_lock_and_trailing_prose_rejection() -> None:
    t1 = _make_html_table([["A", "B"], ["1", "2"]])
    t_ins = _make_html_table([["C", "D"], ["3", "4"]])
    # Offset-0 insertion when cur_md starts directly with a table must NOT prepend leading newlines.
    md_start_tbl = f"{t1}\n\nTrailing prose."
    out0, n0 = insert_omitted_tables_preserving_locks(md_start_tbl, insertions=[(-1, t_ins)])
    assert n0 == 1
    assert out0.startswith("<table>")
    assert out0 == f"{t_ins}\n\n{t1}\n\nTrailing prose."

    # Malformed candidate with trailing prose outside </table> must be rejected!
    out_bad, n_bad = insert_omitted_tables_preserving_locks(
        md_start_tbl,
        insertions=[(0, f"{t_ins} injected prose")],
    )
    assert n_bad == 0
    assert out_bad == md_start_tbl


def test_m3_bipartite_reuses_detab_v0_probe_cache_without_double_probing() -> None:
    t_existing = _make_html_table([["Item", "Q1", "Q2"], ["Alpha", "10", "20"], ["Beta", "30", "40"]])
    t_omitted = _make_html_table(
        [
            ["Index", "Close", "Chg"],
            ["Shanghai", "3229", "+22"],
            ["Stoxx600", "514", "+1.7"],
            ["Nikkei", "40083", "+776"],
            ["HangSeng", "19850", "+120"],
        ]
    )
    cur_md = f"Summary text.\n\n{t_existing}"
    lay = _FakeLayout(
        [
            _FakeBlock((50, 50, 450, 250), confidence=0.96, reading_order_rank=1),  # box 0 -> t_existing
            _FakeBlock((50, 310, 450, 510), confidence=0.96, reading_order_rank=2),  # box 1 -> t_omitted
        ]
    )
    im = _make_two_band_image()
    call_counter = 0

    async def fake_vlm(crop: Image.Image, prompt: str, max_tokens: int, **kwargs: Any) -> str:
        nonlocal call_counter
        call_counter += 1
        px = crop.getpixel((crop.width // 2, crop.height // 2))
        val = int(px[0]) if isinstance(px, tuple) else (int(px) if isinstance(px, (int, float)) else 0)
        return t_existing if val >= 150 else t_omitted

    def fake_scorer(rb_crop: Image.Image, v1_p9c: str, cand_htmls: Any) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.74,
                "cand_rb": 0.74,
                "rb_delta": 0.0,
                "v1_topo": 0.72,
                "cand_topo": 0.72,
                "delta_topo": 0.0,
                "v1_hyb": 0.72,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
                "cand_span_balance_ok": True,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
            }
            for _ in cand_htmls
        ]

    events: list[dict[str, Any]] = []
    try:
        out_md, calls = asyncio.run(
            run_v150_renderback_table_rescue(
                im,
                cur_md,
                lay,
                fake_vlm,
                events,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=True,  # detab runs FIRST, then bipartite reuses its v0 cache!
            )
        )
    finally:
        im.close()
    assert calls == 2 and call_counter == 2  # NOT 4! Zero double-probing between detab and bipartite!
    assert t_existing in out_md and t_omitted in out_md


# ---------------------------------------------------------------------------
# 7. CR R2 regression tests (CJK tokens, residual B1, cell-$$ & zero-ws locks, mixed-conf)
# ---------------------------------------------------------------------------


def test_r2_cjk_multitable_omitted_recovery_and_superset_block() -> None:
    # Distinct Chinese financial tables sharing the exact same 4 year headers (2021..2024):
    # previously len(t) >= 3 dropped ALL CJK tokens so only {2021..2024} remained, falsely rejecting!
    balance_sheet = _make_html_table(
        [
            ["资产负债项目", "2021", "2022", "2023", "2024"],
            ["货币资金", "10", "20", "30", "40"],
            ["应收账款", "11", "21", "31", "41"],
            ["固定资产", "12", "22", "32", "42"],
        ]
    )
    cash_flow = _make_html_table(
        [
            ["现金流量项目", "2021", "2022", "2023", "2024"],
            ["经营现金流", "81", "82", "83", "84"],
            ["投资现金流", "91", "92", "93", "94"],
            ["筹资现金流", "71", "72", "73", "74"],
        ]
    )
    income_stmt = _make_html_table(
        [
            ["利润表项目", "2021", "2022", "2023", "2024"],
            ["营业收入", "55", "65", "75", "85"],
            ["营业成本", "44", "54", "64", "74"],
            ["净利润", "15", "25", "35", "45"],
        ]
    )
    good_vm = {
        "rb_available": True,
        "topo_available": True,
        "cand_rb": 0.74,
        "cand_topo": 0.70,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
        "cand_col_collapse": False,
    }
    cur_md = f"财务摘要\n\n{balance_sheet}\n\n{cash_flow}"
    ok, why, _ = should_accept_omitted_layout_table(
        income_stmt, cur_md, [balance_sheet, cash_flow], box_conf=0.95, box_area=80_000, vis_metrics=good_vm
    )
    assert ok and why == "ACCEPT_V150_OMITTED_LAYOUT_TABLE_RECOVERY"

    # Negative control: truncated Chinese table with corrupted year tokens still blocked by CJK superset recall!
    trunc_income = _make_html_table(
        [
            ["利润表项目", "2020", "2019", "2018", "2017"],
            ["营业收入", "55", "65", "75", "85"],
        ]
    )
    ok_dup, why_dup, _ = should_accept_omitted_layout_table(
        income_stmt,
        f"财务摘要\n\n{balance_sheet}\n\n{cash_flow}\n\n{trunc_income}",
        [balance_sheet, cash_flow, trunc_income],
        box_conf=0.95,
        box_area=80_000,
        vis_metrics=good_vm,
    )
    assert (not ok_dup) and why_dup == "reject_omitted_duplicates_existing_table"


def test_r2_partial_swap_plus_truncated_third_table_rescues_all_without_duplicating() -> None:
    t_a = _make_html_table([["Metric", "Q1", "Q2"], ["Alpha", "10", "20"], ["Beta", "30", "40"]])
    t_b = _make_html_table([["City", "High", "Low"], ["Boston", "55", "40"], ["Miami", "78", "68"]])
    full_c_rows = [["Ticker", "Close", "Vol"]] + [[f"Firm_{i:02d}", f"{200 + i}.5", f"{8000 + i}"] for i in range(1, 14)]
    t_c_full = _make_html_table(full_c_rows)
    # Ragged truncated 3rd table in slot 2 while slots 0<->1 are swapped!
    t_c_trunc = "<table><tr><td>Ticker</td><td>Close</td><td>Vol</td></tr><tr><td>Firm_01</td><td>201.5</td></tr></table>"

    cur_md = f"Preamble\n\n{t_a}\n\nMid1\n\n{t_b}\n\nMid2\n\n{t_c_trunc}"
    lay = _FakeLayout(
        [
            _FakeBlock((50, 50, 450, 220), confidence=0.96, reading_order_rank=1),   # box 0 -> t_b (swapped!)
            _FakeBlock((50, 260, 450, 430), confidence=0.95, reading_order_rank=2),  # box 1 -> t_a (swapped!)
            _FakeBlock((50, 470, 450, 720), confidence=0.97, reading_order_rank=3),  # box 2 -> t_c_full (truncated!)
        ]
    )
    im = Image.new("RGB", (600, 780), (255, 255, 255))
    for y in range(60, 210):
        for x in range(60, 440):
            im.putpixel((x, y), (200, 200, 200))
    for y in range(270, 420):
        for x in range(60, 440):
            im.putpixel((x, y), (140, 140, 140))
    for y in range(480, 710):
        for x in range(60, 440):
            im.putpixel((x, y), (70, 70, 70))

    async def fake_vlm(crop: Image.Image, prompt: str, max_tokens: int, **kwargs: Any) -> str:
        px = crop.getpixel((crop.width // 2, crop.height // 2))
        val = int(px[0]) if isinstance(px, tuple) else (int(px) if isinstance(px, (int, float)) else 0)
        if val >= 170:
            return t_b
        if val >= 110:
            return t_a
        return t_c_full

    def fake_scorer(rb_crop: Image.Image, v1_p9c: str, cand_htmls: Any) -> list[dict[str, Any]]:
        px = rb_crop.getpixel((rb_crop.width // 2, rb_crop.height // 2))
        val = int(px[0]) if isinstance(px, tuple) else (int(px) if isinstance(px, (int, float)) else 0)
        is_trunc = "Firm_01" in v1_p9c and "Firm_13" not in v1_p9c
        matched_ab = (val >= 170 and "Boston" in v1_p9c) or (110 <= val < 170 and "Alpha" in v1_p9c)
        weak = is_trunc or (not matched_ab)
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.40 if weak else 0.75,
                "cand_rb": 0.76,
                "rb_delta": 0.36 if weak else 0.0,
                "v1_topo": 0.42 if weak else 0.73,
                "cand_topo": 0.74,
                "delta_topo": 0.32 if weak else 0.0,
                "v1_hyb": 0.40 if weak else 0.75,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
                "cand_span_balance_ok": True,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
            }
            for _ in cand_htmls
        ]

    events: list[dict[str, Any]] = []
    try:
        out_md, _calls = asyncio.run(
            run_v150_renderback_table_rescue(
                im,
                cur_md,
                lay,
                fake_vlm,
                events,
                table_visual_scorer=fake_scorer,
                enable_compact_grid_recovery=False,
            )
        )
    finally:
        im.close()
    out_tables = extract_tables_verbatim(out_md)
    assert len(out_tables) == 3  # zero duplicate!
    assert "Firm_13" in out_tables[2]  # truncated 3rd table rescued IN PLACE!
    assert not any(e.get("pillar") == "v150_omitted_layout_table_recovery" for e in events)


def test_r2_unequal_count_residual_truncated_span_and_true_omission() -> None:
    t_a = _make_html_table([["Metric", "Q1", "Q2"], ["Alpha", "10", "20"], ["Beta", "30", "40"]])
    t_omitted = _make_html_table(
        [
            ["Index", "Close", "Chg"],
            ["Shanghai", "3229", "+22"],
            ["Nikkei", "40083", "+776"],
            ["Stoxx600", "514", "+1.7"],
        ]
    )
    full_b_rows = [["Ticker", "Close", "Vol"]] + [[f"Corp_{i:02d}", f"{100 + i}.5", f"{5000 + i}"] for i in range(1, 14)]
    t_b_full = _make_html_table(full_b_rows)
    t_b_trunc = _make_html_table(full_b_rows[:2])  # F1 < 0.40 against t_b_full, but 100% subset!

    raw_match = solve_bipartite_table_matching([t_a, t_omitted, t_b_full], [t_a, t_b_trunc], min_f1=0.40)
    assert raw_match.span_to_box == {0: 0}
    assert raw_match.unmatched_span_idxs == [1]
    assert raw_match.unmatched_box_idxs == [1, 2]

    refined = pair_residual_truncated_spans(raw_match, [t_a, t_omitted, t_b_full], [t_a, t_b_trunc])
    assert refined.span_to_box == {0: 0, 1: 2}
    assert refined.unmatched_span_idxs == []
    assert refined.unmatched_box_idxs == [1]


def test_r2_omitted_table_cell_display_math_zero_ws_and_multitable_blob() -> None:
    t1 = _make_html_table([["Col", "Val"], ["A", "1"]])
    # Omitted table containing $$...$$ inside a <td> cell must NOT be falsely vetoed by FormulaLock!
    t_math_cell = "<table><tr><td>Expr</td><td>Val</td></tr><tr><td>$$a^2 + b^2$$</td><td>5</td></tr></table>"
    md_zero_ws = f"Intro{t1}Outro\n\n$$x = 1$$"
    out_ok, n_ok = insert_omitted_tables_preserving_locks(md_zero_ws, insertions=[(0, t_math_cell)])
    assert n_ok == 1
    assert t_math_cell in out_ok
    assert "$$x = 1$$" in out_ok

    # Multi-table blob with injected prose between two <table> tags MUST be rejected!
    blob = f"{t1}\nINJECTED PROSE\n{t_math_cell}"
    out_blob, n_blob = insert_omitted_tables_preserving_locks(md_zero_ws, insertions=[(0, blob)])
    assert n_blob == 0
    assert out_blob == md_zero_ws


def test_r2_collect_bipartite_retains_mid_conf_045_to_059_boxes() -> None:
    b_hi = _FakeBlock((50, 50, 450, 250), confidence=0.95, reading_order_rank=1)
    b_mid = _FakeBlock((50, 300, 450, 500), confidence=0.52, reading_order_rank=2)
    lay = _FakeLayout([b_hi, b_mid])
    cands = collect_bipartite_candidate_table_blocks(lay, img_w=1000, img_h=1000, min_conf=0.60, fallback_min_conf=0.45)
    assert len(cands) == 2

    # When 0.45 yields > max_boxes, falls back cleanly to 0.60!
    many_mid = [_FakeBlock((10 + i * 35, 10, 42 + i * 35, 100), confidence=0.50) for i in range(10)]
    lay_over = _FakeLayout([b_hi, *many_mid])
    cands_fb = collect_bipartite_candidate_table_blocks(
        lay_over, img_w=2000, img_h=2000, min_conf=0.60, fallback_min_conf=0.45, max_boxes=5
    )
    assert len(cands_fb) == 1
    assert cands_fb[0][0] is b_hi
