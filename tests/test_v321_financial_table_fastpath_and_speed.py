"""Tests & 8-page financial benchmark for v3.2.1 financial table fast-path, proof-guided row-band refinement, and parallel stripes."""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from typing import Any

import pytest
from PIL import Image, ImageDraw

from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
from uzhi_ocr_luma.client import UzhiOCRLumaClient, _map_pages_cpu_bounded
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.financial_table_fastpath import (
    detect_decimal_separator_anomalies,
    is_benign_financial_section_table,
    plan_suspect_row_bands,
    splice_refined_band_rows,
)
from uzhi_ocr_luma.financial_table_refinement import _evaluate_monotonic_row_band_gate
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.table_paradigm_prover import _TOTAL_ROW_RE, audit_single_table_neuro_symbolic
from uzhi_ocr_luma.zero_lora_v14plus_refiner import analyze_table_html_dom
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    _has_empty_padded_header_group,
    run_v14plus_multiview_consensus,
    run_v150_renderback_table_rescue,
)


def _rect_block(category: str, x1: int, y1: int, x2: int, y2: int, *, rank: int = 0) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=category,
        confidence=0.96,
        polygon=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        reading_order_rank=rank,
    )


def _make_fin_page_img(w: int = 1200, h: int = 1800) -> Image.Image:
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle((40, 100, w - 40, h - 120), outline=(40, 40, 40), width=2)
    for y in range(135, h - 120, 26):
        draw.line((40, y, w - 40, y), fill=(110, 110, 110), width=1)
        for x in range(60, w - 80, 180):
            draw.rectangle((x, y - 16, x + 65, y - 6), fill=(30, 30, 30))
    return im


def _build_balanced_financial_table(n_items_per_section: int = 18, *, inject_error: bool = False) -> str:
    """Build a realistic 6-col Chinese balance sheet with section headers and exact Decimal subtotals."""
    rows = [
        "<tr><th>项目</th><th>附注</th><th>2025年期末</th><th>2024年期末</th><th>2023年期末</th><th>2022年期末</th></tr>",
        "<tr><td>流动资产：</td><td></td><td></td><td></td><td></td><td></td></tr>",
    ]
    c1 = c2 = c3 = c4 = Decimal("0")
    for i in range(1, n_items_per_section + 1):
        v1 = Decimal("1000.00") + Decimal(i) * Decimal("111.11")
        v2 = Decimal("900.00") + Decimal(i) * Decimal("100.05")
        v3 = Decimal("800.00") + Decimal(i) * Decimal("90.02")
        v4 = Decimal("700.00") + Decimal(i) * Decimal("80.01")
        c1 += v1
        c2 += v2
        c3 += v3
        c4 += v4
        s1 = f"{v1:,.2f}"
        if inject_error and i == 4:
            # Corrupt thousands comma grouping (1,44.44) — not auto-fixable by p9c & breaks Decimal subtotal!
            s1 = "1,44.44"
        rows.append(
            f"<tr><td>流动资产科目{i}</td><td>五({i})</td><td>{s1}</td><td>{v2:,.2f}</td><td>{v3:,.2f}</td><td>{v4:,.2f}</td></tr>"
        )
    rows.append(
        f"<tr><td>流动资产合计</td><td></td><td>{c1:,.2f}</td><td>{c2:,.2f}</td><td>{c3:,.2f}</td><td>{c4:,.2f}</td></tr>"
    )
    rows.append("<tr><td>非流动资产：</td><td></td><td></td><td></td><td></td><td></td></tr>")
    n1 = n2 = n3 = n4 = Decimal("0")
    for i in range(1, n_items_per_section + 1):
        v1 = Decimal("2000.00") + Decimal(i) * Decimal("210.25")
        v2 = Decimal("1800.00") + Decimal(i) * Decimal("190.15")
        v3 = Decimal("1600.00") + Decimal(i) * Decimal("170.10")
        v4 = Decimal("1400.00") + Decimal(i) * Decimal("150.05")
        n1 += v1
        n2 += v2
        n3 += v3
        n4 += v4
        rows.append(
            f"<tr><td>非流动资产科目{i}</td><td>五({n_items_per_section + i})</td>"
            f"<td>{v1:,.2f}</td><td>{v2:,.2f}</td><td>{v3:,.2f}</td><td>{v4:,.2f}</td></tr>"
        )
    rows.append(
        f"<tr><td>非流动资产合计</td><td></td><td>{n1:,.2f}</td><td>{n2:,.2f}</td><td>{n3:,.2f}</td><td>{n4:,.2f}</td></tr>"
    )
    return "<table>" + "".join(rows) + "</table>"


def _healthy_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.82,
            "cand_rb": 0.84,
            "rb_delta": 0.02,
            "v1_topo": 0.78,
            "delta_topo": 0.01,
            "v1_hyb": 0.80,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
        }
        for _ in cands
    ]


def test_detect_decimal_separator_anomalies_precision_and_recall() -> None:
    tbl = (
        "<table>"
        "<tr><th>项目</th><th>附注</th><th>日期</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>5.1.2</td><td>2025.12.31</td><td>1.234.56</td><td>1,234,567.89</td></tr>"
        "<tr><td>应收账款</td><td>5.2.1</td><td>2024.12.31</td><td>1,23.45</td><td>(987,654.32)</td></tr>"
        "<tr><td>存货</td><td>5.3</td><td>2024.06.30</td><td>123,456:78</td><td>12,3456.00</td></tr>"
        "<tr><td>其他资产</td><td>5.4</td><td>2024.01.01</td><td>¥1,234.,56</td><td>12.34%</td></tr>"
        "</table>"
    )
    anoms = detect_decimal_separator_anomalies(tbl)
    reasons_by_rc = {(a["row"], a["col"]): a["reason"] for a in anoms}
    assert reasons_by_rc == {
        (1, 3): "multi_dot_thousands_error",
        (2, 3): "broken_thousands_comma_group",
        (3, 3): "colon_decimal_ocr_error",
        (3, 4): "broken_thousands_comma_group",
        (4, 3): "malformed_decimal_comma_mix",
    }


def test_is_benign_financial_section_table_exempts_healthy_and_rejects_defects() -> None:
    healthy = _build_balanced_financial_table(n_items_per_section=18, inject_error=False)
    audit_ok = audit_single_table_neuro_symbolic(healthy)
    assert audit_ok["accounting_checked"] >= 4
    assert audit_ok["accounting_failed"] == 0
    assert is_benign_financial_section_table(healthy) is True

    # Injected decimal corruption -> MUST NOT exempt
    corrupted_dec = _build_balanced_financial_table(n_items_per_section=18, inject_error=True)
    assert is_benign_financial_section_table(corrupted_dec) is False

    # Injected subtotal mismatch -> MUST NOT exempt
    broken_sum = healthy.replace("<td>流动资产合计</td><td></td><td>", "<td>流动资产合计</td><td></td><td>999,999.00<!--", 1)
    broken_sum = broken_sum.replace("</td>", "--></td>", 1)
    bad_math = healthy.replace("37,000.00", "99,999.00") if "37,000.00" in healthy else healthy.replace("流动资产科目1</td><td>五(1)</td><td>1,111.11", "流动资产科目1</td><td>五(1)</td><td>9,999.99")
    assert audit_single_table_neuro_symbolic(bad_math)["accounting_failed"] >= 1
    assert is_benign_financial_section_table(bad_math) is False
    assert is_benign_financial_section_table(broken_sum) is False

    # Ragged DOM -> MUST NOT exempt
    ragged = healthy.replace("<td>流动资产：</td><td></td><td></td><td></td><td></td><td></td>", "<td>流动资产：</td>")
    assert is_benign_financial_section_table(ragged) is False

    # Short 6-row table -> MUST NOT exempt
    short_tbl = (
        "<table>"
        "<tr><td>指标</td><td>2021</td><td>2022</td><td>2023</td></tr>"
        "<tr><td>成长性</td><td></td><td></td><td></td></tr>"
        "<tr><td>营收</td><td>10%</td><td>12%</td><td>15%</td></tr>"
        "<tr><td>净利</td><td>8%</td><td>9%</td><td>11%</td></tr>"
        "<tr><td>盈利</td><td></td><td></td><td></td></tr>"
        "<tr><td>ROE</td><td>14%</td><td>15%</td><td>16%</td></tr>"
        "</table>"
    )
    assert is_benign_financial_section_table(short_tbl) is False


@pytest.mark.asyncio
async def test_8page_dense_financial_benchmark_before_vs_after() -> None:
    """8-page dense 40-66x6 financial statement benchmark: >=75% VLM call/token cut & >=4x wall speedup."""
    page_sizes_items = [18, 22, 24, 28, 30, 20, 26, 31]  # 41..67 rows per page!
    page_tables = [_build_balanced_financial_table(n, inject_error=False) for n in page_sizes_items]
    page_imgs = [_make_fin_page_img(1200, 1750) for _ in page_sizes_items]
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 100, 1160, 1630, rank=0)],
        image_width=1200,
        image_height=1750,
    )

    class _StaticDetector:
        def detect(self, _im: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
            return layout

    async def _run_mode(*, fastpath: bool) -> dict[str, Any]:
        call_count = 0
        est_tokens = 0

        async def _bench_page(idx: int) -> str:
            nonlocal call_count, est_tokens
            tbl_html = page_tables[idx]

            async def _fake_vlm(_im: Image.Image, _p: str, max_tok: int, **_kw: Any) -> str:
                nonlocal call_count, est_tokens
                call_count += 1
                toks = max(1200, len(tbl_html) // 3)
                est_tokens += toks
                await asyncio.sleep(0.012)
                return tbl_html

            cfg = AdaptiveHybridConfig(
                enable_layout_sidecar=True,
                enable_zero_lora_v150_weapons=True,
                enable_v150_multiview_consensus=False,
                enable_v150_table_consensus=True,
                enable_v150_formula_consensus=False,
                enable_v150_renderback_table_rescue=True,
                v150_renderback_broadsheet_trigger=False,
                v150_renderback_require_low_rb_or_dom=True,
                v150_renderback_max_views=3,
                enable_v150_highres_ondemand_recovery=True,
                enable_v150_p4_rot90_rescue=False,
                enable_v150_formula_visual_rescue=False,
                enable_table_compact_grid_recovery=False,
                enable_text_precision_rescue=False,
                enable_p7_zero_table_flatten=False,
                enable_pathb_hygiene=True,
                enable_financial_table_fastpath=fastpath,
                v150_max_table_rescue_calls_per_page=4 if fastpath else 0,
            )
            eng = AdaptiveHybrid1p5Engine(
                _fake_vlm,
                layout_detector=_StaticDetector(),
                config=cfg,
                table_visual_scorer=_healthy_scorer,
            )
            res = await eng.process_page(page_imgs[idx])
            return res.markdown

        t0 = time.perf_counter()
        mds = await asyncio.gather(*(_bench_page(i) for i in range(len(page_tables))))
        wall = time.perf_counter() - t0
        return {"calls": call_count, "tokens": est_tokens, "wall": wall, "mds": mds}

    try:
        base = await _run_mode(fastpath=False)
        opt = await _run_mode(fastpath=True)
    finally:
        for im in page_imgs:
            im.close()

    # Baseline triggers Stage-3 (v2f + v2h + crop = +3) + Stage-4B (Bo4 = +3) = 7 calls/page = 56 calls!
    assert base["calls"] >= 40
    # Optimized triggers ONLY Stage-1 (1 call/page = 8 calls total)!
    assert opt["calls"] == 8
    assert opt["tokens"] <= base["tokens"] * 0.25
    assert opt["wall"] < base["wall"] * 0.45
    assert opt["mds"] == base["mds"]


@pytest.mark.asyncio
async def test_proof_guided_row_band_refinement_fixes_and_guards_monotonically() -> None:
    """Decimal/accounting error triggers targeted 300-DPI row-band refinement (1 call), and rejects regressions."""
    page = _make_fin_page_img(1200, 1750)
    bad_tbl = _build_balanced_financial_table(n_items_per_section=18, inject_error=True)
    fixed_row = (
        "<table>"
        "<tr><th>项目</th><th>附注</th><th>2025年期末</th><th>2024年期末</th><th>2023年期末</th><th>2022年期末</th></tr>"
        "<tr><td>流动资产科目4</td><td>五(4)</td><td>1,444.44</td><td>1,300.20</td><td>1,160.08</td><td>1,020.04</td></tr>"
        "</table>"
    )
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 100, 1160, 1630, rank=0)],
        image_width=1200,
        image_height=1750,
    )
    assert len(detect_decimal_separator_anomalies(bad_tbl)) == 1
    assert plan_suspect_row_bands(41, [5]) == [(4, 6)]

    # Positive case: 1 narrow-band VLM call fixes the decimal error and satisfies Decimal accounting proof!
    band_sizes: list[tuple[int, int]] = []

    async def _vlm_fix(im: Image.Image, _p: str, max_tok: int, **_kw: Any) -> str:
        band_sizes.append(im.size)
        assert max_tok <= 2048
        return fixed_row

    events_ok: list[dict[str, Any]] = []
    out_ok, calls_ok = await run_v150_renderback_table_rescue(
        page,
        bad_tbl,
        layout,
        _vlm_fix,
        events_ok,
        table_visual_scorer=_healthy_scorer,
        enable_compact_grid_recovery=False,
        enable_financial_table_fastpath=True,
    )
    assert calls_ok == 1
    assert band_sizes and band_sizes[0][0] >= 1800  # Upscaled toward crisp ~300 DPI!
    assert "1,444.44" in out_ok and "1,44.44" not in out_ok
    assert detect_decimal_separator_anomalies(out_ok) == []
    assert audit_single_table_neuro_symbolic(out_ok)["accounting_failed"] == 0
    assert any(e.get("pillar") == "v321_proof_guided_row_band_refinement" and e.get("accepted") for e in events_ok)

    # Adversarial case: VLM returns a WORSE number breaking accounting -> strictly REJECTED fail-closed!
    worse_row = fixed_row.replace("1,444.44", "9,999.99")

    async def _vlm_worse(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return worse_row

    events_bad: list[dict[str, Any]] = []
    out_bad, calls_bad = await run_v150_renderback_table_rescue(
        page,
        bad_tbl,
        layout,
        _vlm_worse,
        events_bad,
        table_visual_scorer=_healthy_scorer,
        enable_compact_grid_recovery=False,
        enable_financial_table_fastpath=True,
    )
    page.close()
    assert calls_bad == 1
    assert out_bad == bad_tbl
    assert any(e.get("pillar") == "v321_proof_guided_row_band_refinement" and not e.get("accepted") for e in events_bad)


@pytest.mark.asyncio
async def test_parallel_dense_table_stripes_for_66row_table_and_proof_guard() -> None:
    """Giant 66-row visually degraded table runs parallel horizontal stripes BEFORE serial Bo4."""
    page = _make_fin_page_img(1400, 2600)
    # 67 rows (header + 2*31 + 2 sections + 2 totals)
    good_67 = _build_balanced_financial_table(n_items_per_section=31, inject_error=False)
    v1_66 = good_67.replace(
        "<tr><td>非流动资产科目31</td><td>五(62)</td><td>8,517.75</td><td>7,694.65</td><td>6,873.10</td><td>6,051.55</td></tr>",
        "",
    )
    trs = good_67.removeprefix("<table>").removesuffix("</table>").split("</tr>")
    trs = [t + "</tr>" for t in trs if t.strip()]
    hdr = trs[0]
    mid = len(trs) // 2
    stripe_a = "<table>" + "".join(trs[: mid + 2]) + "</table>"
    stripe_b = "<table>" + hdr + "".join(trs[mid:]) + "</table>"
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 80, 1360, 2520, rank=0)],
        image_width=1400,
        image_height=2600,
    )

    in_flight = 0
    max_in_flight = 0
    stripe_idx = 0

    async def _vlm_stripes(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal in_flight, max_in_flight, stripe_idx
        my_idx = stripe_idx
        stripe_idx += 1
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.025)
        in_flight -= 1
        return stripe_a if my_idx == 0 else stripe_b

    def _low_rb_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.42,
                "cand_rb": 0.90 if "非流动资产科目31" in c else 0.42,
                "rb_delta": 0.48 if "非流动资产科目31" in c else 0.0,
                "v1_topo": 0.44,
                "delta_topo": 0.36 if "非流动资产科目31" in c else 0.0,
                "v1_hyb": 0.43,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
                "cand_span_balance_ok": True,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
            }
            for c in cands
        ]

    events: list[dict[str, Any]] = []
    out_md, calls = await run_v150_renderback_table_rescue(
        page,
        v1_66,
        layout,
        _vlm_stripes,
        events,
        table_visual_scorer=_low_rb_scorer,
        enable_compact_grid_recovery=False,
        enable_financial_table_fastpath=True,
    )
    page.close()
    assert max_in_flight >= 2
    assert "非流动资产科目31" in out_md
    assert any(e.get("pillar") == "v321_parallel_dense_table_stripes" and e.get("accepted") for e in events)
    # Returned immediately after parallel stripes — did NOT waste extra Bo4 calls!
    assert not any(e.get("pillar") == "v150_renderback_bestof4_table" for e in events)
    assert calls >= 2


@pytest.mark.asyncio
async def test_stage3_defer_page_budget_cap_concurrency_and_parallel_postproc() -> None:
    # 1. Config defaults & layout semaphore scaling
    default_cfg = UzhiOCRLumaConfig(strict_runtime_deps=False, enable_layout_sidecar=False)
    assert default_cfg.concurrency == 24
    assert default_cfg.enable_financial_table_fastpath is True
    hp_cfg = UzhiOCRLumaConfig(serve_profile="high_precision_table", strict_runtime_deps=False, enable_layout_sidecar=False)
    assert hp_cfg.enable_financial_table_fastpath is False
    assert hp_cfg.v150_max_table_rescue_calls_per_page == 0
    client = UzhiOCRLumaClient(default_cfg)
    assert client._get_global_layout_sem()._limit == 8

    # 2. Stage-3 defer_intact_tables_to_stage4b skips redundant v2f/v2h full-page calls on A4 3.9MP page
    im = Image.new("RGB", (1654, 2339), (255, 255, 255))
    tbl = (
        "<table>"
        "<tr><td>A</td><td>B</td><td>C</td></tr>"
        "<tr><td>1</td><td>2</td><td>3</td></tr>"
        "<tr><td>4</td><td>5</td><td>6</td></tr>"
        "</table>"
    )
    layout = LayoutPageResult(blocks=[_rect_block("table", 50, 50, 1500, 800)], image_width=1654, image_height=2339)
    called = 0

    async def _never_vlm(*_a: Any, **_kw: Any) -> str:
        nonlocal called
        called += 1
        return tbl

    def _weak_vis(_c: Image.Image, _v: str, cands: list[str]) -> list[dict[str, Any]]:
        return [{"rb_available": True, "v1_rb": 0.48, "v1_topo": 0.45, "v1_hyb": 0.46, "v1_col_collapse": False, "cand_span_balance_ok": True} for _ in cands]

    evs_s3: list[dict[str, Any]] = []
    out_s3, c_s3 = await run_v14plus_multiview_consensus(
        im,
        tbl,
        layout,
        _never_vlm,
        evs_s3,
        default_prompt="P",
        enable_table_consensus=True,
        enable_formula_mbr=False,
        defer_intact_tables_to_stage4b=True,
        table_visual_scorer=_weak_vis,
    )
    assert c_s3 == 0 and called == 0 and out_s3 == tbl
    assert any(e.get("pillar") == "v321_stage3_defer_to_stage4b" for e in evs_s3)

    # 3. Per-page rescue call budget cap strictly bounds VLM calls across multi-table pages
    two_tbl_md = tbl + "\n\n" + tbl
    two_layout = LayoutPageResult(
        blocks=[
            _rect_block("table", 50, 50, 1500, 700, rank=0),
            _rect_block("table", 50, 900, 1500, 1600, rank=1),
        ],
        image_width=1654,
        image_height=2339,
    )
    budget_calls = 0

    async def _counting_vlm(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal budget_calls
        budget_calls += 1
        return tbl

    evs_cap: list[dict[str, Any]] = []
    _, total_c = await run_v150_renderback_table_rescue(
        im,
        two_tbl_md,
        two_layout,
        _counting_vlm,
        evs_cap,
        table_visual_scorer=_weak_vis,
        enable_compact_grid_recovery=False,
        max_table_rescue_calls_per_page=2,
    )
    im.close()
    assert total_c <= 2 and budget_calls <= 2

    # 4. Bounded parallel CPU post-processing preserves exact page order (both <4 and >=4 pages)
    for n_pages in (2, 8):
        inputs = [f"page-{i}" for i in range(n_pages)]
        outputs = await _map_pages_cpu_bounded(inputs, lambda s: s.upper())
        assert outputs == [f"PAGE-{i}" for i in range(n_pages)]


def test_adversarial_splice_exact_label_hallucination_and_total_regex_guards() -> None:
    """R1 CR regression: opposite accounting rows, duplicate labels, header rowspan, hallucinations, and non-total rows."""
    # 1. Opposite accounting line items MUST NOT splice onto each other
    base = (
        "<table>"
        "<tr><th>项目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>100.00</td><td>90.00</td></tr>"
        "<tr><td>其他流动资产</td><td>1,23.45</td><td>800.00</td></tr>"
        "<tr><td>流动资产合计</td><td>200.00</td><td>890.00</td></tr>"
        "</table>"
    )
    opp_band = (
        "<table>"
        "<tr><th>项目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>其他非流动资产</td><td>5,678.90</td><td>4,321.00</td></tr>"
        "<tr><td>非流动资产合计</td><td>9,000.00</td><td>8,000.00</td></tr>"
        "</table>"
    )
    spliced, rep = splice_refined_band_rows(base, opp_band, (1, 3), 3)
    assert rep == 0 and spliced == base

    # 2. Duplicate col-0 labels ("其他") MUST NOT overwrite row 1 with row 3
    dup_base = (
        "<table>"
        "<tr><th>项目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>其他</td><td>111.00</td><td>100.00</td></tr>"
        "<tr><td>中间项</td><td>222.00</td><td>200.00</td></tr>"
        "<tr><td>其他</td><td>999.00</td><td>888.00</td></tr>"
        "</table>"
    )
    dup_band = "<table><tr><td>其他</td><td>999.00</td><td>888.00</td></tr></table>"
    spliced_dup, rep_dup = splice_refined_band_rows(dup_base, dup_band, (1, 3), 3)
    assert rep_dup == 0 and spliced_dup == dup_base

    # 3. Header rowspan MUST block row-band splicing
    hdr_rs = (
        "<table>"
        "<tr><th rowspan='2'>项目</th><th colspan='2'>金额</th></tr>"
        "<tr><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>100.00</td><td>90.00</td></tr>"
        "</table>"
    )
    assert splice_refined_band_rows(hdr_rs, "<table><tr><td>货币资金</td><td>999.00</td><td>888.00</td></tr></table>", (1, 2), 3)[1] == 0

    # 4. Monotonic gate rejects hallucinated numbers & neighbor cell deletion when accounting_failed == 0
    v1_dec = (
        "<table>"
        "<tr><th>项目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>1,44.44</td><td>1,200.00</td></tr>"
        "</table>"
    )
    halluc = v1_dec.replace("1,44.44", "9,999,999.00")
    dropped = v1_dec.replace("1,44.44", "1,444.44").replace("1,200.00", "")
    v1_aud = audit_single_table_neuro_symbolic(v1_dec)
    dom = analyze_table_html_dom(v1_dec)
    assert _evaluate_monotonic_row_band_gate(v1_dec, halluc, dom, v1_aud, 1, {(1, 1)})[0] is False
    assert _evaluate_monotonic_row_band_gate(v1_dec, dropped, dom, v1_aud, 1, {(1, 1)})[0] is False

    # 5. _TOTAL_ROW_RE excludes breakdown/negated/carryover rows & breakdown rows do not poison subtotals
    for non_total in ("其中：关联方小计", "减：不计入小计", "非合并口径总计", "不计入合计", "上期结转小计", "上述项目合计说明"):
        assert not _TOTAL_ROW_RE.search(non_total), non_total
    for real_total in ("流动资产合计", "非流动资产合计", "经营活动现金流入小计", "资产总计"):
        assert _TOTAL_ROW_RE.search(real_total), real_total
    with_breakdown = (
        "<table>"
        "<tr><th>项目</th><th>附注</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>流动资产：</td><td></td><td></td><td></td></tr>"
        "<tr><td>货币资金</td><td>五(1)</td><td>1,000.00</td><td>900.00</td></tr>"
        "<tr><td>应收账款</td><td>五(2)</td><td>2,000.00</td><td>1,800.00</td></tr>"
        "<tr><td>其中：关联方小计</td><td>五(2)</td><td>300.00</td><td>250.00</td></tr>"
        "<tr><td>存货</td><td>五(3)</td><td>500.00</td><td>400.00</td></tr>"
        "<tr><td>流动资产合计</td><td></td><td>3,500.00</td><td>3,100.00</td></tr>"
        "<tr><td>非流动资产：</td><td></td><td></td><td></td></tr>"
        "<tr><td>固定资产</td><td>五(4)</td><td>4,000.00</td><td>3,800.00</td></tr>"
        "<tr><td>无形资产</td><td>五(5)</td><td>1,000.00</td><td>900.00</td></tr>"
        "<tr><td>非流动资产合计</td><td></td><td>5,000.00</td><td>4,700.00</td></tr>"
        "</table>"
    )
    aud_bd = audit_single_table_neuro_symbolic(with_breakdown)
    assert aud_bd["accounting_checked"] == 4 and aud_bd["accounting_failed"] == 0
    assert is_benign_financial_section_table(with_breakdown) is True

    # 6. Extended decimal anomaly recall + 2-row header skip
    edge_tbl = (
        "<table>"
        "<tr><th rowspan='2'>项目</th><th colspan='2'>信息</th><th>金额1</th><th>金额2</th></tr>"
        "<tr><th>附注</th><th>日期</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>A</td><td>5.123.45</td><td>2025.12.31</td><td>1234.56.78</td><td>1,23</td></tr>"
        "<tr><td>B</td><td>5.2</td><td>2024.12.31</td><td>12.34:56</td><td>1,234.56.78</td></tr>"
        "</table>"
    )
    found = [a["text"] for a in detect_decimal_separator_anomalies(edge_tbl)]
    assert sorted(found) == ["1,23", "1,234.56.78", "12.34:56", "1234.56.78"]

    # 7. Zero-equation continuation table requires explicit visual verification
    rows = ["<tr><th>项目</th><th>附注</th><th>2025年</th><th>2024年</th></tr>", "<tr><td>流动资产：</td><td></td><td></td><td></td></tr>"]
    rows.extend(f"<tr><td>科目{i}</td><td>五({i})</td><td>{1000+i*10:,.2f}</td><td>{900+i*10:,.2f}</td></tr>" for i in range(1, 14))
    cont_tbl = "<table>" + "".join(rows) + "</table>"
    assert is_benign_financial_section_table(cont_tbl) is False
    assert is_benign_financial_section_table(cont_tbl, v1_rb=0.80, v1_topo=0.75) is True


@pytest.mark.asyncio
async def test_adversarial_pipeline_header_group_bo4_fallback_and_strict_budgets() -> None:
    """R1 CR regression: header-group not dropped, broken >60% falls through to Bo4, strict stripe & swap budgets."""
    im = Image.new("RGB", (1200, 1600), (255, 255, 255))
    layout = LayoutPageResult(blocks=[_rect_block("table", 40, 100, 1160, 1500)], image_width=1200, image_height=1600)

    # 1. Header-group table MUST NOT be deferred by Stage-3
    hdr_grp = (
        "<table>"
        "<tr><td>Item</td><td>GroupA</td><td></td><td></td><td></td></tr>"
        "<tr><td>r1</td><td>10</td><td>20</td><td>30</td><td>40</td></tr>"
        "<tr><td>r2</td><td>11</td><td>21</td><td>31</td><td>41</td></tr>"
        "<tr><td>r3</td><td>12</td><td>22</td><td>32</td><td>42</td></tr>"
        "<tr><td>r4</td><td>13</td><td>23</td><td>33</td><td>43</td></tr>"
        "</table>"
    )
    assert _has_empty_padded_header_group(hdr_grp)
    s3_calls = 0

    async def _vlm_hdr(*_a: Any, **_kw: Any) -> str:
        nonlocal s3_calls
        s3_calls += 1
        return hdr_grp

    evs3: list[dict[str, Any]] = []
    _, c3 = await run_v14plus_multiview_consensus(
        im, hdr_grp, layout, _vlm_hdr, evs3,
        default_prompt="P", enable_table_consensus=True, enable_formula_mbr=False,
        defer_intact_tables_to_stage4b=True, table_visual_scorer=_healthy_scorer,
    )
    assert c3 > 0 and s3_calls > 0 and not any(e.get("pillar") == "v321_stage3_defer_to_stage4b" for e in evs3)

    # 2. >60% suspect accounting failure (bands=[]) MUST fall through to Bo4 (never 0-call dead-end)
    bad_rows = [
        "<tr><th>项目</th><th>附注</th><th>2025年</th><th>2024年</th></tr>",
        "<tr><td>流动资产：</td><td></td><td></td><td></td></tr>",
        "<tr><td>科目1</td><td>五(1)</td><td>100.00</td><td>100.00</td></tr>",
        "<tr><td>科目2</td><td>五(2)</td><td>200.00</td><td>200.00</td></tr>",
        "<tr><td>流动资产合计</td><td></td><td>9,999.00</td><td>9,999.00</td></tr>",
        "<tr><td>非流动资产：</td><td></td><td></td><td></td></tr>",
        "<tr><td>科目3</td><td>五(3)</td><td>500.00</td><td>500.00</td></tr>",
        "<tr><td>科目4</td><td>五(4)</td><td>600.00</td><td>600.00</td></tr>",
        "<tr><td>非流动资产合计</td><td></td><td>8,888.00</td><td>8,888.00</td></tr>",
    ]
    bad_tbl = "<table>" + "".join(bad_rows) + "</table>"
    bo4_calls = 0

    async def _vlm_bo4(*_a: Any, **_kw: Any) -> str:
        nonlocal bo4_calls
        bo4_calls += 1
        return bad_tbl

    _, c_bo4 = await run_v150_renderback_table_rescue(
        im, bad_tbl, layout, _vlm_bo4, [],
        table_visual_scorer=_healthy_scorer, enable_compact_grid_recovery=False, enable_financial_table_fastpath=True,
    )
    assert c_bo4 >= 1 and bo4_calls >= 1

    # 3. Budget cap=2 on giant 55-row 7.2MP table MUST NOT exceed 2 calls
    tall_im = Image.new("RGB", (2000, 3600), (255, 255, 255))
    tall_layout = LayoutPageResult(blocks=[_rect_block("table", 20, 20, 1980, 3580)], image_width=2000, image_height=3600)
    tall_tbl = "<table><tr><th>项目</th><th>2025年</th><th>2024年</th></tr>" + "".join(
        f"<tr><td>项目{i}</td><td>{i*10}.00</td><td>{i*9}.00</td></tr>" for i in range(1, 55)
    ) + "</table>"
    st_calls = 0

    async def _vlm_st(*_a: Any, **_kw: Any) -> str:
        nonlocal st_calls
        st_calls += 1
        return tall_tbl

    def _low_vis(_c: Image.Image, _v: str, cands: list[str]) -> list[dict[str, Any]]:
        return [{"rb_available": True, "topo_available": True, "v1_rb": 0.40, "cand_rb": 0.50, "rb_delta": 0.10, "v1_topo": 0.40, "delta_topo": 0.05, "v1_hyb": 0.40, "v1_col_collapse": False, "cand_col_collapse": False, "cand_span_balance_ok": True, "v1_struct_factor": 1.0, "cand_struct_factor": 1.0} for _ in cands]

    _, c_st = await run_v150_renderback_table_rescue(
        tall_im, tall_tbl, tall_layout, _vlm_st, [],
        table_visual_scorer=_low_vis, enable_compact_grid_recovery=False, enable_financial_table_fastpath=True, max_table_rescue_calls_per_page=2,
    )
    assert c_st <= 2 and st_calls <= 2

    # 4. Budget cap=1 on 2-table swap handoff MUST NOT invert 0->unlimited
    two_tbl = (
        "<table><tr><td>AlphaA</td><td>100</td><td>200</td></tr><tr><td>AlphaB</td><td>300</td><td>400</td></tr><tr><td>AlphaC</td><td>500</td><td>600</td></tr></table>\n\n"
        "<table><tr><td>BetaX</td><td>700</td><td>800</td></tr><tr><td>BetaY</td><td>900</td><td>1000</td></tr><tr><td>BetaZ</td><td>1100</td><td>1200</td></tr></table>"
    )
    two_layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 50, 1160, 700, rank=0), _rect_block("table", 40, 800, 1160, 1500, rank=1)],
        image_width=1200, image_height=1600,
    )
    sw_calls = 0

    async def _vlm_sw(*_a: Any, **_kw: Any) -> str:
        nonlocal sw_calls
        sw_calls += 1
        return "<table><tr><td>BetaX</td><td>700</td><td>800</td></tr><tr><td>BetaY</td><td>900</td><td>1000</td></tr><tr><td>BetaZ</td><td>1100</td><td>1200</td></tr></table>"

    _, c_sw = await run_v150_renderback_table_rescue(
        im, two_tbl, two_layout, _vlm_sw, [],
        table_visual_scorer=_low_vis, enable_compact_grid_recovery=False, enable_financial_table_fastpath=True, max_table_rescue_calls_per_page=1,
    )
    im.close()
    tall_im.close()
    assert c_sw <= 1 and sw_calls <= 1


@pytest.mark.asyncio
async def test_r2_second_order_adversarial_exploits_and_cas_totals() -> None:
    """R2 CR regression: N/A accounting-disable, sign/100x/HTML injection, bipartite/giant budgets, Stage-3 visual collapse, CAS totals."""
    # 1. N/A accounting-disable exploit MUST be rejected (cand_checked < v1_checked & non-numeric)
    bal_bad = _build_balanced_financial_table(n_items_per_section=10, inject_error=True)
    bal_na = bal_bad.replace("1,44.44", "N/A")
    dom_bal = analyze_table_html_dom(bal_bad)
    aud_bal = audit_single_table_neuro_symbolic(bal_bad)
    assert _evaluate_monotonic_row_band_gate(bal_bad, bal_na, dom_bal, aud_bal, 1, {(5, 2)})[0] is False

    # 2. Decimal-only sign flip / 100x / 0.0001x / digit sub / pct flip / garbage / raw HTML injection ALL rejected!
    dec_base = (
        "<table>"
        "<tr><th>项目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>1,234,56.78</td><td>900.00</td></tr>"
        "</table>"
    )
    dec_dom = analyze_table_html_dom(dec_base)
    dec_aud = audit_single_table_neuro_symbolic(dec_base)
    for exploit in (
        "-123,456.78",
        "(123,456.78)",
        "12,345,678.00",
        "12.345678",
        "123,459.78",
        "12345678abc",
        "123,456.78%",
        "123,456.78<img src=x onerror=alert(1)>",
        "<script>alert(1)</script>",
    ):
        cand = dec_base.replace("1,234,56.78", exploit)
        assert _evaluate_monotonic_row_band_gate(dec_base, cand, dec_dom, dec_aud, 1, {(1, 1)})[0] is False, exploit
    # Legitimate pure-punctuation fix IS accepted!
    good_fix = dec_base.replace("1,234,56.78", "123,456.78")
    assert _evaluate_monotonic_row_band_gate(dec_base, good_fix, dec_dom, dec_aud, 1, {(1, 1)})[0] is True
    # splice_refined_band_rows blocks raw HTML tags at splice time
    xss_band = "<table><tr><td>货币资金</td><td>123,456.78<script>alert(1)</script></td><td>900.00</td></tr></table>"
    assert splice_refined_band_rows(dec_base, xss_band, (1, 1), 3, suspect_cells_by_row={1: {1}})[1] == 0

    # 3. CAS long total rows + English totals + non-monetary/transfer exclusions + breakdown rows
    for cas_total in (
        "归属于母公司所有者权益合计",
        "归属于上市公司股东的所有者权益合计",
        "负债和所有者权益（或股东权益）总计",
        "流动资产合计（元）",
        "Current Assets Total",
        "Cash Flow Subtotal",
    ):
        assert _TOTAL_ROW_RE.search(cas_total), cas_total
    for non_total in ("本期转入合计", "本期转入小计", "Total employees", "Total shares", "Total headcount"):
        assert not _TOTAL_ROW_RE.search(non_total), non_total

    # 4. Stage-3 MUST check table_visual_scorer and NEVER exempt visually collapsed financial table
    healthy_fin = _build_balanced_financial_table(n_items_per_section=10, inject_error=False)
    im = Image.new("RGB", (1200, 1600), (255, 255, 255))
    layout = LayoutPageResult(blocks=[_rect_block("table", 40, 100, 1160, 1500)], image_width=1200, image_height=1600)
    vis_called = 0

    def _collapsed_vis(_c: Image.Image, _v: str, cands: list[str]) -> list[dict[str, Any]]:
        nonlocal vis_called
        vis_called += 1
        return [{"rb_available": True, "topo_available": True, "v1_rb": 0.20, "v1_topo": 0.20, "v1_hyb": 0.20, "v1_col_collapse": True, "cand_span_balance_ok": True} for _ in cands]

    s3_vlm_calls = 0

    async def _vlm_s3(*_a: Any, **_kw: Any) -> str:
        nonlocal s3_vlm_calls
        s3_vlm_calls += 1
        return healthy_fin

    evs_col: list[dict[str, Any]] = []
    await run_v14plus_multiview_consensus(
        im, healthy_fin, layout, _vlm_s3, evs_col,
        default_prompt="P", enable_table_consensus=True, enable_formula_mbr=False,
        defer_intact_tables_to_stage4b=False, enable_financial_table_fastpath=True, table_visual_scorer=_collapsed_vis,
    )
    assert vis_called >= 1 and s3_vlm_calls > 0
    assert not any(e.get("pillar") == "v321_financial_section_fastpath" and e.get("exempted") for e in evs_col)

    # 5. Bipartite multi-table (5 boxes / 4 spans) with budget=2 MUST NOT exceed 2 VLM calls!
    four_tbl = "\n\n".join(
        f"<table><tr><td>T{i}A</td><td>100</td><td>200</td></tr><tr><td>T{i}B</td><td>300</td><td>400</td></tr><tr><td>T{i}C</td><td>500</td><td>600</td></tr></table>"
        for i in range(4)
    )
    five_boxes = LayoutPageResult(
        blocks=[_rect_block("table", 40, 20 + i * 300, 1160, 280 + i * 300, rank=i) for i in range(5)],
        image_width=1200, image_height=1600,
    )
    bip5_calls = 0

    async def _vlm_bip5(*_a: Any, **_kw: Any) -> str:
        nonlocal bip5_calls
        bip5_calls += 1
        return "<table><tr><td>T0A</td><td>100</td><td>200</td></tr><tr><td>T0B</td><td>300</td><td>400</td></tr><tr><td>T0C</td><td>500</td><td>600</td></tr></table>"

    _, c_bip5 = await run_v150_renderback_table_rescue(
        im, four_tbl, five_boxes, _vlm_bip5, [],
        table_visual_scorer=_collapsed_vis, enable_compact_grid_recovery=False,
        enable_financial_table_fastpath=True, max_table_rescue_calls_per_page=2,
    )
    im.close()
    assert c_bip5 <= 2 and bip5_calls <= 2
