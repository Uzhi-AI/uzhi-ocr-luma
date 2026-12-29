from __future__ import annotations

import asyncio
from types import SimpleNamespace
from PIL import Image

from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    dedup_near_exact_duplicate_tables,
    detect_broadsheet_silent_table_omission,
    detect_shadow_table_hallucination_loop,
)
from uzhi_ocr_luma.pp_doclayout_v4 import DeformPrediction, LayoutPageResult, PPDocLayoutV4Block


def _make_table(rows: int, cols: int, prefix: str = "item") -> str:
    trs = []
    for r in range(rows):
        tds = "".join(f"<td>{prefix}{r}c{c}v{r * 10 + c}</td>" for c in range(cols))
        trs.append(f"<tr>{tds}</tr>")
    return "<table border=1>" + "".join(trs) + "</table>"


def _make_right_slice_table(rows: int, full_cols: int, start_col: int, prefix: str = "item") -> str:
    trs = []
    for r in range(rows):
        tds = "".join(f"<td>{prefix}{r}c{c}v{r * 10 + c}</td>" for c in range(start_col, full_cols))
        trs.append(f"<tr>{tds}</tr>")
    return "<table border=1>" + "".join(trs) + "</table>"


def test_y1a_missed_max_pp_tables_raised() -> None:
    cfg = AdaptiveHybridConfig()
    assert cfg.missed_max_pp_tables == 16


def test_y1b_detect_broadsheet_silent_table_omission() -> None:
    good_tables = "\n\n".join(_make_table(5, 4, f"t{i}") for i in range(8))
    stub = "<table border=1><tr><td>STOCK</td><td>CLOSE</td><td>CHG</td></tr></table>"
    bad_md = good_tables + "\n\n" + stub

    # Triggers on ultra-dense broadsheet (>=50 blocks, >=8 tables) with 1-row stub & deficit
    hit, why = detect_broadsheet_silent_table_omission(bad_md, n_layout_blocks=63, n_pp_tbl_65=10)
    assert hit is True
    assert why == "stub_1row_table_with_deficit"

    # Deficit without 1-row stub (e.g. #24 Chicago_019_Scan 9<10) also triggers
    deficit_md = "\n\n".join(_make_table(5, 4, f"t{i}") for i in range(9))
    hit2, why2 = detect_broadsheet_silent_table_omission(deficit_md, n_layout_blocks=63, n_pp_tbl_65=10)
    assert hit2 is True
    assert why2 == "broadsheet_table_deficit"

    # Zero FP when pred_tables >= n_pp_tbl_65 (even with a 1-row table like Dow ticker!)
    healthy_20 = "\n\n".join(_make_table(4, 3, f"h{i}") for i in range(19)) + "\n\n" + stub
    hit3, _ = detect_broadsheet_silent_table_omission(healthy_20, n_layout_blocks=63, n_pp_tbl_65=10)
    assert hit3 is False

    # Zero FP on non-broadsheet (<50 blocks)
    hit4, _ = detect_broadsheet_silent_table_omission(bad_md, n_layout_blocks=35, n_pp_tbl_65=10)
    assert hit4 is False


def test_y2a_detect_shadow_table_hallucination_loop() -> None:
    t_full = _make_table(20, 6, "gdp")
    t_slice = _make_right_slice_table(20, 6, 3, "gdp")  # 3 cols vs 6 cols, same 20 rows
    t_mkt = _make_table(16, 4, "mkt")
    t_mkt_sub = _make_right_slice_table(16, 4, 1, "mkt")  # 3 cols subset of t_mkt
    t_cmd = _make_table(14, 5, "cmd")

    bad_md = "\n\n".join([t_full, t_slice, t_mkt, t_mkt_sub, t_cmd])
    n_sh, shadows = detect_shadow_table_hallucination_loop(bad_md)
    assert n_sh == 2
    assert len(shadows) == 2

    clean_md = "\n\n".join([t_full, t_mkt, t_cmd])
    n_clean, _ = detect_shadow_table_hallucination_loop(clean_md)
    assert n_clean == 0


def test_y2b_p3f_subset_shadow_dedup_respects_min_pp_tables() -> None:
    t_full = _make_table(16, 4, "stock")
    t_sub = _make_right_slice_table(16, 4, 1, "stock")  # 100% token subset, same 16 rows
    t_other = _make_table(16, 4, "other")
    md = "\n\n".join(["Header", t_full, t_other, t_sub, "Footer"])

    # When total tables (3) > min_pp_tables (2), drops the strict subset shadow
    cleaned, dropped = dedup_near_exact_duplicate_tables(md, min_pp_tables=2)
    assert dropped == 1
    assert cleaned.count("<table") == 2
    assert "Header" in cleaned and "Footer" in cleaned

    # When total tables (3) <= min_pp_tables (3), preserves all tables
    kept, dropped0 = dedup_near_exact_duplicate_tables(md, min_pp_tables=3)
    assert dropped0 == 0
    assert kept == md


def test_y2a_p1_shadow_retry_async_downscales_and_recovers() -> None:
    t_full = _make_table(20, 6, "gdp")
    t_slice = _make_right_slice_table(20, 6, 3, "gdp")
    t_mkt = _make_table(16, 4, "mkt")
    t_mkt_sub = _make_right_slice_table(16, 4, 1, "mkt")
    t_cmd = _make_table(14, 5, "cmd")
    bad_md = "\n\n".join(["Economic data", t_full, t_slice, t_mkt, t_mkt_sub, t_cmd])
    clean_md = "\n\n".join(["Economic data", t_full, "Markets", t_mkt, "Commodities", t_cmd])

    seen_sizes: list[tuple[int, int]] = []

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int, _events: list, **kwargs) -> tuple[str, str]:
        seen_sizes.append(img.size)
        return clean_md, "stop"

    cfg = AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", max_input_pixels=2_000_000)
    proc = AdaptiveHybrid1p5Engine(vlm_fn=lambda *a, **kw: None, config=cfg)
    proc._invoke_vlm_safe_with_reason = fake_vlm  # type: ignore[method-assign]

    blks = [
        PPDocLayoutV4Block(
            label="table",
            category="table",
            confidence=0.95,
            polygon=((10, 10 + i * 100), (900, 10 + i * 100), (900, 90 + i * 100), (10, 90 + i * 100)),
            reading_order_rank=i,
        )
        for i in range(3)
    ]
    layout = LayoutPageResult(
        blocks=blks,
        deform=DeformPrediction(),
        image_width=2160,
        image_height=3840,
    )
    img = Image.new("RGB", (2160, 3840), (255, 255, 255))
    events: list[dict] = []
    out_md, calls = asyncio.run(proc._run_p1_loop(img, bad_md, layout, events))
    assert calls == 1
    assert out_md == clean_md
    assert seen_sizes and seen_sizes[0][0] * seen_sizes[0][1] < 2_000_000
    assert any(e.get("pillar") == "p1_shadow_table_loop_retry" and e.get("accepted") is True for e in events)


def test_y1b_broadsheet_omission_async_monotonic_gate() -> None:
    good_tables = "\n\n".join(_make_table(4, 3, f"orig{i}") for i in range(8))
    stub = "<table border=1><tr><td>STOCK</td><td>CLOSE</td><td>CHG</td></tr></table>"
    bad_md = good_tables + "\n\n" + stub

    blks = []
    for i in range(52):
        col = i % 4
        row = i // 4
        x1, y1 = 20 + col * 400, 20 + row * 160
        x2, y2 = x1 + 360, y1 + 140
        cat = "table" if i < 10 else "text"
        blks.append(
            PPDocLayoutV4Block(
                label=cat,
                category=cat,
                confidence=0.90,
                polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
                reading_order_rank=i,
            )
        )
    layout = LayoutPageResult(blocks=blks, deform=DeformPrediction(), image_width=1684, image_height=2382)
    img = Image.new("RGB", (1684, 2382), (255, 255, 255))
    cfg = AdaptiveHybridConfig(layout_backend="uzhi_layout_v1")

    # 1. Accept when cluster recovery returns strictly richer output with >=12 tables
    proc_ok = AdaptiveHybrid1p5Engine(vlm_fn=lambda *a, **kw: None, config=cfg)
    call_idx = 0

    async def fake_cluster_ok(_img: Image.Image, _p: str, _mt: int, _ev: list, **kw) -> str:
        nonlocal call_idx
        call_idx += 1
        return "\n\n".join(_make_table(5, 4, f"cl{call_idx}t{k}") for k in range(3))

    proc_ok._invoke_vlm_safe = fake_cluster_ok  # type: ignore[method-assign]
    ev_ok: list[dict] = []
    out_ok, n_ok = asyncio.run(proc_ok._run_p1_loop(img, bad_md, layout, ev_ok))
    assert n_ok >= 2
    assert out_ok.count("<table") >= 12
    assert any(e.get("pillar") == "p1_broadsheet_silent_omission_clusters" and e.get("accepted") is True for e in ev_ok)

    # 2. Revert safely to original bad_md (no blind retry!) when cluster output is poorer
    proc_rej = AdaptiveHybrid1p5Engine(vlm_fn=lambda *a, **kw: None, config=cfg)

    async def fake_cluster_poor(_img: Image.Image, _p: str, _mt: int, _ev: list, **kw) -> str:
        return "Short paragraph only."

    proc_rej._invoke_vlm_safe = fake_cluster_poor  # type: ignore[method-assign]
    ev_rej: list[dict] = []
    out_rej, _ = asyncio.run(proc_rej._run_p1_loop(img, bad_md, layout, ev_rej))
    assert out_rej == bad_md
    assert any(e.get("pillar") == "p1_broadsheet_silent_omission_clusters" and e.get("accepted") is False for e in ev_rej)
