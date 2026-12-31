"""Unit & regression tests for v3.2.4 broadsheet D2RO cluster/strip truncation recovery fix."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from uzhi_ocr_luma import __version__
from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    _ACTIVE_PAGE_BUDGET,
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    _PageBudget,
    build_d2ro_reading_clusters,
    has_unclosed_table_html,
)
from uzhi_ocr_luma.client import _VLMText
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block

_EN_RUNAWAY_TAIL = " ".join(
    [
        "Abacus", "Ballast", "Cathedral", "Dolphin", "Eclipse", "Falcon", "Granite", "Harbor",
        "Ivory", "Jasmine", "Keystone", "Lantern", "Monsoon", "Nebula", "Orchard", "Pinnacle",
        "Quartz", "Riviera", "Sapphire", "Tempest", "Umbrella", "Vanguard", "Whisper", "Xylophone",
        "Yonder", "Zephyr", "Albatross", "Bramble", "Citadel", "Driftwood", "Emerald", "Fjord",
        "Galleon", "Horizon", "Indigo", "Juniper", "Kestrel", "Labyrinth", "Meridian", "Nautilus",
        "Obsidian", "Paragon", "Quiver", "Redwood", "Solstice", "Talisman", "Upland", "Verdant",
        "Wildfire", "Xenolith", "Yarrow", "Zenith", "Anchor", "Beacon", "Compass", "Dahlia",
    ]
    * 4
)


def _build_two_column_broadsheet_layout() -> LayoutPageResult:
    """Build 8 reading blocks across 2 columns that deterministically form exactly 2 D2RO clusters."""
    blocks: list[PPDocLayoutV4Block] = []
    for col_idx, (x0, x1) in enumerate(((40.0, 440.0), (540.0, 940.0))):
        for i in range(4):
            y0, y1 = 60.0 + i * 120.0, 150.0 + i * 120.0
            blocks.append(
                PPDocLayoutV4Block(
                    category="table" if i == 0 else "text",
                    label="table" if i == 0 else "text",
                    confidence=0.95,
                    polygon=((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
                    reading_order_rank=col_idx * 4 + i,
                )
            )
    layout = LayoutPageResult(blocks=blocks, image_width=1000, image_height=1400)
    assert len(build_d2ro_reading_clusters(layout.blocks, 1000, 1400)) == 2
    return layout


def _make_dense_stock_table(start_idx: int, n_rows: int, *, unclosed: bool = False) -> str:
    rows = ["<tr><td>STOCK</td><td>LAST</td><td>CHG</td></tr>"]
    for i in range(start_idx, start_idx + n_rows):
        rows.append(
            f"<tr><td>Corp{i:03d} Holdings</td><td>{100.0 + i * 0.37:.2f}</td><td>+{0.11 + (i % 9) * 0.13:.2f}</td></tr>"
        )
    if unclosed:
        return "<table border=1>" + "".join(rows) + "<tr><td>Apitgroup Inc</td><td>153."
    return "<table border=1>" + "".join(rows) + "</table>"


def _make_landscape_broadsheet_image() -> Image.Image:
    """Synthesize a >=8MP landscape broadsheet with 4 crisp vertical text columns separated by white gutters."""
    img = Image.new("RGB", (3400, 2400), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for col_x in (120, 960, 1800, 2640):
        for y in range(180, 2220, 48):
            draw.rectangle((col_x, y, col_x + 620, y + 18), fill=(20, 20, 20))
    return img


def test_v324_version_ssot_and_cluster_max_tokens_default() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), flags=re.M)
    assert m is not None
    assert m.group(1) == __version__ == "3.2.5"
    assert AdaptiveHybridConfig().cluster_max_tokens == 6144


@pytest.mark.asyncio
async def test_p1_loop_d2ro_clusters_escalates_and_recovers_clean_dense_length_cut() -> None:
    """Clean dense broadsheet cluster hitting finish_reason='length' must escalate & recover, not abort."""
    img = Image.new("RGB", (1000, 1400), (255, 255, 255))
    layout = _build_two_column_broadsheet_layout()
    stage1_trunc = _make_dense_stock_table(0, 12, unclosed=True)

    # Case A: Cluster 0 hits finish_reason="length" at cluster_max_tokens=6144 -> escalates to 8192 -> succeeds!
    seen_max_tokens: list[int] = []

    async def _vlm_escalate_ok(_im: Image.Image, _prompt: str, max_tokens: int) -> _VLMText:
        seen_max_tokens.append(max_tokens)
        if len(seen_max_tokens) == 1:
            return _VLMText(_make_dense_stock_table(0, 20, unclosed=True), finish_reason="length")
        if len(seen_max_tokens) == 2:
            assert max_tokens == 8192
            return _VLMText(_make_dense_stock_table(0, 28, unclosed=False), finish_reason="stop")
        return _VLMText(
            "MARKET ROUNDUP\n\n" + _make_dense_stock_table(100, 18, unclosed=False), finish_reason="stop"
        )

    eng_a = AdaptiveHybrid1p5Engine(
        _vlm_escalate_ok,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_a: list[dict[str, object]] = []
    out_a, calls_a = await eng_a._run_p1_loop(img, stage1_trunc, layout, events_a, finish_reason="length")
    assert calls_a == 3
    assert seen_max_tokens == [6144, 8192, 6144]
    assert any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_a)
    assert "Corp027 Holdings" in out_a and "Corp117 Holdings" in out_a
    assert not has_unclosed_table_html(out_a)

    # Case B: Even if escalation STILL hits finish_reason="length" (non-looping giant table), repair & accept
    # because assembled multi-cluster output strictly exceeds Stage-1 by >= 1.15x!
    call_b = 0

    async def _vlm_still_length(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        nonlocal call_b
        call_b += 1
        if call_b == 1:
            return _VLMText(_make_dense_stock_table(0, 20, unclosed=True), finish_reason="length")
        if call_b == 2:
            return _VLMText(_make_dense_stock_table(0, 25, unclosed=True), finish_reason="length")
        return _VLMText("SECTION TWO\n\n" + _make_dense_stock_table(200, 18, unclosed=False), finish_reason="stop")

    eng_b = AdaptiveHybrid1p5Engine(
        _vlm_still_length,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_b: list[dict[str, object]] = []
    out_b, _ = await eng_b._run_p1_loop(img, stage1_trunc, layout, events_b, finish_reason="length")
    assert any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_b)
    assert "Corp024 Holdings" in out_b and "Corp217 Holdings" in out_b
    assert not has_unclosed_table_html(out_b)

    # Case C: Monotonic completeness floor REJECTS a still-length-truncated assembly shorter than 1.15x Stage-1!
    async def _vlm_short_length(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        return _VLMText("<table><tr><td>Tiny</td><td>1</td>", finish_reason="length")

    eng_c = AdaptiveHybrid1p5Engine(
        _vlm_short_length,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            cluster_max_tokens=8192,
            max_tokens=8192,
            enable_p1_universal_retry=False,
        ),
    )
    events_c: list[dict[str, object]] = []
    out_c, _ = await eng_c._run_p1_loop(img, stage1_trunc, layout, events_c, finish_reason="length")
    assert not any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_c)
    assert "Corp011 Holdings" in out_c

    # Case D: Still-length-truncated assembly with unclosed display formula $$ is rejected!
    async def _vlm_unclosed_formula(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        return _VLMText(_make_dense_stock_table(0, 22, unclosed=False) + "\n\n$$E = mc^2 + ", finish_reason="length")

    eng_d = AdaptiveHybrid1p5Engine(
        _vlm_unclosed_formula,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            cluster_max_tokens=8192,
            max_tokens=8192,
            enable_p1_universal_retry=False,
        ),
    )
    events_d: list[dict[str, object]] = []
    await eng_d._run_p1_loop(img, stage1_trunc, layout, events_d, finish_reason="length")
    assert not any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_d)
    img.close()


@pytest.mark.asyncio
async def test_p1_loop_d2ro_clusters_loop_baseline_max_tokens_clamp_and_escalation_edges() -> None:
    """Verify loop-trimmed trunc_floor baseline, max_tokens=4096 clamping, and escalation edge cases."""
    img = Image.new("RGB", (1000, 1400), (255, 255, 255))
    layout = _build_two_column_broadsheet_layout()

    # 1. Stage-1 is a giant repetition loop (is_loop=True, ~12k raw chars vs ~1.4k clean prefix):
    #    trunc_floor MUST compare against the loop-trimmed clean prefix, NOT the raw 12k loop garbage!
    clean_prefix = _make_dense_stock_table(0, 10, unclosed=False) + "\n\n"
    loop_garbage = "\n".join(["Repeated financial ticker line alpha beta gamma 99.99"] * 220)
    giant_loop_stage1 = clean_prefix + loop_garbage
    call_lp = 0

    async def _vlm_after_loop(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        nonlocal call_lp
        call_lp += 1
        if call_lp == 1:
            return _VLMText(_make_dense_stock_table(0, 22, unclosed=True), finish_reason="length")
        return _VLMText(_make_dense_stock_table(50, 18, unclosed=False), finish_reason="stop")

    eng_lp = AdaptiveHybrid1p5Engine(
        _vlm_after_loop,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            cluster_max_tokens=8192,
            max_tokens=8192,
            enable_p1_universal_retry=False,
        ),
    )
    events_lp: list[dict[str, object]] = []
    out_lp, _ = await eng_lp._run_p1_loop(img, giant_loop_stage1, layout, events_lp, finish_reason="length")
    assert any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_lp)
    assert "Corp021 Holdings" in out_lp and "Corp067 Holdings" in out_lp

    # 2. Deployment with max_tokens=4096 MUST clamp cluster_max_tokens=6144 down to 4096 (no HTTP 400)!
    clamped_tokens: list[int] = []

    async def _vlm_clamped(_im: Image.Image, _prompt: str, max_tokens: int) -> _VLMText:
        clamped_tokens.append(max_tokens)
        return _VLMText(_make_dense_stock_table(len(clamped_tokens) * 30, 16, unclosed=False), finish_reason="stop")

    eng_cl = AdaptiveHybrid1p5Engine(
        _vlm_clamped,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            max_tokens=4096,
            enable_p1_universal_retry=False,
        ),
    )
    events_cl: list[dict[str, object]] = []
    stage1_short = _make_dense_stock_table(0, 8, unclosed=True)
    await eng_cl._run_p1_loop(img, stage1_short, layout, events_cl, finish_reason="length")
    assert clamped_tokens == [4096, 4096]
    assert any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_cl)

    # 3. Escalation returning slightly more concise clean finish_reason="stop" (>= 90% length) MUST be kept!
    call_concise = 0

    async def _vlm_concise_stop(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        nonlocal call_concise
        call_concise += 1
        if call_concise == 1:
            return _VLMText(_make_dense_stock_table(0, 20, unclosed=True) + (" " * 40), finish_reason="length")
        if call_concise == 2:
            # 19 complete rows: ~95% length of call #1, clean stop, closed table
            return _VLMText(_make_dense_stock_table(0, 19, unclosed=False), finish_reason="stop")
        return _VLMText(_make_dense_stock_table(100, 16, unclosed=False), finish_reason="stop")

    eng_cs = AdaptiveHybrid1p5Engine(
        _vlm_concise_stop,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_cs: list[dict[str, object]] = []
    out_cs, _ = await eng_cs._run_p1_loop(img, stage1_short, layout, events_cs, finish_reason="length")
    assert any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_cs)
    assert "Apitgroup Inc" not in out_cs  # Clean escalated stop replaced the truncated call #1!
    assert "Corp018 Holdings" in out_cs

    # 4. Escalation returning loop_abort MUST safely fall back to the clean initial length-cut raw output!
    call_fb = 0

    async def _vlm_esc_abort_fallback(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        nonlocal call_fb
        call_fb += 1
        if call_fb == 1:
            return _VLMText(_make_dense_stock_table(0, 20, unclosed=True), finish_reason="length")
        if call_fb == 2:
            return _VLMText("looping garbage...", finish_reason="loop_abort")
        return _VLMText(_make_dense_stock_table(100, 16, unclosed=False), finish_reason="stop")

    eng_fb = AdaptiveHybrid1p5Engine(
        _vlm_esc_abort_fallback,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_fb: list[dict[str, object]] = []
    out_fb, _ = await eng_fb._run_p1_loop(img, stage1_short, layout, events_fb, finish_reason="length")
    assert any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_fb)
    assert "Corp019 Holdings" in out_fb and "Corp115 Holdings" in out_fb

    # 5. Whitespace-only output with finish_reason="length" MUST hard-fail (no escalation)!
    ws_calls = 0

    async def _vlm_ws_len(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        nonlocal ws_calls
        ws_calls += 1
        return _VLMText("   \n\t  ", finish_reason="length")

    eng_ws = AdaptiveHybrid1p5Engine(
        _vlm_ws_len,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_ws: list[dict[str, object]] = []
    await eng_ws._run_p1_loop(img, stage1_short, layout, events_ws, finish_reason="length")
    assert not any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_ws)
    assert ws_calls == 2  # 1 failed cluster + 1 fallback retry, zero escalation
    img.close()


@pytest.mark.asyncio
async def test_p1_loop_d2ro_clusters_still_aborts_on_loop_abort_runaway_and_preserves_sibling_budget() -> None:
    """Verify loop_abort & runaway length cuts still hard-fail, and escalation respects call & wall-clock budgets."""
    img = Image.new("RGB", (1000, 1400), (255, 255, 255))
    layout = _build_two_column_broadsheet_layout()
    stage1_trunc = _make_dense_stock_table(0, 10, unclosed=True)

    # 1. finish_reason="loop_abort" MUST hard-fail immediately without escalating
    abort_calls = 0

    async def _vlm_abort(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        nonlocal abort_calls
        abort_calls += 1
        return _VLMText(_make_dense_stock_table(0, 20, unclosed=True), finish_reason="loop_abort")

    eng_abort = AdaptiveHybrid1p5Engine(
        _vlm_abort,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_abort: list[dict[str, object]] = []
    await eng_abort._run_p1_loop(img, stage1_trunc, layout, events_abort, finish_reason="length")
    assert not any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_abort)
    assert abort_calls == 2

    # 2. finish_reason="length" with semantic runaway MUST hard-fail without escalating
    runaway_calls = 0

    async def _vlm_runaway(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        nonlocal runaway_calls
        runaway_calls += 1
        return _VLMText("Header.\n\n" + _EN_RUNAWAY_TAIL, finish_reason="length")

    eng_runaway = AdaptiveHybrid1p5Engine(
        _vlm_runaway,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_rw: list[dict[str, object]] = []
    await eng_runaway._run_p1_loop(img, stage1_trunc, layout, events_rw, finish_reason="length")
    assert not any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_rw)
    assert runaway_calls == 2

    # 3. Tight call budget (max_calls=2 for 2 clusters): cluster 0 hitting length MUST skip escalation
    #    so cluster 1 still gets decoded within budget!
    budget_calls: list[int] = []

    async def _vlm_tight_budget(_im: Image.Image, _prompt: str, max_tokens: int) -> _VLMText:
        budget_calls.append(max_tokens)
        if len(budget_calls) == 1:
            return _VLMText(_make_dense_stock_table(0, 20, unclosed=True), finish_reason="length")
        return _VLMText("COLUMN 2\n\n" + _make_dense_stock_table(100, 15, unclosed=False), finish_reason="stop")

    eng_tb = AdaptiveHybrid1p5Engine(
        _vlm_tight_budget,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_tb: list[dict[str, object]] = []
    tight_budget = _PageBudget(deadline=time.perf_counter() + 60.0, max_calls=2)
    tok = _ACTIVE_PAGE_BUDGET.set(tight_budget)
    try:
        out_tb, n_tb = await eng_tb._run_p1_loop(img, stage1_trunc, layout, events_tb, finish_reason="length")
    finally:
        _ACTIVE_PAGE_BUDGET.reset(tok)
    assert n_tb == 2 and budget_calls == [6144, 6144]
    assert any(ev.get("pillar") == "p1_loop_d2ro_clusters" and ev.get("accepted") for ev in events_tb)
    assert "Corp019 Holdings" in out_tb and "Corp114 Holdings" in out_tb
    assert not has_unclosed_table_html(out_tb)

    # 4. Wall-clock exhausted budget during initial call: no spurious _escalate event and exact calls count!
    expired_budget = _PageBudget(deadline=time.perf_counter() + 60.0, max_calls=6)

    async def _vlm_expire_clock(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        expired_budget.deadline = time.perf_counter() - 1.0
        return _VLMText(_make_dense_stock_table(0, 20, unclosed=True), finish_reason="length")

    eng_wc = AdaptiveHybrid1p5Engine(
        _vlm_expire_clock,
        config=AdaptiveHybridConfig(
            layout_backend="pp_doclayout_v4",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events_wc: list[dict[str, object]] = []
    tok_wc = _ACTIVE_PAGE_BUDGET.set(expired_budget)
    try:
        _out_wc, n_wc = await eng_wc._run_p1_loop(img, stage1_trunc, layout, events_wc, finish_reason="length")
    finally:
        _ACTIVE_PAGE_BUDGET.reset(tok_wc)
    assert not any(str(ev.get("pillar", "")).endswith("_escalate") for ev in events_wc)
    assert expired_budget.total_calls == 1
    assert n_wc >= 1

    # Direct helper check under already-exhausted budget returns exact calls=0 (no overcount)
    zero_budget = _PageBudget(deadline=time.perf_counter() + 60.0, max_calls=0)
    ev_zero: list[dict[str, object]] = []
    tok_z = _ACTIVE_PAGE_BUDGET.set(zero_budget)
    try:
        raw_z, calls_z, trunc_z = await eng_wc._invoke_broadsheet_segment_with_trunc_guard(
            img, 6144, ev_zero, pillar="p1_loop_d2ro_clusters", remaining_siblings=1
        )
    finally:
        _ACTIVE_PAGE_BUDGET.reset(tok_z)
    assert raw_z is None and calls_z == 0 and trunc_z is False
    img.close()


@pytest.mark.asyncio
async def test_p1_loop_visual_broadsheet_strips_handles_clean_length_floor_and_loop_abort() -> None:
    """Landscape visual broadsheet strips escalate clean length cuts, enforce +200 floor, and abort on loop_abort."""
    img = _make_landscape_broadsheet_image()
    stage1_trunc = _make_dense_stock_table(0, 6, unclosed=True)
    strip_tokens: list[int] = []

    async def _vlm_strip(_im: Image.Image, _prompt: str, max_tokens: int) -> _VLMText:
        strip_tokens.append(max_tokens)
        if len(strip_tokens) == 1:
            return _VLMText(_make_dense_stock_table(0, 12, unclosed=True), finish_reason="length")
        if len(strip_tokens) == 2:
            assert max_tokens == 8192
            return _VLMText(_make_dense_stock_table(0, 16, unclosed=False), finish_reason="stop")
        return _VLMText(_make_dense_stock_table(len(strip_tokens) * 30, 10, unclosed=False), finish_reason="stop")

    eng = AdaptiveHybrid1p5Engine(
        _vlm_strip,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v1",
            loop_dense_min_blocks=25,
            enable_p1_universal_retry=False,
        ),
    )
    events: list[dict[str, object]] = []
    out_md, _ = await eng._run_p1_loop(img, stage1_trunc, None, events, finish_reason="length")
    assert any(ev.get("pillar") == "p1_loop_visual_broadsheet_strips" and ev.get("accepted") for ev in events)
    assert 8192 in strip_tokens and "Corp015 Holdings" in out_md
    assert not has_unclosed_table_html(out_md)

    # Still-length-truncated visual strips with tiny output (< base + 200) MUST be rejected!
    tiny_stage1 = "Short header line"

    async def _vlm_strip_tiny_len(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        return _VLMText("Tiny col text", finish_reason="length")

    eng_tiny = AdaptiveHybrid1p5Engine(
        _vlm_strip_tiny_len,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v1",
            loop_dense_min_blocks=25,
            cluster_max_tokens=8192,
            max_tokens=8192,
            enable_p1_universal_retry=False,
        ),
    )
    events_tiny: list[dict[str, object]] = []
    await eng_tiny._run_p1_loop(img, tiny_stage1, None, events_tiny, finish_reason="length")
    assert not any(ev.get("pillar") == "p1_loop_visual_broadsheet_strips" and ev.get("accepted") for ev in events_tiny)

    # loop_abort in visual strips MUST hard-fail
    async def _vlm_strip_abort(_im: Image.Image, _prompt: str, _max_tokens: int) -> _VLMText:
        return _VLMText(_make_dense_stock_table(0, 12, unclosed=True), finish_reason="loop_abort")

    eng_ab = AdaptiveHybrid1p5Engine(
        _vlm_strip_abort,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v1",
            loop_dense_min_blocks=25,
            enable_p1_universal_retry=False,
        ),
    )
    events_ab: list[dict[str, object]] = []
    await eng_ab._run_p1_loop(img, stage1_trunc, None, events_ab, finish_reason="length")
    assert not any(ev.get("pillar") == "p1_loop_visual_broadsheet_strips" and ev.get("accepted") for ev in events_ab)
    img.close()
