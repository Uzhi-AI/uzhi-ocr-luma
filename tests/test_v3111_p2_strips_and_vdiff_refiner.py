"""Comprehensive unit tests for opt-in P2-Strips v3 & Exp-2B v2 Visual-Diff Table Refiner."""

from __future__ import annotations

import asyncio
import io
import json
import logging
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from uzhi_ocr_luma import (
    UzhiOCRLumaConfig,
    build_broadsheet_strips,
    compose_vertical_visual_diff_image,
    detect_table_structural_defects,
    render_html_table_pil,
    render_masked_strip_image,
    run_v150_broadsheet_strips_p2,
    run_v150_visual_diff_table_refiner,
    should_trigger_broadsheet_strips,
    stitch_strip_markdowns,
    validate_refined_table_html,
)
from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
from uzhi_ocr_luma.cli import build_config_from_args, build_parser
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.visual_diff_table_refiner import (
    VISUAL_DIFF_PROMPT_TEMPLATE,
    validate_refined_table_html_with_reason,
)


def _rect_block(
    cat: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    rank: int = 0,
    conf: float = 0.95,
) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=cat,
        confidence=conf,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        reading_order_rank=rank,
    )


def _build_three_col_broadsheet_layout(
    *,
    blocks_per_col: int = 14,
    include_large_table: bool = False,
) -> LayoutPageResult:
    w, h = 2400, 3200
    col_xs = [(60, 740), (860, 1540), (1660, 2340)]
    blocks: list[PPDocLayoutV4Block] = []
    rank = 0
    for col_idx, (x0, x1) in enumerate(col_xs):
        y = 100
        for row_idx in range(blocks_per_col):
            if include_large_table and col_idx == 1 and row_idx == 2:
                blocks.append(_rect_block("table", x0, y, x1, y + 420, rank=rank))
                y += 450
            else:
                blocks.append(_rect_block("text", x0, y, x1, y + 140, rank=rank))
                y += 165
            rank += 1
    return LayoutPageResult(blocks=blocks, image_width=w, image_height=h, elapsed_ms=1.0)


def _draw_mock_table_image(width: int = 640, height: int = 240) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for y in (30, 90, 150, 210):
        dr.line([(20, y), (width - 20, y)], fill=(30, 30, 30), width=2)
    for x in (20, 220, 420, width - 20):
        dr.line([(x, 30), (x, 210)], fill=(30, 30, 30), width=2)
    for r_y in (52, 112, 172):
        for c_x in (40, 240, 440):
            dr.rectangle([c_x, r_y, c_x + 90, r_y + 18], fill=(25, 25, 25))
    return im


# ---------------------------------------------------------------------------
# 1. Default-OFF Guarantee Across All Profiles, Env Vars & CLI
# ---------------------------------------------------------------------------


def test_default_off_across_all_profiles_and_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "UZHI_OCR_LUMA_ENABLE_BROADSHEET_STRIPS_P2",
        "UZHI_OCR_LUMA_P2_MIN_CHARS",
        "UZHI_OCR_LUMA_P2_MIN_BODY_BLOCKS",
        "UZHI_OCR_LUMA_P2_MIN_STRIPS",
        "UZHI_OCR_LUMA_ENABLE_VISUAL_DIFF_TABLE_REFINER",
        "UZHI_OCR_LUMA_VISUAL_DIFF_URL",
        "UZHI_OCR_LUMA_VISUAL_DIFF_MODEL",
        "UZHI_OCR_LUMA_VISUAL_DIFF_TRIGGER_MODE",
    ):
        monkeypatch.delenv(var, raising=False)

    for prof in ("standard", "production_1p5", "lean_fast", "high_precision_table", "v150_compat"):
        cfg = UzhiOCRLumaConfig(serve_profile=prof)
        assert cfg.enable_broadsheet_strips_p2 is False
        assert cfg.enable_visual_diff_table_refiner is False
        assert cfg.p2_min_chars == 9500
        assert cfg.p2_min_body_blocks == 35
        assert cfg.p2_min_strips == 3
        assert cfg.visual_diff_url == ""
        assert cfg.visual_diff_model == ""
        assert cfg.visual_diff_trigger_mode == "strict_structural"

    default_cfg = UzhiOCRLumaConfig()
    assert default_cfg.enable_broadsheet_strips_p2 is False
    assert default_cfg.enable_visual_diff_table_refiner is False

    hyb_cfg = AdaptiveHybridConfig()
    assert hyb_cfg.enable_broadsheet_strips_p2 is False
    assert hyb_cfg.enable_visual_diff_table_refiner is False


def test_env_and_cli_optin_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_BROADSHEET_STRIPS_P2", "true")
    monkeypatch.setenv("UZHI_OCR_LUMA_P2_MIN_CHARS", "8000")
    monkeypatch.setenv("UZHI_OCR_LUMA_P2_MIN_BODY_BLOCKS", "40")
    monkeypatch.setenv("UZHI_OCR_LUMA_P2_MIN_STRIPS", "4")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_VISUAL_DIFF_TABLE_REFINER", "1")
    monkeypatch.setenv("UZHI_OCR_LUMA_VISUAL_DIFF_URL", "http://127.0.0.1:18996/v1")
    monkeypatch.setenv("UZHI_OCR_LUMA_VISUAL_DIFF_MODEL", "exp2b_v2_a075")
    monkeypatch.setenv("UZHI_OCR_LUMA_VISUAL_DIFF_TRIGGER_MODE", "all")

    cfg = UzhiOCRLumaConfig(serve_profile="high_precision_table")
    assert cfg.enable_broadsheet_strips_p2 is True
    assert cfg.p2_min_chars == 8000
    assert cfg.p2_min_body_blocks == 40
    assert cfg.p2_min_strips == 4
    assert cfg.enable_visual_diff_table_refiner is True
    assert cfg.visual_diff_url == "http://127.0.0.1:18996/v1"
    assert cfg.visual_diff_model == "exp2b_v2_a075"
    assert cfg.visual_diff_trigger_mode == "all"

    # CLI flags opt in cleanly
    for var in (
        "UZHI_OCR_LUMA_ENABLE_BROADSHEET_STRIPS_P2",
        "UZHI_OCR_LUMA_ENABLE_VISUAL_DIFF_TABLE_REFINER",
        "UZHI_OCR_LUMA_VISUAL_DIFF_URL",
        "UZHI_OCR_LUMA_VISUAL_DIFF_MODEL",
        "UZHI_OCR_LUMA_VISUAL_DIFF_TRIGGER_MODE",
    ):
        monkeypatch.delenv(var, raising=False)
    parser = build_parser()
    args = parser.parse_args(
        [
            "parse",
            "dummy.pdf",
            "--enable-broadsheet-strips-p2",
            "--enable-visual-diff-table-refiner",
            "--visual-diff-url",
            "http://127.0.0.1:19000/v1",
            "--visual-diff-model",
            "exp2b_v2_a075",
            "--visual-diff-trigger-mode",
            "strict_structural",
        ]
    )
    cli_cfg = build_config_from_args(args)
    assert cli_cfg.enable_broadsheet_strips_p2 is True
    assert cli_cfg.enable_visual_diff_table_refiner is True
    assert cli_cfg.visual_diff_url == "http://127.0.0.1:19000/v1"
    assert cli_cfg.visual_diff_model == "exp2b_v2_a075"
    assert cli_cfg.visual_diff_trigger_mode == "strict_structural"


def test_engine_default_off_never_invokes_p2_or_vdiff() -> None:
    layout = _build_three_col_broadsheet_layout(blocks_per_col=14)
    im = Image.new("RGB", (layout.image_width, layout.image_height), (255, 255, 255))
    pass1_md = ("Paragraph text block for testing broadsheet page content. " * 220) + (
        "\n\n<table><tr><td>A</td><td>B</td><td>C</td></tr><tr><td>1</td><td>2</td></tr></table>"
    )
    assert len(pass1_md) >= 9500

    class _DummyDet:
        def detect(self, _img: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
            return layout

    calls = 0

    async def _vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        nonlocal calls
        calls += 1
        return pass1_md

    cfg = AdaptiveHybridConfig(
        enable_layout_sidecar=True,
        enable_zero_lora_v150_weapons=False,
        enable_p1_loop_recovery=False,
        enable_p2_deform_guard=False,
        enable_p3a_split_unify=False,
        enable_p3b_missed_table_only=False,
        enable_p3c_broadsheet_clusters=False,
        enable_p3c_vertical_bands=False,
        enable_p3c_crop_upgrade=False,
        enable_p3d_ragged_fullpage=False,
        enable_p3e_rotated_table_upright=False,
        enable_p5b_formula_refinement=False,
        enable_p6_lowres_upscale=False,
        enable_text_precision_rescue=False,
    )
    eng = AdaptiveHybrid1p5Engine(_vlm, layout_detector=_DummyDet(), config=cfg)
    try:
        res = eng.process_page_sync(im)
        assert calls == 1
        pillars = {ev.get("pillar") for ev in res.events}
        assert "p2_broadsheet_strips" not in pillars
        assert "visual_diff_table_refiner" not in pillars
    finally:
        im.close()


# ---------------------------------------------------------------------------
# 2. P2-Strips v3 Tests
# ---------------------------------------------------------------------------


def test_p2_strips_zero_trigger_on_clean_and_math_pages() -> None:
    # Normal clean page (short text, 10 blocks) -> False
    clean_layout = LayoutPageResult(
        blocks=[_rect_block("text", 100, 100 + i * 120, 1400, 200 + i * 120, rank=i) for i in range(10)],
        image_width=1654,
        image_height=2339,
    )
    ok, _ = should_trigger_broadsheet_strips("Short clean page content." * 40, clean_layout)
    assert ok is False

    # Dense broadsheet layout but text < 9500 -> False
    broadsheet = _build_three_col_broadsheet_layout(blocks_per_col=14)
    ok_short, _ = should_trigger_broadsheet_strips("A" * 9499, broadsheet)
    assert ok_short is False

    # Long text >= 9500 but < 35 body blocks -> False
    sparse_layout = _build_three_col_broadsheet_layout(blocks_per_col=10)  # 30 blocks < 35
    ok_sparse, _ = should_trigger_broadsheet_strips("A" * 10000, sparse_layout)
    assert ok_sparse is False

    # Long text + >= 35 blocks, but packed into only 2 strips (< 3) -> False
    two_strip_layout = LayoutPageResult(
        blocks=[_rect_block("text", 100, 50 + i * 25, 600, 70 + i * 25, rank=i) for i in range(36)],
        image_width=2400,
        image_height=3200,
    )
    ok_few_strips, _ = should_trigger_broadsheet_strips(
        "A" * 10000,
        two_strip_layout,
        strips=build_broadsheet_strips(two_strip_layout, max_blocks_per_strip=20),
    )
    assert ok_few_strips is False

    # Dense math exam sheet (>= 100 '$' delimiters) -> False
    math_exam = ("$x + y = z$ " * 60) + ("A" * 10000)
    ok_math, why_math = should_trigger_broadsheet_strips(math_exam, broadsheet)
    assert ok_math is False
    assert "skip_math_dense" in why_math


def test_p2_strips_broadsheet_trigger_deterministic_partition_and_masking() -> None:
    broadsheet = _build_three_col_broadsheet_layout(blocks_per_col=14, include_large_table=True)
    # Add a strongly-contained duplicate block inside col 0 block 0 to verify dedup
    extra_dup = _rect_block("text", 70, 105, 730, 235, rank=999, conf=0.50)
    layout_with_dup = LayoutPageResult(
        blocks=[*broadsheet.blocks, extra_dup],
        image_width=broadsheet.image_width,
        image_height=broadsheet.image_height,
    )

    strips_a = build_broadsheet_strips(layout_with_dup)
    strips_b = build_broadsheet_strips(layout_with_dup)
    assert len(strips_a) >= 3
    assert [s.union_bbox for s in strips_a] == [s.union_bbox for s in strips_b]
    assert [s.strip_idx for s in strips_a] == list(range(len(strips_a)))
    # Large table isolated into a dedicated strip
    assert any(s.is_dedicated_table for s in strips_a)
    # Duplicate contained block was deduplicated
    total_strip_blocks = sum(len(s.blocks) for s in strips_a)
    assert total_strip_blocks == len(broadsheet.blocks)

    ok, reason = should_trigger_broadsheet_strips("Broadsheet text. " * 600, layout_with_dup, strips=strips_a)
    assert ok is True
    assert "ultralong_dense" in reason

    # Pixel-exact masking erases pixels belonging to another block inside the padded crop
    im = Image.new("RGB", (1000, 1000), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    blk_keep = _rect_block("text", 100, 100, 400, 260, rank=0)
    blk_other = _rect_block("text", 408, 100, 700, 260, rank=1)
    dr.rectangle([120, 120, 380, 240], fill=(10, 10, 10))
    dr.rectangle([410, 120, 414, 240], fill=(200, 0, 0))
    strip0 = build_broadsheet_strips([blk_keep], 1000, 1000)[0]
    masked = render_masked_strip_image(im, strip0, [blk_keep, blk_other], pad_px=16)
    try:
        assert masked.mode == "RGB"
        assert masked.width > 0 and masked.height > 0
        # Inside keep region still has dark ink; right-edge foreign red stripe was masked to white
        px_keep = masked.getpixel((masked.width // 2, masked.height // 2))
        assert px_keep[0] < 80
        px_erased = masked.getpixel((masked.width - 2, masked.height // 2))
        assert px_erased[0] > 230 and px_erased[1] > 230 and px_erased[2] > 230
    finally:
        masked.close()
        im.close()


def test_p2_strips_stitching_p7_flatten_and_fallbacks() -> None:
    alpha_text = " ".join(f"Section alpha sentence {i} with distinct financial commentary." for i in range(12))
    beta_text = " ".join(f"Section beta sentence {i} with independent regional statistics." for i in range(12))
    pass1 = f"{alpha_text}\n\n{beta_text}"
    # 1) Normal stitch + boundary overlap dedup + P7 zero-table compact flatten
    s1 = f"{alpha_text}\nRepeated Boundary Header"
    s2 = (
        "Repeated Boundary Header\n"
        "<table><tr><td>Row1A</td><td>Row1B</td></tr><tr><td>Row2A</td><td>Row2B</td></tr></table>\n"
        f"{beta_text}"
    )
    out, accepted, reason, stats = stitch_strip_markdowns([s1, s2], pass1, layout_blocks=[])
    assert accepted is True
    assert reason == "accepted"
    assert stats["boundary_dedups"] == 1
    assert stats["p7_flattened_tables"] == 1
    assert "<table" not in out
    assert "Row1A Row1B\nRow2A Row2B" in out
    assert out.count("Repeated Boundary Header") == 1

    # 2) Failure fallback when any strip fails
    out_fail, acc_fail, why_fail, _ = stitch_strip_markdowns([s1, ""], pass1, failed_strips=1)
    assert acc_fail is False
    assert why_fail == "fallback_strip_failure"
    assert out_fail == pass1

    # 3) Char collapse fallback (< 0.85 retention)
    out_col, acc_col, why_col, _ = stitch_strip_markdowns(["Too short."], pass1)
    assert acc_col is False
    assert why_col == "fallback_char_collapse"
    assert out_col == pass1

    # 4) Repetition loop fallback
    loop_txt = "Repeated noisy line for loop detection test.\n" * 25
    out_loop, acc_loop, why_loop, _ = stitch_strip_markdowns([loop_txt], pass1)
    assert acc_loop is False
    assert why_loop == "fallback_repetition_loop"
    assert out_loop == pass1

    # 5) Table drop fallback
    pass1_with_tbl = pass1 + "\n\n<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"
    out_tdrop, acc_tdrop, why_tdrop, _ = stitch_strip_markdowns([pass1 + " extra prose words"], pass1_with_tbl)
    assert acc_tdrop is False
    assert why_tdrop == "fallback_table_drop"
    assert out_tdrop == pass1_with_tbl


def test_p2_strips_async_hook_accepts_and_falls_back_on_error() -> None:
    layout = _build_three_col_broadsheet_layout(blocks_per_col=14)
    im = Image.new("RGB", (layout.image_width, layout.image_height), (255, 255, 255))
    pass1_md = "\n\n".join(
        f"Original broadsheet paragraph {i}: market report index value {1000 + i} for quarter {i % 4 + 1}."
        for i in range(130)
    )
    assert len(pass1_md) >= 9500
    events: list[dict[str, Any]] = []
    call_counter = 0

    async def _good_vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        nonlocal call_counter
        call_counter += 1
        idx = call_counter
        return "\n\n".join(
            f"Recovered crisp column strip {idx} line {j}: verified quote {idx * 100 + j} in report."
            for j in range(55)
        )

    async def _failing_vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        raise RuntimeError("simulated vllm timeout")

    try:
        out_ok, calls_ok = asyncio.run(
            run_v150_broadsheet_strips_p2(im, pass1_md, layout, _good_vlm, events, enable=True)
        )
        assert calls_ok >= 3
        assert "Recovered crisp column strip" in out_ok
        assert any(ev["pillar"] == "p2_broadsheet_strips" and ev["accepted"] is True for ev in events)

        events_err: list[dict[str, Any]] = []
        out_err, calls_err = asyncio.run(
            run_v150_broadsheet_strips_p2(im, pass1_md, layout, _failing_vlm, events_err, enable=True)
        )
        assert out_err == pass1_md
        assert calls_err == 0
        assert any(
            ev["pillar"] == "p2_broadsheet_strips"
            and ev["accepted"] is False
            and ev["reason"] == "fallback_strip_failure"
            for ev in events_err
        )
    finally:
        im.close()


# ---------------------------------------------------------------------------
# 3. Exp-2B v2 Visual Render-and-Diff Table Refiner Tests
# ---------------------------------------------------------------------------


def test_vdiff_structural_defect_detector_all_invariants() -> None:
    clean_simple = (
        "<table>"
        "<tr><td>Item</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Revenue</td><td>100.5</td><td>125.0</td></tr>"
        "</table>"
    )
    assert detect_table_structural_defects(clean_simple) == (False, [])

    clean_spans = (
        "<table>"
        '<tr><td rowspan="2">Region</td><td colspan="2">FY2024</td></tr>'
        "<tr><td>Q1</td><td>Q2</td></tr>"
        "<tr><td>East</td><td>42</td><td>48</td></tr>"
        "</table>"
    )
    assert detect_table_structural_defects(clean_spans) == (False, [])

    ragged = (
        "<table>"
        "<tr><td>Item</td><td>Q1</td><td>Q2</td></tr>"
        "<tr><td>Revenue</td><td>100</td></tr>"
        "</table>"
    )
    trig_r, reasons_r = detect_table_structural_defects(ragged)
    assert trig_r is True
    assert "is_ragged" in reasons_r

    col_collapsed = (
        "<table>"
        "<tr><td>Item Q1 Q2 Q3</td></tr>"
        "<tr><td>Revenue 100 200 300</td></tr>"
        "</table>"
    )
    trig_c, reasons_c = detect_table_structural_defects(col_collapsed)
    assert trig_c is True
    assert "col_collapse" in reasons_c

    # Overlapping rowspan + colspan triggers span_defect
    span_overlap = (
        "<table>"
        '<tr><td>A</td><td rowspan="2">B</td></tr>'
        '<tr><td colspan="2">C</td></tr>'
        "</table>"
    )
    trig_s, reasons_s = detect_table_structural_defects(span_overlap)
    assert trig_s is True
    assert "span_defect" in reasons_s

    # Spilling rowspan triggers span_defect
    spilling = (
        "<table>"
        '<tr><td rowspan="5">Group</td><td>A</td></tr>'
        "<tr><td>B</td></tr>"
        "</table>"
    )
    trig_sp, reasons_sp = detect_table_structural_defects(spilling)
    assert trig_sp is True
    assert "span_defect" in reasons_sp

    # Visual rb_metrics col_collapse also triggers even on a 2-col HTML grid
    trig_rb, reasons_rb = detect_table_structural_defects(
        clean_simple,
        rb_metrics={"has_ink": True, "col_collapse": True, "is_ragged": False, "span_overlap": False, "span_balance_ok": True},
    )
    assert trig_rb is True
    assert "col_collapse" in reasons_rb


def test_vdiff_pure_pillow_render_and_vertical_composite_with_font_fallback() -> None:
    html = (
        "<table border=1>"
        "<tr><td rowspan=2>项目名称</td><td colspan=2>2024年度 (万元)</td></tr>"
        "<tr><td>营业收入 Revenue</td><td>净利润 $\\Delta$%</td></tr>"
        "<tr><td>华东地区 East</td><td>12,345.67</td><td>+18.4%</td></tr>"
        "</table>"
    )
    # 1) Normal system font discovery
    rend = render_html_table_pil(html, target_width=960)
    try:
        assert rend.mode == "RGB"
        assert rend.width == 960
        assert rend.height >= 80
        buf = io.BytesIO()
        rend.save(buf, format="PNG")
        assert buf.getvalue()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        rend.close()

    # 2) Forced missing-font fallback (must NEVER crash)
    rend_fb = render_html_table_pil(html, target_width=880, font_candidates=("/nonexistent/missing_cjk.ttc",))
    try:
        assert rend_fb.mode == "RGB"
        assert rend_fb.width == 880
        assert rend_fb.height >= 60
    finally:
        rend_fb.close()

    # 3) Full-width vertical composite
    crop = _draw_mock_table_image(700, 220)
    try:
        comp = compose_vertical_visual_diff_image(crop, html, font_candidates=("/nonexistent/missing.ttf",))
        try:
            assert comp.mode == "RGB"
            assert 840 <= comp.width <= 1344
            assert comp.height > crop.height + 60
        finally:
            comp.close()
    finally:
        crop.close()

    # 4) Invalid HTML renders diagnostic banner without crashing
    invalid_rend = render_html_table_pil("not a table", target_width=600)
    try:
        assert invalid_rend.mode == "RGB"
        assert invalid_rend.size == (600, 96)
    finally:
        invalid_rend.close()


def test_vdiff_validate_refined_table_html_guards() -> None:
    old_ragged = (
        "<table>"
        "<tr><td>Item</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Revenue</td><td>100.0</td></tr>"
        "<tr><td>Profit</td><td>25.0</td><td>32.0</td></tr>"
        "</table>"
    )
    fixed_clean = (
        "<table>"
        "<tr><td>Item</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Revenue</td><td>100.0</td><td>120.0</td></tr>"
        "<tr><td>Profit</td><td>25.0</td><td>32.0</td></tr>"
        "</table>"
    )
    # NO_CHANGE pass-through
    assert validate_refined_table_html(old_ragged, "NO_CHANGE") is None
    assert validate_refined_table_html(old_ragged, "  no_change\n") is None

    # Valid structural repair accepted
    accepted = validate_refined_table_html(old_ragged, fixed_clean)
    assert accepted is not None
    assert "<td>120.0</td>" in accepted

    # Dirty / unbalanced DOM rejected cleanly
    assert validate_refined_table_html(old_ragged, "<table><tr><td>Broken</td>") is None
    assert validate_refined_table_html(old_ragged, "<table><tr><td>A</td><td>B</tr></table>") is None
    assert validate_refined_table_html(old_ragged, "<table><tr></tr><tr><td>A</td><td>B</td></tr></table>") is None
    assert validate_refined_table_html(old_ragged, "Just plain prose, no table.") is None

    # Catastrophic char/cell collapse rejected on non-structural edit
    old_clean = (
        "<table>"
        "<tr><td>Metric Description</td><td>Q1 Value</td><td>Q2 Value</td></tr>"
        "<tr><td>Operating Revenue Total</td><td>12345.67</td><td>23456.78</td></tr>"
        "<tr><td>Operating Expense Total</td><td>9876.54</td><td>8765.43</td></tr>"
        "</table>"
    )
    collapsed_cand = "<table><tr><td>M</td><td>1</td><td>2</td></tr></table>"
    res_col, why_col = validate_refined_table_html_with_reason(old_clean, collapsed_cand)
    assert res_col is None
    assert why_col == "char_collapse"


def test_vdiff_async_hook_missing_model_warns_and_skips(caplog: pytest.LogCaptureFixture) -> None:
    im = _draw_mock_table_image(800, 400)
    layout = LayoutPageResult(blocks=[_rect_block("table", 20, 20, 780, 380, rank=0)], image_width=800, image_height=400)
    md = "<table><tr><td>A</td><td>B</td><td>C</td></tr><tr><td>1</td><td>2</td></tr></table>"
    events: list[dict[str, Any]] = []
    try:
        with caplog.at_level(logging.WARNING):
            out_md, calls = asyncio.run(
                run_v150_visual_diff_table_refiner(
                    im,
                    md,
                    layout,
                    events,
                    enable=True,
                    visual_diff_model="",
                    primary_vllm_url="http://127.0.0.1:8096/v1",
                )
            )
        assert out_md == md
        assert calls == 0
        assert any(ev.get("reason") == "missing_visual_diff_model" for ev in events)
        assert "UZHI_OCR_LUMA_VISUAL_DIFF_MODEL" in caplog.text
    finally:
        im.close()


def test_vdiff_async_pipeline_integration_with_mocked_vllm_endpoint() -> None:
    im = _draw_mock_table_image(800, 400)
    layout = LayoutPageResult(blocks=[_rect_block("table", 20, 20, 780, 380, rank=0)], image_width=800, image_height=400)
    ragged_tbl = (
        "<table>"
        "<tr><td>Metric</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Revenue</td><td>100</td></tr>"
        "<tr><td>Profit</td><td>20</td><td>30</td></tr>"
        "</table>"
    )
    fixed_tbl = (
        "<table>"
        "<tr><td>Metric</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Revenue</td><td>100</td><td>140</td></tr>"
        "<tr><td>Profit</td><td>20</td><td>30</td></tr>"
        "</table>"
    )
    pass1_md = f"# Report\n\n{ragged_tbl}\n\n$$E = mc^2$$"

    seen_requests: list[dict[str, Any]] = []

    def _make_mock_http(reply_text: str, status_code: int = 200) -> httpx.AsyncClient:
        def _handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            seen_requests.append({"url": str(request.url), "payload": payload})
            if status_code != 200:
                return httpx.Response(status_code, json={"error": "boom"})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": reply_text}, "finish_reason": "stop"}]},
            )

        return httpx.AsyncClient(transport=httpx.MockTransport(_handler))

    class _DummyDet:
        def detect(self, _img: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
            return layout

    async def _pass1_vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return pass1_md

    async def _run_cases() -> None:
        cfg = AdaptiveHybridConfig(
            enable_layout_sidecar=True,
            enable_zero_lora_v150_weapons=False,
            enable_p1_loop_recovery=False,
            enable_p2_deform_guard=False,
            enable_p3a_split_unify=False,
            enable_p3b_missed_table_only=False,
            enable_p3c_broadsheet_clusters=False,
            enable_p3c_vertical_bands=False,
            enable_p3c_crop_upgrade=False,
            enable_p3d_ragged_fullpage=False,
            enable_p3e_rotated_table_upright=False,
            enable_p5b_formula_refinement=False,
            enable_p6_lowres_upscale=False,
            enable_text_precision_rescue=False,
            enable_visual_diff_table_refiner=True,
            visual_diff_url="http://mock-vdiff.local:18996/v1",
            visual_diff_model="exp2b_v2_a075",
            visual_diff_trigger_mode="strict_structural",
        )

        # Case 1: Accepted structural repair via mocked vLLM endpoint
        async with _make_mock_http(fixed_tbl) as http_ok:
            eng = AdaptiveHybrid1p5Engine(
                _pass1_vlm,
                layout_detector=_DummyDet(),
                config=cfg,
                visual_diff_http_client=http_ok,
            )
            res = await eng.process_page(im)
        assert "<td>140</td>" in res.markdown
        assert "# Report" in res.markdown
        assert "$$E = mc^2$$" in res.markdown
        assert any(ev.get("pillar") == "visual_diff_table_refiner" and ev.get("accepted") is True for ev in res.events)
        assert len(seen_requests) == 1
        assert seen_requests[0]["url"] == "http://mock-vdiff.local:18996/v1/chat/completions"
        assert seen_requests[0]["payload"]["model"] == "exp2b_v2_a075"
        content_items = seen_requests[0]["payload"]["messages"][0]["content"]
        assert content_items[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert VISUAL_DIFF_PROMPT_TEMPLATE.splitlines()[0] in content_items[1]["text"]

        # Case 2: NO_CHANGE preserves original table
        async with _make_mock_http("NO_CHANGE") as http_nc:
            eng_nc = AdaptiveHybrid1p5Engine(
                _pass1_vlm,
                layout_detector=_DummyDet(),
                config=cfg,
                visual_diff_http_client=http_nc,
            )
            res_nc = await eng_nc.process_page(im)
        assert "<td>140</td>" not in res_nc.markdown
        assert any(ev.get("pillar") == "visual_diff_table_refiner" and ev.get("reason") == "no_change" for ev in res_nc.events)

        # Case 3: HTTP 500 error falls back seamlessly without crashing
        async with _make_mock_http("", status_code=500) as http_err:
            eng_err = AdaptiveHybrid1p5Engine(
                _pass1_vlm,
                layout_detector=_DummyDet(),
                config=cfg,
                visual_diff_http_client=http_err,
            )
            res_err = await eng_err.process_page(im)
        assert "<td>140</td>" not in res_err.markdown
        assert "# Report" in res_err.markdown

        # Case 4: Clean table skips under strict_structural (0 refiner calls)
        seen_before = len(seen_requests)
        clean_md = f"# Report\n\n{fixed_tbl}"

        async def _clean_vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
            return clean_md

        async with _make_mock_http("NO_CHANGE") as http_clean:
            eng_clean = AdaptiveHybrid1p5Engine(
                _clean_vlm,
                layout_detector=_DummyDet(),
                config=cfg,
                visual_diff_http_client=http_clean,
            )
            res_clean = await eng_clean.process_page(im)
        assert len(seen_requests) == seen_before
        assert res_clean.vlm_calls == 1

        # Case 5: Dirty DOM returned by endpoint is cleanly rejected (keeps original)
        async with _make_mock_http("<table><tr><td>Unclosed") as http_dirty:
            eng_dirty = AdaptiveHybrid1p5Engine(
                _pass1_vlm,
                layout_detector=_DummyDet(),
                config=cfg,
                visual_diff_http_client=http_dirty,
            )
            res_dirty = await eng_dirty.process_page(im)
        assert "<td>140</td>" not in res_dirty.markdown
        assert any(
            ev.get("pillar") == "visual_diff_table_refiner" and ev.get("reason") == "no_table_tag"
            for ev in res_dirty.events
        )

        # Case 6: Unset visual_diff_url falls back to primary vllm_url & trigger_mode="all" fires on clean table
        seen_before_all = len(seen_requests)
        cfg_all = AdaptiveHybridConfig(
            enable_layout_sidecar=True,
            enable_zero_lora_v150_weapons=False,
            enable_p1_loop_recovery=False,
            enable_p2_deform_guard=False,
            enable_p3a_split_unify=False,
            enable_p3b_missed_table_only=False,
            enable_p3c_broadsheet_clusters=False,
            enable_p3c_vertical_bands=False,
            enable_p3c_crop_upgrade=False,
            enable_p3d_ragged_fullpage=False,
            enable_p3e_rotated_table_upright=False,
            enable_p5b_formula_refinement=False,
            enable_p6_lowres_upscale=False,
            enable_text_precision_rescue=False,
            enable_visual_diff_table_refiner=True,
            visual_diff_url="",
            visual_diff_primary_vllm_url="http://primary-vllm.local:8096/v1",
            visual_diff_model="exp2b_v2_a075",
            visual_diff_trigger_mode="all",
        )
        async with _make_mock_http("NO_CHANGE") as http_all:
            eng_all = AdaptiveHybrid1p5Engine(
                _clean_vlm,
                layout_detector=_DummyDet(),
                config=cfg_all,
                visual_diff_http_client=http_all,
            )
            res_all = await eng_all.process_page(im)
        assert len(seen_requests) == seen_before_all + 1
        assert seen_requests[-1]["url"] == "http://primary-vllm.local:8096/v1/chat/completions"
        assert res_all.vlm_calls == 2

    try:
        asyncio.run(_run_cases())
    finally:
        im.close()


def test_p2_strips_engine_end_to_end_and_short_line_consolidation() -> None:
    # 1) Short-line block consolidation runs during P2 strip stitching on dense directory/index lists
    short_blocks = [f"Entry {i:03d} — Page {i + 10}" for i in range(150)]
    pass1_short = "\n\n".join(short_blocks)
    stitched, accepted, reason, stats = stitch_strip_markdowns(
        ["\n\n".join(short_blocks[:75]), "\n\n".join(short_blocks[75:])],
        pass1_short,
        layout_blocks=[],
    )
    assert accepted is True
    assert reason == "accepted"
    assert stats["short_lines_merged"] > 0
    assert len(stitched.split("\n\n")) < len(short_blocks)

    # 2) Full AdaptiveHybrid1p5Engine integration when enable_broadsheet_strips_p2=True
    layout = _build_three_col_broadsheet_layout(blocks_per_col=14)
    im = Image.new("RGB", (layout.image_width, layout.image_height), (255, 255, 255))
    pass1_md = "\n\n".join(
        f"Pass1 broadsheet line {i}: market figure {2000 + i} reported across sector {i % 7}."
        for i in range(135)
    )
    assert len(pass1_md) >= 9500

    class _DummyDet:
        def detect(self, _img: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
            return layout

    call_idx = 0

    async def _vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return pass1_md
        n = call_idx - 1
        return "\n\n".join(
            f"Strip {n} rescued line {j}: crisp column quote {n * 100 + j} with details."
            for j in range(60)
        )

    cfg = AdaptiveHybridConfig(
        enable_layout_sidecar=True,
        enable_zero_lora_v150_weapons=False,
        enable_p1_loop_recovery=False,
        enable_p2_deform_guard=False,
        enable_p3a_split_unify=False,
        enable_p3b_missed_table_only=False,
        enable_p3c_broadsheet_clusters=False,
        enable_p3c_vertical_bands=False,
        enable_p3c_crop_upgrade=False,
        enable_p3d_ragged_fullpage=False,
        enable_p3e_rotated_table_upright=False,
        enable_p5b_formula_refinement=False,
        enable_p6_lowres_upscale=False,
        enable_text_precision_rescue=False,
        enable_broadsheet_strips_p2=True,
    )
    eng = AdaptiveHybrid1p5Engine(_vlm, layout_detector=_DummyDet(), config=cfg)
    try:
        res = eng.process_page_sync(im)
        assert res.vlm_calls >= 4  # 1 pass-1 + >= 3 strips
        assert "Strip 1 rescued line" in res.markdown
        assert any(ev.get("pillar") == "p2_broadsheet_strips" and ev.get("accepted") is True for ev in res.events)
    finally:
        im.close()
