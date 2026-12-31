"""Comprehensive tests for Uzhi-OCR Luma 3.1 (v3.1.2) general physical table weapons & text precision rescue."""

from __future__ import annotations

import collections
import pathlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from uzhi_ocr_luma import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    LayoutPageResult,
    PPDocLayoutV4Block,
    UzhiOCRLumaConfig,
    __version__,
    cli,
)
from uzhi_ocr_luma import text_precision_rescue as tpr
from uzhi_ocr_luma.prose_rejoin_v2 import extract_display_formulas_verbatim, extract_tables_verbatim
from uzhi_ocr_luma.text_precision_rescue import (
    apply_deterministic_prose_hygiene,
    build_xycut_crop_plan,
    classify_q1_blurry_scan,
    classify_q2_multicol,
    compute_layout_signals,
    compute_optical_stats,
    deinterleave_alpha_two_column_glossary,
    max_allowed_block_count,
    max_crop_overlap_fraction,
    normalize_layout_blocks,
    reorder_stride_numbered_blocks,
    run_deterministic_two_column_deinterleave,
    run_text_precision_rescue,
    splice_prose_with_table_lock,
    verify_q1_blurry_acceptance,
    verify_q2_multicol_acceptance,
)
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    evaluate_v148_table_candidate_gate,
    run_v150_detabulated_compact_grid_recovery,
    run_v150_renderback_table_rescue,
)
from uzhi_ocr_luma.zero_lora_v150_weapons import verify_v150_markdown_locks


def _rect_block(
    category: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    confidence: float = 0.95,
    rank: int = 0,
) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=category,
        confidence=confidence,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        reading_order_rank=rank,
    )


class _StubLayoutDetector:
    def __init__(self, blocks: list[PPDocLayoutV4Block], w: int, h: int) -> None:
        self._blocks = blocks
        self._w = w
        self._h = h

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        return LayoutPageResult(
            blocks=list(self._blocks),
            image_width=image.width or self._w,
            image_height=image.height or self._h,
            elapsed_ms=1.0,
        )


def _make_blurry_scan_image(w: int = 900, h: int = 1200) -> tuple[Image.Image, list[PPDocLayoutV4Block]]:
    """Synthesize a physically soft/low-contrast aged-paper scan with single-column text regions."""
    img = Image.new("RGB", (w, h), (236, 229, 214))
    draw = ImageDraw.Draw(img)
    blocks: list[PPDocLayoutV4Block] = []
    for bi in range(4):
        y0 = 100 + bi * 220
        y1 = y0 + 140
        blocks.append(_rect_block("text", 80, y0, 820, y1, confidence=0.95, rank=bi))
        for line in range(4):
            ly = y0 + 14 + line * 28
            for ch in range(28):
                cx = 96 + ch * 24
                draw.rectangle((cx, ly, cx + 12, ly + 12), fill=(115, 110, 102))
    blurred = img.filter(ImageFilter.GaussianBlur(radius=2.2))
    img.close()
    return blurred, blocks


def _make_crisp_digital_pdf_image(w: int = 1600, h: int = 2100) -> tuple[Image.Image, list[PPDocLayoutV4Block]]:
    """Synthesize a crisp born-digital high-res white PDF page (must trigger crisp-PDF veto)."""
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    blocks: list[PPDocLayoutV4Block] = []
    for bi in range(4):
        y0 = 140 + bi * 420
        y1 = y0 + 220
        blocks.append(_rect_block("text", 120, y0, 1480, y1, confidence=0.96, rank=bi))
        for line in range(6):
            ly = y0 + 18 + line * 30
            for ch in range(44):
                cx = 140 + ch * 28
                draw.rectangle((cx, ly, cx + 10, ly + 14), fill=(0, 0, 0))
    return img, blocks


# ---------------------------------------------------------------------------
# 1. Version & Default Configuration Parity
# ---------------------------------------------------------------------------


def test_v312_version_and_default_config_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    assert __version__ == "3.2.5"
    for key in (
        "UZHI_OCR_LUMA_PIPELINE_MODE",
        "UZHI_OCR_LUMA_ENABLE_TABLE_VISUAL_UNCOLLAPSE",
        "UZHI_OCR_LUMA_ENABLE_TABLE_HEADER_ROW_RECOVERY",
        "UZHI_OCR_LUMA_ENABLE_TABLE_COMPACT_GRID_RECOVERY",
        "UZHI_OCR_LUMA_ENABLE_TEXT_PRECISION_RESCUE",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = UzhiOCRLumaConfig()
    assert cfg.pipeline_mode == "adaptive_1p5"
    assert cfg.enable_table_visual_uncollapse is True
    assert cfg.enable_table_header_row_recovery is True
    assert cfg.enable_table_compact_grid_recovery is True
    assert cfg.enable_text_precision_rescue is True

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_TEXT_PRECISION_RESCUE", "false")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_TABLE_VISUAL_UNCOLLAPSE", "0")
    cfg_env = UzhiOCRLumaConfig()
    assert cfg_env.enable_text_precision_rescue is False
    assert cfg_env.enable_table_visual_uncollapse is False

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "parse",
            "doc.png",
            "--disable-table-visual-uncollapse",
            "--disable-table-header-row-recovery",
            "--disable-table-compact-grid-recovery",
            "--disable-text-precision-rescue",
        ]
    )
    cfg_cli = cli.build_config_from_args(args)
    assert cfg_cli.enable_table_visual_uncollapse is False
    assert cfg_cli.enable_table_header_row_recovery is False
    assert cfg_cli.enable_table_compact_grid_recovery is False
    assert cfg_cli.enable_text_precision_rescue is False


# ---------------------------------------------------------------------------
# 2. General Physical Table Weapon (a): Row-Locked Horizontal Column Un-Collapse
# ---------------------------------------------------------------------------


def test_weapon_a_visual_uncollapse_wired_and_rejects_row_shift() -> None:
    v1_collapsed = (
        "<table>"
        "<tr><td>Metric</td><td>Q1 Q2</td></tr>"
        "<tr><td>Alpha</td><td>10 20</td></tr>"
        "<tr><td>Beta</td><td>30</td></tr>"
        "<tr><td>Gamma</td><td>40 50</td></tr>"
        "</table>"
    )
    # Un-collapsing Q1/Q2 into two columns creates 1 legitimate empty cell on Beta row (delta_empty_cells = +1)
    cand_uncollapsed_same_rows = (
        "<table>"
        "<tr><td>Metric</td><td>Q1</td><td>Q2</td></tr>"
        "<tr><td>Alpha</td><td>10</td><td>20</td></tr>"
        "<tr><td>Beta</td><td>30</td><td></td></tr>"
        "<tr><td>Gamma</td><td>40</td><td>50</td></tr>"
        "</table>"
    )
    # Row-shifted candidate (4 -> 5 rows) MUST be rejected!
    cand_row_shifted = (
        "<table>"
        "<tr><td>Metric</td><td>Q1</td><td>Q2</td></tr>"
        "<tr><td>Alpha</td><td>10</td><td>20</td></tr>"
        "<tr><td>Beta</td><td>30</td><td></td></tr>"
        "<tr><td>Gamma</td><td>40</td><td>50</td></tr>"
        "<tr><td>Extra</td><td></td><td></td></tr>"
        "</table>"
    )
    vis_uncollapse = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.55,
        "cand_rb": 0.68,
        "rb_delta": 0.13,
        "v1_topo": 0.34,
        "cand_topo": 0.72,
        "delta_topo": 0.38,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_col_collapse": True,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }

    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1_collapsed, cand_uncollapsed_same_rows, n_agree=2, vis_metrics=vis_uncollapse
    )
    assert ok and why == "ACCEPT_V149_G2_A2_VISUAL_UNCOLLAPSE"

    # Row-shift trap MUST be rejected!
    ok_shift, why_shift, _ = evaluate_v148_table_candidate_gate(
        v1_collapsed, cand_row_shifted, n_agree=2, vis_metrics=vis_uncollapse
    )
    assert not ok_shift and why_shift == "reject_G2_empty_cell_inflation"

    # Disabling the flag reverts to strict G2 rejection
    ok_off, why_off, _ = evaluate_v148_table_candidate_gate(
        v1_collapsed,
        cand_uncollapsed_same_rows,
        n_agree=2,
        vis_metrics=vis_uncollapse,
        enable_visual_uncollapse=False,
    )
    assert not ok_off and why_off == "reject_G2_empty_cell_inflation"


# ---------------------------------------------------------------------------
# 3. General Physical Table Weapon (b): 3-View Consensus Missing Header Row Recovery
# ---------------------------------------------------------------------------


def test_weapon_b_header_row_recovery_wired_and_rejects_banner_and_prose_dup() -> None:
    v1_missing_hdr = (
        "<table>"
        "<tr><td>North</td><td>100</td><td>200</td><td>300</td></tr>"
        "<tr><td>South</td><td>110</td><td>210</td><td>310</td></tr>"
        "<tr><td>West</td><td>120</td><td>220</td><td>320</td></tr>"
        "</table>"
    )
    cand_with_hdr = (
        "<table>"
        "<tr><th>Region</th><th>Q1</th><th>Q2</th><th></th></tr>"
        "<tr><td>North</td><td>100</td><td>200</td><td>300</td></tr>"
        "<tr><td>South</td><td>110</td><td>210</td><td>310</td></tr>"
        "<tr><td>West</td><td>120</td><td>220</td><td>320</td></tr>"
        "</table>"
    )
    cand_single_cell_banner = (
        "<table>"
        '<tr><td colspan="4">Quarterly Regional Sales</td></tr>'
        "<tr><td>North</td><td>100</td><td>200</td><td>300</td></tr>"
        "<tr><td>South</td><td>110</td><td>210</td><td>310</td></tr>"
        "<tr><td>West</td><td>120</td><td>220</td><td>320</td></tr>"
        "</table>"
    )
    cand_one_nonempty_padded = (
        "<table>"
        "<tr><td>Quarterly Summary</td><td></td><td></td><td></td></tr>"
        "<tr><td>North</td><td>100</td><td>200</td><td>300</td></tr>"
        "<tr><td>South</td><td>110</td><td>210</td><td>310</td></tr>"
        "<tr><td>West</td><td>120</td><td>220</td><td>320</td></tr>"
        "</table>"
    )
    vis_hdr = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.58,
        "cand_rb": 0.65,
        "rb_delta": 0.07,
        "v1_topo": 0.56,
        "cand_topo": 0.64,
        "delta_topo": 0.08,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }

    ok, why, _ = evaluate_v148_table_candidate_gate(
        v1_missing_hdr, cand_with_hdr, n_agree=3, vis_metrics=vis_hdr
    )
    assert ok and why == "ACCEPT_V149c_HEADER_ROW_RECOVERY"

    # Fewer than 3 agreeing views MUST reject
    ok_2v, _, _ = evaluate_v148_table_candidate_gate(
        v1_missing_hdr, cand_with_hdr, n_agree=2, vis_metrics=vis_hdr
    )
    assert not ok_2v

    # Single-cell banner MUST reject
    ok_banner, why_banner, _ = evaluate_v148_table_candidate_gate(
        v1_missing_hdr, cand_single_cell_banner, n_agree=3, vis_metrics=vis_hdr
    )
    assert not ok_banner and why_banner == "reject_G4_external_caption_pull"

    # 4-cell row with only 1 non-empty cell MUST reject (< 2 non-empty cells)
    ok_1cell, _, _ = evaluate_v148_table_candidate_gate(
        v1_missing_hdr, cand_one_nonempty_padded, n_agree=3, vis_metrics=vis_hdr
    )
    assert not ok_1cell

    # Duplicating surrounding prose MUST reject
    ok_dup, why_dup, _ = evaluate_v148_table_candidate_gate(
        v1_missing_hdr,
        cand_with_hdr,
        n_agree=3,
        ctx_before="Region Q1 Q2",
        vis_metrics=vis_hdr,
    )
    assert not ok_dup and why_dup == "reject_G4_external_caption_pull"

    # Disabling flag cleanly blocks recovery
    ok_off, _, _ = evaluate_v148_table_candidate_gate(
        v1_missing_hdr,
        cand_with_hdr,
        n_agree=3,
        vis_metrics=vis_hdr,
        enable_header_row_recovery=False,
    )
    assert not ok_off


# ---------------------------------------------------------------------------
# 4. General Physical Table Weapon (c): De-Tabulated Compact Grid In-Place Recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_weapon_c_detabulated_compact_grid_recovery_with_formula_and_table_locks() -> None:
    existing_tbl = "<table><tr><td>Existing</td><td>10</td></tr><tr><td>Keep</td><td>20</td></tr></table>"
    formula_span = "$$ E = mc^2 + 1 $$"
    md = (
        f"{formula_span}\n\n"
        f"{existing_tbl}\n\n"
        "Opening paragraph before compact grid.\n\n"
        "South West North East\n"
        "1S Pass 2S Pass\n"
        "4S Pass Pass Pass\n\n"
        "Closing paragraph after compact grid."
    )
    recovered_grid_html = (
        "<table>"
        "<tr><td>South</td><td>West</td><td>North</td><td>East</td></tr>"
        "<tr><td>1S</td><td>Pass</td><td>2S</td><td>Pass</td></tr>"
        "<tr><td>4S</td><td>Pass</td><td>Pass</td><td>Pass</td></tr>"
        "</table>"
    )

    page = Image.new("RGB", (1000, 1400), (255, 255, 255))
    layout = LayoutPageResult(
        blocks=[
            _rect_block("table", 50, 120, 900, 320, confidence=0.92, rank=0),
            _rect_block("table", 50, 500, 900, 760, confidence=0.91, rank=1),
        ],
        image_width=1000,
        image_height=1400,
    )

    call_idx = 0

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int, **_kw: Any) -> str:
        nonlocal call_idx
        call_idx += 1
        return existing_tbl if call_idx == 1 else recovered_grid_html

    events: list[dict[str, Any]] = []
    out_md, calls, rec_idxs = await run_v150_detabulated_compact_grid_recovery(
        page, md, layout, fake_vlm, events
    )
    page.close()

    assert calls == 2
    assert rec_idxs == {1}
    assert any(e.get("pillar") == "v150_detabulated_compact_grid_recovery" and e.get("accepted") for e in events)
    # Existing table is 100% byte-identical and first; recovered grid is second
    out_tables = extract_tables_verbatim(out_md)
    assert len(out_tables) == 2
    assert out_tables[0] == existing_tbl
    assert "<td>South</td><td>West</td>" in out_tables[1]
    # FormulaLock 100% preserved
    assert extract_display_formulas_verbatim(out_md) == [formula_span]
    assert "Opening paragraph before compact grid." in out_md
    assert "Closing paragraph after compact grid." in out_md


# ---------------------------------------------------------------------------
# 5. Uncapped W1 Direct Unlock Audit (Zero Arbitrary Page/Table Cap)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_w1_renderback_table_rescue_scans_all_suspicious_tables_uncapped() -> None:
    """Confirm 8 suspicious tables on a single page are ALL scanned & rescued with zero cap."""
    n_tables = 8
    v1_parts: list[str] = []
    blocks: list[PPDocLayoutV4Block] = []
    for i in range(n_tables):
        v1_parts.append(
            f"<table><tr><td>T{i}</td><td>A B</td></tr>"
            f"<tr><td>R1</td><td>{i}1 {i}2</td></tr>"
            f"<tr><td>R2</td><td>{i}3 {i}4</td></tr></table>"
        )
        blocks.append(_rect_block("table", 40, 40 + i * 160, 920, 160 + i * 160, confidence=0.95, rank=i))
    md = "\n\n".join(v1_parts)
    page = Image.new("RGB", (1000, 1500), (255, 255, 255))
    layout = LayoutPageResult(blocks=blocks, image_width=1000, image_height=1500)

    def _fixed_html(idx: int) -> str:
        return (
            f"<table><tr><td>T{idx}</td><td>A</td><td>B</td></tr>"
            f"<tr><td>R1</td><td>{idx}1</td><td>{idx}2</td></tr>"
            f"<tr><td>R2</td><td>{idx}3</td><td>{idx}4</td></tr></table>"
        )

    vlm_calls_by_table = 0

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int, **_kw: Any) -> str:
        nonlocal vlm_calls_by_table
        tbl_idx = vlm_calls_by_table // 4
        vlm_calls_by_table += 1
        return _fixed_html(tbl_idx)

    def fake_scorer(crop: Image.Image, v1_html: str, cands: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c in cands:
            improved = "<td>B</td>" in c
            out.append(
                {
                    "rb_available": True,
                    "topo_available": True,
                    "v1_rb": 0.52,
                    "cand_rb": 0.78 if improved else 0.52,
                    "rb_delta": 0.26 if improved else 0.0,
                    "v1_topo": 0.44,
                    "cand_topo": 0.78 if improved else 0.44,
                    "delta_topo": 0.34 if improved else 0.0,
                    "v1_hyb": 0.34,
                    "v1_struct_factor": 1.0,
                    "cand_struct_factor": 1.0,
                    "v1_col_collapse": False,
                    "cand_col_collapse": False,
                    "cand_span_balance_ok": True,
                }
            )
        return out

    events: list[dict[str, Any]] = []
    out_md, calls = await run_v150_renderback_table_rescue(
        page, md, layout, fake_vlm, events, table_visual_scorer=fake_scorer
    )
    page.close()

    assert calls == n_tables * 4
    accepted = [e for e in events if e.get("pillar") == "v150_renderback_bestof4_table" and e.get("accepted")]
    assert len(accepted) == n_tables
    for i in range(n_tables):
        assert f"<td>T{i}</td><td>A</td><td>B</td>" in out_md


# ---------------------------------------------------------------------------
# 6. Text Precision Rescue: Q1a/Q1b Blurry Scan + Crisp-PDF Veto + Locks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_q1_blurry_scan_trigger_crisp_pdf_veto_and_table_formula_locks() -> None:
    # 1) Blurry scan triggers Q1a; crisp digital PDF is vetoed with 0% FP
    blur_img, blur_blocks = _make_blurry_scan_image()
    blur_norm = normalize_layout_blocks(blur_blocks, blur_img.width, blur_img.height)
    opt_blur = compute_optical_stats(np.asarray(blur_img, dtype=np.uint8), blur_norm)
    q1_ok, q1_why = classify_q1_blurry_scan(opt_blur, n_v1_tables=0, n_cols=1, n_v1_formulas=0)
    assert q1_ok and q1_why.startswith("q1a_")

    # Formula veto on Q1
    q1_fm_ok, q1_fm_why = classify_q1_blurry_scan(opt_blur, n_v1_tables=0, n_cols=1, n_v1_formulas=1)
    assert not q1_fm_ok and q1_fm_why == "display_formula_lock_veto"

    # Crisp born-digital PDF MUST be vetoed
    crisp_img, crisp_blocks = _make_crisp_digital_pdf_image()
    crisp_norm = normalize_layout_blocks(crisp_blocks, crisp_img.width, crisp_img.height)
    opt_crisp = compute_optical_stats(np.asarray(crisp_img, dtype=np.uint8), crisp_norm)
    assert opt_crisp.is_born_digital_crisp is True
    crisp_ok, crisp_why = classify_q1_blurry_scan(opt_crisp, n_v1_tables=0, n_cols=1, n_v1_formulas=0)
    assert not crisp_ok and crisp_why == "crisp_born_digital_veto"
    crisp_img.close()

    # 2) Q1b table-locked prose splice preserves exact v1 <table> bytes even if VLM alters table HTML
    orig_tbl = "<table><tr><td>Year</td><td>2024</td></tr><tr><td>Rev</td><td>500</td></tr></table>"
    mutated_tbl = "<table><tr><td>Year</td><td>9999</td></tr></table>"
    v1_md = (
        "Archival financial summary report for fiscal year 2024 covering regional operating performance.\n\n"
        f"{orig_tbl}\n\n"
        "Closing auditor notes on the archival document scan confirm all figures remain consistent."
    )
    cand_raw = (
        "Archival financial summary report for fiscal year 2024 covering regional operating performance clearly.\n\n"
        f"{mutated_tbl}\n\n"
        "Closing auditor notes on the archival document scan confirm all figures remain consistent today."
    )
    spliced, sp_why = splice_prose_with_table_lock(v1_md, cand_raw)
    assert spliced is not None and sp_why == "spliced_ok"
    assert extract_tables_verbatim(spliced) == [orig_tbl]
    ok_q1b, dec_q1b, _ = verify_q1_blurry_acceptance(v1_md, spliced, allow_table_locked_splice=True)
    assert ok_q1b and dec_q1b == "accept_q1_non_shrinking"
    lock_ok, _ = verify_v150_markdown_locks(v1_md, spliced, lock_tables=True, lock_formulas=True)
    assert lock_ok

    # 3) Q1 single-column block_growth <= 1.25x veto (min orig + 6)
    base_paras = "\n\n".join(f"Paragraph {i} contains clean readable archival text content." for i in range(20))
    frag_paras = "\n\n".join(f"Paragraph {i} contains clean\n\nreadable archival text content." for i in range(20))
    ok_frag, why_frag, _ = verify_q1_blurry_acceptance(base_paras, frag_paras)
    assert not ok_frag and why_frag == "block_fragmentation_veto"

    # 4) Q1 rejects newly injected $$...$$ formula
    ok_fm_inj, why_fm_inj, _ = verify_q1_blurry_acceptance(
        "Archival summary paragraph text here.",
        "Archival summary paragraph text here.\n\n$$ x = 1 $$",
    )
    assert not ok_fm_inj and why_fm_inj == "display_formula_lock_violation"
    blur_img.close()


@pytest.mark.asyncio
async def test_text_precision_rescue_graceful_noop_without_opencv_or_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blur_img, blur_blocks = _make_blurry_scan_image()
    layout = LayoutPageResult(blocks=blur_blocks, image_width=blur_img.width, image_height=blur_img.height)
    md = "Single paragraph on a blurry page."

    async def fail_if_called(*_a: Any, **_k: Any) -> str:
        raise AssertionError("VLM must not be called when OpenCV or layout is unavailable")

    events: list[dict[str, Any]] = []
    # Without layout -> 0 calls
    out1, c1 = await run_text_precision_rescue(blur_img, md, None, fail_if_called, events, default_prompt="p")
    assert out1 == md and c1 == 0

    # Without OpenCV -> 0 VLM calls
    monkeypatch.setattr(tpr, "cv2", None)
    out2, c2 = await run_text_precision_rescue(blur_img, md, layout, fail_if_called, events, default_prompt="p")
    assert out2 == md and c2 == 0
    blur_img.close()


# ---------------------------------------------------------------------------
# 7. Text Precision Rescue: Q2 Column-Aware `1.25 * n_cols` Guard & CJK-in-`$$` Veto
# ---------------------------------------------------------------------------


def test_q2_column_aware_block_growth_guard_and_cjk_formula_veto() -> None:
    # Column ceiling checks: Q1 (1 col -> 1.25x), Q2 (2 col -> 2.50x), Q2 (3 col -> 3.75x)
    assert max_allowed_block_count(14, n_cols=1) == 20
    assert max_allowed_block_count(14, n_cols=2) == 35
    assert max_allowed_block_count(14, n_cols=3) == 52

    # Build 14 glued 2-column glossary blocks (left + right glued on same paragraph)
    v1_blocks = [
        f"alpha{i} definition left column entry {i} | omega{i} definition right column entry {i}"
        for i in range(14)
    ]
    v1_md = "\n\n".join(v1_blocks)

    # 1) Legitimate 2-column un-gluing: 14 -> 26 blocks (1.86x <= 2.50x) MUST PASS!
    cand_unglued_26 = "\n\n".join(
        [f"alpha{i} definition left column entry {i}" for i in range(12)]
        + [f"omega{i} definition right column entry {i}" for i in range(12)]
        + [
            "alpha12 definition left column entry 12 | omega12 definition right column entry 12",
            "alpha13 definition left column entry 13 | omega13 definition right column entry 13",
        ]
    )
    ok_2col, dec_2col, m_2col = verify_q2_multicol_acceptance(v1_md, cand_unglued_26, is_collapse=True, n_cols=2)
    assert ok_2col and dec_2col == "accept_q2_pathA_strict_pres"
    assert m_2col["orig_blocks"] == 14.0 and m_2col["cand_blocks"] == 26.0

    # 2) Catastrophic fragmentation: 14 -> 197 blocks (14.07x > 2.50x) MUST BE REJECTED!
    frag_tokens = [tok for blk in v1_blocks for tok in blk.split()]
    # Ensure >= 197 blocks
    cand_frag_197 = "\n\n".join(frag_tokens + ["."] * max(0, 197 - len(frag_tokens)))
    ok_frag, dec_frag, m_frag = verify_q2_multicol_acceptance(v1_md, cand_frag_197, is_collapse=True, n_cols=2)
    assert not ok_frag and dec_frag == "block_fragmentation_veto"
    assert m_frag["cand_blocks"] >= 197.0

    # 3) 3-column ceiling (3.75x): 14 -> 45 blocks (3.21x) allowed under n_cols=3, rejected under n_cols=2
    cand_45 = "\n\n".join(
        [f"alpha{i} definition" for i in range(14)]
        + [f"left column entry {i}" for i in range(14)]
        + [f"omega{i} definition right column entry {i}" for i in range(14)]
        + ["|", "|", "|"]
    )
    ok_3col, _, _ = verify_q2_multicol_acceptance(v1_md, cand_45, is_collapse=True, n_cols=3)
    ok_2col_over, dec_2col_over, _ = verify_q2_multicol_acceptance(v1_md, cand_45, is_collapse=True, n_cols=2)
    assert ok_3col is True
    assert not ok_2col_over and dec_2col_over == "block_fragmentation_veto"

    # 4) Zero CJK-inside-$$ overwrap veto
    cand_cjk_math = v1_md.replace("alpha0 definition left column entry 0", "$$ 中文段落被误包入公式 $$ alpha0 definition left column entry 0")
    ok_cjk, dec_cjk, _ = verify_q2_multicol_acceptance(v1_md, cand_cjk_math, is_collapse=True, n_cols=2)
    assert not ok_cjk and dec_cjk == "cjk_display_math_overwrap_veto"

    # 5) Byte-exact FormulaLock in Q2: mutating a formula fails; preserving formula byte-exact passes
    v1_with_fm = "Column A intro text.\n\n$$ a^2 + b^2 = c^2 $$\n\nColumn B follow-up text."
    cand_fm_mutated = "Column A intro text.\n\n$$ a^2 + b^2 = d^2 $$\n\nColumn B follow-up text."
    cand_fm_kept = "Column B follow-up text.\n\nColumn A intro text.\n\n$$ a^2 + b^2 = c^2 $$"
    ok_mut, dec_mut, _ = verify_q2_multicol_acceptance(v1_with_fm, cand_fm_mutated, is_collapse=True, n_cols=2)
    assert not ok_mut and dec_mut == "formula_lock_violation"
    ok_kept, _, _ = verify_q2_multicol_acceptance(v1_with_fm, cand_fm_kept, is_collapse=True, n_cols=2)
    assert ok_kept


@pytest.mark.asyncio
async def test_q2_xycut_trigger_and_engine_ordering_before_prose_rejoin() -> None:
    """Verify Q2 triggers on clean 2-column gutter collapse and executes before ProseRejoin v2."""
    w, h = 1200, 1600
    blocks: list[PPDocLayoutV4Block] = []
    # 12 blocks in left column + 12 blocks in right column (24 col_blocks, 2 clean non-overlapping columns)
    for i in range(12):
        y0 = 100 + i * 115
        y1 = y0 + 85
        blocks.append(_rect_block("text", 60, y0, 540, y1, confidence=0.95, rank=i))
        blocks.append(_rect_block("text", 660, y0, 1140, y1, confidence=0.95, rank=12 + i))

    # Stage-1 collapsed 24 blocks into 8 paragraphs (para_to_pp_ratio = 8/24 = 0.33 <= 0.68)
    v1_md = "\n\n".join(
        [
            "For everyday users of the platform, this policy shift in column zero may, with luck, usher in\n\n"
            "more competition and more choice across the regional market.",
            "Right column paragraph zero discusses market structure.",
            "Left column paragraph one covers revenue growth.",
            "Right column paragraph one covers operating margin.",
            "Left column paragraph two reviews capital spending.",
            "Right column paragraph two reviews quarterly cash flow.",
            "Left column paragraph three summarizes key risks.",
            "Right column paragraph three concludes the outlook.",
        ]
    )
    norm_blocks = normalize_layout_blocks(blocks, w, h)
    sig, cols = compute_layout_signals(v1_md, norm_blocks, w, h)
    plan = build_xycut_crop_plan(norm_blocks, cols, w, h)
    assert sig.n_cols == 2 and len(plan) == 2 and max_crop_overlap_fraction(plan) <= 0.08
    q2_ok, q2_why = classify_q2_multicol(sig, n_crops=len(plan), max_overlap=max_crop_overlap_fraction(plan))
    assert q2_ok and q2_why == "cross_column_gutter_collapse"

    # End-to-end inside AdaptiveHybrid1p5Engine: Stage-1 -> Q2 XY-Cut -> ProseRejoin v2!
    page = Image.new("RGB", (w, h), (255, 255, 255))
    det = _StubLayoutDetector(blocks, w, h)
    crop_idx = 0

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int, **_kw: Any) -> str:
        nonlocal crop_idx
        if crop_idx == 0:
            crop_idx += 1
            return v1_md
        if crop_idx == 1:
            crop_idx += 1
            return (
                "For everyday users of the platform, this policy shift in column zero may, with luck, usher in\n\n"
                "more competition and more choice across the regional market.\n\n"
                "Left column paragraph one covers revenue growth.\n\n"
                "Left column paragraph two reviews capital spending.\n\n"
                "Left column paragraph three summarizes key risks."
            )
        crop_idx += 1
        return (
            "Right column paragraph zero discusses market structure.\n\n"
            "Right column paragraph one covers operating margin.\n\n"
            "Right column paragraph two reviews quarterly cash flow.\n\n"
            "Right column paragraph three concludes the outlook."
        )

    engine = AdaptiveHybrid1p5Engine(fake_vlm, layout_detector=det, config=AdaptiveHybridConfig())
    res = await engine.process_page(page)
    page.close()

    pillars = [e.get("pillar") for e in res.events if e.get("accepted")]
    assert "text_precision_rescue_q2_multicol" in pillars
    assert "v150_prose_rejoin_v2" in pillars
    assert pillars.index("text_precision_rescue_q2_multicol") < pillars.index("v150_prose_rejoin_v2")
    # ProseRejoin v2 joined the broken lowercase continuation after Q2 reordered columns!
    assert "usher in more competition and more choice across the regional market." in res.markdown
    assert res.markdown.index("Left column paragraph three") < res.markdown.index("Right column paragraph zero")


# ---------------------------------------------------------------------------
# 8. Pure-CPU 0-VLM Deterministic Two-Column De-Interleaving & Hygiene
# ---------------------------------------------------------------------------


def test_deterministic_two_column_deinterleave_numbered_alpha_dollar_and_formula_multiset() -> None:
    # 1) stride_numbered_para_group with attached display formulas + locked <table> barrier
    locked_tbl = "<table><tr><td>Section</td><td>Points</td></tr><tr><td>A</td><td>100</td></tr></table>"
    interleaved_numbered = "\n\n".join(
        [
            locked_tbl,
            "1. Compute the first integral:",
            "$$ I_1 = \\int_0^1 x\\,dx $$",
            "5. Compute the fifth integral:",
            "$$ I_5 = \\int_0^1 x^5\\,dx $$",
            "2. Compute the second integral:",
            "$$ I_2 = \\int_0^1 x^2\\,dx $$",
            "6. Compute the sixth integral:",
            "$$ I_6 = \\int_0^1 x^6\\,dx $$",
            "3. Compute the third integral:",
            "$$ I_3 = \\int_0^1 x^3\\,dx $$",
            "7. Compute the seventh integral:",
            "$$ I_7 = \\int_0^1 x^7\\,dx $$",
            "4. Compute the fourth integral:",
            "$$ I_4 = \\int_0^1 x^4\\,dx $$",
            "8. Compute the eighth integral:",
            "$$ I_8 = \\int_0^1 x^8\\,dx $$",
        ]
    )
    fixed_num, num_info = reorder_stride_numbered_blocks(interleaved_numbered, n_cols=2)
    assert num_info is not None and num_info["rule"] == "stride_numbered_para_group"
    # Verify exact ascending order 1..8 with each formula staying attached to its item
    positions = [fixed_num.index(f"{k}. Compute") for k in range(1, 9)]
    assert positions == sorted(positions)
    assert fixed_num.index("$$ I_1") < fixed_num.index("2. Compute") < fixed_num.index("$$ I_2")
    # Strict TableLock + 100% display-formula multiset conservation!
    assert extract_tables_verbatim(fixed_num) == [locked_tbl]
    assert collections.Counter(extract_display_formulas_verbatim(fixed_num)) == collections.Counter(
        extract_display_formulas_verbatim(interleaved_numbered)
    )

    # 2) stride_numbered_multiline
    interleaved_multi = (
        "01. First item text\n03. Third item text\n05. Fifth item text\n\n"
        "02. Second item text\n04. Fourth item text\n06. Sixth item text"
    )
    fixed_multi, multi_info = reorder_stride_numbered_blocks(interleaved_multi, n_cols=2)
    assert multi_info is not None and multi_info["rule"] == "stride_numbered_multiline"
    multi_pos = [fixed_multi.index(f"0{k}.") for k in range(1, 7)]
    assert multi_pos == sorted(multi_pos)

    # 3) alpha_2col_deinterleave with attached POS continuations
    left_words = [
        ("abandon", "vt. leave completely"),
        ("ability", "n. skill or power"),
        ("absorb", "vt. soak up liquid"),
        ("accent", "n. regional pronunciation"),
        ("accept", "vt. agree to receive"),
        ("access", "n. means of entry"),
    ]
    right_words = [
        ("marble", "n. polished stone"),
        ("margin", "n. outer edge"),
        ("market", "n. trading venue"),
        ("master", "n. skilled expert"),
        ("matter", "n. physical substance"),
        ("meadow", "n. grassy field"),
    ]
    interleaved_gloss_blocks: list[str] = []
    for (lw, ldef), (rw, rdef) in zip(left_words, right_words, strict=True):
        interleaved_gloss_blocks.extend([lw, ldef, rw, rdef])
    interleaved_gloss = "\n\n".join(interleaved_gloss_blocks)
    fixed_gloss, gloss_info = deinterleave_alpha_two_column_glossary(interleaved_gloss, n_cols=2)
    assert gloss_info is not None and gloss_info["rule"] == "alpha_2col_deinterleave"
    assert fixed_gloss.index("access") < fixed_gloss.index("marble")
    assert fixed_gloss.index("abandon\n\nvt. leave completely") < fixed_gloss.index("ability")

    # 4) fix_escaped_closing_inline_dollar strictly outside <table> and $$...$$
    raw_dollar_md = (
        f"{locked_tbl}\n\n"
        "$a_1 + b_1 = c_1\\$\n\n"
        "$$ x_0 = 1 \\$$"
    )
    fixed_dollar_md, hyg_rules = apply_deterministic_prose_hygiene(raw_dollar_md)
    assert "fix_escaped_closing_inline_dollar" in hyg_rules
    assert "$a_1 + b_1 = c_1$" in fixed_dollar_md
    assert extract_tables_verbatim(fixed_dollar_md) == [locked_tbl]

    # Full run_deterministic_two_column_deinterleave smoke check
    combined_md, comb_info = run_deterministic_two_column_deinterleave(interleaved_numbered, n_cols=2)
    assert comb_info["changed"] is True and comb_info["ro_fixed"] is True
    assert collections.Counter(extract_display_formulas_verbatim(combined_md)) == collections.Counter(
        extract_display_formulas_verbatim(interleaved_numbered)
    )


@pytest.mark.asyncio
async def test_deterministic_deinterleave_short_circuits_q2_zero_vlm_calls() -> None:
    """When pure-CPU deterministic de-interleaving fixes 2-col order, Q2 makes 0 VLM calls."""
    w, h = 1200, 1600
    blocks: list[PPDocLayoutV4Block] = []
    for i in range(12):
        y0 = 100 + i * 115
        y1 = y0 + 85
        blocks.append(_rect_block("text", 60, y0, 540, y1, confidence=0.95, rank=i))
        blocks.append(_rect_block("text", 660, y0, 1140, y1, confidence=0.95, rank=12 + i))
    layout = LayoutPageResult(blocks=blocks, image_width=w, image_height=h)

    md = "\n\n".join(
        [
            "1. Question one",
            "5. Question five",
            "2. Question two",
            "6. Question six",
            "3. Question three",
            "7. Question seven",
            "4. Question four",
            "8. Question eight",
        ]
    )

    async def fail_vlm(*_a: Any, **_k: Any) -> str:
        raise AssertionError("VLM must NOT be called once deterministic 2-col de-interleave fixes order")

    page = Image.new("RGB", (w, h), (255, 255, 255))
    events: list[dict[str, Any]] = []
    out_md, calls = await run_text_precision_rescue(page, md, layout, fail_vlm, events, default_prompt="p")
    page.close()

    assert calls == 0
    assert any(e.get("pillar") == "text_precision_deterministic_deinterleave" and e.get("ro_fixed") for e in events)
    assert [out_md.index(f"{k}. Question") for k in range(1, 9)] == sorted(
        out_md.index(f"{k}. Question") for k in range(1, 9)
    )


# ---------------------------------------------------------------------------
# 9. Strict Negative Rules Exclusion & Open-Source Hygiene Audit
# ---------------------------------------------------------------------------


def test_strict_negative_rules_excluded_and_full_hygiene_audit() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    pipeline_src = (repo_root / "src" / "uzhi_ocr_luma" / "zero_lora_v150_pipeline.py").read_text(encoding="utf-8").lower()
    tpr_src = (repo_root / "src" / "uzhi_ocr_luma" / "text_precision_rescue.py").read_text(encoding="utf-8").lower()

    # Strictly excluded narrow/negative rules MUST remain 0% active
    for forbidden_rule in (
        "accept_v149_h6_strong_double_visual",
        "p5_derule",
        "phantom_empty_tr",
        "det_quad_minus_rb",
        "armi_short_block_guard",
        "dedup_large_numeric",
        "zl3",
        "zl5",
        "w4m1",
        "classify_q3_bare_latex",
    ):
        assert forbidden_rule not in pipeline_src, f"Forbidden rule {forbidden_rule!r} found in zero_lora_v150_pipeline.py"
        assert forbidden_rule not in tpr_src, f"Forbidden rule {forbidden_rule!r} found in text_precision_rescue.py"

    # Zero internal paths, codenames, or version soup in public docs & source comments
    hygiene_re = re.compile(
        r"(?:/data0|/data2|/storage/uzhi-ai|host4090|dev-94|dev94|ortho90|rocket[XE]|"
        r"\bzl3\b|\bzl5\b|\bw4m1\b|v1\.0\.1|v1\.3\.[0-9]|v1\.4\+|v1\.4\.[0-9]|v1\.5\.[0-9])",
        re.IGNORECASE,
    )
    public_files = [
        repo_root / "README.md",
        repo_root / "README_zh-CN.md",
        repo_root / "MODEL_CARD.md",
        repo_root / "CHANGELOG.md",
        *sorted((repo_root / "docs").rglob("*")),
        *sorted((repo_root / "scripts").glob("*.py")),
        *sorted((repo_root / "scripts").glob("*.sh")),
        *sorted((repo_root / "src" / "uzhi_ocr_luma").glob("*.py")),
    ]
    for path in public_files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        m = hygiene_re.search(text)
        assert m is None, f"Hygiene violation {m.group(0)!r} found in {path.relative_to(repo_root)}"


def test_p9c_numeric_cell_spacing_fix_and_prose_preservation() -> None:
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_table_html_p9c

    html = (
        "<table>"
        "<tr><td>项目</td><td>187, 981, 372. 95</td><td>3, 622, 889, 059. 62</td><td>12. 50%</td></tr>"
        "<tr><td>1, 2, 3</td><td>Note: 1, 200 items</td><td>$1, 200. 00$</td><td>(45, 678. 90)</td></tr>"
        "<tr><td>持续经营净利润</td><td>-230079786:31</td><td>-230,079,786.31</td><td>-230079786，31</td></tr>"
        "</table>"
    )
    out, rules = normalize_table_html_p9c(html)
    assert "p9c_numeric_cell_spacing_fix" in rules
    assert "<td>187,981,372.95</td>" in out
    assert "<td>3,622,889,059.62</td>" in out
    assert "<td>12.50%</td>" in out
    assert "<td>(45,678.90)</td>" in out
    # Comma lists, prose, LaTeX, and source-document audit typos (colon / CJK comma) must stay verbatim
    assert "<td>1, 2, 3</td>" in out
    assert "<td>Note: 1, 200 items</td>" in out
    assert "<td>$1, 200. 00$</td>" in out
    assert "<td>-230079786:31</td>" in out
    assert "<td>-230,079,786.31</td>" in out
    assert "<td>-230079786，31</td>" in out


def test_stage4b_healthy_view0_early_exit_saves_vlm_calls() -> None:
    import asyncio

    from PIL import Image

    from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
    from uzhi_ocr_luma.zero_lora_v150_pipeline import run_v150_renderback_table_rescue

    img = Image.new("RGB", (800, 600), (255, 255, 255))
    tbl = (
        "<table>"
        "<tr><td>ColA</td><td>ColB</td><td>ColC</td></tr>"
        "<tr><td>100</td><td>200</td><td>300</td></tr>"
        "<tr><td>400</td><td>500</td><td>600</td></tr>"
        "</table>"
    )
    layout = LayoutPageResult(
        blocks=[
            PPDocLayoutV4Block(
                category="table",
                confidence=0.95,
                polygon=((40.0, 40.0), (760.0, 40.0), (760.0, 400.0), (40.0, 400.0)),
            )
        ]
    )
    calls_seen = 0

    async def _fake_vlm(_im: Image.Image, _p: str, _mt: int, **_kw: object) -> str:
        nonlocal calls_seen
        calls_seen += 1
        return tbl

    def _fake_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, object]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.45,
                "cand_rb": 0.45,
                "rb_delta": 0.0,
                "v1_topo": 0.72,
                "delta_topo": 0.0,
                "v1_hyb": 0.50,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
                "cand_span_balance_ok": True,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
            }
            for _ in cands
        ]

    events: list[dict[str, object]] = []
    out_md, n_calls = asyncio.run(
        run_v150_renderback_table_rescue(
            img,
            tbl,
            layout,
            _fake_vlm,
            events,
            table_visual_scorer=_fake_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert out_md == tbl
    assert calls_seen == 1 and n_calls == 1


def test_uvdoc_receives_pre_layout_and_reuses_when_skipped() -> None:
    import asyncio
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
    from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult

    # Textured non-digital image so is_digital_clean returns False
    rng = np.random.default_rng(7)
    arr = rng.integers(140, 220, size=(200, 200, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    layout_calls = 0
    seen_layouts: list[object] = []

    class _FakeDetector:
        def detect(self, _im: Image.Image, conf_threshold: float = 0.3) -> LayoutPageResult:
            nonlocal layout_calls
            layout_calls += 1
            return LayoutPageResult(blocks=[])

    class _FakeDewarper:
        available = True

        def dewarp(self, im: Image.Image, layout_result: object = None) -> tuple[Image.Image, object]:
            seen_layouts.append(layout_result)
            return im, SimpleNamespace(applied=False, backend="skipped", uvdoc_applied=False)

    async def _fake_vlm(_im: Image.Image, _p: str, _mt: int, **_kw: object) -> str:
        return "Hello world"

    cfg = AdaptiveHybridConfig(
        enable_layout_sidecar=True,
        enable_uvdoc_dewarp=True,
        enable_optical_deskew=False,
        enable_flat_field_shadow_restore=False,
        enable_p6_lowres_upscale=False,
        enable_zero_lora_v150_weapons=False,
        enable_prose_rejoin_v2=False,
    )
    eng = AdaptiveHybrid1p5Engine(
        _fake_vlm,
        layout_detector=_FakeDetector(),
        uvdoc_dewarper=_FakeDewarper(),  # type: ignore[arg-type]
        config=cfg,
    )
    res = asyncio.run(eng.process_page(img))
    assert res.markdown == "Hello world"
    assert len(seen_layouts) == 1 and isinstance(seen_layouts[0], LayoutPageResult)
    # Pre-layout reused without re-running layout when UVDoc skipped!
    assert layout_calls == 1


def test_eval_dp_bench_and_eval_real5_scripts(tmp_path: Any) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]

    # Load scripts/eval_dp_bench.py and test schema serialization + CLI
    dp_spec = importlib.util.spec_from_file_location("eval_dp_bench_mod", repo_root / "scripts" / "eval_dp_bench.py")
    assert dp_spec is not None and dp_spec.loader is not None
    dp_mod = importlib.util.module_from_spec(dp_spec)
    dp_spec.loader.exec_module(dp_mod)

    md = (
        "# Title\n\nSome **bold** paragraph.\n\n"
        "<table><tr><td>A</td><td>100</td></tr></table>\n\n"
        '<img src="images/bbox_100_200_500_600.jpg" />\n\nTail text.'
    )
    elems = dp_mod.markdown_to_dpbench_elements(md, 1000.0, 2000.0, strip_md_syntax=True)
    assert [e["category"] for e in elems] == ["Paragraph", "Table", "Figure", "Paragraph"]
    assert "bold" in elems[0]["content"]["text"] and "**" not in elems[0]["content"]["text"]
    assert elems[1]["content"]["html"].startswith("<table>")
    assert elems[2]["coordinates"][0] == {"x": 100.0, "y": 400.0}
    assert elems[2]["coordinates"][2] == {"x": 500.0, "y": 1200.0}
    dp_args = dp_mod.build_parser().parse_args(["--pdfs", str(tmp_path), "--output", str(tmp_path / "out")])
    dp_cfg = dp_mod.resolve_dpbench_config(dp_args)
    assert dp_cfg.pipeline_mode == "adaptive_1p5"
    assert dp_cfg.enable_uvdoc_dewarp is False
    assert dp_cfg.effective_prose_rejoin_v2() is False

    # Load scripts/eval_real5.py and test scenario resolver + CLI
    r5_spec = importlib.util.spec_from_file_location("eval_real5_mod", repo_root / "scripts" / "eval_real5.py")
    assert r5_spec is not None and r5_spec.loader is not None
    r5_mod = importlib.util.module_from_spec(r5_spec)
    r5_spec.loader.exec_module(r5_mod)

    sc_dir = tmp_path / "Real5-OmniDocBench-Scanning"
    sc_dir.mkdir()
    (sc_dir / "sample.png").write_bytes(b"png")
    assert r5_mod.resolve_scenario_images_dir(tmp_path, "Scanning") == sc_dir
    r5_args = r5_mod.build_parser().parse_args(["--dataset-root", str(tmp_path), "--output", str(tmp_path / "r5_out")])
    assert len(r5_args.scenarios) == 5


def test_counting_loop_detection_and_braced_array_formula_norm() -> None:
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import detect_severe_repetition_loop
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_display_formula_p9c

    # Incrementing tail counting loop (e.g. 630..665) must be detected by P1
    topics = (
        "algebraic geometry", "financial audits", "optical scanning", "table structure",
        "symbolic formulas", "reading order", "mobile photography", "archival preservation",
        "layout segmentation", "signal processing", "numerical stability", "document indexing",
    )
    verbs = ("analyzes", "compares", "validates", "benchmarks", "verifies", "measures", "inspects", "evaluates")
    contexts = ("in archival PDFs", "on camera captures", "across multi-column layouts", "for quarterly filings", "with crisp typography")
    prefix = "\n\n".join(
        f"Section {chr(65 + (k % 26))}{k} {verbs[k % len(verbs)]} {topics[k % len(topics)]} "
        f"versus {topics[(k * 5 + 3) % len(topics)]} {contexts[(k * 3) % len(contexts)]} "
        f"(ref {chr(97 + ((k * 7) % 26))}{k * 13})."
        for k in range(32)
    )
    loop_md = prefix + "\n\n" + "\n\n".join(str(i) for i in range(630, 666))
    is_loop, diag = detect_severe_repetition_loop(loop_md)
    assert is_loop is True
    assert diag["tail_count_run"] >= 20

    # Normal short list (1..8) must NOT trigger counting loop
    normal_md = prefix + "\n\n" + "\n\n".join(str(i) for i in range(1, 9))
    is_loop_norm, _ = detect_severe_repetition_loop(normal_md)
    assert is_loop_norm is False

    # Single-column braced equation system -> \begin{aligned}
    eq = r"$$ \left\{\begin{array}{l}x^{2}+y^{2}+z^{2}=4,\\ x^{2}+y^{2}-2x=0\end{array}\right. $$"
    fixed, rules = normalize_display_formula_p9c(eq)
    assert "fm_normalize_braced_array_to_aligned" in rules
    assert r"\left\{\begin{aligned}" in fixed and r"\end{aligned}\right." in fixed

    # Multi-column / piecewise array with `&` must stay untouched
    pw = r"$$ \left\{\begin{array}{ll}x, & x>0\\ -x, & x\le 0\end{array}\right. $$"
    fixed_pw, rules_pw = normalize_display_formula_p9c(pw)
    assert fixed_pw == pw and "fm_normalize_braced_array_to_aligned" not in rules_pw


def test_dark_viewer_inner_sheet_single_edge_and_letterbox() -> None:
    import numpy as np
    from PIL import Image

    from uzhi_ocr_luma.uvdoc_dewarp import UVDocConfig, detect_dark_viewer_inner_sheet

    cfg = UVDocConfig()

    # 1. Off-center screen photo touching right edge with 3 pitch-dark moats (T/B/L)
    arr1 = np.full((512, 288, 3), 20, dtype=np.uint8)
    arr1[60:420, 30:288, :] = 230
    box1, _ = detect_dark_viewer_inner_sheet(Image.fromarray(arr1), config=cfg)
    assert box1 is not None
    assert box1[0] <= 30 and box1[1] <= 60 and box1[2] >= 285 and box1[3] >= 420

    # 2. Fullscreen letterboxed document touching left & right edges with pitch-dark T/B bars
    arr2 = np.full((512, 288, 3), 18, dtype=np.uint8)
    arr2[55:440, 0:288, :] = 235
    box2, _ = detect_dark_viewer_inner_sheet(Image.fromarray(arr2), config=cfg)
    assert box2 is not None
    assert box2[1] <= 55 and box2[3] >= 440

    # 3. Top browser toolbar touching 3 edges (T/L/R) must STILL be rejected
    arr3 = np.full((512, 288, 3), 20, dtype=np.uint8)
    arr3[0:80, 0:288, :] = 230
    box3, _ = detect_dark_viewer_inner_sheet(Image.fromarray(arr3), config=cfg)
    assert box3 is None


@pytest.mark.asyncio
async def test_finish_reason_length_triggers_p1_loop_recovery() -> None:
    from PIL import Image

    from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
    from uzhi_ocr_luma.client import _VLMText

    calls: list[int] = []

    async def fake_vlm(_img: Image.Image, _prompt: str, max_tokens: int) -> str:
        calls.append(max_tokens)
        if len(calls) == 1:
            return _VLMText("Long broadsheet text truncated mid sentence without unclosed", finish_reason="length")
        return _VLMText("Long broadsheet text fully recovered to the end.", finish_reason="stop")

    eng = AdaptiveHybrid1p5Engine(
        fake_vlm,
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=False,
            enable_p6_lowres_upscale=False,
            enable_p1_universal_retry=True,
            enable_zero_lora_v150_weapons=False,
            enable_text_precision_rescue=False,
            enable_prose_rejoin_v2=False,
        ),
    )
    img = Image.new("RGB", (800, 1000), (255, 255, 255))
    res = await eng.process_page(img)
    assert len(calls) == 2
    assert "recovered" in res.markdown
    assert any(
        ev.get("pillar") == "p1_universal_retry" and ev.get("reason") == "length_truncated" and ev.get("accepted") is True
        for ev in res.events
    )


def test_runtime_readiness_preflight_warns_when_sidecar_unconfigured() -> None:
    from uzhi_ocr_luma.client import UzhiOCRLumaClient
    from uzhi_ocr_luma.config import UzhiOCRLumaConfig

    # 1. adaptive_1p5 without --ppdoclayout-v4-onnx must report INACTIVE + actionable download warning
    cfg = UzhiOCRLumaConfig(pipeline_mode="adaptive_1p5", layout_backend="pp_doclayout_v4")
    with UzhiOCRLumaClient(cfg) as client:
        info = client.runtime_readiness()
    assert info["sidecar_active"] is False
    assert info["sidecar_state"] == "INACTIVE"
    assert "sidecar=INACTIVE" in info["status_line"]
    assert any("PaddlePaddle/PP-DocLayoutV4_onnx" in w for w in info["warnings"])

    # 2. pure_1pass should NOT emit misleading 1.5-Stage sidecar warnings
    cfg_1p = UzhiOCRLumaConfig(pipeline_mode="pure_1pass")
    with UzhiOCRLumaClient(cfg_1p) as client_1p:
        info_1p = client_1p.runtime_readiness()
    assert info_1p["warnings"] == []


def test_strip_bbox_img_tags_and_eval_cli_default(tmp_path: pathlib.Path) -> None:
    import importlib.util
    from pathlib import Path as _Path

    from uzhi_ocr_luma.adaptive_hybrid_1p5 import strip_bbox_img_tags
    from uzhi_ocr_luma.config import UzhiOCRLumaConfig

    # SDK default preserves <img bbox> placeholders for figure cropping
    assert UzhiOCRLumaConfig().strip_bbox_imgs is False

    # Pure-CPU strip helper removes bbox img tags cleanly outside code fences & collapses blank lines
    raw_md = (
        "Intro paragraph.\n\n"
        '<img src="images/bbox_10_20_300_400.jpg" />\n\n'
        "Body text.\n\n"
        '```html\n<img src="images/bbox_1_2_3_4.jpg" />\n```\n\n'
        "Outro."
    )
    cleaned, n_removed = strip_bbox_img_tags(raw_md)
    assert n_removed == 1
    assert "bbox_10_20_300_400" not in cleaned
    assert "bbox_1_2_3_4" in cleaned
    assert "\n\n\n" not in cleaned
    assert strip_bbox_img_tags(cleaned) == (cleaned, 0)

    # eval_omnidocbench.py defaults strip_bbox_imgs=True, --keep-bbox-imgs disables it
    repo_root = _Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("eval_omni_bbox", repo_root / "scripts" / "eval_omnidocbench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a_def = mod.build_parser().parse_args(["--images", str(tmp_path), "--output", str(tmp_path / "out")])
    assert mod.resolve_eval_config(a_def).strip_bbox_imgs is True
    a_keep = mod.build_parser().parse_args(
        ["--images", str(tmp_path), "--output", str(tmp_path / "out"), "--keep-bbox-imgs"]
    )
    assert mod.resolve_eval_config(a_keep).strip_bbox_imgs is False


def test_consolidate_short_line_blocks_general_and_idempotent() -> None:
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import consolidate_short_line_blocks

    # 1. Dense 180-entry index must compact cleanly while keeping headings & formulas intact
    lines = ["## Cumulative Index"] + [f"Entry_{i}, 3:{100 + i}" for i in range(180)] + ["$$ E = mc^2 $$"]
    dense_md = "\n\n".join(lines)
    out_md, removed = consolidate_short_line_blocks(dense_md)
    assert removed >= 160
    assert len([b for b in out_md.split("\n\n") if b.strip()]) <= 20
    assert "## Cumulative Index" in out_md and "$$ E = mc^2 $$" in out_md
    # Strictly idempotent
    assert consolidate_short_line_blocks(out_md) == (out_md, 0)

    # 2. Normal 30-block article must stay byte-identical
    normal_md = "\n\n".join(f"Paragraph {i}: normal prose sentence." for i in range(30))
    assert consolidate_short_line_blocks(normal_md) == (normal_md, 0)


def test_general_latex_compile_hygiene_and_div_equation_promotion() -> None:
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
        apply_inline_math_symbol_hygiene,
        promote_standalone_plaintext_div_equations,
    )
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
        is_strictly_balanced_latex_pure,
        normalize_display_formula_p9c,
    )

    # 1. Single-atom \overrightarrow{N} -> \vec{N}
    f1, r1 = normalize_display_formula_p9c(r"$$ \prod_{i=1}^{\overrightarrow{N}} R_i $$")
    assert r"\vec{N}" in f1 and "fm_canonical_single_atom_vec" in r1
    assert normalize_display_formula_p9c(f1) == (f1, [])

    # 2. Orphan extra \right] repaired -> strictly balanced LaTeX
    broken_lr = r"$$ e^{-2t}[\left[h,h\right]\right]_{A}^{\phi_{0}} $$"
    assert is_strictly_balanced_latex_pure(broken_lr[2:-2]) is False
    f2, r2 = normalize_display_formula_p9c(broken_lr)
    assert "fm_remove_orphan_right" in r2
    assert is_strictly_balanced_latex_pure(f2[2:-2]) is True
    assert normalize_display_formula_p9c(f2) == (f2, [])

    # 3. Canonical \Box -> \square, \sqrt[3]\mathrm{x}, {{{X}}}, {\hline ...}
    f3, r3 = normalize_display_formula_p9c(r"$$ \sqrt[3]\mathrm{x} + \Box + {{{a}}} $$")
    assert r"\sqrt[3]{\mathrm{x}}" in f3 and r"\square" in f3 and "{{{" not in f3
    assert "fm_fix_opt_arg_font_braces" in r3 and "fm_box_to_square" in r3
    assert normalize_display_formula_p9c(f3) == (f3, [])

    # 4. Standalone plaintext '=' + '÷' equations promoted outside tables/display math
    notes_md = "### 气温\n\n日平均气温 = 一日内气温观测值之和 ÷ 观测次数\n\n(2) 正常正文。\n\n$\\Box \\div 8 = \\Box$"
    p_md, n_div = promote_standalone_plaintext_div_equations(notes_md)
    assert n_div == 1 and r"$$ 日平均气温 = 一日内气温观测值之和 \div 观测次数 $$" in p_md
    p_md2, n_inl = apply_inline_math_symbol_hygiene(p_md)
    assert n_inl == 1 and r"$\square \div 8 = \square$" in p_md2
    assert promote_standalone_plaintext_div_equations(p_md2) == (p_md2, 0)
    assert apply_inline_math_symbol_hygiene(p_md2) == (p_md2, 0)


def test_p4_rot90_trivial_subscript_not_vetoed_as_severe_latex_strip() -> None:
    from uzhi_ocr_luma.zero_lora_v150_pipeline import evaluate_v150_p4_candidate_gate
    from uzhi_ocr_luma.zero_lora_v150_weapons import has_severe_latex_strip

    orig_tbl = (
        "<table>"
        "<tr><td>Drug</td><td>ED $_{50}$</td><td>ED $_{50}$</td></tr>"
        "<tr><td>A $^{a}$</td><td>1.2</td><td>3.4</td></tr>"
        "<tr><td>B $^{b}$</td><td>5.6</td><td>7.8</td></tr>"
        "</table>"
    )
    cand_tbl = (
        "<table>"
        "<tr><td>Drug</td><td>ED50 (mg)</td><td>ED50 (kg)</td><td>CI</td></tr>"
        "<tr><td>A a</td><td>1.2</td><td>3.4</td><td>0.9</td></tr>"
        "<tr><td>B b</td><td>5.6</td><td>7.8</td><td>0.8</td></tr>"
        "</table>"
    )
    # Default strict check still flags raw $ drop
    assert has_severe_latex_strip(orig_tbl, cand_tbl) is True
    # Trivial-script-aware check ignores bare $_{50}$ / $^{a}$ markers
    assert has_severe_latex_strip(orig_tbl, cand_tbl, ignore_trivial_scripts=True) is False
    # Genuine LaTeX commands (\frac, \alpha) MUST still be caught even with ignore_trivial_scripts=True
    real_math_tbl = r"<table><tr><td>$\frac{a}{b}$</td><td>$\alpha + \beta$</td></tr></table>"
    stripped_math_tbl = "<table><tr><td>a/b</td><td>alpha + beta</td></tr></table>"
    assert has_severe_latex_strip(real_math_tbl, stripped_math_tbl, ignore_trivial_scripts=True) is True

    # P4 upright gate must NOT return reject_v150_latex_strip on trivial $_{50}$/$^{a}$ tables
    vm = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.43,
        "cand_rb": 0.56,
        "rb_delta": 0.13,
        "v1_topo": 0.38,
        "delta_topo": 0.14,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok, why, _ = evaluate_v150_p4_candidate_gate(orig_tbl, cand_tbl, n_agree=3, vis_metrics=vm)
    assert why != "reject_v150_latex_strip"
    assert ok is True


def test_fail_fast_missing_pdflatex_and_sidecar_abort_with_exit_2(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util
    import shutil
    from pathlib import Path as _Path

    from uzhi_ocr_luma.client import UzhiOCRLumaClient
    from uzhi_ocr_luma.config import UzhiOCRLumaConfig

    # 1. Client strict_runtime_deps=True raises RuntimeError when pdflatex is absent
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    cfg = UzhiOCRLumaConfig(pipeline_mode="adaptive_1p5", strict_runtime_deps=True)
    with UzhiOCRLumaClient(cfg) as client:
        rd = client.runtime_readiness()
        assert rd["pdflatex"] is False
        assert "pdflatex" in rd["missing_required"]
        assert rd["strict_ok"] is False
        with pytest.raises(RuntimeError, match="pdflatex"):
            client.assert_runtime_readiness(allow_degraded=False)

    # 2. eval_omnidocbench.py aborts immediately with exit code 2 when pdflatex is missing
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (64, 64), (255, 255, 255)).save(img_dir / "sample.png")
    repo_root = _Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("eval_omni_strict", repo_root / "scripts" / "eval_omnidocbench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(
        [
            "--images",
            str(img_dir),
            "--output",
            str(tmp_path / "out_strict"),
            "--disable-layout-sidecar",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert "pdflatex" in err
    assert "--allow-degraded-env" in err


@pytest.mark.asyncio
async def test_p6_lowres_table_page_keeps_native_stage1_resolution() -> None:
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig

    small_img = Image.new("RGB", (596, 842), (255, 255, 255))
    seen_sizes: list[tuple[int, int]] = []

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int, **_kw: Any) -> str:
        seen_sizes.append(img.size)
        return "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"

    class _FakeTableLayout:
        def detect(self, im: Image.Image, conf_threshold: float = 0.30) -> LayoutPageResult:
            return LayoutPageResult(
                blocks=[
                    PPDocLayoutV4Block(
                        category="table",
                        label="table",
                        confidence=0.98,
                        polygon=[(50, 100), (540, 100), (540, 240), (50, 240)],
                    )
                ],
                image_width=im.width,
                image_height=im.height,
            )

    cfg = AdaptiveHybridConfig(
        enable_p6_lowres_upscale=True,
        disable_p6_pre_upscale_on_tables=True,
        enable_zero_lora_v150_weapons=False,
        enable_prose_rejoin_v2=False,
        enable_text_precision_rescue=False,
    )
    engine = AdaptiveHybrid1p5Engine(fake_vlm, layout_detector=_FakeTableLayout(), config=cfg)
    res = await engine.process_page(small_img)
    small_img.close()
    # First VLM call (Stage-1) MUST stay at native (596, 842), NOT pre-upscaled 3x!
    assert seen_sizes[0] == (596, 842)
    assert not any(e.get("pillar") == "p6_lowres_pre_upscale" for e in res.events)


def test_phase_b_general_formula_and_table_cell_hygiene() -> None:
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import clean_html_table_hygiene
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_display_formula_p9c
    from uzhi_ocr_luma.zero_lora_v150_pipeline import _has_empty_padded_section_rows

    # 1. Derivative prime normalization & >10-col matrix upgrade
    f_prime, r_prime = normalize_display_formula_p9c(
        r"$$ P^{\prime\prime}(x) + f^{\prime}(x)^{2} + \mathrm{{Cl}} $$"
    )
    assert "P''(x)" in f_prime and "f'(x)^{2}" in f_prime and r"\mathrm{Cl}" in f_prime
    assert "fm_canonical_prime" in r_prime and "fm_unwrap_nested_font_braces" in r_prime
    assert normalize_display_formula_p9c(f_prime) == (f_prime, [])

    cols11 = " & ".join(f"a_{i}" for i in range(11))
    f_mat, r_mat = normalize_display_formula_p9c(rf"$$ \begin{{matrix}}{cols11}\end{{matrix}} $$")
    assert r"\begin{array}{ccccccccccc}" in f_mat and "fm_wide_matrix_to_array" in r_mat
    assert normalize_display_formula_p9c(f_mat) == (f_mat, [])

    # 2. Table cell CJK-digit, double-space, inline math hygiene; preserves audit typos verbatim!
    tbl = (
        "<table><tr><td>预计未来 6 个月  上证 50</td><td>$Deviations^{{2}}$ and  $m_0$</td>"
        "<td>-230079786:31</td></tr></table>"
    )
    cleaned, rules = clean_html_table_hygiene(tbl)
    assert "预计未来6 个月 上证50" in cleaned
    assert "$Deviations^{2}$ and $m_{0}$" in cleaned
    assert "-230079786:31" in cleaned
    assert "cell_text_math_hygiene" in rules
    assert clean_html_table_hygiene(cleaned) == (cleaned, [])

    # 3. Empty-padded section-divider detector triggers Stage-3 visual consensus
    fin_tbl = (
        "<table>"
        "<tr><td>指标</td><td>2021</td><td>2022</td><td>2023</td></tr>"
        "<tr><td>成长性</td><td></td><td></td><td></td></tr>"
        "<tr><td>营收增速</td><td>10%</td><td>12%</td><td>15%</td></tr>"
        "<tr><td>净利增速</td><td>8%</td><td>9%</td><td>11%</td></tr>"
        "<tr><td>盈利能力</td><td></td><td></td><td></td></tr>"
        "<tr><td>ROE</td><td>14%</td><td>15%</td><td>16%</td></tr>"
        "</table>"
    )
    assert _has_empty_padded_section_rows(fin_tbl) is True



@pytest.mark.asyncio
async def test_parallel_inpage_multiview_preserves_exact_order_and_overlaps() -> None:
    """Verify Stage-3/4B parallel sub-views genuinely overlap (max_in_flight >= 2) with exact results."""
    import asyncio

    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        run_v14plus_multiview_consensus,
        run_v150_renderback_table_rescue,
    )

    page = Image.new("RGB", (900, 700), (255, 255, 255))
    v1_tbl = (
        "<table>"
        "<tr><td>Item</td><td>Q1 Q2</td></tr>"
        "<tr><td>Rev</td><td>10 20</td></tr>"
        "<tr><td>Net</td><td>30 40</td></tr>"
        "</table>"
    )
    fixed_tbl = (
        "<table>"
        "<tr><td>Item</td><td>Q1</td><td>Q2</td></tr>"
        "<tr><td>Rev</td><td>10</td><td>20</td></tr>"
        "<tr><td>Net</td><td>30</td><td>40</td></tr>"
        "</table>"
    )
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 40, 860, 400, confidence=0.95, rank=0)],
        image_width=900,
        image_height=700,
    )

    in_flight = 0
    max_in_flight = 0

    async def slow_vlm(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return fixed_tbl

    def scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.42,
                "cand_rb": 0.78 if "<td>Q2</td>" in c else 0.42,
                "rb_delta": 0.36 if "<td>Q2</td>" in c else 0.0,
                "v1_topo": 0.35,
                "cand_topo": 0.80 if "<td>Q2</td>" in c else 0.35,
                "delta_topo": 0.45 if "<td>Q2</td>" in c else 0.0,
                "v1_hyb": 0.30,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
                "v1_col_collapse": True,
                "cand_col_collapse": False if "<td>Q2</td>" in c else True,
                "cand_span_balance_ok": True,
            }
            for c in cands
        ]

    # 1. Stage 3 runs v2f + v2h in parallel (max_in_flight >= 2)
    ev3: list[dict[str, Any]] = []
    _out3, c3 = await run_v14plus_multiview_consensus(
        page, v1_tbl, layout, slow_vlm, ev3, default_prompt="p", force_table_mbr=True, table_visual_scorer=scorer
    )
    assert c3 == 3 and max_in_flight >= 2

    # 2. Stage 4B runs views[1..3] in parallel after view[0] (max_in_flight >= 3) and accepts fixed_tbl
    in_flight = 0
    max_in_flight = 0
    ev4b: list[dict[str, Any]] = []
    out4b, c4b = await run_v150_renderback_table_rescue(
        page, v1_tbl, layout, slow_vlm, ev4b, table_visual_scorer=scorer, enable_compact_grid_recovery=False
    )
    page.close()
    assert c4b == 4 and max_in_flight >= 3
    assert "<td>Q1</td><td>Q2</td>" in out4b


def test_phase_b2_spaced_prime_stage4c_guards_colspan_and_topology() -> None:
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import apply_inline_math_symbol_hygiene
    from uzhi_ocr_luma.table_topology import render_table_to_pil_image, verify_table_topology
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
        ZeroLoraTableRecord,
        evaluate_zero_lora_v14plus_table_consensus,
        normalize_display_formula_p9c,
    )
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        FormulaRenderBackMetrics,
        select_and_evaluate_formula_bestofn,
    )

    # 1. Spaced prime normalization in display & inline math
    f_sp, r_sp = normalize_display_formula_p9c(r"$$ \partial P ^ { \prime } + R ^ { \prime \prime } $$")
    assert "P'" in f_sp and "R''" in f_sp and "fm_canonical_prime" in r_sp
    inl, n_inl = apply_inline_math_symbol_hygiene(r"We use $P ^ { \prime } f = H^{\prime} f$.")
    assert "$P' f = H' f$" in inl and n_inl == 1

    # 2. Stage 4C anti-truncation & anti-spaced-op guards on clean compiled v1 formulas
    rb_v1_clean = FormulaRenderBackMetrics(
        compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.45, aspect_log_err=0.25
    )
    rb_cand_hi = FormulaRenderBackMetrics(
        compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.72, aspect_log_err=0.05
    )
    ok_op, why_op, _, _ = select_and_evaluate_formula_bestofn(
        v1_latex=r"\det(M_{n,k})\equiv\det(M_{n-2k-1,k})\pmod{2},",
        rb_v1=rb_v1_clean,
        candidates=[
            ("v1", r"\operatorname* { d e t } ( M _ { n , k } ) \equiv \operatorname* { d e t } ( M _ { n - 2 k - 1 , k } )", rb_cand_hi),
            ("v2", r"\operatorname* { d e t } ( M _ { n , k } ) \equiv \operatorname* { d e t } ( M _ { n - 2 k - 1 , k } )", rb_cand_hi),
        ],
    )
    assert ok_op is False and why_op == "reject_G4_crop_spacing_or_op_drift"

    ok_eq, why_eq, _, _ = select_and_evaluate_formula_bestofn(
        v1_latex=r"E_{agh}=0.5k_{ah}\gamma_{b}h_{i}^{2};",
        rb_v1=rb_v1_clean,
        candidates=[
            ("v1", r"E _ { \mathrm { a g h } } \; \equiv \; 0 . \; 5 k _ { \mathrm { a h } } \gamma _ { \mathrm { b } } h _ { i } ^ { 2 } \; ;", rb_cand_hi),
            ("v2", r"E _ { \mathrm { a g h } } \; \equiv \; 0 . \; 5 k _ { \mathrm { a h } } \gamma _ { \mathrm { b } } h _ { i } ^ { 2 } \; ;", rb_cand_hi),
        ],
    )
    assert ok_eq is False and why_eq == "reject_G4_crop_spacing_or_op_drift"

    # 3. Pure horizontal empty-filler colspan consolidation on 3-table page
    v1_fin = (
        "<table>"
        "<tr><td>指标</td><td>2021</td><td>2022</td><td>2023</td><td>2024</td><td>2025</td></tr>"
        "<tr><td>成长性</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>营收</td><td>10</td><td>12</td><td>15</td><td>18</td><td>20</td></tr>"
        "<tr><td>盈利能力</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>净利</td><td>4</td><td>5</td><td>6</td><td>7</td><td>8</td></tr>"
        "</table>"
    )
    v3_fin = (
        "<table>"
        "<tr><td>指标</td><td>2021</td><td>2022</td><td>2023</td><td>2024</td><td>2025</td></tr>"
        '<tr><td colspan="6">成长性</td></tr>'
        "<tr><td>营收</td><td>10</td><td>12</td><td>15</td><td>18</td><td>20</td></tr>"
        '<tr><td colspan="6">盈利能力</td></tr>'
        "<tr><td>净利</td><td>4</td><td>5</td><td>6</td><td>7</td><td>8</td></tr>"
        "</table>"
    )
    dec_fin = evaluate_zero_lora_v14plus_table_consensus(
        ZeroLoraTableRecord(v1_html=v1_fin, views={"v2f": v1_fin, "v2h": v1_fin, "v3": v3_fin}, n_pp_tables=3, n_md_tables=3)
    )
    assert dec_fin.upgraded is True and dec_fin.reason == "ZL_dense_colspan_consolidation"

    # 4. Standalone PIL table topology self-match smoke test
    ren_im = render_table_to_pil_image(v3_fin, border_style="full_grid")
    assert ren_im is not None
    vt = verify_table_topology(ren_im, ren_im, v3_fin, r_vis_v3=0.95)
    assert vt.topology_score >= 0.75 and vt.col_collapse is False and vt.span_balance_ok is True


@pytest.mark.asyncio
async def test_phase_b2_tall_broadsheet_tile_compact_grid_recovery() -> None:
    from uzhi_ocr_luma.zero_lora_v150_pipeline import run_v150_detabulated_compact_grid_recovery

    tall_im = Image.new("RGB", (1600, 3350), (255, 255, 255))
    t_exist = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"
    md_in = "\n\n".join(
        [
            t_exist,
            t_exist.replace("A", "C").replace("B", "D"),
            t_exist.replace("A", "E").replace("B", "F"),
            t_exist.replace("A", "G").replace("B", "H"),
            "South West North East\n1[S] Pass 2[S] Pass\n4[S]",
            "$$ x + y = 1 $$",
        ]
    )
    cand_grid = (
        "<table><tr><td>South</td><td>West</td><td>North</td><td>East</td></tr>"
        "<tr><td>1[S]</td><td>Pass</td><td>2[S]</td><td>Pass</td></tr>"
        "<tr><td>4[S]</td><td></td><td></td><td></td></tr></table>"
    )
    # Layout only sees 3 tables (< 4 in MD), triggering tall-broadsheet 4x2 tile scan
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 50, 50 + i * 200, 400, 180 + i * 200, confidence=0.95, rank=i) for i in range(3)],
        image_width=1600,
        image_height=3350,
    )

    async def tile_vlm(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return cand_grid

    ev: list[dict[str, Any]] = []
    out_md, calls, rec_idxs = await run_v150_detabulated_compact_grid_recovery(tall_im, md_in, layout, tile_vlm, ev)
    tall_im.close()
    assert calls == 8
    assert out_md.lower().count("<table") == 5
    assert "$$ x + y = 1 $$" in out_md
    assert len(rec_idxs) == 1


def test_phase_b3_stacked_table_split_ragged_matrix_and_table_gates() -> None:
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_display_formula_p9c
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        evaluate_v148_table_candidate_gate,
        split_stacked_tables_on_empty_separator,
    )

    # 1. General empty-separator repeated-header stacked table split (0 VLM calls)
    merged = (
        "Intro text\n\n"
        "<table border=1>"
        "<tr><td>(M)</td><td>2021A</td><td>2022A</td><td>2023E</td><td>2024E</td><td>2025E</td></tr>"
        "<tr><td>Rev</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td>Net</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td>EPS</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td>BPS</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>Valuation</td><td>2021A</td><td>2022A</td><td>2023E</td><td>2024E</td><td>2025E</td></tr>"
        "<tr><td>PE</td><td>10</td><td>9</td><td>8</td><td>7</td><td>6</td></tr>"
        "<tr><td>PB</td><td>2</td><td>2</td><td>2</td><td>2</td><td>2</td></tr>"
        "<tr><td>ROE</td><td>10%</td><td>11%</td><td>12%</td><td>13%</td><td>14%</td></tr>"
        "<tr><td>ROIC</td><td>20%</td><td>21%</td><td>22%</td><td>23%</td><td>24%</td></tr>"
        "</table>\n\n"
        "Footer text"
    )
    layout_2 = LayoutPageResult(
        blocks=[
            _rect_block("table", 50, 100, 900, 400, confidence=0.97, rank=0),
            _rect_block("table", 50, 440, 900, 800, confidence=0.98, rank=1),
        ],
        image_width=1000,
        image_height=1200,
    )
    ev: list[dict[str, Any]] = []
    out_split = split_stacked_tables_on_empty_separator(merged, layout_2, ev)
    assert out_split.lower().count("<table") == 2
    assert "Intro text" in out_split and "Footer text" in out_split
    assert any(e.get("pillar") == "v150_stacked_table_empty_sep_split" and e.get("accepted") for e in ev)

    # Guard: do NOT split a short 3-row footer sub-table
    short_bot = (
        "<table border=1>"
        "<tr><td>(M)</td><td>2021A</td><td>2022A</td><td>2023E</td></tr>"
        "<tr><td>Rev</td><td>1</td><td>2</td><td>3</td></tr>"
        "<tr><td>Net</td><td>1</td><td>2</td><td>3</td></tr>"
        "<tr><td>EPS</td><td>1</td><td>2</td><td>3</td></tr>"
        "<tr><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>Val</td><td>2021A</td><td>2022A</td><td>2023E</td></tr>"
        "<tr><td>PE</td><td>10</td><td>9</td><td>8</td></tr>"
        "<tr><td>PB</td><td>2</td><td>2</td><td>2</td></tr>"
        "</table>"
    )
    assert split_stacked_tables_on_empty_separator(short_bot, layout_2, []) == short_bot

    # 2. Ragged matrix -> explicit array (fixes Extra alignment tab even when max_cols <= 10)
    rag_in = r"$$ \left[\begin{matrix}a & b \\ c & d & e & f\end{matrix}\right] $$"
    rag_out, rag_rules = normalize_display_formula_p9c(rag_in)
    assert r"\begin{array}{cccc}" in rag_out and r"\begin{matrix}" not in rag_out
    assert "fm_wide_matrix_to_array" in rag_rules

    # 3. Tier 2b: 3-of-4 unanimous zero-loss horizontal colspan consolidation
    v1_hdr = (
        "<table>"
        "<tr><td>Input stream</td><td></td><td></td><td></td><td></td><td></td><td>Family</td></tr>"
        "<tr><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>1</td><td>Paper</td></tr>"
        "<tr><td>0</td><td>0</td><td>0</td><td>0</td><td>1</td><td>0</td><td>Fabric</td></tr>"
        "</table>"
    )
    cand_hdr = (
        "<table>"
        '<tr><td colspan="6">Input stream</td><td>Family</td></tr>'
        "<tr><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>1</td><td>Paper</td></tr>"
        "<tr><td>0</td><td>0</td><td>0</td><td>0</td><td>1</td><td>0</td><td>Fabric</td></tr>"
        "</table>"
    )
    ok_cs, why_cs, _ = evaluate_v148_table_candidate_gate(
        v1_hdr,
        cand_hdr,
        n_agree=3,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.556,
            "cand_rb": 0.541,
            "rb_delta": -0.015,
            "raw_rb_delta": -0.015,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.319,
            "cand_topo": 0.319,
            "delta_topo": 0.0,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_cs is True and why_cs == "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION"

    # 4. Tier 4b: Zero-loss content-recovery breakthrough on truncated table
    v1_trunc = (
        "<table>"
        "<tr><td>ColA</td><td>ColB</td><td>ColC</td></tr>"
        "<tr><td>Alpha detail line one</td><td>Action one</td><td></td></tr>"
        "<tr><td>Alpha detail line two</td><td>Action two</td><td>Analysis part one here</td></tr>"
        "<tr><td>Alpha detail line three</td><td>Action three</td><td>Analysis part two here</td></tr>"
        "</table>"
    )
    cand_full = (
        "<table>"
        "<tr><td>ColA</td><td>ColB</td><td>ColC</td></tr>"
        "<tr><td>Alpha detail line one Alpha detail line two Alpha detail line three</td>"
        "<td>Action one Action two Action three</td>"
        "<td>Analysis part one here Analysis part two here "
        + ("Recovered missing paragraph content detailing compliance controls and risk review. " * 3)
        + "</td></tr>"
        "</table>"
    )
    ok_cr, why_cr, _ = evaluate_v148_table_candidate_gate(
        v1_trunc,
        cand_full,
        n_agree=1,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.501,
            "cand_rb": 0.569,
            "rb_delta": 0.068,
            "raw_rb_delta": 0.068,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.511,
            "cand_topo": 0.482,
            "delta_topo": -0.029,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_cr is True and why_cr == "ACCEPT_V148_T4_CONTENT_RECOVERY_BREAKTHROUGH"

    # 5. Guard ZL_dense_header_row_rescue against pulling external single-cell full-width captions
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
        ZeroLoraTableRecord,
        evaluate_zero_lora_v14plus_table_consensus,
    )

    v1_dense = (
        "<table>"
        "<tr><td>Method</td><td>Step 1</td><td>Step 2</td><td>Err</td></tr>"
        "<tr><td>A</td><td>10</td><td>20</td><td>0.1</td></tr>"
        "<tr><td>B</td><td>12</td><td>24</td><td>0.2</td></tr>"
        "</table>"
    )
    cand_ext_cap = (
        "<table>"
        '<tr><td colspan="4">Table 1. Results for training optimization</td></tr>'
        "<tr><td>Method</td><td>Step 1</td><td>Step 2</td><td>Err</td></tr>"
        "<tr><td>A</td><td>10</td><td>20</td><td>0.1</td></tr>"
        "<tr><td>B</td><td>12</td><td>24</td><td>0.2</td></tr>"
        "</table>"
    )
    dec_cap = evaluate_zero_lora_v14plus_table_consensus(
        ZeroLoraTableRecord(v1_html=v1_dense, views={"v3": cand_ext_cap}, n_pp_tables=5, n_md_tables=5)
    )
    assert dec_cap.upgraded is False

    # 6. Tier 2b heavy multi-divider colspan consolidation (n_agree=1 when >=3 dividers & <=-15 empty cells)
    v1_sec = (
        "<table>"
        "<tr><td>Item</td><td>2020</td><td>2021</td><td>2022</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Growth</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>Rev</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        "<tr><td>Margin</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>GM</td><td>10%</td><td>11%</td><td>12%</td><td>13%</td><td>14%</td></tr>"
        "<tr><td>Return</td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>ROE</td><td>8%</td><td>9%</td><td>10%</td><td>11%</td><td>12%</td></tr>"
        "</table>"
    )
    cand_sec = (
        "<table>"
        "<tr><td>Item</td><td>2020</td><td>2021</td><td>2022</td><td>2023</td><td>2024</td></tr>"
        '<tr><td colspan="6">Growth</td></tr>'
        "<tr><td>Rev</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>"
        '<tr><td colspan="6">Margin</td></tr>'
        "<tr><td>GM</td><td>10%</td><td>11%</td><td>12%</td><td>13%</td><td>14%</td></tr>"
        '<tr><td colspan="6">Return</td></tr>'
        "<tr><td>ROE</td><td>8%</td><td>9%</td><td>10%</td><td>11%</td><td>12%</td></tr>"
        "</table>"
    )
    ok_sec, why_sec, _ = evaluate_v148_table_candidate_gate(
        v1_sec,
        cand_sec,
        n_agree=1,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.771,
            "cand_rb": 0.768,
            "rb_delta": -0.003,
            "raw_rb_delta": -0.003,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.808,
            "cand_topo": 0.795,
            "delta_topo": -0.013,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_sec is True and why_sec == "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION"


def test_phase_b5_unclosed_formula_cell_math_restore_and_table_gates() -> None:
    from PIL import Image

    from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
        has_unclosed_display_formula,
        is_bad_stage1_output,
    )
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        _has_empty_padded_section_rows,
        build_p4_upright_four_views,
        build_v148_four_views,
        cluster_clean_table_views,
        confirm_upright_rotation_zero_gt,
        evaluate_v148_table_candidate_gate,
    )
    from uzhi_ocr_luma.zero_lora_v150_weapons import (
        evaluate_v150_p4_upright_breakthrough,
        restore_v1_cell_math_formatting,
    )

    # 1. Unclosed display formula detection (odd unescaped $$ outside tables/code fences)
    assert has_unclosed_display_formula("Intro\n\n$$ a = b $$\n\n$$ \\begin{array}{c} x \\downarrow") is True
    assert has_unclosed_display_formula("Intro\n\n$$ a = b $$\n\nOutro") is False
    assert has_unclosed_display_formula("```tex\n$$ unclosed in code\n```\n\n$$ ok $$") is False
    assert is_bad_stage1_output("Intro\n\n$$ x = 1") == (True, "unclosed_display_formula")

    # 2. 0-VLM exact cell-math restoration (exact unique plain-text signature, strictly idempotent)
    v1_math = (
        "<table>"
        "<tr><td>Gene</td><td>$\\uparrow\\downarrow$</td><td>Value</td></tr>"
        "<tr><td>NF $\\kappa$B</td><td>$\\uparrow$</td><td>$1.00^{*}$</td></tr>"
        "<tr><td>AmbigA</td><td>$a_{1}$</td><td>10</td></tr>"
        "<tr><td>AmbigB</td><td>$a^{1}$</td><td>20</td></tr>"
        "</table>"
    )
    cand_stripped = (
        "<table>"
        "<tr><td>Gene</td><td>↑↓</td><td>Value</td></tr>"
        "<tr><td>NF κB</td><td>↑</td><td>1.00*</td></tr>"
        "<tr><td>AmbigA</td><td>a1</td><td>10</td></tr>"
        "<tr><td>AmbigB</td><td>a1</td><td>20</td></tr>"
        "</table>"
    )
    restored = restore_v1_cell_math_formatting(v1_math, cand_stripped)
    assert "$\\uparrow\\downarrow$" in restored
    assert "NF $\\kappa$B" in restored
    assert "$1.00^{*}$" in restored
    # Ambiguous signature ('a1' maps to two distinct v1 cells) must NOT be mutated
    assert "<td>a1</td>" in restored
    assert restore_v1_cell_math_formatting(v1_math, restored) == restored

    # 3. Native document prompt routing on math-bearing Stage-4B & P4 table views + cluster rep preference
    im = Image.new("RGB", (600, 400), (255, 255, 255))
    nat_p = "NATIVE_DOC_PROMPT"
    v_math, rb_c = build_v148_four_views(im, (20, 20, 580, 380), v1_html=v1_math, default_prompt=nat_p)
    assert v_math[0]["prompt"] == nat_p and v_math[2]["prompt"] == nat_p
    assert v_math[1]["prompt"] != nat_p and v_math[3]["prompt"] != nat_p
    for vw in v_math:
        vw["image"].close()
    rb_c.close()

    p4_v, p4_rb = build_p4_upright_four_views(
        im, (20, 20, 580, 380), direction="rot90_cw", v1_html=v1_math, default_prompt=nat_p
    )
    assert p4_v[0]["prompt"] != nat_p and p4_v[2]["prompt"] != nat_p
    for vw in p4_v:
        vw["image"].close()
    p4_rb.close()
    im.close()

    # cluster_clean_table_views restores exact cell math & prefers $-preserving view as rep
    cand_div = (
        "<table>"
        "<tr><td>Gene</td><td>↑↓</td><td>Value</td></tr>"
        '<tr><td colspan="3">NF κB</td></tr>'
        "<tr><td>AmbigA</td><td>↑</td><td>1.00*</td></tr>"
        "<tr><td>AmbigB</td><td>↑</td><td>20</td></tr>"
        "</table>"
    )
    cls, _ = cluster_clean_table_views(v1_math, {"v1_tight2x_t0": cand_div})
    assert len(cls) == 1 and "$\\uparrow\\downarrow$" in cls[0]["cand_html"]

    # 4. 3-column English section-divider detection (longer heading up to 44 chars)
    tbl_3col = (
        "<table>"
        "<tr><td>Gene</td><td>Change</td><td>Time</td></tr>"
        "<tr><td>Cellular proteases and invasion pathways</td><td></td><td></td></tr>"
        "<tr><td>GeneA</td><td>1.2</td><td>24 h</td></tr>"
        "<tr><td>Nuclear factor related genes</td><td></td><td></td></tr>"
        "<tr><td>GeneB</td><td>2.4</td><td>12 h</td></tr>"
        "<tr><td>Apoptosis signaling cascades</td><td></td><td></td></tr>"
        "<tr><td>GeneC</td><td>3.1</td><td>6 h</td></tr>"
        "<tr><td>GeneD</td><td>4.0</td><td>48 h</td></tr>"
        "</table>"
    )
    assert _has_empty_padded_section_rows(tbl_3col) is True

    # 5. Tier 2b mid multi-divider (n_agree=2, de=-8, cs>=+3) & Tier 2c same-grid rowspan realignment
    v1_mid = (
        "<table>"
        "<tr><td>Gene</td><td>Dir</td><td>Time</td></tr>"
        "<tr><td>Group A</td><td></td><td></td></tr>"
        "<tr><td>G1</td><td>1.0</td><td>4 h</td></tr>"
        "<tr><td>Group B</td><td></td><td></td></tr>"
        "<tr><td>G2</td><td>2.0</td><td>8 h</td></tr>"
        "<tr><td>Group C</td><td></td><td></td></tr>"
        "<tr><td>G3</td><td>3.0</td><td>12 h</td></tr>"
        "<tr><td>Group D</td><td></td><td></td></tr>"
        "<tr><td>G4</td><td>4.0</td><td>24 h</td></tr>"
        "</table>"
    )
    cand_mid = (
        "<table>"
        "<tr><td>Gene</td><td>Dir</td><td>Time</td></tr>"
        '<tr><td colspan="3">Group A</td></tr>'
        "<tr><td>G1</td><td>1.0</td><td>4 h</td></tr>"
        '<tr><td colspan="3">Group B</td></tr>'
        "<tr><td>G2</td><td>2.0</td><td>8 h</td></tr>"
        '<tr><td colspan="3">Group C</td></tr>'
        "<tr><td>G3</td><td>3.0</td><td>12 h</td></tr>"
        '<tr><td colspan="3">Group D</td></tr>'
        "<tr><td>G4</td><td>4.0</td><td>24 h</td></tr>"
        "</table>"
    )
    ok_mid, why_mid, _ = evaluate_v148_table_candidate_gate(
        v1_mid,
        cand_mid,
        n_agree=2,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.62,
            "cand_rb": 0.60,
            "rb_delta": -0.020,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.65,
            "cand_topo": 0.64,
            "delta_topo": -0.010,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_mid is True and why_mid == "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION"

    # Tier 2c: same-grid rowspan removal/fix with de=+2, np=1.0, cp=1.0, n_agree=2, strong visual gain
    v1_rs = (
        "<table>"
        "<tr><td>Alloy</td><td>A</td><td>B</td><td>C</td></tr>"
        '<tr><td rowspan="2">X1</td><td>10</td><td>20</td><td>30</td></tr>'
        "<tr><td>11</td><td>21</td><td>31</td></tr>"
        '<tr><td rowspan="2">X2</td><td>12</td><td>22</td><td>32</td></tr>'
        "<tr><td>13</td><td>23</td><td>33</td></tr>"
        "</table>"
    )
    cand_rs = (
        "<table>"
        "<tr><td>Alloy</td><td>A</td><td>B</td><td>C</td></tr>"
        "<tr><td>X1</td><td>10</td><td>20</td><td>30</td></tr>"
        "<tr><td></td><td>11</td><td>21</td><td>31</td></tr>"
        "<tr><td>X2</td><td>12</td><td>22</td><td>32</td></tr>"
        "<tr><td></td><td>13</td><td>23</td><td>33</td></tr>"
        "</table>"
    )
    ok_rs, why_rs, _ = evaluate_v148_table_candidate_gate(
        v1_rs,
        cand_rs,
        n_agree=2,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.50,
            "cand_rb": 0.58,
            "rb_delta": 0.080,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.52,
            "cand_topo": 0.62,
            "delta_topo": 0.100,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_rs is True and why_rs == "ACCEPT_V148_T2C_SAMEGRID_ROWSPAN"

    # 6. P4 dual-signal upright rotation confirm & large empty-cell reduction upright breakthrough
    rot_crop = Image.new("RGB", (100, 360), (255, 255, 255))
    call_seq = [
        {"rb_available": True, "v1_rb": 0.365, "v1_topo": 0.374},
        {"rb_available": True, "v1_rb": 0.387, "v1_topo": 0.445},
        {"rb_available": True, "v1_rb": 0.340, "v1_topo": 0.360},
    ]
    idx_box = {"i": 0}

    def _stub_rot_scorer(_im: Image.Image, _v1: str, _cands: list[str]) -> list[dict[str, object]]:
        out = call_seq[idx_box["i"]]
        idx_box["i"] += 1
        return [out]

    conf = confirm_upright_rotation_zero_gt(rot_crop, v1_rs, table_visual_scorer=_stub_rot_scorer)
    rot_crop.close()
    assert conf["confirmed"] is True and conf["best_dir"] == "rot90_cw"

    dec_p4 = evaluate_v150_p4_upright_breakthrough(
        v1_rb=0.387,
        cand_rb=0.512,
        v1_topo=0.445,
        delta_topo=0.025,
        orig_cols=16,
        cand_cols=12,
        delta_empty_cells=-38,
        num_pres=0.92,
        tok_f1=0.88,
    )
    assert dec_p4.accepted is True and dec_p4.reason == "ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH"


def test_round5_general_rowspan_boundary_pure_math_array_and_apostrophe_hygiene() -> None:
    """Verify Round-5 general fixes: lossless rowspan shift/consolidation, pure-math array conversion, and apostrophe hygiene."""
    from uzhi_ocr_luma.table_topology import _parse_table_input
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_table_html_p9c
    from uzhi_ocr_luma.zero_lora_v150_pipeline import convert_pure_math_matrix_tables_to_array

    # 1. Markdown table parser must not HTML-escape apostrophes to &#x27;
    grid = _parse_table_input("| Function | Formula |\n| --- | --- |\n| Spline | $S'(x_0)$ |\n")
    assert grid is not None
    assert "&#x27;" not in grid.canonical_html and "$S'(x_0)$" in grid.canonical_html

    # 2. P9c normalizer unescapes &#x27; / &#39; entities in HTML table cells
    clean_tbl, rules = normalize_table_html_p9c("<table><tr><td>$S&#x27;(x)$</td><td>O&#39;Brien</td></tr></table>")
    assert "&#x27;" not in clean_tbl and "&#39;" not in clean_tbl
    assert "$S'(x)$" in clean_tbl and "O'Brien" in clean_tbl
    assert "p9c_unescape_apostrophe_entity" in rules

    # 3. Pure-math matrix HTML table on display-formula page converts to LaTeX array; prose data table stays untouched
    math_page = (
        "Let\n\n$$ f(x) = x^2 $$\n\nand\n\n$$ g(x) = x^3 $$\n\n"
        "<table border=1>"
        "<tr><td>$A_{11}$</td><td>$A_{22}$</td><td>$A_{33}$</td></tr>"
        "<tr><td>$A_{23}$</td><td>$A_{31}$</td><td>$A_{12}$</td></tr>"
        "<tr><td>$A_{32}$</td><td>$A_{13}$</td><td>$A_{21}$</td></tr>"
        "</table>\n"
    )
    evs: list[dict[str, Any]] = []
    conv = convert_pure_math_matrix_tables_to_array(math_page, evs)
    assert "<table" not in conv
    assert "\\begin{array}{c|c|c}" in conv
    assert "A_{11} & A_{22} & A_{33}" in conv
    assert len(evs) == 1 and evs[0]["pillar"] == "v150_pure_math_matrix_to_array"

    # Negative guard: data table with text header must NEVER convert even on a formula page
    data_page = (
        "$$ a = 1 $$\n\n$$ b = 2 $$\n\n"
        "<table><tr><td>Name</td><td>Value</td></tr><tr><td>$x_1$</td><td>$y_1$</td></tr></table>\n"
    )
    evs_neg: list[dict[str, Any]] = []
    assert convert_pure_math_matrix_tables_to_array(data_page, evs_neg) == data_page
    assert not evs_neg

    # 4. Sub-tier 2c-4: 100% lossless vertical rowspan consolidation (empty filler cells -> >=2 new rowspans)
    v1_rs_cons = (
        "<table>"
        "<tr><td>Name</td><td>Expr</td></tr>"
        "<tr><td>A</td><td>$x_1$</td></tr>"
        "<tr><td></td><td>$x_2$</td></tr>"
        "<tr><td>B</td><td>$y_1$</td></tr>"
        "<tr><td></td><td>$y_2$</td></tr>"
        "</table>"
    )
    cand_rs_cons = (
        "<table>"
        "<tr><td>Name</td><td>Expr</td></tr>"
        '<tr><td rowspan="2">A</td><td>$x_1$</td></tr>'
        "<tr><td>$x_2$</td></tr>"
        '<tr><td rowspan="2">B</td><td>$y_1$</td></tr>'
        "<tr><td>$y_2$</td></tr>"
        "</table>"
    )
    ok_2c4, why_2c4, _ = evaluate_v148_table_candidate_gate(
        v1_rs_cons,
        cand_rs_cons,
        n_agree=2,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.370,
            "cand_rb": 0.375,
            "rb_delta": 0.005,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.556,
            "cand_topo": 0.500,
            "delta_topo": -0.056,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_2c4 is True and why_2c4 == "ACCEPT_V148_T2C_SAMEGRID_ROWSPAN"


def test_phase_b6_general_p1_nongreedy_table_divider_and_formula_rescue() -> None:
    """Verify general non-math prompt routing, extreme divider lock, mixed pipe/bracket anomaly, and wide-box unify."""
    import asyncio
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        TABLE_CROP_PROMPT,
        FormulaRenderBackMetrics,
        build_p4_upright_four_views,
        build_v148_four_views,
        detect_general_tex_anomalies,
        evaluate_v148_table_candidate_gate,
        run_v150_formula_visual_rescue,
        select_and_evaluate_formula_bestofn,
    )

    # 1. Non-math tables keep clean crop prompts; P4 upright views keep crop prompts
    img = Image.new("RGB", (600, 400), (255, 255, 255))
    nonmath_tbl = "<table><tr><td>City</td><td>Count</td></tr><tr><td>Alpha</td><td>12</td></tr></table>"
    views_nm, _ = build_v148_four_views(img, (20, 20, 500, 300), v1_html=nonmath_tbl, default_prompt="NATIVE_DOC")
    assert views_nm[0]["prompt"] == TABLE_CROP_PROMPT
    assert views_nm[2]["prompt"] == TABLE_CROP_PROMPT

    math_tbl = "<table><tr><td>X</td><td>$a_1$</td></tr><tr><td>$b_2$</td><td>$c_3$</td></tr></table>"
    views_m, _ = build_v148_four_views(img, (20, 20, 500, 300), v1_html=math_tbl, default_prompt="NATIVE_DOC")
    assert views_m[0]["prompt"] == "NATIVE_DOC"
    assert views_m[2]["prompt"] == "NATIVE_DOC"

    p4_views, _ = build_p4_upright_four_views(
        img, (20, 20, 500, 300), direction="rot90_cw", v1_html=math_tbl, default_prompt="NATIVE_DOC"
    )
    assert p4_views[0]["prompt"] == TABLE_CROP_PROMPT
    assert p4_views[2]["prompt"] == TABLE_CROP_PROMPT

    # 2. Extreme deterministic horizontal divider consolidation (n_agree=1, de <= -25, cs >= +4, 100% lossless)
    rows_v1 = ["<tr><td>H1</td><td>H2</td><td>H3</td><td>H4</td><td>H5</td><td>H6</td><td>H7</td></tr>"]
    rows_cand = ["<tr><td>H1</td><td>H2</td><td>H3</td><td>H4</td><td>H5</td><td>H6</td><td>H7</td></tr>"]
    for g in range(5):
        rows_v1.append(f"<tr><td>Group {g}</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>")
        rows_cand.append(f'<tr><td colspan="7">Group {g}</td></tr>')
        rows_v1.append(f"<tr><td>Item {g}</td><td>10</td><td>20</td><td>30</td><td>40</td><td>50</td><td>60</td></tr>")
        rows_cand.append(f"<tr><td>Item {g}</td><td>10</td><td>20</td><td>30</td><td>40</td><td>50</td><td>60</td></tr>")
    ok_div, why_div, _ = evaluate_v148_table_candidate_gate(
        "<table>" + "".join(rows_v1) + "</table>",
        "<table>" + "".join(rows_cand) + "</table>",
        n_agree=1,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.59,
            "cand_rb": 0.544,
            "rb_delta": -0.046,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.577,
            "cand_topo": 0.508,
            "delta_topo": -0.069,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_div is True and why_div == "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION"

    # 3. General mixed pipe/bracket delimiter confusion anomaly + unanimous Best-of-3 rescue
    bad_tex = r"r = \frac{f}{224}(\left|NO\right|_{0} - [NO])"
    good_tex = r"r = \frac{f}{22.4}([NO]_{0} - [NO])"
    assert "mixed_pipe_bracket" in detect_general_tex_anomalies(bad_tex)
    assert "mixed_pipe_bracket" not in detect_general_tex_anomalies(good_tex)
    rb_v1 = FormulaRenderBackMetrics(True, 0, True, True, 432, 64, 6.75, 6.5, 0.04, 0.1, 0.6, 0.5, 0.6, 0.486, [])
    rb_c = FormulaRenderBackMetrics(True, 0, True, True, 432, 64, 6.75, 6.5, 0.04, 0.1, 0.58, 0.48, 0.58, 0.465, [])
    ok_fm, why_fm, win_fm, _ = select_and_evaluate_formula_bestofn(
        v1_latex=bad_tex,
        rb_v1=rb_v1,
        candidates=[("v0", good_tex, rb_c), ("v1", good_tex, rb_c)],
    )
    assert ok_fm is True and "mixed_pipe_bracket" in why_fm and win_fm == good_tex

    # 4. Wide single-box fragmented bare-$$ unification
    frag_md = "Solve:\n\n$$ \\left(\\frac{1}{9}\\right) $$\n\n$$ \\frac{2}{9} $$\n\n$$ \\frac{5}{9} $$\n"
    wide_blk = SimpleNamespace(confidence=0.95, aabb=lambda w, h: (20, 100, 580, 180))
    fake_layout = SimpleNamespace(blocks_by_category=lambda cat, min_conf=0.45: [wide_blk] if cat == "display_formula" else [])
    fake_ink = np.ones((20, 100), dtype=np.float32)

    async def _vlm_unify(_im: Image.Image, _pr: str, _mt: int, **_kw: Any) -> str:
        return r"$$ (\frac{1}{9}) \quad (\frac{2}{9}) \quad (\frac{5}{9}) $$"

    evs_u: list[dict[str, Any]] = []
    out_u, c_u = asyncio.run(
        run_v150_formula_visual_rescue(
            img,
            frag_md,
            fake_layout,
            _vlm_unify,
            evs_u,
            default_prompt="NATIVE_DOC",
            formula_renderer=lambda _tex: (True, 0, fake_ink, []),
        )
    )
    assert c_u == 1 and out_u.count("$$") == 2 and r"\frac{5}{9}" in out_u
    assert any(e.get("pillar") == "v150_formula_fragment_unify" and e.get("accepted") for e in evs_u)

    # 5. P1 loop non-greedy fallback passes temperature=0.15, top_p=0.90 instead of duplicating greedy retry
    seen_temps: list[float | None] = []

    async def _vlm_p1(_im: Image.Image, _pr: str, _mt: int, *, temperature: float | None = None, top_p: float | None = None) -> str:
        seen_temps.append(temperature)
        return "Clean output\n\n$$ x = 1 $$\n" if (temperature or 0.0) > 0.0 else "Broken\n\n$$ x = 1"

    eng = AdaptiveHybrid1p5Engine(_vlm_p1, config=AdaptiveHybridConfig(enable_p1_loop_recovery=True, enable_p1_universal_retry=True))
    evs_p1: list[dict[str, Any]] = []
    fixed_md, calls_p1 = asyncio.run(eng._run_p1_loop(img, "Broken\n\n$$ x = 1", None, evs_p1))
    assert calls_p1 == 1 and seen_temps == [0.15] and fixed_md.count("$$") == 2


def test_stability_option_a_parallel_kv_uncollapse_dropped_col_and_list_guard() -> None:
    """Verify general 2-row parallel-KV uncollapse, Tier 2d dropped-col recovery, list-split guard, and seed lock."""
    import asyncio
    from unittest.mock import AsyncMock

    from PIL import Image

    from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        _has_all_placeholder_data_row,
        evaluate_v148_table_candidate_gate,
        uncollapse_parallel_kv_two_row_tables,
    )

    # 1. Stage 2.5 deterministic parallel-KV 2-row uncollapse (0 VLM calls, lossless + idempotent)
    collapsed_md = (
        "Intro text.\n\n"
        "$$ a + b = c $$\n\n"
        "<table border=1>"
        "<tr><td>North</td><td>South</td></tr>"
        "<tr>"
        "<td>Address: 10 Main St Zip: 10001 Fax: 555-0100</td>"
        "<td>Address: 20 Oak Ave Zip: 20002 Fax: 555-0200 Phone: 555-0299</td>"
        "</tr>"
        "</table>\n\n"
        "Outro text."
    )
    evs: list[dict[str, Any]] = []
    uncollapsed = uncollapse_parallel_kv_two_row_tables(collapsed_md, evs)
    assert any(e.get("pillar") == "v150_uncollapse_parallel_kv_2row" and e.get("accepted") for e in evs)
    assert uncollapsed.count("<tr>") == 5
    assert "<td></td><td>Phone: 555-0299</td>" in uncollapsed
    assert "Intro text." in uncollapsed and "$$ a + b = c $$" in uncollapsed and "Outro text." in uncollapsed
    # Idempotent on already-uncollapsed table
    evs2: list[dict[str, Any]] = []
    assert uncollapse_parallel_kv_two_row_tables(uncollapsed, evs2) == uncollapsed
    assert not evs2
    # Negative: ordinary 2-row table without >=3 shared ordered KV keys stays untouched
    normal_2row = "<table><tr><td>A</td><td>B</td></tr><tr><td>Note: hello</td><td>Note: world</td></tr></table>"
    evs3: list[dict[str, Any]] = []
    assert uncollapse_parallel_kv_two_row_tables(normal_2row, evs3) == normal_2row
    assert not evs3

    # 2. Tier 2d: 100%-lossless silent dropped-column recovery + placeholder row detector
    v1_dropped = (
        "<table>"
        "<tr><td>Item</td><td>Group A</td><td>Group B</td></tr>"
        "<tr><td>Metric 1</td><td>4</td><td>8</td></tr>"
        "<tr><td>Metric 2</td><td>28.8</td><td>27.6</td></tr>"
        "<tr><td>Metric 3</td><td>—</td><td>—</td></tr>"
        "<tr><td>Metric 4</td><td>38.4</td><td>36.8</td></tr>"
        "</table>"
    )
    cand_full = (
        "<table>"
        '<tr><td>Item</td><td colspan="2">Group A</td><td colspan="2">Group B</td></tr>'
        "<tr><td>Metric 1</td><td>4</td><td>8</td><td>4</td><td>8</td></tr>"
        "<tr><td>Metric 2</td><td>28.8</td><td>27.6</td><td>—</td><td>—</td></tr>"
        "<tr><td>Metric 3</td><td>—</td><td>—</td><td>24</td><td>23</td></tr>"
        "<tr><td>Metric 4</td><td>38.4</td><td>36.8</td><td>72</td><td>69</td></tr>"
        "</table>"
    )
    assert _has_all_placeholder_data_row(v1_dropped) is True
    assert _has_all_placeholder_data_row(cand_full) is False
    vm_t2d = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.66,
        "cand_rb": 0.59,
        "rb_delta": -0.07,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.45,
        "cand_topo": 0.51,
        "delta_topo": 0.06,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok_2d, why_2d, _ = evaluate_v148_table_candidate_gate(v1_dropped, cand_full, n_agree=2, vis_metrics=vm_t2d)
    assert ok_2d is True and why_2d == "ACCEPT_V148_T2D_LOSSLESS_COL_RECOVERY"
    # Negative: reject single-view unconfirmed or weak topology gain
    ok_2d_n1, _, _ = evaluate_v148_table_candidate_gate(v1_dropped, cand_full, n_agree=1, vis_metrics=vm_t2d)
    assert ok_2d_n1 is False
    ok_2d_lowtp, _, _ = evaluate_v148_table_candidate_gate(
        v1_dropped, cand_full, n_agree=2, vis_metrics={**vm_t2d, "delta_topo": 0.01}
    )
    assert ok_2d_lowtp is False

    # 3. Single-view list-split row breakthrough (only when v1 has <ul>/<li> and splits rows with huge visual gain)
    v1_ul_split = (
        "<table>"
        "<tr><td>Topic</td><td>Action</td><td>Detail</td></tr>"
        "<tr><td><ul><li>Alpha first bullet item</li></ul></td><td>Warn</td><td>Case 1</td></tr>"
        "<tr><td><ul><li>Beta second bullet item</li></ul></td><td></td><td>Case 2</td></tr>"
        "<tr><td><ul><li>Gamma third bullet item</li></ul></td><td></td><td></td></tr>"
        "</table>"
    )
    cand_flat = (
        "<table>"
        "<tr><td>Topic</td><td>Action</td><td>Detail</td></tr>"
        "<tr><td>Alpha first bullet item Beta second bullet item Gamma third bullet item</td><td>Warn</td><td>Case 1 Case 2</td></tr>"
        "</table>"
    )
    ok_ul, why_ul, _ = evaluate_v148_table_candidate_gate(
        v1_ul_split,
        cand_flat,
        n_agree=1,
        vis_metrics={
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.47,
            "cand_rb": 0.56,
            "rb_delta": 0.09,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.44,
            "cand_topo": 0.48,
            "delta_topo": 0.04,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_ul is True and why_ul == "ACCEPT_V148_T4_VISUAL_BREAKTHROUGH"

    # 4. Client payload attaches deterministic seed=0 whenever temperature > 0.0
    sent_payloads: list[dict[str, Any]] = []

    class _DummyResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    async def _fake_post(_url: str, *, json: dict[str, Any], headers: dict[str, str]) -> _DummyResp:
        sent_payloads.append(dict(json))
        return _DummyResp()

    mock_http = AsyncMock()
    mock_http.post.side_effect = _fake_post
    client = UzhiOCRLumaClient(UzhiOCRLumaConfig(vllm_url="http://127.0.0.1:9999/v1"))
    im_small = Image.new("RGB", (64, 64), (255, 255, 255))
    try:
        asyncio.run(client._call_page_async(mock_http, asyncio.Semaphore(1), im_small, "p", temperature=0.0))
        asyncio.run(client._call_page_async(mock_http, asyncio.Semaphore(1), im_small, "p", temperature=0.20, top_p=0.90))
    finally:
        im_small.close()
    assert "seed" not in sent_payloads[0]
    assert sent_payloads[1].get("seed") == 0 and sent_payloads[1].get("top_p") == 0.90

    # 5. _select_best_table_cluster lossless empty-cell consolidation tie-breaker
    from uzhi_ocr_luma.zero_lora_v150_pipeline import _select_best_table_cluster

    v1_broken = (
        "<table>"
        "<tr><td>Cat</td><td>Item</td><td>Code</td><td>Name</td></tr>"
        "<tr><td>Section 1</td><td></td></tr>"
        "<tr><td>Alpha</td><td>A1</td><td>C1</td><td>N1</td></tr>"
        "<tr><td></td><td>A2</td><td>C2</td><td>N2</td></tr>"
        "<tr><td></td><td>A3</td><td>C3</td><td>N3</td></tr>"
        "<tr><td></td><td>A4</td><td>C4</td><td>N4</td></tr>"
        "</table>"
    )
    cand_unmerged = (
        "<table>"
        "<tr><td>Cat</td><td>Item</td><td>Code</td><td>Name</td></tr>"
        "<tr><td>Section 1</td><td></td><td></td><td></td></tr>"
        "<tr><td>Alpha</td><td>A1</td><td>C1</td><td>N1</td></tr>"
        "<tr><td></td><td>A2</td><td>C2</td><td>N2</td></tr>"
        "<tr><td></td><td>A3</td><td>C3</td><td>N3</td></tr>"
        "<tr><td></td><td>A4</td><td>C4</td><td>N4</td></tr>"
        "</table>"
    )
    cand_merged = (
        "<table>"
        "<tr><td>Cat</td><td>Item</td><td>Code</td><td>Name</td></tr>"
        '<tr><td colspan="4">Section 1</td></tr>'
        '<tr><td rowspan="4">Alpha</td><td>A1</td><td>C1</td><td>N1</td></tr>'
        "<tr><td>A2</td><td>C2</td><td>N2</td></tr>"
        "<tr><td>A3</td><td>C3</td><td>N3</td></tr>"
        "<tr><td>A4</td><td>C4</td><td>N4</td></tr>"
        "</table>"
    )
    vm_unmerged = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.50,
        "cand_rb": 0.738,
        "rb_delta": 0.238,
        "v1_struct_factor": 0.85,
        "cand_struct_factor": 1.0,
        "v1_topo": 0.50,
        "cand_topo": 0.658,
        "delta_topo": 0.158,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    vm_merged = {**vm_unmerged, "cand_rb": 0.745, "rb_delta": 0.245, "cand_topo": 0.656, "delta_topo": 0.156}
    clusters_tb = [
        {"rep_view": "v1", "cand_html": cand_unmerged, "agree_views": ["v1", "v3"], "n_agree": 2},
        {"rep_view": "v2", "cand_html": cand_merged, "agree_views": ["v2"], "n_agree": 1},
    ]
    ok_tb, _why_tb, win_tb, aud_tb = _select_best_table_cluster(
        v1_broken, clusters_tb, [vm_unmerged, vm_merged], ctx_before="", ctx_after=""
    )
    assert ok_tb is True and win_tb == cand_merged and aud_tb.get("tie_break") == "lossless_empty_cell_consolidation"
    # Negative: if merged candidate has noticeably worse visual score (-0.03), keep unmerged winner
    vm_merged_weak = {**vm_merged, "cand_rb": 0.700, "rb_delta": 0.200}
    ok_tb_neg, _, win_tb_neg, aud_tb_neg = _select_best_table_cluster(
        v1_broken, clusters_tb, [vm_unmerged, vm_merged_weak], ctx_before="", ctx_after=""
    )
    assert ok_tb_neg is True and win_tb_neg == cand_unmerged and "tie_break" not in aud_tb_neg

    # 6. P9c-5f: unwrap LaTeX significance-star superscripts on plain numeric regression cells
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_table_html_p9c

    reg_tbl = (
        "<table>"
        "<tr><td>Var</td><td>M1</td><td>M2</td><td>M3</td><td>M4</td></tr>"
        "<tr><td>X1</td><td>$1.110^{***}$</td><td>$-0.245^{**}$</td><td>$0.031^{*}$</td><td>$1,234.5^{***}$</td></tr>"
        "<tr><td>Math</td><td>$x^{*}$</td><td>$2^{3}$</td><td>$1.5\\times 10^{3}$</td><td>plain</td></tr>"
        "</table>"
    )
    out_reg, reg_rules = normalize_table_html_p9c(reg_tbl)
    assert "p9c_unwrap_numeric_significance_stars" in reg_rules
    assert "<td>1.110***</td>" in out_reg
    assert "<td>-0.245**</td>" in out_reg
    assert "<td>0.031*</td>" in out_reg
    assert "<td>1,234.5***</td>" in out_reg
    # Non-significance math cells must remain verbatim
    assert "<td>$x^{*}$</td>" in out_reg
    assert "<td>$2^{3}$</td>" in out_reg
    # Idempotent and ignores tables with <4 significance-star cells
    out_reg2, reg_rules2 = normalize_table_html_p9c(out_reg)
    assert out_reg2 == out_reg and "p9c_unwrap_numeric_significance_stars" not in reg_rules2
    few_stars = "<table><tr><td>A</td><td>$1.1^{*}$</td><td>$2.2^{**}$</td></tr></table>"
    out_few, few_rules = normalize_table_html_p9c(few_stars)
    assert out_few == few_stars and "p9c_unwrap_numeric_significance_stars" not in few_rules

    # 7. TeX-scope-aware \left/\right scanning across env, alignment cell, and sibling brace boundaries
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
        is_strictly_balanced_latex_pure,
        normalize_display_formula_p9c,
    )

    # 7a. Orphan \left. inside aligned env must not steal outer \right. or append bogus \right.
    env_cross_raw = (
        r"$$ \min \left\{ \begin{aligned} \sum_{i=1}^{N} \left[ a_i + \right. \\ "
        r"\left. + \sum_{j=1}^{M} b_j \end{aligned} \right. $$"
    )
    assert is_strictly_balanced_latex_pure(env_cross_raw[2:-2]) is False
    fixed_raw, rules_raw = normalize_display_formula_p9c(env_cross_raw)
    assert is_strictly_balanced_latex_pure(fixed_raw[2:-2]) is True
    assert fixed_raw.count(r"\left") == fixed_raw.count(r"\right") == 2
    assert fixed_raw.endswith(r"\end{aligned} \right. $$")
    assert "fm_balance_unmatched_left" in rules_raw

    # 7b. Already-doubled outer \right. \right. alongside inner orphan \left. is also cleanly repaired
    env_cross_dup = (
        r"$$ \min \left\{ \begin{aligned} \sum_{i=1}^{N} \left[ a_i + \right. \\ "
        r"\left. + \sum_{j=1}^{M} b_j \end{aligned} \right. \right. $$"
    )
    assert is_strictly_balanced_latex_pure(env_cross_dup[2:-2]) is False
    fixed_dup, _ = normalize_display_formula_p9c(env_cross_dup)
    assert is_strictly_balanced_latex_pure(fixed_dup[2:-2]) is True
    assert fixed_dup.count(r"\left") == fixed_dup.count(r"\right") == 2
    assert fixed_dup.endswith(r"\end{aligned} \right. $$")

    # 7c. Non-dot \left[ crossing \\ inside aligned (tall construct): close with \right. BEFORE \\, not after \end{aligned}
    cell_cross_tall = r"$$ \begin{aligned} \left[ \frac{a}{b} + c \\ d + e \right] \end{aligned} $$"
    assert is_strictly_balanced_latex_pure(cell_cross_tall[2:-2]) is False
    fixed_cell, _ = normalize_display_formula_p9c(cell_cross_tall)
    assert is_strictly_balanced_latex_pure(fixed_cell[2:-2]) is True
    assert r"\right. \\" in fixed_cell
    assert not fixed_cell.endswith(r"\end{aligned} \right. $$")

    # 7d. Crossing & column separator inside aligned / array and sibling { ... } { ... } brace groups
    amp_cross = r"$$ \begin{aligned} \left( x &+ y \right) \end{aligned} $$"
    assert is_strictly_balanced_latex_pure(amp_cross[2:-2]) is False
    fixed_amp, _ = normalize_display_formula_p9c(amp_cross)
    assert is_strictly_balanced_latex_pure(fixed_amp[2:-2]) is True
    assert r"\left" not in fixed_amp and r"\right" not in fixed_amp

    sib_brace = r"$$ {\left( a} {b \right)} $$"
    assert is_strictly_balanced_latex_pure(sib_brace[2:-2]) is False
    fixed_sib, _ = normalize_display_formula_p9c(sib_brace)
    assert is_strictly_balanced_latex_pure(fixed_sib[2:-2]) is True

    # 7e. Negative: valid outer \left\{ \begin{aligned}...\end{aligned} \right. and valid inner tall \left[...\right] untouched
    valid_env = (
        r"$$ \left\{ \begin{aligned} x &= \left[ \frac{a}{b} \right] \\ "
        r"y &= \left( \sum_{k=1}^{n} c_k \right) \end{aligned} \right. $$"
    )
    assert is_strictly_balanced_latex_pure(valid_env[2:-2]) is True
    out_valid, rules_valid = normalize_display_formula_p9c(valid_env)
    assert out_valid == valid_env and not rules_valid



@pytest.mark.asyncio
async def test_unwrap_frac_wrapped_bordered_array_and_renderback_gate() -> None:
    import numpy as np

    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        FormulaRenderBackMetrics,
        run_v150_formula_visual_rescue,
        select_and_evaluate_formula_bestofn,
        unwrap_frac_wrapped_bordered_array,
    )

    # 1. Deterministic bordered-array unwrapper positive & negative guards
    bad_tex = r"\frac{\left|\begin{array}{ccc} x_1 & x_2 & x_3 \\ 1 & 2 & 3 \end{array}\right|}{y}"
    expected_tex = r"\begin{array}{c|ccc} & x_1 & x_2 & x_3 \\ \hline y & 1 & 2 & 3 \end{array}"
    assert unwrap_frac_wrapped_bordered_array(bad_tex) == expected_tex
    # Negative: 1-column spec, 3-row body, long/nested denom, or ordinary fraction remain untouched
    assert unwrap_frac_wrapped_bordered_array(r"\frac{\left|\begin{array}{c} a \\ b \end{array}\right|}{y}") == (
        r"\frac{\left|\begin{array}{c} a \\ b \end{array}\right|}{y}"
    )
    three_row = r"\frac{\left|\begin{array}{cc} a & b \\ c & d \\ e & f \end{array}\right|}{y}"
    assert unwrap_frac_wrapped_bordered_array(three_row) == three_row
    long_denom = r"\frac{\left|\begin{array}{cc} a & b \\ c & d \end{array}\right|}{" + ("x" * 33) + "}"
    assert unwrap_frac_wrapped_bordered_array(long_denom) == long_denom
    assert unwrap_frac_wrapped_bordered_array(r"\frac{a + b}{c + d}") == r"\frac{a + b}{c + d}"

    # 2. Best-of-N Render-Back gate accepts strong visual confirmation for frac_wraps_array
    rb_v1 = FormulaRenderBackMetrics(
        compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.25, aspect_log_err=0.55
    )
    rb_good = FormulaRenderBackMetrics(
        compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.68, aspect_log_err=0.10
    )
    ok, why, win, _ = select_and_evaluate_formula_bestofn(
        v1_latex=bad_tex,
        rb_v1=rb_v1,
        candidates=[("vlm_v0", bad_tex, rb_v1), ("det_v1_unwrap", expected_tex, rb_good)],
    )
    assert ok is True and why == "ACCEPT_V149_ANOMALY_FIX:frac_wraps_array" and win == expected_tex

    # Negative: weak rb_score (<0.50), small rb_delta (<0.25), or insufficient ar_delta (>-0.15) rejected without peer consensus
    for bad_rb in (
        FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.49, aspect_log_err=0.10),
        FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.50, aspect_log_err=0.45),
        FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.48, aspect_log_err=0.35),
    ):
        ok_n, _, win_n, _ = select_and_evaluate_formula_bestofn(
            v1_latex=bad_tex,
            rb_v1=FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.26, aspect_log_err=0.55),
            candidates=[("vlm_v0", bad_tex, rb_v1), ("det_v1_unwrap", expected_tex, bad_rb)],
        )
        assert ok_n is False and win_n == bad_tex

    # 3. End-to-end Stage 4C synthesis picks up det_v1_unwrap even when VLM views repeat frac_wraps_array
    im = Image.new("RGB", (600, 300), (255, 255, 255))
    arr = np.asarray(im, dtype=np.uint8).copy()
    # Draw wide horizontal ink band matching the unwrapped bordered array aspect ratio (~4:1)
    arr[110:170, 80:360, :] = 0
    im_ink = Image.fromarray(arr)
    wide_ink = np.ones((60, 280), dtype=np.float32)
    tall_ink = np.ones((140, 100), dtype=np.float32)

    def _fake_renderer(tex: str) -> tuple[bool, int, Any, list[str]]:
        if r"\begin{array}{c|ccc}" in tex:
            return True, 0, wide_ink, []
        return True, 0, tall_ink, []

    async def _fake_vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return f"$$ {bad_tex} $$"

    layout = LayoutPageResult(
        blocks=[
            PPDocLayoutV4Block(
                category="display_formula",
                label="display_formula",
                confidence=0.95,
                polygon=[(70, 100), (370, 100), (370, 180), (70, 180)],
            )
        ],
        image_width=600,
        image_height=300,
    )
    md_in = f"Intro prose.\n\n$$ {bad_tex} $$\n\nOutro prose."
    events: list[dict[str, Any]] = []
    md_out, calls = await run_v150_formula_visual_rescue(
        im_ink,
        md_in,
        layout,
        _fake_vlm,
        events,
        formula_renderer=_fake_renderer,
    )
    im.close()
    im_ink.close()
    assert calls >= 1
    assert expected_tex in md_out and "Intro prose." in md_out and "Outro prose." in md_out
    assert any(e.get("accepted") and "frac_wraps_array" in str(e.get("reason", "")) for e in events)


@pytest.mark.asyncio
async def test_wide_singlebox_formula_unify_strict_prompt_1p5x_fallback() -> None:
    import numpy as np

    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        STRICT_FORMULA_PROMPT,
        run_v150_formula_visual_rescue,
    )

    im = Image.new("RGB", (900, 300), (255, 255, 255))
    layout = LayoutPageResult(
        blocks=[
            PPDocLayoutV4Block(
                category="display_formula",
                label="display_formula",
                confidence=0.92,
                polygon=[(50, 100), (750, 100), (750, 160), (50, 160)],
            )
        ],
        image_width=900,
        image_height=300,
    )
    md_in = "Before.\n\n$$ a + b $$\n\n$$ c + d $$\n\n$$ 12 $$\n\nAfter."
    ink_ok = np.ones((40, 200), dtype=np.float32)

    def _ok_renderer(_tex: str) -> tuple[bool, int, Any, list[str]]:
        return True, 0, ink_ok, []

    # 1. Attempt 1 (2.5x default prompt) emits fragmented "$$" -> fallback to Attempt 2 (1.5x STRICT_FORMULA_PROMPT)
    seen_calls: list[tuple[tuple[int, int], str]] = []

    async def _fallback_vlm(img: Image.Image, prompt: str, _max_tokens: int, **_kw: Any) -> str:
        seen_calls.append((img.size, prompt))
        if len(seen_calls) == 1:
            return "$$ a + b $$ $$ c + d $$ $$ 12 $$"
        return "$$ a + b + c + d + 12 $$"

    events_fb: list[dict[str, Any]] = []
    md_fb, calls_fb = await run_v150_formula_visual_rescue(
        im,
        md_in,
        layout,
        _fallback_vlm,
        events_fb,
        default_prompt="DEFAULT_P",
        formula_renderer=_ok_renderer,
    )
    assert calls_fb == 2 and len(seen_calls) == 2
    assert seen_calls[0][1] == "DEFAULT_P" and seen_calls[1][1] == STRICT_FORMULA_PROMPT
    assert seen_calls[1][0][0] < seen_calls[0][0][0]
    assert "$$ a + b + c + d + 12 $$" in md_fb and "Before." in md_fb and "After." in md_fb
    assert any(e.get("reason") == "ACCEPT_V150_WIDE_SINGLEBOX_FRAGMENT_UNIFY" for e in events_fb)

    # 2. Fast path: Attempt 1 succeeds immediately -> 0 extra fallback calls
    calls_fast_log: list[str] = []

    async def _fast_vlm(_img: Image.Image, prompt: str, _max_tokens: int, **_kw: Any) -> str:
        calls_fast_log.append(prompt)
        return "$$ a + b + c + d + 12 $$"

    events_fast: list[dict[str, Any]] = []
    md_fast, calls_fast = await run_v150_formula_visual_rescue(
        im,
        md_in,
        layout,
        _fast_vlm,
        events_fast,
        default_prompt="DEFAULT_P",
        formula_renderer=_ok_renderer,
    )
    assert calls_fast == 1 and calls_fast_log == ["DEFAULT_P"]
    assert "$$ a + b + c + d + 12 $$" in md_fast

    # 3. Negative guard: digit loss on both attempts rejected, markdown untouched
    async def _drop_digit_vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        return "$$ a + b + c + d $$"

    events_neg: list[dict[str, Any]] = []
    md_neg, _ = await run_v150_formula_visual_rescue(
        im,
        md_in,
        layout,
        _drop_digit_vlm,
        events_neg,
        default_prompt="DEFAULT_P",
        formula_renderer=_ok_renderer,
    )
    im.close()
    assert md_neg == md_in
    assert not any(e.get("reason") == "ACCEPT_V150_WIDE_SINGLEBOX_FRAGMENT_UNIFY" for e in events_neg)


@pytest.mark.asyncio
async def test_non_1to1_compile_fail_not_skipped_and_prefers_nearest_box() -> None:
    import numpy as np

    from uzhi_ocr_luma.zero_lora_v150_pipeline import run_v150_formula_visual_rescue

    # 3 layout boxes vs 2 markdown display formulas -> is_1to1 == False
    # Give box 0 a distinct width (120px) vs box 1 (240px) vs box 2 (360px) so we verify box 0 is cropped.
    im = Image.new("RGB", (800, 600), (255, 255, 255))
    arr = np.asarray(im, dtype=np.uint8).copy()
    arr[60:95, 50:170, :] = 0
    arr[220:260, 50:290, :] = 0
    arr[420:460, 50:410, :] = 0
    im_ink = Image.fromarray(arr)

    layout = LayoutPageResult(
        blocks=[
            PPDocLayoutV4Block(category="display_formula", label="display_formula", confidence=0.95, polygon=[(50, 55), (170, 55), (170, 100), (50, 100)]),
            PPDocLayoutV4Block(category="display_formula", label="display_formula", confidence=0.95, polygon=[(50, 215), (290, 215), (290, 265), (50, 265)]),
            PPDocLayoutV4Block(category="display_formula", label="display_formula", confidence=0.95, polygon=[(50, 415), (410, 415), (410, 465), (50, 465)]),
        ],
        image_width=800,
        image_height=600,
    )

    broken_tex = r"\unknowncmd{(a + b}"  # unbalanced_paren anomaly + pdflatex compile_fail
    fixed_tex = r"(a + b)"
    ink_ok = np.ones((40, 120), dtype=np.float32)

    def _compile_fail_renderer(tex: str) -> tuple[bool, int, Any, list[str]]:
        if r"\unknowncmd" in tex:
            return False, 1, None, ["Undefined control sequence"]
        return True, 0, ink_ok, []

    seen_widths: list[int] = []

    async def _rescue_vlm(img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        seen_widths.append(img.width)
        return f"$$ {fixed_tex} $$"

    md_in = f"Top.\n\n$$ {broken_tex} $$\n\nMid.\n\n$$ c = d $$\n\nEnd."
    events: list[dict[str, Any]] = []
    md_out, calls = await run_v150_formula_visual_rescue(
        im_ink,
        md_in,
        layout,
        _rescue_vlm,
        events,
        formula_renderer=_compile_fail_renderer,
    )
    assert calls >= 2
    assert f"$$ {fixed_tex} $$" in md_out and "$$ c = d $$" in md_out
    assert any(e.get("accepted") and e.get("reason") == "ACCEPT_V149_PDFLATEX_RESCUE" for e in events)
    # Box 0 (width=120) must be selected over box 2 (width=360); box 0 upscaled crop is strictly narrower than box 2's
    assert min(seen_widths) < 700

    # Negative guard: when compile_pass=True and rb_score < 0.05 on a non-1:1 page (blank/misaligned crop), still skip!
    im_blank = Image.new("RGB", (800, 600), (255, 255, 255))
    calls_blank_seen = 0

    async def _should_not_run_vlm(_img: Image.Image, _prompt: str, _max_tokens: int, **_kw: Any) -> str:
        nonlocal calls_blank_seen
        calls_blank_seen += 1
        return f"$$ {fixed_tex} $$"

    def _compile_pass_renderer(_tex: str) -> tuple[bool, int, Any, list[str]]:
        return True, 0, ink_ok, []

    events_skip: list[dict[str, Any]] = []
    md_skip, calls_skip = await run_v150_formula_visual_rescue(
        im_blank,
        "$$ (a + b $$\n\n$$ c = d $$",
        layout,
        _should_not_run_vlm,
        events_skip,
        formula_renderer=_compile_pass_renderer,
    )
    im.close()
    im_ink.close()
    im_blank.close()
    assert calls_skip == 0 and calls_blank_seen == 0 and md_skip == "$$ (a + b $$\n\n$$ c = d $$"


def test_balance_scoped_left_right_delimiters_and_downgrade() -> None:
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        balance_scoped_left_right_delimiters,
        detect_general_tex_anomalies,
        downgrade_mismatched_left_right_delimiters,
        is_pdflatex_formula_renderer_available,
        math_token_recall,
        render_latex_to_ink_local,
    )

    # 1. Cross-row \left. dangling inside aligned + extra \right. outside \end{aligned} (global count 3==3!)
    broken_aligned = (
        r"\min \left\{ \begin{aligned} "
        r"\sum_{s=1}^{NS} M_{1} \left[ SL_{s}^{+} + \right. \\ "
        r"\left. + \sum_{k} \left[ SL_{k}^{-} \right] "
        r"\end{aligned} \right. \right."
    )
    assert "unbalanced_scoped_left_right" in detect_general_tex_anomalies(broken_aligned)
    fixed = balance_scoped_left_right_delimiters(broken_aligned)
    assert fixed != broken_aligned
    assert r"\right. \end{aligned} \right." in fixed
    assert r"\right. \right." not in fixed
    # Strictly idempotent and anomaly resolved
    assert balance_scoped_left_right_delimiters(fixed) == fixed
    assert "unbalanced_scoped_left_right" not in detect_general_tex_anomalies(fixed)

    # Real pdflatex compilation verification when pdflatex is installed
    if is_pdflatex_formula_renderer_available():
        cp0, rc0, _, _ = render_latex_to_ink_local(broken_aligned)
        cp1, rc1, ink1, _ = render_latex_to_ink_local(fixed)
        assert (not cp0) or rc0 != 0
        assert cp1 and rc1 == 0 and ink1 is not None

    # 2. Array with column spec {c|c} and unmatched visible \right] in cell 0 + unclosed \left( before &
    broken_array = r"\begin{array}{c|c} a + b \right] & \left( c + d \\ e & f \end{array}"
    fixed_arr = balance_scoped_left_right_delimiters(broken_array)
    assert fixed_arr.startswith(r"\begin{array}{c|c} \left. a + b \right]")
    assert r"\left( c + d \right. \\" in fixed_arr
    assert balance_scoped_left_right_delimiters(fixed_arr) == fixed_arr

    # 3. Valid formulas with \leftarrow / \rightarrow / \& / \\[4pt] must remain byte-exact
    valid_tex = (
        r"\left\{ \begin{aligned} x \leftarrow \left[ a \& b \right] \\[4pt] "
        r"y \rightarrow \left( c + d \right) \end{aligned} \right."
    )
    assert balance_scoped_left_right_delimiters(valid_tex) == valid_tex
    assert "unbalanced_scoped_left_right" not in detect_general_tex_anomalies(valid_tex)

    # 4. Last-resort static delimiter downgrade preserves all visible math tokens
    deg = downgrade_mismatched_left_right_delimiters(broken_aligned)
    assert r"\left" not in deg and r"\right" not in deg
    assert r"\{" in deg and "[" in deg and "]" in deg
    broken_no_lr_dots = re.sub(r"\\(?:left|right)(?![A-Za-z])\s*\.", "", broken_aligned)
    assert math_token_recall(broken_no_lr_dots, deg) >= 0.99
    if is_pdflatex_formula_renderer_available():
        cp_d, rc_d, ink_d, _ = render_latex_to_ink_local(deg)
        assert cp_d and rc_d == 0 and ink_d is not None


@pytest.mark.asyncio
async def test_stage_a_scoped_left_right_zero_vlm_and_stage_b_delim_downgrade() -> None:
    import numpy as np

    from uzhi_ocr_luma.zero_lora_v150_pipeline import run_v150_formula_visual_rescue

    im = Image.new("RGB", (800, 300), (255, 255, 255))
    arr = np.asarray(im, dtype=np.uint8).copy()
    arr[60:110, 80:680, :] = 0
    arr[180:220, 80:400, :] = 0
    im_ink = Image.fromarray(arr)

    # Non-1:1 page (2 PP boxes vs 1 display formula) with globally balanced but scope-broken \left/\right
    layout = LayoutPageResult(
        blocks=[
            PPDocLayoutV4Block(category="display_formula", label="display_formula", confidence=0.95, polygon=[(75, 55), (685, 55), (685, 115), (75, 115)]),
            PPDocLayoutV4Block(category="display_formula", label="display_formula", confidence=0.90, polygon=[(75, 175), (405, 175), (405, 225), (75, 225)]),
        ],
        image_width=800,
        image_height=300,
    )
    broken = r"\left\{ \begin{aligned} a + \left[ b \right. \\ \left. + c \end{aligned} \right. \right."
    ink_ok = np.ones((40, 200), dtype=np.float32)

    def _scoped_renderer(tex: str) -> tuple[bool, int, Any, list[str]]:
        if r"\end{aligned} \right. \right." in tex:
            return False, 1, None, ["Missing \\right. inserted"]
        return True, 0, ink_ok, []

    vlm_called = 0

    async def _no_vlm(_img: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal vlm_called
        vlm_called += 1
        return ""

    events_a: list[dict[str, Any]] = []
    md_a, calls_a = await run_v150_formula_visual_rescue(
        im_ink,
        f"Intro.\n\n$$ {broken} $$\n\nOutro.",
        layout,
        _no_vlm,
        events_a,
        formula_renderer=_scoped_renderer,
    )
    assert calls_a == 0 and vlm_called == 0
    assert r"\right. \end{aligned} \right." in md_a
    assert r"\right. \right." not in md_a

    # Stage B fallback: when scoped heal still fails pdflatex and multi-view VLM fails (even with \left./\right. dots
    # or empty VLM output), last-resort static delimiter downgrade rescues compilation
    layout_1to1 = LayoutPageResult(
        blocks=[layout.blocks[0]],
        image_width=800,
        image_height=300,
    )
    stubborn = r"{\left[ x + y} + \left. z \right. \right]"

    def _strict_delim_renderer(tex: str) -> tuple[bool, int, Any, list[str]]:
        if r"\left" in tex or r"\right" in tex:
            return False, 1, None, ["Delimiter compile error"]
        return True, 0, ink_ok, []

    async def _empty_vlm(_img: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return ""

    events_b: list[dict[str, Any]] = []
    md_b, _calls_b = await run_v150_formula_visual_rescue(
        im_ink,
        f"Top.\n\n$$ {stubborn} $$\n\nBot.",
        layout_1to1,
        _empty_vlm,
        events_b,
        formula_renderer=_strict_delim_renderer,
    )
    im.close()
    im_ink.close()
    assert r"\left" not in md_b and r"\right" not in md_b
    assert "{[ x + y} + z ]" in md_b
    assert any(e.get("reason") == "ACCEPT_V150_COMPILE_FAIL_DELIM_DOWNGRADE" for e in events_b)


def test_v314_general_stability_guards() -> None:
    """Verify deterministic views, header-rowspan empty-pad probe, T2d grid consensus, KV prose, and bf hygiene."""
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_display_formula_p9c
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        FormulaRenderBackMetrics,
        _has_empty_padded_section_rows,
        _select_best_table_cluster,
        build_adaptive_formula_three_views,
        build_p4_upright_four_views,
        build_v148_four_views,
        deinterleave_parallel_kv_prose_blocks,
        select_and_evaluate_formula_bestofn,
    )

    # 1. All Stage-4A/4B/4C crop views use deterministic greedy decoding (temperature=0.0)
    im = Image.new("RGB", (800, 600), (255, 255, 255))
    v4_std, rb_std = build_v148_four_views(im, (40, 40, 760, 560))
    v4_p4, rb_p4 = build_p4_upright_four_views(im, (40, 40, 760, 560), direction="rot90_cw")
    v3_fm = build_adaptive_formula_three_views(im, (80, 120, 700, 180))
    try:
        assert len(v4_std) == 4 and all(v["temperature"] == 0.0 and v["top_p"] == 1.0 for v in v4_std)
        assert len(v4_p4) == 4 and all(v["temperature"] == 0.0 and v["top_p"] == 1.0 for v in v4_p4)
        assert len(v3_fm) == 3 and all(temp == 0.0 for _, temp, _ in v3_fm)
        assert len({im_f.size for im_f, _, _ in v3_fm}) >= 2
    finally:
        rb_std.close()
        rb_p4.close()
        for v in v4_std + v4_p4:
            v["image"].close()
        for im_f, _, _ in v3_fm:
            im_f.close()
        im.close()

    # 2. Header-rowspan table with >=2 empty-padded body section dividers still triggers probe; body rowspan does not
    hdr_rs_tbl = (
        "<table>"
        '<tr><td rowspan="2">Category</td><td rowspan="2">Class</td><td colspan="2">Details</td></tr>'
        "<tr><td>Code</td><td>Name</td></tr>"
        "<tr><td>Group One</td><td></td><td></td><td></td></tr>"
        "<tr><td>A</td><td>Alpha</td><td>C101</td><td>Item 1</td></tr>"
        "<tr><td>B</td><td>Beta</td><td>C102</td><td>Item 2</td></tr>"
        "<tr><td>Group Two</td><td></td><td></td><td></td></tr>"
        "<tr><td>C</td><td>Gamma</td><td>C201</td><td>Item 3</td></tr>"
        "<tr><td></td><td>Delta</td><td>C202</td><td>Item 4</td></tr>"
        "</table>"
    )
    assert _has_empty_padded_section_rows(hdr_rs_tbl) is True
    body_rs_tbl = hdr_rs_tbl.replace("<tr><td>C</td>", '<tr><td rowspan="2">C</td>').replace("<tr><td></td><td>Delta", "<tr><td>Delta")
    assert _has_empty_padded_section_rows(body_rs_tbl) is False

    # 3. Cross-cluster grid_n_agree rescues dropped columns when 2 views share exact (rows, cols) with header span diff
    v1_drop = (
        "<table>"
        "<tr><td>Sample</td><td>A</td><td>B</td></tr>"
        "<tr><td>s1</td><td>1.1</td><td>2.2</td></tr>"
        "<tr><td>s2</td><td>3.3</td><td>4.4</td></tr>"
        "<tr><td>s3</td><td>5.5</td><td>6.6</td></tr>"
        "<tr><td>s4</td><td>7.7</td><td>8.8</td></tr>"
        "</table>"
    )
    cand_5col_a = (
        "<table>"
        '<tr><td>Sample</td><td colspan="2">AB</td><td colspan="2">CD</td></tr>'
        "<tr><td>s1</td><td>1.1</td><td>2.2</td><td>10.1</td><td>20.2</td></tr>"
        "<tr><td>s2</td><td>3.3</td><td>4.4</td><td>30.3</td><td>40.4</td></tr>"
        "<tr><td>s3</td><td>5.5</td><td>6.6</td><td>50.5</td><td>60.6</td></tr>"
        "<tr><td>s4</td><td>7.7</td><td>8.8</td><td>70.7</td><td>80.8</td></tr>"
        "</table>"
    )
    cand_5col_b = (
        "<table>"
        "<tr><td>Sample</td><td>A</td><td>B</td><td>C</td><td>D</td></tr>"
        "<tr><td>s1</td><td>1.1</td><td>2.2</td><td>10.1</td><td>20.2</td></tr>"
        "<tr><td>s2</td><td>3.3</td><td>4.4</td><td>30.3</td><td>40.4</td></tr>"
        "<tr><td>s3</td><td>5.5</td><td>6.6</td><td>50.5</td><td>60.6</td></tr>"
        "<tr><td>s4</td><td>7.7</td><td>8.8</td><td>70.7</td><td>80.8</td></tr>"
        "</table>"
    )
    vm_t2d = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.66,
        "cand_rb": 0.60,
        "rb_delta": -0.06,
        "raw_rb_delta": -0.06,
        "v1_topo": 0.45,
        "cand_topo": 0.52,
        "delta_topo": 0.07,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
        "cand_span_balance_ok": True,
    }
    # Single cluster alone (grid_n_agree=1) must reject
    ok_one, _, _, _ = _select_best_table_cluster(
        v1_drop,
        [{"rep_view": "v1_tight2x_t0", "cand_html": cand_5col_a, "agree_views": ["v1_tight2x_t0"], "n_agree": 1}],
        [vm_t2d],
        ctx_before="",
        ctx_after="",
    )
    assert ok_one is False
    # Two separate n_agree=1 clusters sharing exact (5, 5) grid (grid_n_agree=2) accept via T2d
    ok_two, why_two, win_two, _ = _select_best_table_cluster(
        v1_drop,
        [
            {"rep_view": "v1_tight2x_t0", "cand_html": cand_5col_a, "agree_views": ["v1_tight2x_t0"], "n_agree": 1},
            {"rep_view": "v2_clahe2x_t0", "cand_html": cand_5col_b, "agree_views": ["v2_clahe2x_t0"], "n_agree": 1},
        ],
        [vm_t2d, {**vm_t2d, "cand_rb": 0.58, "rb_delta": -0.08}],
        ctx_before="",
        ctx_after="",
    )
    assert ok_two is True and why_two == "ACCEPT_V148_T2D_LOSSLESS_COL_RECOVERY" and win_two == cand_5col_a

    # 4. Parallel-KV prose de-interleaving preserves locked tables/formulas and is lossless & idempotent
    raw_kv_md = (
        "<table><tr><td>邮编：1 邮编：2</td></tr></table>\n\n"
        "## 联系机构\n\n"
        "北京 上海 深圳\n"
        "西城区甲路 5 号 16 层 虹口区乙路 248 号 5 层 福田区丙路 600 号 46F\n"
        "邮编：100033 邮编：200082 邮编：518038\n"
        "电话：010-1111 电话：021-2222 电话：0755-3333\n"
        "传真：010-4444 传真：021-5555 传真：0755-6666\n\n"
        "$$ x = 1 $$"
    )
    ev_kv: list[dict[str, Any]] = []
    fixed_kv = deinterleave_parallel_kv_prose_blocks(raw_kv_md, ev_kv)
    assert any(e.get("pillar") == "v150_deinterleave_parallel_kv_prose" and e.get("columns") == 3 for e in ev_kv)
    assert "<table><tr><td>邮编：1 邮编：2</td></tr></table>" in fixed_kv
    assert "$$ x = 1 $$" in fixed_kv
    assert fixed_kv.index("北京") < fixed_kv.index("邮编：100033") < fixed_kv.index("上海") < fixed_kv.index("邮编：200082") < fixed_kv.index("深圳") < fixed_kv.index("邮编：518038")
    assert deinterleave_parallel_kv_prose_blocks(fixed_kv, []) == fixed_kv

    # 5. Legacy TeX {\bf x} -> \mathbf{x} normalization & Stage-4C downgrade guard
    f_bf, r_bf = normalize_display_formula_p9c(r"$$ { \bf y } _ { B } = (a S + b T) { \bf x } _ { A } $$")
    assert r"\mathbf{y}" in f_bf and r"\mathbf{x}" in f_bf and "fm_legacy_bf_to_mathbf" in r_bf
    assert normalize_display_formula_p9c(f_bf) == (f_bf, [])

    rb_v1 = FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.60, aspect_log_err=0.05)
    rb_c = FormulaRenderBackMetrics(compile_pass=True, tex_rc=0, nonblank=True, rb_valid=True, rb_score=0.72, aspect_log_err=0.04)
    ok_bf, why_bf, _, _ = select_and_evaluate_formula_bestofn(
        v1_latex=r"\mathbf{y}_{B} = A \mathbf{x}_{A}",
        rb_v1=rb_v1,
        candidates=[("v0", r"{\bf y}_{B} = A {\bf x}_{A}", rb_c), ("v1", r"{\bf y}_{B} = A {\bf x}_{A}", rb_c)],
    )
    assert ok_bf is False and why_bf == "reject_G4_crop_spacing_or_op_drift"

    # 6. Colored full-width red/orange table header banner is NOT misclassified as a red seal
    from PIL import ImageDraw

    from uzhi_ocr_luma.zero_lora_v150_pipeline import detect_red_seal_in_crop

    banner_im = Image.new("RGB", (600, 300), (255, 255, 255))
    dr = ImageDraw.Draw(banner_im)
    dr.rectangle((0, 0, 599, 45), fill=(215, 70, 40))
    assert detect_red_seal_in_crop(banner_im, seal_overlap=False)[0] is False
    v4_ban, rb_ban = build_v148_four_views(banner_im, (0, 0, 600, 300))
    try:
        assert v4_ban[1]["view_id"] == "v2_clahe2x_t0"
    finally:
        rb_ban.close()
        for v in v4_ban:
            v["image"].close()
        banner_im.close()














