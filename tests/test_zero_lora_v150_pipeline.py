"""Comprehensive unit & end-to-end orchestration tests for the unified Strict Pure Tier-A v1.5.0 pipeline."""

from __future__ import annotations

import ast
import json
import pathlib
import re
import shutil
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from uzhi_ocr_luma import cli
from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.render_back_table_verifier import (
    rank_table_candidates_visually,
    render_html_table_grid_image,
    score_table_candidates_batch,
)
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    evaluate_v148_table_candidate_gate,
    evaluate_v149_giant_chunk_gate,
    evaluate_v150_p4_candidate_gate,
    is_pdflatex_formula_renderer_available,
    plan_giant_row_chunks,
    run_v150_formula_visual_rescue,
    stitch_row_chunked_tables,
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
    """Deterministic layout detector stub returning caller-supplied blocks."""

    def __init__(self, blocks: list[PPDocLayoutV4Block], w: int, h: int) -> None:
        self._blocks = blocks
        self._w = w
        self._h = h

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.35) -> LayoutPageResult:
        return LayoutPageResult(
            blocks=list(self._blocks),
            image_width=image.width or self._w,
            image_height=image.height or self._h,
            elapsed_ms=1.0,
        )


def _render_table_rgb(html: str, width: int, height: int) -> Image.Image:
    gray = render_html_table_grid_image(html, (width, height))
    return Image.fromarray(gray, mode="L").convert("RGB")


def _draw_rotated_table_patch(width: int = 220, height: int = 400) -> Image.Image:
    """Synthesize a tall 90°-rotated table crop with clear vertical word-line orientation."""
    upright = Image.new("RGB", (height, width), (255, 255, 255))
    draw = ImageDraw.Draw(upright)
    for row_idx in range(6):
        y = 18 + row_idx * 34
        for col_idx in range(4):
            x0 = 16 + col_idx * 94
            for ch in range(6):
                cx = x0 + ch * 10
                draw.rectangle((cx, y, cx + 4, y + 14), fill=(20, 20, 20))
    return upright.transpose(Image.Transpose.ROTATE_90)


def _draw_formula_patch(width: int = 300, height: int = 44) -> Image.Image:
    """Synthesize a crisp dark display-formula image strip for Render-Back tests."""
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    for k in range(14):
        x0 = 14 + k * 18
        draw.rectangle((x0, 10, x0 + 9, height - 10), fill=(15, 15, 15))
    return im


def _make_fake_ink_mask(h: int = 28, w: int = 160, density: str = "good") -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.float32)
    if density == "good":
        for k in range(14):
            x0 = 4 + k * 11
            mask[4 : h - 4, x0 : min(w, x0 + 6)] = 1.0
    else:
        mask[10:14, 5:22] = 1.0
    return mask


# ---------------------------------------------------------------------------
# 1. Pure-CPU Render-Back & VisualTableTopology Verification (No Mocks)
# ---------------------------------------------------------------------------


def test_real_pure_cpu_renderback_visual_table_verifier_ranks_true_grid_highest() -> None:
    """True HTML grid must outscore collapsed/truncated HTML on real Pure-CPU Render-Back."""
    true_html = (
        "<table>"
        "<tr><th>Region</th><th>Q1</th><th>Q2</th><th>Q3</th></tr>"
        "<tr><td>North</td><td>120</td><td>145</td><td>160</td></tr>"
        "<tr><td>South</td><td>98</td><td>112</td><td>134</td></tr>"
        "<tr><td>West</td><td>210</td><td>225</td><td>240</td></tr>"
        "</table>"
    )
    collapsed_html = (
        "<table>"
        "<tr><th>Region Q1 Q2</th><th>Q3</th></tr>"
        "<tr><td>North 120 145</td><td>160</td></tr>"
        "<tr><td>South 98 112</td><td>134</td></tr>"
        "<tr><td>West 210 225</td><td>240</td></tr>"
        "</table>"
    )
    truncated_html = (
        "<table>"
        "<tr><th>Region</th><th>Q1</th><th>Q2</th><th>Q3</th></tr>"
        "<tr><td>North</td><td>120</td><td>145</td><td>160</td></tr>"
        "</table>"
    )

    synthetic_crop = _render_table_rgb(true_html, 640, 260)
    try:
        scored = rank_table_candidates_visually(synthetic_crop, [collapsed_html, true_html, truncated_html])
        best = max(scored, key=lambda r: float(r["visual_align_score"]))
        assert best["candidate_index"] == 1  # true_html wins over collapsed & truncated
        assert float(scored[1]["visual_align_score"]) > float(scored[0]["visual_align_score"])
        assert float(scored[1]["visual_align_score"]) > float(scored[2]["visual_align_score"])

        batch = score_table_candidates_batch(synthetic_crop, collapsed_html, [true_html, truncated_html])
        assert batch[0]["rb_available"] is True
        assert batch[0]["topo_available"] is True
        assert batch[0]["cand_rb"] > batch[0]["v1_rb"]
        assert batch[0]["rb_delta"] > 0.0
    finally:
        synthetic_crop.close()

    blank = Image.new("RGB", (320, 160), (255, 255, 255))
    try:
        blank_res = score_table_candidates_batch(blank, true_html, [true_html])[0]
        assert blank_res["rb_available"] is False
        assert blank_res["topo_available"] is False
    finally:
        blank.close()


# ---------------------------------------------------------------------------
# 2. Full End-to-End Fixed 5-Stage Strict Pure Tier-A Execution & Modality Locks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_v150_strict_tierA_pipeline_fixed_order_and_modality_locks() -> None:
    """All Strict Pure Tier-A stages execute in fixed monotonic order with byte-exact modality locks."""
    page_w, page_h = 1000, 1400
    page = Image.new("RGB", (page_w, page_h), (255, 255, 255))

    # T0: empty <tr></tr> (triggers P9c) + ragged row (triggers Stage 3A multi-scale consensus)
    t0_html_v1 = (
        "<table><tr><td>Metric</td><td>A</td><td>B</td></tr>"
        "<tr></tr>"
        "<tr><td>Alpha</td><td>10</td><td>20</td></tr>"
        "<tr><td>Beta</td><td>30</td></tr>"
        "<tr><td>Gamma</td><td>40</td><td>50</td></tr></table>"
    )
    t0_html_clean = (
        "<table><tr><td>Metric</td><td>A</td><td>B</td></tr>"
        "<tr><td>Alpha</td><td>10</td><td>20</td></tr>"
        "<tr><td>Beta</td><td>30</td><td>35</td></tr>"
        "<tr><td>Gamma</td><td>40</td><td>50</td></tr></table>"
    )

    # T1: 90°-rotated sideways table -> Stage 4A P4_ROT90 upright breakthrough
    t1_html_v1 = (
        "<table><tr><td>Item</td><td>Val1 Val2</td></tr>"
        "<tr><td>RowA</td><td>11 12</td></tr>"
        "<tr><td>RowB</td><td>21 22</td></tr>"
        "<tr><td>RowC</td><td>31 32</td></tr></table>"
    )
    t1_html_upright = (
        "<table><tr><td>Item</td><td>Val1</td><td>Val2</td></tr>"
        "<tr><td>RowA</td><td>11</td><td>12</td></tr>"
        "<tr><td>RowB</td><td>21</td><td>22</td></tr>"
        "<tr><td>RowC</td><td>31</td><td>32</td></tr></table>"
    )

    # T2: visually weak table with zero empty-cell inflation -> Stage 4B W1 / Best-of-4 rescue
    t2_html_v1 = (
        "<table><tr><td>Code</td><td>Price Qty</td></tr>"
        "<tr><td>X1</td><td>100 5</td></tr>"
        "<tr><td>X2</td><td>200 8</td></tr>"
        "<tr><td>X3</td><td>300 9</td></tr></table>"
    )
    t2_html_fixed = (
        "<table><tr><td>Code</td><td>Price</td><td>Qty</td></tr>"
        "<tr><td>X1</td><td>100</td><td>5</td></tr>"
        "<tr><td>X2</td><td>200</td><td>8</td></tr>"
        "<tr><td>X3</td><td>300</td><td>9</td></tr></table>"
    )

    # F0: unbalanced -> Stage 3B 4-view formula MBR
    # F1: unicode ≤ failing pdflatex -> Stage 4C-A 0-VLM pdflatex compile repair
    # F2: suspicious tight \quad -> Stage 4C-B Visual Render-Back Best-of-3 rescue
    f0_v1 = r"E = (a + b"
    f0_fixed = r"E = (a + b)"
    f1_v1 = "x ≤ y"
    f1_healed = r"x \le  y"
    f2_v1 = r"x\quad ct + y = z"
    f2_fixed = r"x - ct + y = z"

    def _build_page() -> Image.Image:
        im = Image.new("RGB", (page_w, page_h), (255, 255, 255))
        t0_im = _render_table_rgb(t0_html_clean, 560, 150)
        im.paste(t0_im, (40, 60))
        t0_im.close()
        rot_im = _draw_rotated_table_patch(width=220, height=400)
        im.paste(rot_im, (700, 60))
        rot_im.close()
        t2_im = _render_table_rgb(t2_html_fixed, 440, 260)
        im.paste(t2_im, (40, 480))
        t2_im.close()
        fm_im = _draw_formula_patch(width=300, height=64)
        im.paste(fm_im, (40, 820))
        im.paste(fm_im, (40, 920))
        im.paste(fm_im, (40, 1020))
        fm_im.close()
        return im

    page = _build_page()

    stage1_md = (
        "For everyday users of the platform, this policy shift may, with luck, usher in\n\n"
        "more competition and more choice.\n\n"
        f"{t0_html_v1}\n\n"
        f"{t1_html_v1}\n\n"
        f"{t2_html_v1}\n\n"
        f"$$ {f0_v1} $$\n\n"
        f"$$ {f1_v1} $$\n\n"
        f"$$ {f2_v1} $$\n\n"
        "Closing remarks remain intact."
    )

    blocks = [
        _rect_block("table", 40, 60, 600, 210, confidence=0.96, rank=0),
        _rect_block("table", 700, 60, 920, 460, confidence=0.95, rank=1),
        _rect_block("table", 40, 480, 480, 740, confidence=0.94, rank=2),
        _rect_block("display_formula", 40, 820, 340, 884, confidence=0.93, rank=3),
        _rect_block("display_formula", 40, 920, 340, 984, confidence=0.93, rank=4),
        _rect_block("display_formula", 40, 1020, 340, 1084, confidence=0.93, rank=5),
    ]
    det = _StubLayoutDetector(blocks, page_w, page_h)

    vlm_prompts_seen: list[str] = []

    async def fake_vlm(
        img: Image.Image,
        prompt: str,
        max_tokens: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        vlm_prompts_seen.append(prompt)
        if "Transcribe this entire document page" in prompt:
            if len(vlm_prompts_seen) == 1:
                return stage1_md
            return (
                "For everyday users of the platform, this policy shift may, with luck, usher in\n\n"
                "more competition and more choice.\n\n"
                f"{t0_html_clean}\n\n"
                f"{t1_html_v1}\n\n"
                f"{t2_html_v1}\n\n"
                f"$$ {f0_fixed} $$\n\n"
                f"$$ {f1_v1} $$\n\n"
                f"$$ {f2_v1} $$\n\n"
                "Closing remarks remain intact."
            )
        if "LaTeX" in prompt and "table" not in prompt.lower():
            if max_tokens <= 1024:
                return f"$$ {f0_fixed} $$"
            return f"$$ {f2_fixed} $$"
        # Distinguish table crops cleanly by aspect ratio:
        #   T0 crop: wide ~3.1x (592x182)
        #   T1 upright rotated crop: ~1.7x (432x252), max_tokens >= 6144
        #   T2 crop: ~1.6x (472x292), max_tokens == 4096
        w, h = img.size
        if max_tokens >= 6144:
            return t1_html_upright
        if (w / max(1.0, float(h))) >= 2.2:
            return t0_html_clean
        return t2_html_fixed

    def fake_table_visual_scorer(
        crop_rgb: Image.Image,
        v1_html: str,
        candidates: list[str],
    ) -> list[dict[str, Any]]:
        w, h = crop_rgb.size
        out: list[dict[str, Any]] = []
        for cand in candidates:
            if "Item" in v1_html:
                if h > w:
                    out.append(
                        {
                            "rb_available": True,
                            "topo_available": True,
                            "v1_rb": 0.32,
                            "cand_rb": 0.32,
                            "rb_delta": 0.0,
                            "v1_topo": 0.28,
                            "cand_topo": 0.28,
                            "delta_topo": 0.0,
                            "v1_hyb": 0.25,
                            "v1_struct_factor": 0.90,
                            "cand_struct_factor": 0.90,
                            "v1_col_collapse": True,
                            "cand_col_collapse": True,
                            "cand_span_balance_ok": True,
                        }
                    )
                else:
                    improved = cand != v1_html and "<td>Val2</td>" in cand
                    out.append(
                        {
                            "rb_available": True,
                            "topo_available": True,
                            "v1_rb": 0.42,
                            "cand_rb": 0.80 if improved else 0.42,
                            "rb_delta": 0.38 if improved else 0.0,
                            "v1_topo": 0.40,
                            "cand_topo": 0.82 if improved else 0.40,
                            "delta_topo": 0.42 if improved else 0.0,
                            "v1_hyb": 0.34,
                            "v1_struct_factor": 0.90,
                            "cand_struct_factor": 1.00 if improved else 0.90,
                            "v1_col_collapse": True,
                            "cand_col_collapse": not improved,
                            "cand_span_balance_ok": True,
                        }
                    )
            elif "Code" in v1_html:
                improved = "<td>Qty</td>" in cand
                out.append(
                    {
                        "rb_available": True,
                        "topo_available": True,
                        "v1_rb": 0.50,
                        "cand_rb": 0.78 if improved else 0.50,
                        "rb_delta": 0.28 if improved else 0.0,
                        "v1_topo": 0.46,
                        "cand_topo": 0.79 if improved else 0.46,
                        "delta_topo": 0.33 if improved else 0.0,
                        "v1_hyb": 0.32,
                        "v1_struct_factor": 0.90,
                        "cand_struct_factor": 1.00 if improved else 0.90,
                        "v1_col_collapse": True,
                        "cand_col_collapse": not improved,
                        "cand_span_balance_ok": True,
                    }
                )
            else:
                out.append(
                    {
                        "rb_available": True,
                        "topo_available": True,
                        "v1_rb": 0.88,
                        "cand_rb": 0.88,
                        "rb_delta": 0.0,
                        "v1_topo": 0.86,
                        "cand_topo": 0.86,
                        "delta_topo": 0.0,
                        "v1_hyb": 0.80,
                        "v1_struct_factor": 1.0,
                        "cand_struct_factor": 1.0,
                        "v1_col_collapse": False,
                        "cand_col_collapse": False,
                        "cand_span_balance_ok": True,
                    }
                )
        return out

    def fake_formula_renderer(latex: str) -> tuple[bool, int, Any, list[str]]:
        if "≤" in latex:
            return False, 1, None, ["unicode_op"]
        if r"\quad" in latex:
            return True, 0, _make_fake_ink_mask(density="bad"), []
        return True, 0, _make_fake_ink_mask(density="good"), []

    cfg = AdaptiveHybridConfig(
        enable_p3c_crop_upgrade=False,
        enable_p3d_ragged_fullpage=False,
        enable_p3e_rotated_table_upright=False,
        enable_p5b_formula_refinement=False,
    )
    engine = AdaptiveHybrid1p5Engine(
        fake_vlm,
        layout_detector=det,
        config=cfg,
        table_visual_scorer=fake_table_visual_scorer,
        formula_renderer=fake_formula_renderer,
    )
    assert engine._zero_lora_v150_active() is True
    assert engine._prose_rejoin_v2_active() is True

    res = await engine.process_page(page)
    page.close()

    pillars = [e.get("pillar") for e in res.events if e.get("accepted") or e.get("applied")]
    expected_sequence = [
        "p9c_table_html_normalizer",
        "v14plus_multiscale_table_consensus",
        "v14plus_formula_mbr_4view",
        "v150_p4_rot90_upright",
        "v150_renderback_bestof4_table",
        "v150_formula_visual_rescue",
        "v150_prose_rejoin_v2",
    ]
    positions: list[int] = []
    for name in expected_sequence:
        assert name in pillars, f"Expected stage {name!r} to fire; got accepted pillars={pillars} (all={res.events})"
        positions.append(pillars.index(name))
    assert positions == sorted(positions), (
        f"Stages executed out of fixed order: {list(zip(expected_sequence, positions, strict=True))}"
    )

    # Verify BOTH zero-VLM Stage-A compile repair AND Stage-B Visual Render-Back fired
    fm_reasons = [e.get("reason") for e in res.events if e.get("pillar") == "v150_formula_visual_rescue" and e.get("accepted")]
    assert "ACCEPT_V147_PDFLATEX_COMPILE_REPAIR" in fm_reasons
    assert any(str(r).startswith("ACCEPT_V149_") for r in fm_reasons)

    # Verify all rescues landed cleanly in final markdown
    assert "<td>35</td>" in res.markdown
    assert "<td>Val2</td>" in res.markdown
    assert "<td>Qty</td>" in res.markdown
    assert f0_fixed in res.markdown
    assert f1_healed in res.markdown
    assert f2_fixed in res.markdown
    assert "usher in more competition and more choice." in res.markdown
    assert "Closing remarks remain intact." in res.markdown

    # Compare against `--no-prose-rejoin-v2`: exact TableLock + FormulaLock!
    vlm_prompts_seen.clear()
    page2 = _build_page()
    engine_no_rejoin = AdaptiveHybrid1p5Engine(
        fake_vlm,
        layout_detector=det,
        config=AdaptiveHybridConfig(
            enable_p3c_crop_upgrade=False,
            enable_p3d_ragged_fullpage=False,
            enable_p3e_rotated_table_upright=False,
            enable_p5b_formula_refinement=False,
            enable_prose_rejoin_v2=False,
        ),
        table_visual_scorer=fake_table_visual_scorer,
        formula_renderer=fake_formula_renderer,
    )
    res_no_rejoin = await engine_no_rejoin.process_page(page2)
    page2.close()
    assert "v150_prose_rejoin_v2" not in [e.get("pillar") for e in res_no_rejoin.events]
    assert "usher in\n\nmore competition and more choice." in res_no_rejoin.markdown
    ok_lock, why_lock = verify_v150_markdown_locks(
        res_no_rejoin.markdown, res.markdown, lock_tables=True, lock_formulas=True, lock_prose=False
    )
    assert ok_lock and why_lock == "ok"


# ---------------------------------------------------------------------------
# 3. Strict Pure Tier-A Table Gate Enforcement & Giant Row-Chunk Stitching
# ---------------------------------------------------------------------------


def test_strict_tierA_table_gates_accept_w1_t1_t3_t4_p4_and_reject_g2_g4() -> None:
    """Verify Strict Pure Tier-A gates accept W1/T1/T3/T4/P4 while rejecting G2 empty inflation & G4 caption pull."""
    # 1) W1 Direct Unlock (zero empty-cell inflation, single strong Render-Back + Topo gain)
    v1_w1 = (
        "<table>"
        "<tr><td>Name</td><td>A B</td></tr>"
        "<tr><td>R1</td><td>1 2</td></tr>"
        "<tr><td>R2</td><td>3 4</td></tr>"
        "<tr><td>R3</td><td>5 6</td></tr>"
        "</table>"
    )
    cand_w1 = (
        "<table>"
        "<tr><td>Name</td><td>A</td><td>B</td></tr>"
        "<tr><td>R1</td><td>1</td><td>2</td></tr>"
        "<tr><td>R2</td><td>3</td><td>4</td></tr>"
        "<tr><td>R3</td><td>5</td><td>6</td></tr>"
        "</table>"
    )
    strong_vis = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.48,
        "cand_rb": 0.72,
        "rb_delta": 0.24,
        "v1_topo": 0.45,
        "cand_topo": 0.74,
        "delta_topo": 0.29,
        "v1_struct_factor": 1.00,
        "cand_struct_factor": 1.00,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok_w1, why_w1, _ = evaluate_v148_table_candidate_gate(v1_w1, cand_w1, n_agree=1, vis_metrics=strong_vis)
    assert ok_w1 and why_w1 == "ACCEPT_W1_RB_TOPO_DIRECT_UNLOCK"

    # 2) Strict G2 lock MUST reject empty-cell inflation on non-broken v1 (NO uncollapse/header exceptions!)
    cand_empty_inflated = (
        "<table>"
        "<tr><td>Name</td><td>A</td><td>B</td></tr>"
        "<tr><td>R1</td><td>1</td><td>2</td></tr>"
        "<tr><td>R2</td><td>3</td><td>4</td></tr>"
        "<tr><td>R3</td><td>5</td><td></td></tr>"
        "</table>"
    )
    ok_g2, why_g2, _ = evaluate_v148_table_candidate_gate(
        v1_w1, cand_empty_inflated, n_agree=3, vis_metrics=strong_vis
    )
    assert not ok_g2 and why_g2 == "reject_G2_empty_cell_inflation"

    # 3) G4 external caption pull guard
    v1_small = (
        "<table><tr><td>Item</td><td>Val</td></tr>"
        "<tr><td>A</td><td>10</td></tr><tr><td>B</td><td>20</td></tr></table>"
    )
    cand_caption_pull = (
        "<table><tr><td colspan='2'>Table 1 Quarterly Financial Summary</td></tr>"
        "<tr><td>Item</td><td>Val</td></tr>"
        "<tr><td>A</td><td>10</td></tr><tr><td>B</td><td>20</td></tr></table>"
    )
    ok_cap, why_cap, _ = evaluate_v148_table_candidate_gate(
        v1_small,
        cand_caption_pull,
        n_agree=3,
        ctx_before="Table 1 Quarterly Financial Summary",
        vis_metrics=strong_vis,
    )
    assert not ok_cap and why_cap == "reject_G4_external_caption_pull"

    # 4) P4_ROT90 massive upright breakthrough (`ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH`)
    # Sideways v1 had inflated empty cells & wrong column count; upright rescue fixes structure (-6 empty cells)
    v1_p4_sideways = (
        "<table>"
        "<tr><td>Name</td><td></td><td>A</td><td></td><td>B</td></tr>"
        "<tr><td>R1</td><td></td><td>1</td><td></td><td>2</td></tr>"
        "<tr><td>R2</td><td></td><td>3</td><td></td><td>4</td></tr>"
        "<tr><td>R3</td><td>5</td><td>6</td><td></td><td></td></tr>"
        "</table>"
    )
    cand_p4_upright = (
        "<table>"
        "<tr><td>Name</td><td>A</td><td>B</td></tr>"
        "<tr><td>R1</td><td>1</td><td>2</td></tr>"
        "<tr><td>R2</td><td>3</td><td>4</td></tr>"
        "<tr><td>R3</td><td>5</td><td>6</td></tr>"
        "</table>"
    )
    p4_vis = {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.25,
        "cand_rb": 0.72,
        "rb_delta": 0.47,
        "v1_topo": 0.22,
        "cand_topo": 0.70,
        "delta_topo": 0.48,
        "v1_struct_factor": 0.90,
        "cand_struct_factor": 1.00,
        "v1_col_collapse": True,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
    }
    ok_p4, why_p4, _ = evaluate_v150_p4_candidate_gate(
        v1_p4_sideways, cand_p4_upright, n_agree=1, vis_metrics=p4_vis
    )
    assert ok_p4 and why_p4 in {
        "ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH",
        "ACCEPT_W1_RB_TOPO_COLLAPSE_FIX",
    }
    # Explicitly verify ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH fires when slight latex formatting differs
    v1_p4_math = v1_p4_sideways.replace("R1", "$x_1$").replace("R2", "$x_2$").replace("R3", "$x_3$")
    cand_p4_plain = cand_p4_upright.replace("R1", "x1").replace("R2", "x2").replace("R3", "x3")
    ok_p4_bt, why_p4_bt, _ = evaluate_v150_p4_candidate_gate(
        v1_p4_math, cand_p4_plain, n_agree=2, vis_metrics=p4_vis
    )
    assert ok_p4_bt and why_p4_bt == "ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH"


def test_giant_row_chunk_plan_stitch_and_gate() -> None:
    """Verify P1_GIANT_ROW_CHUNK slices, deduplicates repeated headers, and passes visual gate."""
    giant = Image.new("RGB", (1200, 1800), (255, 255, 255))
    draw = ImageDraw.Draw(giant)
    for r in range(28):
        y = 30 + r * 60
        draw.rectangle((40, y, 1160, y + 18), fill=(30, 30, 30))
    chunks, meta = plan_giant_row_chunks(giant, target_chunk_px=1_000_000)
    giant.close()
    assert len(chunks) >= 2 and meta["n_chunks"] >= 2
    for ch in chunks:
        ch.close()

    c1 = (
        "<table>"
        "<tr><td>ID</td><td>Score</td><td>Note</td></tr>"
        "<tr><td>1</td><td>90</td><td>ok</td></tr>"
        "<tr><td>2</td><td>91</td><td>ok</td></tr>"
        "</table>"
    )
    c2 = (
        "<table>"
        "<tr><td>ID</td><td>Score</td><td>Note</td></tr>"
        "<tr><td>3</td><td>92</td><td>ok</td></tr>"
        "<tr><td>4</td><td>93</td><td>ok</td></tr>"
        "</table>"
    )
    stitched, why = stitch_row_chunked_tables([c1, c2], expect_repeated_header=True)
    assert stitched is not None and why == "stitch_ok"
    assert stitched.count("<tr>") == 5

    v1_short = (
        "<table>"
        "<tr><td>ID</td><td>Score</td><td>Note</td></tr>"
        "<tr><td>1</td><td>90</td><td>ok</td></tr>"
        "<tr><td>2</td><td>91</td><td>ok</td></tr>"
        "<tr><td>3</td><td>92</td><td>ok</td></tr>"
        "</table>"
    )
    ok_g, why_g = evaluate_v149_giant_chunk_gate(
        v1_short,
        stitched,
        {
            "rb_available": True,
            "topo_available": True,
            "v1_rb": 0.55,
            "cand_rb": 0.76,
            "v1_struct_factor": 1.0,
            "cand_struct_factor": 1.0,
            "v1_topo": 0.52,
            "delta_topo": 0.20,
            "v1_col_collapse": False,
            "cand_col_collapse": False,
            "cand_span_balance_ok": True,
        },
    )
    assert ok_g and why_g == "ACCEPT_V149_P1_GIANT_ROW_CHUNK"


# ---------------------------------------------------------------------------
# 4. Graceful Fallback When pdflatex Is Absent
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_formula_visual_rescue_graceful_noop_when_pdflatex_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing pdflatex must degrade cleanly with 0 VLM calls and untouched markdown."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert is_pdflatex_formula_renderer_available() is False

    img = Image.new("RGB", (600, 400), (255, 255, 255))
    md = "Before.\n\n$$ x\\quad ct = 0 $$\n\nAfter."
    layout = LayoutPageResult(
        blocks=[_rect_block("display_formula", 60, 120, 540, 180, confidence=0.95, rank=0)],
        image_width=600,
        image_height=400,
        elapsed_ms=1.0,
    )
    events: list[dict[str, Any]] = []

    async def fail_if_called(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("VLM should not be called when pdflatex is unavailable")

    out_md, calls = await run_v150_formula_visual_rescue(img, md, layout, fail_if_called, events, formula_renderer=None)
    img.close()
    assert out_md == md
    assert calls == 0
    assert any(e.get("reason") == "pdflatex_unavailable" for e in events)


# ---------------------------------------------------------------------------
# 5. Config Defaults, Pure 1-Pass Isolation & CLI Flag Matrix
# ---------------------------------------------------------------------------


def test_config_and_cli_defaults_match_general_production_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default mode is unified 1.5-Stage Zero-LoRA (`adaptive_1p5`); internal `pure_1pass` fallback works cleanly."""
    for env_k in [
        "UZHI_OCR_LUMA_PIPELINE_MODE",
        "UZHI_OCR_LUMA_ENABLE_ZERO_LORA_V150_WEAPONS",
        "UZHI_OCR_LUMA_ENABLE_PROSE_REJOIN_V2",
        "UZHI_OCR_LUMA_TABLE_CROP_LORA_NAME",
    ]:
        monkeypatch.delenv(env_k, raising=False)

    cfg_default = UzhiOCRLumaConfig()
    assert cfg_default.pipeline_mode == "adaptive_1p5"
    assert cfg_default.effective_zero_lora_v150_weapons() is True
    assert cfg_default.effective_prose_rejoin_v2() is True
    assert cfg_default.stage0_max_slide_sat == 15.0

    parser = cli.build_parser()
    args_1p = parser.parse_args(["parse", "doc.png", "--pipeline-mode", "1pass"])
    cfg_1p = cli.build_config_from_args(args_1p)
    assert cfg_1p.pipeline_mode == "pure_1pass"
    assert cfg_1p.effective_zero_lora_v150_weapons() is False
    assert cfg_1p.effective_prose_rejoin_v2() is False

    args_v150 = parser.parse_args(["parse", "doc.png"])
    cfg_v150 = cli.build_config_from_args(args_v150)
    assert cfg_v150.pipeline_mode == "adaptive_1p5"
    assert cfg_v150.effective_zero_lora_v150_weapons() is True
    assert cfg_v150.effective_prose_rejoin_v2() is True
    assert cfg_v150.enable_v150_multiview_consensus is True
    assert cfg_v150.enable_v150_renderback_table_rescue is True
    assert cfg_v150.enable_v150_p4_rot90_rescue is True
    assert cfg_v150.enable_v150_formula_visual_rescue is True

    args_optout = parser.parse_args(
        [
            "parse",
            "doc.png",
            "--pipeline-mode",
            "adaptive_1p5",
            "--no-prose-rejoin-v2",
            "--disable-v150-p4-rot90-rescue",
            "--disable-v150-formula-visual-rescue",
        ]
    )
    cfg_optout = cli.build_config_from_args(args_optout)
    assert cfg_optout.effective_zero_lora_v150_weapons() is True
    assert cfg_optout.effective_prose_rejoin_v2() is False
    assert cfg_optout.enable_v150_p4_rot90_rescue is False
    assert cfg_optout.enable_v150_formula_visual_rescue is False

    args_lora = parser.parse_args(
        ["parse", "doc.png", "--pipeline-mode", "adaptive_1p5", "--table-crop-lora-name", "tbl_lora"]
    )
    cfg_lora = cli.build_config_from_args(args_lora)
    assert cfg_lora.has_lora_adapters() is True
    assert cfg_lora.effective_zero_lora_v150_weapons() is False


# ---------------------------------------------------------------------------
# 6. End-to-End Batch Directory CLI & Client Verification
# ---------------------------------------------------------------------------


def test_cli_parse_directory_batch_and_pure_1pass_isolation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`uzhi-ocr-luma parse <dir>` parses images/PDFs end-to-end with summary & skip-existing."""
    in_dir = tmp_path / "inputs"
    nested = in_dir / "nested"
    nested.mkdir(parents=True)
    for p in [in_dir / "a.png", in_dir / "b.png", nested / "c.png"]:
        im = Image.new("RGB", (320, 240), (255, 255, 255))
        im.save(p)
        im.close()

    call_log: list[str] = []

    sample_broken_prose = (
        "For everyday users of the platform, this policy shift may, with luck, usher in\n\n"
        "more competition and more choice."
    )
    sample_rejoined_prose = (
        "For everyday users of the platform, this policy shift may, with luck, usher in "
        "more competition and more choice."
    )

    async def fake_call_page(
        self: UzhiOCRLumaClient,
        http: Any,
        sem: Any,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int | None = None,
        model_override: str | None = None,
        resize_long_edge: bool = True,
        temperature: float | None = None,
        top_p: float | None = None,
        **_kw: Any,
    ) -> str:
        call_log.append(f"{image.width}x{image.height}")
        return sample_broken_prose

    monkeypatch.setattr(UzhiOCRLumaClient, "_call_page_async", fake_call_page)

    out_1p = tmp_path / "out_1pass"
    cli.main(["parse", str(in_dir), "-o", str(out_1p), "--pipeline-mode", "1pass", "--md-only"])
    assert len(call_log) == 2
    assert (out_1p / "a.md").read_text(encoding="utf-8") == sample_broken_prose
    assert not (out_1p / "a_pages.json").exists()
    summary_1p = json.loads((out_1p / "run_summary.json").read_text(encoding="utf-8"))
    assert summary_1p["pipeline_mode"] == "pure_1pass"
    assert summary_1p["zero_lora_v150_weapons"] is False
    assert summary_1p["succeeded"] == 2

    call_log.clear()
    out_v150 = tmp_path / "out_v150"
    # Default CLI parse without sidecar MUST fail-fast with SystemExit(2)
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["parse", str(in_dir), "-o", str(out_v150), "--recursive"])
    assert exc_info.value.code == 2

    # Explicit --allow-degraded-env permits running unified adaptive_1p5 without an ONNX sidecar
    cli.main(
        [
            "parse",
            str(in_dir),
            "-o",
            str(out_v150),
            "--recursive",
            "--allow-degraded-env",
        ]
    )
    assert len(call_log) == 3
    assert (out_v150 / "a.md").read_text(encoding="utf-8") == sample_rejoined_prose
    assert (out_v150 / "nested" / "c.md").exists()
    assert (out_v150 / "a_pages.json").exists()

    call_log.clear()
    cli.main(
        [
            "parse",
            str(in_dir),
            "-o",
            str(out_v150),
            "--recursive",
            "--skip-existing",
            "--allow-degraded-env",
        ]
    )
    assert len(call_log) == 0
    summary_skip = json.loads((out_v150 / "run_summary.json").read_text(encoding="utf-8"))
    assert summary_skip["skipped"] == 3 and summary_skip["succeeded"] == 0
    assert summary_skip["pipeline_mode"] == "adaptive_1p5"


def test_eval_omnidocbench_script_end_to_end(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public scripts/eval_omnidocbench.py runs cleanly through UzhiOCRLumaClient."""
    import importlib.util

    script_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "eval_omnidocbench.py"
    spec = importlib.util.spec_from_file_location("eval_omnidocbench_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    im = Image.new("RGB", (320, 240), (255, 255, 255))
    im.save(img_dir / "sample_01.png")
    im.close()

    async def fake_call_page(
        self: UzhiOCRLumaClient,
        http: Any,
        sem: Any,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int | None = None,
        model_override: str | None = None,
        resize_long_edge: bool = True,
        temperature: float | None = None,
        top_p: float | None = None,
        **_kw: Any,
    ) -> str:
        return "# Sample\n\nClean content."

    monkeypatch.setattr(UzhiOCRLumaClient, "_call_page_async", fake_call_page)

    out_dir = tmp_path / "eval_out"
    rc = mod.main(
        ["--images", str(img_dir), "--output", str(out_dir), "--concurrency", "2", "--allow-degraded-env"]
    )
    assert rc == 0
    assert (out_dir / "predictions" / "sample_01.md").read_text(encoding="utf-8") == "# Sample\n\nClean content."
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["pipeline_mode"] == "adaptive_1p5"
    assert summary["written"] == 1 and summary["errors"] == {}


def test_eval_omnidocbench_multiprocess_workers_and_launch_vllm_flags(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--workers N shards pending images cleanly across workers & pins multi-endpoint URLs."""
    import importlib.util
    import subprocess

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "eval_omnidocbench.py"
    spec = importlib.util.spec_from_file_location("eval_omnidocbench_mp_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img_dir = tmp_path / "imgs_mp"
    img_dir.mkdir()
    for idx in range(4):
        im = Image.new("RGB", (64, 64), (255, 255, 255))
        im.save(img_dir / f"page_{idx:02d}.png")
        im.close()

    launched: list[tuple[list[str], list[str]]] = []

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            names_path = pathlib.Path(cmd[cmd.index("--names-txt") + 1])
            summary_path = pathlib.Path(cmd[cmd.index("--summary-out") + 1])
            shard_names = [line.strip() for line in names_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            launched.append((cmd, shard_names))
            summary_path.write_text(
                json.dumps(
                    {
                        "written": len(shard_names),
                        "errors": {},
                        "runtime_readiness": {"status_line": "sidecar=ACTIVE"},
                    }
                ),
                encoding="utf-8",
            )

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(mod.subprocess, "Popen", lambda cmd: _FakeProc(cmd))

    out_dir = tmp_path / "eval_mp_out"
    rc = mod.main(
        [
            "--images",
            str(img_dir),
            "--output",
            str(out_dir),
            "--vllm-url",
            "http://127.0.0.1:8096/v1,http://127.0.0.1:8097/v1",
            "--workers",
            "2",
            "--concurrency",
            "8",
            "--allow-degraded-env",
        ]
    )
    assert rc == 0
    assert len(launched) == 2
    urls = [cmd[cmd.index("--vllm-url") + 1] for cmd, _ in launched]
    assert urls == ["http://127.0.0.1:8096/v1", "http://127.0.0.1:8097/v1"]
    all_sharded = [n for _, s in launched for n in s]
    assert sorted(all_sharded) == ["page_00.png", "page_01.png", "page_02.png", "page_03.png"]
    assert all(cmd[cmd.index("--workers") + 1] == "1" for cmd, _ in launched)

    merged = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert merged["workers"] == 2 and merged["written"] == 4 and merged["errors"] == {}

    monkeypatch.undo()
    launch_sh = repo_root / "scripts" / "launch_vllm.sh"
    res = subprocess.run(["bash", "-n", str(launch_sh)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    sh_text = launch_sh.read_text(encoding="utf-8")
    assert "UZHI_OCR_LUMA_BATCH_INVARIANT" in sh_text
    assert 'UZHI_OCR_LUMA_BATCH_INVARIANT:-1' in sh_text
    assert "VLLM_BATCH_INVARIANT=1" in sh_text
    assert "FLASH_ATTN" in sh_text
    assert "UZHI_OCR_LUMA_PREFIX_CACHING" in sh_text



# ---------------------------------------------------------------------------
# 7. Static Strict Pure Tier-A & Open-Source Hygiene Audit Across src/
# ---------------------------------------------------------------------------


def test_zero_excluded_rules_and_open_source_hygiene() -> None:
    """Confirm 0% banned C-class / excluded rules, 0% dataset rules, and 0% private host paths."""
    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src" / "uzhi_ocr_luma"
    banned_everywhere = (
        "armi_short_block_guard",
        "phantom_empty_tr",
        "dedup_large_numeric",
        "notebook_derule",
        "p5_derule",
        "mbr_v2c_v3_v3_vj",
        "option a-v9",
        "det_quad_minus",
        "w4m1",
        "s4_text",
    )
    excluded_from_live_pipeline = (
        "accept_v149_h6_strong_double_visual",
        "accept_v149_phantom_empty_tr_canon",
        "accept_v149_det_quad_minus_rb",
        "accept_v150_p5_derule_structural_fix",
    )
    dataset_tokens = (
        "omnidocbench",
        "theeconomist",
        "scihub",
        "yanbao",
        "bostonglobe",
        "ground_truth",
    )
    host_path_re = re.compile(r"/(?:data\d|home|storage)/", re.IGNORECASE)

    live_pipeline_files = {
        "zero_lora_v150_pipeline.py",
        "text_precision_rescue.py",
        "adaptive_hybrid_1p5.py",
        "render_back_table_verifier.py",
        "config.py",
        "cli.py",
        "client.py",
        "serve.py",
    }
    v150_modules = live_pipeline_files | {"zero_lora_v150_weapons.py", "zero_lora_v14plus_refiner.py", "prose_rejoin_v2.py"}

    for py_path in sorted(src_dir.glob("*.py")):
        raw = py_path.read_text(encoding="utf-8")
        low_raw = raw.lower()
        for bad in banned_everywhere:
            assert bad not in low_raw, f"Banned token {bad!r} found in {py_path.name}"
        assert not host_path_re.search(raw), f"Hardcoded host path found in {py_path.name}"

        if py_path.name in live_pipeline_files:
            for excl in excluded_from_live_pipeline:
                assert excl not in low_raw, f"Excluded non-Tier-A rule {excl!r} found in live module {py_path.name}"

        if py_path.name in v150_modules:
            tree = ast.parse(raw)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    low_s = node.value.lower()
                    for tok in dataset_tokens:
                        assert tok not in low_s, f"Dataset/GT token {tok!r} found in {py_path.name}"
