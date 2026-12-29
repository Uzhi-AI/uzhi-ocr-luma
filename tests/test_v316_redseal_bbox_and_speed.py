"""Comprehensive unit & integration tests for Uzhi-OCR-Luma v3.1.6 production bug fixes.

Covers all 4 verified live production fixes:
1. `suppress_red_seal_rgb` v2: black-under-red stroke contrast recovery on both synthetic
   semi-opaque red-over-black text and real Muxi financial statement Page 1 (+ pure-PIL parity).
2. Stage-4B Gate G1 `ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY`: accepts `( ) -> (一)`,
   `附注 -> 附注五`, empty-cell fills, and financial comma/dot or blur recoveries on identical
   `(47 x 6)` grids when `has_red_seal=True` or `is_low_blur=True`, while preserving exact
   `reject_G1_identical_structure_churn` on clean non-seal non-blur tables and strictly rejecting
   digit drops or empty-cell inflation.
3. `production_1p5` financial table latency fix: skips `v149_giant_row_chunk` on structurally
   healthy tall tables (`v1_rb >= 0.56, v1_topo >= 0.48, not v1_broken, not v1_cc`), runs only
   1 focused deterministic clean view (`v2_redseal_clean_2p2x` / `v2_blur_sharp_2p2x`) on healthy
   red-seal/blur tall tables, runs 0 VLM calls on healthy clean sharp tall tables, and still runs
   full Bo4 + giant row chunking when Stage-1 IS broken/collapsed.
4. `build_structured_content_list()` vertical-band bbox pairing (never crossing table boundaries
   or letting `seal` boxes steal title bboxes) + `dedup_top_red_seal_echo_title()` duplicate
   leading title dedup under top red-seal presence.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from uzhi_ocr_luma import (
    __version__,
    build_structured_content_list,
    dedup_top_red_seal_echo_title,
    evaluate_v148_table_candidate_gate,
    run_v150_renderback_table_rescue,
    suppress_red_seal_rgb,
)
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block

MUXI_SYNC_PDF_PATH = Path(os.environ.get("UZHI_LOCAL_FIN_SAMPLE_PDF", "__unset_uzhi_local_fin_sample.pdf"))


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


def _red_ratio(im: Image.Image) -> float:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    redness = arr[..., 0] - np.maximum(arr[..., 1], arr[..., 2])
    return float(np.mean(redness > 30.0))


def _make_table_image(width: int = 1200, height: int = 1800, *, with_red_seal: bool = False) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    for r in range(18):
        y = 120 + r * 80
        draw.line([(40, y), (width - 40, y)], fill=(25, 25, 25), width=2)
    for c in range(7):
        x = 40 + c * ((width - 80) // 6)
        draw.line([(x, 120), (x, 1560)], fill=(25, 25, 25), width=2)
    for r in range(17):
        y = 140 + r * 80
        for c in range(6):
            x0 = 56 + c * ((width - 80) // 6)
            for k in range(5):
                draw.rectangle((x0 + k * 14, y, x0 + k * 14 + 7, y + 20), fill=(22, 22, 22))
    if with_red_seal:
        arr = np.asarray(im, dtype=np.float32)
        yy, xx = np.ogrid[:height, :width]
        cx, cy = width // 2, 420
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = ((dist >= 80) & (dist <= 115)) | (dist <= 40)
        # Semi-opaque crimson red ink over both white paper and black text strokes
        arr[ring, 0] = np.where(arr[ring, 0] > 180, 232.0, 175.0)
        arr[ring, 1] = np.where(arr[ring, 1] > 180, 58.0, 42.0)
        arr[ring, 2] = np.where(arr[ring, 2] > 180, 58.0, 42.0)
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    return im


def _build_muxi_47x6_table(*, note_hdr: str = "附注", row1_note: str = "( )", extra_empty: bool = False) -> str:
    rows = [
        f"<tr><th>项目</th><th>{note_hdr}</th><th>2025年3月31日</th><th>2024年12月31日</th><th>2023年12月31日</th><th>2022年12月31日</th></tr>",
        f"<tr><td>货币资金</td><td>{row1_note}</td><td>5,694,613,345.14</td><td>1,029,191,174.67</td><td>890,123,456.78</td><td>450,000,000.00</td></tr>",
    ]
    for i in range(2, 47):
        if i in (3, 7, 12, 18, 25):
            rows.append(f"<tr><td>空科目{i}</td><td></td><td></td><td></td><td></td><td></td></tr>")
        elif extra_empty and i == 4:
            rows.append(f"<tr><td>应收科目{i}</td><td></td><td></td><td>{i},000,000.00</td><td>{i},000,000.00</td><td>{i},000,000.00</td></tr>")
        else:
            rows.append(
                f"<tr><td>应收科目{i}</td><td>({i})</td><td>{i},123,456.78</td><td>{i},000,000.00</td><td>{i},500,000.00</td><td>{i},250,000.00</td></tr>"
            )
    return "<table>" + "".join(rows) + "</table>"


def _healthy_vm(
    *,
    v1_rb: float = 0.78,
    cand_rb: float = 0.78,
    v1_topo: float = 0.74,
    delta_topo: float = 0.0,
) -> dict[str, Any]:
    return {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": v1_rb,
        "cand_rb": cand_rb,
        "rb_delta": round(cand_rb - v1_rb, 6),
        "v1_topo": v1_topo,
        "delta_topo": delta_topo,
        "v1_hyb": round(0.5 * (v1_rb + v1_topo), 6),
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
    }


# ---------------------------------------------------------------------------
# 1. `suppress_red_seal_rgb` v2 (Black-Under-Red Stroke Contrast Recovery)
# ---------------------------------------------------------------------------


def test_suppress_red_seal_rgb_v2_synthetic_black_under_red_and_pil_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    assert __version__ == "3.2.2"
    # Build synthetic image with:
    # - white paper (255, 255, 255)
    # - pure red stamp on white paper (236, 56, 56) -> should recover near white (255)
    # - semi-opaque red stamp sitting over black text stroke (178, 48, 48) -> v1 left faint gray 178,
    #   v2 MUST stretch contrast dark (R << 120) so VLM cleanly reads occluded chars like `五` and `一`!
    # - pure black non-red text (20, 20, 20) -> 100% untouched
    arr = np.full((80, 120, 3), 255, dtype=np.uint8)
    arr[10:70, 10:110] = (236, 56, 56)  # red stamp over paper
    arr[25:55, 35:55] = (178, 48, 48)   # semi-opaque red over black stroke (previously faint 178 gray!)
    arr[25:55, 70:90] = (145, 35, 35)   # darker red-over-black stroke
    arr[2:8, 2:30] = (20, 20, 20)       # untouched black text outside stamp
    img = Image.fromarray(arr, mode="RGB")

    cleaned, ratio_before = suppress_red_seal_rgb(img)
    out = np.asarray(cleaned, dtype=np.float32)

    assert ratio_before > 0.45
    assert _red_ratio(cleaned) < 0.001
    # Pure red stamp over paper fades cleanly to white
    assert float(out[12:20, 12:20].mean()) >= 250.0
    # Semi-opaque red over black text regains dark contrast (far darker than raw R=178!)
    assert float(out[25:55, 35:55].mean()) < 105.0
    assert float(out[25:55, 70:90].mean()) < 45.0
    # Non-red pixels (white paper + normal black ink) remain 100% pixel-exact untouched
    assert np.array_equal(out[2:8, 2:30].astype(np.uint8), arr[2:8, 2:30])
    assert np.array_equal(out[0:2, 0:120].astype(np.uint8), arr[0:2, 0:120])

    # Pure-PIL fallback matches numpy output closely
    import uzhi_ocr_luma.zero_lora_v150_pipeline as pipe_mod

    monkeypatch.setattr(pipe_mod, "np", None)
    cleaned_pil, ratio_pil = pipe_mod.suppress_red_seal_rgb(img)
    assert ratio_pil == pytest.approx(ratio_before, abs=1e-4)
    diff = np.abs(np.asarray(cleaned_pil, dtype=np.int16) - out.astype(np.int16))
    assert int(diff.max()) <= 1


@pytest.mark.skipif(not MUXI_SYNC_PDF_PATH.is_file(), reason="Real Muxi financial PDF not present on this host")
def test_suppress_red_seal_rgb_v2_on_real_muxi_page1() -> None:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(MUXI_SYNC_PDF_PATH))
    try:
        page = doc[0]
        try:
            bmp = page.render(scale=200.0 / 72.0)
            try:
                page1 = bmp.to_pil().convert("RGB").copy()
            finally:
                bmp.close()
        finally:
            page.close()
    finally:
        doc.close()

    arr_before = np.asarray(page1, dtype=np.float32)
    redness = arr_before[..., 0] - np.maximum(arr_before[..., 1], arr_before[..., 2])
    # Pixels with strong red stamp over dark underlying ink strokes (high redness + dipped R channel)
    strong_red = redness > 45.0
    bg_r = float(np.clip(np.percentile(arr_before[..., 0][strong_red], 80.0), 205.0, 252.0))
    red_over_ink = strong_red & (arr_before[..., 0] < bg_r - 35.0)
    black_mask = arr_before.max(axis=2) < 80.0

    cleaned, ratio_before = suppress_red_seal_rgb(page1)
    ratio_after = _red_ratio(cleaned)
    arr_after = np.asarray(cleaned, dtype=np.float32)

    assert ratio_before > 0.008
    assert ratio_after < ratio_before * 0.05
    # Normal black ink stays dark and essentially untouched
    assert float(arr_after[black_mask].mean()) < 60.0
    assert abs(float(arr_after[black_mask].mean()) - float(arr_before[black_mask].mean())) < 5.0
    # Dark ink strokes sitting underneath the red stamp become significantly darker than raw R
    assert int(red_over_ink.sum()) > 100
    assert float(arr_after[red_over_ink].mean()) < float(arr_before[..., 0][red_over_ink].mean()) - 25.0


# ---------------------------------------------------------------------------
# 2. Gate G1 `ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY`
# ---------------------------------------------------------------------------


def test_gate_g1_redseal_blur_cell_recovery_accepts_and_protects() -> None:
    v1_47x6 = _build_muxi_47x6_table(note_hdr="附注", row1_note="( )")
    cand_recovered = _build_muxi_47x6_table(note_hdr="附注五", row1_note="(一)")
    vm = _healthy_vm(v1_rb=0.78, cand_rb=0.78)

    # 1. With has_red_seal=True on identical (47x6) grid -> ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY
    ok_rs, why_rs, aud_rs = evaluate_v148_table_candidate_gate(
        v1_47x6,
        cand_recovered,
        n_agree=1,
        vis_metrics=vm,
        has_red_seal=True,
    )
    assert ok_rs is True
    assert why_rs == "ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY"
    assert aud_rs["orig_tr"] == 47 and aud_rs["cand_tr"] == 47
    assert aud_rs["orig_cols"] == 6 and aud_rs["cand_cols"] == 6
    assert aud_rs["cell_recovery"]["filled_empty_or_paren"] is True
    assert aud_rs["cell_recovery"]["header_or_note_char_recovery"] is True

    # 2. Clean non-seal non-blur table -> 100% identical v3.1.5 reject_G1_identical_structure_churn!
    ok_clean, why_clean, _ = evaluate_v148_table_candidate_gate(
        v1_47x6,
        cand_recovered,
        n_agree=2,
        vis_metrics=vm,
        has_red_seal=False,
        is_low_blur=False,
    )
    assert ok_clean is False
    assert why_clean == "reject_G1_identical_structure_churn"

    # 3. Candidate that drops even a single digit MUST be rejected even with has_red_seal=True!
    cand_drop_digit = cand_recovered.replace("5,694,613,345.14", "5,694,613,345.1")
    ok_dd, why_dd, _ = evaluate_v148_table_candidate_gate(
        v1_47x6,
        cand_drop_digit,
        n_agree=1,
        vis_metrics=vm,
        has_red_seal=True,
    )
    assert ok_dd is False
    assert why_dd == "reject_G1_identical_structure_churn"

    # 4. Candidate that adds empty cells (delta_empty_cells > 0) MUST be rejected!
    cand_more_empty = _build_muxi_47x6_table(note_hdr="附注五", row1_note="(一)", extra_empty=True)
    ok_emp, why_emp, _ = evaluate_v148_table_candidate_gate(
        v1_47x6,
        cand_more_empty,
        n_agree=1,
        vis_metrics=vm,
        has_red_seal=True,
    )
    assert ok_emp is False

    # 5. Blurred table with financial comma/dot fix OR cand_rb gain >= 0.015 is accepted
    v1_blur = _build_muxi_47x6_table(note_hdr="附注", row1_note="(一)").replace(
        "5,694,613,345.14", "5694613345.14"
    )
    cand_blur_punct = _build_muxi_47x6_table(note_hdr="附注", row1_note="(一)")
    ok_bp, why_bp, _ = evaluate_v148_table_candidate_gate(
        v1_blur,
        cand_blur_punct,
        n_agree=1,
        vis_metrics=_healthy_vm(v1_rb=0.72, cand_rb=0.72),
        is_low_blur=True,
    )
    assert ok_bp is True
    assert why_bp == "ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY"

    # 6. Blurred table with digit clarity fix & cand_rb gain >= +0.015 is accepted
    v1_blur_digit = _build_muxi_47x6_table(note_hdr="附注", row1_note="(一)").replace(
        "5,694,613,345.14", "5,694,613,345.84"
    )
    cand_blur_digit = _build_muxi_47x6_table(note_hdr="附注", row1_note="(一)")
    ok_bd, why_bd, _ = evaluate_v148_table_candidate_gate(
        v1_blur_digit,
        cand_blur_digit,
        n_agree=1,
        vis_metrics=_healthy_vm(v1_rb=0.72, cand_rb=0.74),
        is_low_blur=True,
    )
    assert ok_bd is True
    assert why_bd == "ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY"


# ---------------------------------------------------------------------------
# 3. `production_1p5` Financial Table Latency Fix
# ---------------------------------------------------------------------------


def test_latency_fix_healthy_tall_tables_skip_giant_chunks_and_use_focused_view() -> None:
    v1_47x6 = _build_muxi_47x6_table(note_hdr="附注", row1_note="( )")
    cand_47x6 = _build_muxi_47x6_table(note_hdr="附注五", row1_note="(一)")
    layout = LayoutPageResult(
        blocks=[
            _rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0),
            _rect_block("seal", 450, 260, 750, 560, confidence=0.91, rank=1),
        ],
        image_width=1200,
        image_height=1800,
    )

    def _healthy_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [_healthy_vm(v1_rb=0.78, cand_rb=0.78, v1_topo=0.74, delta_topo=0.0) for _ in cands]

    # Case A: Healthy tall red-seal table -> ONLY 1 focused clean view, 0 giant chunks, ACCEPTS cell recovery!
    red_page = _make_table_image(with_red_seal=True)
    seen_calls_a = 0

    async def _vlm_a(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal seen_calls_a
        seen_calls_a += 1
        return cand_47x6

    events_a: list[dict[str, Any]] = []
    out_a, calls_a = asyncio.run(
        run_v150_renderback_table_rescue(
            red_page,
            v1_47x6,
            layout,
            _vlm_a,
            events_a,
            table_visual_scorer=_healthy_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls_a == 1 and seen_calls_a == 1
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events_a)
    bo4_ev = [e for e in events_a if e.get("pillar") == "v150_renderback_bestof4_table"]
    assert len(bo4_ev) == 1
    assert bo4_ev[0]["accepted"] is True
    assert bo4_ev[0]["reason"] == "ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY"
    assert "<th>附注五</th>" in out_a
    assert "<td>(一)</td>" in out_a

    # Case B: Healthy tall red-seal table where focused clean view returns NO recovery -> STILL 1 call, 0 giant chunks!
    events_b: list[dict[str, Any]] = []

    async def _vlm_b(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return v1_47x6

    out_b, calls_b = asyncio.run(
        run_v150_renderback_table_rescue(
            red_page,
            v1_47x6,
            layout,
            _vlm_b,
            events_b,
            table_visual_scorer=_healthy_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls_b == 1
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events_b)
    assert out_b == v1_47x6

    # Case C: Healthy tall CLEAN SHARP table (no red seal, no blur, only >=4 empty rows) -> 0 VLM calls!
    clean_page = _make_table_image(with_red_seal=False)
    clean_layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0)],
        image_width=1200,
        image_height=1800,
    )
    v1_clean_dirty_num = v1_47x6.replace("5,694,613,345.14", "5 694 613 345.14")

    async def _never_called(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        raise AssertionError("VLM must NOT be called on a clean sharp healthy tall financial table")

    events_c: list[dict[str, Any]] = []
    out_c, calls_c = asyncio.run(
        run_v150_renderback_table_rescue(
            clean_page,
            v1_clean_dirty_num,
            clean_layout,
            _never_called,
            events_c,
            table_visual_scorer=_healthy_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls_c == 0
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events_c)
    assert "<td>5,694,613,345.14</td>" in out_c  # P9c-5h still applied deterministically!

    # Case D: Structurally collapsed table (`v1_cc=True` / `v1_rb < 0.56`) -> full Bo4 + giant row chunk STILL runs!
    def _collapsed_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.45,
                "cand_rb": 0.45,
                "rb_delta": 0.0,
                "v1_topo": 0.40,
                "delta_topo": 0.0,
                "v1_hyb": 0.42,
                "v1_col_collapse": True,
                "cand_col_collapse": True,
                "cand_span_balance_ok": True,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
            }
            for _ in cands
        ]

    events_d: list[dict[str, Any]] = []
    _, calls_d = asyncio.run(
        run_v150_renderback_table_rescue(
            clean_page,
            v1_47x6,
            clean_layout,
            _vlm_b,
            events_d,
            table_visual_scorer=_collapsed_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls_d >= 6  # 4 Bo4 views + >=2 giant row chunks
    assert any(e.get("pillar") == "v149_giant_row_chunk" for e in events_d)

    # Case E: Healthy tall blurry (non-red-seal) table -> ONLY 1 focused blur-sharp view, 0 giant chunks!
    blur_page = clean_page.filter(ImageFilter.GaussianBlur(radius=2.5))
    events_e: list[dict[str, Any]] = []
    _, calls_e = asyncio.run(
        run_v150_renderback_table_rescue(
            blur_page,
            v1_47x6,
            clean_layout,
            _vlm_b,
            events_e,
            table_visual_scorer=_healthy_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls_e == 1
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events_e)


# ---------------------------------------------------------------------------
# 4. Vertical-Band BBox Pairing + Top Red-Seal Duplicate Title Dedup
# ---------------------------------------------------------------------------


def test_build_structured_content_list_muxi_page1_vertical_band_pairing() -> None:
    # Mimics real Muxi Page 1:
    # - 3 plain-text centered titles emitted without `#` BEFORE the table
    # - PP-DocLayout-v4 classified them as `doc_title` / `paragraph_title` at y=55..105
    # - A `seal` overlaps the top title area at y=40..170
    # - Table spans [132, 108, 880, 843]
    # - Bottom footer/signature `text` sits at y=854..920
    md_p0 = (
        "示例集成电路（上海）股份有限公司\n\n"
        "合并资产负债表\n\n"
        "（除特别注明外，金额单位均为人民币元）\n\n"
        "<table><tr><th>项目</th><th>期末余额</th></tr>"
        "<tr><td>货币资金</td><td>5,694,613,345.14</td></tr></table>\n\n"
        "法定代表人：陈维良  主管会计工作负责人：XXX  会计机构负责人：YYY"
    )
    layout_p0 = LayoutPageResult(
        blocks=[
            _rect_block("seal", 400, 40, 580, 170, rank=0),
            _rect_block("doc_title", 310, 55, 690, 70, rank=1),
            _rect_block("paragraph_title", 420, 73, 580, 88, rank=2),
            _rect_block("paragraph_title", 340, 90, 660, 105, rank=3),
            _rect_block("table", 132, 108, 880, 843, rank=4),
            _rect_block("text", 132, 854, 880, 920, rank=5),
        ],
        image_width=1000,
        image_height=1000,
    )

    cl = build_structured_content_list([md_p0], [layout_p0], [(1000, 1000)])
    assert [it["type"] for it in cl] == ["text", "text", "text", "table", "text"]

    # ALL 3 pre-table titles get top-of-page bboxes (y2 <= 120, NEVER bottom y > 800, NEVER seal!)
    for idx in range(3):
        bb = cl[idx]["bbox"]
        assert bb[3] <= 120, f"Pre-table title {idx} got wrong bbox {bb}"
        assert bb != [400, 40, 580, 170], "Seal box must NEVER be assigned to title"
    assert cl[0]["bbox"] == [310, 55, 690, 70]
    assert cl[1]["bbox"] == [420, 73, 580, 88]
    assert cl[2]["bbox"] == [340, 90, 660, 105]

    # Table gets exact table bbox
    assert cl[3]["bbox"] == [132, 108, 880, 843]

    # Post-table signature text gets bottom bbox (y1 >= 830)
    assert cl[4]["bbox"] == [132, 854, 880, 920]
    assert cl[4]["bbox"][1] >= 830

    # Extra pre-table prose line when layout only has 3 top boxes MUST NOT steal bottom footer bbox!
    md_extra_top = (
        "示例集成电路（上海）股份有限公司\n\n"
        "合并资产负债表\n\n"
        "（除特别注明外，金额单位均为人民币元）\n\n"
        "2025年3月31日\n\n"
        "<table><tr><th>项目</th><th>期末余额</th></tr></table>\n\n"
        "法定代表人：陈维良"
    )
    cl_extra = build_structured_content_list([md_extra_top], [layout_p0], [(1000, 1000)])
    assert "bbox" not in cl_extra[3]  # 4th pre-table text must NOT cross table to steal y=854..920!
    assert cl_extra[5]["bbox"] == [132, 854, 880, 920]


def test_dedup_top_red_seal_echo_title() -> None:
    dup_md = (
        "示例集成电路（上海）股份有限公司\n\n"
        "示例集成电路（上海）股份有限公司\n\n"
        "合并资产负债表\n\n"
        "<table><tr><td>货币资金</td><td>100.00</td></tr></table>"
    )
    layout_top_seal = LayoutPageResult(
        blocks=[
            _rect_block("seal", 400, 40, 580, 170, confidence=0.92, rank=0),
            _rect_block("table", 132, 200, 880, 843, confidence=0.96, rank=1),
        ],
        image_width=1000,
        image_height=1000,
    )
    layout_bottom_seal_only = LayoutPageResult(
        blocks=[
            _rect_block("table", 132, 200, 880, 750, confidence=0.96, rank=0),
            _rect_block("seal", 650, 780, 850, 940, confidence=0.92, rank=1),
        ],
        image_width=1000,
        image_height=1000,
    )

    # 1. Collapses duplicate leading company title when top seal is present
    cleaned, changed = dedup_top_red_seal_echo_title(dup_md, layout_top_seal)
    assert changed is True
    assert cleaned.count("示例集成电路（上海）股份有限公司") == 1
    assert "合并资产负债表" in cleaned
    assert "<table><tr><td>货币资金</td><td>100.00</td></tr></table>" in cleaned

    # Idempotent on second call
    cleaned2, changed2 = dedup_top_red_seal_echo_title(cleaned, layout_top_seal)
    assert changed2 is False
    assert cleaned2 == cleaned

    # 2. Also handles paragraph 1 starting with `paragraph_0 + "\n"`
    dup_para1 = (
        "示例集成电路（上海）股份有限公司\n\n"
        "示例集成电路（上海）股份有限公司\n"
        "合并资产负债表\n\n"
        "<table><tr><td>货币资金</td><td>100.00</td></tr></table>"
    )
    cleaned_p1, changed_p1 = dedup_top_red_seal_echo_title(dup_para1, layout_top_seal)
    assert changed_p1 is True
    assert cleaned_p1.count("示例集成电路（上海）股份有限公司") == 1
    assert "合并资产负债表" in cleaned_p1

    # 3. Untouched when NO top seal is present (layout=None or bottom seal only)
    untouched_none, ch_none = dedup_top_red_seal_echo_title(dup_md, None)
    assert ch_none is False
    assert untouched_none == dup_md

    untouched_bot, ch_bot = dedup_top_red_seal_echo_title(dup_md, layout_bottom_seal_only)
    assert ch_bot is False
    assert untouched_bot == dup_md

    # 4. Never touches legitimate non-duplicate lines even with top seal
    non_dup = (
        "示例集成电路（上海）股份有限公司\n\n"
        "合并资产负债表\n\n"
        "（除特别注明外，金额单位均为人民币元）"
    )
    same_nd, ch_nd = dedup_top_red_seal_echo_title(non_dup, layout_top_seal)
    assert ch_nd is False
    assert same_nd == non_dup


def test_end_to_end_client_adaptive_1p5_dedups_top_seal_and_pairs_bboxes() -> None:
    from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig

    class _MockMuxiLayoutDetector:
        def detect(self, _img: Image.Image, *, conf_threshold: float = 0.25) -> LayoutPageResult:
            del conf_threshold
            return LayoutPageResult(
                blocks=[
                    _rect_block("seal", 400, 40, 580, 170, confidence=0.92, rank=0),
                    _rect_block("doc_title", 310, 55, 690, 70, confidence=0.95, rank=1),
                    _rect_block("paragraph_title", 420, 73, 580, 88, confidence=0.95, rank=2),
                    _rect_block("paragraph_title", 340, 90, 660, 105, confidence=0.95, rank=3),
                    _rect_block("table", 132, 108, 880, 843, confidence=0.97, rank=4),
                    _rect_block("text", 132, 854, 880, 920, confidence=0.93, rank=5),
                ],
                image_width=1000,
                image_height=1000,
            )

    raw_stage1 = (
        "示例集成电路（上海）股份有限公司\n\n"
        "示例集成电路（上海）股份有限公司\n\n"
        "合并资产负债表\n\n"
        "（除特别注明外，金额单位均为人民币元）\n\n"
        "<table><tr><th>项目</th><th>附注</th><th>期末余额</th></tr>"
        "<tr><td>货币资金</td><td>(一)</td><td>5,694,613,345.14</td></tr>"
        "<tr><td>应收账款</td><td>(二)</td><td>37,099,364.73</td></tr></table>\n\n"
        "法定代表人：陈维良"
    )
    cfg = UzhiOCRLumaConfig(
        serve_profile="production_1p5",
        strict_runtime_deps=False,
        enable_v150_multiview_consensus=False,
        enable_v150_renderback_table_rescue=False,
        enable_v150_p4_rot90_rescue=False,
        enable_v150_formula_visual_rescue=False,
        enable_text_precision_rescue=False,
    )
    client = UzhiOCRLumaClient(
        cfg,
        call_vlm_override=lambda _im, _p: raw_stage1,
        layout_detector_override=_MockMuxiLayoutDetector(),
    )
    page_img = Image.new("RGB", (1000, 1000), (255, 255, 255))
    res = asyncio.run(client.parse_images_async([page_img], doc_name="muxi_p1.pdf"))

    assert res["md_content"].count("示例集成电路（上海）股份有限公司") == 1
    cl = res["content_list"]
    assert [it["type"] for it in cl] == ["text", "text", "text", "table", "text"]
    assert all(cl[i]["bbox"][3] <= 120 for i in range(3))
    assert cl[3]["bbox"] == [132, 108, 880, 843]
    assert cl[4]["bbox"] == [132, 854, 880, 920]
