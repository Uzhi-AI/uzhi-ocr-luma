"""Comprehensive unit & integration tests for Uzhi-OCR-Luma v3.1.4 upgrades.

Covers:
1. Physics-based selective red-seal optical suppression & blur-aware sharpening
   (tested on BOTH real Muxi financial statement Page 1 and synthetic images).
2. Stage-4B Table Bo4 red-seal view injection (`v2_redseal_clean_2p2x`), blur sharpening,
   dense/tall financial table high-res guard, and overlapping row-band chunking.
3. P9c-5h universal financial thousands-separator & decimal hygiene (dot-for-comma AND
   space-for-comma) with strict zero-text-deletion & non-financial safety guards.
4. Production serving profile (`UZHI_OCR_LUMA_PROFILE=production_1p5`) and Prism-compatible
   Shape-A output contract (`content_list`, `page_metrics`, `results`, `/parse` & `/file_parse`).
"""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from uzhi_ocr_luma import (
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    __version__,
    build_structured_content_list,
    build_structured_tables,
    sharpen_blurry_crop,
    suppress_red_seal_rgb,
)
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.serve import create_app
from uzhi_ocr_luma.zero_lora_v14plus_refiner import normalize_table_html_p9c
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    build_v148_four_views,
    compute_laplacian_blur_var,
    plan_giant_row_chunks,
    run_v150_renderback_table_rescue,
    should_force_dense_table_refinement,
    stitch_row_chunked_tables,
)

MUXI_PDF_PATH = Path(os.environ.get("UZHI_LOCAL_FIN_SAMPLE_PDF", "__unset_uzhi_local_fin_sample.pdf"))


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


def _make_text_table_image(width: int = 640, height: int = 420, *, with_red_seal: bool = False) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    # Draw crisp dark table grid & black text strokes
    for r in range(7):
        y = 30 + r * 52
        draw.line([(24, y), (width - 24, y)], fill=(25, 25, 25), width=2)
    for c in range(5):
        x = 24 + c * ((width - 48) // 4)
        draw.line([(x, 30), (x, 342)], fill=(25, 25, 25), width=2)
    for r in range(6):
        y = 44 + r * 52
        for c in range(4):
            x0 = 40 + c * ((width - 48) // 4)
            for k in range(6):
                draw.rectangle((x0 + k * 14, y, x0 + k * 14 + 7, y + 18), fill=(20, 20, 20))
    if with_red_seal:
        # Overlay semi-transparent crimson company seal directly over table cells
        arr = np.asarray(im, dtype=np.float32)
        yy, xx = np.ogrid[:height, :width]
        cx, cy = width // 2, height // 2
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = ((dist >= 72) & (dist <= 96)) | (dist <= 34)
        # Red ink absorbs green/blue while leaving red high; black ink underneath stays dark
        arr[ring, 0] = np.minimum(arr[ring, 0], 235.0)
        arr[ring, 1] = np.minimum(arr[ring, 1], 65.0)
        arr[ring, 2] = np.minimum(arr[ring, 2], 65.0)
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    return im


def _red_ratio(im: Image.Image) -> float:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    redness = arr[..., 0] - np.maximum(arr[..., 1], arr[..., 2])
    return float(np.mean(redness > 30.0))


# ---------------------------------------------------------------------------
# 1. Physics-Based Red-Seal Suppression & Blur-Aware Sharpening
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not MUXI_PDF_PATH.is_file(), reason="Real Muxi financial PDF not present on this host")
def test_red_seal_suppression_on_real_muxi_page1() -> None:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(MUXI_PDF_PATH))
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
    black_mask = arr_before.max(axis=2) < 80.0
    assert int(black_mask.sum()) > 10_000

    cleaned, ratio_before = suppress_red_seal_rgb(page1)
    ratio_after = _red_ratio(cleaned)

    assert ratio_before > 0.008, f"Expected real Page 1 red_ratio > 0.008, got {ratio_before}"
    assert ratio_after < ratio_before * 0.05, f"Red seal did not drop >=95%: before={ratio_before}, after={ratio_after}"

    arr_after = np.asarray(cleaned, dtype=np.float32)
    black_mean_before = float(arr_before[black_mask].mean())
    black_mean_after = float(arr_after[black_mask].mean())
    assert black_mean_after < 60.0
    assert abs(black_mean_after - black_mean_before) < 5.0


def test_red_seal_suppression_preserves_black_ink_and_clean_pages() -> None:
    stamped = _make_text_table_image(with_red_seal=True)
    arr_before = np.asarray(stamped, dtype=np.float32)
    black_ink_mask = arr_before.max(axis=2) < 50.0

    cleaned, ratio_before = suppress_red_seal_rgb(stamped)
    ratio_after = _red_ratio(cleaned)

    assert ratio_before > 0.02
    assert ratio_after < 0.001
    arr_after = np.asarray(cleaned, dtype=np.float32)
    # Black text and grid borders stay dark (< 55) even where stamp overlapped
    assert float(arr_after[black_ink_mask].mean()) < 55.0

    # Clean non-red-seal page is preserved pixel-for-pixel
    clean_orig = _make_text_table_image(with_red_seal=False)
    clean_out, clean_ratio = suppress_red_seal_rgb(clean_orig)
    assert clean_ratio == 0.0
    assert np.array_equal(np.asarray(clean_orig), np.asarray(clean_out))


def test_blur_aware_sharpening_and_bo4_view_injection() -> None:
    sharp = _make_text_table_image(with_red_seal=False)
    sharp_var = compute_laplacian_blur_var(sharp)
    assert sharp_var >= 280.0
    sharp_out, reported_sharp_var = sharpen_blurry_crop(sharp, blur_var_thresh=280.0)
    assert reported_sharp_var == pytest.approx(sharp_var, rel=1e-4)
    assert np.array_equal(np.asarray(sharp), np.asarray(sharp_out))

    blurry = sharp.filter(ImageFilter.GaussianBlur(radius=2.2))
    blur_var = compute_laplacian_blur_var(blurry)
    assert 1.0 < blur_var < 280.0
    sharpened, reported_blur_var = sharpen_blurry_crop(blurry, blur_var_thresh=280.0)
    assert reported_blur_var == pytest.approx(blur_var, rel=1e-4)
    assert compute_laplacian_blur_var(sharpened) > blur_var * 1.4
    # Flat white background should remain clean white with no dark ringing halo
    bg_mask = np.asarray(blurry).min(axis=2) > 250
    assert float((np.asarray(sharpened)[bg_mask].min(axis=1) < 245).mean()) == 0.0

    bbox = (20, 20, 620, 400)
    # 1. Clean sharp table -> preserves exact OmniDocBench `v2_clahe2x_t0`
    views_clean, _rb_clean = build_v148_four_views(sharp, bbox)
    assert views_clean[1]["view_id"] == "v2_clahe2x_t0"
    assert [v["view_id"] for v in views_clean] == [
        "v1_tight2x_t0",
        "v2_clahe2x_t0",
        "v3_ctx1p5x_t0",
        "v4_tight2p2x_t0",
    ]

    # 2. Overlapping layout `seal` box (even on a non-red crop) -> swaps in `v2_redseal_clean_2p2x`
    views_seal_box, _rb_sb = build_v148_four_views(sharp, bbox, seal_boxes=[(250, 150, 390, 290)])
    assert views_seal_box[1]["view_id"] == "v2_redseal_clean_2p2x"

    # 3. High red_ratio inside crop (without layout seal box) -> swaps in `v2_redseal_clean_2p2x` and removes red
    stamped = _make_text_table_image(with_red_seal=True)
    views_red, rb_red = build_v148_four_views(stamped, bbox)
    assert views_red[1]["view_id"] == "v2_redseal_clean_2p2x"
    assert _red_ratio(views_red[1]["image"]) < 0.001
    assert _red_ratio(rb_red) < 0.001

    # 4. Blurry non-red-seal table -> keeps `v2_clahe2x_t0` and sharpens upscaled `v4`
    views_blur, _rb_blur = build_v148_four_views(blurry, bbox)
    assert views_blur[1]["view_id"] == "v2_clahe2x_t0"
    assert compute_laplacian_blur_var(views_blur[3]["image"]) > compute_laplacian_blur_var(views_blur[0]["image"])


# ---------------------------------------------------------------------------
# 2. Dense/Tall Financial Table Guard & Overlapping Row-Band Splitting
# ---------------------------------------------------------------------------


def _build_dense_financial_html(n_rows: int = 44, *, n_empty_rows: int = 6) -> str:
    rows = ["<tr><th>项目</th><th>附注</th><th>2025年3月31日</th><th>2024年12月31日</th></tr>"]
    for i in range(1, n_rows):
        if i <= n_empty_rows:
            rows.append(f"<tr><td>空行科目{i}</td><td></td><td></td><td></td></tr>")
        else:
            rows.append(f"<tr><td>资产科目{i}</td><td>({i})</td><td>{i},123,456.78</td><td>{i},000,000.00</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def test_dense_tall_financial_guard_and_overlapping_band_splitting() -> None:
    dense_44 = _build_dense_financial_html(44, n_empty_rows=6)
    force, meta = should_force_dense_table_refinement(
        dense_44, crop_h=1500, page_h=2000, has_red_seal=False, blur_var=900.0
    )
    assert force is True
    assert meta["n_rows"] == 44
    assert meta["empty_rows"] >= 4

    # Clean sharp 24-row table with 0 empty rows and no red seal MUST NOT force unnecessary refinement
    clean_24 = _build_dense_financial_html(24, n_empty_rows=0)
    force_clean, _ = should_force_dense_table_refinement(
        clean_24, crop_h=1200, page_h=2000, has_red_seal=False, blur_var=950.0
    )
    assert force_clean is False

    # Tall crop (>=52% page height) + blurry (<280) forces refinement even if <20 rows
    short_tbl = _build_dense_financial_html(12, n_empty_rows=0)
    force_blur, _ = should_force_dense_table_refinement(
        short_tbl, crop_h=1100, page_h=2000, has_red_seal=False, blur_var=140.0
    )
    assert force_blur is True

    # Overlapping band chunking + 2-row boundary deduplication stitch
    c1_rows = [
        "<tr><th>项目</th><th>期末</th><th>期初</th></tr>",
        "<tr><td>货币资金</td><td>1,000.00</td><td>900.00</td></tr>",
        "<tr><td>应收票据</td><td></td><td></td></tr>",
        "<tr><td>应收账款</td><td>2,000.00</td><td>1,800.00</td></tr>",
        "<tr><td>预付款项</td><td>3,000.00</td><td>2,700.00</td></tr>",
    ]
    c2_rows = [
        "<tr><th>项目</th><th>期末</th><th>期初</th></tr>",
        "<tr><td>应收账款</td><td>2,000.00</td><td>1,800.00</td></tr>",
        "<tr><td>预付款项</td><td>3,000.00</td><td>2,700.00</td></tr>",
        "<tr><td>存货</td><td>4,000.00</td><td>3,500.00</td></tr>",
        "<tr><td>合计</td><td>10,000.00</td><td>8,900.00</td></tr>",
    ]
    stitched, why = stitch_row_chunked_tables(
        ["<table>" + "".join(c1_rows) + "</table>", "<table>" + "".join(c2_rows) + "</table>"],
        expect_repeated_header=True,
    )
    assert why == "stitch_ok"
    assert stitched is not None
    assert stitched.count("<tr>") == 7  # 1 header + 6 unique body rows (empty row preserved, 2 overlap rows deduped!)
    assert stitched.count("应收账款") == 1
    assert stitched.count("预付款项") == 1
    assert "应收票据" in stitched

    # Verify plan_giant_row_chunks with overlap_px > 0 and force_header=True
    tall_img = _make_text_table_image(width=1200, height=1600, with_red_seal=True)
    chunks, ch_meta = plan_giant_row_chunks(
        tall_img,
        target_chunk_px=950_000,
        overlap_px=40,
        force_header=True,
        clean_red_seal=True,
    )
    assert len(chunks) >= 2
    assert ch_meta["overlap_px"] == 40
    assert ch_meta["use_header"] is True
    assert all(_red_ratio(ch) < 0.001 for ch in chunks)


def test_stage4b_forces_bo4_and_chunks_on_tall_redseal_financial_table() -> None:
    page = _make_text_table_image(width=1200, height=1800, with_red_seal=True)
    v1_html = _build_dense_financial_html(30, n_empty_rows=5)
    layout = LayoutPageResult(
        blocks=[
            _rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0),
            _rect_block("seal", 450, 700, 750, 1000, confidence=0.90, rank=1),
        ],
        image_width=1200,
        image_height=1800,
    )

    vlm_calls = 0
    # Full-table Bo4 views also suffer severe truncation (drop last row -> 29 rows vs v1's 30 rows),
    # so Bo4 rejects WITHOUT confirming Stage-1's grid, falling through to overlapping band chunks.
    bo4_alt = v1_html.replace(
        "<tr><td>资产科目29</td><td>(29)</td><td>29,123,456.78</td><td>29,000,000.00</td></tr>",
        "",
    )

    async def _fake_vlm(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal vlm_calls
        vlm_calls += 1
        # First 4 calls are Bo4 views; subsequent calls are overlapping band chunks with preserved header
        if vlm_calls <= 4:
            return bo4_alt
        if vlm_calls == 5:
            return (
                "<table>"
                "<tr><th>项目</th><th>附注</th><th>2025年3月31日</th><th>2024年12月31日</th></tr>"
                + "".join(
                    f"<tr><td>空行科目{i}</td><td></td><td></td><td></td></tr>"
                    if i <= 5
                    else f"<tr><td>资产科目{i}</td><td>({i})</td><td>{i},123,456.78</td><td>{i},000,000.00</td></tr>"
                    for i in range(1, 17)
                )
                + "</table>"
            )
        return (
            "<table>"
            "<tr><th>项目</th><th>附注</th><th>2025年3月31日</th><th>2024年12月31日</th></tr>"
            + "".join(
                f"<tr><td>资产科目{i}</td><td>({i})</td><td>{i},123,456.78</td><td>{i},000,000.00</td></tr>"
                for i in range(16, 31)
            )
            + "</table>"
        )

    def _fake_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        # Structurally truncated Stage-1 (v1_rb=0.50, v1_topo=0.44, missing row 30) triggers
        # full Bo4 + overlapping band-chunk stitching; Bo4 alt has no gain (rejected), while
        # stitched 31-row band-chunk table recovers row 30 and scores higher (accepted).
        out_scores: list[dict[str, Any]] = []
        for c in cands:
            is_stitched_gain = "资产科目30" in c
            out_scores.append(
                {
                    "rb_available": True,
                    "topo_available": True,
                    "v1_rb": 0.50,
                    "cand_rb": 0.88 if is_stitched_gain else 0.49,
                    "rb_delta": 0.38 if is_stitched_gain else -0.01,
                    "v1_topo": 0.44,
                    "delta_topo": 0.30 if is_stitched_gain else 0.0,
                    "v1_hyb": 0.47,
                    "v1_col_collapse": False,
                    "cand_col_collapse": False,
                    "cand_span_balance_ok": True,
                    "v1_struct_factor": 1.0,
                    "cand_struct_factor": 1.0,
                }
            )
        return out_scores

    events: list[dict[str, Any]] = []
    out_md, n_calls = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _fake_vlm,
            events,
            table_visual_scorer=_fake_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    # 4 Bo4 views (early exit disabled for red-seal/dense guard) + >=2 overlapping band chunks
    assert n_calls >= 6
    bo4_events = [e for e in events if e.get("pillar") == "v150_renderback_bestof4_table"]
    assert bo4_events and "V148_DENSE_TALL_FINANCIAL_GUARD" in bo4_events[0]["triggers"]
    chunk_events = [e for e in events if e.get("pillar") == "v149_giant_row_chunk"]
    assert len(chunk_events) == 1
    assert chunk_events[0]["accepted"] is True
    assert "资产科目30" in out_md
    assert out_md.count("资产科目16") == 1  # overlapping boundary row deduplicated cleanly!


# ---------------------------------------------------------------------------
# 3. P9c-5h Universal Financial Thousands-Separator & Decimal Hygiene
# ---------------------------------------------------------------------------


def test_p9c_5h_financial_thousands_dot_and_space_fix_and_safety() -> None:
    html = (
        "<table>"
        "<tr><th>项目</th><th>期末余额</th><th>期初余额</th></tr>"
        # Every degraded financial number from Muxi Page 1 + dot-for-comma + space-for-comma + mixed
        "<tr><td>货币资金</td><td>5,694,613.345.14</td><td>1.029,191,174.67</td></tr>"
        "<tr><td>应收账款</td><td>37.099.364.73</td><td>51.784.018.73</td></tr>"
        "<tr><td>其他应收款</td><td>229,506.438.00</td><td>479.443,256.24</td></tr>"
        "<tr><td>存货</td><td>50,192.123.29</td><td>173.139.074.53</td></tr>"
        "<tr><td>空间千分位</td><td>5 694 613 345.14</td><td>1 029 191 174.67</td></tr>"
        "<tr><td>混合千分位</td><td>5,694 613.345.14</td><td>-1.165 025 957.40</td></tr>"
        "<tr><td>符号前缀</td><td>(37.099.364.73)</td><td>¥50,192.123.29</td></tr>"
        "<tr><td>美元前缀</td><td>$5 694 613 345.14</td><td>6.177 970 769.90</td></tr>"
        # Negative controls: MUST NEVER be modified
        "<tr><td>日期</td><td>2025.3.31</td><td>2024.12.31</td></tr>"
        "<tr><td>版本</td><td>v3.1.4</td><td>1.2.3</td></tr>"
        "<tr><td>章节与IP</td><td>3.2.1.7</td><td>10.10.1.254</td></tr>"
        "<tr><td>公式</td><td>$1.2.3$</td><td>$5 694 613.14$</td></tr>"
        "<tr><td>标签与正文</td><td><b>37.099.364.73</b></td><td>Total 5 694 613 345.14 RMB</td></tr>"
        "<tr><td>LaTeX命令</td><td>\\text{37.099.364.73}</td><td>1,234,567.89</td></tr>"
        "</table>"
    )

    out, rules = normalize_table_html_p9c(html)
    assert "p9c_financial_thousands_dot_fix" in rules

    # All positive accounting cases repaired cleanly (and NOT reverted by zero-text-deletion guard!)
    for expected in (
        "<td>5,694,613,345.14</td>",
        "<td>1,029,191,174.67</td>",
        "<td>37,099,364.73</td>",
        "<td>51,784,018.73</td>",
        "<td>229,506,438.00</td>",
        "<td>479,443,256.24</td>",
        "<td>50,192,123.29</td>",
        "<td>173,139,074.53</td>",
        "<td>-1,165,025,957.40</td>",
        "<td>(37,099,364.73)</td>",
        "<td>¥50,192,123.29</td>",
        "<td>$5,694,613,345.14</td>",
        "<td>6,177,970,769.90</td>",
    ):
        assert expected in out, f"Missing expected normalized cell {expected!r}"

    # All negative controls strictly untouched
    for untouched in (
        "<td>2025.3.31</td>",
        "<td>2024.12.31</td>",
        "<td>v3.1.4</td>",
        "<td>1.2.3</td>",
        "<td>3.2.1.7</td>",
        "<td>10.10.1.254</td>",
        "<td>$1.2.3$</td>",
        "<td>$5 694 613.14$</td>",
        "<td><b>37.099.364.73</b></td>",
        "<td>Total 5 694 613 345.14 RMB</td>",
        "<td>\\text{37.099.364.73}</td>",
        "<td>1,234,567.89</td>",
    ):
        assert untouched in out, f"Negative control mutated: {untouched!r}"

    # Strict 100% idempotence
    out2, rules2 = normalize_table_html_p9c(out)
    assert out2 == out
    assert rules2 == []


# ---------------------------------------------------------------------------
# 4. Production Serving Profile + Prism Shape-A Contract (/parse & /file_parse)
# ---------------------------------------------------------------------------


def test_production_profile_and_backward_compat_config(monkeypatch: pytest.MonkeyPatch) -> None:
    assert __version__ == "3.2.2"
    for key in (
        "UZHI_OCR_LUMA_PROFILE",
        "UZHI_OCR_LUMA_SERVE_PROFILE",
        "UZHI_OCR_LUMA_PIPELINE_MODE",
        "UZHI_OCR_LUMA_ENABLE_P9C_TABLE_HTML_NORMALIZER",
        "UZHI_OCR_LUMA_ENABLE_ZERO_LORA_V14PLUS_HARDENING",
        "UZHI_OCR_LUMA_DEFAULT_DPI",
        "UZHI_OCR_LUMA_MAX_IMAGE_EDGE",
        "UZHI_OCR_LUMA_ENABLE_ZERO_LORA_V150",
        "UZHI_OCR_LUMA_ENABLE_ZERO_LORA_V150_WEAPONS",
    ):
        monkeypatch.delenv(key, raising=False)

    # Standard profile keeps exact backward-compatible defaults
    std_cfg = UzhiOCRLumaConfig()
    assert std_cfg.serve_profile == "standard"
    assert std_cfg.pipeline_mode == "adaptive_1p5"
    assert std_cfg.enable_p9c_table_html_normalizer is False
    assert std_cfg.enable_zero_lora_v14plus_hardening is False
    assert std_cfg.default_dpi == 200
    assert std_cfg.max_image_edge == 2048

    # Production 1.5 profile via env sets high-fidelity financial/enterprise defaults
    monkeypatch.setenv("UZHI_OCR_LUMA_PROFILE", "production_1p5")
    prod_cfg = UzhiOCRLumaConfig()
    assert prod_cfg.serve_profile == "production_1p5"
    assert prod_cfg.pipeline_mode == "adaptive_1p5"
    assert prod_cfg.enable_p9c_table_html_normalizer is True
    assert prod_cfg.enable_zero_lora_v14plus_hardening is True
    assert prod_cfg.default_dpi == 240
    assert prod_cfg.max_image_edge == 2800
    assert prod_cfg.effective_zero_lora_v150_weapons() is True

    # Explicit env override wins over profile default
    monkeypatch.setenv("UZHI_OCR_LUMA_DEFAULT_DPI", "300")
    prod_override = UzhiOCRLumaConfig()
    assert prod_override.default_dpi == 300


def test_build_structured_content_list_and_tables_with_norm1000_bboxes() -> None:
    md_p0 = (
        "# 合并资产负债表\n\n"
        "编制单位：示例集成电路\n\n"
        "<table><tr><th>项目</th><th>期末余额</th></tr>"
        "<tr><td>货币资金</td><td>5,694,613,345.14</td></tr></table>\n\n"
        "$$E = mc^2$$"
    )
    layout_p0 = LayoutPageResult(
        blocks=[
            _rect_block("doc_title", 200, 50, 800, 120, rank=0),
            _rect_block("text", 100, 140, 600, 200, rank=1),
            _rect_block("table", 50, 250, 950, 1500, rank=2),
            _rect_block("display_formula", 300, 1600, 700, 1700, rank=3),
            _rect_block("seal", 700, 1200, 900, 1400, rank=4),
        ],
        image_width=1000,
        image_height=2000,
    )
    cl = build_structured_content_list([md_p0], [layout_p0], [(1000, 2000)])
    assert [it["type"] for it in cl] == ["heading", "text", "table", "equation"]
    assert cl[0]["text"] == "合并资产负债表"
    assert cl[0]["text_level"] == 1
    assert cl[0]["bbox"] == [200, 25, 800, 60]
    assert cl[0]["page_idx"] == 0

    assert cl[1]["text"] == "编制单位：示例集成电路"
    assert cl[1]["bbox"] == [100, 70, 600, 100]

    assert cl[2]["table_body"].startswith("<table>")
    assert cl[2]["bbox"] == [50, 125, 950, 750]

    assert cl[3]["text"] == "$$E = mc^2$$"
    assert cl[3]["bbox"] == [300, 800, 700, 850]

    tables = build_structured_tables(cl)
    assert len(tables) == 1
    assert tables[0]["num_rows"] == 2
    assert tables[0]["num_cols"] == 2
    assert tables[0]["bbox"] == [50, 125, 950, 750]
    assert tables[0]["rows"][1][1]["text"] == "5,694,613,345.14"


def test_serve_parse_and_file_parse_shape_a_and_backward_compat() -> None:
    sample_md = (
        "# 财务报表\n\n"
        "单位：人民币元\n\n"
        "<table><tr><td>货币资金</td><td>5 694 613 345.14</td></tr>"
        "<tr><td>应收账款</td><td>37.099.364.73</td></tr></table>"
    )
    cfg = UzhiOCRLumaConfig(
        serve_profile="production_1p5",
        enable_layout_sidecar=False,
        strict_runtime_deps=False,
    )
    client = UzhiOCRLumaClient(cfg, call_vlm_override=lambda _im, _p: sample_md)
    app = create_app(client)

    img = Image.new("RGB", (320, 480), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()

    with TestClient(app) as tc:
        # 1. Backward-compatible /parse with single `file`
        r1 = tc.post(
            "/parse",
            files={"file": ("balance_sheet.png", raw_png, "image/png")},
            data={"return_content_list": "true", "return_tables_structured": "true"},
        )
        assert r1.status_code == 200
        j1 = r1.json()
        # Backward-compatible Luma fields preserved + P9c-5h applied!
        assert j1["num_pages"] == 1
        assert len(j1["pages"]) == 1
        assert "5,694,613,345.14" in j1["md_content"]
        assert "37,099,364.73" in j1["md_content"]
        # Prism Shape-A contract fields
        assert "content_list" in j1 and any(it["type"] == "table" for it in j1["content_list"])
        assert "page_metrics" in j1 and j1["page_metrics"][0]["width"] == 320 and j1["page_metrics"][0]["height"] == 480
        assert "elapsed_ms" in j1["page_metrics"][0]
        assert "results" in j1 and "balance_sheet" in j1["results"]
        entry = j1["results"]["balance_sheet"]
        assert "5,694,613,345.14" in entry["md_content"]
        assert len(entry["content_list"]) >= 3
        assert len(entry["tables_structured"]) == 1
        assert entry["tables_structured"][0]["rows"][0][1]["text"] == "5,694,613,345.14"

        # 2. Prism /file_parse route accepting `files` (multiple files!)
        r2 = tc.post(
            "/file_parse",
            files=[
                ("files", ("sheet_a.png", raw_png, "image/png")),
                ("files", ("sheet_b.png", raw_png, "image/png")),
            ],
            data={"return_md": "true", "return_content_list": "true", "pipeline_mode": "pure_1pass"},
        )
        assert r2.status_code == 200
        j2 = r2.json()
        assert j2["num_files"] == 2
        assert j2["num_pages"] == 2
        assert "sheet_a" in j2["results"] and "sheet_b" in j2["results"]
        assert len(j2["results"]["sheet_a"]["content_list"]) >= 3
        assert j2["results"]["sheet_b"]["page_metrics"][0]["width"] == 320

        # 3. Single file via `files` on /file_parse with return_md=false
        r3 = tc.post(
            "/file_parse",
            files=[("files", ("only_cl.png", raw_png, "image/png"))],
            data={"return_md": "false", "return_content_list": "true"},
        )
        assert r3.status_code == 200
        j3 = r3.json()
        assert "md_content" not in j3["results"]["only_cl"]
        assert len(j3["results"]["only_cl"]["content_list"]) >= 3


def test_pure_pil_fallback_redseal_and_blur_sharpen(monkeypatch: pytest.MonkeyPatch) -> None:
    import uzhi_ocr_luma.zero_lora_v150_pipeline as pipe_mod

    stamped = _make_text_table_image(width=96, height=64, with_red_seal=True)
    blurry = _make_text_table_image(width=96, height=64, with_red_seal=False).filter(
        ImageFilter.GaussianBlur(radius=1.8)
    )

    monkeypatch.setattr(pipe_mod, "cv2", None)
    monkeypatch.setattr(pipe_mod, "np", None)

    cleaned_pil, r_before = pipe_mod.suppress_red_seal_rgb(stamped)
    assert r_before > 0.01
    assert _red_ratio(cleaned_pil) < 0.002

    sharp_pil, b_var = pipe_mod.sharpen_blurry_crop(blurry, blur_var_thresh=280.0)
    assert 0.0 < b_var < 280.0
    assert sharp_pil.size == blurry.size
    assert not np.array_equal(np.asarray(blurry), np.asarray(sharp_pil))


def test_stage4b_applies_p9c_5h_even_when_bo4_skips() -> None:
    sharp = _make_text_table_image(width=640, height=420, with_red_seal=False)
    v1_html = (
        "<table>"
        "<tr><th>项目</th><th>期末余额</th><th>期初余额</th></tr>"
        "<tr><td>货币资金</td><td>5 694 613 345.14</td><td>1.029,191,174.67</td></tr>"
        "<tr><td>应收账款</td><td>37.099.364.73</td><td>2025.3.31</td></tr>"
        "</table>"
    )
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 20, 20, 620, 400, confidence=0.95, rank=0)],
        image_width=640,
        image_height=420,
    )

    async def _never_called(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        raise AssertionError("VLM should not be called for clean sharp 3-row table")

    def _high_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.85,
                "cand_rb": 0.85,
                "rb_delta": 0.0,
                "v1_topo": 0.88,
                "delta_topo": 0.0,
                "v1_hyb": 0.86,
                "v1_col_collapse": False,
                "cand_col_collapse": False,
                "cand_span_balance_ok": True,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
            }
            for _ in cands
        ]

    events: list[dict[str, Any]] = []
    out_md, calls = asyncio.run(
        run_v150_renderback_table_rescue(
            sharp,
            v1_html,
            layout,
            _never_called,
            events,
            table_visual_scorer=_high_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls == 0
    assert "<td>5,694,613,345.14</td>" in out_md
    assert "<td>1,029,191,174.67</td>" in out_md
    assert "<td>37,099,364.73</td>" in out_md
    assert "<td>2025.3.31</td>" in out_md


def test_v315_unified_v152lite_sota_upgrades() -> None:
    from types import SimpleNamespace

    from uzhi_ocr_luma.adaptive_hybrid_1p5 import strip_bbox_img_tags
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        _adaptive_table_crop_max_tokens,
        build_adaptive_formula_three_views,
    )

    # 1. Zero-empty-page guard in strip_bbox_img_tags
    only_img = '<img src="images/bbox_0_0_100_100.png" />'
    res_only, cnt_only = strip_bbox_img_tags(only_img)
    assert res_only == only_img and cnt_only == 0

    mixed = 'Title\n\n<img src="images/bbox_0_0_100_100.png" />\n\nBody'
    res_mixed, cnt_mixed = strip_bbox_img_tags(mixed)
    assert "bbox_" not in res_mixed and cnt_mixed == 1

    # 2. P9c-5i (&lt;/&gt; inside inline table math) & P9c-5j (double braces inside inline table math)
    html_math = (
        "<table><tr><td>Condition</td><td>Value</td></tr>"
        "<tr><td>$p &lt; 0.05$ and $x &gt; 0$</td><td>${{a}}_{{i}}$</td></tr></table>"
    )
    cleaned, rules = normalize_table_html_p9c(html_math)
    assert "$p < 0.05$" in cleaned
    assert "$x > 0$" in cleaned
    assert "${a}_{i}$" in cleaned
    assert "p9c_unescape_math_lt_gt_entity" in rules
    assert "p9c_unwrap_table_math_double_braces" in rules

    # 3. Adaptive table crop token budget scaling
    small_dom = SimpleNamespace(num_rows=4, nonempty_cells=12)
    dense_dom = SimpleNamespace(num_rows=20, nonempty_cells=80)
    assert _adaptive_table_crop_max_tokens(4096, "<table></table>", small_dom) == 4096
    assert _adaptive_table_crop_max_tokens(4096, "<table>" + "x" * 3000 + "</table>", dense_dom) >= 8192
    assert _adaptive_table_crop_max_tokens(4096, "<table>" + "x" * 9000 + "</table>", dense_dom) == 10240

    # 4. Tiny display formula upscale floor (bh <= 52px)
    page = Image.new("RGB", (600, 300), (255, 255, 255))
    views = build_adaptive_formula_three_views(page, (100, 100, 260, 132), white_border=0)
    assert len(views) == 3
    try:
        # bh = 32 -> tiny_scale_floor = min(4.8, 160/32) = 4.8 -> upscaled height >= 150px
        assert views[0][0].height >= 150
    finally:
        for im, _t, _p in views:
            im.close()
        page.close()
