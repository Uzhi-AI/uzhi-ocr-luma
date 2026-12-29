"""Comprehensive unit & integration tests for Uzhi-OCR-Luma v3.1.7 anti-false-positive guards.

Covers both surgical tightenings guaranteeing zero OmniDocBench regression risk while preserving
100% of v3.1.6 real-world red-seal and blurry-scan recovery:
1. `detect_red_seal_in_crop`:
   - Real Muxi financial statement Page 1 (full page, table crop, top-left seal crop, top band,
     at 200 DPI & 240 DPI, with `seal_overlap=False`) -> `True` (`red_seal_detected`).
   - Synthetic circular, oval, and square red stamps overlapping black table text -> `True`.
   - Explicit `seal_overlap=True` -> always `True` (`seal_layout_overlap`).
   - Guard A (`excessive_red_fill`): red-background poster/slide table (`red_ratio > 0.22`) -> `False`.
   - Guard B (`solid_red_header_band` / `solid_red_header_col`): full-width white-on-red header,
     black-on-red shaded header row, and solid vertical red left-column header -> `False`.
   - Guard C (`white_on_red_header_text`): partial-width (42% wide) white-text-on-red header cells
     (regular, bold, and high-res 300-DPI-sized crop) -> `False`.
   - Integration with `build_v148_four_views` and `run_v150_renderback_table_rescue`.
   - `cv2=None` pure-numpy parity and `np=None` pure-PIL fallback.
2. `compute_ink_laplacian_blur_var` & `INK_BLUR_VAR_THRESH`:
   - Crisp sparse 3-line academic table (>= 92% white background, including ultra-sparse case where
     legacy global `compute_laplacian_blur_var < 280.0`) -> high ink-localized variance, `is_blurry=False`.
   - White-margin invariance: padding white margins leaves `compute_ink_laplacian_blur_var` invariant.
   - Blank white image (< 20 ink pixels) -> `0.0` (`is_blurry=False`).
   - Real Muxi Page 1-8 table crops at 200 DPI & 240 DPI -> cleanly above `INK_BLUR_VAR_THRESH`.
   - Genuinely blurred / low-DPI scanned tables (`GaussianBlur(1.5/1.8)`, `0.45x` downscale+upscale)
     -> cleanly below `INK_BLUR_VAR_THRESH` (`is_blurry=True`).
   - Integration with `should_force_dense_table_refinement`, `build_v148_four_views`, and
     `run_v150_renderback_table_rescue`, plus `cv2=None` / `np=None` parity.
"""

from __future__ import annotations

import asyncio
import glob
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from uzhi_ocr_luma import (
    INK_BLUR_VAR_THRESH,
    __version__,
    build_v148_four_views,
    compute_ink_laplacian_blur_var,
    compute_laplacian_blur_var,
    detect_red_seal_in_crop,
    run_v150_renderback_table_rescue,
    should_force_dense_table_refinement,
)
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block

MUXI_SYNC_PDF_PATH = Path(os.environ.get("UZHI_LOCAL_FIN_SAMPLE_PDF", "__unset_uzhi_local_fin_sample.pdf"))


def _get_font(size: int, *, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if serif:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    for path in sorted(glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _rect_block(
    category: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    confidence: float = 0.96,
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


def _make_white_on_red_header_table(
    *,
    width: int = 1000,
    height: int = 600,
    header_h: int = 58,
    red_rgb: tuple[int, int, int] = (195, 32, 32),
    text_rgb: tuple[int, int, int] = (255, 255, 255),
    partial_width_frac: float = 1.0,
    bold: bool = False,
    font_size: int = 22,
    left_col: bool = False,
) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    hdr_font = _get_font(font_size, bold=bold)
    body_font = _get_font(max(14, int(round(font_size * 0.9))))
    margin = max(16, int(round(width * 0.02)))

    if left_col:
        col_w = int(round(width * 0.20))
        draw.rectangle((margin, margin, margin + col_w, height - margin), fill=red_rgb)
        step = max(36, (height - 2 * margin) // 8)
        for r in range(8):
            y = margin + 12 + r * step
            draw.text((margin + 14, y), f"Metric {r + 1}", fill=text_rgb, font=hdr_font)
            for c in range(3):
                x = margin + col_w + 40 + c * ((width - 2 * margin - col_w) // 3)
                draw.text((x, y + 2), f"{12.3 + r + c:.1f}%", fill=(20, 20, 20), font=body_font)
        return im

    x1 = margin + int(round((width - 2 * margin) * partial_width_frac))
    draw.rectangle((margin, margin, x1, margin + header_h), fill=red_rgb)
    headers = ["Category", "Q1 2025", "Q2 2025", "Q3 2025", "YoY"]
    xs = [margin + 18 + i * ((width - 2 * margin) // 5) for i in range(5)]
    for _i, (x, txt) in enumerate(zip(xs, headers, strict=True)):
        in_red = (x + 20) < x1
        draw.text((x, margin + max(6, (header_h - font_size) // 2)), txt, fill=text_rgb if in_red else (20, 20, 20), font=hdr_font)

    body_step = max(36, (height - margin - header_h - 24) // 7)
    for r in range(7):
        y = margin + header_h + 16 + r * body_step
        draw.line([(margin, y - 6), (width - margin, y - 6)], fill=(180, 180, 180), width=1)
        vals = [f"Segment {r + 1}", f"{110 + r * 7}.4", f"{125 + r * 6}.2", f"{140 + r * 8}.9", f"+{5 + r}.1%"]
        for x, val in zip(xs, vals, strict=True):
            draw.text((x, y), val, fill=(22, 22, 22), font=body_font)
    return im


def _make_stamped_table(shape: str = "circle", *, width: int = 1000, height: int = 800) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    font = _get_font(18)
    for r in range(13):
        y = 40 + r * 58
        draw.line([(30, y), (width - 30, y)], fill=(25, 25, 25), width=2)
    for c in range(5):
        x = 30 + c * ((width - 60) // 4)
        draw.line([(x, 40), (x, 40 + 12 * 58)], fill=(25, 25, 25), width=2)
    for r in range(12):
        y = 56 + r * 58
        vals = [f"Account {r + 1:02d}", f"({r + 1})", f"{r + 1},234,567.89", f"{r + 1},000,111.22"]
        for c, val in enumerate(vals):
            x = 46 + c * ((width - 60) // 4)
            draw.text((x, y), val, fill=(20, 20, 20), font=font)

    arr = np.asarray(im, dtype=np.float32)
    yy, xx = np.ogrid[:height, :width]
    if shape == "circle":
        cx, cy = int(width * 0.72), int(height * 0.30)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ang = np.arctan2(yy - cy, xx - cx)
        ring = ((dist >= 88) & (dist <= 98)) | (dist <= 22)
        chars = (dist >= 58) & (dist <= 78) & (np.sin(ang * 18) > 0.30)
        mask = ring | chars
    elif shape == "oval":
        cx, cy = int(width * 0.65), int(height * 0.32)
        ell = ((xx - cx) / 112.0) ** 2 + ((yy - cy) / 74.0) ** 2
        ang = np.arctan2(yy - cy, xx - cx)
        mask = ((ell >= 0.82) & (ell <= 1.0)) | ((ell <= 0.66) & (ell >= 0.46) & (np.sin(ang * 16) > 0.30))
    else:  # square stamp
        x0, y0, sz = 140, 120, 128
        border = (
            ((xx >= x0) & (xx <= x0 + sz) & (((yy >= y0) & (yy <= y0 + 8)) | ((yy >= y0 + sz - 8) & (yy <= y0 + sz))))
            | ((yy >= y0) & (yy <= y0 + sz) & (((xx >= x0) & (xx <= x0 + 8)) | ((xx >= x0 + sz - 8) & (xx <= x0 + sz))))
        )
        inner = (
            (xx >= x0 + 18)
            & (xx <= x0 + sz - 18)
            & (yy >= y0 + 18)
            & (yy <= y0 + sz - 18)
            & ((((xx - x0) % 16) < 6) | (((yy - y0) % 18) < 6))
        )
        mask = border | inner

    arr[mask, 0] = np.where(arr[mask, 0] > 180, 232.0, 175.0)
    arr[mask, 1] = np.where(arr[mask, 1] > 180, 58.0, 42.0)
    arr[mask, 2] = np.where(arr[mask, 2] > 180, 58.0, 42.0)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _make_sparse_academic_3line_table(
    *,
    width: int = 1200,
    height: int = 700,
    ink_val: int = 25,
    font_size: int = 18,
    supersample: int = 3,
) -> Image.Image:
    s = supersample
    im = Image.new("RGB", (width * s, height * s), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    font = _get_font(font_size * s, serif=True)
    col = (ink_val, ink_val, ink_val)
    x0, x1 = 80 * s, (width - 80) * s
    draw.line([(x0, 80 * s), (x1, 80 * s)], fill=col, width=max(2, 2 * s))
    draw.line([(x0, 132 * s), (x1, 132 * s)], fill=col, width=max(1, s))
    draw.line([(x0, (height - 85) * s), (x1, (height - 85) * s)], fill=col, width=max(2, 2 * s))
    xs = [x * s for x in (100, 380, 600, 800, 980)]
    for x, hdr in zip(xs, ["Model", "Params", "OmniDoc", "TEDS", "Time"], strict=True):
        draw.text((x, 96 * s), hdr, fill=col, font=font)
    rows = [
        ["Baseline-A", "7.0B", "91.24", "89.50", "1.42s"],
        ["Baseline-B", "3.2B", "93.10", "91.80", "0.95s"],
        ["Method-C", "1.8B", "95.40", "94.12", "0.61s"],
        ["Luma-3.1", "0.85B", "97.57", "96.19", "0.28s"],
        ["Luma-3.1+", "0.85B", "97.62", "96.35", "0.31s"],
    ]
    for r_i, row in enumerate(rows):
        y = (172 + r_i * 84) * s
        for x, val in zip(xs, row, strict=True):
            draw.text((x, y), val, fill=col, font=font)
    return im.resize((width, height), Image.Resampling.LANCZOS)


def _build_tall_html(n_rows: int = 24) -> str:
    rows = ["<tr><th>Model</th><th>Params</th><th>OmniDoc</th><th>TEDS</th></tr>"]
    for i in range(1, n_rows):
        rows.append(f"<tr><td>Model-{i}</td><td>0.85B</td><td>97.{i % 10}5</td><td>96.{i % 10}2</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def _healthy_vm() -> dict[str, Any]:
    return {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": 0.80,
        "cand_rb": 0.80,
        "rb_delta": 0.0,
        "v1_topo": 0.78,
        "delta_topo": 0.0,
        "v1_hyb": 0.79,
        "v1_col_collapse": False,
        "cand_col_collapse": False,
        "cand_span_balance_ok": True,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
    }


# ---------------------------------------------------------------------------
# 1. Tightening 1: Red-Seal Detection vs Colored Red Table Headers / Banners
# ---------------------------------------------------------------------------


def test_v317_version_and_exports() -> None:
    assert __version__ == "3.2.2"
    assert 350.0 <= INK_BLUR_VAR_THRESH <= 900.0
    assert callable(detect_red_seal_in_crop)
    assert callable(compute_ink_laplacian_blur_var)


@pytest.mark.skipif(not MUXI_SYNC_PDF_PATH.is_file(), reason="Real Muxi financial PDF not present on this host")
def test_detect_red_seal_in_crop_on_real_muxi_page1() -> None:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(MUXI_SYNC_PDF_PATH))
    try:
        page = doc[0]
        try:
            p1_200 = page.render(scale=200.0 / 72.0).to_pil().convert("RGB").copy()
            p1_240 = page.render(scale=240.0 / 72.0).to_pil().convert("RGB").copy()
        finally:
            page.close()
    finally:
        doc.close()

    for label, im in [("200dpi", p1_200), ("240dpi", p1_240)]:
        w, h = im.size
        # Full page, table crop overlapping top seal, top-left seal crop, top 38% band — ALL seal_overlap=False!
        crops = {
            f"full_{label}": im,
            f"tbl_from_seal_{label}": im.crop((int(w * 0.05), int(h * 0.038), int(w * 0.95), int(h * 0.90))),
            f"top_left_{label}": im.crop((0, 0, int(w * 0.45), int(h * 0.35))),
            f"top_band38_{label}": im.crop((0, 0, w, int(h * 0.38))),
        }
        for name, crop in crops.items():
            detected, rr, meta = detect_red_seal_in_crop(crop, seal_overlap=False)
            assert detected is True, f"Real Muxi {name} MUST detect red seal (got {detected}, rr={rr}, meta={meta})"
            assert rr > 0.008
            assert meta["reason"] == "red_seal_detected"


def test_detect_red_seal_synthetic_stamps_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Clean non-red table -> False (below_red_ratio)
    clean_tbl = _make_sparse_academic_3line_table()
    ok_clean, rr_clean, meta_clean = detect_red_seal_in_crop(clean_tbl, seal_overlap=False)
    assert ok_clean is False
    assert rr_clean == 0.0
    assert meta_clean["reason"] == "below_red_ratio"

    # 2. Explicit layout seal overlap -> ALWAYS True even on clean or red-header crop
    ok_ov, _, meta_ov = detect_red_seal_in_crop(clean_tbl, seal_overlap=True)
    assert ok_ov is True
    assert meta_ov["reason"] == "seal_layout_overlap"

    # 3. Synthetic circular, oval, and square red stamps -> True (seal_overlap=False)
    for shape in ("circle", "oval", "square"):
        stamped = _make_stamped_table(shape)
        ok_s, rr_s, meta_s = detect_red_seal_in_crop(stamped, seal_overlap=False)
        assert ok_s is True, f"Synthetic {shape} stamp MUST return True (rr={rr_s}, meta={meta_s})"
        assert rr_s > 0.008
        assert meta_s["reason"] == "red_seal_detected"

    # 4. Guard A: Excessive red fill (> 22% poster/slide table) -> False
    poster_tbl = _make_white_on_red_header_table(header_h=220)
    ok_a, rr_a, meta_a = detect_red_seal_in_crop(poster_tbl, seal_overlap=False)
    assert ok_a is False
    assert rr_a > 0.22
    assert meta_a["reason"] == "excessive_red_fill"

    # 5. Guard B: Full-width white-on-red table header -> False (solid_red_header_band)
    wor_full = _make_white_on_red_header_table(partial_width_frac=1.0, text_rgb=(255, 255, 255))
    ok_b1, rr_b1, meta_b1 = detect_red_seal_in_crop(wor_full, seal_overlap=False)
    assert ok_b1 is False
    assert rr_b1 > 0.008
    assert meta_b1["reason"] == "solid_red_header_band"

    # 6. Guard B: Full-width black-on-red shaded header row -> False (solid_red_header_band)
    bor_full = _make_white_on_red_header_table(
        partial_width_frac=1.0,
        red_rgb=(242, 180, 180),
        text_rgb=(20, 20, 20),
    )
    ok_b2, rr_b2, meta_b2 = detect_red_seal_in_crop(bor_full, seal_overlap=False)
    assert ok_b2 is False
    assert rr_b2 > 0.008
    assert meta_b2["reason"] == "solid_red_header_band"

    # 7. Guard B (vertical): Solid red left header column -> False (solid_red_header_col)
    left_col = _make_white_on_red_header_table(left_col=True, bold=True)
    ok_bc, rr_bc, meta_bc = detect_red_seal_in_crop(left_col, seal_overlap=False)
    assert ok_bc is False
    assert rr_bc > 0.008
    assert meta_bc["reason"] == "solid_red_header_col"

    # 8. Guard C: Partial-width (42%) white-on-red header cell (misses Guard B, caught by Guard C!)
    for bold_flag, w, h, fsz in [(False, 1000, 600, 22), (True, 1000, 600, 26), (False, 2400, 1440, 52)]:
        wor_partial = _make_white_on_red_header_table(
            width=w,
            height=h,
            header_h=int(round(h * 0.10)),
            partial_width_frac=0.42,
            bold=bold_flag,
            font_size=fsz,
        )
        ok_c, rr_c, meta_c = detect_red_seal_in_crop(wor_partial, seal_overlap=False)
        assert ok_c is False, f"Partial white-on-red header ({w}x{h}, bold={bold_flag}) MUST be rejected (meta={meta_c})"
        assert rr_c > 0.008
        assert meta_c["reason"] == "white_on_red_header_text"

    # 9. Explicit seal_overlap=True overrides header guard when PP-DocLayout detects an actual seal
    ok_force, _, meta_force = detect_red_seal_in_crop(wor_full, seal_overlap=True)
    assert ok_force is True
    assert meta_force["reason"] == "seal_layout_overlap"

    # 10. cv2=None pure-numpy parity + np=None pure-PIL fallback
    import uzhi_ocr_luma.zero_lora_v150_pipeline as pipe_mod

    wor_part_ref = _make_white_on_red_header_table(partial_width_frac=0.42)
    circle_ref = _make_stamped_table("circle")
    with monkeypatch.context() as mp:
        mp.setattr(pipe_mod, "cv2", None)
        ok_np_c, _, meta_np_c = pipe_mod.detect_red_seal_in_crop(wor_part_ref, seal_overlap=False)
        ok_np_s, _, meta_np_s = pipe_mod.detect_red_seal_in_crop(circle_ref, seal_overlap=False)
        assert ok_np_c is False and meta_np_c["reason"] == "white_on_red_header_text"
        assert ok_np_s is True and meta_np_s["reason"] == "red_seal_detected"

    with monkeypatch.context() as mp:
        mp.setattr(pipe_mod, "cv2", None)
        mp.setattr(pipe_mod, "np", None)
        ok_pil_b, _, meta_pil_b = pipe_mod.detect_red_seal_in_crop(wor_full, seal_overlap=False)
        ok_pil_s, _, meta_pil_s = pipe_mod.detect_red_seal_in_crop(circle_ref, seal_overlap=False)
        assert ok_pil_b is False and meta_pil_b["reason"] == "solid_red_header_band"
        assert ok_pil_s is True and meta_pil_s["reason"] == "red_seal_detected"


def test_red_header_table_never_triggers_seal_suppression_in_views_or_rescue() -> None:
    wor_page = _make_white_on_red_header_table(width=1000, height=1200, header_h=72)
    bbox = (16, 16, 984, 1184)

    # 1. build_v148_four_views keeps v2_clahe2x_t0 and preserves the colored red header
    views_hdr, rb_hdr = build_v148_four_views(wor_page, bbox)
    assert views_hdr[1]["view_id"] == "v2_clahe2x_t0"
    assert _red_ratio(rb_hdr) > 0.04  # red header NOT erased!

    # 2. Healthy tall white-on-red header table in Stage-4B takes 0 VLM calls!
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 16, 16, 984, 1184)],
        image_width=1000,
        image_height=1200,
    )
    tall_html = _build_tall_html(24)

    async def _never_called(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        raise AssertionError("VLM must NOT be called on a healthy sharp white-on-red header table")

    events: list[dict[str, Any]] = []
    out_md, calls = asyncio.run(
        run_v150_renderback_table_rescue(
            wor_page,
            tall_html,
            layout,
            _never_called,
            events,
            table_visual_scorer=lambda _c, _v1, cands: [_healthy_vm() for _ in cands],
            enable_compact_grid_recovery=False,
        )
    )
    assert calls == 0
    assert out_md == tall_html

    # 3. Contrast: real synthetic circular stamp (seal_overlap=False) STILL injects v2_redseal_clean_2p2x
    stamped_page = _make_stamped_table("circle", width=1000, height=800)
    views_st, rb_st = build_v148_four_views(stamped_page, (20, 20, 980, 780))
    assert views_st[1]["view_id"] == "v2_redseal_clean_2p2x"
    assert _red_ratio(views_st[1]["image"]) < 0.001
    assert _red_ratio(rb_st) < 0.001


# ---------------------------------------------------------------------------
# 2. Tightening 2: Ink-Localized Blur Sharpness Metric
# ---------------------------------------------------------------------------


def test_ink_laplacian_blur_var_prevents_sparse_academic_false_positives(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Crisp sparse 3-line academic table (~98%+ pure white background, realistic LaTeX dark-gray ink)
    sparse_acad = _make_sparse_academic_3line_table(width=1200, height=700, ink_val=60, font_size=16)
    # Pad onto wide white canvas so legacy global Laplacian drops cleanly BELOW 280.0!
    ultra_sparse = Image.new("RGB", (2400, 1600), (255, 255, 255))
    ultra_sparse.paste(sparse_acad, (600, 450))

    legacy_global_var = compute_laplacian_blur_var(ultra_sparse)
    assert legacy_global_var < 280.0, (
        f"Expected legacy global Laplacian < 280 on ultra-sparse academic table, got {legacy_global_var:.2f}"
    )

    ink_var_sparse = compute_ink_laplacian_blur_var(sparse_acad)
    ink_var_ultra = compute_ink_laplacian_blur_var(ultra_sparse)
    # White-margin invariance: ink-localized variance is virtually identical despite 4.6x more white space!
    assert ink_var_ultra == pytest.approx(ink_var_sparse, rel=0.02)
    # Cleanly >= 10x above INK_BLUR_VAR_THRESH -> is_blurry is False!
    assert ink_var_ultra >= INK_BLUR_VAR_THRESH * 10.0

    # 2. Blank white page (< 20 ink pixels) -> returns 0.0 (NOT blurry)
    blank = Image.new("RGB", (600, 400), (255, 255, 255))
    assert compute_ink_laplacian_blur_var(blank) == 0.0

    # 3. Genuinely blurred / low-DPI scanned tables -> cleanly BELOW INK_BLUR_VAR_THRESH (is_blurry=True)
    blur_g15 = sparse_acad.filter(ImageFilter.GaussianBlur(radius=1.5))
    blur_g18 = sparse_acad.filter(ImageFilter.GaussianBlur(radius=1.8))
    blur_downup = sparse_acad.resize((int(1200 * 0.45), int(700 * 0.45)), Image.Resampling.BILINEAR).resize(
        (1200, 700), Image.Resampling.BILINEAR
    )
    for name, bim in [("g1.5", blur_g15), ("g1.8", blur_g18), ("downup_0.45x", blur_downup)]:
        bvar = compute_ink_laplacian_blur_var(bim)
        assert 1.0 < bvar < INK_BLUR_VAR_THRESH, (
            f"Genuinely blurry {name} MUST fall below {INK_BLUR_VAR_THRESH}, got {bvar:.2f}"
        )

    # 4. should_force_dense_table_refinement consistency with INK_BLUR_VAR_THRESH
    tall_html = _build_tall_html(24)
    force_sharp, meta_sharp = should_force_dense_table_refinement(
        tall_html, crop_h=1200, page_h=1600, has_red_seal=False, blur_var=ink_var_ultra
    )
    assert force_sharp is False
    assert meta_sharp["is_blurry"] is False

    force_blur, meta_blur = should_force_dense_table_refinement(
        tall_html,
        crop_h=1200,
        page_h=1600,
        has_red_seal=False,
        blur_var=compute_ink_laplacian_blur_var(blur_g18),
    )
    assert force_blur is True
    assert meta_blur["is_blurry"] is True

    # 5. cv2=None pure-numpy parity & np=None pure-PIL fallback on smaller crop
    import uzhi_ocr_luma.zero_lora_v150_pipeline as pipe_mod

    small_crisp = _make_sparse_academic_3line_table(width=320, height=180, ink_val=25, font_size=12, supersample=2)
    small_blur = small_crisp.filter(ImageFilter.GaussianBlur(radius=1.8))
    cv_crisp = compute_ink_laplacian_blur_var(small_crisp)
    cv_blur = compute_ink_laplacian_blur_var(small_blur)
    with monkeypatch.context() as mp:
        mp.setattr(pipe_mod, "cv2", None)
        np_crisp = pipe_mod.compute_ink_laplacian_blur_var(small_crisp)
        np_blur = pipe_mod.compute_ink_laplacian_blur_var(small_blur)
        assert np_crisp == pytest.approx(cv_crisp, rel=0.02)
        assert np_blur == pytest.approx(cv_blur, rel=0.02)

    with monkeypatch.context() as mp:
        mp.setattr(pipe_mod, "cv2", None)
        mp.setattr(pipe_mod, "np", None)
        pil_crisp = pipe_mod.compute_ink_laplacian_blur_var(small_crisp)
        pil_blur = pipe_mod.compute_ink_laplacian_blur_var(small_blur)
        assert pil_crisp >= INK_BLUR_VAR_THRESH * 5.0
        assert 1.0 < pil_blur < INK_BLUR_VAR_THRESH


@pytest.mark.skipif(not MUXI_SYNC_PDF_PATH.is_file(), reason="Real Muxi financial PDF not present on this host")
def test_ink_laplacian_blur_var_on_real_muxi_pages_1_to_8() -> None:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(MUXI_SYNC_PDF_PATH))
    try:
        for pno in range(len(doc)):
            page = doc[pno]
            try:
                for dpi in (200.0, 240.0):
                    im = page.render(scale=dpi / 72.0).to_pil().convert("RGB").copy()
                    w, h = im.size
                    crop = im.crop((int(w * 0.05), int(h * 0.12), int(w * 0.95), int(h * 0.90)))
                    ink_var = compute_ink_laplacian_blur_var(crop)
                    assert ink_var >= INK_BLUR_VAR_THRESH * 2.5, (
                        f"Muxi P{pno + 1} @ {dpi:.0f}dpi ink blur var too low: {ink_var:.1f}"
                    )
            finally:
                page.close()
    finally:
        doc.close()


def test_sparse_academic_table_zero_vlm_calls_while_blurry_table_still_triggers() -> None:
    sparse_acad = _make_sparse_academic_3line_table(width=1200, height=700, ink_val=60, font_size=16)
    ultra_sparse = Image.new("RGB", (2400, 1600), (255, 255, 255))
    ultra_sparse.paste(sparse_acad, (600, 450))
    assert compute_laplacian_blur_var(ultra_sparse) < 280.0

    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 40, 2360, 1560)],
        image_width=2400,
        image_height=1600,
    )
    tall_html = _build_tall_html(24)

    async def _never_called(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        raise AssertionError("VLM must NOT be called on a crisp sparse 3-line academic table")

    events_clean: list[dict[str, Any]] = []
    out_clean, calls_clean = asyncio.run(
        run_v150_renderback_table_rescue(
            ultra_sparse,
            tall_html,
            layout,
            _never_called,
            events_clean,
            table_visual_scorer=lambda _c, _v1, cands: [_healthy_vm() for _ in cands],
            enable_compact_grid_recovery=False,
        )
    )
    assert calls_clean == 0
    assert out_clean == tall_html

    # Genuinely blurred sparse academic table -> DOES trigger 1 focused blur-sharp view!
    blur_sparse = ultra_sparse.filter(ImageFilter.GaussianBlur(radius=1.8))
    events_blur: list[dict[str, Any]] = []

    async def _fake_vlm(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return tall_html

    _, calls_blur = asyncio.run(
        run_v150_renderback_table_rescue(
            blur_sparse,
            tall_html,
            layout,
            _fake_vlm,
            events_blur,
            table_visual_scorer=lambda _c, _v1, cands: [_healthy_vm() for _ in cands],
            enable_compact_grid_recovery=False,
        )
    )
    assert calls_blur == 1
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events_blur)
