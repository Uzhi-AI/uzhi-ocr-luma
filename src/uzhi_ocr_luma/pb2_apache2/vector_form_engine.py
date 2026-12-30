"""Universal Apache-2.0 ISO-32000 Form & Checkbox Verification Engine (`pypdfium2` + `PIL` + `numpy`).

Zero PyMuPDF/fitz, zero subset routing, zero hardcoded form names or phrases.
Supports:
  1. Interactive ISO-32000 AcroForm widgets (`checkbox`, `radio`, `text`, `choice`).
  2. Non-interactive drawn vector checkboxes (`PdfRect` small stroked squares) classified by:
     (a) interior dark fill, (b) crossing checkmark/X polyline, (c) interior check glyph word,
     OR (d) optional rendered pixel interior ink-density verification (works on raster marks too!).
  3. Bidirectional spatial label binding (checks label to right OR left of checkbox on same y-line).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .pdf_page_ir import PdfPageIR, render_pdf_crop_rgb

_TOKEN_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]+")


def _box_contains_center(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    pad: float = 24.0,
) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def _interior_ink_ratio(pdf_path: Path, box_norm: tuple[float, float, float, float], page_index: int = 0) -> float:
    """Measure dark-pixel ink fraction inside the inner 58% of a drawn checkbox square."""
    try:
        x0, y0, x1, y1 = box_norm
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        # Shrink by 21% on each side to exclude the checkbox border itself
        ix0, iy0 = x0 + bw * 0.21, y0 + bh * 0.21
        ix1, iy1 = x1 - bw * 0.21, y1 - bh * 0.21
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        crop = render_pdf_crop_rgb(pdf_path, (ix0, iy0, ix1, iy1), page_index=page_index, dpi=300.0, pad_frac=0.0)
        arr = np.asarray(crop.convert("L"), dtype=np.uint8)
        if arr.size == 0:
            return 0.0
        return float(np.mean(arr < 175))
    except Exception:
        return 0.0


def _detect_drawn_vector_checkboxes(
    ir: PdfPageIR,
    pdf_path: Path | None = None,
    page_index: int = 0,
    use_pixel_fallback: bool = False,
) -> list[tuple[tuple[float, float, float, float], bool]]:
    """Detect small stroked vector squares and determine checked state physically."""
    boxes: list[tuple[tuple[float, float, float, float], bool]] = []
    for r in ir.rects:
        if not r.stroked:
            continue
        w, h = r.width, r.height
        if not (5.5 <= w <= 26.0 and 5.5 <= h <= 26.0):
            continue
        ratio = w / max(0.1, h)
        if not (0.65 <= ratio <= 1.55):
            continue
        rb = (r.x0, r.y0, r.x1, r.y1)
        checked = False
        if r.filled and r.fill_color is not None:
            lum = 0.299 * r.fill_color[0] + 0.587 * r.fill_color[1] + 0.114 * r.fill_color[2]
            if lum < 140.0:
                checked = True
        if not checked:
            for pl in ir.polylines:
                in_pts = [
                    p
                    for p in pl.points
                    if (r.x0 - 3.0) <= p[0] <= (r.x1 + 3.0) and (r.y0 - 3.0) <= p[1] <= (r.y1 + 3.0)
                ]
                if len(in_pts) >= 2:
                    xs = [p[0] for p in in_pts]
                    ys = [p[1] for p in in_pts]
                    if (max(xs) - min(xs)) >= w * 0.30 and (max(ys) - min(ys)) >= h * 0.30:
                        checked = True
                        break
        if not checked:
            for wd in ir.words:
                if _box_contains_center(rb, wd.bbox, pad=2.5):
                    if wd.text.strip().lower() in ("x", "✓", "✔", "☑", "☒", "v"):
                        checked = True
                        break
        if not checked and use_pixel_fallback and pdf_path is not None and pdf_path.is_file():
            if _interior_ink_ratio(pdf_path, rb, page_index=page_index) >= 0.14:
                checked = True
        boxes.append((rb, checked))
    return boxes


def _adjacent_labels(ir: PdfPageIR, cb_box: tuple[float, float, float, float]) -> tuple[str, str]:
    """Return `(right_label, left_label)` from PDFium words aligned horizontally with `cb_box`."""
    cy = 0.5 * (cb_box[1] + cb_box[3])
    right_words = sorted(
        (w for w in ir.words if abs(0.5 * (w.bbox[1] + w.bbox[3]) - cy) <= 12.0 and 0.0 <= (w.bbox[0] - cb_box[2]) <= 180.0),
        key=lambda w: w.bbox[0],
    )
    left_words = sorted(
        (w for w in ir.words if abs(0.5 * (w.bbox[1] + w.bbox[3]) - cy) <= 12.0 and 0.0 <= (cb_box[0] - w.bbox[2]) <= 180.0),
        key=lambda w: w.bbox[0],
    )
    right_lbl = " ".join(w.text for w in right_words[:4]).strip()
    left_lbl = " ".join(w.text for w in left_words[-4:]).strip()
    return right_lbl, left_lbl


def verify_forms_universal(
    regions: list[dict[str, Any]],
    ir: PdfPageIR,
    *,
    pdf_path: Path | None = None,
    page_index: int = 0,
    use_pixel_fallback: bool = False,
) -> tuple[int, int]:
    """Reconcile checkbox states and filled AcroForm values strictly from ISO-32000 physical cues."""
    n_cb = 0
    n_tx = 0

    phys_cbs: list[tuple[tuple[float, float, float, float], bool, str, str]] = []
    for w in ir.widgets:
        if w.field_type in ("checkbox", "radio"):
            rlbl, llbl = _adjacent_labels(ir, w.bbox)
            phys_cbs.append((w.bbox, w.is_checked, rlbl, llbl))

    if not phys_cbs and ir.is_digital_pdf:
        for rb, is_chk in _detect_drawn_vector_checkboxes(
            ir, pdf_path=pdf_path, page_index=page_index, use_pixel_fallback=use_pixel_fallback
        ):
            rlbl, llbl = _adjacent_labels(ir, rb)
            phys_cbs.append((rb, is_chk, rlbl, llbl))

    for cb_box, is_chk, rlbl, llbl in phys_cbs:
        target_glyph = "☑" if is_chk else "☐"
        wrong_glyphs = ("☐", "□") if is_chk else ("☑", "☒", "■")
        wrong_cls = "[" + "".join(wrong_glyphs) + "]"
        matched = False

        # Try right-of-checkbox label first (`☐ Label` -> `☑ Label`)
        if rlbl and len(rlbl) >= 2:
            esc_r = r"\s+".join(re.escape(t) for t in rlbl.split()[:3])
            pat_r = re.compile(rf"({wrong_cls})(\s*{esc_r})", re.IGNORECASE)
            for reg in regions:
                rb = tuple(float(v) for v in reg["bbox"])
                if not _box_contains_center(rb, cb_box, pad=30.0):
                    continue
                content = str(reg.get("content") or "")
                new_c, cnt = pat_r.subn(target_glyph + r"\2", content, count=1)
                if cnt > 0:
                    reg["content"] = new_c
                    n_cb += 1
                    matched = True
                    break

        # Try left-of-checkbox label (`Label ☐` -> `Label ☑`)
        if not matched and llbl and len(llbl) >= 2:
            esc_l = r"\s+".join(re.escape(t) for t in llbl.split()[-3:])
            pat_l = re.compile(rf"({esc_l}\s*)({wrong_cls})", re.IGNORECASE)
            for reg in regions:
                rb = tuple(float(v) for v in reg["bbox"])
                if not _box_contains_center(rb, cb_box, pad=30.0):
                    continue
                content = str(reg.get("content") or "")
                new_c, cnt = pat_l.subn(r"\1" + target_glyph, content, count=1)
                if cnt > 0:
                    reg["content"] = new_c
                    n_cb += 1
                    break

    # Verify non-empty AcroForm filled text/choice fields exist in their spatial region
    all_text = "\n".join(str(r.get("content") or "") for r in regions)
    for w in ir.widgets:
        if w.field_type not in ("text", "choice"):
            continue
        val = w.value.strip()
        if not val or len(val) < 2 or not _TOKEN_RE.search(val):
            continue
        if val in all_text:
            continue
        for reg in regions:
            rb = tuple(float(v) for v in reg["bbox"])
            if _box_contains_center(rb, w.bbox, pad=22.0) and str(reg.get("category") or "").lower() != "table":
                content = str(reg.get("content") or "")
                if re.search(r"_{4,}", content):
                    reg["content"] = re.sub(r"_{4,}", val, content, count=1)
                    all_text += "\n" + val
                    n_tx += 1
                    break

    return n_cb, n_tx
