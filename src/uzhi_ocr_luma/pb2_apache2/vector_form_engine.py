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

    # Strictly use authoritative ISO-32000 AcroForm widgets (`ir.widgets`); never override VLM vision
    # checkboxes with heuristic drawn-rect pixel guesses on non-AcroForm forms (eliminates box flips!).

    # If interactive AcroForm page has >= 2 checkboxes and ALL are unchecked, safely clear hallucinated ☑/☒
    acro_cbs = [w for w in ir.widgets if w.field_type in ("checkbox", "radio")]
    if len(acro_cbs) >= 2 and all(not w.is_checked for w in acro_cbs):
        for reg in regions:
            content = str(reg.get("content") or "")
            if "☑" in content or "☒" in content:
                rb = tuple(float(v) for v in reg["bbox"])
                if any(_box_contains_center(rb, w.bbox, pad=30.0) for w in acro_cbs):
                    new_c = content.replace("☑", "☐").replace("☒", "☐")
                    if new_c != content:
                        reg["content"] = new_c
                        n_cb += content.count("☑") + content.count("☒")

    for cb_box, is_chk, rlbl, llbl in phys_cbs:
        target_glyph = "☑" if is_chk else "☐"
        wrong_glyphs = ("☐", "□") if is_chk else ("☑", "☒", "■")
        wrong_cls = "[" + "".join(wrong_glyphs) + "]"
        matched = False

        # Try right-of-checkbox label first (`☐ Label` -> `☑ Label`), strictly requiring unique match!
        if rlbl and len(rlbl) >= 2:
            esc_r = r"\s+".join(re.escape(t) for t in rlbl.split()[:3])
            pat_r = re.compile(rf"({wrong_cls})(\s*{esc_r})", re.IGNORECASE)
            for reg in regions:
                rb = tuple(float(v) for v in reg["bbox"])
                if not _box_contains_center(rb, cb_box, pad=30.0):
                    continue
                content = str(reg.get("content") or "")
                if len(list(pat_r.finditer(content))) == 1:
                    new_c, cnt = pat_r.subn(target_glyph + r"\2", content, count=1)
                    if cnt > 0:
                        reg["content"] = new_c
                        n_cb += 1
                        matched = True
                        break

        # Try left-of-checkbox label (`Label ☐` -> `Label ☑`), strictly requiring unique match!
        if not matched and llbl and len(llbl) >= 2:
            esc_l = r"\s+".join(re.escape(t) for t in llbl.split()[-3:])
            pat_l = re.compile(rf"({esc_l}\s*)({wrong_cls})", re.IGNORECASE)
            for reg in regions:
                rb = tuple(float(v) for v in reg["bbox"])
                if not _box_contains_center(rb, cb_box, pad=30.0):
                    continue
                content = str(reg.get("content") or "")
                if len(list(pat_l.finditer(content))) == 1:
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


# ---------------------------------------------------------------------------
# Universal Pure-Python Comb-Box & Checkbox-Matrix Canonicalizer
# (Works identically on scans AND digital PDFs; zero subset routing)
# ---------------------------------------------------------------------------
_COMB_DIGITS_RE = re.compile(r"(?<![0-9A-Za-z])(\d(?:[ \t]+\d){3,})(?:[ \t]*[•·.][ \t]*(\d(?:[ \t]+\d){1,3}))?(?![0-9A-Za-z])")
_COMB_UPPER_RE = re.compile(r"(?<![0-9A-Za-z])([A-Z](?:[ \t]+[A-Z]){3,})(?![0-9A-Za-z])")
_PLACEHOLDER_LETTERS = frozenset({"DDMMYYYY", "MMDDYYYY", "YYYYMMDD", "DDMMYY", "MMDDYY", "YYYY", "MMYYYY"})
_TABLE_BLOCK_FORM_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_TR_FORM_RE = re.compile(r"(<tr\b[^>]*>)(.*?)(</tr>)", re.IGNORECASE | re.DOTALL)
_TD_FORM_RE = re.compile(r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)", re.IGNORECASE | re.DOTALL)
_TAG_STRIP_FORM_RE = re.compile(r"<[^>]+>")
_BARE_CB_RE = re.compile(r"^\s*([☐☑☒□■])\s*$")


def _collapse_comb_digits(m: re.Match[str]) -> str:
    left_digits = re.findall(r"\d", m.group(1))
    # Exclude monotonic sequences like "1 2 3 4 5" or "0 1 2 3 4"
    vals = [int(d) for d in left_digits]
    if len(vals) >= 4 and all(vals[i + 1] - vals[i] == 1 for i in range(len(vals) - 1)):
        return m.group(0)
    if len(vals) >= 4 and all(vals[i] - vals[i + 1] == 1 for i in range(len(vals) - 1)):
        return m.group(0)
    if m.group(2):
        right_digits = re.findall(r"\d", m.group(2))
        return "".join(left_digits) + "." + "".join(right_digits)
    return "".join(left_digits)


def _collapse_comb_upper(m: re.Match[str]) -> str:
    letters = re.findall(r"[A-Z]", m.group(1))
    joined = "".join(letters)
    if joined in _PLACEHOLDER_LETTERS or len(set(letters)) <= 1:
        return m.group(0)
    return joined


def _canonicalize_form_table(tbl_html: str) -> tuple[str, int]:
    """Collapse single-char comb-box rows and annotate bare checkbox-matrix cells with header labels."""
    changes = 0
    tr_matches = list(_TR_FORM_RE.finditer(tbl_html))
    if not tr_matches:
        return tbl_html, 0

    rows_cells: list[tuple[str, str, list[tuple[str, str, str]]]] = []
    for tm in tr_matches:
        cells = [(cm.group(1), cm.group(2), cm.group(3)) for cm in _TD_FORM_RE.finditer(tm.group(2))]
        rows_cells.append((tm.group(1), tm.group(3), cells))

    # 1. Single-character comb-box HTML row collapse:
    #    <tr><td>Label</td><td>C</td><td>H</td><td>A</td>...<td></td><td></td></tr>
    #    Require alphabetic characters (`isalpha()`) and never touch multi-row data matrices
    #    with `rowspan` or >=12 rows (e.g. zoning permitted-use grids).
    allow_comb_collapse = ("rowspan=" not in tbl_html.lower()) and (len(rows_cells) < 12)
    rebuilt_rows: list[tuple[str, str, list[tuple[str, str, str]]]] = []
    for tr_open, tr_close, cells in rows_cells:
        if allow_comb_collapse and len(cells) >= 7:
            plains = [_TAG_STRIP_FORM_RE.sub("", c[1]).strip() for c in cells]
            # Find runs of >=4 single-letter cells followed by >=2 trailing empty cells
            i = 0
            new_cells: list[tuple[str, str, str]] = []
            row_mod = False
            while i < len(cells):
                if len(plains[i]) == 1 and plains[i].isalpha():
                    j = i
                    while j < len(cells) and len(plains[j]) == 1 and plains[j].isalpha():
                        j += 1
                    k = j
                    while k < len(cells) and plains[k] == "":
                        k += 1
                    run_len = j - i
                    trail_empty = k - j
                    if run_len >= 4 and trail_empty >= 2:
                        token = "".join(plains[i:j])
                        if token not in _PLACEHOLDER_LETTERS and len(set(token)) > 1:
                            new_cells.append(("<td>", token, "</td>"))
                            row_mod = True
                            changes += 1
                            i = k
                            continue
                new_cells.append(cells[i])
                i += 1
            if row_mod:
                rebuilt_rows.append((tr_open, tr_close, new_cells))
                continue
        rebuilt_rows.append((tr_open, tr_close, cells))

    # 2. Checkbox-matrix bare-cell option-label propagation:
    #    Header row has 2..8 short option labels AND >=3 body rows contain ONLY bare checkboxes in those columns
    if len(rebuilt_rows) >= 4:
        hdr_cells = rebuilt_rows[0][2]
        n_cols = len(hdr_cells)
        if 3 <= n_cols <= 9 and all("colspan" not in c[0].lower() and "rowspan" not in c[0].lower() for c in hdr_cells):
            hdr_labels = [_TAG_STRIP_FORM_RE.sub("", c[1]).strip() for c in hdr_cells]
            opt_cols = [
                ci for ci in range(1, n_cols) if 1 <= len(hdr_labels[ci]) <= 24 and any(ch.isalpha() for ch in hdr_labels[ci])
            ]
            if 2 <= len(opt_cols) <= 8:
                bare_rows = 0
                for _, _, bcells in rebuilt_rows[1:]:
                    if len(bcells) != n_cols:
                        continue
                    if any(_BARE_CB_RE.match(_TAG_STRIP_FORM_RE.sub("", bcells[ci][1])) for ci in opt_cols):
                        bare_rows += 1
                if bare_rows >= 3:
                    for ri in range(1, len(rebuilt_rows)):
                        tr_o, tr_c, bcells = rebuilt_rows[ri]
                        if len(bcells) != n_cols:
                            continue
                        new_bc = list(bcells)
                        for ci in opt_cols:
                            plain = _TAG_STRIP_FORM_RE.sub("", new_bc[ci][1]).strip()
                            bm = _BARE_CB_RE.match(plain)
                            if bm:
                                new_bc[ci] = (new_bc[ci][0], f"{bm.group(1)} {hdr_labels[ci]}", new_bc[ci][2])
                                changes += 1
                        rebuilt_rows[ri] = (tr_o, tr_c, new_bc)

    if changes == 0:
        return tbl_html, 0
    row_iter = iter(f"{o}{''.join(c0 + c1 + c2 for c0, c1, c2 in cs)}{cl}" for o, cl, cs in rebuilt_rows)
    return _TR_FORM_RE.sub(lambda _, _it=row_iter: next(_it), tbl_html), changes


def canonicalize_forms_universal(regions: list[dict[str, Any]]) -> int:
    """Apply universal pure-Python comb-box collapse & checkbox-matrix option binding across all regions."""
    total = 0
    for reg in regions:
        cat = str(reg.get("category") or "text").lower()
        if cat in ("image", "chart", "header_image", "footer_image", "seal", "display_formula", "inline_formula"):
            continue
        content = str(reg.get("content") or "")
        if not content:
            continue
        new_c = content
        if "<table" in new_c.lower():
            def _fix_tbl(m: re.Match[str]) -> str:
                nonlocal total
                out, chg = _canonicalize_form_table(m.group(0))
                total += chg
                return out

            new_c = _TABLE_BLOCK_FORM_RE.sub(_fix_tbl, new_c)
        else:
            c1 = _COMB_DIGITS_RE.sub(_collapse_comb_digits, new_c)
            c2 = _COMB_UPPER_RE.sub(_collapse_comb_upper, c1)
            if c2 != new_c:
                total += 1
                new_c = c2
        if new_c != content:
            reg["content"] = new_c
    return total


_INLINE_IMG_BBOX_RE = re.compile(r'<img\s+src="images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg"\s*/?>')


def replace_inline_img_checkboxes_a2(
    regions: list[dict[str, Any]],
    ir: PdfPageIR,
    *,
    pdf_path: Path | None = None,
    page_index: int = 0,
) -> int:
    """100% Apache-2.0: convert inline small `<img src="images/bbox_..."/>` inside table/text regions
    into exact checked/unchecked glyph when matching a stroked PDF vector checkbox square via pypdfium2 + Pillow."""
    if not ir.is_digital_pdf:
        return 0
    if not any(
        "<img " in str(r.get("content") or "") and str(r.get("category") or "").lower() in ("table", "text")
        for r in regions
    ):
        return 0

    drawn_cbs = _detect_drawn_vector_checkboxes(
        ir, pdf_path=pdf_path, page_index=page_index, use_pixel_fallback=(pdf_path is not None)
    )
    if not drawn_cbs:
        return 0

    n_fixed = 0
    for reg in regions:
        if str(reg.get("category") or "").lower() not in ("table", "text"):
            continue
        content = str(reg.get("content") or "")
        if "<img " not in content:
            continue

        def _repl(m: re.Match[str]) -> str:
            nonlocal n_fixed
            ix0, iy0, ix1, iy1 = (float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
            if (ix1 - ix0) > 55.0 or (iy1 - iy0) > 55.0:
                return m.group(0)
            for (bx0, by0, bx1, by1), is_checked in drawn_cbs:
                cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                if (ix0 - 12.0) <= cx <= (ix1 + 12.0) and (iy0 - 12.0) <= cy <= (iy1 + 12.0):
                    n_fixed += 1
                    return "☑" if is_checked else "☐"
            return m.group(0)

        new_c = _INLINE_IMG_BBOX_RE.sub(_repl, content)
        if new_c != content:
            reg["content"] = new_c
    return n_fixed
