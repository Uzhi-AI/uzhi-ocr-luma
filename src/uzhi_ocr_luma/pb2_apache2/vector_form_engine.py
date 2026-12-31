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
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .pdf_page_ir import PdfPageIR, render_pdf_crop_rgb, render_pdf_page_rgb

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

    # 2. Checkbox-matrix bare-cell option-label propagation (supports both single-row AND rowspan multi-row headers!):
    #    Header row has 2..8 short option labels AND >=3 following body rows contain bare checkboxes in those columns.
    if len(rebuilt_rows) >= 4:
        for h_idx in range(min(6, len(rebuilt_rows) - 3)):
            hdr_cells = rebuilt_rows[h_idx][2]
            if not (2 <= len(hdr_cells) <= 9):
                continue
            if not all("colspan" not in c[0].lower() and "rowspan" not in c[0].lower() for c in hdr_cells):
                continue
            hdr_labels = [_TAG_STRIP_FORM_RE.sub("", c[1]).strip() for c in hdr_cells]
            # Check standard alignment (col_offset=0, n_body_cols=len(hdr_cells)) OR
            # rowspan sub-header row alignment (col_offset=1, n_body_cols=len(hdr_cells)+1 when prev row has rowspan)
            prev_has_rowspan = h_idx > 0 and any("rowspan" in c[0].lower() for c in rebuilt_rows[h_idx - 1][2])
            alignments: list[tuple[int, int]] = [(0, len(hdr_cells))]
            if prev_has_rowspan and 2 <= len(hdr_cells) <= 8:
                alignments.append((1, len(hdr_cells) + 1))

            applied_hdr = False
            for col_off, n_body_cols in alignments:
                if not (3 <= n_body_cols <= 9):
                    continue
                col_to_lbl: dict[int, str] = {}
                start_hi = 0 if col_off == 1 else 1
                for hi in range(start_hi, len(hdr_labels)):
                    lbl = hdr_labels[hi]
                    if 1 <= len(lbl) <= 24 and any(ch.isalpha() for ch in lbl) and not _BARE_CB_RE.match(lbl):
                        col_to_lbl[hi + col_off] = lbl
                if not (2 <= len(col_to_lbl) <= 8):
                    continue
                opt_cols = sorted(col_to_lbl)
                bare_rows = 0
                for _, _, bcells in rebuilt_rows[h_idx + 1 :]:
                    if len(bcells) != n_body_cols:
                        continue
                    if any(_BARE_CB_RE.match(_TAG_STRIP_FORM_RE.sub("", bcells[ci][1])) for ci in opt_cols):
                        bare_rows += 1
                if bare_rows >= 3:
                    for ri in range(h_idx + 1, len(rebuilt_rows)):
                        tr_o, tr_c, bcells = rebuilt_rows[ri]
                        if len(bcells) != n_body_cols:
                            continue
                        new_bc = list(bcells)
                        for ci in opt_cols:
                            plain = _TAG_STRIP_FORM_RE.sub("", new_bc[ci][1]).strip()
                            bm = _BARE_CB_RE.match(plain)
                            if bm:
                                new_bc[ci] = (new_bc[ci][0], f"{bm.group(1)} {col_to_lbl[ci]}", new_bc[ci][2])
                                changes += 1
                        rebuilt_rows[ri] = (tr_o, tr_c, new_bc)
                    applied_hdr = True
                    break
            if applied_hdr:
                break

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


_AF_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_AF_TR_RE = re.compile(r"(<tr\b[^>]*>)(.*?)(</tr>)", re.DOTALL | re.IGNORECASE)
_AF_TD_RE = re.compile(r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)", re.DOTALL | re.IGNORECASE)
_AF_LINE_ID_RE = re.compile(r"^(?:\d{1,3}\s*[a-z]?|\d{1,2}\.\d{1,2}|\(\d{1,2}[a-z]?\)|[a-z](?:\s*\d)?)$", re.IGNORECASE)
_AF_FULL_SUB_ID_RE = re.compile(r"^(\d{1,3})([a-z]\d?)$", re.IGNORECASE)
_AF_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _af_plain(s: str) -> str:
    return re.sub(r"\s+", " ", _AF_TAG_STRIP_RE.sub("", s)).strip()


def _af_is_valid_line_id(p: str) -> bool:
    if not p or not _AF_LINE_ID_RE.match(p):
        return False
    compact = re.sub(r"\s+", "", p)
    if re.match(r"^(?:19|20)\d{2}$", compact) or compact.startswith("0."):
        return False
    return True


def _canonicalize_acroform_line_ids_table(tbl_html: str) -> tuple[str, int]:
    rows = list(_AF_TR_RE.finditer(tbl_html))
    if len(rows) < 3:
        return tbl_html, 0

    parsed_rows = []
    gutter_hits = 0
    empty_or_dup_rows = 0
    for rm in rows:
        cells = list(_AF_TD_RE.finditer(rm.group(2)))
        plains = [_af_plain(c.group(2)) for c in cells]
        parsed_rows.append((rm, cells, plains))
        if any(p in ("", "( )", "()", "00", "☐", "☑", "●") or p.startswith("☐") for p in plains):
            empty_or_dup_rows += 1
        for i in range(len(plains) - 1):
            p0, p1 = plains[i], plains[i + 1]
            if _af_is_valid_line_id(p0) and re.search(r"[A-Za-z]{2,}", p1) and not _af_is_valid_line_id(p1):
                c0 = re.sub(r"\s+", "", p0).lower()
                if not p1.lower().startswith(c0 + " "):
                    gutter_hits += 1
                    break

    do_gutter = gutter_hits >= 3 and empty_or_dup_rows >= 2
    n_changed = 0
    out_parts: list[str] = []
    last = 0
    for rm, cells, plains in parsed_rows:
        out_parts.append(tbl_html[last : rm.start()])
        last = rm.end()
        if len(cells) < 2:
            out_parts.append(rm.group(0))
            continue

        new_inners = [c.group(2) for c in cells]
        row_changed = False

        if do_gutter:
            i = 0
            while i < len(plains) - 1:
                p0, p1 = plains[i], plains[i + 1]
                if not _af_is_valid_line_id(p0) or "colspan" in cells[i].group(1).lower():
                    i += 1
                    continue
                min_words = 1 if re.search(r"\d", p0) else 2
                if (
                    len(p1.split()) < min_words
                    or not re.match(r"^[(\"]*?[A-Za-z]{2,}", p1)
                    or "/" in p1.split()[0]
                    or _af_is_valid_line_id(p1)
                ):
                    i += 1
                    continue
                compact_id = re.sub(r"\s+", "", p0)
                if p1.lower().startswith(compact_id.lower() + " ") or p1.lower().startswith(compact_id.lower() + "."):
                    i += 2
                    continue
                eff_id = compact_id
                if re.match(r"^[a-z]\d?$", compact_id, re.IGNORECASE):
                    for k in range(i + 2, min(len(plains), i + 6)):
                        m_full = _AF_FULL_SUB_ID_RE.match(plains[k])
                        if m_full and m_full.group(2).lower() == compact_id.lower():
                            eff_id = plains[k]
                            break
                new_inners[i + 1] = f"{eff_id} {new_inners[i + 1].lstrip()}"
                n_changed += 1
                row_changed = True
                i += 2

        for i in range(len(plains) - 1):
            p0 = plains[i]
            for k in range(i + 1, min(len(plains), i + 3)):
                m_full = _AF_FULL_SUB_ID_RE.match(plains[k])
                if m_full and re.match(rf"^{re.escape(m_full.group(2))}\.?\s+[A-Za-z]", p0):
                    new_inners[i] = re.sub(
                        rf"^(\s*(?:<[^>]+>\s*)*){re.escape(m_full.group(2))}\.?(\s+)",
                        rf"\g<1>{plains[k]}\g<2>",
                        new_inners[i],
                        count=1,
                    )
                    n_changed += 1
                    row_changed = True
                    break

        if not row_changed:
            out_parts.append(rm.group(0))
        else:
            row_body = rm.group(2)
            r_parts: list[str] = []
            r_last = 0
            for c, ni in zip(cells, new_inners, strict=True):
                r_parts.append(row_body[r_last : c.start()])
                r_parts.append(c.group(1) + ni + c.group(3))
                r_last = c.end()
            r_parts.append(row_body[r_last:])
            out_parts.append(rm.group(1) + "".join(r_parts) + rm.group(3))

    out_parts.append(tbl_html[last:])
    return "".join(out_parts), n_changed


def canonicalize_acroform_line_ids_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """100% Apache-2.0 ISO-32000 AcroForm Line-ID Cell Alignment (`pypdfium2` `ir.widgets`, zero fitz).

    On interactive AcroForm PDFs (`bool(ir.widgets)`), propagates left-gutter line IDs (`1a`, `2b`, `14`)
    into adjacent field-description cells and expands bare sub-IDs (`a` -> `1a`) verified by the row's
    right-side value-box ID, strictly preserving table layout.
    """
    if not ir.widgets:
        return 0
    total = 0
    for reg in regions:
        c = str(reg.get("content") or "")
        if "<table" not in c.lower():
            continue

        def _repl(m: re.Match[str]) -> str:
            nonlocal total
            nt, nc = _canonicalize_acroform_line_ids_table(m.group(0))
            total += nc
            return nt

        c2 = _AF_TABLE_RE.sub(_repl, c)
        if c2 != c:
            reg["content"] = c2
    return total


# ---------------------------------------------------------------------------
# Universal ISO-32000 Flat Vector & Unicode-Glyph Unchecked Checkbox Recovery
# (100% Apache-2.0 `pypdfium2` `PdfPageIR`, zero fitz, zero subset routing)
# ---------------------------------------------------------------------------
_HOLLOW_BOX_GLYPHS: frozenset[str] = frozenset("☐□❏❐❑❒▢")
_VCB_IMG_BB_RE = re.compile(
    r"<img\s+src=[\"\']images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg[\"\']\s*/?>",
    re.IGNORECASE,
)


def _rect_pt_from_norm(bb: tuple[float, float, float, float], pw: float, ph: float) -> tuple[float, float, float, float]:
    return (bb[0] * pw / 1000.0, bb[1] * ph / 1000.0, bb[2] * pw / 1000.0, bb[3] * ph / 1000.0)


def _pt_rects_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _pt_rect_contains_pt(r: tuple[float, float, float, float], x: float, y: float) -> bool:
    return r[0] <= x <= r[2] and r[1] <= y <= r[3]


def _pt_rect_contains_rect(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def _extract_isolated_squares_ir(
    ir: PdfPageIR,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Return `(stroked_vector_squares_pt, unicode_hollow_glyph_squares_pt)` from pure PDFium IR."""
    pw, ph = float(ir.width_pt or 0.0), float(ir.height_pt or 0.0)
    if pw <= 1.0 or ph <= 1.0:
        return [], []

    raw_sqs: list[tuple[float, float, float, float]] = []
    for rc in ir.rects:
        if not rc.stroked:
            continue
        sc = rc.stroke_color
        if sc is not None and sc[0] > 230 and sc[1] > 230 and sc[2] > 230:
            continue
        if rc.filled and rc.fill_color is not None:
            fc = rc.fill_color
            if not (fc[0] > 217 and fc[1] > 217 and fc[2] > 217):
                continue
        r = _rect_pt_from_norm((rc.x0, rc.y0, rc.x1, rc.y1), pw, ph)
        w, h = r[2] - r[0], r[3] - r[1]
        if not (5.5 <= w <= 16.5 and 5.5 <= h <= 16.5 and 0.78 <= (w / max(0.1, h)) <= 1.28):
            continue
        if not any(abs(r[0] - u[0]) <= 2.0 and abs(r[1] - u[1]) <= 2.0 for u in raw_sqs):
            raw_sqs.append(r)

    # Filter out horizontal comb-box runs (>=3 touching squares with gap <= 2.8pt)
    n = len(raw_sqs)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        ri = raw_sqs[i]
        cy_i = 0.5 * (ri[1] + ri[3])
        for j in range(i + 1, n):
            rj = raw_sqs[j]
            cy_j = 0.5 * (rj[1] + rj[3])
            if abs(cy_i - cy_j) <= 3.0:
                gap = max(rj[0] - ri[2], ri[0] - rj[2])
                if -2.0 <= gap <= 2.8:
                    adj[i].append(j)
                    adj[j].append(i)

    comb_indices: set[int] = set()
    seen: set[int] = set()
    for i in range(n):
        if i in seen:
            continue
        comp: list[int] = []
        stack = [i]
        seen.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(comp) >= 3:
            comb_indices.update(comp)
    vec_sqs = [raw_sqs[i] for i in range(n) if i not in comb_indices]

    # Also extract Unicode hollow checkbox glyph rects (e.g. '❑', '☐', '□') from ir.words / ir.markers
    glyph_sqs: list[tuple[float, float, float, float]] = []
    for w in ir.words:
        tx = w.text.strip()
        if len(tx) == 1 and tx in _HOLLOW_BOX_GLYPHS:
            r = _rect_pt_from_norm(w.bbox, pw, ph)
            gw, gh = r[2] - r[0], r[3] - r[1]
            if 4.0 <= gw <= 24.0 and 4.0 <= gh <= 26.0:
                if not any(abs(r[0] - u[0]) <= 3.0 and abs(r[1] - u[1]) <= 3.0 for u in vec_sqs + glyph_sqs):
                    glyph_sqs.append(r)
    for mk in ir.markers:
        tx = mk.text.strip()
        if len(tx) == 1 and tx in _HOLLOW_BOX_GLYPHS:
            r = _rect_pt_from_norm(mk.bbox, pw, ph)
            gw, gh = r[2] - r[0], r[3] - r[1]
            if 4.0 <= gw <= 24.0 and 4.0 <= gh <= 26.0:
                if not any(abs(r[0] - u[0]) <= 3.0 and abs(r[1] - u[1]) <= 3.0 for u in vec_sqs + glyph_sqs):
                    glyph_sqs.append(r)

    return vec_sqs, glyph_sqs


def _square_has_mark_ir(
    sq: tuple[float, float, float, float],
    words_pt: list[tuple[float, float, float, float, str]],
    rects_pt: list[tuple[tuple[float, float, float, float], bool, bool]],
    polylines_pt: list[list[tuple[float, float]]],
    *,
    is_glyph: bool,
) -> bool:
    inner = (sq[0] - 1.2, sq[1] - 1.2, sq[2] + 1.2, sq[3] + 1.2)
    sq_w, sq_h = sq[2] - sq[0], sq[3] - sq[1]
    for wx0, wy0, wx1, wy1, wt in words_pt:
        if is_glyph and len(wt) == 1 and wt in _HOLLOW_BOX_GLYPHS:
            continue
        if _pt_rect_contains_pt(inner, 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)):
            return True
    for dr, vis_stroke, vis_fill in rects_pt:
        if (
            abs(dr[0] - sq[0]) <= 1.2
            and abs(dr[1] - sq[1]) <= 1.2
            and abs(dr[2] - sq[2]) <= 1.2
            and abs(dr[3] - sq[3]) <= 1.2
        ):
            continue
        dw, dh = dr[2] - dr[0], dr[3] - dr[1]
        if _pt_rect_contains_rect(inner, dr) and max(dw, dh) >= 2.2:
            if (dw < sq_w * 0.90 or dh < sq_h * 0.90) and (vis_stroke or vis_fill):
                return True
    for pts in polylines_pt:
        for i in range(len(pts) - 1):
            p1, p2 = pts[i], pts[i + 1]
            dx, dy = abs(p2[0] - p1[0]), abs(p2[1] - p1[1])
            if dx >= 2.5 and dy >= 2.5:
                mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
                if _pt_rect_contains_pt(inner, mx, my):
                    return True
    return False


def recover_vector_and_glyph_checkboxes_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """100% Apache-2.0 ISO-32000 Flat Vector & Unicode-Glyph Unchecked Checkbox Recovery (`pypdfium2`, zero fitz).

    On non-AcroForm born-digital pages with >=3 isolated vector/glyph checkboxes:
      1. Replaces tiny inline `<img src="images/bbox_...jpg" />` intersecting a verified square with `☑`/`☐`.
      2. Binds each verified unchecked square to its tightest adjacent label (right <= 18pt, left <= 22pt or
         165pt in a >=3-box vertical column, or directly above for exact `<td>` cells) and restores omitted `☐`
         strictly when `1 <= matches <= vector_square_count`.
    """
    if not ir.is_digital_pdf or ir.is_garbled_text or ir.widgets or ir.auto_derotate_cw != 0:
        return 0
    if len(ir.words) < 15 or ir.width_pt <= 1.0 or ir.height_pt <= 1.0:
        return 0

    vec_sqs, glyph_sqs = _extract_isolated_squares_ir(ir)
    all_sqs: list[tuple[tuple[float, float, float, float], bool]] = [(s, False) for s in vec_sqs] + [
        (s, True) for s in glyph_sqs
    ]
    if len(all_sqs) < 3:
        return 0

    pw, ph = float(ir.width_pt), float(ir.height_pt)
    words_pt: list[tuple[float, float, float, float, str]] = []
    for w in ir.words:
        s = w.text.strip()
        if s:
            r = _rect_pt_from_norm(w.bbox, pw, ph)
            words_pt.append((r[0], r[1], r[2], r[3], s))

    rects_pt: list[tuple[tuple[float, float, float, float], bool, bool]] = []
    for rc in ir.rects:
        dr = _rect_pt_from_norm((rc.x0, rc.y0, rc.x1, rc.y1), pw, ph)
        vis_stroke = rc.stroked and not (
            rc.stroke_color is not None
            and rc.stroke_color[0] > 230
            and rc.stroke_color[1] > 230
            and rc.stroke_color[2] > 230
        )
        vis_fill = rc.filled and not (
            rc.fill_color is not None and rc.fill_color[0] > 230 and rc.fill_color[1] > 230 and rc.fill_color[2] > 230
        )
        rects_pt.append((dr, vis_stroke, vis_fill))

    polylines_pt: list[list[tuple[float, float]]] = [
        [(p[0] * pw / 1000.0, p[1] * ph / 1000.0) for p in pl.points]
        for pl in ir.polylines
        if len(pl.points) >= 2
    ]

    col_aligned: set[int] = set()
    for i, (ri, _) in enumerate(all_sqs):
        if sum(1 for rj, _ in all_sqs if abs(rj[0] - ri[0]) <= 3.5) >= 3:
            col_aligned.add(i)

    sq_states: list[tuple[tuple[float, float, float, float], bool]] = []
    labels: list[tuple[str, str]] = []
    just_rects = [s for s, _ in all_sqs]

    for idx_s, (sq, is_glyph) in enumerate(all_sqs):
        checked = _square_has_mark_ir(sq, words_pt, rects_pt, polylines_pt, is_glyph=is_glyph)
        sq_states.append((sq, checked))
        if checked:
            continue
        cy = 0.5 * (sq[1] + sq[3])
        cx = 0.5 * (sq[0] + sq[2])
        inner = (sq[0] - 1.5, sq[1] - 1.5, sq[2] + 1.5, sq[3] + 1.5)

        same_row_sqs = [o for o in just_rects if o != sq and abs(0.5 * (o[1] + o[3]) - cy) <= 7.0]
        next_sq_x = min((o[0] for o in same_row_sqs if o[0] > sq[2]), default=sq[2] + 220.0)
        prev_sq_x = max((o[2] for o in same_row_sqs if o[2] < sq[0]), default=sq[0] - 240.0)

        # 1) Right-of-box label (gap <= 18pt)
        r_cands = sorted(
            (wx0, wx1, wt)
            for wx0, wy0, wx1, wy1, wt in words_pt
            if abs(0.5 * (wy0 + wy1) - cy) <= 6.5
            and wx0 >= sq[2] - 1.0
            and wx1 <= next_sq_x + 1.0
            and not (len(wt) == 1 and wt in _HOLLOW_BOX_GLYPHS)
            and not _pt_rect_contains_pt(inner, 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1))
        )
        r_lbl = ""
        if r_cands and (r_cands[0][0] - sq[2]) <= 18.0:
            r_toks = [r_cands[0][2]]
            prev_x1 = r_cands[0][1]
            for wx0, wx1, wt in r_cands[1:]:
                if (wx0 - prev_x1) > 16.0 or len(r_toks) >= 7:
                    break
                r_toks.append(wt)
                prev_x1 = wx1
            r_lbl = " ".join(r_toks).strip(" .,:;•-")

        # 2) Left-of-box label (gap <= 22pt, or <= 165pt in a vertical column of >=3 boxes)
        l_lbl = ""
        if not r_lbl:
            max_l_gap = 165.0 if idx_s in col_aligned else 22.0
            l_cands = sorted(
                (wx0, wx1, wt)
                for wx0, wy0, wx1, wy1, wt in words_pt
                if abs(0.5 * (wy0 + wy1) - cy) <= 6.5
                and wx1 <= sq[0] + 1.0
                and wx0 >= prev_sq_x - 1.0
                and not (len(wt) == 1 and wt in _HOLLOW_BOX_GLYPHS)
                and not _pt_rect_contains_pt(inner, 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1))
            )
            if l_cands and (sq[0] - l_cands[-1][1]) <= max_l_gap:
                l_toks = [l_cands[-1][2]]
                next_x0 = l_cands[-1][0]
                for wx0, wx1, wt in reversed(l_cands[:-1]):
                    if (next_x0 - wx1) > 16.0 or len(l_toks) >= 7:
                        break
                    l_toks.append(wt)
                    next_x0 = wx0
                l_toks.reverse()
                l_lbl = " ".join(l_toks).strip(" .,:;•-")

        # 3) Directly-above-box label (for exact <td> cell match ONLY)
        a_lbl = ""
        if not r_lbl and not l_lbl:
            a_cands = sorted(
                (wx0, wx1, wy0, wy1, wt)
                for wx0, wy0, wx1, wy1, wt in words_pt
                if (sq[1] - 20.0) <= wy1 <= (sq[1] + 1.0)
                and (cx - 42.0) <= 0.5 * (wx0 + wx1) <= (cx + 42.0)
                and not (len(wt) == 1 and wt in _HOLLOW_BOX_GLYPHS)
            )
            if a_cands:
                max_y1 = max(c[3] for c in a_cands)
                row_w = sorted((c[0], c[1], c[4]) for c in a_cands if abs(c[3] - max_y1) <= 4.0)
                if row_w:
                    a_toks = [row_w[0][2]]
                    px1 = row_w[0][1]
                    for wx0, wx1, wt in row_w[1:6]:
                        if (wx0 - px1) > 12.0:
                            break
                        a_toks.append(wt)
                        px1 = wx1
                    a_lbl = " ".join(a_toks).strip(" .,:;•-")

        if r_lbl:
            side, lbl = "right", r_lbl
        elif l_lbl:
            side, lbl = "left", l_lbl
        elif a_lbl:
            side, lbl = "above_td", a_lbl
        else:
            continue

        if lbl and len(lbl) >= 3 and sum(1 for c in lbl if c.isalpha()) >= 2:
            if not re.fullmatch(r"[\d\s./:%$\-]+", lbl):
                labels.append((side, lbl))

    total_changes = 0
    cur_texts = [str(r.get("content") or "") for r in regions]

    # Pass 1: Tiny inline <img src="images/bbox_...jpg" /> confirmed by PDF vector square
    for idx, rt in enumerate(cur_texts):
        if "<img" not in rt.lower() or "bbox_" not in rt:
            continue

        def _rep_img(m: re.Match[str]) -> str:
            nonlocal total_changes
            x0, y0, x1, y1 = (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
            bw, bh = x1 - x0, y1 - y0
            if not (5 <= bw <= 45 and 5 <= bh <= 45 and 0.45 <= (bw / max(1, bh)) <= 2.2):
                return m.group(0)
            r_pt = (
                x0 * pw / 1000.0 - 4.0,
                y0 * ph / 1000.0 - 4.0,
                x1 * pw / 1000.0 + 4.0,
                y1 * ph / 1000.0 + 4.0,
            )
            for sq, is_chk in sq_states:
                if _pt_rects_intersect(r_pt, sq):
                    total_changes += 1
                    return "☑" if is_chk else "☐"
            return m.group(0)

        new_rt = _VCB_IMG_BB_RE.sub(_rep_img, rt)
        if new_rt != rt:
            cur_texts[idx] = new_rt
            regions[idx]["content"] = new_rt

    if not labels:
        return total_changes

    lbl_counts = Counter(labels)
    full_md = "\n\n".join(cur_texts)
    for (side, lbl), sq_occ in lbl_counts.items():
        esc = re.escape(lbl)
        already = len(re.findall(rf"(?:[☐☑☒]|\[[ xX]\])\s*{esc}|{esc}\s*(?:[☐☑☒]|\[[ xX]\])", full_md))
        if already >= sq_occ:
            continue

        # Pass 2a: Exact <td> cell match
        td_pat = re.compile(rf"(<t[dh]\b[^>]*>\s*)({esc})(\s*</t[dh]>)", re.IGNORECASE)
        td_matches = sum(len(td_pat.findall(rt)) for rt in cur_texts if "<table" in rt.lower())
        if 1 <= td_matches <= sq_occ:
            repl = r"\1☐ \2\3" if side == "right" else r"\1\2 ☐\3"
            for idx, rt in enumerate(cur_texts):
                if "<table" not in rt.lower():
                    continue
                new_rt, n_sub = td_pat.subn(repl, rt)
                if n_sub:
                    cur_texts[idx] = new_rt
                    regions[idx]["content"] = new_rt
                    total_changes += n_sub
            full_md = "\n\n".join(cur_texts)
            continue

        if side == "above_td" or len(lbl) < 5:
            continue

        # Pass 2b: Plain-text / non-table match ONLY for >=5-char labels
        pat = re.compile(rf"(?<![☐☑☒\w])(?<!\[ \] )(?<!\[x\] )({esc})(?!\s*[☐☑☒Xx✓✔])(?=\b|[^A-Za-z0-9]|$)")
        raw_hits = 0
        for rt in cur_texts:
            parts = re.split(r"(<[^>]+>)", rt)
            raw_hits += sum(len(pat.findall(parts[i])) for i in range(0, len(parts), 2))
        if raw_hits == 0 or raw_hits > sq_occ:
            continue
        repl_txt = r"☐ \1" if side == "right" else r"\1 ☐"
        for idx, rt in enumerate(cur_texts):
            parts = re.split(r"(<[^>]+>)", rt)
            mod = False
            for i in range(0, len(parts), 2):
                p_new, n_sub = pat.subn(repl_txt, parts[i])
                if n_sub:
                    parts[i] = p_new
                    total_changes += n_sub
                    mod = True
            if mod:
                new_rt = "".join(parts)
                cur_texts[idx] = new_rt
                regions[idx]["content"] = new_rt
        full_md = "\n\n".join(cur_texts)

    return total_changes


_OMC_CB_ANY_RE = re.compile(r"\[[ xX✓✔✗✘]\]|[☐☑☒❏❑✓✔✗✘]")
_OMC_CHECK_GLYPHS = frozenset("✓✔✗✘✕✖√")
_OMC_PROSE_CATS = frozenset(
    {"text", "list", "list_item", "paragraph_title", "caption", "footnote", "header", "footer"}
)


def rescue_omitted_margin_checkboxes_a2(
    regions: list[dict[str, Any]],
    ir: PdfPageIR,
    *,
    pdf_path: Path | None = None,
    page_index: int = 0,
    gray_page: np.ndarray | None = None,
) -> int:
    """100% Apache-2.0 ISO-32000 Omitted Right-Margin / Bare-Label Checkbox Rescuer (`pypdfium2` + `numpy`, zero fitz).

    Guarded (`margin_only`, `n_lbl >= 4` & `ratio >= 0.70`):
      - Detects non-comb vector checkbox squares (`5.5..17.5 pt`, aspect `0.78..1.28`).
      - Lazily renders 300-DPI grayscale page ONLY when >= 4 candidate squares exist (0 ms overhead on 95%+ pages).
      - Physically verifies hollow 4-edge border (`>= 0.15` dark) AND non-bullet inner-52% ink (`<= 0.52`).
      - Classifies checked (`[x]`) vs unchecked (`[ ]`) with ambiguous gap `(0.025, 0.06)` strictly skipped.
      - Appends/replaces omitted labeled checkbox rows onto same-Y-band prose regions lacking checkbox marks.
    """
    if not ir.is_digital_pdf or ir.is_garbled_text or ir.auto_derotate_cw != 0:
        return 0
    if ir.width_pt <= 1.0 or ir.height_pt <= 1.0 or not ir.rects:
        return 0
    if gray_page is None and (pdf_path is None or not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf"):
        return 0

    pw, ph = float(ir.width_pt), float(ir.height_pt)
    raw_sq: list[tuple[float, float, float, float]] = []
    for rc in ir.rects:
        x0, y0, x1, y1 = _rect_pt_from_norm((rc.x0, rc.y0, rc.x1, rc.y1), pw, ph)
        w, h = x1 - x0, y1 - y0
        if 5.5 <= w <= 17.5 and 5.5 <= h <= 17.5 and 0.78 <= (w / max(0.1, h)) <= 1.28:
            raw_sq.append((x0, y0, x1, y1))
    if len(raw_sq) < 4:
        return 0

    uniq_sq: list[tuple[float, float, float, float]] = []
    for r in raw_sq:
        if not any(abs(r[0] - u[0]) < 3.0 and abs(r[1] - u[1]) < 3.0 for u in uniq_sq):
            uniq_sq.append(r)
    if len(uniq_sq) < 4:
        return 0

    # Filter out horizontal comb-box runs (>= 3 adjacent squares on same row with gap <= 3.5 pt)
    n = len(uniq_sq)
    comb = [False] * n
    for i in range(n):
        cyi = 0.5 * (uniq_sq[i][1] + uniq_sq[i][3])
        row_n = [j for j in range(n) if abs(0.5 * (uniq_sq[j][1] + uniq_sq[j][3]) - cyi) <= 4.0]
        row_n.sort(key=lambda j: uniq_sq[j][0])
        run = [row_n[0]]
        for j in row_n[1:]:
            if uniq_sq[j][0] - uniq_sq[run[-1]][2] <= 3.5:
                run.append(j)
            else:
                if len(run) >= 3:
                    for k in run:
                        comb[k] = True
                run = [j]
        if len(run) >= 3:
            for k in run:
                comb[k] = True
    cand_sq = [uniq_sq[i] for i in range(n) if not comb[i]]
    if len(cand_sq) < 4:
        return 0

    if gray_page is not None:
        gray = np.asarray(gray_page, dtype=np.uint8)
    else:
        assert pdf_path is not None
        try:
            pil_img = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=300.0, max_side=0)
            try:
                gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
            finally:
                pil_img.close()
        except Exception:
            return 0
    if gray.ndim != 2 or gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0

    gh, gw = gray.shape
    sx, sy = gw / pw, gh / ph

    words_pt: list[tuple[float, float, float, float, str]] = []
    glyph_pts: list[tuple[float, float, str]] = []
    for wd in ir.words:
        wt = wd.text.strip()
        if not wt:
            continue
        wx0, wy0, wx1, wy1 = _rect_pt_from_norm(wd.bbox, pw, ph)
        words_pt.append((wx0, wy0, wx1, wy1, wt))
        if wt in _OMC_CHECK_GLYPHS or wt in ("X", "x"):
            glyph_pts.append((0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1), wt))
    for mk in ir.markers:
        mt = mk.text.strip()
        if mt and (mt in _OMC_CHECK_GLYPHS or mt in ("X", "x")):
            mx0, my0, mx1, my1 = _rect_pt_from_norm(mk.bbox, pw, ph)
            glyph_pts.append((0.5 * (mx0 + mx1), 0.5 * (my0 + my1), mt))

    boxes: list[dict[str, Any]] = []
    for x0, y0, x1, y1 in cand_sq:
        w, h = x1 - x0, y1 - y0
        ox0, ox1 = max(0, int(x0 * sx) - 2), min(gw, int(x1 * sx) + 3)
        oy0, oy1 = max(0, int(y0 * sy) - 2), min(gh, int(y1 * sy) + 3)
        outer = gray[oy0:oy1, ox0:ox1]
        if outer.shape[0] < 8 or outer.shape[1] < 8:
            continue
        top_dark = float((outer[:4, :] < 200).mean())
        bot_dark = float((outer[-4:, :] < 200).mean())
        lft_dark = float((outer[:, :4] < 200).mean())
        rgt_dark = float((outer[:, -4:] < 200).mean())
        if min(top_dark, bot_dark, lft_dark, rgt_dark) < 0.15:
            continue

        ix0, ix1 = max(0, int((x0 + 0.24 * w) * sx)), min(gw, int((x1 - 0.24 * w) * sx))
        iy0, iy1 = max(0, int((y0 + 0.24 * h) * sy)), min(gh, int((y1 - 0.24 * h) * sy))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        inner = gray[iy0:iy1, ix0:ix1]
        if inner.size < 9:
            continue
        ink = float((inner < 185).mean())
        if ink > 0.52:
            continue

        has_glyph = any((x0 - 1.5 <= gx <= x1 + 1.5 and y0 - 1.5 <= gy <= y1 + 1.5) for gx, gy, _ in glyph_pts)
        if has_glyph or (0.06 <= ink <= 0.52):
            state = "checked"
        elif ink <= 0.025:
            state = "unchecked"
        else:
            continue

        yc = 0.5 * (y0 + y1)
        next_sq_x = pw
        for nx0, ny0, _nx1, ny1 in uniq_sq:
            if abs(0.5 * (ny0 + ny1) - yc) <= 8.0 and nx0 > x1 + 1.0:
                next_sq_x = min(next_sq_x, nx0)

        rwords: list[tuple[float, str]] = []
        for wx0, wy0, wx1, wy1, wtxt in words_pt:
            if all(c in _OMC_CHECK_GLYPHS for c in wtxt):
                continue
            if wx0 >= x0 - 1.0 and wx1 <= x1 + 1.0 and wy0 >= y0 - 1.0 and wy1 <= y1 + 1.0:
                continue
            wyc = 0.5 * (wy0 + wy1)
            if abs(wyc - yc) <= max(7.5, 0.75 * h) and (x1 - 2.0) <= wx0 <= min(next_sq_x - 2.0, x1 + 70.0):
                rwords.append((wx0, wtxt))
        rwords.sort()
        label_parts: list[str] = []
        prev_x = x1
        for wx0, wt in rwords[:5]:
            if wx0 - prev_x > 28.0 and label_parts:
                break
            label_parts.append(wt)
            prev_x = wx0 + len(wt) * 5.0
        label = " ".join(label_parts).strip()

        boxes.append(
            {
                "x0_1000": x0 * 1000.0 / pw,
                "y0_1000": y0 * 1000.0 / ph,
                "x1_1000": x1 * 1000.0 / pw,
                "y1_1000": y1 * 1000.0 / ph,
                "state": state,
                "label": label,
            }
        )

    n_lbl = sum(
        1 for b in boxes if len(re.sub(r"[^0-9A-Za-z\u00C0-\u024F\u4E00-\u9FFF]+", "", str(b.get("label") or ""))) >= 2
    )
    if n_lbl < 4 or (n_lbl / max(1, len(boxes))) < 0.70:
        return 0

    y_rows: list[list[dict[str, Any]]] = []
    for bx in sorted(boxes, key=lambda b: (b["y0_1000"], b["x0_1000"])):
        yc = 0.5 * (bx["y0_1000"] + bx["y1_1000"])
        if y_rows and abs(0.5 * (y_rows[-1][0]["y0_1000"] + y_rows[-1][0]["y1_1000"]) - yc) <= 10.0:
            y_rows[-1].append(bx)
        else:
            y_rows.append([bx])

    boxes_added = 0
    for row in y_rows:
        row.sort(key=lambda b: b["x0_1000"])
        if not all(b["label"] for b in row):
            continue

        ry0 = min(b["y0_1000"] for b in row)
        ry1 = max(b["y1_1000"] for b in row)
        ryc = 0.5 * (ry0 + ry1)
        rx0 = min(b["x0_1000"] for b in row)
        rx1 = max(b["x1_1000"] for b in row)

        has_cb_on_yband = False
        for r in regions:
            bb = r.get("bbox")
            if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
                continue
            bx0, by0, bx1, by1 = (float(v) for v in bb)
            if by0 - 8.0 <= ryc <= by1 + 8.0:
                txt = str(r.get("content") or "")
                if bx0 - 15.0 <= rx0 and rx1 <= bx1 + 35.0:
                    if _OMC_CB_ANY_RE.search(txt):
                        has_cb_on_yband = True
                        break
                elif _OMC_CB_ANY_RE.search(txt) and len(_OMC_CB_ANY_RE.findall(txt)) >= len(row):
                    has_cb_on_yband = True
                    break
        if has_cb_on_yband:
            continue

        covered_by_table = False
        for r in regions:
            if str(r.get("category") or "").lower() != "table":
                continue
            bb = r.get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                bx0, by0, bx1, by1 = (float(v) for v in bb)
                if by0 - 6.0 <= ryc <= by1 + 6.0 and bx0 - 15.0 <= rx0 and rx1 <= bx1 + 25.0:
                    covered_by_table = True
                    break
        if covered_by_table:
            continue

        best_reg: dict[str, Any] | None = None
        best_dist = 1e9
        for r in regions:
            cat = str(r.get("category") or "").lower()
            if cat not in _OMC_PROSE_CATS:
                continue
            bb = r.get("bbox")
            if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
                continue
            bx0, by0, bx1, by1 = (float(v) for v in bb)
            if by0 - 10.0 <= ryc <= by1 + 12.0 and bx0 <= rx0 + 15.0:
                dist = abs(ryc - 0.5 * (by0 + by1)) + 0.05 * abs(rx0 - bx1)
                if dist < best_dist:
                    best_dist = dist
                    best_reg = r

        if best_reg is None:
            continue
        cur_txt = str(best_reg.get("content") or "")
        if _OMC_CB_ANY_RE.search(cur_txt):
            continue
        cb_str = " ".join(f"{'[x]' if b['state'] == 'checked' else '[ ]'} {b['label']}" for b in row)
        bare_re = re.compile(r"(?:\s+" + r"\s+".join(re.escape(b["label"]) for b in row) + r")\s*$")
        if bare_re.search(cur_txt):
            best_reg["content"] = bare_re.sub(" " + cb_str, cur_txt)
        else:
            best_reg["content"] = cur_txt.rstrip() + " " + cb_str
        bb = list(best_reg["bbox"])
        bb[2] = max(float(bb[2]), rx1 + 15.0)
        best_reg["bbox"] = bb
        boxes_added += len(row)

    return boxes_added
