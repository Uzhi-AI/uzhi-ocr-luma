"""Pure Apache-2.0 ISO-32000 PDF Page IR extractor built solely on `pypdfium2` (PDFium).

Extracts:
  - High-DPI rendered page and region crops (honoring CropBox and /Rotate natively).
  - Embedded text words/lines with exact normalized [0, 1000) top-down bboxes, font size,
    font name, bold/italic flags, and garbled-stream detection.
  - Vector primitives (`FPDF_PAGEOBJ_PATH`): horizontal/vertical lines, filled/stroked
    rectangles with RGB colors, and multi-segment polylines (transformed via object CTM).
  - Interactive AcroForm widget annotations (`FPDFAnnot_*`): checkboxes, radio buttons,
    text fields, choice fields, and checked/value states.

Zero PyMuPDF (`fitz`) or GPL/AGPL dependencies.
"""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
except Exception:  # pragma: no cover - runtime PDFium dependency
    pdfium = None  # type: ignore[assignment]
    pdfium_c = None  # type: ignore[assignment]

# PDFium C runtime is not thread-safe within a single process; serialize native calls.
_PDFIUM_LOCK = threading.Lock()

# PDFium constants (Apache-2.0 PDFium headers)
_FPDF_PAGEOBJ_PATH = 2
_FPDF_PAGEOBJ_FORM = 5
_FPDF_SEGMENT_LINETO = 0
_FPDF_SEGMENT_BEZIERTO = 1
_FPDF_SEGMENT_MOVETO = 2
_FPDF_ANNOT_WIDGET = 20
_FPDF_FORMFIELD_PUSHBUTTON = 1
_FPDF_FORMFIELD_CHECKBOX = 2
_FPDF_FORMFIELD_RADIOBUTTON = 3
_FPDF_FORMFIELD_COMBOBOX = 4
_FPDF_FORMFIELD_LISTBOX = 5
_FPDF_FORMFIELD_TEXTFIELD = 6


@dataclass(frozen=True)
class PdfWord:
    text: str
    bbox: tuple[float, float, float, float]  # normalized [0, 1000) top-down (x0, y0, x1, y1)
    font_size: float = 0.0
    font_weight: int = 400
    font_name: str = ""
    is_bold: bool = False
    is_italic: bool = False


@dataclass(frozen=True)
class PdfLine:
    text: str
    bbox: tuple[float, float, float, float]  # normalized [0, 1000) top-down
    words: tuple[PdfWord, ...] = ()
    font_size: float = 0.0
    is_bold: bool = False
    is_italic: bool = False


@dataclass(frozen=True)
class PdfSegment:
    x0: float
    y0: float
    x1: float
    y1: float
    thickness: float
    color: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True)
class PdfRect:
    x0: float
    y0: float
    x1: float
    y1: float
    filled: bool = False
    stroked: bool = False
    fill_color: tuple[int, int, int] | None = None
    stroke_color: tuple[int, int, int] | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)


@dataclass(frozen=True)
class PdfPolyline:
    points: tuple[tuple[float, float], ...]
    stroke_color: tuple[int, int, int] | None = None
    fill_color: tuple[int, int, int] | None = None
    filled: bool = False
    stroked: bool = False


@dataclass(frozen=True)
class PdfFormWidget:
    field_type: str  # "checkbox" | "radio" | "text" | "choice" | "other"
    name: str
    value: str
    is_checked: bool
    bbox: tuple[float, float, float, float]  # normalized [0, 1000) top-down


@dataclass
class PdfPageIR:
    width_pt: float
    height_pt: float
    is_digital_pdf: bool
    is_garbled_text: bool = False
    words: list[PdfWord] = field(default_factory=list)
    lines: list[PdfLine] = field(default_factory=list)
    h_lines: list[PdfSegment] = field(default_factory=list)
    v_lines: list[PdfSegment] = field(default_factory=list)
    rects: list[PdfRect] = field(default_factory=list)
    polylines: list[PdfPolyline] = field(default_factory=list)
    widgets: list[PdfFormWidget] = field(default_factory=list)
    median_font_size: float = 0.0


def render_pdf_page_rgb(
    pdf_path: Path,
    page_index: int = 0,
    *,
    dpi: float = 220.0,
    max_side: int = 2200,
) -> Image.Image:
    """Render one PDF page (or load a raster image) to RGB PIL Image via Apache-2.0 `pypdfium2`/PIL."""
    if pdf_path.suffix.lower() != ".pdf":
        with Image.open(pdf_path) as im:
            img = im.convert("RGB")
        if max_side > 0 and max(img.size) > max_side:
            ratio = max_side / max(img.size)
            img = img.resize((max(1, int(round(img.width * ratio))), max(1, int(round(img.height * ratio)))), Image.LANCZOS)
        return img
    with _PDFIUM_LOCK:
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page = doc[page_index]
            w_pt, h_pt = page.get_size()
            scale = dpi / 72.0
            if max_side > 0 and max(w_pt, h_pt) > 0:
                est_max = max(w_pt, h_pt) * scale
                if est_max > max_side:
                    scale = max_side / max(w_pt, h_pt)
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil().convert("RGB")
            bitmap.close()
            page.close()
            return pil_img
        finally:
            doc.close()


def render_pdf_crop_rgb(
    pdf_path: Path,
    bbox_norm: tuple[float, float, float, float],
    page_index: int = 0,
    *,
    dpi: float = 350.0,
    pad_frac: float = 0.025,
    max_side: int = 2200,
) -> Image.Image:
    """Render a normalized [0, 1000) top-down crop of a PDF page at high DPI."""
    x0, y0, x1, y1 = bbox_norm
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    px = max(8.0, bw * pad_frac)
    py = max(8.0, bh * pad_frac)
    cx0 = max(0.0, min(1000.0, x0 - px)) / 1000.0
    cy0 = max(0.0, min(1000.0, y0 - py)) / 1000.0
    cx1 = max(0.0, min(1000.0, x1 + px)) / 1000.0
    cy1 = max(0.0, min(1000.0, y1 + py)) / 1000.0

    if pdf_path.suffix.lower() != ".pdf":
        with Image.open(pdf_path) as im:
            full_img = im.convert("RGB")
    else:
        with _PDFIUM_LOCK:
            doc = pdfium.PdfDocument(str(pdf_path))
            try:
                page = doc[page_index]
                w_pt, h_pt = page.get_size()
                scale = dpi / 72.0
                crop_w_px = max(1.0, (cx1 - cx0) * w_pt * scale)
                crop_h_px = max(1.0, (cy1 - cy0) * h_pt * scale)
                if max_side > 0 and max(crop_w_px, crop_h_px) > max_side:
                    scale *= max_side / max(crop_w_px, crop_h_px)
                # Render full page at chosen scale (fast in PDFium) then crop cleanly
                # Cap total full-page render dimension at 5200px to stay memory-safe
                if max(w_pt, h_pt) * scale > 5200:
                    scale = 5200.0 / max(w_pt, h_pt)
                bitmap = page.render(scale=scale)
                full_img = bitmap.to_pil().convert("RGB")
                bitmap.close()
                page.close()
            finally:
                doc.close()
    fw, fh = full_img.size
    box = (
        max(0, int(round(cx0 * fw))),
        max(0, int(round(cy0 * fh))),
        min(fw, max(1, int(round(cx1 * fw)))),
        min(fh, max(1, int(round(cy1 * fh)))),
    )
    if box[2] <= box[0] + 2 or box[3] <= box[1] + 2:
        return full_img
    return full_img.crop(box)


def _pt_to_norm_page(
    page_raw: Any, x_pt: float, y_pt: float
) -> tuple[float, float]:
    """Convert PDF user-space point to normalized [0, 1000) top-down display coords via PDFium FPDF_PageToDevice.

    Honors CropBox origin, MediaBox, and /Rotate identically to `page.render()`.
    """
    # FPDF_PageToDevice takes int device coords; map onto [0, 10000) then /10 for 0.1-unit precision!
    ix = ctypes.c_int()
    iy = ctypes.c_int()
    pdfium_c.FPDF_PageToDevice(page_raw, 0, 0, 10000, 10000, 0, float(x_pt), float(y_pt), ctypes.byref(ix), ctypes.byref(iy))
    nx = max(0.0, min(1000.0, ix.value / 10.0))
    ny = max(0.0, min(1000.0, iy.value / 10.0))
    return nx, ny


def _box_pt_to_norm_page(
    page_raw: Any, l_pt: float, b_pt: float, r_pt: float, t_pt: float
) -> tuple[float, float, float, float]:
    p1 = _pt_to_norm_page(page_raw, l_pt, b_pt)
    p2 = _pt_to_norm_page(page_raw, r_pt, t_pt)
    x0, x1 = min(p1[0], p2[0]), max(p1[0], p2[0])
    y0, y1 = min(p1[1], p2[1]), max(p1[1], p2[1])
    return (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))


def _page_has_invisible_ocr_layer(page_raw: Any) -> bool:
    """Return True if >= 50% of PDF text objects use ISO-32000 Tr=3 (invisible OCR layer over scan)."""
    n_obj = int(pdfium_c.FPDFPage_CountObjects(page_raw))
    n_txt = 0
    n_invis = 0
    for i in range(min(n_obj, 8000)):
        o = pdfium_c.FPDFPage_GetObject(page_raw, i)
        if not o:
            continue
        if int(pdfium_c.FPDFPageObj_GetType(o)) == 1:  # FPDF_PAGEOBJ_TEXT
            n_txt += 1
            if int(pdfium_c.FPDFTextObj_GetTextRenderMode(o)) == 3:
                n_invis += 1
    return n_txt > 0 and (n_invis / n_txt) >= 0.50


def _is_garbled_text(text: str) -> bool:
    """Detect broken ToUnicode/CID/PUA PDF text layers so we never corrupt clean OCR."""
    s = "".join(ch for ch in text if not ch.isspace())
    if not s:
        return True
    bad = sum(
        1
        for ch in s
        if ch == "\ufffd" or (0xE000 <= ord(ch) <= 0xF8FF) or ord(ch) < 32
    )
    if bad / len(s) > 0.08:
        return True
    # Detect classic Caesar-shifted/CID-garbage streams (excessive symbols/control density)
    alnum = sum(1 for ch in s if ch.isalnum())
    if len(s) >= 40 and (alnum / len(s)) < 0.35:
        return True
    return False


def _get_font_info(textpage_raw: Any, char_idx: int) -> tuple[str, int, float, bool, bool]:
    size = float(pdfium_c.FPDFText_GetFontSize(textpage_raw, char_idx))
    weight = int(pdfium_c.FPDFText_GetFontWeight(textpage_raw, char_idx))
    flags = ctypes.c_int(0)
    nbytes = pdfium_c.FPDFText_GetFontInfo(textpage_raw, char_idx, None, 0, ctypes.byref(flags))
    name = ""
    if nbytes > 1:
        buf = ctypes.create_string_buffer(nbytes)
        pdfium_c.FPDFText_GetFontInfo(textpage_raw, char_idx, buf, nbytes, ctypes.byref(flags))
        name = buf.value.decode("utf-8", errors="ignore")
    lname = name.lower()
    is_bold = (weight >= 600) or ("bold" in lname) or ("black" in lname) or ("heavy" in lname) or bool(flags.value & (1 << 18))
    is_italic = ("italic" in lname) or ("oblique" in lname) or bool(flags.value & (1 << 6))
    return name, weight, size, is_bold, is_italic


def _extract_words_and_lines(
    page: pdfium.PdfPage,
) -> tuple[list[PdfWord], list[PdfLine], bool]:
    """Extract PDFium characters grouped into words and reading lines with font attributes."""
    tp = page.get_textpage()
    try:
        tp_raw = tp.raw
        n_chars = int(pdfium_c.FPDFText_CountChars(tp_raw))
        if n_chars <= 0:
            return [], [], False

        full_text = tp.get_text_bounded() or ""
        garbled = _is_garbled_text(full_text)

        words: list[PdfWord] = []
        cur_chars: list[str] = []
        cur_boxes: list[tuple[float, float, float, float]] = []
        cur_sizes: list[float] = []
        cur_weights: list[int] = []
        cur_bold = 0
        cur_italic = 0
        cur_font = ""

        def flush_word() -> None:
            nonlocal cur_chars, cur_boxes, cur_sizes, cur_weights, cur_bold, cur_italic, cur_font
            if not cur_chars or not cur_boxes:
                cur_chars, cur_boxes, cur_sizes, cur_weights = [], [], [], []
                cur_bold = cur_italic = 0
                cur_font = ""
                return
            wtext = "".join(cur_chars).strip()
            if wtext:
                x0 = min(b[0] for b in cur_boxes)
                y0 = min(b[1] for b in cur_boxes)
                x1 = max(b[2] for b in cur_boxes)
                y1 = max(b[3] for b in cur_boxes)
                msize = float(np.median(cur_sizes)) if cur_sizes else 0.0
                mwt = int(np.median(cur_weights)) if cur_weights else 400
                words.append(
                    PdfWord(
                        text=wtext,
                        bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                        font_size=round(msize, 2),
                        font_weight=mwt,
                        font_name=cur_font,
                        is_bold=(cur_bold * 2 >= len(cur_chars)),
                        is_italic=(cur_italic * 2 >= len(cur_chars)),
                    )
                )
            cur_chars, cur_boxes, cur_sizes, cur_weights = [], [], [], []
            cur_bold = cur_italic = 0
            cur_font = ""

        left = ctypes.c_double()
        right = ctypes.c_double()
        bottom = ctypes.c_double()
        top = ctypes.c_double()
        loose_rect = pdfium_c.FS_RECTF()
        has_loose = hasattr(pdfium_c, "FPDFText_GetLooseCharBox")

        prev_box: tuple[float, float, float, float] | None = None
        for i in range(n_chars):
            uc = int(pdfium_c.FPDFText_GetUnicode(tp_raw, i))
            if uc <= 0 or (0xD800 <= uc <= 0xDFFF):
                flush_word()
                prev_box = None
                continue
            ch = chr(uc)
            if ch.isspace() or uc < 32:
                flush_word()
                prev_box = None
                continue
            # Prefer LooseCharBox (full em-box height matching visual line boxes); fallback to tight CharBox
            if has_loose and pdfium_c.FPDFText_GetLooseCharBox(tp_raw, i, ctypes.byref(loose_rect)):
                nb = _box_pt_to_norm_page(page.raw, loose_rect.left, loose_rect.bottom, loose_rect.right, loose_rect.top)
            else:
                ok = pdfium_c.FPDFText_GetCharBox(
                    tp_raw, i, ctypes.byref(left), ctypes.byref(right), ctypes.byref(bottom), ctypes.byref(top)
                )
                if not ok:
                    continue
                nb = _box_pt_to_norm_page(page.raw, left.value, bottom.value, right.value, top.value)
            # Split word if horizontal gap or line break is significant
            if prev_box is not None:
                prev_h = max(2.0, prev_box[3] - prev_box[1])
                y_diff = abs(((nb[1] + nb[3]) * 0.5) - ((prev_box[1] + prev_box[3]) * 0.5))
                x_gap = nb[0] - prev_box[2]
                if y_diff > prev_h * 0.65 or x_gap > max(3.5, prev_h * 0.35) or x_gap < -prev_h * 1.5:
                    flush_word()
            fname, fwt, fsz, is_b, is_i = _get_font_info(tp_raw, i)
            if not cur_font:
                cur_font = fname
            cur_chars.append(ch)
            cur_boxes.append(nb)
            cur_sizes.append(fsz)
            cur_weights.append(fwt)
            if is_b:
                cur_bold += 1
            if is_i:
                cur_italic += 1
            prev_box = nb
        flush_word()

        # Group words into visual lines by vertical overlap
        lines: list[PdfLine] = []
        if words:
            sorted_w = sorted(words, key=lambda w: (round((w.bbox[1] + w.bbox[3]) * 0.5, 1), w.bbox[0]))
            buckets: list[list[PdfWord]] = []
            for w in sorted_w:
                wy = (w.bbox[1] + w.bbox[3]) * 0.5
                wh = max(2.0, w.bbox[3] - w.bbox[1])
                placed = False
                for b in reversed(buckets[-8:]):
                    by = sum((x.bbox[1] + x.bbox[3]) * 0.5 for x in b) / len(b)
                    bh = max(2.0, max(x.bbox[3] - x.bbox[1] for x in b))
                    if abs(wy - by) <= max(wh, bh) * 0.55:
                        b.append(w)
                        placed = True
                        break
                if not placed:
                    buckets.append([w])
            for b in buckets:
                b.sort(key=lambda w: w.bbox[0])
                lx0 = min(w.bbox[0] for w in b)
                ly0 = min(w.bbox[1] for w in b)
                lx1 = max(w.bbox[2] for w in b)
                ly1 = max(w.bbox[3] for w in b)
                ltext = " ".join(w.text for w in b)
                lsz = float(np.median([w.font_size for w in b if w.font_size > 0])) if any(w.font_size > 0 for w in b) else 0.0
                lb = sum(len(w.text) for w in b if w.is_bold) * 2 >= max(1, sum(len(w.text) for w in b))
                li = sum(len(w.text) for w in b if w.is_italic) * 2 >= max(1, sum(len(w.text) for w in b))
                lines.append(
                    PdfLine(
                        text=ltext,
                        bbox=(round(lx0, 2), round(ly0, 2), round(lx1, 2), round(ly1, 2)),
                        words=tuple(b),
                        font_size=round(lsz, 2),
                        is_bold=lb,
                        is_italic=li,
                    )
                )
            lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
        return words, lines, garbled
    finally:
        tp.close()


def _compose_matrix(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Compose two 2D affine PDF matrices (m1 applied first, then m2)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


def _apply_matrix(
    x: float, y: float, m: tuple[float, float, float, float, float, float]
) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _extract_vector_paths(
    page_raw: Any,
) -> tuple[list[PdfSegment], list[PdfSegment], list[PdfRect], list[PdfPolyline]]:
    """Extract horizontal/vertical rules, rectangles, and polylines via Apache-2.0 PDFium."""
    h_lines: list[PdfSegment] = []
    v_lines: list[PdfSegment] = []
    rects: list[PdfRect] = []
    polylines: list[PdfPolyline] = []

    def process_path_obj(obj: Any, parent_mat: tuple[float, float, float, float, float, float]) -> None:
        mat_s = pdfium_c.FS_MATRIX()
        if pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(mat_s)):
            obj_mat = (mat_s.a, mat_s.b, mat_s.c, mat_s.d, mat_s.e, mat_s.f)
        else:
            obj_mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        ctm = _compose_matrix(obj_mat, parent_mat)

        fill_mode = ctypes.c_int(0)
        stroke_flag = ctypes.c_int(0)
        pdfium_c.FPDFPath_GetDrawMode(obj, ctypes.byref(fill_mode), ctypes.byref(stroke_flag))
        filled = bool(fill_mode.value != 0)
        stroked = bool(stroke_flag.value != 0)
        if not filled and not stroked:
            return

        fr, fg, fb, fa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        sr, sg, sb, sa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        fill_rgb: tuple[int, int, int] | None = None
        stroke_rgb: tuple[int, int, int] | None = None
        if filled and pdfium_c.FPDFPageObj_GetFillColor(obj, ctypes.byref(fr), ctypes.byref(fg), ctypes.byref(fb), ctypes.byref(fa)):
            if fa.value > 10:
                fill_rgb = (int(fr.value), int(fg.value), int(fb.value))
            else:
                filled = False
        if stroked and pdfium_c.FPDFPageObj_GetStrokeColor(obj, ctypes.byref(sr), ctypes.byref(sg), ctypes.byref(sb), ctypes.byref(sa)):
            if sa.value > 10:
                stroke_rgb = (int(sr.value), int(sg.value), int(sb.value))
            else:
                stroked = False
        if not filled and not stroked:
            return

        n_seg = int(pdfium_c.FPDFPath_CountSegments(obj))
        if n_seg <= 0 or n_seg > 4000:
            return

        subpaths: list[list[tuple[float, float]]] = []
        cur: list[tuple[float, float]] = []
        px = ctypes.c_float()
        py = ctypes.c_float()
        for si in range(n_seg):
            seg = pdfium_c.FPDFPath_GetPathSegment(obj, si)
            if not seg:
                continue
            stype = int(pdfium_c.FPDFPathSegment_GetType(seg))
            if not pdfium_c.FPDFPathSegment_GetPoint(seg, ctypes.byref(px), ctypes.byref(py)):
                continue
            tx, ty = _apply_matrix(px.value, py.value, ctm)
            nx, ny = _pt_to_norm_page(page_raw, tx, ty)
            if stype == _FPDF_SEGMENT_MOVETO:
                if cur:
                    subpaths.append(cur)
                cur = [(round(nx, 2), round(ny, 2))]
            else:
                cur.append((round(nx, 2), round(ny, 2)))
        if cur:
            subpaths.append(cur)

        color = stroke_rgb or fill_rgb or (0, 0, 0)
        for raw_sp in subpaths:
            # Collapse consecutive duplicate vertices emitted by PDFium closed paths
            sp: list[tuple[float, float]] = [raw_sp[0]]
            for pt in raw_sp[1:]:
                if abs(pt[0] - sp[-1][0]) > 0.25 or abs(pt[1] - sp[-1][1]) > 0.25:
                    sp.append(pt)
            if len(sp) >= 2 and abs(sp[0][0] - sp[-1][0]) <= 0.25 and abs(sp[0][1] - sp[-1][1]) <= 0.25:
                sp = sp[:-1]
            if len(sp) < 2:
                continue
            xs = [p[0] for p in sp]
            ys = [p[1] for p in sp]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            bw, bh = x1 - x0, y1 - y0
            if bw < 0.2 and bh < 0.2:
                continue
            # Thin horizontal bar or horizontal stroke
            if len(sp) == 2 and bh <= 1.8 and bw >= 4.0:
                ym = round((y0 + y1) * 0.5, 2)
                h_lines.append(PdfSegment(x0=x0, y0=ym, x1=x1, y1=ym, thickness=max(0.5, bh), color=color))
            elif len(sp) == 2 and bw <= 1.8 and bh >= 4.0:
                xm = round((x0 + x1) * 0.5, 2)
                v_lines.append(PdfSegment(x0=xm, y0=y0, x1=xm, y1=y1, thickness=max(0.5, bw), color=color))
            elif 4 <= len(sp) <= 6:
                # Check if axis-aligned rectangle (including thin filled rules)
                is_axis_rect = all(
                    (abs(p[0] - x0) <= 1.8 or abs(p[0] - x1) <= 1.8)
                    and (abs(p[1] - y0) <= 1.8 or abs(p[1] - y1) <= 1.8)
                    for p in sp
                )
                if is_axis_rect:
                    if filled and bh <= 4.0 and bw >= 6.0:
                        ym = round((y0 + y1) * 0.5, 2)
                        h_lines.append(PdfSegment(x0=x0, y0=ym, x1=x1, y1=ym, thickness=bh, color=color))
                    elif filled and bw <= 4.0 and bh >= 6.0:
                        xm = round((x0 + x1) * 0.5, 2)
                        v_lines.append(PdfSegment(x0=xm, y0=y0, x1=xm, y1=y1, thickness=bw, color=color))
                    else:
                        rects.append(
                            PdfRect(
                                x0=x0,
                                y0=y0,
                                x1=x1,
                                y1=y1,
                                filled=filled,
                                stroked=stroked,
                                fill_color=fill_rgb,
                                stroke_color=stroke_rgb,
                            )
                        )
                else:
                    polylines.append(
                        PdfPolyline(
                            points=tuple(sp),
                            stroke_color=stroke_rgb,
                            fill_color=fill_rgb,
                            filled=filled,
                            stroked=stroked,
                        )
                    )
                    # Also extract embedded axis-aligned segments from multi-segment paths (e.g. grouped underlines/strikeouts)
                    for si2 in range(len(sp) - 1):
                        p_a, p_b = sp[si2], sp[si2 + 1]
                        dx2, dy2 = abs(p_b[0] - p_a[0]), abs(p_b[1] - p_a[1])
                        if dy2 <= 1.6 and dx2 >= 4.0:
                            h_lines.append(PdfSegment(x0=min(p_a[0], p_b[0]), y0=round(0.5 * (p_a[1] + p_b[1]), 2), x1=max(p_a[0], p_b[0]), y1=round(0.5 * (p_a[1] + p_b[1]), 2), thickness=max(0.5, dy2), color=color))
                        elif dx2 <= 1.6 and dy2 >= 4.0:
                            v_lines.append(PdfSegment(x0=round(0.5 * (p_a[0] + p_b[0]), 2), y0=min(p_a[1], p_b[1]), x1=round(0.5 * (p_a[0] + p_b[0]), 2), y1=max(p_a[1], p_b[1]), thickness=max(0.5, dx2), color=color))
            else:
                polylines.append(
                    PdfPolyline(
                        points=tuple(sp),
                        stroke_color=stroke_rgb,
                        fill_color=fill_rgb,
                        filled=filled,
                        stroked=stroked,
                    )
                )
                for si2 in range(len(sp) - 1):
                    p_a, p_b = sp[si2], sp[si2 + 1]
                    dx2, dy2 = abs(p_b[0] - p_a[0]), abs(p_b[1] - p_a[1])
                    if dy2 <= 1.6 and dx2 >= 4.0:
                        h_lines.append(PdfSegment(x0=min(p_a[0], p_b[0]), y0=round(0.5 * (p_a[1] + p_b[1]), 2), x1=max(p_a[0], p_b[0]), y1=round(0.5 * (p_a[1] + p_b[1]), 2), thickness=max(0.5, dy2), color=color))
                    elif dx2 <= 1.6 and dy2 >= 4.0:
                        v_lines.append(PdfSegment(x0=round(0.5 * (p_a[0] + p_b[0]), 2), y0=min(p_a[1], p_b[1]), x1=round(0.5 * (p_a[0] + p_b[0]), 2), y1=max(p_a[1], p_b[1]), thickness=max(0.5, dx2), color=color))

    def walk_form(form_obj: Any, parent_mat: tuple[float, float, float, float, float, float], depth: int) -> None:
        if depth > 4:
            return
        mat_s = pdfium_c.FS_MATRIX()
        if pdfium_c.FPDFPageObj_GetMatrix(form_obj, ctypes.byref(mat_s)):
            fmat = (mat_s.a, mat_s.b, mat_s.c, mat_s.d, mat_s.e, mat_s.f)
        else:
            fmat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        ctm = _compose_matrix(fmat, parent_mat)
        cnt = int(pdfium_c.FPDFFormObj_CountObjects(form_obj))
        for i in range(min(cnt, 5000)):
            sub = pdfium_c.FPDFFormObj_GetObject(form_obj, i)
            if not sub:
                continue
            otype = int(pdfium_c.FPDFPageObj_GetType(sub))
            if otype == _FPDF_PAGEOBJ_PATH:
                process_path_obj(sub, ctm)
            elif otype == _FPDF_PAGEOBJ_FORM:
                walk_form(sub, ctm, depth + 1)

    ident = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    n_objs = int(pdfium_c.FPDFPage_CountObjects(page_raw))
    for i in range(min(n_objs, 12000)):
        obj = pdfium_c.FPDFPage_GetObject(page_raw, i)
        if not obj:
            continue
        otype = int(pdfium_c.FPDFPageObj_GetType(obj))
        if otype == _FPDF_PAGEOBJ_PATH:
            process_path_obj(obj, ident)
        elif otype == _FPDF_PAGEOBJ_FORM:
            walk_form(obj, ident, 1)

    return h_lines, v_lines, rects, polylines


def _read_utf16le_annot(fn: Any, *args: Any) -> str:
    nbytes = int(fn(*args, None, 0))
    if nbytes <= 2:
        return ""
    buf = ctypes.create_string_buffer(nbytes)
    fn(*args, ctypes.cast(buf, ctypes.POINTER(ctypes.c_ushort)), nbytes)
    return buf.raw.decode("utf-16-le", errors="ignore").rstrip("\x00").strip()


def _extract_form_widgets(
    doc: pdfium.PdfDocument, page: pdfium.PdfPage
) -> list[PdfFormWidget]:
    """Extract ISO-32000 interactive AcroForm widgets via Apache-2.0 PDFium Form API."""
    widgets: list[PdfFormWidget] = []
    n_annot = int(pdfium_c.FPDFPage_GetAnnotCount(page.raw))
    if n_annot <= 0:
        return widgets

    doc.init_forms()
    form_env = getattr(doc, "formenv", None)
    fhandle = form_env.raw if form_env is not None else None
    if fhandle is None:
        return widgets

    rect = pdfium_c.FS_RECTF()
    for i in range(n_annot):
        annot = pdfium_c.FPDFPage_GetAnnot(page.raw, i)
        if not annot:
            continue
        try:
            if int(pdfium_c.FPDFAnnot_GetSubtype(annot)) != _FPDF_ANNOT_WIDGET:
                continue
            if not pdfium_c.FPDFAnnot_GetRect(annot, ctypes.byref(rect)):
                continue
            nb = _box_pt_to_norm_page(page.raw, rect.left, rect.bottom, rect.right, rect.top)
            ftype_id = int(pdfium_c.FPDFAnnot_GetFormFieldType(fhandle, annot))
            if ftype_id == _FPDF_FORMFIELD_CHECKBOX:
                ftype = "checkbox"
            elif ftype_id == _FPDF_FORMFIELD_RADIOBUTTON:
                ftype = "radio"
            elif ftype_id == _FPDF_FORMFIELD_TEXTFIELD:
                ftype = "text"
            elif ftype_id in (_FPDF_FORMFIELD_COMBOBOX, _FPDF_FORMFIELD_LISTBOX):
                ftype = "choice"
            elif ftype_id == _FPDF_FORMFIELD_PUSHBUTTON:
                continue
            else:
                ftype = "other"
            name = _read_utf16le_annot(pdfium_c.FPDFAnnot_GetFormFieldName, fhandle, annot)
            val = _read_utf16le_annot(pdfium_c.FPDFAnnot_GetFormFieldValue, fhandle, annot)
            checked = bool(pdfium_c.FPDFAnnot_IsChecked(fhandle, annot)) if ftype in ("checkbox", "radio") else False
            widgets.append(
                PdfFormWidget(
                    field_type=ftype,
                    name=name,
                    value=val,
                    is_checked=checked,
                    bbox=nb,
                )
            )
        finally:
            pdfium_c.FPDFPage_CloseAnnot(annot)
    return widgets


def extract_pdf_page_ir(
    pdf_path: Path,
    page_index: int = 0,
    *,
    extract_paths: bool = True,
    extract_widgets: bool = True,
) -> PdfPageIR:
    """Extract full Apache-2.0 ISO-32000 physical IR for one PDF page (no-op on raster images)."""
    if pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
        return PdfPageIR(width_pt=0.0, height_pt=0.0, is_digital_pdf=False)
    with _PDFIUM_LOCK:
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page = doc[page_index]
            try:
                w_pt, h_pt = page.get_size()
                invisible_ocr = _page_has_invisible_ocr_layer(page.raw)
                words, lines, garbled = _extract_words_and_lines(page)
                non_ws_chars = sum(len(w.text) for w in words)
                is_digital = (non_ws_chars >= 16) and (not garbled) and (not invisible_ocr)

                h_lines: list[PdfSegment] = []
                v_lines: list[PdfSegment] = []
                rects: list[PdfRect] = []
                polylines: list[PdfPolyline] = []
                if extract_paths:
                    h_lines, v_lines, rects, polylines = _extract_vector_paths(page.raw)

                widgets: list[PdfFormWidget] = []
                if extract_widgets:
                    widgets = _extract_form_widgets(doc, page)

                sizes = [w.font_size for w in words if w.font_size > 1.0]
                med_sz = round(float(np.median(sizes)), 2) if sizes else 0.0
                return PdfPageIR(
                    width_pt=float(w_pt),
                    height_pt=float(h_pt),
                    is_digital_pdf=is_digital,
                    is_garbled_text=garbled,
                    words=words,
                    lines=lines,
                    h_lines=h_lines,
                    v_lines=v_lines,
                    rects=rects,
                    polylines=polylines,
                    widgets=widgets,
                    median_font_size=med_sz,
                )
            finally:
                page.close()
        finally:
            doc.close()
