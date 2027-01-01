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
import math
import re as _re
import threading
from collections import Counter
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
_FPDF_PAGEOBJ_TEXT = 1
_FPDF_PAGEOBJ_PATH = 2
_FPDF_PAGEOBJ_IMAGE = 3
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

_BULLET_MARKER_CHARS = frozenset("•▪■□●○◦◆◇►▸‣⁃–—-*·✓✔☑☐➢➤➔→")


@dataclass(frozen=True)
class PdfChar:
    ch: str
    bbox: tuple[float, float, float, float]  # tight ink normalized [0, 1000) top-down
    baseline_y: float = 0.0
    font_size_norm: float = 0.0
    font_size: float = 0.0
    font_name: str = ""
    is_bold: bool = False
    is_italic: bool = False
    is_horiz: bool = True
    is_light: bool = False


@dataclass(frozen=True)
class PdfMarker:
    text: str
    bbox: tuple[float, float, float, float]  # normalized [0, 1000) top-down


@dataclass(frozen=True)
class PdfImageBox:
    bbox: tuple[float, float, float, float]  # normalized [0, 1000) top-down


@dataclass(frozen=True)
class PdfWord:
    text: str
    bbox: tuple[float, float, float, float]  # normalized [0, 1000) top-down (x0, y0, x1, y1)
    font_size: float = 0.0
    font_weight: int = 400
    font_name: str = ""
    is_bold: bool = False
    is_italic: bool = False
    baseline_y: float = 0.0
    font_size_norm: float = 0.0
    is_horiz: bool = True
    is_light: bool = False
    ink_bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class PdfLine:
    text: str
    bbox: tuple[float, float, float, float]  # normalized [0, 1000) top-down
    words: tuple[PdfWord, ...] = ()
    font_size: float = 0.0
    is_bold: bool = False
    is_italic: bool = False
    chars: tuple[PdfChar, ...] = ()


@dataclass(frozen=True)
class PdfSegment:
    x0: float
    y0: float
    x1: float
    y1: float
    thickness: float
    color: tuple[int, int, int] = (0, 0, 0)
    seqno: int = 0
    is_dashed: bool = False
    is_white: bool = False
    is_filled_rect: bool = False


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
    seqno: int = 0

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
    is_dashed: bool = False
    stroke_width_pt: float = 1.0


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
    markers: list[PdfMarker] = field(default_factory=list)
    images: list[PdfImageBox] = field(default_factory=list)
    white_masks: list[tuple[int, float, float, float, float]] = field(default_factory=list)
    tounicode_clean: bool = True
    auto_derotate_cw: int = 0
    has_stroke_bold: bool = False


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


def _inspect_page_text_render_modes(page_raw: Any) -> tuple[bool, bool]:
    """Inspect ISO-32000 text rendering modes: (has_invisible_ocr_tr3, has_stroke_bold_tr2)."""
    n_obj = int(pdfium_c.FPDFPage_CountObjects(page_raw))
    n_txt = 0
    n_invis = 0
    n_stroke_bold = 0
    for i in range(min(n_obj, 8000)):
        o = pdfium_c.FPDFPage_GetObject(page_raw, i)
        if not o:
            continue
        if int(pdfium_c.FPDFPageObj_GetType(o)) == 1:  # FPDF_PAGEOBJ_TEXT
            n_txt += 1
            tr = int(pdfium_c.FPDFTextObj_GetTextRenderMode(o))
            if tr == 3:
                n_invis += 1
            elif tr == 2:
                n_stroke_bold += 1
    return (n_txt > 0 and (n_invis / n_txt) >= 0.50), (n_stroke_bold > 0)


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
    # Detect classic Caesar-shifted/CID-garbage streams (excessive symbols/control density),
    # ignoring legitimate form fill-in blanks (`_____`) and TOC dot/dash leaders (`.....`, `-----`).
    s_eff = _re.sub(r"([_.\-\u2013\u2014\u00b7\u2026])\1{2,}", "", s)
    alnum = sum(1 for ch in s_eff if ch.isalnum())
    if len(s_eff) >= 40 and (alnum / len(s_eff)) < 0.35:
        return True
    return False


_ITAL_FONT_NAME_RE = _re.compile(
    r"(?:italic|oblique|slant|ital\b|[-_]it\b|[-_]it(?=[0-9]|mt$|ps$|std$|pro$)|[-_]obl(?:ique)?\b|\.(?:i|bi)$|boldit|cmti)"
)
_BOLD_FONT_NAME_RE = _re.compile(
    r"(?:bold|black|heavy|semibold|demibold|[-_]bd\b|\.(?:b|bi)$)"
)
_MOJI_INTRA_RE = _re.compile(r'[A-Za-z\u00c0-\u024f][!%"#$][A-Za-z\u00c0-\u024f]')
_OVERSTRIKE_DIAC_RE = _re.compile(r"[A-Za-z][\u00af\u00b4\u00a8\u02c6\u02dc\u02c7\u02d8\u02d9\u02da\u02db\u02dd][A-Za-z]")


def _is_tounicode_clean(text: str) -> bool:
    """ISO-32000 /ToUnicode integrity check preventing legacy Type1 mojibake from corrupting VLM text."""
    s = " ".join(text.split())
    if len(s) < 20:
        return True
    bad = sum(1 for ch in s if ch == "\ufffd" or (0xE000 <= ord(ch) <= 0xF8FF))
    if bad / len(s) >= 0.015:
        return False
    if len(_OVERSTRIKE_DIAC_RE.findall(s)) >= 3:
        return False
    if len(_MOJI_INTRA_RE.findall(s)) >= 3:
        return False
    return True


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
    is_bold = (
        (weight >= 600)
        or bool(_BOLD_FONT_NAME_RE.search(lname))
        or bool(flags.value & (1 << 18))
    )
    is_italic = bool(_ITAL_FONT_NAME_RE.search(lname)) or bool(flags.value & (1 << 6))
    return name, weight, size, is_bold, is_italic


def _clamp_visual_ink_y(
    y0: float,
    y1: float,
    baseline_y: float,
    fs_norm: float,
    *,
    ascent_ratio: float = 0.94,
    descent_ratio: float = 0.28,
) -> tuple[float, float]:
    """Clamp bloated font `/FontBBox` vertical extents to baseline-anchored typographic ink bounds."""
    if fs_norm <= 0.5 or baseline_y <= 0.0:
        return y0, y1
    iy0 = max(y0, baseline_y - ascent_ratio * fs_norm)
    iy1 = min(y1, baseline_y + descent_ratio * fs_norm)
    if iy1 <= iy0 + 0.2:
        return y0, y1
    return round(iy0, 2), round(iy1, 2)


def _extract_words_and_lines(
    page: pdfium.PdfPage,
) -> tuple[list[PdfWord], list[PdfLine], list[PdfMarker], bool, bool]:
    """Extract PDFium characters grouped into words, bullet markers, and reading lines with baseline metrics."""
    tp = page.get_textpage()
    try:
        tp_raw = tp.raw
        n_chars = int(pdfium_c.FPDFText_CountChars(tp_raw))
        if n_chars <= 0:
            return [], [], [], False, True

        full_text = tp.get_text_bounded() or ""
        garbled = _is_garbled_text(full_text)
        tu_clean = _is_tounicode_clean(full_text)

        w_pt, h_pt = page.get_size()
        disp_h_pt = max(1.0, float(h_pt))

        words: list[PdfWord] = []
        word_chars: list[list[PdfChar]] = []
        markers: list[PdfMarker] = []
        all_chars: list[PdfChar] = []

        cur_chars: list[str] = []
        cur_pdf_chars: list[PdfChar] = []
        cur_boxes: list[tuple[float, float, float, float]] = []
        cur_ink_boxes: list[tuple[float, float, float, float]] = []
        cur_sizes: list[float] = []
        cur_fs_norms: list[float] = []
        cur_baselines: list[float] = []
        cur_weights: list[int] = []
        cur_bold = 0
        cur_italic = 0
        cur_horiz = 0
        cur_light = 0
        cur_font = ""

        def flush_word() -> None:
            nonlocal cur_chars, cur_pdf_chars, cur_boxes, cur_ink_boxes, cur_sizes, cur_fs_norms, cur_baselines
            nonlocal cur_weights, cur_bold, cur_italic, cur_horiz, cur_light, cur_font
            if not cur_chars or not cur_boxes:
                cur_chars, cur_pdf_chars, cur_boxes, cur_ink_boxes, cur_sizes, cur_fs_norms, cur_baselines, cur_weights = [], [], [], [], [], [], [], []
                cur_bold = cur_italic = cur_horiz = cur_light = 0
                cur_font = ""
                return
            wtext = "".join(cur_chars).strip()
            if wtext:
                x0 = min(b[0] for b in cur_boxes)
                y0 = min(b[1] for b in cur_boxes)
                x1 = max(b[2] for b in cur_boxes)
                y1 = max(b[3] for b in cur_boxes)
                ix0 = min(b[0] for b in cur_ink_boxes)
                iy0 = min(b[1] for b in cur_ink_boxes)
                ix1 = max(b[2] for b in cur_ink_boxes)
                iy1 = max(b[3] for b in cur_ink_boxes)
                msize = float(np.median(cur_sizes)) if cur_sizes else 0.0
                mfsn = float(np.median(cur_fs_norms)) if cur_fs_norms else 0.0
                mbase = float(np.median(cur_baselines)) if cur_baselines else 0.0
                mwt = int(np.median(cur_weights)) if cur_weights else 400
                n_c = len(cur_chars)
                ink_b = (round(ix0, 2), round(iy0, 2), round(ix1, 2), round(iy1, 2))
                words.append(
                    PdfWord(
                        text=wtext,
                        bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                        font_size=round(msize, 2),
                        font_weight=mwt,
                        font_name=cur_font,
                        is_bold=(cur_bold * 2 >= n_c),
                        is_italic=(cur_italic * 2 >= n_c),
                        baseline_y=round(mbase, 2),
                        font_size_norm=round(mfsn, 2),
                        is_horiz=(cur_horiz * 2 >= n_c),
                        is_light=(cur_light * 2 >= n_c),
                        ink_bbox=ink_b,
                    )
                )
                word_chars.append(list(cur_pdf_chars))
                if not any(ch.isalnum() for ch in wtext) and (
                    any(ch in _BULLET_MARKER_CHARS for ch in wtext) or len(wtext) <= 3
                ):
                    markers.append(PdfMarker(text=wtext, bbox=ink_b))
            cur_chars, cur_pdf_chars, cur_boxes, cur_ink_boxes, cur_sizes, cur_fs_norms, cur_baselines, cur_weights = [], [], [], [], [], [], [], []
            cur_bold = cur_italic = cur_horiz = cur_light = 0
            cur_font = ""

        left = ctypes.c_double()
        right = ctypes.c_double()
        bottom = ctypes.c_double()
        top = ctypes.c_double()
        ox = ctypes.c_double()
        oy = ctypes.c_double()
        char_mat = pdfium_c.FS_MATRIX()
        loose_rect = pdfium_c.FS_RECTF()
        has_loose = hasattr(pdfium_c, "FPDFText_GetLooseCharBox")
        has_origin = hasattr(pdfium_c, "FPDFText_GetCharOrigin")
        has_angle = hasattr(pdfium_c, "FPDFText_GetCharAngle")
        has_matrix = hasattr(pdfium_c, "FPDFText_GetMatrix")
        has_fill_col = hasattr(pdfium_c, "FPDFText_GetFillColor")
        cr, cg, cb_c, ca = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()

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
            # Extract tight CharBox AND LooseCharBox (em-box matching PDFium/ISO-32000 glyph metrics)
            has_tight = bool(
                pdfium_c.FPDFText_GetCharBox(
                    tp_raw, i, ctypes.byref(left), ctypes.byref(right), ctypes.byref(bottom), ctypes.byref(top)
                )
            )
            if has_loose and pdfium_c.FPDFText_GetLooseCharBox(tp_raw, i, ctypes.byref(loose_rect)):
                em_box = _box_pt_to_norm_page(page.raw, loose_rect.left, loose_rect.bottom, loose_rect.right, loose_rect.top)
            elif has_tight:
                em_box = _box_pt_to_norm_page(page.raw, left.value, bottom.value, right.value, top.value)
            else:
                continue
            tight_box = (
                _box_pt_to_norm_page(page.raw, left.value, bottom.value, right.value, top.value)
                if has_tight
                else em_box
            )

            fname, fwt, fsz_raw, is_b, is_i = _get_font_info(tp_raw, i)
            # Apply text-rendering matrix scale (ISO-32000 `1 Tf` + `[S 0 0 S x y] Tm` PDFs!)
            fsz = fsz_raw
            if has_matrix and pdfium_c.FPDFText_GetMatrix(tp_raw, i, ctypes.byref(char_mat)):
                mat_scale_y = (char_mat.c ** 2 + char_mat.d ** 2) ** 0.5
                mat_scale_x = (char_mat.a ** 2 + char_mat.b ** 2) ** 0.5
                mat_scale = mat_scale_y if mat_scale_y > 1e-4 else mat_scale_x
                if mat_scale > 1e-4:
                    # PDFium GetFontSize may already include matrix scale OR return raw Tf=1.0;
                    # verify against rendered em_box height so we never double-scale!
                    em_h_pt = max(0.0, (em_box[3] - em_box[1]) * disp_h_pt / 1000.0)
                    cand_scaled = fsz_raw * mat_scale
                    if em_h_pt > 1.5 and abs(cand_scaled - em_h_pt) < abs(fsz_raw - em_h_pt):
                        fsz = cand_scaled
                # ISO-32000 synthetic oblique/italic text matrix shear (c / d >= 0.14 on upright horizontal text)
                if (
                    (not is_i)
                    and char_mat.d > 0.1
                    and abs(char_mat.a) > 0.1
                    and abs(char_mat.b) < 0.05 * abs(char_mat.a)
                    and (char_mat.c / char_mat.d) >= 0.14
                ):
                    is_i = True

            is_h = True
            if has_angle:
                ang = abs(float(pdfium_c.FPDFText_GetCharAngle(tp_raw, i)))
                is_h = (ang <= 0.12) or (abs(ang - 6.283185) <= 0.12)

            em_h_norm = max(1.0, em_box[3] - em_box[1])
            base_y = 0.0
            fs_norm = round(fsz * 1000.0 / disp_h_pt, 2) if fsz > 0.0 else em_h_norm
            if has_origin and pdfium_c.FPDFText_GetCharOrigin(tp_raw, i, ctypes.byref(ox), ctypes.byref(oy)):
                _, base_y = _pt_to_norm_page(page.raw, ox.value, oy.value)
                if fsz > 0.5 and is_h:
                    _, by_up = _pt_to_norm_page(page.raw, ox.value, oy.value + fsz)
                    fs_d = abs(base_y - by_up)
                    if fs_d > 0.5:
                        fs_norm = round(fs_d, 2)
            else:
                base_y = round(em_box[3] - 0.2 * fs_norm, 2)

            # Final sanity guard: rendered typographic font size cannot be smaller than its own tight glyph height;
            # never let a bloated /FontBBox (em_h_norm > 2.6 * tight_h_norm) inflate a valid Tf*Tm font size!
            tight_h_norm = max(0.5, tight_box[3] - tight_box[1])
            em_bloated = (em_h_norm > 2.6 * tight_h_norm) and (fs_norm >= tight_h_norm * 0.90)
            if (not em_bloated) and fs_norm < max(tight_h_norm * 0.90, em_h_norm * 0.42):
                fs_norm = round(em_h_norm * 0.85, 2)
                fsz = round(fs_norm * disp_h_pt / 1000.0, 2)
            elif fs_norm < tight_h_norm * 0.90:
                fs_norm = round(tight_h_norm * 1.25, 2)
                fsz = round(fs_norm * disp_h_pt / 1000.0, 2)

            # Clamp bloated `/FontBBox` em-box vertically to baseline-anchored typographic ink bounds
            # (never shrinks lowercase letters below em-box ascent/descent envelope)
            if is_h:
                iy0, iy1 = _clamp_visual_ink_y(em_box[1], em_box[3], base_y, fs_norm)
                ink_box = (em_box[0], iy0, em_box[2], iy1)
            else:
                ink_box = em_box

            is_light = False
            if has_fill_col and pdfium_c.FPDFText_GetFillColor(
                tp_raw, i, ctypes.byref(cr), ctypes.byref(cg), ctypes.byref(cb_c), ctypes.byref(ca)
            ):
                lum = 0.299 * cr.value + 0.587 * cg.value + 0.114 * cb_c.value
                if lum >= 165.0:
                    is_light = True

            pchar = PdfChar(
                ch=ch,
                bbox=ink_box,
                baseline_y=round(base_y, 2),
                font_size_norm=fs_norm,
                font_size=round(fsz, 2),
                font_name=fname,
                is_bold=is_b,
                is_italic=is_i,
                is_horiz=is_h,
                is_light=is_light,
            )
            all_chars.append(pchar)

            # Split word if horizontal gap or line break is significant
            if prev_box is not None:
                prev_h = max(2.0, prev_box[3] - prev_box[1])
                y_diff = abs(((em_box[1] + em_box[3]) * 0.5) - ((prev_box[1] + prev_box[3]) * 0.5))
                x_gap = em_box[0] - prev_box[2]
                if y_diff > prev_h * 0.65 or x_gap > max(3.5, prev_h * 0.35) or x_gap < -prev_h * 1.5:
                    flush_word()
            if not cur_font:
                cur_font = fname
            cur_chars.append(ch)
            cur_pdf_chars.append(pchar)
            cur_boxes.append(em_box)
            cur_ink_boxes.append(ink_box)
            cur_sizes.append(fsz)
            cur_fs_norms.append(fs_norm)
            cur_baselines.append(base_y)
            cur_weights.append(fwt)
            if is_b:
                cur_bold += 1
            if is_i:
                cur_italic += 1
            if is_h:
                cur_horiz += 1
            if is_light:
                cur_light += 1
            prev_box = em_box
        flush_word()

        # Group words into visual lines using non-avalanche median height & exact per-word char ownership
        lines: list[PdfLine] = []
        if words:
            def _wb(w_obj: PdfWord) -> tuple[float, float, float, float]:
                return w_obj.ink_bbox if w_obj.ink_bbox is not None else w_obj.bbox

            indexed_w = sorted(
                enumerate(words),
                key=lambda iw: (round((_wb(iw[1])[1] + _wb(iw[1])[3]) * 0.5, 1), _wb(iw[1])[0]),
            )
            # Each bucket stores list of word indices grouped by clamped visual ink vertical band
            buckets: list[list[int]] = []
            for wi, w in indexed_w:
                wbb = _wb(w)
                wy = (wbb[1] + wbb[3]) * 0.5
                wh = max(2.0, wbb[3] - wbb[1])
                placed = False
                best_b: list[int] | None = None
                best_dy = 1e9
                for b in reversed(buckets[-12:]):
                    b_ys = sorted((_wb(words[k])[1] + _wb(words[k])[3]) * 0.5 for k in b)
                    b_hs = sorted(max(2.0, _wb(words[k])[3] - _wb(words[k])[1]) for k in b)
                    by_med = b_ys[len(b_ys) // 2]
                    bh_med = b_hs[len(b_hs) // 2]
                    h_min = min(wh, bh_med)
                    h_max = max(wh, bh_med)
                    # Prevent giant decorative glyphs from swallowing nearby body lines
                    if h_max > 2.2 * h_min:
                        continue
                    dy = abs(wy - by_med)
                    if dy <= h_max * 0.52 and dy < best_dy:
                        # Require vertical overlap with bucket median band (blocks stacked-line chaining)
                        by0_m = by_med - 0.5 * bh_med
                        by1_m = by_med + 0.5 * bh_med
                        ov = min(wbb[3], by1_m) - max(wbb[1], by0_m)
                        if ov >= 0.20 * h_min:
                            best_dy = dy
                            best_b = b
                if best_b is not None:
                    best_b.append(wi)
                    placed = True
                if not placed:
                    buckets.append([wi])

            for b_idxs in buckets:
                b_idxs.sort(key=lambda k: words[k].bbox[0])
                b = [words[k] for k in b_idxs]
                lx0 = min(_wb(w)[0] for w in b)
                ly0 = min(_wb(w)[1] for w in b)
                lx1 = max(_wb(w)[2] for w in b)
                ly1 = max(_wb(w)[3] for w in b)
                ltext = " ".join(w.text for w in b)
                lsz = (
                    float(np.median([w.font_size for w in b if w.font_size > 0]))
                    if any(w.font_size > 0 for w in b)
                    else 0.0
                )
                lb = sum(len(w.text) for w in b if w.is_bold) * 2 >= max(1, sum(len(w.text) for w in b))
                li = sum(len(w.text) for w in b if w.is_italic) * 2 >= max(1, sum(len(w.text) for w in b))
                # Build exact non-overlapping character stream directly from word-owned PdfChars
                lchars: list[PdfChar] = []
                for idx_b, wi in enumerate(b_idxs):
                    wcs = word_chars[wi]
                    if not wcs:
                        continue
                    if idx_b > 0 and lchars:
                        prev_c = lchars[-1]
                        first_c = wcs[0]
                        lchars.append(
                            PdfChar(
                                ch=" ",
                                bbox=(prev_c.bbox[2], prev_c.bbox[1], max(prev_c.bbox[2], first_c.bbox[0]), prev_c.bbox[3]),
                                baseline_y=prev_c.baseline_y,
                                font_size_norm=prev_c.font_size_norm,
                                font_size=prev_c.font_size,
                                is_horiz=prev_c.is_horiz,
                            )
                        )
                    lchars.extend(wcs)
                lines.append(
                    PdfLine(
                        text=ltext,
                        bbox=(round(lx0, 2), round(ly0, 2), round(lx1, 2), round(ly1, 2)),
                        words=tuple(b),
                        font_size=round(lsz, 2),
                        is_bold=lb,
                        is_italic=li,
                        chars=tuple(lchars),
                    )
                )
            lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
        return words, lines, markers, garbled, tu_clean
    finally:
        tp.close()


def split_pdf_line_by_column_gaps(
    line: PdfLine,
    *,
    min_gap_norm: float = 16.0,
    gap_fs_mult: float = 2.2,
) -> list[PdfLine]:
    """Split a multi-column `PdfLine` into single-column segments at wide horizontal column gutters."""
    words = line.words
    if len(words) < 2:
        return [line]
    splits: list[int] = [0]
    for i in range(1, len(words)):
        prev_w = words[i - 1]
        cur_w = words[i]
        gap = cur_w.bbox[0] - prev_w.bbox[2]
        pfs = prev_w.font_size_norm or 0.0
        cfs = cur_w.font_size_norm or 0.0
        min_fs = max(6.0, min(pfs, cfs) if (pfs > 0 and cfs > 0) else max(pfs, cfs))
        sz_jump = (
            prev_w.font_size > 1.0
            and cur_w.font_size > 1.0
            and max(prev_w.font_size, cur_w.font_size) / min(prev_w.font_size, cur_w.font_size) >= 1.45
        )
        # Keep right-aligned same-size trailing TOC page number attached to its entry when followed by end-of-line or column break
        is_right_aligned_toc_num = (
            (not sz_jump)
            and cur_w.text.isdigit()
            and 1 <= len(cur_w.text) <= 4
            and cur_w.is_bold
            and (not prev_w.is_bold)
            and gap <= 68.0
            and (
                i + 1 == len(words)
                or (words[i + 1].bbox[0] - cur_w.bbox[2]) > max(min_gap_norm, gap_fs_mult * min_fs)
                or (
                    words[i + 1].font_size > 1.0
                    and cur_w.font_size > 1.0
                    and max(words[i + 1].font_size, cur_w.font_size) / min(words[i + 1].font_size, cur_w.font_size) >= 1.45
                )
            )
        )
        if (not is_right_aligned_toc_num) and (gap > max(min_gap_norm, gap_fs_mult * min_fs) or (sz_jump and gap > 10.0)):
            splits.append(i)
    if len(splits) == 1:
        return [line]
    splits.append(len(words))

    lchars = line.chars
    out: list[PdfLine] = []
    for seg_i in range(len(splits) - 1):
        sub_w = words[splits[seg_i] : splits[seg_i + 1]]
        if not sub_w:
            continue
        sx0 = min(w.bbox[0] for w in sub_w)
        sy0 = min(w.bbox[1] for w in sub_w)
        sx1 = max(w.bbox[2] for w in sub_w)
        sy1 = max(w.bbox[3] for w in sub_w)
        stext = " ".join(w.text for w in sub_w)
        ssz_vals = [w.font_size for w in sub_w if w.font_size > 0]
        ssz = float(np.median(ssz_vals)) if ssz_vals else line.font_size
        tot_len = max(1, sum(len(w.text) for w in sub_w))
        sb = sum(len(w.text) for w in sub_w if w.is_bold) * 2 >= tot_len
        si = sum(len(w.text) for w in sub_w if w.is_italic) * 2 >= tot_len
        sub_c: list[PdfChar] = []
        if lchars:
            for c in lchars:
                if c.ch.isspace():
                    if sub_c and not sub_c[-1].ch.isspace() and (sx0 - 1.0) <= c.bbox[0] and c.bbox[2] <= (sx1 + 1.0):
                        sub_c.append(c)
                else:
                    cx = 0.5 * (c.bbox[0] + c.bbox[2])
                    if (sx0 - 2.0) <= cx <= (sx1 + 2.0):
                        sub_c.append(c)
            while sub_c and sub_c[-1].ch.isspace():
                sub_c.pop()
        out.append(
            PdfLine(
                text=stext,
                bbox=(round(sx0, 2), round(sy0, 2), round(sx1, 2), round(sy1, 2)),
                words=tuple(sub_w),
                font_size=round(ssz, 2),
                is_bold=sb,
                is_italic=si,
                chars=tuple(sub_c),
            )
        )
    return out if out else [line]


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
) -> tuple[
    list[PdfSegment],
    list[PdfSegment],
    list[PdfRect],
    list[PdfPolyline],
    list[PdfImageBox],
    list[tuple[int, float, float, float, float]],
]:
    """Extract horizontal/vertical rules, rectangles, polylines, images, and white masks via Apache-2.0 PDFium."""
    h_lines: list[PdfSegment] = []
    v_lines: list[PdfSegment] = []
    rects: list[PdfRect] = []
    polylines: list[PdfPolyline] = []
    images: list[PdfImageBox] = []
    white_masks: list[tuple[int, float, float, float, float]] = []
    seq_counter = 0

    has_stroke_w = hasattr(pdfium_c, "FPDFPageObj_GetStrokeWidth")
    has_dash_c = hasattr(pdfium_c, "FPDFPageObj_GetDashCount")
    has_bounds = hasattr(pdfium_c, "FPDFPageObj_GetBounds")
    has_trans = hasattr(pdfium_c, "FPDFPageObj_HasTransparency")

    def process_image_obj(obj: Any) -> None:
        if not has_bounds:
            return
        l_f, b_f, r_f, t_f = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
        if pdfium_c.FPDFPageObj_GetBounds(obj, ctypes.byref(l_f), ctypes.byref(b_f), ctypes.byref(r_f), ctypes.byref(t_f)):
            nb = _box_pt_to_norm_page(page_raw, l_f.value, b_f.value, r_f.value, t_f.value)
            if (nb[2] - nb[0]) >= 6.0 and (nb[3] - nb[1]) >= 6.0:
                images.append(PdfImageBox(bbox=nb))

    def process_path_obj(obj: Any, parent_mat: tuple[float, float, float, float, float, float]) -> None:
        nonlocal seq_counter
        seq_counter += 1
        seqno = seq_counter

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
        fill_alpha = 255
        if filled and pdfium_c.FPDFPageObj_GetFillColor(obj, ctypes.byref(fr), ctypes.byref(fg), ctypes.byref(fb), ctypes.byref(fa)):
            fill_alpha = int(fa.value)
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

        stroke_w_pt = 1.0
        if stroked and has_stroke_w:
            sw_c = ctypes.c_float(1.0)
            if pdfium_c.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(sw_c)) and sw_c.value > 0.0:
                # Scale stroke width by CTM scale factor
                ctm_scale = max(0.01, (ctm[0] ** 2 + ctm[1] ** 2) ** 0.5)
                stroke_w_pt = float(sw_c.value) * ctm_scale
        is_dashed = False
        if stroked and has_dash_c:
            dc = int(pdfium_c.FPDFPageObj_GetDashCount(obj))
            if dc > 0:
                is_dashed = True

        n_seg = int(pdfium_c.FPDFPath_CountSegments(obj))
        if n_seg <= 0 or n_seg > 4000:
            return

        subpaths: list[list[tuple[float, float]]] = []
        has_bezier_sp: list[bool] = []
        cur: list[tuple[float, float]] = []
        cur_bez = False
        bez_buf: list[tuple[float, float]] = []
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
                if bez_buf:
                    cur.append(bez_buf[-1])
                    bez_buf.clear()
                if cur:
                    subpaths.append(cur)
                    has_bezier_sp.append(cur_bez)
                cur = [(round(nx, 2), round(ny, 2))]
                cur_bez = False
            elif stype == _FPDF_SEGMENT_BEZIERTO:
                cur_bez = True
                bez_buf.append((nx, ny))
                if len(bez_buf) == 3:
                    # ISO-32000 cubic Bezier (P0, C1, C2, P3): sample on-curve midpoint B(0.5) & endpoint P3
                    # instead of pushing off-curve control points C1, C2 as fake polyline vertices!
                    p0 = cur[-1] if cur else bez_buf[0]
                    c1, c2, p3 = bez_buf[0], bez_buf[1], bez_buf[2]
                    mx = 0.125 * p0[0] + 0.375 * c1[0] + 0.375 * c2[0] + 0.125 * p3[0]
                    my = 0.125 * p0[1] + 0.375 * c1[1] + 0.375 * c2[1] + 0.125 * p3[1]
                    cur.append((round(mx, 2), round(my, 2)))
                    cur.append((round(p3[0], 2), round(p3[1], 2)))
                    bez_buf.clear()
            else:
                if bez_buf:
                    cur.append(bez_buf[-1])
                    bez_buf.clear()
                cur.append((round(nx, 2), round(ny, 2)))
        if bez_buf:
            cur.append((round(bez_buf[-1][0], 2), round(bez_buf[-1][1], 2)))
            bez_buf.clear()
        if cur:
            subpaths.append(cur)
            has_bezier_sp.append(cur_bez)

        color = stroke_rgb or fill_rgb or (0, 0, 0)
        is_white_col = color[0] >= 240 and color[1] >= 240 and color[2] >= 240
        is_white_fill = (
            filled
            and fill_rgb is not None
            and fill_rgb[0] >= 240
            and fill_rgb[1] >= 240
            and fill_rgb[2] >= 240
            and fill_alpha >= 235
        )
        is_opaque_panel_fill = (
            filled
            and fill_rgb is not None
            and fill_alpha >= 250
            and min(fill_rgb) >= 150
            and (not has_trans or not bool(pdfium_c.FPDFPageObj_HasTransparency(obj)))
        )
        # Skip thick stroke banners (> 3.5 pt) from thin text-rule extraction
        thick_stroke_banner = stroked and (not filled) and stroke_w_pt > 3.5

        for raw_sp, sp_has_bez in zip(subpaths, has_bezier_sp, strict=True):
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

            # Record opaque filled masks (near-white or opaque light banner panels) for Painter's Algorithm Z-order occlusion
            if (bw < 960.0 or bh < 960.0) and (
                (is_white_fill and bh >= 6.0 and bw >= 6.0)
                or (is_opaque_panel_fill and bh >= 18.0 and bw >= 80.0)
            ):
                white_masks.append((seqno, x0, y0, x1, y1))

            # Thin horizontal bar or horizontal stroke
            if len(sp) == 2 and bh <= 1.8 and bw >= 2.2:
                if not thick_stroke_banner:
                    ym = round((y0 + y1) * 0.5, 2)
                    h_lines.append(
                        PdfSegment(
                            x0=x0,
                            y0=ym,
                            x1=x1,
                            y1=ym,
                            thickness=max(0.5, bh, stroke_w_pt),
                            color=color,
                            seqno=seqno,
                            is_dashed=is_dashed,
                            is_white=is_white_col,
                        )
                    )
                if stroked:
                    polylines.append(
                        PdfPolyline(
                            points=tuple(sp),
                            stroke_color=stroke_rgb,
                            fill_color=fill_rgb,
                            filled=filled,
                            stroked=stroked,
                            is_dashed=is_dashed,
                            stroke_width_pt=stroke_w_pt,
                        )
                    )
            elif len(sp) == 2 and bw <= 1.8 and bh >= 2.2:
                if not thick_stroke_banner:
                    xm = round((x0 + x1) * 0.5, 2)
                    v_lines.append(
                        PdfSegment(
                            x0=xm,
                            y0=y0,
                            x1=xm,
                            y1=y1,
                            thickness=max(0.5, bw, stroke_w_pt),
                            color=color,
                            seqno=seqno,
                            is_dashed=is_dashed,
                            is_white=is_white_col,
                        )
                    )
                if stroked:
                    polylines.append(
                        PdfPolyline(
                            points=tuple(sp),
                            stroke_color=stroke_rgb,
                            fill_color=fill_rgb,
                            filled=filled,
                            stroked=stroked,
                            is_dashed=is_dashed,
                            stroke_width_pt=stroke_w_pt,
                        )
                    )
            elif len(sp) == 2:
                # Diagonal 2-point stroked segment (used by Excel/PPT chained line charts!)
                polylines.append(
                    PdfPolyline(
                        points=tuple(sp),
                        stroke_color=stroke_rgb,
                        fill_color=fill_rgb,
                        filled=filled,
                        stroked=stroked,
                        is_dashed=is_dashed,
                        stroke_width_pt=stroke_w_pt,
                    )
                )
            elif 4 <= len(sp) <= 6:
                # Check if axis-aligned rectangle (including thin filled rules)
                is_axis_rect = (not sp_has_bez) and all(
                    (abs(p[0] - x0) <= 1.8 or abs(p[0] - x1) <= 1.8)
                    and (abs(p[1] - y0) <= 1.8 or abs(p[1] - y1) <= 1.8)
                    for p in sp
                )
                if is_axis_rect:
                    if filled and bh <= 4.0 and bw >= 2.5:
                        ym = round((y0 + y1) * 0.5, 2)
                        h_lines.append(
                            PdfSegment(
                                x0=x0,
                                y0=ym,
                                x1=x1,
                                y1=ym,
                                thickness=bh,
                                color=color,
                                seqno=seqno,
                                is_dashed=False,
                                is_white=is_white_col,
                                is_filled_rect=True,
                            )
                        )
                    elif filled and bw <= 4.0 and bh >= 2.5:
                        xm = round((x0 + x1) * 0.5, 2)
                        v_lines.append(
                            PdfSegment(
                                x0=xm,
                                y0=y0,
                                x1=xm,
                                y1=y1,
                                thickness=bw,
                                color=color,
                                seqno=seqno,
                                is_dashed=False,
                                is_white=is_white_col,
                                is_filled_rect=True,
                            )
                        )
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
                                seqno=seqno,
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
                            is_dashed=is_dashed,
                            stroke_width_pt=stroke_w_pt,
                        )
                    )
                    # Skip complex curved/diagonal illustrations (>= 8 norm height with Beziers/diagonals)
                    has_diag = sp_has_bez or any(
                        abs(sp[k + 1][0] - sp[k][0]) > 2.5 and abs(sp[k + 1][1] - sp[k][1]) > 2.5
                        for k in range(len(sp) - 1)
                    )
                    if not (has_diag and bh >= 8.0) and not thick_stroke_banner:
                        for si2 in range(len(sp) - 1):
                            p_a, p_b = sp[si2], sp[si2 + 1]
                            dx2, dy2 = abs(p_b[0] - p_a[0]), abs(p_b[1] - p_a[1])
                            if dy2 <= 1.6 and dx2 >= 3.0:
                                h_lines.append(
                                    PdfSegment(
                                        x0=min(p_a[0], p_b[0]),
                                        y0=round(0.5 * (p_a[1] + p_b[1]), 2),
                                        x1=max(p_a[0], p_b[0]),
                                        y1=round(0.5 * (p_a[1] + p_b[1]), 2),
                                        thickness=max(0.5, dy2, stroke_w_pt),
                                        color=color,
                                        seqno=seqno,
                                        is_dashed=is_dashed,
                                        is_white=is_white_col,
                                    )
                                )
                            elif dx2 <= 1.6 and dy2 >= 3.0:
                                v_lines.append(
                                    PdfSegment(
                                        x0=round(0.5 * (p_a[0] + p_b[0]), 2),
                                        y0=min(p_a[1], p_b[1]),
                                        x1=round(0.5 * (p_a[0] + p_b[0]), 2),
                                        y1=max(p_a[1], p_b[1]),
                                        thickness=max(0.5, dx2, stroke_w_pt),
                                        color=color,
                                        seqno=seqno,
                                        is_dashed=is_dashed,
                                        is_white=is_white_col,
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
                        is_dashed=is_dashed,
                        stroke_width_pt=stroke_w_pt,
                    )
                )
                has_diag = sp_has_bez or any(
                    abs(sp[k + 1][0] - sp[k][0]) > 2.5 and abs(sp[k + 1][1] - sp[k][1]) > 2.5
                    for k in range(len(sp) - 1)
                )
                if not (has_diag and bh >= 8.0) and not thick_stroke_banner:
                    for si2 in range(len(sp) - 1):
                        p_a, p_b = sp[si2], sp[si2 + 1]
                        dx2, dy2 = abs(p_b[0] - p_a[0]), abs(p_b[1] - p_a[1])
                        if dy2 <= 1.6 and dx2 >= 3.0:
                            h_lines.append(
                                PdfSegment(
                                    x0=min(p_a[0], p_b[0]),
                                    y0=round(0.5 * (p_a[1] + p_b[1]), 2),
                                    x1=max(p_a[0], p_b[0]),
                                    y1=round(0.5 * (p_a[1] + p_b[1]), 2),
                                    thickness=max(0.5, dy2, stroke_w_pt),
                                    color=color,
                                    seqno=seqno,
                                    is_dashed=is_dashed,
                                    is_white=is_white_col,
                                )
                            )
                        elif dx2 <= 1.6 and dy2 >= 3.0:
                            v_lines.append(
                                PdfSegment(
                                    x0=round(0.5 * (p_a[0] + p_b[0]), 2),
                                    y0=min(p_a[1], p_b[1]),
                                    x1=round(0.5 * (p_a[0] + p_b[0]), 2),
                                    y1=max(p_a[1], p_b[1]),
                                    thickness=max(0.5, dx2, stroke_w_pt),
                                    color=color,
                                    seqno=seqno,
                                    is_dashed=is_dashed,
                                    is_white=is_white_col,
                                )
                            )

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
            elif otype == _FPDF_PAGEOBJ_IMAGE:
                process_image_obj(sub)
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
        elif otype == _FPDF_PAGEOBJ_IMAGE:
            process_image_obj(obj)
        elif otype == _FPDF_PAGEOBJ_FORM:
            walk_form(obj, ident, 1)

    return h_lines, v_lines, rects, polylines, images, white_masks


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


def _detect_pdf_auto_derotate_cw(page: pdfium.PdfPage) -> int:
    """Pure Apache-2.0 ISO-32000 text-direction detector using PDFium `FPDFText_GetCharAngle`.

    Returns clockwise degrees (0/90/180/270) needed to make a sideways/upside-down digital PDF upright.
    Guards:
      1) Skip pages with PDF `/Rotate != 0` (PDFium `page.render()` already honors `/Rotate`).
      2) Skip full-page raster scans (any image covering >= 85% of page area) so invisible OCR layers
         never mis-rotate scanned pages.
    """
    page_raw = page.raw
    if hasattr(pdfium_c, "FPDFPage_GetRotation"):
        if int(pdfium_c.FPDFPage_GetRotation(page_raw)) != 0:
            return 0
    if not hasattr(pdfium_c, "FPDFText_GetCharAngle"):
        return 0

    # Guard 2: full-page raster scan check (~0.3ms, zero path extraction needed)
    if hasattr(pdfium_c, "FPDFPageObj_GetBounds"):
        n_objs = int(pdfium_c.FPDFPage_CountObjects(page_raw))
        l_f, b_f, r_f, t_f = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
        for i in range(min(n_objs, 4000)):
            obj = pdfium_c.FPDFPage_GetObject(page_raw, i)
            if not obj or int(pdfium_c.FPDFPageObj_GetType(obj)) != _FPDF_PAGEOBJ_IMAGE:
                continue
            if pdfium_c.FPDFPageObj_GetBounds(obj, ctypes.byref(l_f), ctypes.byref(b_f), ctypes.byref(r_f), ctypes.byref(t_f)):
                nb = _box_pt_to_norm_page(page_raw, l_f.value, b_f.value, r_f.value, t_f.value)
                cov = max(0.0, nb[2] - nb[0]) * max(0.0, nb[3] - nb[1]) / 1_000_000.0
                if cov >= 0.85:
                    return 0

    textpage = page.get_textpage()
    try:
        tp_raw = textpage.raw
        n_chars = int(pdfium_c.FPDFText_CountChars(tp_raw))
        if n_chars < 80:
            return 0
        dirs: Counter[int] = Counter()
        for i in range(n_chars):
            uc = int(pdfium_c.FPDFText_GetUnicode(tp_raw, i))
            if uc <= 32 or (0xD800 <= uc <= 0xDFFF):
                continue
            ang = float(pdfium_c.FPDFText_GetCharAngle(tp_raw, i)) % (2.0 * math.pi)
            deg_ccw = int(round(math.degrees(ang) / 90.0) * 90) % 360
            # Verified empirically across 90/180/270 rotated PDFs: CW correction == (360 - deg_ccw) % 360
            dirs[(360 - deg_ccw) % 360] += 1
        tot = sum(dirs.values())
        if tot < 80:
            return 0
        dom_cw, cnt = dirs.most_common(1)[0]
        if dom_cw == 0 or (cnt / float(tot)) < 0.70:
            return 0
        # Physical reading-vector verification using consecutive ASCII letter charboxes:
        # Prevents double-flipped Y-matrix upright PDFs (where GetCharAngle reports 180 deg
        # even though characters advance left-to-right!) from being falsely rotated upside down.
        dx_pos = dx_neg = dy_pos = dy_neg = 0
        prev_ok = False
        prev_cx = prev_cy = 0.0
        for i in range(min(n_chars, 2000)):
            uc = int(pdfium_c.FPDFText_GetUnicode(tp_raw, i))
            is_ltr_alpha = (65 <= uc <= 90) or (97 <= uc <= 122)
            if not is_ltr_alpha:
                prev_ok = False
                continue
            try:
                l_pt, b_pt, r_pt, t_pt = textpage.get_charbox(i)
            except Exception:
                prev_ok = False
                continue
            cx, cy = 0.5 * (l_pt + r_pt), 0.5 * (b_pt + t_pt)
            if prev_ok:
                ddx, ddy = cx - prev_cx, cy - prev_cy
                dist = (ddx * ddx + ddy * ddy) ** 0.5
                if 0.8 <= dist <= 24.0:
                    if abs(ddx) >= 2.0 * abs(ddy):
                        if ddx > 0:
                            dx_pos += 1
                        else:
                            dx_neg += 1
                    elif abs(ddy) >= 2.0 * abs(ddx):
                        if ddy > 0:
                            dy_pos += 1
                        else:
                            dy_neg += 1
            prev_cx, prev_cy, prev_ok = cx, cy, True
        tot_h = dx_pos + dx_neg
        tot_v = dy_pos + dy_neg
        if dom_cw == 180:
            # Upright LTR text moves +x; genuine 180-deg upside-down text moves -x
            if tot_h >= 20 and (dx_pos / float(tot_h)) >= 0.60:
                return 0
        elif dom_cw in (90, 270):
            # Genuine sideways text advances predominantly vertically (not horizontally)
            if tot_h >= 30 and tot_h > 2 * tot_v:
                return 0
        return int(dom_cw)
    finally:
        textpage.close()


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return total page count of a PDF via Apache-2.0 `pypdfium2` (`1` for raster images)."""
    if pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file() or pdfium is None:
        return 1
    try:
        with _PDFIUM_LOCK:
            doc = pdfium.PdfDocument(str(pdf_path))
            try:
                return max(1, int(len(doc)))
            finally:
                doc.close()
    except Exception:
        return 1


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
                invisible_ocr, has_stroke_bold = _inspect_page_text_render_modes(page.raw)
                words, lines, markers, garbled, tu_clean = _extract_words_and_lines(page)
                non_ws_chars = sum(len(w.text) for w in words)
                is_digital = (non_ws_chars >= 16) and (not garbled) and (not invisible_ocr)
                auto_derot_cw = _detect_pdf_auto_derotate_cw(page) if is_digital else 0

                h_lines: list[PdfSegment] = []
                v_lines: list[PdfSegment] = []
                rects: list[PdfRect] = []
                polylines: list[PdfPolyline] = []
                images: list[PdfImageBox] = []
                white_masks: list[tuple[int, float, float, float, float]] = []
                if extract_paths:
                    h_lines, v_lines, rects, polylines, images, white_masks = _extract_vector_paths(page.raw)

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
                    markers=markers,
                    images=images,
                    white_masks=white_masks,
                    tounicode_clean=tu_clean,
                    has_stroke_bold=has_stroke_bold,
                    auto_derotate_cw=auto_derot_cw,
                )
            finally:
                page.close()
        finally:
            doc.close()
