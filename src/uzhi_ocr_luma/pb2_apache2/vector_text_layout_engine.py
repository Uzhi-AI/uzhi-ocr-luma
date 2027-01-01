"""Universal Apache-2.0 ISO-32000 Digital Text-Layer Verification & Collapse Rescue (`pypdfium2` only).

Zero PyMuPDF/fitz, zero subset routing, zero hardcoded phrases.
On clean digital PDFs (`is_digital_pdf=True` and non-garbled):
  1. Detects catastrophic VLM page collapse / hallucination / severe truncation purely via
     Unicode word recall against physical PDFium text (`rescue_collapsed_digital_page`),
     rebuilding clean column-aware reading-order Markdown directly from `PdfPageIR`.
  2. Recovers genuinely omitted multi-line digital prose blocks missing from VLM output
     (`recover_omitted_digital_blocks`) with strict bigram/bbox overlap guards.
  3. Verifies non-table, non-chart prose tokens against exact PDFium physical lines via
     contextual SequenceMatcher (`verify_digital_prose_tokens`): repairs isolated OCR
     digit/character typos, missing diacritics, and non-Latin homoglyphs while shielding
     against dirty CMaps, ligatures, superscripts, and URLs.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from typing import Any

from .pdf_page_ir import PdfLine, PdfPageIR

_WORD_RE = re.compile(r"[0-9A-Za-z]+(?:[.,'-][0-9A-Za-z]+)*")
# Universal Unicode word matcher (covers Latin, Greek, Cyrillic, Hebrew, Arabic, Indic, Khmer, CJK)
_UNI_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_LATEX_SKIP_RE = re.compile(r"\$\$|\\[a-zA-Z]+")
_SPAN_TOKEN_RE = re.compile(
    r"[0-9A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u052F\u1E00-\u1FFF]+"
    r"(?:[.,'\-][0-9A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u052F\u1E00-\u1FFF]+)*"
)
_SKIP_SPAN_RE = re.compile(r"</?[A-Za-z][^>\n]*>|https?://\S+|\]\([^)]+\)")
_SUPER_CHARS = frozenset("⁰¹²³⁴⁵⁶⁷⁸⁹ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ")
_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)


def _box_contains_center(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    pad: float = 16.0,
) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _clean_ligatures(s: str) -> str:
    return unicodedata.normalize("NFC", s.translate(_LIGATURE_MAP))


_EXT_LATIN_FOLD = str.maketrans(
    {
        "ƙ": "k",
        "Ƙ": "k",
        "ɗ": "d",
        "Ɗ": "d",
        "ɓ": "b",
        "Ɓ": "b",
        "ƴ": "y",
        "Ƴ": "y",
        "ı": "i",
        "İ": "i",
        "ł": "l",
        "Ł": "l",
        "đ": "d",
        "Đ": "d",
        "ø": "o",
        "Ø": "o",
    }
)
_VALID_LATIN_EXT_B = frozenset("ƙƘɓƁɗƊƴƳơƠưƯ")


def _fold_ascii_lower(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", _clean_ligatures(s).translate(_EXT_LATIN_FOLD))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _is_clean_phys_token(t: str) -> bool:
    if not t:
        return False
    for ch in t:
        oc = ord(ch)
        if ch == "\ufffd" or (0xE000 <= oc <= 0xF8FF):
            return False
        if 0x0180 <= oc <= 0x024F and not (0x0218 <= oc <= 0x021B) and ch not in _VALID_LATIN_EXT_B:
            return False
    return True


_OCR_ALPHA_DIGIT_HOMOGLYPHS: frozenset[tuple[str, str]] = frozenset(
    {
        ("o", "0"), ("0", "o"),
        ("i", "1"), ("1", "i"),
        ("l", "1"), ("1", "l"),
        ("s", "5"), ("5", "s"),
        ("z", "2"), ("2", "z"),
        ("b", "8"), ("8", "b"),
        ("g", "6"), ("6", "g"),
        ("g", "9"), ("9", "g"),
        ("q", "9"), ("9", "q"),
    }
)


def _has_invalid_alpha_digit_swap(vt: str, pt: str) -> bool:
    """Reject PDF CMap corruptions that turn a non-homoglyph letter into a digit."""
    if len(vt) != len(pt):
        return False
    for cv, cp in zip(vt, pt, strict=False):
        if cv.lower() == cp.lower():
            continue
        if (cv.isalpha() and cp.isdigit()) or (cv.isdigit() and cp.isalpha()):
            if (cv.lower(), cp.lower()) not in _OCR_ALPHA_DIGIT_HOMOGLYPHS:
                return True
    return False


def _has_weird_cmap_artifact(vt: str, pt: str) -> bool:
    if len(vt) >= 3 and len(pt) >= 3:
        if not any(c.isupper() for c in vt[1:]) and any(c.isupper() for c in pt[1:]):
            return True
    if vt[0].isupper() and pt[0].islower() and pt == vt[1:]:
        return True
    if "-" in vt and "-" not in pt and any(0x0180 <= ord(ch) <= 0x036F for ch in pt):
        return True
    return False


def _edit_dist_max(a: str, b: str, max_d: int = 3) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > max_d:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def _is_nonlatin_eu_token(t: str) -> bool:
    alpha = [c for c in t if c.isalpha()]
    if len(alpha) < 3:
        return False
    nonlat = sum(1 for c in alpha if 0x0370 <= ord(c) <= 0x052F or 0x1F00 <= ord(c) <= 0x1FFF)
    return (nonlat / len(alpha)) >= 0.50


def compute_unicode_word_recall(vlm_text: str, ir: PdfPageIR) -> tuple[float, int, int]:
    """Return `(recall, pdf_word_count, pdf_char_count)` comparing VLM output against clean PDFium text."""
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.words:
        return 1.0, 0, 0
    pdf_tokens = [t.lower() for w in ir.words for t in _UNI_WORD_RE.findall(w.text)]
    pdf_chars = sum(len(w.text) for w in ir.words)
    if not pdf_tokens:
        return 1.0, 0, pdf_chars
    plain_vlm = _TAG_STRIP_RE.sub(" ", vlm_text)
    vlm_counts = Counter(t.lower() for t in _UNI_WORD_RE.findall(plain_vlm))
    pdf_counts = Counter(pdf_tokens)
    hits = sum((pdf_counts & vlm_counts).values())
    return hits / max(1, len(pdf_tokens)), len(pdf_tokens), pdf_chars


def _order_lines_column_aware(lines: list[PdfLine]) -> list[PdfLine]:
    """Order PDF lines in natural reading order, handling standard 2-column layouts cleanly."""
    if len(lines) < 6:
        return sorted(lines, key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    narrow_left = [ln for ln in lines if ln.bbox[2] <= 515.0]
    narrow_right = [ln for ln in lines if ln.bbox[0] >= 485.0]
    crossing = [ln for ln in lines if ln.bbox[0] < 485.0 and ln.bbox[2] > 515.0]
    if len(narrow_left) >= 4 and len(narrow_right) >= 4 and len(crossing) <= max(4, int(0.25 * len(lines))):
        col_top = min(min(ln.bbox[1] for ln in narrow_left), min(ln.bbox[1] for ln in narrow_right))
        col_bot = max(max(ln.bbox[3] for ln in narrow_left), max(ln.bbox[3] for ln in narrow_right))
        top_full = sorted((ln for ln in crossing if ln.bbox[3] <= col_top + 18.0), key=lambda x: (x.bbox[1], x.bbox[0]))
        bot_full = sorted((ln for ln in crossing if ln.bbox[1] >= col_bot - 18.0), key=lambda x: (x.bbox[1], x.bbox[0]))
        mid_cross = sorted(
            (ln for ln in crossing if ln not in top_full and ln not in bot_full),
            key=lambda x: (x.bbox[1], x.bbox[0]),
        )
        left_s = sorted(narrow_left, key=lambda x: (x.bbox[1], x.bbox[0]))
        right_s = sorted(narrow_right, key=lambda x: (x.bbox[1], x.bbox[0]))
        return top_full + mid_cross + left_s + right_s + bot_full
    return sorted(lines, key=lambda ln: (ln.bbox[1], ln.bbox[0]))


def _pdf_lines_to_regions(ir: PdfPageIR) -> list[dict[str, Any]]:
    """Synthesize clean reading-order regions strictly from ISO-32000 `PdfPageIR` lines."""
    ordered = _order_lines_column_aware(ir.lines)
    if not ordered:
        return []
    med_fs = ir.median_font_size if ir.median_font_size >= 6.0 else 10.0
    regions: list[dict[str, Any]] = []
    cur_lines: list[PdfLine] = []

    def flush_para() -> None:
        if not cur_lines:
            return
        bx = [
            round(min(ln.bbox[0] for ln in cur_lines), 2),
            round(min(ln.bbox[1] for ln in cur_lines), 2),
            round(max(ln.bbox[2] for ln in cur_lines), 2),
            round(max(ln.bbox[3] for ln in cur_lines), 2),
        ]
        parts: list[str] = []
        for ln in cur_lines:
            t = ln.text.strip()
            if not t:
                continue
            if parts and parts[-1].endswith("-") and len(parts[-1]) >= 3 and parts[-1][-2].isalpha():
                parts[-1] = parts[-1][:-1] + t
            else:
                parts.append(t)
        text_body = " ".join(parts).strip()
        if text_body:
            regions.append({"bbox": bx, "category": "text", "content": text_body})
        cur_lines.clear()

    for ln in ordered:
        txt = ln.text.strip()
        if not txt:
            continue
        is_h1 = ln.font_size >= med_fs * 1.42 and len(txt) <= 140
        is_h2 = (not is_h1) and ln.font_size >= med_fs * 1.16 and ln.is_bold and len(txt) <= 140
        if is_h1 or is_h2:
            flush_para()
            prefix = "# " if is_h1 else "## "
            cat = "doc_title" if is_h1 else "paragraph_title"
            regions.append({"bbox": list(ln.bbox), "category": cat, "content": f"{prefix}{txt}"})
            continue
        if cur_lines:
            prev = cur_lines[-1]
            lh = max(4.0, prev.bbox[3] - prev.bbox[1])
            v_gap = ln.bbox[1] - prev.bbox[3]
            col_jump = abs(ln.bbox[0] - prev.bbox[0]) > 180.0 and v_gap < -lh
            is_bullet = bool(re.match(r"^(?:[•·▪◦●\-*]|\d+[.)]|[a-zA-Z][.)])\s+", txt))
            if v_gap > lh * 1.35 or col_jump or is_bullet:
                flush_para()
        cur_lines.append(ln)
    flush_para()
    return regions


def _pdf_acroform_page_to_regions(ir: PdfPageIR) -> list[dict[str, Any]]:
    """Synthesize clean reading-order form regions inlining AcroForm checkboxes & text fields at exact (x, y)."""
    items: list[tuple[float, float, float, float, str]] = []
    for w in ir.words:
        items.append((w.bbox[0], w.bbox[1], w.bbox[2], w.bbox[3], w.text))
    for wid in ir.widgets:
        if wid.field_type in ("checkbox", "radio"):
            glyph = "☑" if wid.is_checked else "☐"
            items.append((wid.bbox[0], wid.bbox[1], wid.bbox[2], wid.bbox[3], glyph))
        elif wid.field_type in ("text", "choice"):
            val = wid.value.strip()
            tok = val if val else "________"
            items.append((wid.bbox[0], wid.bbox[1], wid.bbox[2], wid.bbox[3], tok))
    if not items:
        return []
    items.sort(key=lambda t: (0.5 * (t[1] + t[3]), t[0]))
    rows: list[list[tuple[float, float, float, float, str]]] = []
    for it in items:
        cy = 0.5 * (it[1] + it[3])
        h = max(4.0, it[3] - it[1])
        placed = False
        for r in reversed(rows[-4:]):
            ry = sum(0.5 * (x[1] + x[3]) for x in r) / len(r)
            rh = max(4.0, max(x[3] - x[1] for x in r))
            if abs(cy - ry) <= max(h, rh) * 0.58:
                r.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])
    out: list[dict[str, Any]] = []
    for r in rows:
        r.sort(key=lambda t: t[0])
        bx = [
            round(min(t[0] for t in r), 2),
            round(min(t[1] for t in r), 2),
            round(max(t[2] for t in r), 2),
            round(max(t[3] for t in r), 2),
        ]
        txt = " ".join(t[4] for t in r).strip()
        if txt:
            out.append({"bbox": bx, "category": "text", "content": txt})
    return out


def _script_family_compatible(vlm_text: str, ir: PdfPageIR) -> bool:
    """Return False if VLM reads non-Latin/complex scripts where PDFium glyph streams diverge from logical Unicode."""
    vlm_alpha = [ch for ch in vlm_text if ch.isalpha()]
    pdf_alpha = [ch for w in ir.words for ch in w.text if ch.isalpha()]
    if len(vlm_alpha) < 30 or len(pdf_alpha) < 30:
        return True
    vlm_nonlatin = sum(1 for ch in vlm_alpha if ord(ch) > 0x024F) / len(vlm_alpha)
    pdf_nonlatin = sum(1 for ch in pdf_alpha if ord(ch) > 0x024F) / len(pdf_alpha)
    if vlm_nonlatin >= 0.45 and pdf_nonlatin <= 0.15:
        return False
    vlm_complex = sum(1 for ch in vlm_alpha if 0x0590 <= ord(ch) <= 0x17FF) / len(vlm_alpha)
    if vlm_complex >= 0.35:
        return False
    return True


def rescue_collapsed_digital_page(regions: list[dict[str, Any]], ir: PdfPageIR) -> bool:
    """Replace catastrophically collapsed / looped / empty VLM pages with clean PDFium structure."""
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or not ir.lines:
        return False
    for r in regions:
        cat = str(r.get("category") or "").lower()
        c = str(r.get("content") or "")
        if cat == "chart" or r.get("chart_json") or "<table" in c.lower():
            return False

    vlm_text = "\n".join(str(r.get("content") or "") for r in regions)
    if not _script_family_compatible(vlm_text, ir):
        return False
    vlm_chars = sum(len(s) for s in vlm_text.split())
    # Never overwrite a rich, healthy multi-region VLM parse (protects magazine ads, forms & layout pages!)
    if len(regions) >= 5 and vlm_chars >= 500:
        return False
    recall, pdf_words, pdf_chars = compute_unicode_word_recall(vlm_text, ir)
    if pdf_chars < 60 or pdf_words < 10:
        return False

    has_big_image = any(
        str(r.get("category") or "").lower() == "image"
        and isinstance(r.get("bbox"), (list, tuple))
        and len(r["bbox"]) == 4
        and (float(r["bbox"][2]) - float(r["bbox"][0])) * (float(r["bbox"][3]) - float(r["bbox"][1])) >= 45000.0
        for r in regions
    )
    is_empty_collapse = (len(vlm_text.strip()) < 25 and pdf_chars >= 300) or (
        (not has_big_image and len(regions) <= 2) and len(vlm_text.strip()) < 220 and pdf_chars >= 400
    )
    # Hybrid scanned+header PDFs legitimately have len(vlm_text) >> pdf_chars; only treat as an
    # explosion when vlm_text actually exhibits severe token/ngram repetition collapse!
    toks_exp = vlm_text.split()
    is_rep_loop = False
    if len(vlm_text) > max(4000, pdf_chars * 8) and len(toks_exp) >= 120:
        uniq_ratio = len(set(toks_exp)) / max(1, len(toks_exp))
        if uniq_ratio < 0.14:
            is_rep_loop = True
        else:
            # Check for repeated 32-char slice (>= 8 occurrences)
            tail_s = vlm_text[-1200:]
            for off in range(0, min(400, len(tail_s) - 32), 32):
                seg = tail_s[off : off + 32]
                if seg.strip() and vlm_text.count(seg) >= 8:
                    is_rep_loop = True
                    break
    is_explosion = is_rep_loop
    is_length_collapse = (
        (not has_big_image)
        and len(regions) <= 4
        and vlm_chars < 500
        and pdf_chars >= 180
        and vlm_chars < int(0.50 * pdf_chars)
        and recall < 0.40
    )
    if not (is_empty_collapse or is_explosion or is_length_collapse):
        return False

    if len(ir.widgets) >= 5:
        rebuilt_form = _pdf_acroform_page_to_regions(ir)
        if rebuilt_form:
            regions[:] = rebuilt_form
            return True

    rebuilt = _pdf_lines_to_regions(ir)
    if not rebuilt:
        return False
    regions[:] = rebuilt
    return True


_NUMERIC_CELL_UNBOX_RE = re.compile(r"^\s*[\$\€\£\¥\-\+\(\)]*\d[\d,\.\s%]*[\)]*\s*$")
_TR_UNBOX_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_TD_UNBOX_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)


def unbox_borderless_prose_tables(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Unbox full-page borderless 2-column prose/index lists mistakenly wrapped as `<table>` (100% Apache-2.0)."""
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or not ir.lines:
        return 0
    # Never unbox tables on interactive AcroForm pages
    if len(ir.widgets) >= 2:
        return 0
    unboxed = 0
    for reg in regions:
        content = str(reg.get("content") or "")
        if "<table" not in content.lower():
            continue
        # Never unbox form tables containing checkboxes, blanks, currency, or box-number prompts
        if any(tok in content for tok in ("☐", "☑", "□", "____", "£", "$", "€", "¥")):
            continue
        bb = reg.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        bx0, by0, bx1, by1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        area_frac = ((bx1 - bx0) * (by1 - by0)) / 1_000_000.0
        if area_frac < 0.20:
            continue
        # Detect genuine PDF dot-leader Table of Contents (e.g. "Section ...... 103 101"), immune to numeric data tables
        reg_pdf_lines = [
            ln
            for ln in ir.lines
            if (bx0 - 8.0) <= 0.5 * (ln.bbox[0] + ln.bbox[2]) <= (bx1 + 8.0)
            and (by0 - 8.0) <= 0.5 * (ln.bbox[1] + ln.bbox[3]) <= (by1 + 8.0)
            and ln.text.strip()
        ]
        dot_leader_lines = [ln for ln in reg_pdf_lines if re.search(r"(?:\.{5,}|(?:\.\s){4,})", ln.text)]
        has_dot_leaders = len(dot_leader_lines) >= 5 and len(dot_leader_lines) >= int(len(reg_pdf_lines) * 0.35)
        if area_frac < 0.42 and not has_dot_leaders:
            continue
        # Never unbox tables containing stroked form input boxes (`ir.rects`)!
        stroked_boxes = sum(
            1
            for rc in ir.rects
            if rc.stroked
            and 8.0 <= rc.width <= 450.0
            and 8.0 <= rc.height <= 80.0
            and (bx0 - 8.0) <= rc.x0
            and rc.x1 <= (bx1 + 8.0)
            and (by0 - 8.0) <= rc.y0
            and rc.y1 <= (by1 + 8.0)
        )
        if stroked_boxes >= 2:
            continue
        rows = [
            [_TAG_STRIP_RE.sub("", c).strip() for c in _TD_UNBOX_RE.findall(tr)]
            for tr in _TR_UNBOX_RE.findall(content)
        ]
        rows = [r for r in rows if any(c for c in r)]
        if len(rows) < 8 or max(len(r) for r in rows) != 2:
            continue
        nonempty = [c for r in rows for c in r if c]
        if not nonempty:
            continue
        # Allow pure 2-col TOC (dot-leader TOC OR col 0 = prose, col 1 = monotonically non-decreasing >=3-digit page numbers)
        # OR 2-col prose (<15% numeric overall), while strictly protecting data tables & tax forms
        col0_vals = [r[0] for r in rows if len(r) >= 1 and r[0]]
        col1_vals = [r[1] for r in rows if len(r) >= 2 and r[1]]
        num_frac = sum(1 for c in nonempty if _NUMERIC_CELL_UNBOX_RE.match(c)) / float(len(nonempty))
        col1_nums = [int(c) for c in col1_vals if re.fullmatch(r"[1-9]\d{2,5}", c)]
        is_toc_2col = has_dot_leaders or (
            len(col0_vals) >= 8
            and len(col1_vals) == len(rows)
            and len(col1_nums) >= int(len(rows) * 0.85)
            and all(col1_nums[i] <= col1_nums[i + 1] for i in range(len(col1_nums) - 1))
            and not (
                len(rows) >= 25
                and (sum(1 for c in col0_vals if len(c.split()) == 1) / len(col0_vals)) >= 0.75
            )
            and (
                sum(
                    1
                    for c in col0_vals
                    if any(ch.isalpha() for ch in c) and not _NUMERIC_CELL_UNBOX_RE.match(c)
                )
                / len(col0_vals)
            )
            >= 0.70
        )
        if num_frac >= 0.15 and not is_toc_2col:
            continue
        # Must have virtually zero vector table rules inside bbox (<= 2 long rules)
        long_h = sum(
            1
            for s in ir.h_lines
            if (s.x1 - s.x0) >= 0.35 * (bx1 - bx0)
            and (bx0 - 12.0) <= s.x0
            and s.x1 <= (bx1 + 12.0)
            and (by0 - 10.0) <= s.y0 <= (by1 + 10.0)
        )
        long_v = sum(
            1
            for s in ir.v_lines
            if (s.y1 - s.y0) >= 0.35 * (by1 - by0)
            and (bx0 - 12.0) <= s.x0 <= (bx1 + 12.0)
            and (by0 - 10.0) <= s.y0
            and s.y1 <= (by1 + 10.0)
        )
        if (long_h + long_v) > 2:
            continue
        if is_toc_2col:
            if has_dot_leaders and reg_pdf_lines:
                reg_pdf_lines.sort(key=lambda ln: (round(ln.bbox[1] / 4.0), ln.bbox[0]))
                pdf_toc_lines = [
                    re.sub(r"\s*(?:\.{4,}|(?:\.\s){3,})\s*", " ", _clean_ligatures(ln.text.strip())).strip()
                    for ln in reg_pdf_lines
                ]
                pdf_toc_joined = "\n".join(x for x in pdf_toc_lines if x)
                out_t = _UNI_WORD_RE.findall(pdf_toc_joined)
                orig_t = _UNI_WORD_RE.findall(_TAG_STRIP_RE.sub(" ", content))
                if out_t and orig_t and (
                    sum((Counter(t.lower() for t in out_t) & Counter(t.lower() for t in orig_t)).values())
                    / float(len(orig_t))
                ) >= 0.50:
                    reg["content"] = pdf_toc_joined
                    reg["category"] = "text"
                    unboxed += 1
                    continue
            lines_out = [" ".join(c for c in r if c) for r in rows]
            reg["content"] = "\n".join(lines_out)
            reg["category"] = "text"
            unboxed += 1
            continue
        # Protect genuine 2-col glossary/definition tables (short key column + longer definition column)
        c0_lens = sorted(len(c.split()) for c in col0_vals)
        c1_lens = sorted(len(c.split()) for c in col1_vals) if col1_vals else [0]
        if c0_lens and c0_lens[len(c0_lens) // 2] <= 2 and c1_lens[len(c1_lens) // 2] >= 3:
            continue
        mid_x = 0.5 * (bx0 + bx1)
        col_blocks: list[str] = []
        for cx0, cx1 in ((bx0, mid_x), (mid_x, bx1)):
            clines = [
                (ln.bbox[1], ln.bbox[0], ln.text.strip())
                for ln in ir.lines
                if (cx0 - 6.0) <= 0.5 * (ln.bbox[0] + ln.bbox[2]) <= (cx1 + 6.0)
                and (by0 - 6.0) <= 0.5 * (ln.bbox[1] + ln.bbox[3]) <= (by1 + 6.0)
                and ln.text.strip()
            ]
            clines.sort(key=lambda t: (round(t[0] / 3.0), t[1]))
            if clines:
                col_blocks.append("\n".join(t[2] for t in clines))
        if len(col_blocks) == 2:
            joined_out = "\n\n".join(col_blocks)
            out_toks = _UNI_WORD_RE.findall(joined_out)
            orig_toks = _UNI_WORD_RE.findall(_TAG_STRIP_RE.sub(" ", content))
            if not out_toks or not orig_toks:
                continue
            # Reject rotated single-char PDF gibberish AND require faithful content overlap with the original table!
            one_ch_frac = sum(1 for t in out_toks if len(t) == 1) / float(len(out_toks))
            if one_ch_frac > 0.25:
                continue
            ov_cnt = sum((Counter(t.lower() for t in out_toks) & Counter(t.lower() for t in orig_toks)).values())
            if (ov_cnt / float(len(orig_toks))) < 0.55:
                continue
            reg["content"] = joined_out
            reg["category"] = "text"
            unboxed += 1
    return unboxed


def recover_omitted_digital_blocks(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Recover genuinely omitted multi-line digital prose blocks missing from VLM output."""
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or len(ir.lines) < 6:
        return 0
    if len(ir.widgets) >= 3:
        return 0
    for r in regions:
        cat = str(r.get("category") or "").lower()
        if cat == "chart" or r.get("chart_json"):
            return 0
    page_vlm = "\n".join(str(r.get("content") or "") for r in regions)
    if not page_vlm.strip() or not _script_family_compatible(page_vlm, ir):
        return 0

    non_ascii_blocks = set()
    for w in ir.words[:200]:
        for ch in w.text:
            oc = ord(ch)
            if oc >= 0x0590:
                non_ascii_blocks.add(oc >> 7)
    if len(non_ascii_blocks) >= 5:
        return 0

    vlm_seq = [_fold_ascii_lower(t) for t in _UNI_WORD_RE.findall(_TAG_STRIP_RE.sub(" ", page_vlm))]
    if len(vlm_seq) < 15:
        return 0
    vlm_bigrams = {(vlm_seq[i], vlm_seq[i + 1]) for i in range(len(vlm_seq) - 1)}
    vlm_long_toks = {t for t in vlm_seq if len(t) >= 5}

    reg_boxes = [
        (float(r["bbox"][0]), float(r["bbox"][1]), float(r["bbox"][2]), float(r["bbox"][3]))
        for r in regions
        if isinstance(r.get("bbox"), (list, tuple)) and len(r["bbox"]) == 4
    ]
    if not reg_boxes:
        return 0

    fs_list = sorted(ln.font_size for ln in ir.lines if ln.font_size > 0 and len(ln.text.strip()) >= 8)
    med_fs = fs_list[len(fs_list) // 2] if fs_list else 10.0

    missing_lines: list[PdfLine] = []
    for ln in ir.lines:
        txt = _clean_ligatures(ln.text.strip())
        if not txt or len(txt) < 4:
            continue
        lb = ln.bbox
        if (lb[3] < 45.0 or lb[1] > 955.0) and len(ln.words) <= 5:
            continue
        if ln.font_size > 0 and ln.font_size < med_fs * 0.65:
            continue
        if any(_boxes_overlap(lb, rb, pad=2.0) for rb in reg_boxes):
            continue
        ltoks = [_fold_ascii_lower(t) for t in _UNI_WORD_RE.findall(txt)]
        if len(ltoks) < 2:
            continue
        lbigs = [(ltoks[i], ltoks[i + 1]) for i in range(len(ltoks) - 1)]
        big_hits = sum(1 for bg in lbigs if bg in vlm_bigrams)
        if (big_hits / len(lbigs)) >= 0.30:
            continue
        long_lt = [t for t in ltoks if len(t) >= 5]
        if len(long_lt) >= 3 and (sum(1 for t in long_lt if t in vlm_long_toks) / len(long_lt)) >= 0.85:
            continue
        missing_lines.append(ln)

    if len(missing_lines) < 2:
        return 0

    ordered = _order_lines_column_aware(missing_lines)
    blocks: list[list[PdfLine]] = []
    cur: list[PdfLine] = []
    for ln in ordered:
        if cur:
            prev = cur[-1]
            lh = max(4.0, prev.bbox[3] - prev.bbox[1])
            v_gap = ln.bbox[1] - prev.bbox[3]
            col_jump = abs(ln.bbox[0] - prev.bbox[0]) > 140.0 and v_gap < -lh
            if v_gap > lh * 2.2 or col_jump:
                blocks.append(cur)
                cur = []
        cur.append(ln)
    if cur:
        blocks.append(cur)

    added = 0
    new_blocks: list[dict[str, Any]] = []
    for blk in blocks:
        blk_words = sum(len(_UNI_WORD_RE.findall(_clean_ligatures(ln.text))) for ln in blk)
        if blk_words < 12:
            continue
        paras: list[str] = []
        cur_p: list[str] = []
        for idx_l, ln in enumerate(blk):
            t = _clean_ligatures(ln.text.strip())
            is_bul = bool(re.match(r"^(?:[•·▪◦●\-*]|\d+[.)]|[a-zA-Z][.)])\s+", t))
            if cur_p and (
                is_bul
                or (
                    idx_l > 0
                    and (ln.bbox[1] - blk[idx_l - 1].bbox[3])
                    > max(4.0, blk[idx_l - 1].bbox[3] - blk[idx_l - 1].bbox[1]) * 0.9
                )
            ):
                paras.append(" ".join(cur_p).strip())
                cur_p = []
            if cur_p and cur_p[-1].endswith("-") and t and t[0].islower():
                cur_p[-1] = cur_p[-1][:-1] + t
            else:
                cur_p.append(t)
        if cur_p:
            paras.append(" ".join(cur_p).strip())
        text_body = "\n\n".join(p for p in paras if p).strip()
        if not _is_clean_phys_token(text_body) or _has_broken_tounicode_prose(text_body):
            continue
        bx = [
            round(min(ln.bbox[0] for ln in blk), 2),
            round(min(ln.bbox[1] for ln in blk), 2),
            round(max(ln.bbox[2] for ln in blk), 2),
            round(max(ln.bbox[3] for ln in blk), 2),
        ]
        new_blocks.append({"bbox": bx, "category": "text", "content": text_body})
        added += 1

    if not new_blocks:
        return 0

    for nb in new_blocks:
        ny0 = nb["bbox"][1]
        nx0 = nb["bbox"][0]
        ins_idx = len(regions)
        for idx_r, reg in enumerate(regions):
            rb = reg.get("bbox")
            if not isinstance(rb, (list, tuple)) or len(rb) != 4:
                continue
            horiz_compat = not (rb[2] < nx0 - 40.0 or nb["bbox"][2] < rb[0] - 40.0)
            if horiz_compat and float(rb[1]) > ny0 + 5.0:
                ins_idx = idx_r
                break
        regions.insert(ins_idx, nb)
    return added


def verify_digital_prose_tokens(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Contextual SequenceMatcher digital token verifier against clean PDFium text layer."""
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or not ir.lines:
        return 0
    page_vlm = "\n".join(str(r.get("content") or "") for r in regions)
    if not _script_family_compatible(page_vlm, ir):
        return 0

    page_alpha_cmap_dirty = False
    weird_caps = 0
    for ln in ir.lines:
        for tok in _SPAN_TOKEN_RE.findall(_clean_ligatures(ln.text)):
            if len(tok) >= 5 and tok[0].islower() and sum(1 for c in tok[1:] if c.isupper()) == 1 and tok[-1].islower():
                weird_caps += 1
    if weird_caps >= 2:
        page_alpha_cmap_dirty = True

    repaired = 0
    bslash = chr(92)
    for reg in regions:
        cat = str(reg.get("category") or "text").lower()
        if cat in ("table", "chart", "image", "header_image", "footer_image", "seal", "display_formula", "inline_formula"):
            continue
        content = str(reg.get("content") or "")
        if not content or "<table" in content.lower() or _LATEX_SKIP_RE.search(content):
            continue
        rb = tuple(float(v) for v in reg["bbox"])
        reg_lines = [ln for ln in ir.lines if _box_contains_center(rb, ln.bbox, pad=16.0)]
        if not reg_lines:
            continue
        reg_lines.sort(key=lambda ln: (round(ln.bbox[1] / 6.0), ln.bbox[0]))

        phys_tokens = [_clean_ligatures(tok) for ln in reg_lines for tok in _SPAN_TOKEN_RE.findall(_clean_ligatures(ln.text))]
        if len(phys_tokens) < 3:
            continue

        skip_ranges = [(m.start(), m.end()) for m in _SKIP_SPAN_RE.finditer(content)]
        vlm_matches = []
        for m in _SPAN_TOKEN_RE.finditer(content):
            s0, s1 = m.start(), m.end()
            if any(a <= s0 and s1 <= b for a, b in skip_ranges):
                continue
            vlm_matches.append((s0, s1, m.group(0)))
        if len(vlm_matches) < 3:
            continue

        vlm_folded = [_fold_ascii_lower(t) for _, _, t in vlm_matches]
        phys_folded = [_fold_ascii_lower(t) for t in phys_tokens]

        vc = Counter(vlm_folded)
        pc = Counter(phys_folded)
        overlap = sum((vc & pc).values()) / max(1, len(vlm_folded))
        is_nonlat_reg = sum(1 for t in phys_tokens if _is_nonlatin_eu_token(t)) >= max(3, int(0.40 * len(phys_tokens)))
        min_ov = 0.58 if is_nonlat_reg else 0.72
        if overlap < min_ov:
            continue

        sm = difflib.SequenceMatcher(a=vlm_folded, b=phys_folded, autojunk=False)
        opcodes = sm.get_opcodes()
        replacements: list[tuple[int, int, str]] = []

        for oi, (tag, i1, i2, j1, j2) in enumerate(opcodes):
            if tag == "equal":
                for k in range(i2 - i1):
                    s0, s1, vt = vlm_matches[i1 + k]
                    pt = phys_tokens[j1 + k]
                    vt_nfc = unicodedata.normalize("NFC", vt)
                    if vt_nfc != pt and _is_clean_phys_token(pt):
                        if (
                            any(ord(c) > 127 for c in pt)
                            and len(vt_nfc) == len(pt)
                            and vt_nfc.isupper() == pt.isupper()
                            and vt_nfc[0].isupper() == pt[0].isupper()
                        ):
                            n_ext_p = sum(1 for c in pt if ord(c) > 127)
                            n_ext_v = sum(1 for c in vt_nfc if ord(c) > 127)
                            if n_ext_p > n_ext_v:
                                replacements.append((s0, s1, pt))
            elif tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
                s0, s1, vt = vlm_matches[i1]
                pt = phys_tokens[j1]
                if vt == pt or not _is_clean_phys_token(pt) or _has_weird_cmap_artifact(vt, pt):
                    continue
                after = content[s1 : s1 + 6]
                before = content[max(0, s0 - 6) : s0]
                if (after and after[0] in _SUPER_CHARS) or after.startswith(("<sup>", "<sub>")) or before.endswith(("</sup>", "</sub>")):
                    continue

                left_eq = oi > 0 and opcodes[oi - 1][0] == "equal" and (opcodes[oi - 1][2] - opcodes[oi - 1][1]) >= 1
                right_eq = oi + 1 < len(opcodes) and opcodes[oi + 1][0] == "equal" and (opcodes[oi + 1][2] - opcodes[oi + 1][1]) >= 1
                if not (left_eq or right_eq):
                    continue

                vf, pf = vlm_folded[i1], phys_folded[j1]
                has_d_v = any(ch.isdigit() for ch in vt)
                has_d_p = any(ch.isdigit() for ch in pt)

                do_fix = False
                if has_d_v and has_d_p and len(vt) >= 2 and len(pt) >= 2:
                    if pt.startswith(vt) and len(pt) == len(vt) + 1 and pt[-1].isdigit():
                        continue
                    if _has_invalid_alpha_digit_swap(vt, pt):
                        continue
                    if s0 > 0 and content[s0 - 1] == "/":
                        continue
                    if s0 > 0 and content[s0 - 1] == bslash:
                        if not (
                            len(vt) == len(pt)
                            and len(vt) >= 3
                            and _edit_dist_max(vt, pt, 1) == 1
                            and "$" not in content
                        ):
                            continue
                    ed = _edit_dist_max(vt, pt, max_d=2)
                    if ed == 1 and (left_eq and right_eq or len(vt) >= 3):
                        do_fix = True
                    elif ed == 2 and left_eq and right_eq and len(vt) >= 6 and len(pt) >= 6:
                        do_fix = True
                elif (not page_alpha_cmap_dirty) and (not has_d_v) and (not has_d_p) and left_eq and right_eq:
                    vt_mixed_script = any("a" <= c.lower() <= "z" for c in vt) and any(ord(c) >= 0x0370 for c in vt)
                    pt_mixed_script = any("a" <= c.lower() <= "z" for c in pt) and any(ord(c) >= 0x0370 for c in pt)
                    if (
                        vt_mixed_script
                        and (not pt_mixed_script)
                        and len(pt) >= 3
                        and len(vt) >= 3
                        and abs(len(vt) - len(pt)) <= 2
                    ):
                        do_fix = True
                    elif _is_nonlatin_eu_token(pt) and len(pt) >= 3 and len(vt) >= 3:
                        ed = _edit_dist_max(vf, pf, max_d=3)
                        if ed <= 2 or (len(pt) >= 7 and ed <= 3):
                            do_fix = True
                    elif len(vt) >= 4 and len(pt) >= 4:
                        if all(ch.isalpha() or ch in "-'" for ch in vt) and all(ch.isalpha() or ch in "-'" for ch in pt):
                            if ("-" in vt) and ("-" not in pt):
                                continue
                            if vt[0].isupper() != pt[0].isupper():
                                continue
                            # Never strip valid non-ASCII diacritics when PDF layer is ASCII-folded
                            if any(ord(c) > 127 for c in vt) and pt.isascii() and vf == pf:
                                continue
                            ed = _edit_dist_max(vf, pf, max_d=1)
                            if ed == 1 and abs(len(vt) - len(pt)) <= 1:
                                if len(vt) == len(pt) or not (vf.endswith("s") != pf.endswith("s")):
                                    do_fix = True
                if do_fix:
                    replacements.append((s0, s1, pt))

        if replacements:
            out = content
            for s0, s1, pt in reversed(replacements):
                out = out[:s0] + pt + out[s1:]
            reg["content"] = out
            repaired += len(replacements)

    # Pass 2: Repair remaining mixed-script OCR hallucinations (ASCII Latin + Greek/Cyrillic inside 1 alphabetic word)
    # against unique single-script PDFium words on the same page.
    if not page_alpha_cmap_dirty:
        page_clean_words = {
            _clean_ligatures(tok)
            for ln in ir.lines
            for tok in _SPAN_TOKEN_RE.findall(_clean_ligatures(ln.text))
            if len(tok) >= 4
            and _is_clean_phys_token(tok)
            and not (any("a" <= c.lower() <= "z" for c in tok) and any(ord(c) >= 0x0370 for c in tok))
        }
        for reg in regions:
            cat = str(reg.get("category") or "text").lower()
            if cat in ("table", "chart", "image", "header_image", "footer_image", "seal", "display_formula", "inline_formula"):
                continue
            content = str(reg.get("content") or "")
            if not content or "<table" in content.lower() or _LATEX_SKIP_RE.search(content):
                continue
            mix_reps: list[tuple[int, int, str]] = []
            for m in _SPAN_TOKEN_RE.finditer(content):
                vt = m.group(0)
                if len(vt) < 4 or not vt.isalpha():
                    continue
                if not (any("a" <= c.lower() <= "z" for c in vt) and any(ord(c) >= 0x0370 for c in vt)):
                    continue
                exact_cands = [
                    pt
                    for pt in page_clean_words
                    if len(pt) == len(vt)
                    and pt[0].isupper() == vt[0].isupper()
                    and sum(1 for a, b in zip(pt.lower(), vt.lower(), strict=False) if a != b) <= 3
                    and (pt[:3].lower() == vt[:3].lower() or pt[-3:].lower() == vt[-3:].lower())
                ]
                if len(exact_cands) == 1:
                    mix_reps.append((m.start(), m.end(), exact_cands[0]))
                else:
                    cands = [
                        pt
                        for pt in page_clean_words
                        if abs(len(pt) - len(vt)) <= 1
                        and pt[0].isupper() == vt[0].isupper()
                        and (pt[:3].lower() == vt[:3].lower() or pt[-3:].lower() == vt[-3:].lower())
                    ]
                    if len(cands) == 1:
                        mix_reps.append((m.start(), m.end(), cands[0]))
            if mix_reps:
                out = content
                for s0, s1, pt in reversed(mix_reps):
                    out = out[:s0] + pt + out[s1:]
                reg["content"] = out
                repaired += len(mix_reps)

    return repaired


_SUP_DIG_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUP_LET_MAP = {
    "ᵃ": "a", "ᵇ": "b", "ᶜ": "c", "ᵈ": "d", "ᵉ": "e", "ᶠ": "f", "ᵍ": "g", "ʰ": "h",
    "ⁱ": "i", "ʲ": "j", "ᵏ": "k", "ˡ": "l", "ᵐ": "m", "ⁿ": "n", "ᵒ": "o", "ᵖ": "p",
    "ʳ": "r", "ˢ": "s", "ᵗ": "t", "ᵘ": "u", "ᵛ": "v", "ʷ": "w", "ˣ": "x", "ʸ": "y", "ᶻ": "z",
}
_SUP_NUM_LET_RE = re.compile(r"\s*([⁰¹²³⁴⁵⁶⁷⁸⁹]+(?:,[⁰¹²³⁴⁵⁶⁷⁸⁹]+)*)\s*([ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ]{1,2})")
_SUP_NUM_ONLY_RE = re.compile(r"\s*([⁰¹²³⁴⁵⁶⁷⁸⁹]+(?:,[⁰¹²³⁴⁵⁶⁷⁸⁹]+)*)(?=[,.;:\s]|$)")
_LEAD_SUP_EMPH_RE = re.compile(r"(^|\n)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)(\*[A-Za-z])")


def separate_leading_superscript_italics_a2(regions: list[dict[str, Any]]) -> int:
    """Insert space between leading Unicode superscript marker and italic affiliation (`¹*Text` -> `¹ *Text`)."""
    changed = 0
    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat in ("table", "chart", "image", "header_image", "footer_image", "display_formula"):
            continue
        c = str(reg.get("content") or "")
        if not c or "<table" in c.lower():
            continue
        c2, n_sp = _LEAD_SUP_EMPH_RE.subn(r"\1\2 \3", c)
        if n_sp > 0 and c2 != c:
            reg["content"] = c2
            changed += n_sp
    return changed


def _collect_ir_numeric_sups(ir: PdfPageIR) -> tuple[set[str], set[str]]:
    """Extract pure numeric small-font superscripts from BOTH char runs (`ln.chars`) and word boxes."""
    num_sups: set[str] = set()
    end_lets: set[str] = set()
    med_fs = max(6.0, float(ir.median_font_size or 10.0))
    sup_lim = max(8.5, 0.78 * med_fs)

    def _record_sup_token(t: str) -> None:
        t = t.strip()
        if not t:
            return
        if re.fullmatch(r"\d+(?:,\d+)*", t):
            num_sups.add(t)
            for part in t.split(","):
                if part:
                    num_sups.add(part)
        m_end = re.fullmatch(r"\d+(?:,\d+)*([a-z])", t, re.IGNORECASE)
        if m_end:
            end_lets.add(m_end.group(1).lower())

    for ln in ir.lines:
        if ln.chars:
            run: list[str] = []
            for ch in ln.chars:
                is_sup = ch.font_size > 0.0 and ch.font_size <= sup_lim
                if is_sup and not ch.ch.isspace():
                    run.append(ch.ch)
                else:
                    if run:
                        _record_sup_token("".join(run))
                        run = []
            if run:
                _record_sup_token("".join(run))
        for w in ln.words:
            if w.font_size > 0.0 and w.font_size <= sup_lim:
                _record_sup_token(w.text)
    if not num_sups and ir.words:
        for w in ir.words:
            if w.font_size <= 0.0 or w.font_size <= sup_lim:
                _record_sup_token(w.text)
    return num_sups, end_lets


def ground_superscript_icon_hallucinations_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """100% Apache-2.0 ISO-32000 Superscript Icon-Hallucination Grounder (`pypdfium2`, zero fitz).

    1. Separates glued leading Unicode superscript markers before italic affiliation lines (`¹*Text` -> `¹ *Text`).
    2. When visual badge icons adjacent to numeric superscripts cause a VLM to hallucinate a trailing superscript
       letter (`¹ᵇ`, `²ᵇ`), strips the non-PDF letter and emits clean `<sup>digits</sup>` ONLY when the born-digital
       PDF char/word stream contains matching small-font numeric superscripts and ZERO superscripts ending in that letter.
    """
    if not ir.is_digital_pdf:
        return 0
    fixed = separate_leading_superscript_italics_a2(regions)

    all_txt = "\n".join(str(r.get("content") or "") for r in regions if str(r.get("category") or "").lower() != "chart")
    # Separate leading elevated superscript affiliation digits fused onto capitalized words (`1Dept`, `2Lab`)
    # strictly verified by `ir.lines` character font_size & baseline elevation!
    if ir.tounicode_clean and not ir.is_garbled_text and ir.lines:
        lead_sup_pairs: list[tuple[str, str, tuple[float, float, float, float]]] = []
        for ln in ir.lines:
            lch = [c for c in ln.chars if c.ch and not c.ch.isspace()]
            if len(lch) < 4:
                continue
            # 1-2 leading digits with clearly smaller font size and elevated baseline vs next uppercase letter
            d_end = 0
            while d_end < min(2, len(lch) - 2) and lch[d_end].ch.isdigit():
                d_end += 1
            if d_end == 0:
                continue
            nxt = lch[d_end]
            if not (nxt.ch.isalpha() and nxt.ch.isupper()):
                continue
            d_fs = max(c.font_size for c in lch[:d_end])
            n_fs = nxt.font_size
            n_h = max(3.0, nxt.bbox[3] - nxt.bbox[1])
            d_y1 = max(c.bbox[3] for c in lch[:d_end])
            if d_fs > 0 and n_fs > 0 and d_fs <= 0.80 * n_fs and d_y1 <= nxt.bbox[3] - 0.18 * n_h:
                dig_s = "".join(c.ch for c in lch[:d_end])
                # extract first word after dig_s from ln.text
                lt = ln.text.strip()
                if lt.startswith(dig_s):
                    rest_w = lt[len(dig_s):].split()[0] if lt[len(dig_s):].split() else ""
                    if len(rest_w) >= 2 and rest_w[0].isupper():
                        lead_sup_pairs.append((dig_s, rest_w, ln.bbox))
        if len(lead_sup_pairs) >= 2:
            for dig_s, rest_w, lbb in lead_sup_pairs:
                glued = dig_s + rest_w
                for reg in regions:
                    cat = str(reg.get("category") or "").lower()
                    if cat in ("chart", "table", "image"):
                        continue
                    c = str(reg.get("content") or "")
                    if glued not in c:
                        continue
                    rb = reg.get("bbox")
                    if isinstance(rb, (list, tuple)) and len(rb) == 4:
                        if not _box_contains_center((float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3])), lbb, pad=30.0):
                            continue
                    c2 = re.sub(rf"(?m)(^|[\n\s]){re.escape(glued)}\b", rf"\1<sup>{dig_s}</sup> {rest_w}", c, count=1)
                    if c2 != c:
                        reg["content"] = c2
                        fixed += 1
                        break

    hits = _SUP_NUM_LET_RE.findall(all_txt)
    if len(hits) < 2:
        return fixed

    num_sups, end_lets = _collect_ir_numeric_sups(ir)
    if not num_sups:
        return fixed

    bad_lets: set[str] = set()
    for nums, let in hits:
        ascii_l = "".join(_SUP_LET_MAP.get(ch, "") for ch in let)
        ascii_n = nums.translate(_SUP_DIG_MAP)
        parts = [p for p in ascii_n.split(",") if p]
        if (
            len(ascii_l) == len(let)
            and ascii_l
            and (ascii_l[-1] not in end_lets and (len(ascii_l) == 1 or ascii_l[0] not in end_lets))
            and (ascii_n in num_sups or any(p in num_sups for p in parts))
        ):
            bad_lets.add(let)
    if not bad_lets:
        return fixed

    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat in ("chart", "table", "image"):
            continue
        c = str(reg.get("content") or "")
        if not _SUP_NUM_LET_RE.search(c):
            continue

        def _repl_let(m: re.Match[str]) -> str:
            nonlocal fixed
            nums, let = m.group(1), m.group(2)
            digs = nums.translate(_SUP_DIG_MAP)
            parts = [p for p in digs.split(",") if p]
            if let in bad_lets and (digs in num_sups or any(p in num_sups for p in parts)):
                fixed += 1
                return f"<sup>{digs}</sup>"
            return m.group(0)

        c2 = _SUP_NUM_LET_RE.sub(_repl_let, c)
        if c2 != c:
            def _repl_only(m: re.Match[str]) -> str:
                digs = m.group(1).translate(_SUP_DIG_MAP)
                parts = [p for p in digs.split(",") if p]
                if digs in num_sups or any(p in num_sups for p in parts):
                    return f"<sup>{digs}</sup>"
                return m.group(0)

            c2 = _SUP_NUM_ONLY_RE.sub(_repl_only, c2)
            reg["content"] = c2
    return fixed


# ---------------------------------------------------------------------------
# Universal ISO-32000 Bidirectional Neuro-Symbolic Prose Grounder + Clean
# Non-Latin Unicode Grounding + Multi-Paragraph BBox Splitter & Tightener
# (100% Apache-2.0 `pypdfium2` `PdfPageIR`, zero fitz, zero subset routing)
# ---------------------------------------------------------------------------
_NS_PROSE_CATS: frozenset[str] = frozenset(
    {
        "text",
        "paragraph_title",
        "doc_title",
        "heading",
        "title",
        "header",
        "footer",
        "footnote",
        "figure_title",
        "caption",
        "aside_text",
        "list_item",
        "abstract",
    }
)
_NS_MD_PRE_RE = re.compile(r'^(?:[*_~`\[\(\{"\'“‘«]|<(?:u|s|del|sub|sup)(?:\s[^>]*)?>)+')
_NS_MD_SUF_RE = re.compile(r'(?:[*_~`\]\)\}"\'”’».,;:!?]|</(?:u|s|del|sub|sup)>)+$')
_NS_HAS_DIGIT_RE = re.compile(r"\d")
_NS_WS_TOKEN_RE = re.compile(r"(\S+|\s+)")
_NS_LIG_RE = re.compile(r"(?:ffi|ffl|fi|fl|ff|ft)", re.IGNORECASE)
_NS_BAD_PDF_CHARS = frozenset("\ufffd¯´¨¸ˮʼ`^~")
_NS_CURRENCY_CHARS = frozenset("$€£¥₹₽₩₺₴₫₱฿₦¢")
_NS_COSMETIC_TRANS = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "ʼ": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "ˮ": '"',
        "–": "-",
        "—": "-",
        "−": "-",
    }
)


def _ns_has_full_page_scan(ir: PdfPageIR, thresh: float = 0.85) -> bool:
    for im in ir.images:
        cov = max(0.0, im.bbox[2] - im.bbox[0]) * max(0.0, im.bbox[3] - im.bbox[1]) / 1_000_000.0
        if cov >= thresh:
            return True
    return False


def _ns_is_clean_pdf_tok(s: str) -> bool:
    if not s:
        return False
    for ch in s:
        cp = ord(ch)
        if ch in _NS_BAD_PDF_CHARS:
            return False
        if 0xE000 <= cp <= 0xF8FF or 0x02B0 <= cp <= 0x02FF or (cp < 32 and ch not in "\t\n\r"):
            return False
    return True


def _ns_strip_accents_lower(s: str) -> str:
    nfd = unicodedata.normalize("NFKD", s.translate(_NS_COSMETIC_TRANS).translate(_EXT_LATIN_FOLD))
    return "".join(c for c in nfd if not unicodedata.combining(c)).lower()


def _ns_char_script(ch: str) -> str:
    cp = ord(ch)
    if (0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "LATIN"
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return "GREEK"
    if 0x0400 <= cp <= 0x052F:
        return "CYRILLIC"
    if 0x0590 <= cp <= 0x06FF:
        return "SEMITIC"
    if 0x0900 <= cp <= 0x0DFF:
        return "INDIC"
    if 0xAC00 <= cp <= 0xD7AF:
        return "HANGUL"
    if 0x3040 <= cp <= 0x9FFF:
        return "CJK"
    return "OTHER"


def _ns_has_mixed_scripts(tok: str) -> bool:
    scripts: set[str] = set()
    for ch in tok:
        o = ord(ch)
        if 0x0041 <= o <= 0x024F:
            scripts.add("lat")
        elif 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
            scripts.add("grk")
        elif 0x0400 <= o <= 0x052F:
            scripts.add("cyr")
        elif 0x0590 <= o <= 0x06FF:
            scripts.add("rtl")
        elif 0x0900 <= o <= 0x0D7F:
            scripts.add("ind")
        elif 0x0E00 <= o <= 0x0E7F:
            scripts.add("tha")
        elif 0x4E00 <= o <= 0x9FFF or 0x3040 <= o <= 0x30FF:
            scripts.add("cjk")
        elif 0xAC00 <= o <= 0xD7AF:
            scripts.add("kor")
    return len(scripts) >= 2

def _ns_has_non_latin(s: str) -> bool:
    return any(ch.isalpha() and ord(ch) > 0x024F for ch in s)


def _ns_has_hangul(s: str) -> bool:
    return any(0xAC00 <= ord(ch) <= 0xD7AF for ch in s)


def _ns_split_markup(tok: str) -> tuple[str, str, str]:
    m1 = _NS_MD_PRE_RE.match(tok)
    pref = m1.group(0) if m1 else ""
    rest = tok[len(pref) :]
    m2 = _NS_MD_SUF_RE.search(rest)
    suf = m2.group(0) if m2 else ""
    core = rest[: len(rest) - len(suf)] if suf else rest
    return pref, core, suf


def _ns_is_broken_ligature_pair(v: str, p: str) -> bool:
    vl, pl = v.lower(), p.lower()
    if _NS_LIG_RE.search(vl):
        for lig, repls in (
            ("ffi", ("", "i", "f")),
            ("ffl", ("", "l", "f")),
            ("fi", ("", "i", "f")),
            ("fl", ("", "l", "f")),
            ("ff", ("", "f")),
            ("ft", ("", "t")),
        ):
            if lig in vl:
                for r in repls:
                    if vl.replace(lig, r) == pl:
                        return True
        if len(pl) < len(vl) and not _NS_LIG_RE.search(pl):
            return True
    return False


_NS_SNAKE_IDENT_RE = re.compile(r"^[A-Za-z0-9.]+(?:_[A-Za-z0-9.]+)+$")
_NS_PLAIN_IDENT_RE = re.compile(r"^[A-Za-z0-9.]+$")
_HOMOGLYPH_TO_LATIN = str.maketrans(
    "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧαβγδεζηικμνορτυχαАВЕКМНОРСТХавекмнорстх",
    "ABEZHIKMNOPTYXabgdezhikmnortyxaABEKMHOPCTXabekmhopctx",
)


def _ns_should_snap_1to1(v: str, p: str, strict_anchored: bool) -> bool:
    if not v or not p or v == p:
        return False
    if "~" in v or "<" in v or (">" in v and not _ns_has_non_latin(v)):
        return False
    if not _ns_is_clean_pdf_tok(p):
        return False
    if not any(ch.isalnum() for ch in v) or not any(ch.isalnum() for ch in p):
        return False
    _, p_core, _ = _ns_split_markup(p)
    if not p_core:
        p_core = p
    if not _ns_is_clean_pdf_tok(p_core) or v == p_core:
        return False
    # 100%-precision dotted/plain snake_case underscore recovery
    if _NS_SNAKE_IDENT_RE.match(p_core) and _NS_PLAIN_IDENT_RE.match(v):
        if v.lower() == p_core.replace("_", "").lower():
            return True
    # 100%-precision Latin->Greek/Cyrillic homoglyph acronym/word snap when anchored
    if strict_anchored and _ns_has_non_latin(p_core) and not _ns_has_non_latin(v):
        if v.translate(_HOMOGLYPH_TO_LATIN).lower() == p_core.translate(_HOMOGLYPH_TO_LATIN).lower():
            return True
    # Reject broken PDF double-initial artifacts (e.g. `bBoard`) or mixed-case ToUnicode shift
    if len(p_core) >= 2 and p_core[0].islower() and p_core[1].isupper() and not (len(v) >= 2 and v[0].islower() and v[1].isupper()):
        return False
    # Reject broken-ligature/glyph punctuation injected inside an alphabetic word (e.g. `ofers` -> `o!ers`, `word` -> `word.l`),
    # while allowing legitimate all-caps period abbreviations (e.g. `LLM` -> `LL.M`)
    if all(ch.isalpha() or ch in "-'" for ch in v):
        if any(ch in "!?@#$%^&*_|\\/=+-<>’‘\"" for ch in p_core) and any(ch in "!?@#$%^&*_|\\/=+<>" + "’‘\"" for ch in p_core):
            return False
        if "." in p_core and not p_core.isupper():
            return False
    # Reject broken-font glyph noise corrupting a clean numeric token (e.g. `5.2` -> `’.2`, `6,576` -> `€!6,576`)
    if all(ch.isdigit() or ch in "+-.,/%()$€£¥" for ch in v) and any(ch.isdigit() for ch in v):
        if any(ch in "!?@#&*|\\/<>’‘\"'`" for ch in p_core):
            return False
        if not all(ch.isdigit() or ch in "+-.,/%()$€£¥" for ch in p_core):
            return False
    # Never strip a trailing line-break hyphen from a word (`establish-` -> `establish`)
    if v.endswith(("-", "–")) and p_core.lower() == v[:-1].lower():
        return False
    # Reject broken `ff`/`fi`/`fl` ligature drops truncating an alphabetic word ending in `f` (`cooling-of` -> `cooling-o`)
    if all(ch.isalpha() or ch in "-'" for ch in v) and v.lower().endswith("f") and p_core.lower() == v.lower()[:-1]:
        return False
    if v.translate(_NS_COSMETIC_TRANS) == p_core.translate(_NS_COSMETIC_TRANS):
        return False
    if any(c in _NS_CURRENCY_CHARS for c in v) and not any(c in _NS_CURRENCY_CHARS for c in p_core):
        return False
    # Clean dotted code/module path repair (e.g. truncated class suffix on same dotted prefix)
    if (
        strict_anchored
        and "." in v
        and "." in p_core
        and v.count(".") >= 2
        and v.count(".") == p_core.count(".")
        and re.match(r"^[A-Za-z0-9_.]+$", v)
        and re.match(r"^[A-Za-z0-9_.]+$", p_core)
    ):
        v_head, v_tail = v.rsplit(".", 1)
        p_head, p_tail = p_core.rsplit(".", 1)
        if v_head == p_head and len(v_tail) >= 3 and (
            p_tail.lower().startswith(v_tail.lower())
            or _edit_dist_max(v_tail.lower(), p_tail.lower(), 2) <= 2
        ):
            return True
    if "^" in v or "_" in v:
        return False
    if any(c in _SUPER_CHARS for c in v):
        return False
    if _ns_is_broken_ligature_pair(v, p_core):
        return False
    if _ns_has_hangul(v) and not _ns_has_mixed_scripts(v):
        return False

    vl, pl = v.lower(), p_core.lower()
    if vl == pl:
        if len(v) <= 8 and any((cv == "l" and cp == "I") or (cv == "I" and cp == "l") for cv, cp in zip(v, p_core, strict=False)):
            if not v.islower() and not p_core.islower():
                return True
        return False

    if _ns_has_mixed_scripts(v) and not _ns_has_mixed_scripts(p_core):
        if len(p_core) >= 2 and 0.5 <= len(p_core) / max(1, len(v)) <= 1.8:
            return True

    if _ns_strip_accents_lower(v) == _ns_strip_accents_lower(p_core):
        # Diacritic-preservation guard: never strip or corrupt existing Latin diacritics from VLM (e.g. `à->a` or `à->ä` from OCR layer)
        n_ext_v = sum(1 for c in v if ord(c) > 127)
        n_ext_p = sum(1 for c in p_core if ord(c) > 127)
        if n_ext_v > 0 and n_ext_p <= n_ext_v and not _ns_has_non_latin(p_core):
            return False
        if len(v) == len(p_core) or _ns_has_non_latin(p_core):
            return True

    if "-" in v and "-" not in p_core and any(0x0180 <= ord(ch) <= 0x036F for ch in p_core):
        return False

    if _NS_HAS_DIGIT_RE.search(v) and _NS_HAS_DIGIT_RE.search(p_core):
        if not _has_invalid_alpha_digit_swap(v, p_core):
            if _edit_dist_max(vl, pl, 2) <= 2 and difflib.SequenceMatcher(None, vl, pl).ratio() >= 0.60:
                return True

    # Clean non-Latin (Greek/Cyrillic) strictly-anchored OCR typo rescue (excludes Hangul & mixed-case/ligature noise)
    if (
        strict_anchored
        and (_ns_has_non_latin(v) or _ns_has_non_latin(p_core))
        and not _ns_has_hangul(v)
        and not _ns_has_hangul(p_core)
        and all(ch.isalpha() or ch in "-'.’" for ch in p_core)
    ):
        vl_na, pl_na = _ns_strip_accents_lower(v), _ns_strip_accents_lower(p_core)
        nl_max_ed = 2 if len(vl_na) <= 5 else 3
        nl_ed = _edit_dist_max(vl_na, pl_na, nl_max_ed)
        nl_sim = difflib.SequenceMatcher(None, vl_na, pl_na).ratio()
        if nl_ed <= nl_max_ed and nl_sim >= (0.38 if len(vl_na) <= 4 else 0.55):
            return True
        if _ns_has_non_latin(p_core) and len(pl_na) >= 4 and nl_ed <= 2:
            return True

    max_ed = 1 if len(vl) <= 4 else 2
    ed = _edit_dist_max(vl, pl, max_ed)
    if ed <= max_ed:
        sim = difflib.SequenceMatcher(None, vl, pl).ratio()
        if strict_anchored and sim >= 0.60:
            return True
        if not strict_anchored and (_ns_has_non_latin(v) or _ns_has_non_latin(p_core)) and sim >= 0.72:
            return True
    # Cyrillic intra-script diacritic/variant fold (Kazakh/Ukrainian/etc. exact-length match, zero false positives)
    if (
        len(vl) == len(pl)
        and len(vl) >= 3
        and all(0x0400 <= ord(c) <= 0x052F for c in vl)
        and all(0x0400 <= ord(c) <= 0x052F for c in pl)
    ):
        _cyr_fold = str.maketrans("ғқұүөіңәһєіїґщы", "гкууоинахеиигши")
        if vl.translate(_cyr_fold) == pl.translate(_cyr_fold):
            return True
    if (
        strict_anchored
        and len(vl) >= 7
        and len(pl) >= 7
        and abs(len(vl) - len(pl)) <= 3
        and not (pl in vl or vl in pl)
        and v[0].isupper() == p_core[0].isupper()
        and all(ch.isalpha() or ch in "-'" for ch in v)
        and all(ch.isalpha() or ch in "-'" for ch in p_core)
    ):
        ed3 = _edit_dist_max(vl, pl, 3)
        if ed3 <= 3 and difflib.SequenceMatcher(None, vl, pl).ratio() >= 0.64:
            return True
    return False


def ground_digital_prose_neuro_symbolic_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """100% Apache-2.0 Bidirectional Neuro-Symbolic Prose Token Grounder (`pypdfium2` `ir.words`, zero fitz).

    Safely repairs cross-script OCR hallucinations, missing diacritics, I/l acronym swaps, digit/ID confusions,
    strictly-anchored 1-2 char typos, and mixed-script space-drops while guarding math, currency, ligatures, and Hangul.
    """
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or len(ir.words) < 15:
        return 0
    has_bg_img = _ns_has_full_page_scan(ir, thresh=0.85)
    sample_txt = " ".join(w.text for w in ir.words[:400])
    if "\ufffd" in sample_txt or _has_broken_tounicode_prose(sample_txt):
        return 0
    # Compact digital header/footer stamp grounder on hybrid scans (e.g. court-filing header stamped onto scan)
    if has_bg_img and 6 <= len(ir.words) <= 35:
        ys_st = [w.bbox[1] for w in ir.words]
        y1s_st = [w.bbox[3] for w in ir.words]
        y_lo, y_hi = min(ys_st), max(y1s_st)
        if (y_hi - y_lo) <= 80.0 and (y_hi <= 145.0 or y_lo >= 855.0):
            # Preserve native PDF content-stream order when overlaid stamps share the same y-band (avoid interleaving)
            has_x_overlap = any(
                abs(ir.words[i].bbox[1] - ir.words[j].bbox[1]) <= 6.0
                and min(ir.words[i].bbox[2], ir.words[j].bbox[2]) - max(ir.words[i].bbox[0], ir.words[j].bbox[0]) > 4.0
                for i in range(len(ir.words))
                for j in range(i + 1, len(ir.words))
            )
            st_words = list(ir.words) if has_x_overlap else sorted(ir.words, key=lambda w: (round(w.bbox[1] / 6.0), w.bbox[0]))
            st_text = " ".join(_clean_ligatures(w.text.strip()) for w in st_words if w.text.strip())
            st_toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", st_text)]
            st_set = set(st_toks)
            if len(st_toks) >= 6 and any(any(c.isdigit() for c in t) for t in st_toks):
                stamp_fixed = 0
                for reg in regions:
                    cat_s = str(reg.get("category") or "").lower()
                    if cat_s not in _NS_PROSE_CATS:
                        continue
                    bb_s = reg.get("bbox")
                    txt_s = str(reg.get("content") or "").strip()
                    if not (isinstance(bb_s, (list, tuple)) and len(bb_s) == 4 and txt_s):
                        continue
                    # Region must lie inside the same narrow header/footer stamp band
                    if not (float(bb_s[1]) <= y_lo + 25.0 and float(bb_s[3]) >= y_hi - 25.0 and (float(bb_s[3]) - float(bb_s[1])) <= 110.0):
                        continue
                    v_toks_s = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", txt_s)]
                    if len(v_toks_s) < 4 or len(v_toks_s) > 45:
                        continue
                    shared = len(set(v_toks_s) & st_set)
                    rec_st = sum(1 for t in st_toks if t in set(v_toks_s)) / max(1, len(st_toks))
                    # Only replace when VLM clearly shares the stamp anchors (>=3) yet garbled its digits/tokens (rec < 0.80)
                    if shared >= 3 and rec_st < 0.80 and abs(len(st_text) - len(txt_s)) <= max(90, len(txt_s)):
                        reg["content"] = st_text
                        stamp_fixed += 1
                        break
                if stamp_fixed:
                    return stamp_fixed

    bg_cyr_grk_only = False
    if has_bg_img:
        alphas_s = [c for c in sample_txt if c.isalpha()]
        cyr_grk = sum(1 for c in alphas_s if (0x0370 <= ord(c) <= 0x052F))
        if len(alphas_s) >= 40 and (cyr_grk / len(alphas_s)) >= 0.55:
            bg_cyr_grk_only = True
        else:
            return 0
    pua = sum(1 for ch in sample_txt if 0xE000 <= ord(ch) <= 0xF8FF)
    if pua / max(1, len(sample_txt)) > 0.01:
        return 0

    repaired = 0
    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat not in _NS_PROSE_CATS:
            continue
        bb = reg.get("bbox")
        text = reg.get("content")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4 and isinstance(text, str) and len(text.strip()) >= 8):
            continue
        if "<table" in text.lower() or "$$" in text or "```" in text or "\\frac" in text:
            continue
        # Never run LTR word-aligned SequenceMatcher on RTL (Hebrew/Arabic) prose where PDFium `ir.words` is visual-reversed!
        # For clean born-digital Hebrew prose, apply order-independent unique edit-1 in-region word verification.
        if sum(1 for ch in text if 0x0590 <= ord(ch) <= 0x06FF) >= 6:
            if (not has_bg_img) and sum(1 for ch in text if 0x0590 <= ord(ch) <= 0x05FF) >= 6:
                hx0, hy0, hx1, hy1 = (float(bb[0]) - 20.0, float(bb[1]) - 15.0, float(bb[2]) + 20.0, float(bb[3]) + 15.0)
                h_pw = [
                    w.text.strip(".,;:\"'()[]«»")
                    for w in ir.words
                    if hx0 <= 0.5 * (w.bbox[0] + w.bbox[2]) <= hx1 and hy0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= hy1
                ]
                h_pw_set = {w for w in h_pw if len(w) >= 3 and all(0x0590 <= ord(c) <= 0x05FF for c in w)}
                if len(h_pw_set) >= 3:
                    h_pcs = _NS_WS_TOKEN_RE.findall(text)
                    h_ch = 0
                    for hi_p, hpc in enumerate(h_pcs):
                        if hpc.isspace() or "~" in hpc or "<" in hpc:
                            continue
                        hpre, hcore, hsuf = _ns_split_markup(hpc)
                        if len(hcore) >= 4 and all(0x0590 <= ord(c) <= 0x05FF for c in hcore) and hcore not in h_pw_set:
                            # Skip if hcore is a prefix/substring of an existing PDF word
                            if any(hcore in pw for pw in h_pw_set):
                                continue
                            cands_h = [
                                pw for pw in h_pw_set
                                if abs(len(pw) - len(hcore)) <= 1
                                and _edit_dist_max(hcore, pw, 1) == 1
                                and (pw[0] == hcore[0] or len(hcore) >= 5)
                            ]
                            if len(cands_h) == 1:
                                h_pcs[hi_p] = f"{hpre}{cands_h[0]}{hsuf}"
                                h_ch += 1
                    if h_ch > 0:
                        reg["content"] = "".join(h_pcs)
                        repaired += h_ch
            continue

        reg_h = max(1.0, float(bb[3]) - float(bb[1]))
        ypad = min(8.0, max(2.5, 0.35 * reg_h))
        x0, y0, x1, y1 = (float(bb[0]) - 8.0, float(bb[1]) - ypad, float(bb[2]) + 8.0, float(bb[3]) + ypad)
        sel = [
            (w.bbox[1], w.bbox[0], max(4.0, w.bbox[3] - w.bbox[1]), _clean_ligatures(w.text.strip()), w.bbox[2])
            for w in ir.words
            if x0 <= 0.5 * (w.bbox[0] + w.bbox[2]) <= x1
            and y0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= y1
            and w.text.strip()
            and not (len(w.text.strip()) == 1 and 0xF000 <= ord(w.text.strip()[0]) <= 0xF0FF)
        ]
        if not sel or len(sel) > 2500:
            continue
        sel.sort(key=lambda z: (round(z[0] / 5.0), z[1]))
        # On Cyrillic/Greek bg-scan docs, pre-merge same-line kerning-split PDF subwords that match a VLM word
        if bg_cyr_grk_only and len(sel) >= 4:
            _cf_pre = str.maketrans("ғқұүөіңәһєіїґщы", "гкууоинахеиигши")
            v_folded_set = {
                re.sub(r"[^\w]", "", t.lower()).translate(_cf_pre)
                for t in text.split()
                if len(t) >= 4
            }
            merged_sel: list[tuple[float, float, float, str, float]] = []
            si_m = 0
            while si_m < len(sel):
                if si_m + 1 < len(sel):
                    a_s, b_s = sel[si_m], sel[si_m + 1]
                    if (
                        abs(a_s[0] - b_s[0]) <= max(4.0, a_s[2] * 0.55)
                        and any(0x0400 <= ord(c) <= 0x052F for c in a_s[3])
                        and any(0x0400 <= ord(c) <= 0x052F for c in b_s[3])
                        and a_s[3][-1] not in ".,;:!?»)"
                    ):
                        comb_s = a_s[3] + b_s[3]
                        comb_f = re.sub(r"[^\w]", "", comb_s.lower()).translate(_cf_pre)
                        if len(comb_f) >= 4 and (
                            comb_f in v_folded_set
                            or (len(comb_f) >= 5 and any(len(vf) == len(comb_f) and _edit_dist_max(comb_f, vf, 1) <= 1 for vf in v_folded_set))
                        ):
                            merged_sel.append((a_s[0], a_s[1], max(a_s[2], b_s[2]), comb_s, b_s[4]))
                            si_m += 2
                            continue
                merged_sel.append(sel[si_m])
                si_m += 1
            sel = merged_sel
        # Exclude pure symbol/bullet tokens (e.g. `✓`, `•`, `▪`, `-`) so headings/lists align 1-to-1
        pdf_toks = [(z[3], z[0], z[2], z[1], z[4]) for z in sel if any(ch.isalnum() for ch in z[3])]
        pieces = _NS_WS_TOKEN_RE.findall(text)

        # Wrapped URL grounding (works even on 1-token URL footnotes where line-wraps split `ir.words`)
        if not bg_cyr_grk_only and pdf_toks and (
            "http" in text.lower()
            or "www." in text.lower()
            or ".com/" in text.lower()
            or ".org/" in text.lower()
            or ".edu/" in text.lower()
            or ".gov/" in text.lower()
        ):
            url_changed = 0
            p_raw_list = [z[3] for z in sel]
            for pi_u, pc_u in enumerate(pieces):
                if pc_u.isspace() or len(pc_u) < 16 or "~" in pc_u:
                    continue
                had_u_tag = "<u>" in pc_u.lower() or "</u>" in pc_u.lower()
                if "<" in pc_u and not had_u_tag:
                    continue
                pc_u_clean = re.sub(r"</?u>", "", pc_u, flags=re.IGNORECASE) if had_u_tag else pc_u
                pref_u, core_u, suf_u = _ns_split_markup(pc_u_clean)
                cu_low = core_u.lower()
                if not (
                    cu_low.startswith(("http://", "https://", "www."))
                    or re.search(r"\.(?:com|org|edu|gov|net|io|ca|uk|de|fr)/", cu_low)
                ):
                    continue
                best_url: str | None = None
                best_sim = 0.0
                already_exact = False
                for si_u in range(len(p_raw_list)):
                    p0 = p_raw_list[si_u].lstrip("([{\"'")
                    if len(p0) < 8 or p0[:8].lower() != core_u[:8].lower():
                        continue
                    for ei_u in range(si_u + 1, min(len(p_raw_list), si_u + 5) + 1):
                        if ei_u > si_u + 1 and any(
                            sel[k][0] <= sel[k - 1][0] + 2.0
                            and not (
                                len(core_u) >= 60
                                and (sel[k - 1][3].endswith(("-", "/", "=", "&", "%")) or "&" in sel[k][3] or "%" in sel[k][3])
                            )
                            for k in range(si_u + 1, ei_u)
                        ):
                            break
                        segs = []
                        for k, s in enumerate(p_raw_list[si_u:ei_u], si_u):
                            if k == si_u:
                                s = s.lstrip("([{\"'")
                            if k == ei_u - 1:
                                s = s.rstrip(".,;:)]}\"'")
                            segs.append(s)
                        cands_j = ["".join(segs)]
                        if len(segs) >= 2:
                            j_hyph = segs[0]
                            for sg in segs[1:]:
                                if j_hyph.endswith(("/", "-", "_", "=", "&", "?", "%")) or sg.startswith(("/", "-", "_")):
                                    j_hyph += sg
                                else:
                                    j_hyph += "-" + sg
                            cands_j.append(j_hyph)
                        for cand_u in cands_j:
                            if cand_u == core_u:
                                already_exact = True
                                break
                            if not _ns_is_clean_pdf_tok(cand_u):
                                continue
                            # Never truncate a URL to a strict prefix substring (e.g. `page_doc.html` -> `page`)
                            if cand_u.lower() in core_u.lower() and len(cand_u) < len(core_u):
                                continue
                            long_pfx = len(core_u) >= 60 and len(cand_u) >= 60 and core_u[:40].lower() == cand_u[:40].lower()
                            if len(cand_u) > len(core_u) + 20 and any(sel[k][4] > 995.0 for k in range(si_u, ei_u)):
                                # Trim off-page clipped tail if PDFium text extends past right margin
                                cand_u = cand_u[: len(core_u)]
                            max_lr = 2.20 if long_pfx else 1.30
                            if not (0.80 <= len(cand_u) / max(1, len(core_u)) <= max_lr):
                                continue
                            if core_u.count("_") > cand_u.count("_"):
                                continue
                            if core_u.count("-") > cand_u.count("-") and cand_u.lower() == core_u.lower().replace("-", ""):
                                continue
                            sm_u = difflib.SequenceMatcher(None, core_u.lower(), cand_u.lower()).ratio()
                            min_req = 0.58 if long_pfx else (0.78 if (len(core_u) >= 60 and core_u[:30].lower() == cand_u[:30].lower()) else 0.88)
                            if sm_u >= min_req and sm_u > best_sim:
                                best_sim = sm_u
                                best_url = cand_u
                        if already_exact:
                            break
                    if already_exact:
                        break
                if (not already_exact) and best_url and best_url != core_u:
                    if had_u_tag:
                        pieces[pi_u] = f"{pref_u}<u>{best_url}</u>{suf_u}"
                    else:
                        pieces[pi_u] = f"{pref_u}{best_url}{suf_u}"
                    url_changed += 1
            if url_changed > 0:
                text = "".join(pieces)
                reg["content"] = text
                repaired += url_changed
                pieces = _NS_WS_TOKEN_RE.findall(text)

        if not bg_cyr_grk_only and pdf_toks and ("." in text or "\\" in text):
            # Dotted code-path & backslash-path confusable grounder (runs before short-region sm.ratio gate)
            path_changed = 0
            p_clean_toks = [z[3].strip(".,;:()[]{}'`" + '"') for z in sel]
            for pi_c, pc_c in enumerate(pieces):
                if pc_c.isspace() or len(pc_c) < 8 or "~" in pc_c or "<" in pc_c:
                    continue
                pref_c, core_c, suf_c = _ns_split_markup(pc_c)
                if not core_c:
                    continue
                # (a) Dotted module/class code path (`a.b.c.ClassTrunc` -> `a.b.c.ClassFull`)
                if (
                    core_c.count(".") >= 2
                    and re.match(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){2,}$", core_c)
                ):
                    v_head, v_tail = core_c.rsplit(".", 1)
                    if len(v_tail) >= 3:
                        cands_dot: list[str] = []
                        exact_dot = False
                        for pt_c in p_clean_toks:
                            if pt_c == core_c:
                                exact_dot = True
                                break
                            if pt_c.count(".") == core_c.count(".") and pt_c.startswith(v_head + "."):
                                p_tail = pt_c.rsplit(".", 1)[1]
                                if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", p_tail) and (
                                    (len(p_tail) > len(v_tail) and p_tail.lower().startswith(v_tail.lower()))
                                    or (abs(len(p_tail) - len(v_tail)) <= 2 and _edit_dist_max(v_tail.lower(), p_tail.lower(), 2) <= 2)
                                ):
                                    cands_dot.append(pt_c)
                        if (not exact_dot) and len(set(cands_dot)) == 1:
                            pieces[pi_c] = f"{pref_c}{cands_dot[0]}{suf_c}"
                            path_changed += 1
                            continue
                # (b) Backslash path confusable (`Dir\0123-[Tag]` -> `Dir\O123-[Tag]`)
                if "\\" in core_c:
                    if "\\n" in core_c:
                        left_n, right_n = core_c.split("\\n", 1)
                        if left_n and right_n and any(
                            p_clean_toks[k].endswith(left_n + "\\")
                            and k + 1 < len(p_clean_toks)
                            and p_clean_toks[k + 1].lower() == right_n.lower()
                            for k in range(len(p_clean_toks) - 1)
                        ):
                            pieces[pi_c] = f"{pref_c}{left_n}\\\n{right_n}{suf_c}"
                            path_changed += 1
                            continue
                    exact_bs = core_c in p_clean_toks
                    if not exact_bs:
                        bs_cands = [
                            pt_c for pt_c in p_clean_toks
                            if "\\" in pt_c and len(pt_c) == len(core_c) and _ns_should_snap_1to1(core_c, pt_c, True)
                        ]
                        if len(set(bs_cands)) == 1:
                            pieces[pi_c] = f"{pref_c}{bs_cands[0]}{suf_c}"
                            path_changed += 1
            if path_changed > 0:
                text = "".join(pieces)
                reg["content"] = text
                repaired += path_changed
                pieces = _NS_WS_TOKEN_RE.findall(text)

        # Exact digital degree (`°` U+00B0) vs masculine ordinal (`º` U+00BA) glyph alignment
        if not bg_cyr_grk_only and pdf_toks and ("º" in text or "°" in text):
            p_all_s = " ".join(z[3] for z in sel)
            has_p_deg = bool(re.search(r"\d+°", p_all_s))
            has_p_ord = bool(re.search(r"\d+º", p_all_s))
            new_t = text
            if has_p_deg and not has_p_ord and re.search(r"\d+º", new_t):
                new_t = re.sub(
                    r"(\d+)º",
                    lambda m, _pa=p_all_s: f"{m.group(1)}°" if f"{m.group(1)}°" in _pa else m.group(0),
                    new_t,
                )
            elif has_p_ord and not has_p_deg and re.search(r"\d+°", new_t):
                new_t = re.sub(
                    r"(\d+)°",
                    lambda m, _pa=p_all_s: f"{m.group(1)}º" if f"{m.group(1)}º" in _pa else m.group(0),
                    new_t,
                )
            if new_t != text:
                text = new_t
                reg["content"] = text
                repaired += 1
                pieces = _NS_WS_TOKEN_RE.findall(text)


        if len(pdf_toks) < 3:
            continue

        v_meta: list[tuple[int, str, str, str]] = []
        for i, pc in enumerate(pieces):
            if pc.isspace() or not any(ch.isalnum() for ch in pc):
                continue
            pref, core, suf = _ns_split_markup(pc)
            if core and any(ch.isalnum() for ch in core):
                v_meta.append((i, pref, core, suf))
        if len(v_meta) < 3 or len(v_meta) > 2500:
            continue
        # If a short single-line non-Latin region bbox was clipped on the right edge, extend right margin within column
        if (not bg_cyr_grk_only) and _ns_has_non_latin(text) and reg_h <= 22.0 and len(v_meta) <= 12 and len(pdf_toks) < len(v_meta):
            x1_ext = min(495.0, float(bb[2]) + 160.0) if float(bb[2]) < 490.0 else min(990.0, float(bb[2]) + 160.0)
            sel_ext = [
                (w.bbox[1], w.bbox[0], max(4.0, w.bbox[3] - w.bbox[1]), _clean_ligatures(w.text.strip()), w.bbox[2])
                for w in ir.words
                if x0 <= 0.5 * (w.bbox[0] + w.bbox[2]) <= x1_ext
                and y0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= y1
                and w.text.strip()
                and not (len(w.text.strip()) == 1 and 0xF000 <= ord(w.text.strip()[0]) <= 0xF0FF)
            ]
            if len(sel_ext) > len(sel):
                sel_ext.sort(key=lambda z: (round(z[0] / 5.0), z[1]))
                pdf_toks = [(z[3], z[0], z[2], z[1], z[4]) for z in sel_ext if any(ch.isalnum() for ch in z[3])]

        _cyr_align_fold = str.maketrans("ғқұүөіңәһєіїґщы", "гкууоинахеиигши")
        v_norm = [_ns_strip_accents_lower(x[2]).translate(_cyr_align_fold) for x in v_meta]
        p_cores: list[str] = []
        for raw_p, _, _, _, _ in pdf_toks:
            _, pc, _ = _ns_split_markup(raw_p)
            p_cores.append(pc if pc else raw_p)
        p_norm = [_ns_strip_accents_lower(x).translate(_cyr_align_fold) for x in p_cores]

        sm = difflib.SequenceMatcher(None, v_norm, p_norm, autojunk=False)
        is_nonlat = _ns_has_non_latin(text) or _ns_has_non_latin(" ".join(p_cores[:40]))
        min_sm = 0.42 if (is_nonlat and len(v_meta) <= 12) else (0.50 if is_nonlat else 0.78)
        if sm.ratio() < min_sm:
            continue

        ops = sm.get_opcodes()
        lig_suspects = 0
        for tag, i1, i2, j1, j2 in ops:
            if tag == "replace" and (i2 - i1) == (j2 - j1):
                for k in range(i2 - i1):
                    if _ns_is_broken_ligature_pair(v_meta[i1 + k][2], p_cores[j1 + k]):
                        lig_suspects += 1
        if lig_suspects >= 2:
            continue

        out_pieces = list(pieces)
        changed = 0
        for oi, (tag, i1, i2, j1, j2) in enumerate(ops):
            if tag == "equal":
                for k in range(i2 - i1):
                    p_idx, pref, v_core, suf = v_meta[i1 + k]
                    if ("~" in pieces[p_idx] or "<" in pieces[p_idx] or (">" in pieces[p_idx] and not _ns_has_non_latin(pieces[p_idx]))):
                        continue
                    p_core = p_cores[j1 + k]
                    if (
                        v_core != p_core
                        and not any(c in _SUPER_CHARS for c in v_core)
                        and any(ord(c) > 127 for c in p_core)
                        and (not bg_cyr_grk_only or all((0x0370 <= ord(c) <= 0x052F) or c in "-'" for c in p_core))
                        and _ns_should_snap_1to1(v_core, p_core, True)
                    ):
                        out_pieces[p_idx] = f"{pref}{p_core}{suf}"
                        changed += 1
                continue
            if tag != "replace":
                continue
            left_eq = (ops[oi - 1][2] - ops[oi - 1][1]) if (oi > 0 and ops[oi - 1][0] == "equal") else 0
            right_eq = (ops[oi + 1][2] - ops[oi + 1][1]) if (oi + 1 < len(ops) and ops[oi + 1][0] == "equal") else 0
            left_ok = left_eq >= 1
            right_ok = right_eq >= 1
            boundary_nl_ok = (
                (is_nonlat and ((i1 == 0 and j1 == 0 and right_eq >= 1) or (i2 == len(v_meta) and j2 == len(p_cores) and left_eq >= 1)))
                or ((not is_nonlat) and ((i1 == 0 and j1 == 0 and right_eq >= 2) or (i2 == len(v_meta) and j2 == len(p_cores) and left_eq >= 2)))
            )
            strict_anchored = (left_ok and right_ok) or boundary_nl_ok or (bg_cyr_grk_only and (left_eq >= 2 or right_eq >= 2))
            vn, pn = i2 - i1, j2 - j1
            if vn == pn and (vn <= 4 or (is_nonlat and vn <= 12)):
                for k in range(vn):
                    p_idx, pref, v_core, suf = v_meta[i1 + k]
                    if ("~" in pieces[p_idx] or "<" in pieces[p_idx] or (">" in pieces[p_idx] and not _ns_has_non_latin(pieces[p_idx]))):
                        continue
                    p_core = p_cores[j1 + k]
                    if bg_cyr_grk_only:
                        if not (
                            len(v_core) >= 3
                            and len(p_core) >= 3
                            and abs(len(v_core) - len(p_core)) <= 1
                            and all((0x0370 <= ord(c) <= 0x052F) or c in "-'" for c in p_core)
                            and sum(1 for c in v_core if 0x0370 <= ord(c) <= 0x052F) * 2 >= len(v_core)
                        ):
                            continue
                    if _ns_should_snap_1to1(v_core, p_core, strict_anchored or bg_cyr_grk_only):
                        out_pieces[p_idx] = f"{pref}{p_core}{suf}"
                        changed += 1
            elif (not bg_cyr_grk_only) and strict_anchored and is_nonlat and 1 <= vn <= 3 and vn < pn <= vn + 2:
                v_slice = [v_meta[i1 + k][2] for k in range(vn)]
                p_slice = [p_cores[j1 + k] for k in range(pn)]
                p_is_cyr_grk = all(
                    _ns_is_clean_pdf_tok(pt)
                    and any(0x0370 <= ord(c) <= 0x052F for c in pt)
                    and not _ns_has_mixed_scripts(pt)
                    for pt in p_slice
                )
                if (
                    p_is_cyr_grk
                    and any(_ns_has_mixed_scripts(vt) or any(0x4E00 <= ord(c) <= 0x9FFF for c in vt) for vt in v_slice)
                    and not any("~" in pieces[v_meta[i1 + k][0]] or "<" in pieces[v_meta[i1 + k][0]] for k in range(vn))
                ):
                    p_idx0, pref0, _, _ = v_meta[i1]
                    p_idx_last, _, _, suf_last = v_meta[i2 - 1]
                    out_pieces[p_idx0] = f"{pref0}{' '.join(p_slice)}{suf_last}"
                    for k_clr in range(p_idx0 + 1, p_idx_last + 1):
                        out_pieces[k_clr] = ""
                    changed += 1
            elif (not bg_cyr_grk_only) and strict_anchored and is_nonlat and 2 <= vn <= 3 and pn == 1:
                # Strictly-anchored non-Latin (Greek/Cyrillic) OCR split-word collapse (e.g. stray script char splitting 1 word)
                v_slice = [v_meta[i1 + k][2] for k in range(vn)]
                p_core = p_cores[j1]
                v_join = "".join(v_slice)
                p_is_cg = (
                    _ns_is_clean_pdf_tok(p_core)
                    and len(p_core) >= 4
                    and all((0x0370 <= ord(c) <= 0x052F) or c in "-'" for c in p_core)
                )
                has_foreign_split = any(
                    any((0x0E00 <= ord(c) <= 0x0E7F) or (0x4E00 <= ord(c) <= 0x9FFF) or (0x0041 <= ord(c) <= 0x007A) for c in vt)
                    for vt in v_slice
                )
                if (
                    p_is_cg
                    and abs(len(v_join) - len(p_core)) <= 3
                    and (
                        difflib.SequenceMatcher(None, v_join.lower(), p_core.lower()).ratio() >= 0.55
                        or (has_foreign_split and difflib.SequenceMatcher(None, v_join.lower(), p_core.lower()).ratio() >= 0.35)
                    )
                    and not any("~" in pieces[v_meta[i1 + k][0]] or "<" in pieces[v_meta[i1 + k][0]] for k in range(vn))
                ):
                    p_idx0, pref0, _, _ = v_meta[i1]
                    p_idx_last, _, _, suf_last = v_meta[i2 - 1]
                    out_pieces[p_idx0] = f"{pref0}{p_core}{suf_last}"
                    for k_clr in range(p_idx0 + 1, p_idx_last + 1):
                        out_pieces[k_clr] = ""
                    changed += 1
            elif strict_anchored and vn == 1 and pn == 2:
                p_idx, pref, v_core, suf = v_meta[i1]
                if ("~" in pieces[p_idx] or "<" in pieces[p_idx] or (">" in pieces[p_idx] and not _ns_has_non_latin(pieces[p_idx]))):
                    continue
                p1, p2 = p_cores[j1], p_cores[j1 + 1]
                y1_p, h1_p, y2_p = pdf_toks[j1][1], max(6.0, pdf_toks[j1][2]), pdf_toks[j1 + 1][1]
                x1_p1, x0_p2 = pdf_toks[j1][4], pdf_toks[j1 + 1][3]
                p_cat = p1 + p2
                # Physical-gap-verified exact-concatenation space-drop repair (`IDA-1234` -> `ID A-1234`, `ABXY` -> `AB XY`)
                if (
                    (not bg_cyr_grk_only)
                    and abs(y1_p - y2_p) <= h1_p * 0.55
                    and (x0_p2 - x1_p1) >= max(2.4, h1_p * 0.22)
                    and len(p1) >= 2
                    and len(p2) >= 2
                    and _ns_is_clean_pdf_tok(p1)
                    and _ns_is_clean_pdf_tok(p2)
                    and v_core.lower() == p_cat.lower()
                ):
                    out_pieces[p_idx] = f"{pref}{p1} {p2}{suf}"
                    changed += 1
                    continue
                if (
                    bg_cyr_grk_only
                    and abs(y1_p - y2_p) <= h1_p * 0.75
                    and len(v_core) == len(p_cat)
                    and len(v_core) >= 4
                    and all(0x0400 <= ord(c) <= 0x052F for c in v_core)
                    and all(0x0400 <= ord(c) <= 0x052F for c in p_cat)
                    and v_core.lower().translate(str.maketrans("ғқұүөіңәһєіїґщы", "гкууоинахеиигши"))
                    == p_cat.lower().translate(str.maketrans("ғқұүөіңәһєіїґщы", "гкууоинахеиигши"))
                ):
                    out_pieces[p_idx] = f"{pref}{p_cat}{suf}"
                    changed += 1
                    continue
                if (
                    (_ns_has_mixed_scripts(v_core) or (_ns_has_non_latin(v_core) and len(v_core) >= 8))
                    and abs(y1_p - y2_p) <= h1_p * 0.5
                    and _ns_is_clean_pdf_tok(p1)
                    and _ns_is_clean_pdf_tok(p2)
                    and not p1.endswith(("-", "–", "—"))
                    and p1.isalpha()
                    and p2.isalpha()
                    and len(p1) >= 2
                    and len(p2) >= 2
                    and _ns_strip_accents_lower(v_core) == _ns_strip_accents_lower(p1 + p2)
                ):
                    out_pieces[p_idx] = f"{pref}{p1} {p2}{suf}"
                    changed += 1
            elif strict_anchored and vn == 2 and pn == 1 and is_nonlat:
                p_idx1, pref1, v1_c, suf1 = v_meta[i1]
                p_idx2, pref2, v2_c, suf2 = v_meta[i1 + 1]
                p_one = p_cores[j1]
                if (
                    _ns_has_non_latin(p_one)
                    and not _ns_has_hangul(p_one)
                    and _ns_is_clean_pdf_tok(p_one)
                    and all(ch.isalpha() for ch in p_one)
                    and len(p_one) >= 4
                    and p_idx2 == p_idx1 + 2
                    and pieces[p_idx1 + 1].isspace()
                    and not any(ch in pieces[p_idx1] or ch in pieces[p_idx2] for ch in "~<")
                ):
                    joined_v = _ns_strip_accents_lower(v1_c + v2_c).translate(_HOMOGLYPH_TO_LATIN)
                    norm_p = _ns_strip_accents_lower(p_one).translate(_HOMOGLYPH_TO_LATIN)
                    if _edit_dist_max(joined_v, norm_p, 1) <= 1:
                        out_pieces[p_idx1] = f"{pref1}{p_one}{suf2}"
                        out_pieces[p_idx1 + 1] = ""
                        out_pieces[p_idx2] = ""
                        changed += 1

        if changed > 0:
            reg["content"] = "".join(out_pieces)
            repaired += changed

    # Global region-bounded 100%-precision dotted/plain `snake_case` underscore recovery
    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat not in _NS_PROSE_CATS:
            continue
        bb = reg.get("bbox")
        text = reg.get("content")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4 and isinstance(text, str) and len(text.strip()) >= 8):
            continue
        if "<table" in text.lower() or "$$" in text or "```" in text or "\\frac" in text:
            continue
        x0, y0, x1, y1 = (float(bb[0]) - 12.0, float(bb[1]) - 12.0, float(bb[2]) + 12.0, float(bb[3]) + 12.0)
        reg_pdf_words = [
            _clean_ligatures(w.text.strip())
            for w in ir.words
            if x0 <= 0.5 * (w.bbox[0] + w.bbox[2]) <= x1
            and y0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= y1
            and w.text.strip()
        ]
        if not reg_pdf_words:
            continue
        snake_map: dict[str, set[str]] = {}
        for pw in reg_pdf_words:
            _, pc, _ = _ns_split_markup(pw)
            pc = (pc or pw).strip("(),;:[]")
            if _NS_SNAKE_IDENT_RE.match(pc) and len(pc) >= 6:
                snake_map.setdefault(pc.replace("_", "").lower(), set()).add(pc)
        if not snake_map:
            continue
        pieces2 = _NS_WS_TOKEN_RE.findall(text)
        chg2 = 0
        for idx2, pc2 in enumerate(pieces2):
            if pc2.isspace() or "~" in pc2 or "<" in pc2:
                continue
            pref2, core2, suf2 = _ns_split_markup(pc2)
            if not core2:
                continue
            core_clean = core2.strip("(),;:[]")
            if _NS_PLAIN_IDENT_RE.match(core_clean) and len(core_clean) >= 6:
                cands_sn = snake_map.get(core_clean.lower())
                if cands_sn and len(cands_sn) == 1:
                    tgt_sn = next(iter(cands_sn))
                    if tgt_sn != core_clean:
                        pieces2[idx2] = pc2.replace(core_clean, tgt_sn, 1)
                        chg2 += 1
        if chg2 > 0:
            reg["content"] = "".join(pieces2)
            repaired += chg2

    return repaired


def _is_clean_nonlatin_script_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x0370 <= cp <= 0x03FF)  # Greek
        or (0x0400 <= cp <= 0x04FF)  # Cyrillic
        or (0x0530 <= cp <= 0x058F)  # Armenian
        or (0x0900 <= cp <= 0x09FF)  # Devanagari, Bengali
        or (0x0A80 <= cp <= 0x0D7F)  # Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam (excludes legacy Gurmukhi visual-order sihari)
        or (0x0E00 <= cp <= 0x109F)  # Thai, Lao, Tibetan, Myanmar
        or (0x10A0 <= cp <= 0x10FF)  # Georgian
        or (0x1780 <= cp <= 0x17FF)  # Khmer
    )


_CHEM_HYPHEN_RE = re.compile(r"([A-Za-z0-9]+-)\s+\$([A-Za-z]{1,4})_\{?([A-Za-z0-9]{1,3})\}?\$")
_ISO_SUP_RE = re.compile(r"\$\^\{?(\d{1,3})\}?\$([A-Z][a-z]?)")
_ISO_SUP_IN_RE = re.compile(r"\$\^\{?(\d{1,3})\}?([A-Z][a-z]?)\$")
_NAKED_SUB_RE = re.compile(r"([A-Za-z])\s*\$_\{?(\d{1,3})\}?\$")
_SIMPLE_MULTI_CHEM_RE = re.compile(r"\$((?:[A-Z][a-z]?(?:_\{?\d{1,2}\}?)?){2,6})\$")
_SIMPLE_SUBSUP_RE = re.compile(
    r"\$([A-Za-z][A-Za-z0-9]{0,7})(?:_\{?([A-Za-z0-9+-]{1,4})\}?|\^\{?([A-Za-z0-9+-]{1,4})\}?)\$"
)
_WEIRD_INLINE_SYM_RE = re.compile(r"[=<>!\\\[\]{}^]|(?<=[A-Za-z])[0-9](?=[A-Za-z])")
_MIXED_CID_NONLATIN_RE = re.compile(
    r"(?:[\u0370-\u17FF][A-Za-z0-9()!:;\\\[\]{}<>=]|"
    r"[A-Za-z0-9()!:;\\\[\]{}<>=][\u0370-\u17FF])"
)


def _has_broken_tounicode_prose(text: str) -> bool:
    """Detect legacy CID / Caesar-shifted broken ToUnicode streams."""
    toks = [t for t in text.split() if len(t) >= 2]
    if len(toks) < 4:
        return False
    bad = 0
    for t in toks:
        core = t.strip(".,;:\"'()[]{}!?-")
        if not core:
            continue
        if _MIXED_CID_NONLATIN_RE.search(core):
            bad += 1
            continue
        if any(ch.isalpha() for ch in core) and _WEIRD_INLINE_SYM_RE.search(core):
            if (
                (re.match(r"^[A-Za-z0-9_.\\/\-\[\]:]+$", core) and ("\\" in core or "[" in core))
                or re.match(r"^<[A-Z][A-Za-z0-9_-]*>$", core)
                or re.match(r"^[A-Za-z]+\+[A-Za-z]+$", core)
            ):
                pass
            else:
                bad += 1
                continue
        if len(core) >= 5 and core.isalpha() and core.isascii():
            inner_caps = sum(1 for k in range(1, len(core)) if core[k].isupper() and core[k - 1].islower())
            if inner_caps >= 1 and any(c.islower() for c in core) and not core.isupper():
                if re.match(r"^[a-z]*(?:[A-Z][a-z]{2,})+$", core):
                    pass
                elif inner_caps >= 2 or core[-1].isupper():
                    bad += 1
    return (bad / len(toks)) >= 0.06 or bad >= 3


def normalize_inline_chem_prose(regions: list[dict[str, Any]]) -> int:
    """Clean spurious inline LaTeX chemical/isotope/unit tags (`$CO_2$` -> `CO2`) while preserving `$$...$$` display math."""
    fixed = 0
    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat in ("display_formula", "inline_formula", "algorithm", "chart", "image"):
            continue
        text = str(reg.get("content") or "")
        if "$" not in text or "<table" in text.lower():
            continue
        orig = text
        blocks: list[str] = []

        def _hide(m: re.Match[str], _blks: list[str] = blocks) -> str:
            _blks.append(m.group(0))
            return f"\x00BLK{len(_blks) - 1}\x00"

        t = re.sub(r"\$\$.*?\$\$", _hide, text, flags=re.S)
        t = re.sub(r"\$\s*\\underline\{\\text\{([^{}$]+)\}\}\s*\$", r"<u>\1</u>", t)
        t = re.sub(r"\$\s*\\underline\{\\text\{([^{}$]+)\}\}\^\{([^{}$]+)\}\s*\$", r"<u>\1</u>$^" + "{" + r"\2" + "}$", t)
        t = re.sub(r"\$\s*\\(?:sout|st)\{\\text\{([^{}$]+)\}\}\s*\$", r"~~\1~~", t)
        t = re.sub(r"\b(\d+)\s*\$\^\{?(st|nd|rd|th)\}?\$", r"\1\2", t, flags=re.IGNORECASE)
        t = re.sub(r"\b((?:1[5-9]|20)\d{2})(\d)\s+\$\^\{\2\}\$", r"\1 $^" + "{" + r"\2" + "}$", t)
        t = re.sub(
            r"\$\^\{(\d+(?:,\s*\d+)+(?:,\s*(?:\*|\\dagger|\\ddagger))?)\}\$",
            lambda m: "<sup>" + re.sub(r",\s*", ", ", m.group(1).replace("\\dagger", "†").replace("\\ddagger", "‡")) + "</sup>",
            t,
        )
        t = _CHEM_HYPHEN_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}", t)
        t = _ISO_SUP_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", t)
        t = _ISO_SUP_IN_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", t)
        for _ in range(4):
            t2 = _NAKED_SUB_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", t)
            if t2 == t:
                break
            t = t2

        def _unchem(m: re.Match[str]) -> str:
            inner = m.group(1)
            return re.sub(r"_\{?(\d{1,2})\}?", r"\1", inner) if "_" in inner else m.group(0)

        t = _SIMPLE_MULTI_CHEM_RE.sub(_unchem, t)

        def _unsub(m: re.Match[str]) -> str:
            base, sub, sup = m.group(1), m.group(2), m.group(3)
            idx = sub if sub is not None else sup
            if len(base) >= 2 and idx.isdigit():
                return f"{base}{idx}"
            if base in ("d", "H", "C", "N", "O", "F", "P", "S", "K", "m", "s", "g", "L") and idx.isdigit():
                return f"{base}{idx}"
            return m.group(0)

        t = _SIMPLE_SUBSUP_RE.sub(_unsub, t)
        t = re.sub(r"([,(;]\s) +([A-Za-z0-9])", r"\1\2", t)
        for i, b in enumerate(blocks):
            t = t.replace(f"\x00BLK{i}\x00", b)
        if t != orig:
            reg["content"] = t
            fixed += 1
    return fixed


def ground_clean_nonlatin_regions_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """100% Apache-2.0 ISO-32000 Unicode grounding for clean non-Latin born-digital PDF regions (`pypdfium2` bounded `ir.words`)."""
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or not ir.lines:
        return 0
    if _ns_has_full_page_scan(ir, thresh=0.85):
        return 0
    full_txt = " ".join(ln.text.strip() for ln in ir.lines if ln.text.strip())
    if (
        len(full_txt) < 60
        or "\ufffd" in full_txt
        or any(0xE000 <= ord(c) <= 0xF8FF for c in full_txt)
        or _has_broken_tounicode_prose(full_txt)
    ):
        return 0
    alphas = [c for c in full_txt if c.isalpha()]
    if len(alphas) < 40:
        return 0
    # Exclude Arabic/Farsi RTL scripts (presentation-form glyph splits / custom encodings in PDF streams),
    # while supporting clean born-digital Unicode Hebrew (0x0590..0x05FF) via physical X-descending BiDi char reconstruction!
    arab_cnt = sum(
        1 for c in alphas if (0x0600 <= ord(c) <= 0x06FF) or (0x0750 <= ord(c) <= 0x077F) or (0x08A0 <= ord(c) <= 0x08FF)
    )
    if (arab_cnt / float(len(alphas))) >= 0.20:
        return 0

    heb_cnt = sum(1 for c in alphas if 0x0590 <= ord(c) <= 0x05FF)
    if (heb_cnt / float(len(alphas))) >= 0.45 and any(bool(ln.chars) for ln in ir.lines):
        fixed_heb = 0

        def _is_ltr_num_or_lat(ch: str) -> bool:
            oc = ord(ch)
            return oc < 128 and (ch.isalnum() or ch in ".,-:/%+")

        def _reconstruct_hebrew_line(ln_chars: list[Any], x_lo: float, x_hi: float) -> str:
            chs = [
                c
                for c in ln_chars
                if c.ch
                and not c.ch.isspace()
                and (x_lo - 10.0) <= 0.5 * (c.bbox[0] + c.bbox[2]) <= (x_hi + 10.0)
            ]
            if not chs:
                return ""
            chs.sort(key=lambda c: -c.bbox[0])
            groups: list[list[Any]] = [[chs[0]]]
            for c in chs[1:]:
                prev = groups[-1][-1]
                fs = max(4.0, float(prev.font_size_norm or c.font_size_norm or 10.0))
                gap = float(prev.bbox[0]) - float(c.bbox[2])
                if gap > max(2.2, 0.24 * fs):
                    groups.append([c])
                else:
                    groups[-1].append(c)
            toks_out: list[str] = []
            for grp in groups:
                # Re-sort EVERY maximal LTR (ASCII/digit) sub-run ascending by x0 so embedded numbers like `60` or `04.2022` NEVER reverse!
                parts_tok: list[str] = []
                k_i = 0
                while k_i < len(grp):
                    if _is_ltr_num_or_lat(grp[k_i].ch):
                        k_j = k_i + 1
                        while k_j < len(grp) and _is_ltr_num_or_lat(grp[k_j].ch):
                            k_j += 1
                        sub_ltr = grp[k_i:k_j]
                        if any(c.ch.isalnum() for c in sub_ltr):
                            sub_ltr = sorted(sub_ltr, key=lambda c: c.bbox[0])
                        parts_tok.append("".join(c.ch for c in sub_ltr))
                        k_i = k_j
                    else:
                        parts_tok.append(grp[k_i].ch)
                        k_i += 1
                # Separate Hebrew letters directly adjacent to ASCII digits (no hyphen/slash) so critical numbers are never fused
                tok_str = ""
                for pt in parts_tok:
                    if tok_str and pt:
                        prev_h = 0x0590 <= ord(tok_str[-1]) <= 0x05FF
                        cur_d = pt[0].isdigit()
                        prev_d = tok_str[-1].isdigit()
                        cur_h = 0x0590 <= ord(pt[0]) <= 0x05FF
                        if (prev_h and cur_d) or (prev_d and cur_h):
                            tok_str += " "
                    tok_str += pt
                toks_out.append(tok_str)
            return " ".join(toks_out).strip()

        prose_idxs = [
            i
            for i, r in enumerate(regions)
            if str(r.get("category") or "").lower()
            not in ("table", "chart", "image", "seal", "header_image", "footer_image", "display_formula")
            and isinstance(r.get("bbox"), (list, tuple))
            and len(r["bbox"]) == 4
            and "<table" not in str(r.get("content") or "").lower()
            and "$$" not in str(r.get("content") or "")
        ]
        lines_by_reg: dict[int, list[Any]] = {i: [] for i in prose_idxs}
        for ln in ir.lines:
            if not ln.chars:
                continue
            lcy = 0.5 * (ln.bbox[1] + ln.bbox[3])
            lcx = 0.5 * (ln.bbox[0] + ln.bbox[2])
            best_i: int | None = None
            best_dist = 42.0
            for i in prose_idxs:
                rb = tuple(float(v) for v in regions[i]["bbox"])
                x_ov = min(rb[2], ln.bbox[2]) - max(rb[0], ln.bbox[0])
                if x_ov < -35.0:
                    continue
                if rb[1] - 4.0 <= lcy <= rb[3] + 4.0:
                    dy = 0.0
                else:
                    dy = min(abs(lcy - rb[1]), abs(lcy - rb[3]))
                dx_pen = 0.0 if (rb[0] - 12.0 <= lcx <= rb[2] + 12.0) else 5.0
                d_tot = dy + dx_pen
                if d_tot < best_dist:
                    best_dist = d_tot
                    best_i = i
            if best_i is not None:
                lines_by_reg[best_i].append(ln)

        for i in prose_idxs:
            reg = regions[i]
            rlines = lines_by_reg.get(i) or []
            if not rlines:
                continue
            rlines.sort(key=lambda ln: ln.bbox[1])
            rb = tuple(float(v) for v in reg["bbox"])
            same_y_other = any(
                j != i
                and min(float(regions[j]["bbox"][3]), rb[3]) - max(float(regions[j]["bbox"][1]), rb[1]) > 2.0
                for j in prose_idxs
            )
            x_lo, x_hi = (rb[0], rb[2]) if same_y_other else (0.0, 1000.0)
            rec_lines = [s for ln in rlines if (s := _reconstruct_hebrew_line(ln.chars, x_lo, x_hi))]
            if not rec_lines:
                continue
            ptxt = "\n".join(rec_lines).strip()
            p_alphas = [c for c in ptxt if c.isalpha()]
            if len(p_alphas) < 3 or (sum(1 for c in p_alphas if 0x0590 <= ord(c) <= 0x05FF) / float(len(p_alphas))) < 0.50:
                continue
            vtxt = str(reg.get("content") or "")
            m_hdr = re.match(r"^(#{1,6}\s+)", vtxt)
            hdr = m_hdr.group(1) if m_hdr else ""
            v_body = vtxt[len(hdr) :].strip()
            if not v_body:
                continue
            is_bold = v_body.startswith("**") and v_body.endswith("**") and len(v_body) > 4
            v_plain = v_body[2:-2].strip() if is_bold else v_body
            if len(v_plain) >= 6 and not (0.40 <= (len(ptxt) / max(1, len(v_plain))) <= 2.8):
                continue
            v_acrs = set(re.findall(r"\b[A-Z]{2,6}\b", v_plain))
            if v_acrs:
                def _fix_rev_acr(m_a: re.Match[str], _va: set[str] = v_acrs) -> str:
                    tk = m_a.group(0)
                    if tk not in _va:
                        if tk[::-1] in _va:
                            return tk[::-1]
                        cands_r = [va for va in _va if len(va) == len(tk) and _edit_dist_max(tk[::-1], va, 1) <= 1]
                        if len(cands_r) == 1:
                            return cands_r[0]
                    return tk
                ptxt = re.sub(r"\b[A-Z]{2,6}\b", _fix_rev_acr, ptxt)
            vc = Counter(c for c in v_plain if 0x0590 <= ord(c) <= 0x05FF)
            pc = Counter(c for c in ptxt if 0x0590 <= ord(c) <= 0x05FF)
            ov = sum((vc & pc).values()) / max(1.0, float(sum(pc.values())))
            sim = difflib.SequenceMatcher(None, v_plain, ptxt).ratio()
            if ov >= 0.42 and (sim < 0.92 or (sim < 0.995 and vc != pc)):
                reg["content"] = f"{hdr}**{ptxt}**" if is_bold else f"{hdr}{ptxt}"
                fixed_heb += 1
        return fixed_heb
    nl_share = sum(1 for c in alphas if _is_clean_nonlatin_script_char(c)) / float(len(alphas))
    if nl_share < 0.45:
        return 0

    fixed = 0
    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat in ("table", "chart", "image", "seal", "header_image", "footer_image", "display_formula"):
            continue
        bb = reg.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        rb = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        # Build physical text strictly from horizontally-bounded `ir.words` inside `rb` (NEVER cross-column `ir.lines`!)
        if ir.words:
            reg_words = [
                w
                for w in ir.words
                if (rb[0] - 2.0) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (rb[2] + 2.0)
                and (rb[1] - 2.0) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (rb[3] + 2.0)
                and w.bbox[0] >= (rb[0] - 10.0)
                and w.bbox[2] <= (rb[2] + 10.0)
                and w.text.strip()
            ]
            if not reg_words:
                continue
            reg_words.sort(key=lambda w: (round(0.5 * (w.bbox[1] + w.bbox[3]) / 6.0), w.bbox[0]))
            ptxt = " ".join(w.text.strip() for w in reg_words).strip()
        else:
            rlines = [
                ln
                for ln in ir.lines
                if (rb[0] - 1.5) <= 0.5 * (ln.bbox[0] + ln.bbox[2]) <= (rb[2] + 1.5)
                and (rb[1] - 1.5) <= 0.5 * (ln.bbox[1] + ln.bbox[3]) <= (rb[3] + 1.5)
                and ln.bbox[0] >= (rb[0] - 10.0)
                and ln.bbox[2] <= (rb[2] + 10.0)
                and ln.text.strip()
            ]
            if not rlines:
                continue
            rlines.sort(key=lambda ln: (round(ln.bbox[1] / 6.0), ln.bbox[0]))
            ptxt = " ".join(" ".join(ln.text.split()) for ln in rlines).strip()
        if len(ptxt) < 10 or _has_broken_tounicode_prose(ptxt):
            continue
        p_alphas = [c for c in ptxt if c.isalpha()]
        if len(p_alphas) < 8 or (sum(1 for c in p_alphas if _is_clean_nonlatin_script_char(c)) / float(len(p_alphas))) < 0.40:
            continue
        vtxt = str(reg.get("content") or "")
        if "<table" in vtxt.lower() or "$$" in vtxt:
            continue
        m_hdr = re.match(r"^(#{1,6}\s+)", vtxt)
        hdr = m_hdr.group(1) if m_hdr else ""
        v_body = vtxt[len(hdr) :].strip()
        if not v_body:
            continue
        # Only replace when VLM actually corrupted the non-Latin script (never overwrite already-clean Cyrillic/Indic!)
        v_alphas = [c for c in v_body if c.isalpha()]
        v_nl_share = (
            sum(1 for c in v_alphas if _is_clean_nonlatin_script_char(c)) / len(v_alphas)
            if v_alphas
            else 0.0
        )
        sim = difflib.SequenceMatcher(None, v_body, ptxt).ratio()
        if v_nl_share >= 0.60 and sim >= 0.55:
            continue
        if len(v_body) >= 8 and not (0.45 <= (len(ptxt) / max(1, len(v_body))) <= 2.2):
            continue
        if sim < 0.90:
            reg["content"] = hdr + ptxt
            fixed += 1
    return fixed


_LT_TOK_RE = re.compile(r"[0-9A-Za-z\u00C0-\u024F\u4E00-\u9FFF]+")
_LT_TIGHTEN_CATS: frozenset[str] = frozenset(
    {
        "header",
        "footer",
        "doc_title",
        "paragraph_title",
        "heading",
        "text",
        "list",
        "list_item",
        "caption",
        "footnote",
        "aside_text",
        "number",
        "table",
    }
)


def _lt_toks(s: str) -> list[str]:
    return [t.lower() for t in _LT_TOK_RE.findall(_TAG_STRIP_RE.sub(" ", s))]


def tighten_layout_bboxes_words_a2(
    regions: list[dict[str, Any]],
    ir: PdfPageIR,
    *,
    max_ratio: float = 0.82,
) -> int:
    """100% Apache-2.0 Pure PDF-Word Layout BBox Tightener (`pypdfium2` `ir.words`, ZERO text mutation)."""
    if not ir.is_digital_pdf or ir.is_garbled_text or len(ir.words) < 15 or ir.auto_derotate_cw != 0:
        return 0
    if _ns_has_full_page_scan(ir, thresh=0.75):
        return 0

    words_1000: list[tuple[float, float, float, float, str]] = []
    for w in ir.words:
        wb = w.ink_bbox if w.ink_bbox is not None else w.bbox
        for tk in _LT_TOK_RE.findall(w.text):
            words_1000.append((wb[0], wb[1], wb[2], wb[3], tk.lower()))
    if len(words_1000) < 15:
        return 0

    tightened = 0
    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat not in _LT_TIGHTEN_CATS:
            continue
        bb = reg.get("bbox")
        txt = str(reg.get("content") or "")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        rtoks = _lt_toks(txt)
        if len(rtoks) < 2 or (cat == "table" and len(rtoks) < 10):
            continue
        x0, y0, x1, y1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        rset = set(rtoks)
        in_w = [
            w
            for w in words_1000
            if (x0 - 10.0) <= 0.5 * (w[0] + w[2]) <= (x1 + 10.0)
            and (y0 - 10.0) <= 0.5 * (w[1] + w[3]) <= (y1 + 10.0)
            and w[4] in rset
        ]
        if not in_w:
            continue
        hit_set = {w[4] for w in in_w}
        if (len(hit_set & rset) / max(1, len(rset))) < 0.72:
            continue
        pbb = [
            round(min(w[0] for w in in_w), 2),
            round(min(w[1] for w in in_w), 2),
            round(max(w[2] for w in in_w), 2),
            round(max(w[3] for w in in_w), 2),
        ]
        v_area = max(1.0, (x1 - x0) * (y1 - y0))
        p_area = max(1.0, (pbb[2] - pbb[0]) * (pbb[3] - pbb[1]))
        ratio = p_area / v_area
        if (
            0.15 <= ratio <= max_ratio
            and pbb[0] >= x0 - 8.0
            and pbb[1] >= y0 - 8.0
            and pbb[2] <= x1 + 8.0
            and pbb[3] <= y1 + 8.0
        ):
            reg["bbox"] = pbb
            tightened += 1
    return tightened
