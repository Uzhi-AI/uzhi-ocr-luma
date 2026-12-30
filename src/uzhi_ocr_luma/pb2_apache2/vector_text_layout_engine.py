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


def _fold_ascii_lower(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", _clean_ligatures(s))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _is_clean_phys_token(t: str) -> bool:
    if not t:
        return False
    for ch in t:
        oc = ord(ch)
        if ch == "\ufffd" or (0xE000 <= oc <= 0xF8FF):
            return False
        if 0x0180 <= oc <= 0x024F and not (0x0218 <= oc <= 0x021B):
            return False
    return True


def _has_weird_cmap_artifact(vt: str, pt: str) -> bool:
    if len(vt) >= 3 and len(pt) >= 3:
        if not any(c.isupper() for c in vt[1:]) and any(c.isupper() for c in pt[1:]):
            return True
    if vt[0].isupper() and pt[0].islower() and pt == vt[1:]:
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
        if area_frac < 0.42:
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
        # Allow pure 2-col TOC (col 0 = prose, col 1 = monotonically non-decreasing >=3-digit page/section numbers)
        # OR 2-col prose (<15% numeric overall), while strictly protecting data tables & tax forms
        col0_vals = [r[0] for r in rows if len(r) >= 1 and r[0]]
        col1_vals = [r[1] for r in rows if len(r) >= 2 and r[1]]
        num_frac = sum(1 for c in nonempty if _NUMERIC_CELL_UNBOX_RE.match(c)) / float(len(nonempty))
        col1_nums = [int(c) for c in col1_vals if re.fullmatch(r"\d{3,6}", c)]
        is_toc_2col = (
            len(col0_vals) >= 8
            and len(col1_vals) == len(rows)
            and len(col1_nums) >= int(len(rows) * 0.85)
            and all(col1_nums[i] <= col1_nums[i + 1] for i in range(len(col1_nums) - 1))
            and (sum(1 for c in col0_vals if len(c.split()) >= 2 and not _NUMERIC_CELL_UNBOX_RE.match(c)) / len(col0_vals)) >= 0.70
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
        c = str(r.get("content") or "")
        if cat in ("chart", "table") or r.get("chart_json") or "<table" in c.lower():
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
        if not _is_clean_phys_token(text_body):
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
                        if any(ord(c) > 127 for c in pt) and not any(ord(c) > 127 for c in vt_nfc):
                            if len(vt_nfc) == len(pt) and vt_nfc.isupper() == pt.isupper() and vt_nfc[0].isupper() == pt[0].isupper():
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
                    if s0 > 0 and content[s0 - 1] in (bslash, "/"):
                        continue
                    ed = _edit_dist_max(vt, pt, max_d=2)
                    if ed == 1 and (left_eq and right_eq or len(vt) >= 3):
                        do_fix = True
                    elif ed == 2 and left_eq and right_eq and len(vt) >= 6 and len(pt) >= 6:
                        do_fix = True
                elif (not page_alpha_cmap_dirty) and (not has_d_v) and (not has_d_p) and left_eq and right_eq:
                    if _is_nonlatin_eu_token(pt) and len(pt) >= 3 and len(vt) >= 3:
                        vt_mixed = any("a" <= c.lower() <= "z" for c in vt) and any(ord(c) >= 0x0370 for c in vt)
                        ed = _edit_dist_max(vf, pf, max_d=3)
                        if vt_mixed or ed <= 2 or (len(pt) >= 7 and ed <= 3):
                            do_fix = True
                    elif len(vt) >= 4 and len(pt) >= 4:
                        if all(ch.isalpha() or ch in "-'" for ch in vt) and all(ch.isalpha() or ch in "-'" for ch in pt):
                            if ("-" in vt) and ("-" not in pt):
                                continue
                            if vt[0].isupper() != pt[0].isupper():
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

    return repaired
