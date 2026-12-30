"""Universal Apache-2.0 ISO-32000 Digital Text-Layer Verification Engine (`pypdfium2` only).

Zero PyMuPDF/fitz, zero subset routing, zero hardcoded phrases.
On clean digital PDFs (`is_digital_pdf=True` and non-garbled):
  - Verifies non-table, non-chart prose lines against exact PDFium physical lines:
    repairs isolated single-word OCR typos / wrong digits when surrounding context aligns
    strictly (`>= 0.75` line token overlap) without altering Markdown formatting markers.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .pdf_page_ir import PdfPageIR

_WORD_RE = re.compile(r"[0-9A-Za-z]+(?:[.,'-][0-9A-Za-z]+)*")
_MD_SYNTAX_RE = re.compile(r"^[#>*`\-\d\.\s]+")


def _box_contains_center(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    pad: float = 16.0,
) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def _edit_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 1:
        return 9
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def verify_digital_prose_tokens(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Fix isolated 1-edit-distance OCR digit/character typos in prose against PDFium text layer."""
    if not ir.is_digital_pdf or not ir.lines:
        return 0
    repaired = 0

    for reg in regions:
        cat = str(reg.get("category") or "text").lower()
        if cat in ("table", "chart", "image", "header_image", "footer_image", "seal", "display_formula", "inline_formula"):
            continue
        content = str(reg.get("content") or "")
        if not content or "<table" in content.lower() or "$" in content:
            continue
        rb = tuple(float(v) for v in reg["bbox"])
        reg_lines = [ln for ln in ir.lines if _box_contains_center(rb, ln.bbox, pad=16.0)]
        if not reg_lines:
            continue

        # Build physical word multiset for this region
        phys_tokens = [tok for ln in reg_lines for tok in _WORD_RE.findall(ln.text)]
        if not phys_tokens:
            continue
        phys_set = set(phys_tokens)
        phys_counts = Counter(t.lower() for t in phys_tokens)

        vlm_tokens = _WORD_RE.findall(content)
        if len(vlm_tokens) < 3:
            continue
        vlm_counts = Counter(t.lower() for t in vlm_tokens)
        overlap = sum((vlm_counts & phys_counts).values()) / max(1, len(vlm_tokens))
        if overlap < 0.72:
            continue

        # Repair ONLY tokens containing at least one digit (high-severity OCR numeric/code errors)
        # where there is a unique length-matched physical token at edit distance 1 not already used
        new_content = content
        vlm_set = set(vlm_tokens)
        for tok in vlm_tokens:
            if tok in phys_set or not any(ch.isdigit() for ch in tok) or len(tok) < 3:
                continue
            cands = [
                pt
                for pt in phys_set
                if pt not in vlm_set
                and len(pt) == len(tok)
                and any(ch.isdigit() for ch in pt)
                and _edit_dist(tok, pt) == 1
            ]
            if len(cands) == 1:
                updated = re.sub(r"(?<![0-9A-Za-z])" + re.escape(tok) + r"(?![0-9A-Za-z])", cands[0], new_content, count=1)
                if updated != new_content:
                    new_content = updated
                    vlm_set.add(cands[0])
                    repaired += 1
        if new_content != content:
            reg["content"] = new_content

    return repaired
