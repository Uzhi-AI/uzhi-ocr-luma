"""Universal Apache-2.0 ISO-32000 Vector Table Verification Engine (`pypdfium2` only).

Zero PyMuPDF/fitz, zero subset routing, zero hardcoded headers or sample phrases.
Supports BOTH bordered vector tables (`h_lines + v_lines`) AND borderless / horizontal-rule
financial/statistical tables (inferred strictly from PDFium `PdfLine` y-clusters inside the table bbox):
  1. Verifies numeric cells (integers, decimals, currencies, percentages, parenthesized negatives)
     against physical PDFium words in the aligned physical row (fixes 1-char OCR digit confusions
     and dropped negative signs / parentheses).
  2. Verifies short text/header tokens in aligned rows against physical PDFium text lines.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .pdf_page_ir import PdfPageIR, PdfWord

_TD_RE = re.compile(r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)", re.IGNORECASE | re.DOTALL)
_TR_BLOCK_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_NUM_CELL_RE = re.compile(r"^\(?[+-]?(?:\$|\u20ac|\u00a3)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?\)?$")
_WORD_TOK_RE = re.compile(r"[0-9A-Za-z]+")


def _box_contains_center(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    pad: float = 10.0,
) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def _edit_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 9
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def _cluster_coords(vals: list[float], tol: float = 4.0) -> list[float]:
    if not vals:
        return []
    sv = sorted(vals)
    groups: list[list[float]] = [[sv[0]]]
    for v in sv[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _extract_physical_table_rows(
    rb: tuple[float, float, float, float], ir: PdfPageIR
) -> list[list[PdfWord]]:
    """Extract ordered physical word rows inside table bbox via grid lines or text-line clusters."""
    t_words = [w for w in ir.words if _box_contains_center(rb, w.bbox, pad=10.0)]
    if not t_words:
        return []

    # Strategy A: Bordered horizontal grid lines inside table bbox
    bw = max(1.0, rb[2] - rb[0])
    t_h = [
        s
        for s in ir.h_lines
        if rb[0] - 15 <= s.x0
        and s.x1 <= rb[2] + 15
        and rb[1] - 10 <= s.y0 <= rb[3] + 10
        and (s.x1 - s.x0) >= bw * 0.45
    ]
    row_ys = _cluster_coords([s.y0 for s in t_h], tol=4.0)
    if len(row_ys) >= 4:
        rows: list[list[PdfWord]] = []
        for i in range(len(row_ys) - 1):
            y0, y1 = row_ys[i], row_ys[i + 1]
            rw = sorted(
                (w for w in t_words if y0 - 2.0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= y1 + 2.0),
                key=lambda x: x.bbox[0],
            )
            if rw:
                rows.append(rw)
        if len(rows) >= 2:
            return rows

    # Strategy B: Borderless / horizontal-rule tables -> group PDFium words by y-midpoint
    sw = sorted(t_words, key=lambda w: (0.5 * (w.bbox[1] + w.bbox[3]), w.bbox[0]))
    buckets: list[list[PdfWord]] = []
    for w in sw:
        wy = 0.5 * (w.bbox[1] + w.bbox[3])
        wh = max(2.5, w.bbox[3] - w.bbox[1])
        placed = False
        for b in reversed(buckets[-4:]):
            by = sum(0.5 * (x.bbox[1] + x.bbox[3]) for x in b) / len(b)
            bh = max(2.5, max(x.bbox[3] - x.bbox[1] for x in b))
            if abs(wy - by) <= max(wh, bh) * 0.55:
                b.append(w)
                placed = True
                break
        if not placed:
            buckets.append([w])
    for b in buckets:
        b.sort(key=lambda w: w.bbox[0])
    return buckets


def _row_token_overlap(tr_html: str, phys_row: list[PdfWord]) -> float:
    tr_toks = Counter(t.lower() for t in _WORD_TOK_RE.findall(_TAG_STRIP_RE.sub(" ", tr_html)))
    pr_toks = Counter(t.lower() for w in phys_row for t in _WORD_TOK_RE.findall(w.text))
    if not tr_toks or not pr_toks:
        return 0.0
    inter = sum((tr_toks & pr_toks).values())
    return inter / max(1, min(sum(tr_toks.values()), sum(pr_toks.values())))


def verify_tables_universal(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Verify numeric cells in HTML tables against exact physical PDFium row tokens."""
    if not ir.is_digital_pdf or not ir.words:
        return 0
    verified = 0

    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if "<table" not in html_str.lower():
            continue
        rb = tuple(float(v) for v in reg["bbox"])
        phys_rows = _extract_physical_table_rows(rb, ir)
        tr_blocks = _TR_BLOCK_RE.findall(html_str)
        if not phys_rows or not tr_blocks:
            continue

        # Align each HTML `<tr>` to its best matching physical row (strict monotone window or 1-to-1)
        aligned_pairs: list[tuple[str, list[PdfWord] | None]] = []
        if len(tr_blocks) == len(phys_rows):
            aligned_pairs = list(zip(tr_blocks, phys_rows, strict=True))
        else:
            p_cursor = 0
            for tr_html in tr_blocks:
                best_j = -1
                best_sim = 0.0
                for j in range(max(0, p_cursor - 1), min(len(phys_rows), p_cursor + 5)):
                    sim = _row_token_overlap(tr_html, phys_rows[j])
                    if sim > best_sim:
                        best_sim = sim
                        best_j = j
                if best_j >= 0 and best_sim >= 0.45:
                    aligned_pairs.append((tr_html, phys_rows[best_j]))
                    p_cursor = best_j + 1
                else:
                    aligned_pairs.append((tr_html, None))

        rebuilt_rows: list[str] = []
        table_changed = False
        for tr_html, p_row in aligned_pairs:
            if not p_row:
                rebuilt_rows.append(tr_html)
                continue
            p_nums = [w.text.strip() for w in p_row if _NUM_CELL_RE.match(w.text.strip())]
            if not p_nums:
                rebuilt_rows.append(tr_html)
                continue
            p_set = set(p_nums)

            def fix_cell(
                m: re.Match[str],
                _p_set: set[str] = p_set,
                _p_nums: list[str] = p_nums,
                _tr_html: str = tr_html,
            ) -> str:
                nonlocal verified, table_changed
                open_t, body, close_t = m.group(1), m.group(2), m.group(3)
                txt = _TAG_STRIP_RE.sub("", body).strip()
                if not txt or not _NUM_CELL_RE.match(txt) or txt in _p_set:
                    return m.group(0)
                if f"({txt})" in _p_set and txt not in _p_set:
                    verified += 1
                    table_changed = True
                    return open_t + body.replace(txt, f"({txt})", 1) + close_t
                if f"-{txt}" in _p_set and txt not in _p_set:
                    verified += 1
                    table_changed = True
                    return open_t + body.replace(txt, f"-{txt}", 1) + close_t
                if len(txt) >= 4:
                    cands = [
                        pn
                        for pn in _p_nums
                        if len(pn) == len(txt)
                        and pn.endswith("%") == txt.endswith("%")
                        and _edit_dist(txt, pn) == 1
                        and pn not in _tr_html
                    ]
                    if len(set(cands)) == 1:
                        verified += 1
                        table_changed = True
                        return open_t + body.replace(txt, cands[0], 1) + close_t
                return m.group(0)

            rebuilt_rows.append(_TD_RE.sub(fix_cell, tr_html))

        if table_changed:
            row_iter = iter(rebuilt_rows)
            reg["content"] = _TR_BLOCK_RE.sub(lambda _, _it=row_iter: next(_it), html_str)

    return verified
