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

import html as _html
import re
import statistics as _statistics
from collections import Counter
from dataclasses import replace as _dc_replace
from html.parser import HTMLParser as _HTMLParser
from typing import Any

from .pdf_page_ir import PdfPageIR, PdfWord
from .single_weight_client import _has_repetition_loop, _merge_split_table_html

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


def _reconstruct_column_projected_table(
    words: list[PdfWord],
    rb: tuple[float, float, float, float],
) -> str | None:
    """Universal 1D X-occupancy column-projection HTML table builder for collapsed digital tables."""
    if len(words) < 20:
        return None
    # Group words into visual rows
    sw = sorted(words, key=lambda w: (0.5 * (w.bbox[1] + w.bbox[3]), w.bbox[0]))
    rows: list[list[PdfWord]] = []
    for w in sw:
        wy = 0.5 * (w.bbox[1] + w.bbox[3])
        wh = max(2.2, w.bbox[3] - w.bbox[1])
        placed = False
        for b in reversed(rows[-4:]):
            by = sum(0.5 * (x.bbox[1] + x.bbox[3]) for x in b) / len(b)
            bh = max(2.2, max(x.bbox[3] - x.bbox[1] for x in b))
            if abs(wy - by) <= max(wh, bh) * 0.52:
                b.append(w)
                placed = True
                break
        if not placed:
            rows.append([w])
    if len(rows) < 4:
        return None
    for r in rows:
        r.sort(key=lambda w: w.bbox[0])

    # Build 1D X-occupancy array over [0..1000] (resolution 1.0 norm unit) from body rows
    occ = [0] * 1001
    n_data_rows = 0
    for r in rows:
        if len(r) < 3:
            continue
        n_data_rows += 1
        for w in r:
            x0 = max(0, min(1000, int(round(w.bbox[0]))))
            x1 = max(x0, min(1000, int(round(w.bbox[2]))))
            for x in range(x0, x1 + 1):
                occ[x] += 1
    if n_data_rows < 3:
        return None

    # Find zero/low-occupancy vertical gutters (column boundaries)
    min_x = max(0, int(min(w.bbox[0] for w in words)))
    max_x = min(1000, int(max(w.bbox[2] for w in words)))
    thresh = max(1, int(n_data_rows * 0.04))
    col_spans: list[tuple[int, int]] = []
    in_col = False
    c_start = min_x
    for x in range(min_x, max_x + 1):
        occupied = occ[x] >= thresh
        if occupied and not in_col:
            c_start = x
            in_col = True
        elif not occupied and in_col:
            if x - c_start >= 2:
                col_spans.append((c_start, x - 1))
            in_col = False
    if in_col and max_x - c_start >= 2:
        col_spans.append((c_start, max_x))

    # Merge micro-gaps (< 3 units) unless we have a dense fixed-width table (> 10 cols)
    min_gap = 2 if len(col_spans) >= 10 else 4
    merged: list[tuple[int, int]] = []
    for a, b in col_spans:
        if merged and (a - merged[-1][1]) < min_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    if not (2 <= len(merged) <= 45):
        return None

    # Compute midpoints between adjacent columns as partition boundaries
    bounds = [-1.0]
    for i in range(len(merged) - 1):
        bounds.append(0.5 * (merged[i][1] + merged[i + 1][0]))
    bounds.append(1001.0)
    n_cols = len(merged)

    html_rows: list[str] = []
    for ri, r in enumerate(rows):
        cells: list[list[str]] = [[] for _ in range(n_cols)]
        for w in r:
            cx = 0.5 * (w.bbox[0] + w.bbox[2])
            ci = n_cols - 1
            for j in range(n_cols):
                if bounds[j] <= cx < bounds[j + 1]:
                    ci = j
                    break
            cells[ci].append(w.text)
        tag = "th" if ri == 0 else "td"
        row_s = "".join(f"<{tag}>{_html.escape(' '.join(c))}</{tag}>" for c in cells)
        html_rows.append(f"<tr>{row_s}</tr>")
    return "<table>\n" + "\n".join(html_rows) + "\n</table>"


def _table_word_recall(html_str: str, t_words: list[PdfWord]) -> float:
    phys_toks = Counter(t.lower() for w in t_words for t in _WORD_TOK_RE.findall(w.text))
    if not phys_toks:
        return 1.0
    html_toks = Counter(t.lower() for t in _WORD_TOK_RE.findall(_TAG_STRIP_RE.sub(" ", html_str)))
    hit = sum((phys_toks & html_toks).values())
    return hit / max(1, sum(phys_toks.values()))


def _has_nonempty_table_loop(html_str: str) -> bool:
    """Detect genuine autoregressive cell-value loops (never fires on empty `<td></td>` or dash cells)."""
    if not _has_repetition_loop(html_str):
        return False
    cells = [_TAG_STRIP_RE.sub("", m.group(2)).strip() for m in _TD_RE.finditer(html_str)]
    nonempty = [c for c in cells if len(c) >= 2 and any(ch.isalnum() for ch in c)]
    if len(nonempty) < 30:
        return False
    tail = nonempty[-24:]
    # Genuine decoding loop repeats <= 3 distinct non-empty tokens over 24 consecutive non-empty cells
    return len(set(tail)) <= 3


def verify_tables_universal(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Verify HTML tables & rescue genuinely looped/truncated digital tables via ISO-32000 PDFium geometry."""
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

        # Align each HTML `<tr>` STRICTLY by high token overlap (never cross-align mismatched rows!)
        aligned_pairs: list[tuple[str, list[PdfWord] | None]] = []
        p_cursor = 0
        for idx_r, tr_html in enumerate(tr_blocks):
            best_j = -1
            best_sim = 0.0
            lo_j = max(0, p_cursor - 1)
            hi_j = min(len(phys_rows), p_cursor + 4)
            for j in range(lo_j, hi_j):
                sim = _row_token_overlap(tr_html, phys_rows[j])
                if sim > best_sim:
                    best_sim = sim
                    best_j = j
            if best_j >= 0 and best_sim >= 0.65:
                aligned_pairs.append((tr_html, phys_rows[best_j]))
                p_cursor = best_j + 1
            elif len(tr_blocks) == len(phys_rows) and _row_token_overlap(tr_html, phys_rows[idx_r]) >= 0.60:
                aligned_pairs.append((tr_html, phys_rows[idx_r]))
                p_cursor = idx_r + 1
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
            vlm_nums_in_row = [
                _TAG_STRIP_RE.sub("", m.group(2)).strip()
                for m in _TD_RE.finditer(tr_html)
                if _NUM_CELL_RE.match(_TAG_STRIP_RE.sub("", m.group(2)).strip())
            ]
            # Require numeric-count parity so we never swap numbers across misaligned/merged rows!
            if len(vlm_nums_in_row) != len(p_nums):
                rebuilt_rows.append(tr_html)
                continue
            p_counts = Counter(p_nums)
            vlm_counts = Counter(vlm_nums_in_row)
            p_set = set(p_nums)
            num_idx = 0

            def fix_cell(
                m: re.Match[str],
                _p_set: set[str] = p_set,
                _p_nums: list[str] = p_nums,
                _p_counts: Counter[str] = p_counts,
                _v_counts: Counter[str] = vlm_counts,
            ) -> str:
                nonlocal verified, table_changed, num_idx
                open_t, body, close_t = m.group(1), m.group(2), m.group(3)
                txt = _TAG_STRIP_RE.sub("", body).strip()
                if not txt or not _NUM_CELL_RE.match(txt):
                    return m.group(0)
                pos_phys = _p_nums[num_idx]
                num_idx += 1
                if txt == pos_phys or txt in _p_set:
                    return m.group(0)
                # Position-aligned exact verification ONLY against the corresponding column number `pos_phys`!
                if pos_phys == f"({txt})" and _v_counts[pos_phys] < _p_counts[pos_phys]:
                    verified += 1
                    table_changed = True
                    _v_counts[pos_phys] += 1
                    return open_t + body.replace(txt, pos_phys, 1) + close_t
                if pos_phys == f"-{txt}" and _v_counts[pos_phys] < _p_counts[pos_phys]:
                    verified += 1
                    table_changed = True
                    _v_counts[pos_phys] += 1
                    return open_t + body.replace(txt, pos_phys, 1) + close_t
                if (
                    len(txt) >= 2
                    and len(pos_phys) == len(txt)
                    and ("." in pos_phys) == ("." in txt)
                    and pos_phys.endswith("%") == txt.endswith("%")
                    and _edit_dist(txt, pos_phys) == 1
                    and _v_counts[pos_phys] < _p_counts[pos_phys]
                ):
                    verified += 1
                    table_changed = True
                    _v_counts[pos_phys] += 1
                    return open_t + body.replace(txt, pos_phys, 1) + close_t
                return m.group(0)

            tr_fixed = _TD_RE.sub(fix_cell, tr_html)

            # Also verify unique alphanumeric code typos (e.g., step/item/date codes with identical letter skeleton)
            if _row_token_overlap(tr_fixed, p_row) >= 0.72:
                p_all = [w.text.strip() for w in p_row if w.text.strip()]
                p_all_set = set(p_all)
                v_plain = _TAG_STRIP_RE.sub(" ", tr_fixed)
                v_alnums = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9._/\-]{3,}\b", v_plain)
                v_all_set = set(v_alnums)
                p_codes = [
                    t for t in p_all
                    if len(t) >= 4 and any(ch.isalpha() for ch in t) and any(ch.isdigit() for ch in t) and t not in v_all_set
                ]
                if p_codes:
                    code_map: dict[str, str] = {}
                    for vc in v_alnums:
                        if vc in p_all_set or vc in code_map:
                            continue
                        if not (any(ch.isalpha() for ch in vc) and any(ch.isdigit() for ch in vc)):
                            continue
                        v_skel = re.sub(r"\d", "#", vc)
                        cands = [pc for pc in p_codes if re.sub(r"\d", "#", pc) == v_skel and _edit_dist(vc, pc) <= 2]
                        if len(cands) == 1:
                            code_map[vc] = cands[0]
                    if code_map:
                        def _fix_code_cell(mc: re.Match[str], _cmap: dict[str, str] = code_map) -> str:
                            nonlocal verified, table_changed
                            ot, bd, ct = mc.group(1), mc.group(2), mc.group(3)
                            new_bd = bd
                            for old_c, new_c in _cmap.items():
                                if old_c in new_bd:
                                    new_bd = re.sub(rf"(?<![A-Za-z0-9]){re.escape(old_c)}(?![A-Za-z0-9])", new_c, new_bd, count=1)
                            if new_bd != bd:
                                verified += 1
                                table_changed = True
                                return ot + new_bd + ct
                            return mc.group(0)
                        tr_fixed = _TD_RE.sub(_fix_code_cell, tr_fixed)

            rebuilt_rows.append(tr_fixed)

        if table_changed:
            row_iter = iter(rebuilt_rows)
            html_str = _TR_BLOCK_RE.sub(lambda _, _it=row_iter: next(_it), html_str)
            reg["content"] = html_str


    return verified


# ---------------------------------------------------------------------------
# Universal Apache-2.0 1D Geometric Interval-Partition DP Solver for Table Colspans
# (Uses ONLY `PdfPageIR` pypdfium2 words + pure HTML invariants; ZERO fitz)
# ---------------------------------------------------------------------------
_TABLE_TAG_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_TR_PARTS_RE = re.compile(r"(<tr\b[^>]*>)(.*?)(</tr>)", re.IGNORECASE | re.DOTALL)
_CELL_PARTS_RE = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_CS_ATTR_RE = re.compile(r'colspan\s*=\s*["\']?(\d+)["\']?', re.IGNORECASE)
_RS_ATTR_RE = re.compile(r'rowspan\s*=\s*["\']?(\d+)["\']?', re.IGNORECASE)


def _set_colspan(attrs: str, new_cs: int) -> str:
    if _CS_ATTR_RE.search(attrs):
        if new_cs <= 1:
            return re.sub(r'\s*colspan\s*=\s*["\']?\d+["\']?', "", attrs, flags=re.IGNORECASE)
        return _CS_ATTR_RE.sub(f'colspan="{new_cs}"', attrs, count=1)
    if new_cs <= 1:
        return attrs
    return f'{attrs} colspan="{new_cs}"'


def _set_rowspan(attrs: str, new_rs: int) -> str:
    if _RS_ATTR_RE.search(attrs):
        if new_rs <= 1:
            return re.sub(r'\s*rowspan\s*=\s*["\']?\d+["\']?', "", attrs, flags=re.IGNORECASE)
        return _RS_ATTR_RE.sub(f'rowspan="{new_rs}"', attrs, count=1)
    if new_rs <= 1:
        return attrs
    return f'{attrs} rowspan="{new_rs}"'


def _clamp_overflowing_rowspans(
    parsed_rows: list[list[tuple[str, str, str, int, int]]],
    modal_w: int,
) -> int:
    """Clamp over-counted body rowspans that push subsequent full-width rows past `modal_w`."""
    clamped = 0
    for _pass in range(4):
        changed_pass = False
        # active_origins: col -> (remaining_rows, orig_r, orig_ci, cs)
        active: dict[int, list[int]] = {}
        for ri, cells in enumerate(parsed_rows):
            occ_cols = {c: info for c, info in active.items() if info[0] > 0}
            own_w = sum(c[3] for c in cells)
            # Compute logical width of this row under current active rowspans
            col = 0
            for _t, _a, _b, cs, _rs in cells:
                while col in occ_cols:
                    col += 1
                col += cs
            while col in occ_cols:
                col += 1
            row_w = col

            first_cell_nonempty = bool(cells and _TAG_STRIP_RE.sub("", cells[0][2]).strip())
            if ri >= 4 and row_w > modal_w and occ_cols and own_w <= modal_w and first_cell_nonempty:
                # Unique origins currently spanning into row `ri` (body rowspans only: or_r >= 2, ors >= 4)
                origins: dict[tuple[int, int], int] = {}
                for info in occ_cols.values():
                    if info[1] >= 2:
                        origins[(info[1], info[2])] = info[3]
                if own_w == modal_w and origins:
                    for (or_r, or_ci) in origins:
                        tag, attrs, body, ocs, ors = parsed_rows[or_r][or_ci]
                        new_rs = max(1, ri - or_r)
                        if ors >= 4 and new_rs >= 2 and new_rs < ors:
                            parsed_rows[or_r][or_ci] = (tag, _set_rowspan(attrs, new_rs), body, ocs, new_rs)
                            clamped += 1
                            changed_pass = True
                    if changed_pass:
                        break
                elif origins:
                    excess = row_w - modal_w
                    matching = [(or_r, or_ci) for (or_r, or_ci), ocs in origins.items() if ocs == excess]
                    if len(matching) == 1:
                        or_r, or_ci = matching[0]
                        tag, attrs, body, ocs, ors = parsed_rows[or_r][or_ci]
                        new_rs = max(1, ri - or_r)
                        if ors >= 4 and new_rs >= 2 and new_rs < ors:
                            parsed_rows[or_r][or_ci] = (tag, _set_rowspan(attrs, new_rs), body, ocs, new_rs)
                            clamped += 1
                            changed_pass = True
                            break

            # Advance active rowspans
            col = 0
            for ci, (_t, _a, _b, cs, rs) in enumerate(cells):
                while active.get(col, [0])[0] > 0:
                    col += 1
                if rs > 1:
                    for c in range(col, col + cs):
                        active[c] = [rs, ri, ci, cs]
                col += cs
            for c in list(active.keys()):
                active[c][0] -= 1
                if active[c][0] <= 0:
                    del active[c]
        if not changed_pass:
            break
    return clamped


def _row_logical_grid_info(
    rows: list[list[tuple[str, str, str, int, int]]],
) -> tuple[list[int], list[set[int]]]:
    """Return `(row_widths, occupied_before_row)` tracking active rowspans across rows."""
    active: dict[int, int] = {}
    widths: list[int] = []
    occ_list: list[set[int]] = []
    for cells in rows:
        occ = {c for c, rem in active.items() if rem > 0}
        occ_list.append(occ)
        col = 0
        for _tag, _attrs, _body, cs, rs in cells:
            while active.get(col, 0) > 0:
                col += 1
            if rs > 1:
                for c in range(col, col + cs):
                    active[c] = max(active.get(c, 0), rs)
            col += cs
        while active.get(col, 0) > 0:
            col += 1
        widths.append(col)
        for c in list(active.keys()):
            active[c] -= 1
            if active[c] <= 0:
                del active[c]
    return widths, occ_list


def _ground_row_cells_to_pdf_x(
    cells: list[tuple[str, str, str, int, int]],
    phys_row: list[PdfWord],
) -> list[tuple[float, float] | None]:
    """Align row cells left-to-right to physical PDFium words and return normalized `(x0, x1)` spans."""
    out: list[tuple[float, float] | None] = []
    cursor = 0
    n_pw = len(phys_row)
    for _tag, _attrs, body, _cs, _rs in cells:
        plain = _TAG_STRIP_RE.sub(" ", body).strip()
        toks = [t.lower() for t in _WORD_TOK_RE.findall(plain)]
        if not toks:
            out.append(None)
            continue
        matched_boxes: list[tuple[float, float]] = []
        scan_c = cursor
        for tok in toks[:6]:
            for j in range(scan_c, min(n_pw, scan_c + 12)):
                pw_toks = [t.lower() for t in _WORD_TOK_RE.findall(phys_row[j].text)]
                if tok in pw_toks:
                    matched_boxes.append((phys_row[j].bbox[0], phys_row[j].bbox[2]))
                    scan_c = j + 1
                    break
        if matched_boxes:
            out.append((min(b[0] for b in matched_boxes), max(b[1] for b in matched_boxes)))
            cursor = scan_c
        else:
            out.append(None)
    return out


def _solve_1d_interval_dp(
    cell_spans: list[tuple[float, float] | None],
    col_intervals: list[tuple[float, float]],
    allow_leading_stub: bool = True,
) -> tuple[list[tuple[int, int]] | None, float, float]:
    """Exact O(K * W^2) 1D Geometric DP assigning K cells to contiguous columns `[a_k, b_k]` covering `0..W-1`.

    Returns `(assignments, dp_cost, naive_cost)` where `assignments[k] = (a_k, b_k)` inclusive.
    """
    K = len(cell_spans)
    W = len(col_intervals)
    if K == 0 or K > W:
        return None, 1e9, 1e9

    def span_cost(k: int, a: int, b: int) -> float:
        sp = cell_spans[k]
        if sp is None:
            # Prefer narrow empty cells (especially width 1)
            return 8.0 * (b - a)
        cx0, cx1 = sp
        gx0, gx1 = col_intervals[a][0], col_intervals[b][1]
        # Containment + edge proximity cost
        over_l = max(0.0, gx0 - cx0) * 1.8
        over_r = max(0.0, cx1 - gx1) * 1.8
        center_d = abs(0.5 * (cx0 + cx1) - 0.5 * (gx0 + gx1)) * 0.65
        edge_d = (abs(cx0 - gx0) + abs(cx1 - gx1)) * 0.35
        return over_l + over_r + center_d + edge_d

    # Naive left-aligned cost (all colspan=1)
    naive_cost = sum(span_cost(k, k, k) for k in range(K))

    best_assign: list[tuple[int, int]] | None = None
    best_cost = 1e9

    start_cols = [0, 1] if (allow_leading_stub and K <= W - 1 and cell_spans[0] is not None) else [0]
    for s_col in start_cols:
        if s_col == 1 and cell_spans[0] is not None:
            # Only insert leading stub if cell 0 clearly starts inside col >= 1
            if cell_spans[0][0] < col_intervals[0][1] - 4.0:
                continue
        INF = 1e12
        dp = [[INF] * (W + 1) for _ in range(K + 1)]
        parent = [[-1] * (W + 1) for _ in range(K + 1)]
        dp[0][s_col] = 0.0
        for k in range(1, K + 1):
            for end_c in range(s_col + k, W - (K - k) + 1):
                for prev_c in range(s_col + k - 1, end_c):
                    c = dp[k - 1][prev_c] + span_cost(k - 1, prev_c, end_c - 1)
                    if c < dp[k][end_c]:
                        dp[k][end_c] = c
                        parent[k][end_c] = prev_c
        if dp[K][W] < best_cost:
            best_cost = dp[K][W]
            assign: list[tuple[int, int]] = []
            cur = W
            for k in range(K, 0, -1):
                prv = parent[k][cur]
                assign.append((prv, cur - 1))
                cur = prv
            assign.reverse()
            best_assign = assign

    return best_assign, best_cost, naive_cost


def _extract_physical_table_rows_oriented(
    rb: tuple[float, float, float, float],
    ir: PdfPageIR,
    derot_cw: int = 0,
) -> list[list[PdfWord]]:
    """Extract physical table rows; mirrors word coordinates cleanly for 180-deg rotated digital PDFs."""
    if not (ir.is_digital_pdf and ir.words):
        return []
    if derot_cw == 0:
        return _extract_physical_table_rows(rb, ir)
    if derot_cw == 180:
        # Check whether table bbox is in raw PDF space or rotated space by word count
        raw_ws = [w for w in ir.words if _box_contains_center(rb, w.bbox, pad=10.0)]
        rot_rb = (1000.0 - rb[2], 1000.0 - rb[3], 1000.0 - rb[0], 1000.0 - rb[1])
        rot_ws = [w for w in ir.words if _box_contains_center(rot_rb, w.bbox, pad=10.0)]
        chosen = raw_ws if len(raw_ws) >= len(rot_ws) else rot_ws
        if not chosen:
            return []
        # Mirror chosen words into upright reading space (left-to-right, top-to-bottom)
        mirrored: list[PdfWord] = [
            _dc_replace(
                w,
                bbox=(1000.0 - w.bbox[2], 1000.0 - w.bbox[3], 1000.0 - w.bbox[0], 1000.0 - w.bbox[1]),
            )
            for w in chosen
        ]
        sw = sorted(mirrored, key=lambda w: (0.5 * (w.bbox[1] + w.bbox[3]), w.bbox[0]))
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
    return []


def repair_table_colspans_pdf_geom(
    regions: list[dict[str, Any]],
    ir: PdfPageIR | None,
    *,
    derot_cw: int = 0,
) -> int:
    """Repair inconsistent HTML table header/banner row widths & body rowspan overflows via HTML + PDFium 1D DP."""
    repaired = 0

    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if "<table" not in html_str.lower():
            continue
        rb = tuple(float(v) for v in reg["bbox"]) if isinstance(reg.get("bbox"), (list, tuple)) and len(reg["bbox"]) == 4 else (0.0, 0.0, 1000.0, 1000.0)
        phys_rows = _extract_physical_table_rows_oriented(rb, ir, derot_cw=derot_cw) if ir is not None else []

        def _fix_one_table(m_tbl: re.Match[str], _phys_rows: list[list[PdfWord]] = phys_rows) -> str:
            nonlocal repaired
            tbl = m_tbl.group(0)
            tr_ms = list(_TR_PARTS_RE.finditer(tbl))
            if len(tr_ms) < 3:
                return tbl

            parsed_rows: list[list[tuple[str, str, str, int, int]]] = []
            tr_wrappers: list[tuple[str, str]] = []
            for tm in tr_ms:
                tr_wrappers.append((tm.group(1), tm.group(3)))
                cells: list[tuple[str, str, str, int, int]] = []
                for cm in _CELL_PARTS_RE.finditer(tm.group(2)):
                    tag, attrs, body = cm.group(1), cm.group(2), cm.group(3)
                    csm = _CS_ATTR_RE.search(attrs)
                    rsm = _RS_ATTR_RE.search(attrs)
                    cs = max(1, min(30, int(csm.group(1)))) if csm else 1
                    rs = max(1, min(30, int(rsm.group(1)))) if rsm else 1
                    cells.append((tag, attrs, body, cs, rs))
                parsed_rows.append(cells)

            widths, occ_list = _row_logical_grid_info(parsed_rows)
            if len(set(widths)) <= 1:
                return tbl
            w_counts = Counter(widths)
            modal_w, modal_cnt = w_counts.most_common(1)[0]
            if modal_w < 3 or modal_cnt < max(2, int(len(widths) * 0.45)):
                return tbl

            changed_tbl = False

            # Rule 0 (Pure HTML, works on scans + digital): clamp body rowspan overflows
            # Skip multi-section checkbox form grids where sidebar rowspans coexist with varied section colspans
            if len(parsed_rows) >= 5 and not any(ch in tbl for ch in ("☐", "☑", "☒")):
                n_clamp = _clamp_overflowing_rowspans(parsed_rows, modal_w)
                if n_clamp > 0:
                    repaired += n_clamp
                    changed_tbl = True
                    widths, occ_list = _row_logical_grid_info(parsed_rows)
                    w_counts = Counter(widths)
                    modal_w, modal_cnt = w_counts.most_common(1)[0]
                    if modal_w < 3 or len(set(widths)) <= 1:
                        row_iter = iter(
                            f"{tr_o}{''.join(f'<{t}{a}>{b}</{t}>' for t, a, b, _, _ in cells)}{tr_c}"
                            for (tr_o, tr_c), cells in zip(tr_wrappers, parsed_rows, strict=True)
                        )
                        return _TR_PARTS_RE.sub(lambda _, _it=row_iter: next(_it), tbl)

            # Rule A (Pure HTML, works on scans + digital): single-cell banner row -> span full remaining width
            for ri, cells in enumerate(parsed_rows):
                if len(cells) == 1 and not occ_list[ri] and cells[0][4] == 1 and cells[0][3] < modal_w:
                    cur_cs = cells[0][3]
                    if cur_cs > 1 and ri + 1 < len(widths) and widths[ri + 1] == cur_cs:
                        continue
                    tag, attrs, body, _cs, rs = cells[0]
                    parsed_rows[ri] = [(tag, _set_colspan(attrs, modal_w), body, modal_w, rs)]
                    repaired += 1
                    changed_tbl = True

            # Rule A2 (Pure HTML shrink-only conservation): header row strictly overflowing modal_w with 1 spanning cell
            widths, occ_list = _row_logical_grid_info(parsed_rows)
            for ri in range(min(4, len(parsed_rows))):
                if widths[ri] <= modal_w:
                    continue
                cells = parsed_rows[ri]
                excess = widths[ri] - modal_w
                span_idxs = [ci for ci, c in enumerate(cells) if c[3] >= 2 and c[4] == 1]
                if len(span_idxs) == 1:
                    si = span_idxs[0]
                    tag, attrs, body, old_cs, rs = cells[si]
                    target_cs = old_cs - excess
                    if target_cs >= 1 and target_cs < old_cs:
                        # Single-cell banner overflowing right edge OR unique spanning header cell
                        if len(cells) == 1 or target_cs >= 2 or (si == len(cells) - 1 and target_cs >= 1):
                            new_cells = list(cells)
                            new_cells[si] = (tag, _set_colspan(attrs, target_cs), body, target_cs, rs)
                            parsed_rows[ri] = new_cells
                            repaired += 1
                            changed_tbl = True
                            widths, occ_list = _row_logical_grid_info(parsed_rows)

            # Rule A3 (Pure HTML conservation): unique narrow symbol/bullet body column unspanned in multi-row header
            if modal_w >= 5 and len(parsed_rows) >= 4:
                widths, occ_list = _row_logical_grid_info(parsed_rows)
                if widths[0] == modal_w - 1:
                    max_rs0 = max((c[4] for c in parsed_rows[0]), default=1)
                    if 1 <= max_rs0 <= 3 and max_rs0 < len(parsed_rows) and all(
                        widths[r_i] == modal_w - 1 for r_i in range(max_rs0)
                    ):
                        full_body = [
                            cells
                            for r_i, cells in enumerate(parsed_rows[max_rs0:], max_rs0)
                            if widths[r_i] == modal_w and not occ_list[r_i] and len(cells) == modal_w
                        ]
                        if len(full_body) >= 3:
                            sym_re = re.compile(r"^[\u25cf\u2022\u25cb\u25aa\u25c6\u25a0\u25a1\u2713\u2714\u2715\u2716\u00d7*\u2020\u2021\u00a7\-\u2013\u2014]*$")
                            sym_cols: list[int] = []
                            for c_sym in range(1, modal_w - 2):
                                txts = [re.sub(r"\s+", "", _TAG_STRIP_RE.sub("", r[c_sym][2])) for r in full_body]
                                n_sym = sum(1 for t in txts if t and sym_re.match(t))
                                n_ok = sum(1 for t in txts if sym_re.match(t))
                                if n_sym >= max(2, int(len(full_body) * 0.5)) and n_ok >= int(len(full_body) * 0.85):
                                    sym_cols.append(c_sym)
                            if len(sym_cols) == 1:
                                c_sym = sym_cols[0]
                                col_pos = 0
                                for ci0, (tag0, attrs0, body0, cs0, rs0) in enumerate(parsed_rows[0]):
                                    if col_pos <= c_sym - 1 < col_pos + cs0:
                                        if rs0 == max_rs0:
                                            new_r0 = list(parsed_rows[0])
                                            new_r0[ci0] = (tag0, _set_colspan(attrs0, cs0 + 1), body0, cs0 + 1, rs0)
                                            parsed_rows[0] = new_r0
                                            repaired += 1
                                            changed_tbl = True
                                            widths, occ_list = _row_logical_grid_info(parsed_rows)
                                        break
                                    col_pos += cs0

            # Rule B (Apache-2.0 PDFium 1D Geometric Interval DP for under-width OR over-width header rows 0..3)
            if _phys_rows:
                widths, occ_list = _row_logical_grid_info(parsed_rows)
                col_x0s: list[list[float]] = [[] for _ in range(modal_w)]
                col_x1s: list[list[float]] = [[] for _ in range(modal_w)]
                for ri, cells in enumerate(parsed_rows):
                    if widths[ri] != modal_w or occ_list[ri] or len(cells) != modal_w:
                        continue
                    tr_text = " ".join(c[2] for c in cells)
                    best_pr = max(_phys_rows, key=lambda pr: _row_token_overlap(tr_text, pr), default=None)
                    if best_pr is None or _row_token_overlap(tr_text, best_pr) < 0.55:
                        continue
                    spans = _ground_row_cells_to_pdf_x(cells, best_pr)
                    for ci, sp in enumerate(spans):
                        if sp is not None:
                            col_x0s[ci].append(sp[0])
                            col_x1s[ci].append(sp[1])

                if all(len(xs) >= 1 for xs in col_x0s):
                    col_intervals = [
                        (sorted(col_x0s[c])[len(col_x0s[c]) // 2], sorted(col_x1s[c])[len(col_x1s[c]) // 2])
                        for c in range(modal_w)
                    ]
                    if all(col_intervals[c][0] < col_intervals[c + 1][1] for c in range(modal_w - 1)):
                        for ri in range(min(4, len(parsed_rows))):
                            cells = parsed_rows[ri]
                            if widths[ri] == modal_w or len(cells) < 2:
                                continue
                            free_cols = [c for c in range(modal_w) if c not in occ_list[ri]]
                            if len(cells) > len(free_cols):
                                continue
                            # Skip multi-panel repeating headers (e.g. side-by-side panels repeating identical headers)
                            cell_norms = [
                                re.sub(r"\s+", " ", _TAG_STRIP_RE.sub("", c[2])).strip().lower()
                                for c in cells
                                if _TAG_STRIP_RE.sub("", c[2]).strip()
                            ]
                            if len(cell_norms) >= 2 and len(set(cell_norms)) <= int(len(cell_norms) * 0.55):
                                continue
                            tr_text = " ".join(c[2] for c in cells)
                            best_pr = max(_phys_rows[:8], key=lambda pr: _row_token_overlap(tr_text, pr), default=None)
                            if best_pr is None or _row_token_overlap(tr_text, best_pr) < 0.45:
                                continue
                            spans = _ground_row_cells_to_pdf_x(cells, best_pr)
                            grounded_cnt = sum(1 for sp in spans if sp is not None)
                            if grounded_cnt < max(2, int(len(cells) * 0.6)):
                                continue
                            free_intervals = [col_intervals[c] for c in free_cols]
                            assign, dp_cost, naive_cost = _solve_1d_interval_dp(
                                spans, free_intervals, allow_leading_stub=False
                            )
                            if assign is None:
                                continue
                            # Safety: never change the colspan of an active rowspan>1 cell (preserves lower-row grid!)
                            rs_conflict = False
                            for (_, _, _, old_cs, rs), (a, b) in zip(cells, assign, strict=True):
                                if rs > 1 and (b - a + 1) != old_cs:
                                    rs_conflict = True
                                    break
                            if rs_conflict:
                                continue
                            # Check current-span cost: for under-width compare to naive; for over-width ALWAYS compare to current span cost!
                            if widths[ri] > modal_w:
                                accept = False
                                if modal_cnt >= max(3, int(len(widths) * 0.60)):
                                    # Compute current clamped-span cost on free_intervals to avoid breaking valid wide headers
                                    cur_cost = 0.0
                                    cur_c = 0
                                    for ci_k, (_, _, _, ocs, _) in enumerate(cells):
                                        a_c = min(cur_c, len(free_intervals) - 1)
                                        b_c = min(cur_c + ocs - 1, len(free_intervals) - 1)
                                        sp = spans[ci_k]
                                        if sp is not None:
                                            gx0, gx1 = free_intervals[a_c][0], free_intervals[b_c][1]
                                            cur_cost += max(0.0, gx0 - sp[0]) * 1.8 + max(0.0, sp[1] - gx1) * 1.8 + abs(0.5 * (sp[0] + sp[1]) - 0.5 * (gx0 + gx1)) * 0.65 + (abs(sp[0] - gx0) + abs(sp[1] - gx1)) * 0.35
                                        cur_c += ocs
                                    if dp_cost < cur_cost * 0.72 and (dp_cost / max(1, grounded_cnt)) <= 35.0:
                                        accept = True
                            else:
                                accept = dp_cost < naive_cost * 0.65
                            if accept:
                                new_row: list[tuple[str, str, str, int, int]] = []
                                for (tag, attrs, body, _cs, rs), (a, b) in zip(cells, assign, strict=True):
                                    span_w = b - a + 1
                                    new_row.append((tag, _set_colspan(attrs, span_w), body, span_w, rs))
                                parsed_rows[ri] = new_row
                                repaired += 1
                                changed_tbl = True
                                widths, occ_list = _row_logical_grid_info(parsed_rows)

            if not changed_tbl:
                return tbl
            row_iter = iter(
                f"{tr_o}{''.join(f'<{t}{a}>{b}</{t}>' for t, a, b, _, _ in cells)}{tr_c}"
                for (tr_o, tr_c), cells in zip(tr_wrappers, parsed_rows, strict=True)
            )
            return _TR_PARTS_RE.sub(lambda _, _it=row_iter: next(_it), tbl)

        new_html = _TABLE_TAG_BLOCK_RE.sub(_fix_one_table, html_str)
        if new_html != html_str:
            reg["content"] = new_html

    return repaired


_BR_SPLIT_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_NUMISH_UNPACK_RE = re.compile(r"^[\s$€£¥%+-]*\d[\d,./:%()-]*\s*$")


def unpack_br_packed_numeric_rows(regions: list[dict[str, Any]]) -> int:
    """Pure-HTML unpacker for `<br>`-packed multi-row numeric table rows (k=2..6, >=85% numeric)."""
    changed_total = 0
    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if "<br" not in html_str.lower() or "<tr" not in html_str.lower():
            continue
        local_changed = 0

        def _proc_tr(m: re.Match[str]) -> str:
            nonlocal local_changed
            tr = m.group(0)
            cells = list(_CELL_PARTS_RE.finditer(tr))
            if len(cells) < 5:
                return tr
            parsed: list[tuple[str, str, str, list[str]]] = []
            for cm in cells:
                tag, attrs, body = cm.group(1), cm.group(2), cm.group(3)
                csm = _CS_ATTR_RE.search(attrs)
                rsm = _RS_ATTR_RE.search(attrs)
                if (csm and int(csm.group(1)) > 1) or (rsm and int(rsm.group(1)) > 1):
                    return tr
                parts = [p.strip() for p in _BR_SPLIT_RE.split(body)]
                parsed.append((tag, attrs, body, parts))
            multi_lens = [len(p[3]) for p in parsed if len(p[3]) >= 2]
            if len(multi_lens) < 4:
                return tr
            k, cnt = Counter(multi_lens).most_common(1)[0]
            # Require col 0 row labels to ALSO be `<br>`-packed `k` times (protects single-label dual-metric paired rows!)
            if k < 2 or k > 6 or len(parsed[0][3]) != k or cnt < max(4, int(0.60 * len(parsed))):
                return tr
            n_num = 0
            n_nonempty = 0
            for _, _, _, parts in parsed:
                if len(parts) == k:
                    for seg in parts:
                        s = _TAG_STRIP_RE.sub("", seg).strip()
                        if not s:
                            continue
                        n_nonempty += 1
                        if _NUMISH_UNPACK_RE.match(s):
                            n_num += 1
            if n_nonempty < 8 or (n_num / n_nonempty) < 0.85:
                return tr
            out_rows: list[str] = []
            for r_idx in range(k):
                row_cells: list[str] = []
                for tag, attrs, _body, parts in parsed:
                    if len(parts) == k:
                        row_cells.append(f"<{tag}{attrs}>{parts[r_idx]}</{tag}>")
                    elif len(parts) == 1:
                        if r_idx == 0:
                            if parts[0]:
                                row_cells.append(f'<{tag}{attrs} rowspan="{k}">{parts[0]}</{tag}>')
                            else:
                                row_cells.append(f"<{tag}{attrs}></{tag}>")
                        elif not parts[0]:
                            row_cells.append(f"<{tag}{attrs}></{tag}>")
                    else:
                        val = parts[r_idx] if r_idx < len(parts) else ""
                        row_cells.append(f"<{tag}{attrs}>{val}</{tag}>")
                out_rows.append("<tr>" + "".join(row_cells) + "</tr>")
            local_changed += 1
            return "".join(out_rows)

        new_html = _TR_BLOCK_RE.sub(_proc_tr, html_str)
        if local_changed > 0 and new_html != html_str:
            reg["content"] = new_html
            changed_total += local_changed
    return changed_total


def merge_contiguous_bordered_tables(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Merge VLM-fragmented chunks of a single wide bordered digital table proven by continuous `ir.v_lines`."""
    if not ir.is_digital_pdf or len(ir.v_lines) < 6 or len(regions) < 2:
        return 0

    def _modal_cols(html_s: str) -> int:
        trs = _TR_BLOCK_RE.findall(html_s)
        if len(trs) < 3:
            return 0
        counts = [len(_TD_RE.findall(tr)) for tr in trs]
        return Counter(counts).most_common(1)[0][0] if counts else 0

    merged_count = 0
    keep = [True] * len(regions)
    table_idxs = [
        i
        for i, r in enumerate(regions)
        if str(r.get("category") or "").lower() == "table" and "<table" in str(r.get("content") or "").lower()
    ]
    if len(table_idxs) < 2:
        return 0

    for k in range(1, len(table_idxs)):
        bi = table_idxs[k]
        # Find nearest preceding kept table fragment
        ai = -1
        for p in range(k - 1, -1, -1):
            if keep[table_idxs[p]]:
                ai = table_idxs[p]
                break
        if ai < 0:
            continue
        ra, rb = regions[ai], regions[bi]
        ba = [float(v) for v in ra["bbox"]]
        bb = [float(v) for v in rb["bbox"]]
        # Fast path: 1-row right-aligned indented summary tail directly below a >=4-row, >=5-col table (zero prose between)
        gap_ab = bb[1] - ba[3]
        if (
            (ba[2] - ba[0]) >= 250.0
            and -4.0 <= gap_ab <= 18.0
            and abs(ba[2] - bb[2]) <= 16.0
            and (ba[0] + 8.0) <= bb[0] <= (ba[0] + 60.0)
        ):
            has_between = any(
                oi not in (ai, bi)
                and isinstance(ro.get("bbox"), (list, tuple))
                and len(ro["bbox"]) == 4
                and (ba[3] - 2.0) <= 0.5 * (float(ro["bbox"][1]) + float(ro["bbox"][3])) <= (bb[1] + 2.0)
                and (ba[0] - 20.0) <= 0.5 * (float(ro["bbox"][0]) + float(ro["bbox"][2])) <= (ba[2] + 20.0)
                for oi, ro in enumerate(regions)
            )
            if not has_between:
                ca_t = str(ra.get("content") or "")
                cb_t = str(rb.get("content") or "")
                trs_a_t = _TR_BLOCK_RE.findall(ca_t)
                trs_b_t = _TR_BLOCK_RE.findall(cb_t)
                if len(trs_a_t) >= 4 and len(trs_b_t) == 1:
                    mc_a_t = _modal_cols(ca_t)
                    c_b_t = len(_TD_RE.findall(trs_b_t[0]))
                    if mc_a_t >= 5 and c_b_t == mc_a_t - 1:
                        tail_row = re.sub(r"(<tr(?:\s[^>]*)?>)", r"\1<td></td>", trs_b_t[0], count=1, flags=re.IGNORECASE)
                        if "</table>" in ca_t.lower():
                            ra["content"] = re.sub(r"</table>", tail_row + "</table>", ca_t, count=1, flags=re.IGNORECASE)
                            ra["bbox"] = [
                                round(min(ba[0], bb[0]), 2),
                                round(min(ba[1], bb[1]), 2),
                                round(max(ba[2], bb[2]), 2),
                                round(max(ba[3], bb[3]), 2),
                            ]
                            keep[bi] = False
                            merged_count += 1
                            continue

        if (ba[2] - ba[0]) < 250.0 or abs(ba[0] - bb[0]) > 28.0 or abs(ba[2] - bb[2]) > 28.0:
            continue
        # Must overlap vertically OR sit within 25 norm units without prose tables separating them
        if bb[1] > ba[3] + 25.0 or bb[3] <= ba[1]:
            continue
        # Require continuous vertical grid lines crossing the seam between fragment A and fragment B!
        crossing_vs = [
            v
            for v in ir.v_lines
            if (ba[0] - 10.0) <= v.x0 <= (ba[2] + 10.0)
            and v.y0 <= min(ba[3], bb[1]) - 12.0
            and v.y1 >= max(ba[3], bb[1]) + 12.0
        ]
        # Deduplicate crossing x coordinates
        uniq_vx = _cluster_coords([v.x0 for v in crossing_vs], tol=4.0)
        if len(uniq_vx) < 6:
            continue
        ca = str(ra.get("content") or "")
        cb = str(rb.get("content") or "")
        mc_a, mc_b = _modal_cols(ca), _modal_cols(cb)
        if mc_a < 6 or mc_b < 6 or abs(mc_a - mc_b) > 4:
            continue
        # Require either vertical overlap OR second fragment starts without repeating header
        trs_a = _TR_BLOCK_RE.findall(ca)
        trs_b = _TR_BLOCK_RE.findall(cb)
        if len(trs_a) < 4 or len(trs_b) < 3:
            continue
        h_a = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", trs_a[0])).strip().lower()
        h_b = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", trs_b[0])).strip().lower()
        is_overlapping = bb[1] < ba[3] - 4.0
        if (not is_overlapping) and h_a == h_b:
            continue
        # Merge seamlessly via row-deduplicating HTML merger
        ra["content"] = _merge_split_table_html(ca, cb)
        ra["bbox"] = [
            round(min(ba[0], bb[0]), 2),
            round(min(ba[1], bb[1]), 2),
            round(max(ba[2], bb[2]), 2),
            round(max(ba[3], bb[3]), 2),
        ]
        keep[bi] = False
        merged_count += 1

    if merged_count > 0:
        regions[:] = [r for r, k in zip(regions, keep, strict=True) if k]
    return merged_count


def _merge_collinear_h_grid(segs: list[Any], y_tol: float = 2.0, gap_tol: float = 6.0) -> list[tuple[float, float, float]]:
    pts = [(float(s.x0), float(s.x1), 0.5 * (float(s.y0) + float(s.y1))) for s in segs if (not s.is_white) and (float(s.x1) - float(s.x0)) >= 8.0]
    if not pts:
        return []
    pts.sort(key=lambda t: (t[2], t[0]))
    groups: list[list[Any]] = []
    for x0, x1, y in pts:
        if groups and abs(y - groups[-1][0]) <= y_tol:
            groups[-1][1].append((x0, x1, y))
        else:
            groups.append([y, [(x0, x1, y)]])
    out: list[tuple[float, float, float]] = []
    for _, g in groups:
        g.sort()
        cx0, cx1, cy_s, cnt = g[0][0], g[0][1], g[0][2], 1
        for x0, x1, y in g[1:]:
            if x0 <= cx1 + gap_tol:
                cx1 = max(cx1, x1)
                cy_s += y
                cnt += 1
            else:
                out.append((cx0, cx1, cy_s / cnt))
                cx0, cx1, cy_s, cnt = x0, x1, y, 1
        out.append((cx0, cx1, cy_s / cnt))
    return out


def _merge_collinear_v_grid(segs: list[Any], x_tol: float = 2.0, gap_tol: float = 6.0) -> list[tuple[float, float, float]]:
    pts = [(float(s.y0), float(s.y1), 0.5 * (float(s.x0) + float(s.x1))) for s in segs if (not s.is_white) and (float(s.y1) - float(s.y0)) >= 6.0]
    if not pts:
        return []
    pts.sort(key=lambda t: (t[2], t[0]))
    groups: list[list[Any]] = []
    for y0, y1, x in pts:
        if groups and abs(x - groups[-1][0]) <= x_tol:
            groups[-1][1].append((y0, y1, x))
        else:
            groups.append([x, [(y0, y1, x)]])
    out: list[tuple[float, float, float]] = []
    for _, g in groups:
        g.sort()
        cy0, cy1, cx_s, cnt = g[0][0], g[0][1], g[0][2], 1
        for y0, y1, x in g[1:]:
            if y0 <= cy1 + gap_tol:
                cy1 = max(cy1, y1)
                cx_s += x
                cnt += 1
            else:
                out.append((cy0, cy1, cx_s / cnt))
                cy0, cy1, cx_s, cnt = y0, y1, x, 1
        out.append((cy0, cy1, cx_s / cnt))
    return out


def _build_closed_grid_html(
    ir: PdfPageIR,
    xs: list[float],
    ys: list[float],
    all_h: list[tuple[float, float, float]],
    all_v: list[tuple[float, float, float]],
) -> tuple[str, tuple[float, float, float, float]] | None:
    """Reconstruct exact cell-by-cell HTML `<table>` with `rowspan`/`colspan` from ISO-32000 grid segments."""
    r_cnt, c_cnt = len(ys) - 1, len(xs) - 1
    if r_cnt < 4 or c_cnt < 3:
        return None
    gx0, gy0, gx1, gy1 = xs[0], ys[0], xs[-1], ys[-1]

    cell_words: list[list[list[PdfWord]]] = [[[] for _ in range(c_cnt)] for _ in range(r_cnt)]
    for w in ir.words:
        wx = 0.5 * (w.bbox[0] + w.bbox[2])
        wy = 0.5 * (w.bbox[1] + w.bbox[3])
        if not (gx0 - 4.0 <= wx <= gx1 + 4.0 and gy0 - 4.0 <= wy <= gy1 + 4.0):
            continue
        ri = next((i for i in range(r_cnt) if ys[i] - 2.0 <= wy <= ys[i + 1] + 2.0), None)
        ci = next((j for j in range(c_cnt) if xs[j] - 2.0 <= wx <= xs[j + 1] + 2.0), None)
        if ri is not None and ci is not None:
            cell_words[ri][ci].append(w)

    # Trim empty outer border-padding rows/columns so spurious header spacer strips never shift row indices
    r0, r1 = 0, r_cnt
    while r0 < r1 and all(not cell_words[r0][c] for c in range(c_cnt)):
        r0 += 1
    while r1 > r0 and all(not cell_words[r1 - 1][c] for c in range(c_cnt)):
        r1 -= 1
    c0, c1 = 0, c_cnt
    while c0 < c1 and all(not cell_words[r][c0] for r in range(r0, r1)):
        c0 += 1
    while c1 > c0 and all(not cell_words[r][c1 - 1] for r in range(r0, r1)):
        c1 -= 1
    if (r1 - r0) < 4 or (c1 - c0) < 3:
        return None

    def _has_v_sep(c_edge: int, r_idx: int) -> bool:
        ex = xs[c_edge]
        y0, y1 = ys[r_idx], ys[r_idx + 1]
        h_span = max(1.0, y1 - y0)
        for vy0, vy1, vx in all_v:
            if abs(vx - ex) <= 4.5 and (min(vy1, y1) - max(vy0, y0)) >= 0.50 * h_span:
                return True
        return False

    def _has_h_sep(r_edge: int, c_idx: int) -> bool:
        ey = ys[r_edge]
        x0, x1 = xs[c_idx], xs[c_idx + 1]
        w_span = max(1.0, x1 - x0)
        for hx0, hx1, hy in all_h:
            if abs(hy - ey) <= 4.5 and (min(hx1, x1) - max(hx0, x0)) >= 0.50 * w_span:
                return True
        return False

    used = [[False] * c_cnt for _ in range(r_cnt)]
    rows_html: list[str] = []
    for r in range(r0, r1):
        tds: list[str] = []
        for c in range(c0, c1):
            if used[r][c]:
                continue
            cs = 1
            while c + cs < c1 and (not used[r][c + cs]) and (not _has_v_sep(c + cs, r)):
                cs += 1
            # Guard against unruled multi-column headers/rows fusing independent columns into a giant colspan
            if cs >= 3:
                pop_cols = sum(1 for dc in range(cs) if cell_words[r][c + dc])
                if pop_cols >= max(3, int(0.60 * cs)):
                    cs = 1
            rs = 1
            while r + rs < r1:
                if any(used[r + rs][cc] or _has_h_sep(r + rs, cc) for cc in range(c, c + cs)):
                    break
                if any(_has_v_sep(cc, r + rs) for cc in range(c + 1, c + cs)):
                    break
                rs += 1
            # Guard against unruled multi-row columns fusing independent data rows into a giant rowspan
            if rs >= 3:
                pop_rows = sum(1 for dr in range(rs) if any(cell_words[r + dr][c + dc] for dc in range(cs)))
                if pop_rows >= max(3, int(0.60 * rs)):
                    rs = 1
            ws: list[PdfWord] = []
            for dr in range(rs):
                for dc in range(cs):
                    used[r + dr][c + dc] = True
                    ws.extend(cell_words[r + dr][c + dc])
            ws.sort(key=lambda w: (round(0.5 * (w.bbox[1] + w.bbox[3]) / 3.0), w.bbox[0]))
            txt = _html.escape(" ".join(w.text.strip() for w in ws if w.text.strip()))
            attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            tds.append(f"<td{attrs}>{txt}</td>")
        if tds:
            rows_html.append("<tr>" + "".join(tds) + "</tr>")
    if len(rows_html) < 4:
        return None
    eff_bb = (round(xs[c0], 2), round(ys[r0], 2), round(xs[c1], 2), round(ys[r1], 2))
    return "<table>" + "".join(rows_html) + "</table>", eff_bb


def rescue_collapsed_vector_grid_tables_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Rescue dense digital bordered tables when the VLM omitted `<table>` or emitted a hallucinated sliver.

    Pure ISO-32000 computational geometry (`pypdfium2` `ir.h_lines` × `ir.v_lines` + `ir.words`, pure pypdfium2):
      - Triggers ONLY on clean born-digital non-form, non-chart pages with a dense closed vector grid.
      - Case A (no existing `<table>`): requires `>= 5` rows, `>= 4` cols, `>= 150` grid words, `>= 0.35` words/cell.
      - Case B (existing `<table>` is a catastrophic hallucination): requires a huge closed grid (`>= 20` rows,
        `>= 8` cols, `>= 800` grid words) AND `< 0.05` token recall & `< 0.05` precision against the grid words.
    """
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or len(ir.widgets) >= 2:
        return 0
    if len(ir.words) < 150:
        return 0
    if any(str(r.get("category") or "").lower() == "chart" or r.get("chart_json") for r in regions):
        return 0
    all_content = "\n".join(str(r.get("content") or "") for r in regions)
    if any(cb in all_content for cb in ("☐", "☑", "[ ]", "[x]", "[X]")):
        return 0

    all_h = _merge_collinear_h_grid(ir.h_lines)
    all_v = _merge_collinear_v_grid(ir.v_lines)
    hs = [h for h in all_h if (h[1] - h[0]) >= 180.0]
    vs = [v for v in all_v if (v[1] - v[0]) >= 40.0]
    if len(hs) < 4 or len(vs) < 3:
        return 0

    good_h = [h for h in hs if sum(1 for v in vs if (h[0] - 8.0 <= v[2] <= h[1] + 8.0) and (v[0] - 8.0 <= h[2] <= v[1] + 8.0)) >= 3]
    good_v = [v for v in vs if sum(1 for h in good_h if (h[0] - 8.0 <= v[2] <= h[1] + 8.0) and (v[0] - 8.0 <= h[2] <= v[1] + 8.0)) >= 3]
    if len(good_h) < 4 or len(good_v) < 3:
        return 0

    ys = _cluster_coords([h[2] for h in good_h], tol=4.0)
    xs = _cluster_coords([v[2] for v in good_v], tol=4.0)
    r_cnt, c_cnt = len(ys) - 1, len(xs) - 1
    if r_cnt < 5 or c_cnt < 4:
        return 0
    gx0, gy0, gx1, gy1 = xs[0], ys[0], xs[-1], ys[-1]
    if (gx1 - gx0) < 250.0 or (gy1 - gy0) < 120.0:
        return 0

    in_w = [
        w
        for w in ir.words
        if (gx0 - 5.0) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (gx1 + 5.0)
        and (gy0 - 5.0) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (gy1 + 5.0)
    ]
    if len(in_w) < 150 or (len(in_w) / max(1, len(ir.words))) < 0.25 or (len(in_w) / max(1, r_cnt * c_cnt)) < 0.35:
        return 0

    has_tbl = "<table" in all_content.lower()
    if has_tbl:
        if r_cnt < 20 or c_cnt < 8 or len(in_w) < 800:
            return 0
        tbl_htmls = re.findall(r"<table\b[^>]*>.*?</table>", all_content, re.IGNORECASE | re.DOTALL)
        tbl_toks = Counter(t.lower() for th in tbl_htmls for t in _WORD_TOK_RE.findall(_TAG_STRIP_RE.sub(" ", th)))
        grid_toks = Counter(t.lower() for w in in_w for t in _WORD_TOK_RE.findall(w.text))
        if not grid_toks:
            return 0
        inter = sum((tbl_toks & grid_toks).values())
        rec = inter / max(1, sum(grid_toks.values()))
        prec = inter / max(1, sum(tbl_toks.values()))
        if rec >= 0.05 or prec >= 0.05:
            return 0

    built = _build_closed_grid_html(ir, xs, ys, all_h, all_v)
    if built is None:
        return 0
    tbl_html, eff_bb = built

    kept: list[dict[str, Any]] = []
    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        c_str = str(reg.get("content") or "")
        if has_tbl and (cat == "table" or "<table" in c_str.lower()):
            continue
        bb = reg.get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            cx = 0.5 * (float(bb[0]) + float(bb[2]))
            cy = 0.5 * (float(bb[1]) + float(bb[3]))
            if (gx0 - 12.0) <= cx <= (gx1 + 12.0) and (gy0 - 12.0) <= cy <= (gy1 + 12.0):
                continue
        kept.append(reg)

    kept.append({"bbox": list(eff_bb), "category": "table", "content": tbl_html})
    kept.sort(key=lambda r: (float(r["bbox"][1]) if isinstance(r.get("bbox"), (list, tuple)) and len(r["bbox"]) == 4 else 0.0, float(r["bbox"][0]) if isinstance(r.get("bbox"), (list, tuple)) and len(r["bbox"]) == 4 else 0.0))
    regions[:] = kept
    return 1


def dedup_overlapping_tables_a2(
    regions: list[dict[str, Any]],
    *,
    min_ioa: float = 0.78,
    min_row_ov: float = 0.70,
) -> int:
    """Pure 2D-geometry + verbatim row-containment NMS removing redundant overlapping duplicate tables."""
    tbl_idxs = [
        i
        for i, r in enumerate(regions)
        if str(r.get("category") or "").lower() == "table"
        and "<table" in str(r.get("content") or "").lower()
        and isinstance(r.get("bbox"), (list, tuple))
        and len(r["bbox"]) == 4
    ]
    if len(tbl_idxs) < 2:
        return 0

    def _area(b: list[float]) -> float:
        return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))

    def _row_sigs(html_s: str) -> list[str]:
        sigs: list[str] = []
        for tr in _TR_BLOCK_RE.findall(html_s):
            txt = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", tr)).strip().lower()
            txt = re.sub(r"(\d),(\d)", r"\1.\2", txt)
            if len(txt) >= 6:
                sigs.append(txt)
        return sigs

    meta = []
    for idx in tbl_idxs:
        bb = [float(v) for v in regions[idx]["bbox"]]
        c = str(regions[idx].get("content") or "")
        rsigs = _row_sigs(c)
        meta.append((idx, bb, _area(bb), rsigs, set(rsigs), len(rsigs)))

    drop: set[int] = set()
    for a_i in range(len(meta)):
        idx_a, bb_a, area_a, ra, sa, na = meta[a_i]
        if idx_a in drop:
            continue
        for b_i in range(a_i + 1, len(meta)):
            idx_b, bb_b, area_b, rb, sb, nb = meta[b_i]
            if idx_b in drop:
                continue
            ix = max(0.0, min(bb_a[2], bb_b[2]) - max(bb_a[0], bb_b[0]))
            iy = max(0.0, min(bb_a[3], bb_b[3]) - max(bb_a[1], bb_b[1]))
            inter_area = ix * iy
            if inter_area <= 0.0:
                continue
            ioa = inter_area / max(1e-6, min(area_a, area_b))
            if ioa < min_ioa:
                continue
            small_list, big_set = (ra, sb) if na <= nb else (rb, sa)
            if len(small_list) < 3:
                continue
            big_list = rb if na <= nb else ra
            if ioa >= 0.88:
                row_ov = sum(
                    1 for row_s in small_list
                    if (row_s in big_set) or (len(row_s) >= 16 and any(row_s in br for br in big_list))
                ) / float(len(small_list))
            else:
                row_ov = sum(1 for row_s in small_list if row_s in big_set) / float(len(small_list))
            if row_ov >= min_row_ov:
                if (na, area_a) >= (nb, area_b):
                    drop.add(idx_b)
                else:
                    drop.add(idx_a)
                    break

    if not drop:
        return 0
    regions[:] = [r for i, r in enumerate(regions) if i not in drop]
    return len(drop)


# ---------------------------------------------------------------------------
# Universal Pure Apache-2.0 Collapsed Multi-Number Table Column Splitter
# ---------------------------------------------------------------------------
_PLAIN_NUM_SPLIT_RE = re.compile(r"^[\+\-]?[$€£¥]?\d+(?:,\d{3})*(?:[\.:]\d+)?%?$")
_THOUSANDS_PART_RE = re.compile(r"^\d{3}$")


def _parse_plain_nums_cell(cell_html: str) -> list[str] | None:
    if any(ch in cell_html for ch in ("(", ")", "\u2013", "\u2014", "/", ";")):
        return None
    txt = _html.unescape(_TAG_STRIP_RE.sub(" ", cell_html)).strip()
    if not txt:
        return None
    toks = txt.split()
    if len(toks) < 3 or not all(_PLAIN_NUM_SPLIT_RE.match(t) for t in toks):
        return None
    if all("." not in t and ":" not in t and "," not in t and "%" not in t for t in toks):
        if len(toks) <= 3 and all(_THOUSANDS_PART_RE.match(t) for t in toks[1:]):
            return None
    return toks


def _verify_pdf_x_columns_a2(
    ir: PdfPageIR | None,
    rb: tuple[float, float, float, float] | None,
    row_tok_lists: list[list[str]],
    k_cols: int,
) -> bool:
    if ir is None or rb is None or (not ir.is_digital_pdf) or (not ir.tounicode_clean) or not ir.words:
        return k_cols >= 4 and all(any(("." in t or ":" in t) for t in row) for row in row_tok_lists)
    t_words = [w for w in ir.words if _box_contains_center(rb, w.bbox, pad=12.0)]
    if len(t_words) < 10:
        return k_cols >= 4 and all(any(("." in t or ":" in t) for t in row) for row in row_tok_lists)
    lines: list[list[PdfWord]] = []
    for w in sorted(t_words, key=lambda x: (round(0.5 * (x.bbox[1] + x.bbox[3]), 1), x.bbox[0])):
        ym = 0.5 * (w.bbox[1] + w.bbox[3])
        if lines and abs(ym - 0.5 * (lines[-1][0].bbox[1] + lines[-1][0].bbox[3])) <= 4.5:
            lines[-1].append(w)
        else:
            lines.append([w])
    for ln in lines:
        ln.sort(key=lambda x: x.bbox[0])

    matched_col_xs: list[list[float]] = [[] for _ in range(k_cols)]
    matched_rows = 0
    for rtoks in row_tok_lists:
        for ln in lines:
            ltexts = [w.text.strip() for w in ln]
            if len(ltexts) < k_cols:
                continue
            found = False
            for st in range(len(ltexts) - k_cols + 1):
                if ltexts[st : st + k_cols] == rtoks:
                    gaps = [ln[st + j + 1].bbox[0] - ln[st + j].bbox[2] for j in range(k_cols - 1)]
                    if min(gaps) >= 3.0:
                        for j in range(k_cols):
                            matched_col_xs[j].append(0.5 * (ln[st + j].bbox[0] + ln[st + j].bbox[2]))
                        matched_rows += 1
                    found = True
                    break
            if found:
                break
    if matched_rows < min(3, len(row_tok_lists)):
        return False
    for j in range(k_cols):
        xs = sorted(matched_col_xs[j])
        if (xs[-1] - xs[0]) > 22.0:
            return False
    return True


def split_collapsed_table_numcols_a2(regions: list[dict[str, Any]], ir: PdfPageIR | None) -> int:
    """Split uniformly collapsed plain-numeric multi-column `<td>` cells verified by `PdfPageIR` X-alignment."""
    total_splits = 0
    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if "<table" not in html_str.lower():
            continue
        bb_raw = reg.get("bbox")
        rb = tuple(float(v) for v in bb_raw) if isinstance(bb_raw, (list, tuple)) and len(bb_raw) == 4 else None

        def _split_one(m_tbl: re.Match[str], _rb: tuple[float, float, float, float] | None = rb) -> str:
            nonlocal total_splits
            tbl = m_tbl.group(0)
            rows_m = list(_TR_PARTS_RE.finditer(tbl))
            if len(rows_m) < 4:
                return tbl
            parsed_rows = [(rm, list(_CELL_PARTS_RE.finditer(rm.group(2)))) for rm in rows_m]
            max_cols = max((len(c) for _, c in parsed_rows), default=0)
            if max_cols == 0:
                return tbl
            col_splits: dict[int, int] = {}
            for ci in range(max_cols):
                cand_rows: list[tuple[int, list[str]]] = []
                for ri, (_, cells) in enumerate(parsed_rows):
                    if ci >= len(cells):
                        continue
                    attr = cells[ci].group(2)
                    if _CS_ATTR_RE.search(attr) or _RS_ATTR_RE.search(attr):
                        continue
                    toks = _parse_plain_nums_cell(cells[ci].group(3))
                    if toks is not None:
                        cand_rows.append((ri, toks))
                if len(cand_rows) < 4:
                    continue
                k_val, cnt = Counter(len(t) for _, t in cand_rows).most_common(1)[0]
                if cnt < 4 or k_val < 3 or cnt < 0.70 * len(cand_rows):
                    continue
                matched_toks = [t for _, t in cand_rows if len(t) == k_val]
                if _verify_pdf_x_columns_a2(ir, _rb, matched_toks, k_val):
                    col_splits[ci] = k_val
            if not col_splits:
                return tbl

            out_parts: list[str] = []
            last_end = 0
            for _ri, (rm, cells) in enumerate(parsed_rows):
                out_parts.append(tbl[last_end : rm.start()])
                new_cells: list[str] = []
                for ci, cm in enumerate(cells):
                    tag, attr, inner = cm.group(1), cm.group(2), cm.group(3)
                    if ci in col_splits:
                        k_val = col_splits[ci]
                        toks = _parse_plain_nums_cell(inner)
                        if toks is not None and len(toks) == k_val and not _CS_ATTR_RE.search(attr) and not _RS_ATTR_RE.search(attr):
                            for t in toks:
                                new_cells.append(f"<{tag}{attr}>{_html.escape(t)}</{tag}>")
                            total_splits += 1
                            continue
                        csm = _CS_ATTR_RE.search(attr)
                        new_cs = (int(csm.group(1)) + k_val - 1) if csm else k_val
                        new_cells.append(f"<{tag}{_set_colspan(attr, new_cs)}>{inner}</{tag}>")
                    else:
                        new_cells.append(cm.group(0))
                out_parts.append(f"{rm.group(1)}{''.join(new_cells)}{rm.group(3)}")
                last_end = rm.end()
            out_parts.append(tbl[last_end:])
            return "".join(out_parts)

        new_html = _TABLE_TAG_BLOCK_RE.sub(_split_one, html_str)
        if new_html != html_str:
            reg["content"] = new_html
    return total_splits


# ---------------------------------------------------------------------------
# Pure Apache-2.0 ISO-32000 PDF Table Grounding & Physical Verifier (pure pypdfium2)
# ---------------------------------------------------------------------------

_V_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?")
_V_WORD_RE = re.compile(r"[A-Za-z0-9]{2,}")

class _W3CTableGridParser(_HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[tuple[int, int, str, int]]] = []
        self._in_tr = False
        self._in_cell = False
        self._cell_rs = 1
        self._cell_cs = 1
        self._cell_buf: list[str] = []
        self._cell_br = 0
        self._cur_row: list[tuple[int, int, str, int]] = []
        self.open_table = 0
        self.close_table = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            self.open_table += 1
        elif t == "br" and self._in_cell:
            self._cell_br += 1
            self._cell_buf.append(" ")
        elif t == "tr":
            if self._in_tr and self._cur_row:
                self.rows.append(self._cur_row)
            self._in_tr = True
            self._cur_row = []
        elif t in ("td", "th"):
            if self._in_cell:
                self._finish_cell()
            self._in_cell = True
            self._cell_buf = []
            self._cell_br = 0
            amap = {k.lower(): (v or "") for k, v in attrs}
            try:
                self._cell_rs = max(1, min(50, int(re.findall(r"\d+", amap.get("rowspan", "1"))[0])))
            except Exception:
                self._cell_rs = 1
            try:
                self._cell_cs = max(1, min(50, int(re.findall(r"\d+", amap.get("colspan", "1"))[0])))
            except Exception:
                self._cell_cs = 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "table":
            self.close_table += 1
        elif t in ("td", "th") and self._in_cell:
            self._finish_cell()
        elif t == "tr" and self._in_tr:
            if self._in_cell:
                self._finish_cell()
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._cur_row = []
            self._in_tr = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_buf.append(data)

    def _finish_cell(self) -> None:
        txt = " ".join("".join(self._cell_buf).split())
        self._cur_row.append((self._cell_rs, self._cell_cs, txt, self._cell_br))
        self._in_cell = False
        self._cell_buf = []
        self._cell_br = 0

    def finalize(self) -> None:
        if self._in_cell:
            self._finish_cell()
        if self._in_tr and self._cur_row:
            self.rows.append(self._cur_row)
            self._cur_row = []
            self._in_tr = False


def extract_pdf_table_grounding_a2(
    ir: PdfPageIR,
    bbox_norm: tuple[float, float, float, float],
    *,
    pad_norm: float = 20.0,
    max_total_chars: int = 3800,
    derot_cw: int = 0,
) -> dict[str, Any]:
    """Build exact `[ISO-32000 PDF TABLE GROUNDING]` context purely from Apache-2.0 `PdfPageIR` (pure pypdfium2)."""
    if not (ir.is_digital_pdf and ir.tounicode_clean and not ir.is_garbled_text and ir.words):
        return {"has_pdf_signal": False, "inside": [], "n_rows": 0, "n_hlines": 0, "n_vlines": 0, "context": ""}

    rx0 = max(0.0, float(bbox_norm[0]) - pad_norm)
    ry0 = max(0.0, float(bbox_norm[1]) - pad_norm)
    rx1 = min(1000.0, float(bbox_norm[2]) + pad_norm)
    ry1 = min(1000.0, float(bbox_norm[3]) + pad_norm)
    rw, rh = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)

    def _in_box(b: tuple[float, float, float, float], bx: tuple[float, float, float, float]) -> bool:
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        return bx[0] <= cx <= bx[2] and bx[1] <= cy <= bx[3]

    if derot_cw == 180:
        raw_in = [w for w in ir.words if w.text.strip() and _in_box(w.bbox, (rx0, ry0, rx1, ry1))]
        rot_box = (max(0.0, 1000.0 - rx1), max(0.0, 1000.0 - ry1), min(1000.0, 1000.0 - rx0), min(1000.0, 1000.0 - ry0))
        rot_in = [w for w in ir.words if w.text.strip() and _in_box(w.bbox, rot_box)]
        chosen = raw_in if len(raw_in) >= len(rot_in) else rot_in
        inside = [
            (1000.0 - w.bbox[2], 1000.0 - w.bbox[3], 1000.0 - w.bbox[0], 1000.0 - w.bbox[1], w.text.strip())
            for w in chosen
        ]
        if chosen:
            rx0 = min(w[0] for w in inside)
            ry0 = min(w[1] for w in inside)
            rx1 = max(w[2] for w in inside)
            ry1 = max(w[3] for w in inside)
            rw, rh = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)
    elif derot_cw == 0:
        inside = [
            (w.bbox[0], w.bbox[1], w.bbox[2], w.bbox[3], w.text.strip())
            for w in ir.words
            if w.text.strip() and _in_box(w.bbox, (rx0, ry0, rx1, ry1))
        ]
    else:
        return {"has_pdf_signal": False, "inside": [], "n_rows": 0, "n_hlines": 0, "n_vlines": 0, "context": ""}

    if len(inside) < 6:
        return {"has_pdf_signal": False, "inside": inside, "n_rows": 0, "n_hlines": 0, "n_vlines": 0, "context": ""}

    inside.sort(key=lambda w: (0.5 * (w[1] + w[3]), w[0]))
    rows: list[list[tuple[float, float, float, float, str]]] = []
    for w in inside:
        wcy = 0.5 * (w[1] + w[3])
        wh = max(4.0, w[3] - w[1])
        if rows:
            last = rows[-1]
            lcy = sum(0.5 * (u[1] + u[3]) for u in last) / len(last)
            lh = sum(max(4.0, u[3] - u[1]) for u in last) / len(last)
            if abs(wcy - lcy) <= max(3.5, 0.50 * min(wh, lh)):
                last.append(w)
                continue
        rows.append([w])

    hlines: list[float] = []
    vlines: list[float] = []
    if derot_cw == 0:
        for s in ir.h_lines:
            if s.x1 < rx0 or s.x0 > rx1 or s.y0 < ry0 or s.y0 > ry1:
                continue
            if (s.x1 - s.x0) >= 0.20 * rw:
                hlines.append(s.y0)
        for s in ir.v_lines:
            if s.x0 < rx0 or s.x0 > rx1 or s.y1 < ry0 or s.y0 > ry1:
                continue
            if (s.y1 - s.y0) >= 0.15 * rh:
                vlines.append(s.x0)
    hc = _cluster_coords(hlines, tol=3.5)
    vc = _cluster_coords(vlines, tol=3.5)

    sections: list[str] = []
    if hc or vc:
        v_pcts = [int(round((vx - rx0) / rw * 100.0)) for vx in vc[:18]]
        sections.append(f"GRID: hlines={len(hc)} vlines={len(vc)} v_x%={v_pcts}")

    row_strs: list[str] = []
    budget = max_total_chars - (len(sections[0]) + 40 if sections else 40)
    used = 0
    for ri, r in enumerate(rows, 1):
        r.sort(key=lambda w: w[0])
        cells: list[str] = []
        cur: list[str] = []
        prev_x1 = r[0][0]
        for wx0, wy0, wx1, wy1, wt in r:
            fh = max(5.0, wy1 - wy0)
            if cur and (wx0 - prev_x1) > max(8.5, 0.95 * fh):
                cells.append(" ".join(cur))
                cur = [wt]
            else:
                cur.append(wt)
            prev_x1 = wx1
        if cur:
            cells.append(" ".join(cur))
        ln = f"R{ri:02d}: " + " | ".join(cells)
        if used + len(ln) + 1 > budget:
            row_strs.append(f"...(total_pdf_rows={len(rows)})")
            break
        row_strs.append(ln)
        used += len(ln) + 1

    sections.append(f"PDF_TABLE_ROWS (total={len(rows)}):\n" + "\n".join(row_strs))
    body = "\n".join(sections)
    return {
        "has_pdf_signal": True,
        "inside": inside,
        "n_rows": len(rows),
        "n_hlines": len(hc),
        "n_vlines": len(vc),
        "context": f"[ISO-32000 PDF TABLE GROUNDING]\n{body}",
    }


def audit_table_physical_a2(
    table_html: str,
    inside_words: list[tuple[float, float, float, float, str]] | None = None,
    bbox_norm: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Zero-GT Apache-2.0 physical quality audit for any HTML table."""
    p = _W3CTableGridParser()
    try:
        p.feed(table_html or "")
        p.finalize()
    except Exception:
        return {"score": 0.0, "defect": True, "reasons": ["parse_error"], "valid": False, "n_rows": 0, "modal_cols": 0}

    n_rows = len(p.rows)
    if n_rows == 0:
        return {"score": 0.0, "defect": True, "reasons": ["empty_table"], "valid": False, "n_rows": 0, "modal_cols": 0}

    occ: dict[tuple[int, int], tuple[int, str]] = {}
    row_widths: list[int] = []
    row_sigs: list[str] = []
    col_cells: dict[int, list[str]] = {}
    hdr_spans: list[tuple[int, int, str]] = []
    all_vlm_words: Counter[str] = Counter()
    all_vlm_nums: Counter[str] = Counter()
    n_nonempty = 0
    has_complex_hdr = False
    n_br_packed = 0

    for r_idx, row in enumerate(p.rows):
        c_idx = 0
        sig_parts = []
        br_multi = 0
        for rs, cs, txt, br_c in row:
            while (r_idx, c_idx) in occ:
                c_idx += 1
            for dr in range(rs):
                for dc in range(cs):
                    occ[(r_idx + dr, c_idx + dc)] = (cs, txt if dr == 0 and dc == 0 else "")
            if txt:
                n_nonempty += 1
            if br_c >= 1:
                br_multi += 1
            if r_idx <= 2 and (rs > 1 or cs > 1):
                has_complex_hdr = True
            if r_idx <= 2 and txt:
                hdr_spans.append((c_idx, c_idx + cs - 1, txt))
            if r_idx >= 1 and cs == 1 and txt:
                col_cells.setdefault(c_idx, []).append(txt)
            sig_parts.append(txt.lower())
            for w in _V_WORD_RE.findall(txt.lower()):
                all_vlm_words[w] += 1
            for nm in _V_NUM_RE.findall(txt):
                all_vlm_nums[nm.replace(",", "").rstrip("%")] += 1
            c_idx += cs
        if br_multi >= 3:
            n_br_packed += 1
        w_row = c_idx
        while (r_idx, w_row) in occ:
            w_row += 1
        row_widths.append(w_row)
        sig = "|".join(sig_parts)
        if len(sig) >= 8:
            row_sigs.append(sig)

    w_counts = Counter(row_widths)
    modal_cols = w_counts.most_common(1)[0][0] if w_counts else 0
    ragged_rows = sum(1 for w in row_widths if w != modal_cols)
    ragged_rate = ragged_rows / float(max(1, n_rows))
    unclosed = int(p.open_table != p.close_table or p.open_table == 0)
    consec_dups = sum(1 for i in range(1, len(row_sigs)) if row_sigs[i] == row_sigs[i - 1])
    dup_rate = consec_dups / float(max(1, len(row_sigs)))

    pdf_word_recall = 1.0
    pdf_num_recall = 1.0
    pdf_row_recall = 1.0
    col_x_mono = 1.0
    col_x_tight = 1.0
    header_x_align = 1.0
    pdf_n_rows = 0
    pdf_tot_nums = 0
    has_pdf = False

    if inside_words and len(inside_words) >= 10:
        has_pdf = True
        bw = max(1.0, (bbox_norm[2] - bbox_norm[0]) if bbox_norm else (max(w[2] for w in inside_words) - min(w[0] for w in inside_words)))
        p_words: Counter[str] = Counter()
        p_nums: Counter[str] = Counter()
        tok_coords: dict[str, list[tuple[float, float]]] = {}
        heights = [max(3.0, wy1 - wy0) for _, wy0, _, wy1, _ in inside_words]
        med_h = _statistics.median(heights) if heights else 10.0

        in_sorted = sorted(inside_words, key=lambda t: (0.5 * (t[1] + t[3]), t[0]))
        y_lines: list[list[str]] = []
        cur_y = None
        for wx0, wy0, wx1, wy1, wt in in_sorted:
            cx, cy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
            if cur_y is None or abs(cy - cur_y) > 0.55 * med_h:
                y_lines.append([])
                cur_y = cy
            for tok in _V_WORD_RE.findall(wt.lower()):
                p_words[tok] += 1
                y_lines[-1].append(tok)
                if len(tok) >= 3:
                    tok_coords.setdefault(tok, []).append((cx, cy))
            for nm in _V_NUM_RE.findall(wt):
                nc = nm.replace(",", "").rstrip("%")
                if nc:
                    p_nums[nc] += 1
                    if len(nc) >= 2:
                        tok_coords.setdefault(nc, []).append((cx, cy))

        pdf_n_rows = len(y_lines)
        pdf_tot_nums = sum(p_nums.values())
        if sum(p_words.values()) >= 8:
            pdf_word_recall = sum(min(all_vlm_words[t], p_words[t]) for t in p_words) / float(sum(p_words.values()))
        if pdf_tot_nums >= 4:
            pdf_num_recall = sum(min(all_vlm_nums[t], p_nums[t]) for t in p_nums) / float(pdf_tot_nums)
        sig_lines = [ln for ln in y_lines if len(ln) >= 2]
        if len(sig_lines) >= 3:
            cov_lines = sum(1 for ln in sig_lines if sum(1 for t in ln if all_vlm_words[t] > 0) / float(len(ln)) >= 0.40)
            pdf_row_recall = cov_lines / float(len(sig_lines))

        uniq_tok_x = {t: coords[0][0] for t, coords in tok_coords.items() if len(coords) == 1}
        col_xs: dict[int, list[float]] = {}
        for c_idx, txts in col_cells.items():
            xs = []
            for cell_t in txts:
                c_xs = [uniq_tok_x[tok] for tok in _V_WORD_RE.findall(cell_t.lower()) if tok in uniq_tok_x]
                c_xs += [uniq_tok_x[nm.replace(",", "").rstrip("%")] for nm in _V_NUM_RE.findall(cell_t) if nm.replace(",", "").rstrip("%") in uniq_tok_x]
                if c_xs:
                    xs.append(_statistics.median(c_xs))
            if len(xs) >= 2:
                col_xs[c_idx] = xs

        if len(col_xs) >= 2:
            cols_sorted = sorted(col_xs.keys())
            meds = [_statistics.median(col_xs[c]) for c in cols_sorted]
            inversions = sum(1 for i in range(len(meds) - 1) if meds[i] > meds[i + 1] + 0.02 * bw)
            col_x_mono = max(0.0, 1.0 - inversions / float(max(1, len(meds) - 1)))
            col_w_est = bw / float(max(2, modal_cols))
            bad_spread = 0
            for c in cols_sorted:
                xs = sorted(col_xs[c])
                iqr = xs[int(0.8 * (len(xs) - 1))] - xs[int(0.2 * (len(xs) - 1))]
                if iqr > max(1.15 * col_w_est, 0.18 * bw):
                    bad_spread += 1
            col_x_tight = max(0.0, 1.0 - bad_spread / float(len(cols_sorted)))

            col_med = {c: _statistics.median(col_xs[c]) for c in cols_sorted}
            h_checked = h_ok = 0
            for ca, cb, htxt in hdr_spans:
                if ca not in col_med or cb not in col_med:
                    continue
                h_xs = [uniq_tok_x[tok] for tok in _V_WORD_RE.findall(htxt.lower()) if tok in uniq_tok_x]
                if not h_xs:
                    continue
                h_checked += 1
                hx = _statistics.median(h_xs)
                lo = min(col_med[ca], col_med[cb]) - max(0.6 * col_w_est, 15.0)
                hi = max(col_med[ca], col_med[cb]) + max(0.6 * col_w_est, 15.0)
                if lo <= hx <= hi:
                    h_ok += 1
            if h_checked >= 2:
                header_x_align = h_ok / float(h_checked)

    reasons = []
    if unclosed:
        reasons.append("unclosed")
    if ragged_rate > 0.04:
        reasons.append(f"ragged({ragged_rate:.2f})")
    if dup_rate > 0.08:
        reasons.append(f"dup({dup_rate:.2f})")
    if has_pdf and pdf_row_recall < 0.88:
        reasons.append(f"low_rrec({pdf_row_recall:.2f})")
    if has_pdf and pdf_tot_nums >= 6 and pdf_num_recall < 0.90:
        reasons.append(f"low_nrec({pdf_num_recall:.2f})")
    if has_pdf and pdf_n_rows >= 6 and n_rows < int(0.82 * pdf_n_rows):
        reasons.append(f"short_rows({n_rows}/{pdf_n_rows})")
    if has_pdf and col_x_mono < 0.99:
        reasons.append(f"col_inv({col_x_mono:.2f})")
    if has_pdf and col_x_tight < 0.80:
        reasons.append(f"col_shift({col_x_tight:.2f})")
    if has_pdf and header_x_align < 0.80:
        reasons.append(f"hdr_shift({header_x_align:.2f})")

    score = (
        0.20 * (1.0 - min(1.0, ragged_rate * 2.5))
        + 0.10 * (1.0 - unclosed)
        + 0.10 * (1.0 - min(1.0, dup_rate * 3.0))
        + 0.18 * pdf_row_recall
        + 0.18 * pdf_num_recall
        + 0.10 * col_x_mono
        + 0.07 * col_x_tight
        + 0.07 * header_x_align
    )
    return {
        "valid": not unclosed and n_rows >= 1,
        "score": round(score, 4),
        "defect": bool(reasons),
        "reasons": reasons,
        "n_rows": n_rows,
        "modal_cols": modal_cols,
        "n_nonempty": n_nonempty,
        "ragged_rate": round(ragged_rate, 3),
        "dup_rate": round(dup_rate, 3),
        "pdf_word_recall": round(pdf_word_recall, 3),
        "pdf_num_recall": round(pdf_num_recall, 3),
        "pdf_row_recall": round(pdf_row_recall, 3),
        "pdf_n_rows": pdf_n_rows,
        "pdf_tot_nums": pdf_tot_nums,
        "col_x_mono": round(col_x_mono, 3),
        "col_x_tight": round(col_x_tight, 3),
        "header_x_align": round(header_x_align, 3),
        "has_pdf": has_pdf,
        "has_complex_hdr": has_complex_hdr,
        "n_br_packed": n_br_packed,
    }


def collapse_stacked_top_banner_rows_a2(regions: list[dict[str, Any]]) -> int:
    """Collapse >=2 consecutive single-cell full-width title banner rows at the top of an HTML table into 1 banner row.

    Pure HTML structural hygiene (works on digital PDFs, scans, and rotated pages; zero PDF dependency):
    When a table starts with 2..5 stacked `<tr><td colspan="W">...</td></tr>` title rows (each a single cell
    spanning >= 3 cols) followed by a multi-column row (`>= 2` cells), combining them into a single
    `<tr><td colspan="W">...<br>...</td></tr>` row preserves 100% of title text while preventing downstream
    parsers from misclassifying title banners as column header rows.
    """
    collapsed = 0
    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if "<table" not in html_str.lower() or "colspan" not in html_str.lower():
            continue

        def _fix_tbl(m_tbl: re.Match[str]) -> str:
            nonlocal collapsed
            tbl = m_tbl.group(0)
            tr_ms = list(_TR_PARTS_RE.finditer(tbl))
            if len(tr_ms) < 10:
                return tbl
            n_top = 0
            top_bodies: list[str] = []
            top_cs = 0
            top_tag = "td"
            for tm in tr_ms[:5]:
                cells = list(_CELL_PARTS_RE.finditer(tm.group(2)))
                if len(cells) != 1:
                    break
                tag, attrs, body = cells[0].group(1), cells[0].group(2), cells[0].group(3)
                csm = _CS_ATTR_RE.search(attrs)
                rsm = _RS_ATTR_RE.search(attrs)
                cs = int(csm.group(1)) if csm else 1
                rs = int(rsm.group(1)) if rsm else 1
                if cs < 3 or rs > 1:
                    break
                if n_top > 0 and cs != top_cs:
                    break
                top_cs = cs
                top_tag = tag
                txt_b = body.strip()
                if txt_b:
                    top_bodies.append(txt_b)
                n_top += 1
            if n_top < 3 or n_top >= len(tr_ms):
                return tbl
            # Require the row directly after the stacked banners to be a multi-column row (>= 2 cells)
            next_cells = list(_CELL_PARTS_RE.finditer(tr_ms[n_top].group(2)))
            if len(next_cells) < 2:
                return tbl
            merged_body = "<br>".join(top_bodies)
            merged_tr = f'{tr_ms[0].group(1)}<{top_tag} colspan="{top_cs}">{merged_body}</{top_tag}>{tr_ms[0].group(3)}'
            collapsed += n_top - 1
            return tbl[: tr_ms[0].start()] + merged_tr + tbl[tr_ms[n_top - 1].end() :]

        new_html = _TABLE_TAG_BLOCK_RE.sub(_fix_tbl, html_str)
        if new_html != html_str:
            reg["content"] = new_html
    return collapsed


def _set_rowspan(attrs: str, new_rs: int) -> str:
    if _RS_ATTR_RE.search(attrs):
        if new_rs <= 1:
            return _RS_ATTR_RE.sub("", attrs)
        return _RS_ATTR_RE.sub(f'rowspan="{new_rs}"', attrs, count=1)
    if new_rs <= 1:
        return attrs
    return f'{attrs} rowspan="{new_rs}"'


def repair_expired_left_rowspans_a2(
    regions: list[dict[str, Any]],
    ir: PdfPageIR | None,
    *,
    derot_cw: int = 0,
) -> int:
    """Extend prematurely-expired left-hierarchy rowspans on born-digital tables using PDFium word X-alignment.

    Pure ISO-32000 computational geometry (pure pypdfium2): when a table starts with a flat header width `hdr_w >= 4`
    and leading-column `rowspan >= 2` cells, and downstream body rows become under-width (`< hdr_w`) right after
    a leading `rowspan` expires while their explicit cells align strictly better shifted right into the remaining
    columns (`< 0.40x` X-error and `< 35` norm units), increment the expired owner `rowspan` to restore alignment.
    """
    if ir is None or not (ir.is_digital_pdf and not ir.is_garbled_text and ir.tounicode_clean and ir.words):
        return 0
    repaired = 0
    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if "<table" not in html_str.lower() or "rowspan" not in html_str.lower():
            continue
        bb = reg.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        phys_rows = _extract_physical_table_rows_oriented((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])), ir, derot_cw=derot_cw)
        if not phys_rows:
            continue

        def _fix_one(m_tbl: re.Match[str], _phys_rows: list[Any] = phys_rows) -> str:
            nonlocal repaired
            tbl = m_tbl.group(0)
            tr_ms = list(_TR_PARTS_RE.finditer(tbl))
            if len(tr_ms) < 6:
                return tbl
            tr_wrappers: list[tuple[str, str]] = []
            parsed_rows: list[list[tuple[str, str, str, int, int]]] = []
            for tm in tr_ms:
                cells: list[tuple[str, str, str, int, int]] = []
                for cm in _CELL_PARTS_RE.finditer(tm.group(2)):
                    attrs = cm.group(2)
                    csm = _CS_ATTR_RE.search(attrs)
                    rsm = _RS_ATTR_RE.search(attrs)
                    cs = max(1, int(csm.group(1))) if csm else 1
                    rs = max(1, int(rsm.group(1))) if rsm else 1
                    cells.append((cm.group(1), attrs, cm.group(3), cs, rs))
                if cells:
                    tr_wrappers.append((tm.group(1), tm.group(3)))
                    parsed_rows.append(cells)
            if len(parsed_rows) < 6:
                return tbl
            widths, occ_list = _row_logical_grid_info(parsed_rows)
            hdr_w = widths[0]
            if hdr_w < 4 or len(parsed_rows[0]) != hdr_w or any(c[3] != 1 or c[4] != 1 for c in parsed_rows[0]):
                return tbl
            has_early_rs = any(
                widths[ri] == hdr_w and any(c[4] >= 2 for c in parsed_rows[ri][:3])
                for ri in range(1, min(4, len(parsed_rows)))
            )
            n_under = sum(1 for ri in range(2, len(parsed_rows)) if 2 <= widths[ri] < hdr_w)
            if not (has_early_rs and n_under >= 2):
                return tbl

            col_x0s: list[list[float]] = [[] for _ in range(hdr_w)]
            col_x1s: list[list[float]] = [[] for _ in range(hdr_w)]
            for ri, cells in enumerate(parsed_rows):
                if widths[ri] != hdr_w or any(c[3] > 1 for c in cells):
                    continue
                free_c = [c for c in range(hdr_w) if c not in occ_list[ri]]
                if len(free_c) != len(cells):
                    continue
                tr_text = " ".join(c[2] for c in cells)
                best_pr = max(_phys_rows, key=lambda pr: _row_token_overlap(tr_text, pr), default=None)
                if best_pr is None or _row_token_overlap(tr_text, best_pr) < 0.50:
                    continue
                spans = _ground_row_cells_to_pdf_x(cells, best_pr)
                for fc, sp in zip(free_c, spans, strict=True):
                    if sp is not None:
                        col_x0s[fc].append(sp[0])
                        col_x1s[fc].append(sp[1])
            if not all(len(xs) >= 1 for xs in col_x0s):
                return tbl
            ci_med = [
                (sorted(col_x0s[c])[len(col_x0s[c]) // 2], sorted(col_x1s[c])[len(col_x1s[c]) // 2])
                for c in range(hdr_w)
            ]
            if not all(ci_med[c][0] < ci_med[c + 1][1] for c in range(hdr_w - 1)):
                return tbl

            work = [list(r) for r in parsed_rows]
            last_rs_owner: dict[int, tuple[int, int, int]] = {}
            n_ext = 0
            for ri in range(1, len(work)):
                w_cur, occ_cur = _row_logical_grid_info(work)
                occ = occ_cur[ri]
                cells = work[ri]
                free_c = [c for c in range(hdr_w) if c not in occ]
                missing_k = hdr_w - w_cur[ri]
                if missing_k >= 1 and len(cells) == len(free_c) - missing_k and all(c[3] == 1 for c in cells):
                    exp_cols = free_c[:missing_k]
                    if all(c in last_rs_owner and last_rs_owner[c][2] == ri - 1 for c in exp_cols):
                        tr_text = " ".join(c[2] for c in cells)
                        best_pr = max(_phys_rows, key=lambda pr: _row_token_overlap(tr_text, pr), default=None)
                        if best_pr is not None and _row_token_overlap(tr_text, best_pr) >= 0.50:
                            spans = _ground_row_cells_to_pdf_x(cells, best_pr)
                            c_un = 0.0
                            c_sh = 0.0
                            nc = 0
                            for j, sp in enumerate(spans):
                                if sp is None:
                                    continue
                                cx = 0.5 * (sp[0] + sp[1])
                                iu = ci_med[free_c[j]]
                                ish = ci_med[free_c[j + missing_k]]
                                c_un += abs(cx - 0.5 * (iu[0] + iu[1]))
                                c_sh += abs(cx - 0.5 * (ish[0] + ish[1]))
                                nc += 1
                            if nc >= 2 and c_sh < c_un * 0.40 and (c_sh / nc) < 35.0:
                                for c in exp_cols:
                                    ori, oci, _ = last_rs_owner[c]
                                    t, a, b, cs, rs = work[ori][oci]
                                    work[ori][oci] = (t, _set_rowspan(a, rs + 1), b, cs, rs + 1)
                                    last_rs_owner[c] = (ori, oci, ri)
                                n_ext += 1
                                w_cur, occ_cur = _row_logical_grid_info(work)
                                occ = occ_cur[ri]
                                free_c = [c for c in range(hdr_w) if c not in occ]
                ci_ptr = 0
                for cell_idx, cell in enumerate(work[ri]):
                    if ci_ptr >= len(free_c):
                        break
                    col_c = free_c[ci_ptr]
                    if cell[4] >= 2 and cell[3] == 1 and col_c <= 2:
                        last_rs_owner[col_c] = (ri, cell_idx, ri + cell[4] - 1)
                    ci_ptr += cell[3]

            if n_ext < 2:
                return tbl
            repaired += n_ext
            row_iter = iter(
                f"{tr_o}{''.join(f'<{t}{a}>{b}</{t}>' for t, a, b, _, _ in cells)}{tr_c}"
                for (tr_o, tr_c), cells in zip(tr_wrappers, work, strict=True)
            )
            return _TR_PARTS_RE.sub(lambda _, _it=row_iter: next(_it), tbl)

        new_html = _TABLE_TAG_BLOCK_RE.sub(_fix_one, html_str)
        if new_html != html_str:
            reg["content"] = new_html
    return repaired


def rescue_defective_region_grids_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Per-region closed-vector-grid physics rescue for collapsed-column or severely low-recall VLM tables.

    Pure ISO-32000 computational geometry (`pypdfium2` `ir.h_lines` x `ir.v_lines` + `ir.words`, pure pypdfium2):
    Inside an existing `<table>` region's bbox, if a clean closed vector grid exists (`>= 6` rows, `>= 4` cols,
    `>= 80` words) and the VLM table suffered either:
      1) Column collapse (`modal_w <= 2` while grid has `>= 4` active body columns and grid recall `>= 0.85`), OR
      2) Large-grid severe recall loss (`r_cnt >= 20`, `c_cnt >= 5`, `in_w >= 300`, `cur_nrec < 0.80` or `cur_rrec < 0.72`,
         while closed-grid HTML achieves `grid_nrec >= cur_nrec + 0.15` and `grid_nrec >= 0.92`),
    replace that table region with the exact deterministic closed-grid HTML reconstruction.
    """
    if not ir.is_digital_pdf or ir.is_garbled_text or not ir.tounicode_clean or len(ir.widgets) >= 2:
        return 0
    if len(ir.words) < 80 or len(ir.h_lines) < 6 or len(ir.v_lines) < 5:
        return 0
    if any(str(r.get("category") or "").lower() == "chart" or r.get("chart_json") for r in regions):
        return 0
    all_content = "\n".join(str(r.get("content") or "") for r in regions)
    if any(cb in all_content for cb in ("☐", "☑", "[ ]", "[x]", "[X]")):
        return 0

    all_h = _merge_collinear_h_grid(ir.h_lines)
    all_v = _merge_collinear_v_grid(ir.v_lines)
    rescued = 0

    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if html_str.lower().count("<table") != 1:
            continue
        bb = reg.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        bx0, by0, bx1, by1 = float(bb[0]) - 15.0, float(bb[1]) - 15.0, float(bb[2]) + 15.0, float(bb[3]) + 15.0
        hs = [seg for seg in all_h if seg[0] >= bx0 and seg[1] <= bx1 and by0 <= seg[2] <= by1 and (seg[1] - seg[0]) >= (bx1 - bx0) * 0.35]
        vs = [seg for seg in all_v if seg[0] >= by0 and seg[1] <= by1 and bx0 <= seg[2] <= bx1 and (seg[1] - seg[0]) >= min(40.0, (by1 - by0) * 0.25)]
        if len(hs) < 6 or len(vs) < 5:
            continue
        gh = [seg for seg in hs if sum(1 for v in vs if (seg[0] - 8.0 <= v[2] <= seg[1] + 8.0) and (v[0] - 8.0 <= seg[2] <= v[1] + 8.0)) >= 3]
        gv = [seg for seg in vs if sum(1 for hl in gh if (hl[0] - 8.0 <= seg[2] <= hl[1] + 8.0) and (seg[0] - 8.0 <= hl[2] <= seg[1] + 8.0)) >= 3]
        ys = _cluster_coords([seg[2] for seg in gh], tol=4.0)
        xs = _cluster_coords([seg[2] for seg in gv], tol=4.0)
        r_cnt, c_cnt = len(ys) - 1, len(xs) - 1
        if r_cnt < 6 or c_cnt < 4:
            continue
        in_w = [
            (w.bbox[0], w.bbox[1], w.bbox[2], w.bbox[3], w.text)
            for w in ir.words
            if (xs[0] - 5.0) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (xs[-1] + 5.0)
            and (ys[0] - 5.0) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (ys[-1] + 5.0)
        ]
        if len(in_w) < 80:
            continue

        parsed_rows: list[list[tuple[str, str, str, int, int]]] = []
        for tm in _TR_PARTS_RE.finditer(html_str):
            cells = []
            for cm in _CELL_PARTS_RE.finditer(tm.group(2)):
                attrs = cm.group(2)
                csm = _CS_ATTR_RE.search(attrs)
                rsm = _RS_ATTR_RE.search(attrs)
                cells.append((cm.group(1), attrs, cm.group(3), max(1, int(csm.group(1))) if csm else 1, max(1, int(rsm.group(1))) if rsm else 1))
            if cells:
                parsed_rows.append(cells)
        if len(parsed_rows) < 4:
            continue
        widths, _ = _row_logical_grid_info(parsed_rows)
        body_ws = [w for w in widths[2:] if w >= 1]
        if not body_ws:
            continue
        modal_w = max(set(body_ws), key=body_ws.count)

        a_cur = audit_table_physical_a2(html_str, in_w, (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
        nrec = float(a_cur.get("pdf_num_recall", 1.0))
        rrec = float(a_cur.get("pdf_row_recall", 1.0))

        is_collapsed = modal_w <= 2 and c_cnt >= 5 and r_cnt >= 40
        is_large_low_rec = r_cnt >= 60 and c_cnt >= 6 and len(in_w) >= 400 and (nrec < 0.75 or rrec < 0.70)
        if not (is_collapsed or is_large_low_rec):
            continue

        built = _build_closed_grid_html(ir, xs, ys, all_h, all_v)
        if built is None:
            continue
        grid_html, _eff_bb = built
        a_g = audit_table_physical_a2(grid_html, in_w, (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
        gn = float(a_g.get("pdf_num_recall", 0.0))

        accept = False
        if is_collapsed:
            g_trs = re.findall(r"<tr[^>]*>.*?</tr>", grid_html, re.S | re.I)
            g_ncells = [len(re.findall(r"<t[dh]\b", tr, re.I)) for tr in g_trs[2:]]
            g_mc = max(set(g_ncells), key=g_ncells.count) if g_ncells else 0
            if g_mc >= 4 and gn >= nrec - 0.02 and gn >= 0.85:
                accept = True
        elif gn >= nrec + 0.15 and gn >= 0.92:
            accept = True

        if accept:
            reg["content"] = grid_html
            rescued += 1
    return rescued
