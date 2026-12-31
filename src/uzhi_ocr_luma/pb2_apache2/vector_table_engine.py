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
from collections import Counter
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
                    len(txt) >= 4
                    and len(pos_phys) == len(txt)
                    and pos_phys.endswith("%") == txt.endswith("%")
                    and _edit_dist(txt, pos_phys) == 1
                    and _v_counts[pos_phys] < _p_counts[pos_phys]
                ):
                    verified += 1
                    table_changed = True
                    _v_counts[pos_phys] += 1
                    return open_t + body.replace(txt, pos_phys, 1) + close_t
                return m.group(0)

            rebuilt_rows.append(_TD_RE.sub(fix_cell, tr_html))

        if table_changed:
            row_iter = iter(rebuilt_rows)
            reg["content"] = _TR_BLOCK_RE.sub(lambda _, _it=row_iter: next(_it), html_str)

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


def repair_table_colspans_pdf_geom(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Repair inconsistent HTML table header/banner row widths via pure HTML + PDFium 1D Interval DP."""
    repaired = 0

    for reg in regions:
        if str(reg.get("category") or "").lower() != "table":
            continue
        html_str = str(reg.get("content") or "")
        if "<table" not in html_str.lower():
            continue
        rb = tuple(float(v) for v in reg["bbox"])
        phys_rows = _extract_physical_table_rows(rb, ir) if (ir.is_digital_pdf and ir.words) else []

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
            if modal_w < 3 or modal_cnt < max(2, int(len(widths) * 0.50)):
                return tbl

            changed_tbl = False

            # Rule A (Pure HTML, works on scans + digital): single-cell banner row -> span full remaining width
            # Never inflate an explicit multi-col banner (`cs > 1`) that already matches the subheader row directly below it!
            for ri, cells in enumerate(parsed_rows):
                if len(cells) == 1 and not occ_list[ri] and cells[0][4] == 1 and cells[0][3] < modal_w:
                    cur_cs = cells[0][3]
                    if cur_cs > 1 and ri + 1 < len(widths) and widths[ri + 1] == cur_cs:
                        continue
                    tag, attrs, body, _cs, rs = cells[0]
                    parsed_rows[ri] = [(tag, _set_colspan(attrs, modal_w), body, modal_w, rs)]
                    repaired += 1
                    changed_tbl = True

            # Rule B (Apache-2.0 PDFium 1D Geometric Interval DP for under-width header rows 0..3)
            if _phys_rows:
                # Recompute widths after Rule A
                widths, occ_list = _row_logical_grid_info(parsed_rows)
                # Learn physical column x-intervals from modal-width body rows
                col_x0s: list[list[float]] = [[] for _ in range(modal_w)]
                col_x1s: list[list[float]] = [[] for _ in range(modal_w)]
                for ri, cells in enumerate(parsed_rows):
                    if widths[ri] != modal_w or occ_list[ri] or len(cells) != modal_w:
                        continue
                    # Match this HTML row to best physical row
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
                    # Verify columns progress monotonically left-to-right
                    if all(col_intervals[c][0] < col_intervals[c + 1][1] for c in range(modal_w - 1)):
                        for ri in range(min(4, len(parsed_rows))):
                            cells = parsed_rows[ri]
                            if widths[ri] >= modal_w or occ_list[ri] or len(cells) < 2:
                                continue
                            if any(c[4] > 1 for c in cells):
                                continue
                            # Skip multi-panel repeating headers (e.g. side-by-side IRS tax tables repeating an entire panel)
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
                            assign, dp_cost, naive_cost = _solve_1d_interval_dp(
                                spans, col_intervals, allow_leading_stub=False
                            )
                            if assign is not None and dp_cost < naive_cost * 0.65:
                                new_row: list[tuple[str, str, str, int, int]] = []
                                for (tag, attrs, body, _cs, rs), (a, b) in zip(cells, assign, strict=True):
                                    span_w = b - a + 1
                                    new_row.append((tag, _set_colspan(attrs, span_w), body, span_w, rs))
                                parsed_rows[ri] = new_row
                                repaired += 1
                                changed_tbl = True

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
            rs = 1
            while r + rs < r1:
                if any(used[r + rs][cc] or _has_h_sep(r + rs, cc) for cc in range(c, c + cs)):
                    break
                if any(_has_v_sep(cc, r + rs) for cc in range(c + 1, c + cs)):
                    break
                rs += 1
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

    Pure ISO-32000 computational geometry (`pypdfium2` `ir.h_lines` × `ir.v_lines` + `ir.words`, zero fitz):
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
