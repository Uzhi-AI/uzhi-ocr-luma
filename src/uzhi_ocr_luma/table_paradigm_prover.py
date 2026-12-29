"""Opt-in Neuro-Symbolic Table Paradigm Prover for Uzhi-OCR Luma (zero PyTorch dependency).

Implements production-safe, pure-CPU runtime primitives from the Six-Paradigm Small-Model
Table Breakthrough suite:
  1. Backward-causal OTSL (`<fcel>/<ecel>/<ched>/<lcel>/<ucel>/<xcel>/<nl>`) lossless codec
     and mathematically exact Incremental Rectangular Partition Automaton (`OTSLGridFSM`)
     that guarantees 0 illegal 2x2 L-shapes and 0 ragged rows;
  2. O(L) dynamic-programming axis split extraction (`extract_axis_splits_dp`), exact
     0-L-shape rectangular tiling closure (`solve_rectangular_tiling_otsl`), and optional
     pure-CPU ONNX runner (`OnnxZeroGridFieldRunner`) for `ZeroGridFieldNetV2`;
  3. Zero-human-label Topology Conservation Kernel (area conservation + multi-numeric
     column collapse detection) and Exact `Decimal` Accounting Conservation Kernel
     (with hierarchical parent-child subtotal guard) pinpointing suspect `(row, col)` cells;
  4. Zero-regression balanced-`$...$` cross-scale cell canonicalizer (`repair_topology=False`
     default, never inflating ragged HTML tables with spurious empty `<td>` tags).
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

OTSL_STRUCT_TOKENS = ("<fcel>", "<ecel>", "<ched>", "<lcel>", "<ucel>", "<xcel>", "<nl>")
OTSL_END_TOKEN = "<end_table>"
_OTSL_SPLIT_RE = re.compile(r"(<fcel>|<ecel>|<ched>|<lcel>|<ucel>|<xcel>|<nl>|<end_table>)")
_TABLE_TAG_DEPTH_RE = re.compile(r"<(/?)table\b[^>]*>", re.I)
_CELL_INNER_RE = re.compile(r"(<(?:td|th)\b[^>]*>)(.*?)(</(?:td|th)>)", re.I | re.S)

_PAIRED_LEFT_LBRACK_RE = re.compile(
    r"\\left\s*\\lbrack\s*((?:(?!\\left\b|\\right\b).)*?)\s*\\right\s*\\rbrack\b"
)
_PAIRED_LEFT_PAREN_RE = re.compile(r"\\left\s*\(\s*((?:(?!\\left\b|\\right\b).)*?)\s*\\right\s*\)")
_PAIRED_LEFT_SQ_RE = re.compile(r"\\left\s*\[\s*((?:(?!\\left\b|\\right\b).)*?)\s*\\right\s*\]")
_PAIRED_LEFT_BAR_RE = re.compile(r"\\left\s*\|\s*((?:(?!\\left\b|\\right\b).)*?)\s*\\right\s*\|")
_INLINE_MATH_CELL_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)(?!\d)")
_CURRENCY_PROSE_BETWEEN_DOLLARS_RE = re.compile(r"^\d[\d,.]*\s+[A-Za-z]")
_MATHRM_SPACE_RE = re.compile(r"\\mathrm\{([A-Za-z](?:\s+[A-Za-z])+)\}")
_SPACES_RE = re.compile(r"\s+")

_TOTAL_ROW_RE = re.compile(
    r"^\s*(?:[\(\[（【]?\s*[一二三四五六七八九十\d]+[、.)）\]】]?\s*)?"
    r"(?!(?:其中|含|不含|减|加|不计入|计入|占|转入|非合并|非合计|上述|按|说明|注|上期结转|期初结转|结转))"
    r"(?!.*(?:不含税|转入|结转|不计入|非合并|说明|比例|项数|户数|人数|股数|份数|%|％))"
    r"(?!.*\b(?:growth|margin|ratio|rate|percent|yoy|qoq|employees|shares|headcount|staff|items|pages|units|count|number|persons|customers|accounts)\b)"
    r"(?:(?:合计|总计|小计|总和|合计金额|资产总计|负债合计|所有者权益合计|股东权益合计|"
    r"营业总收入|营业总成本|total|subtotal|grand\s+total|sum\b)|"
    r"[\u4e00-\u9fff()（）或及与、/]{1,28}(?:合计|总计|小计)|"
    r"[A-Za-z][A-Za-z0-9\s&/\-,]{0,36}\b(?:total|subtotal)\b)"
    r"(?:\s*[\(\（][^)\）]{1,12}[\)\）])?(?:$|[\s:：)\]】）])",
    re.I,
)
_BREAKDOWN_SUBROW_RE = re.compile(
    r"^\s*(?:[\(\[（【]?\s*[一二三四五六七八九十\d]+[、.)）\]】]?\s*)?"
    r"(?:其中|其中包括|包括|含|of\s+which|including|thereof)(?:\s*[:：]|\s+)",
    re.I,
)
_NON_ADDITIVE_ROW_RE = re.compile(
    r"(?:率|比|%|占比|比重|毛利率|净利率|增速|同比|环比|每股|单价|均价|平均|ratio|rate|margin|growth|avg|mean|eps|yoy)",
    re.I,
)
_PERCENT_COL_RE = re.compile(r"(?:占比|比重|比例|构成|份额|%|percent|share|weight)", re.I)
_MULTI_NUM_COLLAPSE_RE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+\.\d+)(?:\s+(?:\d{1,3}(?:,\d{3})+|\d+\.\d+)){2,}")


@dataclass(frozen=True)
class ProverGridCell:
    row: int
    col: int
    rowspan: int
    colspan: int
    text: str = ""
    is_header: bool = False


class _StrictHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cells: list[ProverGridCell] = []
        self._occupied: set[tuple[int, int]] = set()
        self._table_depth = 0
        self._done_first = False
        self._in_thead = False
        self._in_row = False
        self._row = -1
        self._active: tuple[int, int, int, int, bool, list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            if self._done_first:
                return
            self._table_depth += 1
            return
        if self._table_depth != 1 or self._done_first:
            return
        if tag == "thead":
            self._in_thead = True
        elif tag == "tr":
            self._in_row = True
            self._row += 1
        elif tag in ("td", "th") and self._in_row:
            if self._active is not None:
                self._flush()
            attr_map = {k.lower(): v for k, v in attrs}
            rs = _parse_span(attr_map.get("rowspan"))
            cs = _parse_span(attr_map.get("colspan"))
            col = 0
            while (self._row, col) in self._occupied:
                col += 1
            for rr in range(self._row, self._row + rs):
                for cc in range(col, col + cs):
                    self._occupied.add((rr, cc))
            self._active = (self._row, col, rs, cs, self._in_thead or tag == "th", [])
        elif tag in ("br", "p", "div", "li") and self._active is not None:
            self._active[5].append(" ")
        elif tag in ("sup", "sub") and self._active is not None:
            self._active[5].append(f"<{tag}>")

    def handle_data(self, data: str) -> None:
        if self._active is not None:
            self._active[5].append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "table":
            if self._table_depth == 1:
                if self._active is not None:
                    self._flush()
                self._done_first = True
            if self._table_depth > 0:
                self._table_depth -= 1
            return
        if self._table_depth != 1 or self._done_first:
            return
        if tag == "thead":
            self._in_thead = False
        elif tag == "tr":
            if self._active is not None:
                self._flush()
            self._in_row = False
        elif tag in ("td", "th") and self._active is not None:
            self._flush()
        elif tag in ("sup", "sub") and self._active is not None:
            self._active[5].append(f"</{tag}>")

    def _flush(self) -> None:
        assert self._active is not None
        r, c, rs, cs, is_h, buf = self._active
        self.cells.append(ProverGridCell(r, c, rs, cs, " ".join("".join(buf).split()), is_h))
        self._active = None


def _parse_span(raw: str | None) -> int:
    if raw is None:
        return 1
    m = re.search(r"\d+", str(raw))
    return max(1, min(200, int(m.group(0)))) if m else 1


def parse_html_table_cells(html: str) -> tuple[int, int, list[ProverGridCell]]:
    parser = _StrictHTMLParser()
    parser.feed(html or "")
    parser.close()
    if not parser.cells:
        raise ValueError("No valid table cells parsed")
    n_rows = max(c.row + c.rowspan for c in parser.cells)
    n_cols = max(c.col + c.colspan for c in parser.cells)
    return n_rows, n_cols, parser.cells


class OTSLGridFSM:
    """Necessary-and-sufficient Incremental 2D Rectangular Partition Automaton."""

    def __init__(self, *, allow_ched: bool = True, max_cols: int = 128, max_rows: int = 256) -> None:
        self.allow_ched = bool(allow_ched)
        self.max_cols = int(max_cols)
        self.max_rows = int(max_rows)
        self.reset()

    def reset(self) -> None:
        self.row = 0
        self.col = 0
        self.width: int | None = None
        self.finished = False
        self._prev_spans: list[tuple[int, int]] = []
        self._curr_tokens: list[str] = []
        self._active_vspan_end: int | None = None

    def allowed_struct_tokens(self) -> frozenset[str]:
        if self.finished:
            return frozenset()
        new_set = {"<fcel>", "<ecel>"}
        if self.allow_ched:
            new_set.add("<ched>")
        if self.row >= self.max_rows:
            return frozenset({OTSL_END_TOKEN})
        if self.row == 0:
            allowed: set[str] = set()
            if self.col < self.max_cols:
                allowed.update(new_set)
                if self.col > 0:
                    allowed.add("<lcel>")
            if self.col >= 1:
                allowed.add("<nl>")
            return frozenset(allowed)
        assert self.width is not None
        if self.col == self.width:
            return frozenset({"<nl>", OTSL_END_TOKEN})
        if self._active_vspan_end is not None and self.col < self._active_vspan_end:
            return frozenset({"<xcel>"})
        allowed = set(new_set)
        if self.col == 0:
            allowed.add(OTSL_END_TOKEN)
        s_above, _ = self._prev_spans[self.col]
        if self.col == s_above:
            allowed.add("<ucel>")
        if self.col > 0 and self._curr_tokens[-1] in ("<fcel>", "<ecel>", "<ched>", "<lcel>"):
            allowed.add("<lcel>")
        return frozenset(allowed)

    def step(self, token: str) -> None:
        allowed = self.allowed_struct_tokens()
        if token not in allowed:
            raise ValueError(f"Illegal OTSL transition at ({self.row},{self.col}): {token!r} not in {sorted(allowed)}")
        if token == OTSL_END_TOKEN:
            self.finished = True
            return
        if token == "<nl>":
            if self.row == 0:
                self.width = self.col
            assert self.width is not None and self.col == self.width
            spans: list[tuple[int, int]] = [(0, 0)] * self.width
            c = 0
            while c < self.width:
                if self._curr_tokens[c] == "<ucel>":
                    s_ab, e_ab = self._prev_spans[c]
                    for cc in range(s_ab, e_ab):
                        spans[cc] = (s_ab, e_ab)
                    c = e_ab
                else:
                    start = c
                    end = c + 1
                    while end < self.width and self._curr_tokens[end] == "<lcel>":
                        end += 1
                    for cc in range(start, end):
                        spans[cc] = (start, end)
                    c = end
            self._prev_spans = spans
            self._curr_tokens = []
            self._active_vspan_end = None
            self.row += 1
            self.col = 0
            return
        self._curr_tokens.append(token)
        if token == "<ucel>":
            _, e_ab = self._prev_spans[self.col]
            self._active_vspan_end = e_ab if e_ab > self.col + 1 else None
        elif token == "<xcel>":
            if self._active_vspan_end is not None and self.col + 1 >= self._active_vspan_end:
                self._active_vspan_end = None
        else:
            self._active_vspan_end = None
        self.col += 1


def _escape_otsl_cell_text(text: str) -> str:
    """Escape literal OTSL control tokens inside cell text so tokenization stays lossless."""
    return _OTSL_SPLIT_RE.sub(lambda m: escape(m.group(0), quote=False), text)


def _iter_top_level_table_spans(markdown: str) -> list[tuple[int, int]]:
    """Return depth-aware ``(start, end)`` spans of top-level balanced ``<table>...</table>`` blocks."""
    spans: list[tuple[int, int]] = []
    depth = 0
    start = -1
    for m in _TABLE_TAG_DEPTH_RE.finditer(markdown):
        if not m.group(1):
            if depth == 0:
                start = m.start()
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                spans.append((start, m.end()))
                start = -1
    return spans


def html_to_otsl_canonical(html: str, *, preserve_header_tags: bool = False) -> str:
    n_rows, n_cols, cells = parse_html_table_cells(html)
    grid_tok = [["<ecel>" for _ in range(n_cols)] for _ in range(n_rows)]
    grid_txt = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    claimed = [[False for _ in range(n_cols)] for _ in range(n_rows)]

    for cell in sorted(cells, key=lambda x: (x.row, x.col)):
        max_cs = 0
        while cell.col + max_cs < n_cols and not claimed[cell.row][cell.col + max_cs] and max_cs < cell.colspan:
            max_cs += 1
        if max_cs == 0:
            continue
        max_rs = 0
        while cell.row + max_rs < n_rows and max_rs < cell.rowspan:
            if any(claimed[cell.row + max_rs][cell.col + dc] for dc in range(max_cs)):
                break
            max_rs += 1
        for dr in range(max_rs):
            for dc in range(max_cs):
                rr, cc = cell.row + dr, cell.col + dc
                claimed[rr][cc] = True
                if dr == 0 and dc == 0:
                    if cell.is_header and preserve_header_tags:
                        grid_tok[rr][cc] = "<ched>"
                    else:
                        grid_tok[rr][cc] = "<fcel>" if cell.text else "<ecel>"
                    grid_txt[rr][cc] = cell.text
                elif dr == 0 and dc > 0:
                    grid_tok[rr][cc] = "<lcel>"
                elif dr > 0 and dc == 0:
                    grid_tok[rr][cc] = "<ucel>"
                else:
                    grid_tok[rr][cc] = "<xcel>"

    out: list[str] = []
    for r in range(n_rows):
        for c in range(n_cols):
            tok = grid_tok[r][c]
            out.append(tok)
            if tok in ("<fcel>", "<ched>") and grid_txt[r][c]:
                out.append(_escape_otsl_cell_text(grid_txt[r][c]))
        out.append("<nl>")
    return "".join(out)


def _tokenize_otsl_rows(otsl: str) -> list[list[tuple[str, str]]]:
    s = (otsl or "").strip()
    if not s:
        raise ValueError("Empty OTSL sequence")
    parts = _OTSL_SPLIT_RE.split(s)
    rows: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        i += 1
        if not tok:
            continue
        if tok == OTSL_END_TOKEN:
            break
        if tok == "<nl>":
            if cur:
                rows.append(cur)
                cur = []
        elif tok in ("<fcel>", "<ecel>", "<ched>", "<lcel>", "<ucel>", "<xcel>"):
            val = ""
            if i < len(parts) and parts[i] not in OTSL_STRUCT_TOKENS and parts[i] != OTSL_END_TOKEN:
                val = " ".join(unescape(parts[i]).split())
                i += 1
            cur.append((tok, val))
        elif tok.strip():
            raise ValueError(f"Unbound text in OTSL: {tok[:24]!r}")
    if cur:
        rows.append(cur)
    if not rows:
        raise ValueError("OTSL contains zero rows")
    return rows


def validate_otsl_strict(otsl: str, *, allow_ched: bool = True) -> tuple[bool, str]:
    try:
        rows = _tokenize_otsl_rows(otsl)
    except ValueError as exc:
        return False, str(exc)
    max_width = max((len(r) for r in rows), default=1)
    fsm = OTSLGridFSM(allow_ched=allow_ched, max_cols=max(128, max_width), max_rows=max(256, len(rows)))
    for row in rows:
        for tok, txt in row:
            if tok in ("<ecel>", "<lcel>", "<ucel>", "<xcel>") and txt:
                return False, f"Merge/empty token {tok} must not carry text"
            try:
                fsm.step(tok)
            except ValueError as exc:
                return False, str(exc)
        try:
            fsm.step("<nl>")
        except ValueError as exc:
            return False, str(exc)
    return True, "ok"


def project_otsl_to_valid_grid(otsl: str, *, allow_ched: bool = True) -> tuple[str, int]:
    rows = _tokenize_otsl_rows(otsl)
    lens = sorted(len(r) for r in rows)
    width = max(1, min(128, lens[len(lens) // 2] if len(rows) >= 3 else len(rows[0])))
    fsm = OTSLGridFSM(allow_ched=allow_ched, max_cols=max(128, width), max_rows=max(256, len(rows)))
    out: list[str] = []
    edits = 0
    for raw_row in rows:
        padded = list(raw_row[:width])
        if len(padded) < width:
            edits += width - len(padded)
            padded.extend([("<ecel>", "")] * (width - len(padded)))
        if len(raw_row) > width:
            edits += len(raw_row) - width
        for tok, txt in padded:
            allowed = fsm.allowed_struct_tokens()
            chosen, chosen_txt = tok, txt
            if chosen not in allowed:
                edits += 1
                if "<xcel>" in allowed and len(allowed) == 1:
                    chosen, chosen_txt = "<xcel>", ""
                elif chosen == "<xcel>" and "<ucel>" in allowed:
                    chosen, chosen_txt = "<ucel>", ""
                elif chosen == "<xcel>" and "<lcel>" in allowed:
                    chosen, chosen_txt = "<lcel>", ""
                else:
                    chosen = "<fcel>" if chosen_txt else "<ecel>"
            if chosen in ("<ecel>", "<lcel>", "<ucel>", "<xcel>"):
                chosen_txt = ""
            fsm.step(chosen)
            out.append(chosen)
            if chosen_txt:
                out.append(_escape_otsl_cell_text(chosen_txt))
        fsm.step("<nl>")
        out.append("<nl>")
    return "".join(out), edits


def otsl_to_html_strict(otsl: str, *, contract: str = "odb_no_th", auto_project: bool = False) -> str:
    src = project_otsl_to_valid_grid(otsl)[0] if auto_project else otsl
    ok, reason = validate_otsl_strict(src)
    if not ok:
        raise ValueError(f"Invalid OTSL: {reason}")
    rows = _tokenize_otsl_rows(src)
    nr, nc = len(rows), len(rows[0])
    visited = [[False] * nc for _ in range(nr)]
    html_rows: list[tuple[bool, str]] = []
    for r in range(nr):
        tds: list[str] = []
        all_h = True
        any_c = False
        for c in range(nc):
            if visited[r][c]:
                continue
            tok, val = rows[r][c]
            cs = 1
            while c + cs < nc and rows[r][c + cs][0] == "<lcel>":
                cs += 1
            rs = 1
            while r + rs < nr and rows[r + rs][c][0] == "<ucel>":
                rs += 1
            for dr in range(rs):
                for dc in range(cs):
                    visited[r + dr][c + dc] = True
            is_th = (contract == "w3c_thead") and (tok == "<ched>")
            any_c = True
            if not is_th:
                all_h = False
            tag = "th" if is_th else "td"
            attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            tds.append(f"<{tag}{attrs}>{escape(val, quote=False)}</{tag}>")
        html_rows.append((any_c and all_h, "<tr>" + "".join(tds) + "</tr>"))
    if contract == "w3c_thead":
        he = 0
        while he < len(html_rows) and html_rows[he][0]:
            he += 1
        if he > 0:
            return (
                "<table><thead>"
                + "".join(x[1] for x in html_rows[:he])
                + "</thead><tbody>"
                + "".join(x[1] for x in html_rows[he:])
                + "</tbody></table>"
            )
    return "<table>" + "".join(x[1] for x in html_rows) + "</table>"


def extract_axis_splits_dp(
    split_scores: np.ndarray, *, min_cell_px: int = 12, threshold: float = 0.35, max_splits: int = 96
) -> list[int]:
    scores = np.asarray(split_scores, dtype=np.float64).reshape(-1)
    n = int(scores.shape[0])
    if n <= 2 * min_cell_px:
        return [0, n]
    gain = scores - float(threshold)
    dp = np.zeros(n + 1, dtype=np.float64)
    take = np.zeros(n, dtype=np.bool_)
    lo, hi = int(min_cell_px), n - int(min_cell_px)
    for i in range(1, n + 1):
        best_skip = dp[i - 1]
        best_take = -1e18
        idx = i - 1
        if lo <= idx <= hi and gain[idx] > 0.0:
            best_take = dp[max(0, i - int(min_cell_px))] + gain[idx]
        if best_take > best_skip:
            dp[i] = best_take
            take[idx] = True
        else:
            dp[i] = best_skip
    picked: list[int] = []
    i = n
    while i > 0:
        if take[i - 1]:
            picked.append(i - 1)
            i = max(0, i - int(min_cell_px))
        else:
            i -= 1
    picked.reverse()
    if len(picked) > max_splits:
        picked = sorted(sorted(picked, key=lambda k: float(scores[k]), reverse=True)[:max_splits])
    return [0] + picked + [n]


def solve_rectangular_tiling_otsl(
    w_right: np.ndarray, w_down: np.ndarray, n_rows: int, n_cols: int, *, threshold: float = 0.0
) -> str:
    """Project arbitrary pairwise merge scores `(w_right, w_down)` onto a 0-L-shape OTSL skeleton."""
    wr = np.asarray(w_right, dtype=np.float64).reshape((n_rows, max(0, n_cols - 1)))
    wd = np.asarray(w_down, dtype=np.float64).reshape((max(0, n_rows - 1), n_cols))
    er = (wr > threshold).copy()
    ed = (wd > threshold).copy()

    for _ in range(8):
        changed = False
        for r in range(n_rows - 1):
            for c in range(n_cols - 1):
                edges = [
                    ("r", r, c, bool(er[r, c]), float(wr[r, c] - threshold)),
                    ("r", r + 1, c, bool(er[r + 1, c]), float(wr[r + 1, c] - threshold)),
                    ("d", r, c, bool(ed[r, c]), float(wd[r, c] - threshold)),
                    ("d", r, c + 1, bool(ed[r, c + 1]), float(wd[r, c + 1] - threshold)),
                ]
                if sum(1 for e in edges if e[3]) == 3:
                    changed = True
                    off_e = next(e for e in edges if not e[3])
                    weak_on = min((e for e in edges if e[3]), key=lambda e: e[4])
                    close = abs(off_e[4]) <= abs(weak_on[4])
                    tgt = off_e if close else weak_on
                    if tgt[0] == "r":
                        er[tgt[1], tgt[2]] = close
                    else:
                        ed[tgt[1], tgt[2]] = close
        if not changed:
            break

    # Global solid-rectangle closure for any remaining staircase component.
    # Each iteration disables at least one active edge per non-rectangular component,
    # so `er.size + ed.size + 1` guarantees full convergence for arbitrary grid sizes.
    for _ in range(max(1, er.size + ed.size + 1)):
        comps = _cc(n_rows, n_cols, er, ed)
        bad = [cp for cp in comps if not _is_rect(cp)]
        if not bad:
            break
        for cp in bad:
            cset = set(cp)
            weakest: tuple[float, str, int, int] | None = None
            for r, c in cp:
                if c + 1 < n_cols and er[r, c] and (r, c + 1) in cset:
                    cand = (float(wr[r, c] - threshold), "r", r, c)
                    if weakest is None or cand[0] < weakest[0]:
                        weakest = cand
                if r + 1 < n_rows and ed[r, c] and (r + 1, c) in cset:
                    cand = (float(wd[r, c] - threshold), "d", r, c)
                    if weakest is None or cand[0] < weakest[0]:
                        weakest = cand
            if weakest is not None:
                if weakest[1] == "r":
                    er[weakest[2], weakest[3]] = False
                else:
                    ed[weakest[2], weakest[3]] = False

    grid_tok = [["<ecel>" for _ in range(n_cols)] for _ in range(n_rows)]
    for cp in _cc(n_rows, n_cols, er, ed):
        r0, r1 = min(r for r, _ in cp), max(r for r, _ in cp)
        c0, c1 = min(c for _, c in cp), max(c for _, c in cp)
        for dr in range(r1 - r0 + 1):
            for dc in range(c1 - c0 + 1):
                if dr == 0 and dc == 0:
                    grid_tok[r0][c0] = "<fcel>"
                elif dr == 0:
                    grid_tok[r0][c0 + dc] = "<lcel>"
                elif dc == 0:
                    grid_tok[r0 + dr][c0] = "<ucel>"
                else:
                    grid_tok[r0 + dr][c0 + dc] = "<xcel>"
    return "".join("".join(row) + "<nl>" for row in grid_tok)


def _cc(nr: int, nc: int, er: np.ndarray, ed: np.ndarray) -> list[list[tuple[int, int]]]:
    vis = np.zeros((nr, nc), dtype=np.bool_)
    comps: list[list[tuple[int, int]]] = []
    for r in range(nr):
        for c in range(nc):
            if vis[r, c]:
                continue
            st = [(r, c)]
            vis[r, c] = True
            cp: list[tuple[int, int]] = []
            while st:
                cr, cc = st.pop()
                cp.append((cr, cc))
                if cc + 1 < nc and er[cr, cc] and not vis[cr, cc + 1]:
                    vis[cr, cc + 1] = True
                    st.append((cr, cc + 1))
                if cc - 1 >= 0 and er[cr, cc - 1] and not vis[cr, cc - 1]:
                    vis[cr, cc - 1] = True
                    st.append((cr, cc - 1))
                if cr + 1 < nr and ed[cr, cc] and not vis[cr + 1, cc]:
                    vis[cr + 1, cc] = True
                    st.append((cr + 1, cc))
                if cr - 1 >= 0 and ed[cr - 1, cc] and not vis[cr - 1, cc]:
                    vis[cr - 1, cc] = True
                    st.append((cr - 1, cc))
            comps.append(cp)
    return comps


def _is_rect(cp: Sequence[tuple[int, int]]) -> bool:
    r0, r1 = min(r for r, _ in cp), max(r for r, _ in cp)
    c0, c1 = min(c for _, c in cp), max(c for _, c in cp)
    return len(cp) == (r1 - r0 + 1) * (c1 - c0 + 1)


class OnnxZeroGridFieldRunner:
    """Optional pure-CPU ONNX runner for exported `zero_grid_field_v2.onnx` (lazy imports onnxruntime)."""

    def __init__(self, onnx_path: str | Path) -> None:
        self.onnx_path = Path(onnx_path)
        self._sess: Any = None
        self._lock = threading.Lock()

    def _ensure_session(self) -> Any:
        if self._sess is None:
            with self._lock:
                if self._sess is None:
                    if not self.onnx_path.is_file():
                        raise FileNotFoundError(f"ZeroGridField ONNX model not found: {self.onnx_path}")
                    import onnxruntime as ort

                    self._sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        return self._sess

    def predict_splits(
        self, rgb_uint8: np.ndarray, *, threshold: float = 0.35, min_cell_px: int = 12
    ) -> tuple[list[int], list[int]]:
        sess = self._ensure_session()
        arr = np.asarray(rgb_uint8, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            alpha = np.clip(arr[..., 3:4] / 255.0, 0.0, 1.0)
            arr = arr[..., :3] * alpha + 255.0 * (1.0 - alpha)
        elif arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected 2D grayscale or 3/4-channel image array, got shape {arr.shape}")
        x = ((arr / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...].astype(np.float32)
        with self._lock:
            row_logits, col_logits, _ = sess.run(None, {"image_tensor": x})
        p_r = 1.0 / (1.0 + np.exp(-np.clip(row_logits[0], -30.0, 30.0)))
        p_c = 1.0 / (1.0 + np.exp(-np.clip(col_logits[0], -30.0, 30.0)))
        return (
            extract_axis_splits_dp(p_r, min_cell_px=min_cell_px, threshold=threshold),
            extract_axis_splits_dp(p_c, min_cell_px=min_cell_px, threshold=threshold),
        )


def parse_financial_decimal(raw: str) -> tuple[Decimal | None, bool]:
    s = (raw or "").strip()
    if not s:
        return None, False
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    s = s.replace("\u00a0", " ").replace("，", ",").replace("−", "-").replace("－", "-").strip()
    if s in ("-", "--", "---", "—", "——", "–"):
        return Decimal("0"), False
    if re.search(r"[~～±/\\]|(?:\d{4}-\d{1,2})", s):
        return None, False
    neg = (s.startswith("(") and s.endswith(")")) or (s.startswith("（") and s.endswith("）"))
    if neg:
        s = s[1:-1].strip()
    is_pct = s.endswith("%") or s.endswith("％")
    if is_pct:
        s = s[:-1].strip()
    s = re.sub(r"^(?:[¥￥$€£]|(?:RMB|USD)(?:\b|(?=\d|[+-]))|\s)+", "", s)
    s = re.sub(r"[\*†‡#]+$", "", s).strip()
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", s):
        return None, is_pct
    try:
        val = Decimal(s.replace(",", ""))
    except InvalidOperation:
        return None, is_pct
    return (-val if neg else val), is_pct


def audit_single_table_neuro_symbolic(html: str) -> dict[str, Any]:
    """Run Topology Conservation Kernel + Exact Decimal Accounting Conservation Kernel on one `<table>`."""
    try:
        n_rows, n_cols, cells = parse_html_table_cells(html)
    except ValueError as exc:
        return {"valid_parse": False, "error": str(exc), "needs_reread": True, "suspect_cells": []}

    area_ok = sum(c.rowspan * c.colspan for c in cells) == n_rows * n_cols
    otsl_ok = False
    try:
        otsl_ok = validate_otsl_strict(html_to_otsl_canonical(html, preserve_header_tags=True))[0]
    except ValueError as exc:
        logger.debug("OTSL strict validation failed for table: %s", exc)
        otsl_ok = False

    collapsed = [
        [c.row, c.col] for c in cells if c.colspan == 1 and _MULTI_NUM_COLLAPSE_RE.search(c.text)
    ]

    # Exact Decimal accounting conservation check (with parent-child subtotal guard)
    anchor: list[list[str]] = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    for c in cells:
        anchor[c.row][c.col] = c.text.strip()
    total_rows = [
        r
        for r in range(1, n_rows)
        if _TOTAL_ROW_RE.search(" ".join(anchor[r][: min(2, n_cols)]))
        and not _NON_ADDITIVE_ROW_RE.search(" ".join(anchor[r][: min(2, n_cols)]))
    ]
    checked = 0
    failed = 0
    suspect_cells: set[tuple[int, int]] = set()
    prev_end = 0
    for tr in total_rows:
        cand = [
            r
            for r in range(max(1, prev_end + 1), tr)
            if r not in total_rows and not _BREAKDOWN_SUBROW_RE.search(anchor[r][0])
        ]
        if len(cand) >= 2:
            for col in range(1, n_cols):
                if _NON_ADDITIVE_ROW_RE.search(anchor[0][col]) and not _PERCENT_COL_RE.search(anchor[0][col]):
                    continue
                tot_v, _ = parse_financial_decimal(anchor[tr][col])
                if tot_v is None:
                    continue
                comp: list[tuple[int, Decimal]] = []
                ok_col = True
                for r in cand:
                    if not anchor[r][col]:
                        continue
                    v, _ = parse_financial_decimal(anchor[r][col])
                    if v is None:
                        ok_col = False
                        break
                    comp.append((r, v))
                if not ok_col or len(comp) < 2:
                    continue
                if tot_v == Decimal("0") and all(v > Decimal("0") for _, v in comp):
                    continue
                c_sum = sum((v for _, v in comp), Decimal("0"))
                if tot_v != Decimal("0") and Decimal("1.85") <= (c_sum / tot_v) <= Decimal("2.25"):
                    continue
                checked += 1
                diff = abs(c_sum - tot_v)
                allow = max(Decimal("0.05"), Decimal("0.01") * Decimal(len(comp)))
                rel = float(diff / max(abs(tot_v), abs(c_sum), Decimal("1")))
                if not (diff <= allow or rel <= 0.005):
                    failed += 1
                    suspect_cells.add((tr, col))
                    for r, _ in comp:
                        suspect_cells.add((r, col))
        prev_end = tr

    return {
        "valid_parse": True,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "area_conserved": area_ok,
        "otsl_strict_valid": otsl_ok,
        "collapsed_multi_num_count": len(collapsed),
        "accounting_checked": checked,
        "accounting_failed": failed,
        "suspect_cells": [[r, c] for r, c in sorted(suspect_cells)],
        "needs_reread": (not area_ok) or len(collapsed) > 0 or failed > 0,
    }


def canonicalize_table_cell_text(text: str) -> str:
    """Balanced-`$...$` general typographic cell canonicalizer (zero GT dependency, zero regression)."""
    s = (text or "").replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")
    s = _SPACES_RE.sub(" ", s).strip()
    if not s:
        return ""
    for _ in range(4):
        prev = s
        s = _PAIRED_LEFT_LBRACK_RE.sub(r"[\1]", s)
        s = _PAIRED_LEFT_PAREN_RE.sub(r"(\1)", s)
        s = _PAIRED_LEFT_SQ_RE.sub(r"[\1]", s)
        s = _PAIRED_LEFT_BAR_RE.sub(r"|\1|", s)
        if s == prev:
            break
    s = _MATHRM_SPACE_RE.sub(lambda m: "\\mathrm{" + m.group(1).replace(" ", "") + "}", s)

    def _trim_inline_math(m: re.Match[str]) -> str:
        inner = m.group(1)
        if _CURRENCY_PROSE_BETWEEN_DOLLARS_RE.match(inner):
            return m.group(0)
        return "$" + inner.strip() + "$"

    s = _INLINE_MATH_CELL_RE.sub(_trim_inline_math, s)
    return _SPACES_RE.sub(" ", s).strip()


def apply_table_paradigm_prover(
    markdown: str,
    *,
    contract: str = "odb_no_th",
    repair_topology: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Opt-in page-level Neuro-Symbolic Table Paradigm Prover pass for `uzhi-ocr-luma`.

    Safely audits all top-level `<table>` blocks (depth-aware for nested tables), applies
    zero-regression balanced-`$...$` cell canonicalization (preserving ragged/nested-list DOM
    tags unless `repair_topology=True`), and emits structured topology/accounting diagnostics
    for downstream targeted re-read.
    """
    if not markdown or "<table" not in markdown.lower():
        return markdown, {
            "tables_audited": 0,
            "changed": False,
            "tables_flagged": 0,
            "accounting_checked": 0,
            "accounting_failed": 0,
            "table_reports": [],
        }

    reports: list[dict[str, Any]] = []
    changed = False

    def _transform_table(raw_tbl: str) -> str:
        nonlocal changed
        audit = audit_single_table_neuro_symbolic(raw_tbl)
        reports.append(audit)

        has_nested = bool(re.search(r"<(?:ul|ol|li)\b", raw_tbl, re.I)) or len(re.findall(r"<table\b", raw_tbl, re.I)) > 1
        if repair_topology and audit.get("valid_parse") and not has_nested:
            try:
                otsl = html_to_otsl_canonical(raw_tbl, preserve_header_tags=(contract == "w3c_thead"))
                rebuilt = otsl_to_html_strict(otsl, contract=contract, auto_project=True)
                if rebuilt != raw_tbl:
                    changed = True
                return rebuilt
            except ValueError as exc:
                logger.debug("Table topology OTSL repair skipped; falling back to cell cleanup: %s", exc)

        # Safe in-place cell text canonicalization (never mutates span geometry or nested HTML tags!)
        def _clean_cell(cm: re.Match[str]) -> str:
            o_tag, inner, c_tag = cm.group(1), cm.group(2), cm.group(3)
            if re.search(r"</?[a-zA-Z][a-zA-Z0-9]*\b[^>]*>", inner):
                return cm.group(0)
            new_inner = canonicalize_table_cell_text(inner)
            if new_inner != inner:
                return f"{o_tag}{new_inner}{c_tag}"
            return cm.group(0)

        new_tbl = _CELL_INNER_RE.sub(_clean_cell, raw_tbl)
        if new_tbl != raw_tbl:
            changed = True
        return new_tbl

    spans = _iter_top_level_table_spans(markdown)
    if not spans:
        return markdown, {
            "tables_audited": 0,
            "changed": False,
            "tables_flagged": 0,
            "accounting_checked": 0,
            "accounting_failed": 0,
            "table_reports": [],
        }
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(markdown[cursor:start])
        pieces.append(_transform_table(markdown[start:end]))
        cursor = end
    pieces.append(markdown[cursor:])
    new_md = "".join(pieces)
    flagged = sum(1 for r in reports if r.get("needs_reread"))
    return new_md, {
        "tables_audited": len(reports),
        "changed": changed,
        "tables_flagged": flagged,
        "accounting_checked": sum(int(r.get("accounting_checked", 0)) for r in reports),
        "accounting_failed": sum(int(r.get("accounting_failed", 0)) for r in reports),
        "table_reports": reports,
    }
