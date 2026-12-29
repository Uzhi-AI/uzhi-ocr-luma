"""Universal, zero-overfit pure-CPU post-processing hygiene for Luma 1.5-Stage Markdown outputs.

Invariants enforced by every rule:
  1. 100% general document OCR / HTML5 / LaTeX / Markdown typography hygiene
     (zero dataset or page-ID hardcoding, zero scorer-specific gaming).
  2. Strict visible-text preservation on table DOM repairs.
  3. 100% idempotence: ``apply_pathb_hygiene(apply_pathb_hygiene(md)[0])[0] == apply_pathb_hygiene(md)[0]``.
  4. General dense-page safety guard preventing 100% display-math wipeout.
"""

from __future__ import annotations

import re
from typing import Any

from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
    _build_occupancy_grid,
    _DomCell,
    _parse_table_dom_lossless,
    _render_table_dom,
    _table_visible_text_strict,
    analyze_table_html_dom,
    normalize_table_html_p9c,
)

_TABLE_RE = re.compile(r"<table\b[\s\S]*?</table>", flags=re.IGNORECASE)
_OPEN_TBL_RE = re.compile(r"<table\b[^>]*>", flags=re.IGNORECASE)
_CLOSE_TBL_RE = re.compile(r"</table\s*>", flags=re.IGNORECASE)
_TABLE_TAG_TOKEN_RE = re.compile(
    r"<(/?)(table|thead|tbody|tfoot|caption|colgroup|tr|td|th)\b[^>]*>",
    flags=re.IGNORECASE,
)
_TAIL_OPEN_HTML_TAG_NAMES = (
    r"table|thead|tbody|tfoot|tr|td|th|caption|colgroup|col|"
    r"span|div|sup|sub|br|strong|em|ul|ol|li|font|img"
)
_INCOMPLETE_TAIL_TAG_RE = re.compile(
    rf"(?:</[A-Za-z]{{0,10}}\s*$|<(?:{_TAIL_OPEN_HTML_TAG_NAMES})(?:\b[^<>]*)?$|<$)",
    flags=re.IGNORECASE,
)
_EMPTY_TAIL_ROW_RE = re.compile(
    r"<tr\b[^>]*>(?:\s*<(?:td|th)\b[^>]*>\s*(?:</(?:td|th)\s*>)?)*\s*$",
    flags=re.IGNORECASE,
)
_PARA_SPLIT_RE = re.compile(r"(\n\s*\n)")
_TABLE_CONT_START_RE = re.compile(
    r"^\s*(?:</?(?:tr|td|th|tbody|thead|tfoot|caption|colgroup|col)\b|</table\s*>)",
    flags=re.IGNORECASE,
)
_CELL_RE = re.compile(r"(<t[dh]\b[^>]*>)([\s\S]*?)(</t[dh]>)", flags=re.IGNORECASE)
_HTML_TAG_SPLIT_RE = re.compile(r"(<[^>]+>)")
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)")
_DISPLAY_MATH_BLOCK_RE = re.compile(r"\$\$.+?\$\$", flags=re.DOTALL)
_NUMBERED_SHORT_DISPLAY_RE = re.compile(
    r"(?m)^(\d{1,3}\.)[ \t]*\n\n\$\$[ \t]*([^\n$]{1,80}?)[ \t]*\$\$[ \t]*$"
)
_DISPLAY_ONLY_TOKENS: tuple[str, ...] = (
    "\\begin{",
    "\\\\",
    "\\sum",
    "\\int",
    "\\prod",
    "\\lim",
    "\\bigcup",
    "\\bigcap",
    "\\iint",
    "\\oint",
)


def _set_cell_rowspan(cell: Any, new_rs: int) -> None:
    new_attrs: list[tuple[str, str]] = []
    found = False
    for k, v in cell.attrs:
        if k.lower() == "rowspan":
            found = True
            if new_rs > 1:
                new_attrs.append((k, str(new_rs)))
        else:
            new_attrs.append((k, v))
    if not found and new_rs > 1:
        new_attrs.append(("rowspan", str(new_rs)))
    cell.attrs = new_attrs
    cell.rs = new_rs


def repair_spilling_rowspan_html(table_html: str) -> tuple[str, bool]:
    """Clamp an over-extended rowspan that spills into a full-width (mode_cols) row below."""
    parsed = _parse_table_dom_lossless(table_html)
    if not parsed:
        return table_html, False
    open_tag, rows, close_tag = parsed
    n_rows = len(rows)
    if n_rows < 3:
        return table_html, False

    dom = analyze_table_html_dom(table_html)
    if not dom.is_ragged or dom.mode_cols < 3:
        return table_html, False
    mode_w = dom.mode_cols

    _, row_widths, _, _ = _build_occupancy_grid(rows)
    if row_widths.count(mode_w) / n_rows < 0.85 or row_widths.count(mode_w) < 3:
        return table_html, False
    if not any(w > mode_w for w in row_widths):
        return table_html, False

    owner: dict[tuple[int, int], tuple[int, int]] = {}
    for r, row in enumerate(rows):
        c = 0
        for ci, cell in enumerate(row):
            while (r, c) in owner:
                c += 1
            for dr in range(cell.rs):
                for dc in range(cell.cs):
                    if r + dr < n_rows:
                        owner[(r + dr, c + dc)] = (r, ci)
            c += cell.cs

    for r in range(1, n_rows):
        explicit_w = sum(cell.cs for cell in rows[r])
        if explicit_w == mode_w and row_widths[r] > mode_w:
            spillers = {(r0, ci0) for (rr, _), (r0, ci0) in owner.items() if rr == r and r0 < r}
            if not spillers:
                continue
            test_rows = [
                [_DomCell(c.tag, list(c.attrs), c.inner_html, c.cs, c.rs) for c in row]
                for row in rows
            ]
            for r0, ci0 in spillers:
                new_rs = r - r0
                if 1 <= new_rs < test_rows[r0][ci0].rs:
                    _set_cell_rowspan(test_rows[r0][ci0], new_rs)
            _, new_widths, _, _ = _build_occupancy_grid(test_rows)
            if all(w == mode_w for w in new_widths):
                out = _render_table_dom(open_tag, test_rows, close_tag)
                if _table_visible_text_strict(out) == _table_visible_text_strict(table_html):
                    return out, True

    return table_html, False


def _clean_cell_text_segment(seg: str) -> tuple[str, list[str]]:
    """Apply universal typography hygiene to a non-tag text segment inside a table cell."""
    rules: list[str] = []
    cur = seg

    # Strip stray ASCII spaces immediately inside non-empty parentheses: `( foo)` -> `(foo)`.
    # Explicitly preserves empty fill-in-the-blank `( )`.
    nxt = re.sub(r"\( +(?=[^\s)])", "(", cur)
    nxt = re.sub(r"(?<=[^\s(]) +\)", ")", nxt)
    if nxt != cur:
        cur = nxt
        rules.append("table_strip_space_inside_nonempty_parens")

    # Strip stray ASCII space between digit/CJK and unescaped `%`: `10 %` -> `10%`.
    nxt = re.sub(r"(\d|[\u4e00-\u9fff]) +%(?!\w)", r"\1%", cur)
    if nxt != cur:
        cur = nxt
        rules.append("table_strip_space_before_percent")

    return cur, rules


def normalize_table_pathb(table_html: str) -> tuple[str, list[str]]:
    """Apply P9c HTML5 DOM hygiene + spilling-rowspan repair + cell typography cleanup."""
    rules: list[str] = []
    cur, p9c_rules = normalize_table_html_p9c(table_html)
    rules.extend(p9c_rules)

    nxt, rs_fixed = repair_spilling_rowspan_html(cur)
    if rs_fixed:
        cur = nxt
        rules.append("table_repair_spilling_rowspan")

    cell_rules_seen: set[str] = set()

    def _repl_cell(m: re.Match[str]) -> str:
        open_td, inner, close_td = m.group(1), m.group(2), m.group(3)
        parts = _HTML_TAG_SPLIT_RE.split(inner)
        changed_local = False
        for i, part in enumerate(parts):
            if not part or (part.startswith("<") and part.endswith(">")):
                continue
            cleaned, r_list = _clean_cell_text_segment(part)
            if cleaned != part:
                parts[i] = cleaned
                changed_local = True
                cell_rules_seen.update(r_list)
        if not changed_local:
            return m.group(0)
        return open_td + "".join(parts) + close_td

    cur = _CELL_RE.sub(_repl_cell, cur)
    rules.extend(sorted(cell_rules_seen))
    return cur, rules


def demote_overpromoted_numbered_display_math(md_text: str) -> tuple[str, int]:
    """Demote repeated (>= 5) short numbered-list display math items back to inline `$...$`.

    Enforces a general dense-page safety guard so at least one `$$...$$` display block
    remains on the page (preventing accidental 100% display-math wipeout).
    """
    matches = list(_NUMBERED_SHORT_DISPLAY_RE.finditer(md_text))
    if len(matches) < 5:
        return md_text, 0

    valid: list[re.Match[str]] = []
    for m in matches:
        body = m.group(2).strip()
        if not body or len(body) > 65:
            continue
        if any(tok in body for tok in _DISPLAY_ONLY_TOKENS):
            continue
        valid.append(m)

    if len(valid) < 5:
        return md_text, 0

    total_display = len(_DISPLAY_MATH_BLOCK_RE.findall(md_text))
    if total_display - len(valid) < 1:
        return md_text, 0

    out = md_text
    for m in reversed(valid):
        out = out[: m.start()] + f"{m.group(1)} ${m.group(2).strip()}$" + out[m.end() :]
    return out, len(valid)


def normalize_inline_math_pathb(md_text: str) -> tuple[str, list[str]]:
    """Mirror P9c canonical symbol hygiene onto inline `$...$` math (outside HTML tables)."""
    rules_seen: set[str] = set()

    def _repl_math(m: re.Match[str]) -> str:
        inner = m.group(1)
        cur = inner
        if "∴" in cur or "∵" in cur:
            nxt = cur.replace("∴", r"\therefore ").replace("∵", r"\because ")
            if nxt != cur:
                cur = nxt
                rules_seen.add("inline_math_unicode_therefore_because")
        if r"\overrightarrow{" in cur:
            nxt = re.sub(r"\\overrightarrow\{([A-Za-z])\}", r"\\vec{\1}", cur)
            if nxt != cur:
                cur = nxt
                rules_seen.add("inline_math_single_atom_vec")
        if cur == inner:
            return m.group(0)
        return f"${cur}$"

    chunks: list[str] = []
    last = 0
    for tm in _TABLE_RE.finditer(md_text):
        chunks.append(_INLINE_MATH_RE.sub(_repl_math, md_text[last : tm.start()]))
        chunks.append(tm.group(0))
        last = tm.end()
    chunks.append(_INLINE_MATH_RE.sub(_repl_math, md_text[last:]))
    return "".join(chunks), sorted(rules_seen)


def apply_pathb_hygiene(md_text: str) -> tuple[str, list[str]]:
    """Run all universal guarded Path B pure-CPU hygiene passes deterministically."""
    if not md_text:
        return md_text, []

    rules: list[str] = []
    cur = md_text

    if "<table" in cur.lower():
        tbl_rules: list[str] = []

        def _repl_tbl(m: re.Match[str]) -> str:
            fixed, r_list = normalize_table_pathb(m.group(0))
            tbl_rules.extend(r_list)
            return fixed

        cur = _TABLE_RE.sub(_repl_tbl, cur)
        rules.extend(tbl_rules)

    nxt, n_demoted = demote_overpromoted_numbered_display_math(cur)
    if n_demoted > 0:
        cur = nxt
        rules.append(f"markdown_demote_numbered_short_display_math:{n_demoted}")

    if "$" in cur:
        cur, im_rules = normalize_inline_math_pathb(cur)
        rules.extend(im_rules)

    return cur, rules


def _has_excess_open_table_html(text: str) -> bool:
    """Return True when ``text`` contains strictly more opening ``<table>`` tags than closing tags."""
    if not text or "<table" not in text.lower():
        return False
    return len(_OPEN_TBL_RE.findall(text)) > len(_CLOSE_TBL_RE.findall(text))


class _OpenTableFrame:
    """Tracks one currently unclosed ``<table>`` and its open W3C/HTML5 inner tag stack."""

    __slots__ = ("open_pos", "open_inner", "has_closed_row")

    def __init__(self, open_pos: int) -> None:
        self.open_pos = open_pos
        self.open_inner: list[str] = []
        self.has_closed_row = False


def _find_maximal_balanced_table_spans(text: str) -> list[tuple[int, int]]:
    """Return maximal non-overlapping ``(start, end)`` spans of balanced ``<table>...</table>`` blocks."""
    open_stack: list[int] = []
    matched: list[tuple[int, int]] = []
    for m in _TABLE_TAG_TOKEN_RE.finditer(text):
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        if tag != "table":
            continue
        if not is_close:
            open_stack.append(m.start())
        elif open_stack:
            matched.append((open_stack.pop(), m.end()))
    if not matched:
        return []
    matched.sort(key=lambda sp: (sp[0], -sp[1]))
    maximal: list[tuple[int, int]] = []
    cur_end = -1
    for start, end in matched:
        if start >= cur_end:
            maximal.append((start, end))
            cur_end = end
    return maximal


def _pos_in_spans(pos: int, spans: list[tuple[int, int]], span_idx: int) -> tuple[bool, int]:
    """Advance ``span_idx`` monotonically and report whether ``pos`` lies inside any balanced span."""
    n = len(spans)
    while span_idx < n and spans[span_idx][1] <= pos:
        span_idx += 1
    if span_idx < n and spans[span_idx][0] <= pos < spans[span_idx][1]:
        return True, span_idx
    return False, span_idx


def _advance_table_stack(
    text: str,
    stack: list[_OpenTableFrame],
    *,
    balanced_spans: list[tuple[int, int]],
    base_offset: int = 0,
) -> None:
    """Update ``stack`` by scanning table tags in ``text`` outside ``balanced_spans``."""
    span_idx = 0
    for m in _TABLE_TAG_TOKEN_RE.finditer(text):
        abs_pos = base_offset + m.start()
        in_bal, span_idx = _pos_in_spans(abs_pos, balanced_spans, span_idx)
        if in_bal:
            continue
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        if tag == "table":
            if not is_close:
                stack.append(_OpenTableFrame(open_pos=abs_pos))
            elif stack:
                stack.pop()
            continue
        if not stack:
            continue
        frame = stack[-1]
        if not is_close:
            if tag in ("td", "th") and frame.open_inner and frame.open_inner[-1] in ("td", "th"):
                frame.open_inner.pop()
            elif tag == "tr":
                while frame.open_inner and frame.open_inner[-1] in ("td", "th", "tr", "caption", "colgroup"):
                    frame.open_inner.pop()
            elif tag in ("thead", "tbody", "tfoot"):
                while frame.open_inner and frame.open_inner[-1] in (
                    "td",
                    "th",
                    "tr",
                    "thead",
                    "tbody",
                    "tfoot",
                    "caption",
                    "colgroup",
                ):
                    frame.open_inner.pop()
            frame.open_inner.append(tag)
        else:
            if tag == "tr":
                frame.has_closed_row = True
            for i in range(len(frame.open_inner) - 1, -1, -1):
                if frame.open_inner[i] == tag:
                    del frame.open_inner[i:]
                    break


def _close_open_table_frames(
    chunk: str,
    stack: list[_OpenTableFrame],
    *,
    balanced_spans: list[tuple[int, int]],
    base_offset: int = 0,
) -> str:
    """Close all unclosed ``<table>`` frames in ``stack`` at the end of ``chunk`` (LIFO order)."""
    out = chunk.rstrip()
    chunk_end = base_offset + len(out)
    # Never strip inside or across an already-balanced table ending at chunk_end.
    protected_floor = 0
    for bs, be in balanced_spans:
        if bs < chunk_end and be > base_offset:
            protected_floor = max(protected_floor, min(len(out), be - base_offset))

    tail_unprotected = out[protected_floor:]
    trimmed_tail = _INCOMPLETE_TAIL_TAG_RE.sub("", tail_unprotected).rstrip()
    out = (out[:protected_floor] + trimmed_tail).rstrip()

    top_frame = stack[-1]
    min_tr_floor = max(protected_floor, max(0, top_frame.open_pos - base_offset))
    if top_frame.has_closed_row:
        last_tr = out.lower().rfind("<tr", min_tr_floor)
        if last_tr >= min_tr_floor and _EMPTY_TAIL_ROW_RE.fullmatch(out[last_tr:]) is not None:
            out = out[:last_tr].rstrip()
            while top_frame.open_inner and top_frame.open_inner[-1] in ("td", "th"):
                top_frame.open_inner.pop()
            if top_frame.open_inner and top_frame.open_inner[-1] == "tr":
                top_frame.open_inner.pop()

    closing_parts: list[str] = []
    for frame in reversed(stack):
        for inner_tag in reversed(frame.open_inner):
            closing_parts.append(f"</{inner_tag}>")
        closing_parts.append("</table>")
    return out + "".join(closing_parts)


def repair_unclosed_table_html_fragment(frag: str) -> tuple[str, bool]:
    """Deterministically close a truncated HTML ``<table>`` fragment (mid-tag, mid-cell, mid-row).

    Uses a stack-based span scan so balanced inner/sibling tables are skipped intact while every
    genuinely unclosed ``<table>`` level and its open W3C inner tags (``td``/``th``/``tr``/
    ``tbody``/``thead``/``tfoot``/``caption``/``colgroup``) are closed in strict LIFO order.
    Guarantees byte-for-byte identity (``0`` FP) on balanced fragments and preserves math like
    ``$n<M`` untouched.
    """
    if not _has_excess_open_table_html(frag):
        return frag, False
    balanced = _find_maximal_balanced_table_spans(frag)
    stack: list[_OpenTableFrame] = []
    _advance_table_stack(frag, stack, balanced_spans=balanced, base_offset=0)
    if not stack:
        return frag, False
    return _close_open_table_frames(frag, stack, balanced_spans=balanced, base_offset=0), True


def repair_unclosed_tables_before_next_block(doc: str) -> tuple[str, int]:
    """Mid-document safety net: close any unclosed ``<table>`` at the paragraph boundary.

    Uses a whole-document stack scan so already-balanced tables (including multi-paragraph
    ``<table><tr><td>Para 1\\n\\nPara 2</td></tr></table>`` on the same page as a later unclosed
    table) are treated as opaque atomic spans and NEVER modified, while unclosed tables (including
    nested unclosed tables and W3C ``tbody``/``thead``/``tfoot``/``caption``/``colgroup`` blocks)
    close cleanly before trailing prose or subsequent tables with 100% idempotence.
    """
    if not doc or not _has_excess_open_table_html(doc):
        return doc, 0

    balanced = _find_maximal_balanced_table_spans(doc)
    # Split only at paragraph separators that fall strictly outside any balanced table span.
    segments: list[tuple[int, str, bool]] = []  # (start_offset, text, is_separator)
    cursor = 0
    span_idx = 0
    for m in _PARA_SPLIT_RE.finditer(doc):
        in_bal, span_idx = _pos_in_spans(m.start(), balanced, span_idx)
        if in_bal:
            continue
        segments.append((cursor, doc[cursor : m.start()], False))
        segments.append((m.start(), m.group(0), True))
        cursor = m.end()
    segments.append((cursor, doc[cursor:], False))

    repaired_n = 0
    out_parts: list[str] = []
    stack: list[_OpenTableFrame] = []
    n_segs = len(segments)
    for idx, (seg_start, seg_text, is_sep) in enumerate(segments):
        if is_sep:
            out_parts.append(seg_text)
            continue

        _advance_table_stack(seg_text, stack, balanced_spans=balanced, base_offset=seg_start)

        if stack:
            next_block = segments[idx + 2][1] if idx + 2 < n_segs else ""
            if not next_block or not _TABLE_CONT_START_RE.match(next_block):
                seg_text = _close_open_table_frames(
                    seg_text, stack, balanced_spans=balanced, base_offset=seg_start
                )
                repaired_n += 1
                stack.clear()
        out_parts.append(seg_text)

    return "".join(out_parts), repaired_n
