"""Pure-CPU, zero-dependency, idempotent Markdown/HTML/LaTeX export canonicalization.

Four strictly conservative, domain-agnostic rules applied only at final Markdown export:
  1. ``grid``: convert single ruled LaTeX label grids (``\\begin{array}{|l|l|}...\\end{array}``)
     containing text labels into equivalent HTML ``<table border="1">``.
  2. ``marks``: normalize repeated standalone Unicode checkmarks (``✓/✔/✗/✘/✕/✖``) inside
     single CJK HTML tables to conventional ``√/×`` glyphs.
  3. ``aligned_only``: unpack standalone top-level ``$$ \\begin{aligned} ... \\end{aligned} $$``
     multi-line derivations into standard standalone ``$$ ... $$`` equations using a brace-aware
     top-level ``\\\\`` splitter (preserves ``\\substack``; leaves ``align*``/``align``, nested
     environments, ``\\tag``/``\\label``/``\\intertext``, multi-column ``&``, and non-relation rows
     untouched).
  4. ``pure_arith``: unwrap standalone pure-ASCII multi-term arithmetic equations containing an
     explicit operator (e.g., ``$$ 47.95+22.95-37.35=33.55 $$``) back to plain text (rejects
     ``0 = 0``, LaTeX macros, variables, exponents, and subscripts).

Code fences, inline code, ``<pre>``, and ``<code>`` spans are skipped.
"""

from __future__ import annotations

import html
import re
from collections import Counter

BLOCK_RE = re.compile(
    r"(?P<fence>^[ ]{0,3}(?P<marker>`{3,}|~{3,})[^\n]*\n.*?(?:^[ ]{0,3}(?P=marker)[ \t]*$|\Z))"
    r"|(?P<code><!--.*?-->|<(?:pre|code)\b[^>]*>.*?</(?:pre|code)>|`+[^`\n]*`+)"
    r"|(?P<table><table\b[^>]*>.*?</table\s*>)"
    r"|(?P<display>^[ ]{0,3}(?:\$\$[^$]+?\$\$|\\\[(?:(?!\\\]).)+?\\\])[ \t]*$)",
    re.I | re.M | re.S,
)
_ARRAY_RE = re.compile(r"\\begin\{array\}\s*\{(\|?[clr](?:\|[clr])+\|?)\}(.*?)\\end\{array\}", re.S)
_LABEL_RE = re.compile(r"([\w.%-]+?)(?:([_^])(?:\{([a-zA-Z0-9]+)\}|([a-zA-Z0-9])))?")
_MARK_RE = re.compile(r"(<td\b[^>]*>\s*)([✓✔✗✘✕✖])(\s*</td\s*>)", re.I)
_CJK_RE = re.compile(r"[\u3400-\u9fff]")

_ALIGNED_ONLY_BLOCK_RE = re.compile(
    r"^[ ]{0,3}\$\$[ \t]*\\begin\{aligned\}(?P<body>.*?)\\end\{aligned\}[ \t]*\$\$[ \t]*$",
    re.S,
)
_PURE_ARITH_RE = re.compile(
    r"^[ ]{0,3}\$\$[ \t]*(?P<expr>[0-9][0-9.\s+\-\u00d7\u00f7*/=()%,]*=[0-9.\s+\-\u00d7\u00f7*/=()%,]*)[ \t]*\$\$[ \t]*$"
)
_UNSAFE_INSIDE_ALIGN_RE = re.compile(
    r"\\begin\{|\\end\{|\\tag\b|\\label\b|\\nonumber\b|\\notag\b|\\intertext\b|\\shortintertext\b|\\left\s*\\?\{.*\\right\s*\."
)
_ROW_OPT_ARG_RE = re.compile(r"^\s*\[[^\]]*\]")
_REL_RE = re.compile(r"=|\\leq|\\geq|<|>|\\approx|\\equiv|\\sim|\\neq|\\propto|\\Rightarrow|\\implies")
_ARITH_OP_RE = re.compile(r"[+\-\u00d7\u00f7*/]")


def ruled_grid_to_html(display: str) -> str:
    """Convert a standalone ruled LaTeX label-grid array to ``<table border="1">``."""
    expression = display.strip()[2:-2].strip()
    if len(expression) > 32768 or not (match := _ARRAY_RE.fullmatch(expression)):
        return display
    columns = len(match[1].strip("|").split("|"))
    body = match[2].strip().removeprefix(r"\hline").strip().removesuffix(r"\hline").strip()
    rows = re.split(r"\\\\\s*\\hline\b", body.removesuffix("\\\\"))
    if len(rows) < 2:
        return display
    rendered: list[str] = []
    has_label = False
    for row in rows:
        cells = row.split("&")
        if len(cells) != columns:
            return display
        contents: list[str] = []
        for cell in cells:
            label = _LABEL_RE.fullmatch(cell.strip())
            if not label or "_" in label[1]:
                return display
            value = html.escape(label[1])
            has_label |= any(char.isalpha() for char in value)
            if label[2]:
                tag = "sub" if label[2] == "_" else "sup"
                value += f"<{tag}>{label[3] or label[4]}</{tag}>"
            contents.append(f"<td>{value}</td>")
        rendered.append("<tr>" + "".join(contents) + "</tr>")
    if not has_label:
        return display
    return '<table border="1">' + "".join(rendered) + "</table>"


def localize_cjk_table_marks(table: str) -> str:
    """Normalize repeated standalone checkmarks in a single CJK HTML table to ``√/×``."""
    if not _CJK_RE.search(re.sub(r"<[^>]*>", "", table)) or len(re.findall(r"<table\b", table, re.I)) != 1:
        return table
    if len(_MARK_RE.findall(table)) < 2 or re.search(r"<(?:code|pre|math)\b", table, re.I):
        return table

    def _marker(match: re.Match[str]) -> str:
        value = "√" if match[2] in "✓✔" else "×"
        return match[1] + value + match[3]

    return _MARK_RE.sub(_marker, table)


def _split_top_level_rows(body: str) -> list[str] | None:
    rows: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "\\" and i + 1 < n:
            nxt = body[i + 1]
            if nxt == "\\" and depth == 0:
                rows.append("".join(buf))
                buf = []
                i += 2
                m = _ROW_OPT_ARG_RE.match(body[i:])
                if m:
                    i += m.end()
                continue
            if nxt in "{}":
                buf.append(ch)
                buf.append(nxt)
                i += 2
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return None
        buf.append(ch)
        i += 1
    if depth != 0:
        return None
    rows.append("".join(buf))
    return rows


def _strip_single_top_level_amp(row: str) -> str | None:
    amps: list[int] = []
    depth = 0
    i = 0
    n = len(row)
    while i < n:
        ch = row[i]
        if ch == "\\" and i + 1 < n and row[i + 1] in "{}&":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return None
        elif ch == "&" and depth == 0:
            amps.append(i)
        i += 1
    if depth != 0 or len(amps) > 1:
        return None
    if not amps:
        return row.strip()
    pos = amps[0]
    return (row[:pos] + row[pos + 1 :]).strip()


def unpack_aligned_only(display: str) -> str:
    """Unpack top-level ``$$ \\begin{aligned} ... \\end{aligned} $$`` into separate ``$$ ... $$`` blocks."""
    m = _ALIGNED_ONLY_BLOCK_RE.fullmatch(display)
    if not m:
        return display
    body = m.group("body").strip()
    if not body or _UNSAFE_INSIDE_ALIGN_RE.search(body):
        return display
    raw_rows = _split_top_level_rows(body)
    if not raw_rows:
        return display
    cleaned: list[str] = []
    for raw in raw_rows:
        s = raw.strip()
        if not s:
            continue
        line = _strip_single_top_level_amp(s)
        if not line or line.startswith(("&", "\\\\")):
            return display
        cleaned.append(line)
    if len(cleaned) < 2 or not any(_REL_RE.search(ln) for ln in cleaned):
        return display
    return "\n\n".join(f"$$ {ln} $$" for ln in cleaned)


def unwrap_pure_arithmetic(display: str) -> str:
    """Unwrap standalone pure-ASCII operator-bearing arithmetic ``$$ ... $$`` to plain text."""
    m = _PURE_ARITH_RE.fullmatch(display)
    if not m:
        return display
    expr = m.group("expr").strip()
    if not expr or "\\" in expr or not _ARITH_OP_RE.search(expr):
        return display
    return expr


def apply_export_canonicalization(
    md_text: str,
    *,
    grids: bool = True,
    marks: bool = True,
    aligned_only: bool = True,
    pure_arith: bool = True,
) -> tuple[str, dict[str, int]]:
    """Apply conservative, idempotent Markdown/HTML/LaTeX export canonicalization rules."""
    if not md_text or not (grids or marks or aligned_only or pure_arith):
        return md_text, {}
    counts: Counter[str] = Counter()

    def _transform(match: re.Match[str]) -> str:
        original = match[0]
        if match["display"]:
            cur = original
            if grids:
                nxt = ruled_grid_to_html(cur)
                if nxt != cur:
                    counts["grid"] += 1
                    return nxt
            if aligned_only:
                nxt = unpack_aligned_only(cur)
                if nxt != cur:
                    counts["aligned_only"] += 1
                    return nxt
            if pure_arith:
                nxt = unwrap_pure_arithmetic(cur)
                if nxt != cur:
                    counts["pure_arith"] += 1
                    return nxt
            return cur
        if marks and match["table"]:
            nxt = localize_cjk_table_marks(original)
            if nxt != original:
                counts["marks"] += 1
                return nxt
        return original

    return BLOCK_RE.sub(_transform, md_text), dict(counts)
