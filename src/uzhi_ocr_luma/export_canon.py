"""Pure-CPU, zero-dependency, idempotent Markdown/HTML/LaTeX export canonicalization.

Conservative, domain-agnostic rules applied only at final Markdown export (v3.2.2 Dual-Crown):
  1. ``latex_validity``: strictly invalid-LaTeX AST repairs inside ``$$...$$`` (unmatched depth-0
     ``\\end{array}``, spurious outer ``\\begin{array}`` wrapping inner matrices/cases/``\\substack``,
     bare top-level ``&`` + ``\\\\`` outside any env, embedded single-column ``array`` -> ``aligned``,
     top-level ``\\\\`` outside any env, and illegal nested ``\\begin{align*}``/``\\begin{align}``
     inside ``$$...$$`` -> ``\\begin{aligned}``).
  2. ``grid``: convert single ruled LaTeX label grids (``\\begin{array}{|l|l|}...\\end{array}``)
     containing text labels into equivalent HTML ``<table border="1">``.
  3. ``array_derivations``: split top-level multi-line continuation ``\\begin{array}{l/rl/ll/cl/c}``
     derivations (zero inner matrices/cases) into standalone ``$$ ... $$`` equations.
  4. ``aligned_only``: unpack standalone top-level ``$$ \\begin{aligned} ... \\end{aligned} $$``
     (single-line or multi-line) derivations into standard standalone ``$$ ... $$`` equations using
     a brace-aware top-level ``\\\\`` splitter (preserves ``\\substack``; leaves nested environments,
     ``\\tag``/``\\label``/``\\intertext``, multi-column ``&``, unbalanced ``\\left``/``\\right``,
     and non-relation rows untouched).
  5. ``pure_arith``: unwrap standalone pure-ASCII multi-term arithmetic equations containing an
     explicit operator (e.g., ``$$ 47.95+22.95-37.35=33.55 $$``) back to plain text (rejects
     ``0 = 0``, LaTeX macros, variables, exponents, and subscripts).
  6. ``marks`` & ``table_typography``: normalize repeated standalone Unicode checkmarks
     (``✓/✔/✗/✘/✕/✖``) inside single CJK HTML tables to ``√/×``; normalize LaTeX cell checkmarks
     (``$\\checkmark$``/``$\\surd$``), standalone LaTeX cell operators (``$\\pm$``, ``$\\times$``,
     ``$\\div$``, ``$\\leq$``, ``$\\geq$``), and justified single-Han spaced table headers
     (e.g. ``名 称`` -> ``名称``).
  7. ``paren_rejoin`` & ``unit_exponents``: rejoin adjacent ``$$...$$`` blocks split across
     unclosed parentheses ``(`` / ``)`` and fragmented numeric-unit exponents
     (e.g. ``5.076 m $^{2}$`` -> ``$5.076\\,\\text{m}^{2}$``).
  8. ``table_dedup`` & ``loop_trim``: remove strictly identical consecutive ``<table>...</table>``
     duplicates (len >= 150) and truncate pathological ``>= 4`` consecutive identical non-table lines.
  9. ``split_numbers``, ``math_percent``, ``prose_xml``: rejoin OCR-split math decimals, escape
     unescaped math ``%``, and wrap raw non-HTML XML tags in prose with inline code spans.

Code fences, inline code, ``<pre>``, and ``<code>`` spans are skipped.
"""

from __future__ import annotations

import html
import re
from collections import Counter

_CODE_FENCE_OR_INLINE_RE = re.compile(
    r"(?P<fence>^[ ]{0,3}(?P<marker>`{3,}|~{3,})[^\n]*\n.*?(?:^[ ]{0,3}(?P=marker)[ \t]*$|\Z))"
    r"|(?P<code><!--.*?-->|<(?:pre|code)\b[^>]*>.*?</(?:pre|code)>|`+[^`\n]*`+)",
    re.I | re.M | re.S,
)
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
    r"^[ ]{0,3}\$\$\s*\\begin\{aligned\}(?P<body>.*?)\\end\{aligned\}\s*\$\$[ \t]*$",
    re.S,
)
_PURE_ARITH_RE = re.compile(
    r"^[ ]{0,3}\$\$[ \t]*(?P<expr>[0-9][0-9.\s+\-\u00d7\u00f7*/=()%,]*=[0-9.\s+\-\u00d7\u00f7*/=()%,]*)[ \t]*\$\$[ \t]*$"
)
_UNSAFE_INSIDE_ALIGN_RE = re.compile(
    r"\\begin\{|\\end\{|\\tag\b|\\label\b|\\nonumber\b|\\notag\b|\\intertext\b|\\shortintertext\b|\\left\s*\\?\{.*\\right\s*\."
)
_ROW_OPT_ARG_RE = re.compile(r"^\s*\[[^\]]*\]")
_REL_RE = re.compile(r"=|\\leq|\\geq|\\le\b|\\ge\b|<|>|\\approx|\\equiv|\\sim|\\neq|\\propto|\\Rightarrow|\\implies")
_ARITH_OP_RE = re.compile(r"[+\-\u00d7\u00f7*/]")
_SPLIT_MATH_DEC_RE = re.compile(
    r"(?<![A-Za-z0-9\\_.^])(?P<lhs>\d{1,6}(?:[ \t]\d){0,5})"
    r"(?:[ \t]+\.[ \t]*|[ \t]*\.[ \t]+)"
    r"(?P<rhs>\d{1,7}(?:[ \t]\d){0,6})(?![A-Za-z0-9_.])"
)
_PRECEDING_LATEX_MACRO_RE = re.compile(r"\\[A-Za-z]+[ \t]+$")
_INLINE_DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$([^$\n]{1,400})(?<!\\)\$\$")
_INLINE_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]{1,400})(?<!\\)\$(?!\$)(?!\d)")
_STRONG_MATH_OP_RE = re.compile(r"[=<>≤≥≠≈^_\\*/×÷]")
_PROSE_WORD_SEQ_RE = re.compile(r"\b[A-Za-z]{3,}\b")
_RAW_PROSE_XML_TAG_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])<(?P<open>[A-Za-z_][A-Za-z0-9_.:-]*)"
    r"(?:(?:[ \t]+[A-Za-z_:][A-Za-z0-9_.:-]*[ \t]*=[ \t]*(?:\"[^\"<>\n]{0,120}\"|'[^'<>\n]{0,120}'|[^\s<>\"'\n]{1,80}))+"
    r"|=[^<>\n]{1,120})?[ \t]*/?>"
    r"|</(?P<close>[A-Za-z_][A-Za-z0-9_.:-]*)[ \t]*>)"
)
_INLINE_MATH_SKIP_RE = re.compile(
    r"(?<!\\)\$\$[^$\n]{1,600}(?<!\\)\$\$|(?<!\\)(?<!\$)\$(?!\$)[^$\n]{1,400}(?<!\\)\$(?!\$)(?!\d)"
)
_URI_SCHEME_PREFIXES = ("http:", "https:", "mailto:", "ftp:", "tel:", "urn:")
_VALID_HTML_TAGS = frozenset(
    {
        "table", "thead", "tbody", "tfoot", "tr", "td", "th", "caption", "colgroup", "col",
        "sup", "sub", "br", "hr", "img", "p", "div", "span", "a", "b", "i", "u", "s",
        "em", "strong", "code", "pre", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6",
        "blockquote", "figure", "figcaption", "mark", "small", "del", "ins",
        "details", "summary", "kbd", "svg", "math", "dl", "dt", "dd",
        "abbr", "cite", "dfn", "var", "samp", "ruby", "rt", "rp", "wbr", "time", "bdi", "bdo",
    }
)
_UNESCAPED_MATH_PCT_RE = re.compile(r"(?<!\\)%|(?<=[\d}\)])\\\\%")

# v3.6.2 Universal LaTeX AST & Table Hygiene patterns
_DISPLAY_DOLLAR_RE = re.compile(r"\$\$([^$]+?)\$\$", re.S)
_ALIGN_STAR_RE = re.compile(r"\\(begin|end)\{align\*?\}")
_ARR_TOK_RE = re.compile(r"\\(begin|end)\{array\}")
_INNER_ENV_RE = re.compile(
    r"\\begin\{(?:bmatrix|pmatrix|vmatrix|Bmatrix|Vmatrix|matrix|smallmatrix|cases|dcases|aligned|align\*?|gather\*?|split|array)\}|\\substack\b"
)
_OUTER_ARRAY_RE = re.compile(r"\\begin\{array\}\s*\{[lcr| ]+\}(.*?)\\end\{array\}", re.S)
_SPLIT_ARR_RE = re.compile(r"\\begin\{array\}\s*\{([lcr| ]+)\}(.*?)\\end\{array\}", re.S)
_CONT_LINE_RE = re.compile(
    r"^\s*(?:&\s*)?(?:\\(?:equiv|le|leq|leqslant|ge|geq|geqslant|approx|simeq|cong|sim|propto|implies|Rightarrow|Longrightarrow|iff|Leftrightarrow|Longleftrightarrow|therefore|subset|subseteq|supset|supseteq)\b|[=<>])"
)
_MATRIX_ENV_RE = re.compile(
    r"\\begin\{(?:bmatrix|pmatrix|vmatrix|Bmatrix|Vmatrix|matrix|smallmatrix|cases|dcases|array)\}"
)
_EMB_ARR_RE = re.compile(r"\\begin\{array\}\s*\{([lcr| ]*)\}(.*?)\\end\{array\}", re.S)
_HTML_TABLE_SPAN_RE = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.I | re.S)
_CELL_TYPO_RE = re.compile(r"(<(?:td|th)\b[^>]*>)(.*?)(</(?:td|th)\s*>)", re.I | re.S)
_SPACED_CJK_RE = re.compile(r"^[\u4e00-\u9fff](?: [\u4e00-\u9fff]){1,7}$")
_LATEX_CHECK_RE = re.compile(r"\$\s*\\(?:checkmark|surd)\s*\$")
_LATEX_PM_RE = re.compile(r"\s*\$\s*\\pm\s*\$\s*")
_LATEX_TIMES_RE = re.compile(r"\s*\$\s*\\times\s*\$\s*")
_LATEX_DIV_RE = re.compile(r"\s*\$\s*\\div\s*\$\s*")
_LATEX_LEQ_RE = re.compile(r"\s*\$\s*\\leq?\s*\$\s*")
_LATEX_GEQ_RE = re.compile(r"\s*\$\s*\\geq?\s*\$\s*")
_UNIT_EXP_RE = re.compile(
    r"(?<![$\w])(\d+(?:\.\d+)?)\s*(mm|cm|dm|km|m|kg|g|mg|s|h|min|L|mL|Hz|Pa|N|J|W|V|A)\s*\$\s*(\^\{?[0-9+\-]+\}?)\s*\$"
)


def _is_plausible_inline_math(body: str) -> bool:
    if not body or not body.strip():
        return False
    if len(_PROSE_WORD_SEQ_RE.findall(body)) >= 2 and not _STRONG_MATH_OP_RE.search(body):
        return False
    return True


def _apply_outside_code(md_text: str, fn) -> tuple[str, int]:
    """Apply a chunk transform strictly outside fenced code blocks, `<pre>`, `<code>`, and inline code."""
    if not md_text:
        return md_text, 0
    total = 0
    parts: list[str] = []
    pos = 0
    for m in _CODE_FENCE_OR_INLINE_RE.finditer(md_text):
        if m.start() > pos:
            chunk, cnt = fn(md_text[pos : m.start()])
            parts.append(chunk)
            total += cnt
        parts.append(m.group(0))
        pos = m.end()
    if pos < len(md_text):
        chunk, cnt = fn(md_text[pos:])
        parts.append(chunk)
        total += cnt
    return ("".join(parts) if total else md_text), total


def normalize_math_percent(math_expr: str) -> str:
    """Repair standalone unescaped ``%`` and double-escaped numeric ``\\%`` inside LaTeX math in O(N) time.

    Preserves LaTeX row breaks ``\\\\`` preceding ``%`` comments (e.g. ``a = 1 \\\\% comment``).
    """
    if "%" not in math_expr:
        return math_expr
    return _UNESCAPED_MATH_PCT_RE.sub(r"\%", math_expr)


def normalize_split_math_decimals(math_expr: str) -> str:
    """Rejoin OCR-split decimal digits inside math expressions (e.g. ``1 0 . 9`` -> ``10.9``).

    Strictly requires horizontal space adjacent to the decimal point (linear-time, ReDoS-free),
    excludes superscripts/subscripts/LaTeX macro bare digit args, and never crosses newlines.
    """
    if "." not in math_expr or (" " not in math_expr and "\t" not in math_expr):
        return math_expr

    def _join(m: re.Match[str]) -> str:
        lhs_raw = m.group("lhs")
        rhs_raw = m.group("rhs")
        prefix_keep = ""
        if (" " in lhs_raw or "\t" in lhs_raw) and _PRECEDING_LATEX_MACRO_RE.search(math_expr[: m.start()]):
            # Preserve bare single-digit argument of preceding LaTeX macro (e.g. `\sqrt 2 0 . 5` -> `\sqrt 2 0.5`).
            head, sep, rest = re.split(r"([ \t]+)", lhs_raw, maxsplit=1)
            prefix_keep = head + sep
            lhs_raw = rest
        lhs = re.sub(r"[ \t]+", "", lhs_raw)
        rhs = re.sub(r"[ \t]+", "", rhs_raw)
        return f"{prefix_keep}{lhs}.{rhs}"

    return _SPLIT_MATH_DEC_RE.sub(_join, math_expr)


def fix_unmatched_end_array_depth(expr: str) -> tuple[str, bool]:
    """Repair strictly invalid LaTeX where ``\\end{array}`` appears at depth 0 before any ``\\begin{array}``."""
    if r"\end{array}" not in expr:
        return expr, False
    depth = 0
    first_neg = -1
    for m in _ARR_TOK_RE.finditer(expr):
        if m.group(1) == "begin":
            depth += 1
        else:
            if depth == 0:
                first_neg = m.start()
                break
            depth -= 1
    if first_neg >= 0:
        head = expr[:first_neg]
        if ("&" in head or r"\\" in head) and head.strip():
            rows = [r for r in head.split(r"\\") if r.strip()]
            max_cols = max((r.count("&") + 1 for r in rows), default=2)
            max_cols = max(1, min(max_cols, 16))
            col_spec = "c" * max_cols
            return f"\\begin{{array}}{{{col_spec}}}\n" + expr.lstrip(), True
    return expr, False


def _can_safely_unwrap_array_body(body: str) -> bool:
    """Return True iff ``body`` is a balanced single-cell inner payload (zero depth-0 ``&``, no ``\\hline``)."""
    if r"\hline" in body or body.count(r"\begin{") != body.count(r"\end{"):
        return False
    depth = 0
    i = 0
    n = len(body)
    while i < n:
        if body.startswith(r"\begin{", i):
            depth += 1
            i += 7
            continue
        if body.startswith(r"\end{", i):
            depth -= 1
            if depth < 0:
                return False
            i += 5
            continue
        if body[i] == "&" and depth == 0 and (i == 0 or body[i - 1] != "\\"):
            return False
        i += 1
    return depth == 0


def unwrap_nested_array_in_math(expr: str) -> tuple[str, bool]:
    """Unwrap spurious outer ``\\begin{array}{l|c|r}`` wrapping inner matrix/cases/``\\substack`` environments."""
    if r"\begin{array}" not in expr:
        return expr, False
    changed = False
    s = expr.strip()
    m = _OUTER_ARRAY_RE.fullmatch(s)
    if m:
        inner = m.group(1).strip()
        if _INNER_ENV_RE.search(inner) and _can_safely_unwrap_array_body(inner):
            return inner, True
    if _INNER_ENV_RE.search(s):

        def _repl(mo: re.Match[str]) -> str:
            nonlocal changed
            body = mo.group(1).strip()
            if re.search(r"\\begin\{(?:bmatrix|pmatrix|vmatrix|cases|matrix)\}|\\substack\b", body):
                if _can_safely_unwrap_array_body(body):
                    changed = True
                    return body
            return mo.group(0)

        s2 = _OUTER_ARRAY_RE.sub(_repl, s)
        if changed:
            return s2, True
    return expr, False


def fix_bare_amp_matrix_outside_env(expr: str) -> tuple[str, bool]:
    """Repair strictly invalid LaTeX where top-level ``&`` + ``\\\\`` appear outside any ``\\begin{...}`` env."""
    s = expr.strip()
    if "&" not in s or r"\\" not in s or r"\begin{" in s or r"\end{" in s:
        return expr, False
    has_top_amp = False
    has_top_nl = False
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "&" and (i == 0 or s[i - 1] != "\\"):
            has_top_amp = True
        elif s.startswith(r"\\", i):
            has_top_nl = True
        i += 1
    if has_top_amp and has_top_nl:
        rows = [r for r in s.split(r"\\") if r.strip()]
        if len(rows) >= 2:
            max_cols = max((r.count("&") + 1 for r in rows), default=2)
            max_cols = max(2, min(max_cols, 16))
            col_spec = "c" * max_cols
            return f"\\begin{{array}}{{{col_spec}}}\n" + s + "\n\\end{array}", True
    return expr, False


def fix_embedded_single_col_array(expr: str) -> tuple[str, bool]:
    """Convert embedded (non-full-block) single-column ``\\begin{array}{l|c|r}`` to ``\\begin{aligned}``."""
    if r"\begin{array}" not in expr:
        return expr, False
    s = expr.strip()
    changed = False

    def _repl(m: re.Match[str]) -> str:
        nonlocal changed
        if m.start() == 0 and m.end() == len(s):
            return m.group(0)
        raw_spec = m.group(1)
        if "|" in raw_spec:
            return m.group(0)
        spec = raw_spec.replace(" ", "")
        if len(spec) <= 1 and (spec == "" or spec in ("l", "c", "r")):
            body = m.group(2)
            if r"\hline" not in body and body.count(r"\begin{") == body.count(r"\end{"):
                changed = True
                return r"\begin{aligned}" + body + r"\end{aligned}"
        return m.group(0)

    s2 = _EMB_ARR_RE.sub(_repl, s)
    return (s2 if changed else expr), changed


def fix_top_level_newline_outside_env(expr: str) -> tuple[str, bool]:
    """Wrap strictly invalid LaTeX where top-level ``\\\\`` appears inside ``$$...$$`` outside any env."""
    if r"\\" not in expr:
        return expr, False
    s = expr.strip()
    if r"\\%" in s:
        return expr, False
    depth = 0
    brace = 0
    i = 0
    n = len(s)
    has_top_nl = False
    while i < n:
        if s.startswith(r"\begin{", i):
            depth += 1
            i += 7
            continue
        if s.startswith(r"\end{", i):
            depth = max(0, depth - 1)
            i += 5
            continue
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            brace += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            brace = max(0, brace - 1)
        elif depth == 0 and brace == 0 and s.startswith(r"\\", i):
            has_top_nl = True
            break
        i += 1
    if has_top_nl and s.count(r"\begin{") == s.count(r"\end{"):
        return "\\begin{aligned}\n" + s + "\n\\end{aligned}", True
    return expr, False


def fix_illegal_nested_align(expr: str) -> tuple[str, bool]:
    """Inside ``$$...$$``, convert illegal nested ``\\begin{align*}``/``\\begin{align}`` to ``\\begin{aligned}``.

    In AMS-LaTeX, ``align``/``align*`` inside ``$$...$$`` always fails compilation with
    ``Erroneous nesting of equation structures``. Skips blocks containing ``\\\\%`` comments.
    """
    if r"\begin{align}" not in expr and r"\begin{align*}" not in expr:
        return expr, False
    if r"\\%" in expr:
        return expr, False
    fixed = _ALIGN_STAR_RE.sub(lambda m: f"\\{m.group(1)}{{aligned}}", expr)
    return fixed, (fixed != expr)


def repair_display_latex_validity(display: str) -> tuple[str, bool]:
    """Apply strict LaTeX validity repairs to a standalone ``$$...$$`` display math block (fixed-point)."""
    s = display.strip()
    if not (s.startswith("$$") and s.endswith("$$") and len(s) > 4):
        return display, False
    inner = s[2:-2]
    changed = False
    for _ in range(3):
        pass_changed = False
        for fn in (
            fix_unmatched_end_array_depth,
            unwrap_nested_array_in_math,
            fix_bare_amp_matrix_outside_env,
            fix_embedded_single_col_array,
            fix_top_level_newline_outside_env,
            fix_illegal_nested_align,
        ):
            inner, ch = fn(inner)
            if ch:
                pass_changed = True
                changed = True
        if not pass_changed:
            break
    if not changed:
        return display, False
    return f"$$\n{inner.strip()}\n$$", True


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


def normalize_table_typography(table: str) -> str:
    """Normalize LaTeX cell checkmarks/operators and justified single-Han spaced headers in HTML tables."""
    if len(re.findall(r"<table\b", table, re.I)) != 1 or re.search(r"<(?:code|pre|math)\b", table, re.I):
        return table

    def _norm_cell(cm: re.Match[str]) -> str:
        open_t, body, close_t = cm.group(1), cm.group(2), cm.group(3)
        s = body
        if "$" in s:
            s = _LATEX_CHECK_RE.sub("√", s)
            s = _LATEX_PM_RE.sub("±", s)
            s = _LATEX_TIMES_RE.sub("×", s)
            s = _LATEX_DIV_RE.sub("÷", s)
            s = _LATEX_LEQ_RE.sub("≤", s)
            s = _LATEX_GEQ_RE.sub("≥", s)
        st = s.strip()
        if " " in st and _SPACED_CJK_RE.match(st):
            s = st.replace(" ", "")
        return open_t + s + close_t

    return _CELL_TYPO_RE.sub(_norm_cell, table)


def _split_top_level_rows(body: str) -> list[str] | None:
    rows: list[str] = []
    buf: list[str] = []
    depth = 0
    env_depth = 0
    i = 0
    n = len(body)
    while i < n:
        if body.startswith(r"\begin{", i):
            env_depth += 1
            buf.append(r"\begin{")
            i += 7
            continue
        if body.startswith(r"\end{", i):
            env_depth = max(0, env_depth - 1)
            buf.append(r"\end{")
            i += 5
            continue
        ch = body[i]
        if ch == "\\" and i + 1 < n:
            nxt = body[i + 1]
            if nxt == "\\" and depth == 0 and env_depth == 0:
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


def split_continuation_array_derivations(display: str) -> str:
    """Split pure multi-line continuation ``\\begin{array}{l/rl/ll/cl/c}`` derivations into standalone ``$$...$$``."""
    s = display.strip()
    if not (s.startswith("$$") and s.endswith("$$") and len(s) > 4):
        return display
    inner = s[2:-2].strip()
    am = _SPLIT_ARR_RE.fullmatch(inner)
    if not am:
        return display
    spec = am.group(1).replace(" ", "")
    if spec not in ("l", "rl", "ll", "cl", "c"):
        return display
    body = am.group(2).strip()
    if not body or _MATRIX_ENV_RE.search(body) or r"\\%" in body:
        return display
    if r"\left" in body and body.count(r"\left") != body.count(r"\right"):
        return display
    raw_rows = _split_top_level_rows(body)
    if not raw_rows:
        return display
    rows = [r.strip() for r in raw_rows if r.strip()]
    if len(rows) < 2 or len(rows) > 12:
        return display
    if sum(1 for r in rows[1:] if _CONT_LINE_RE.match(r)) == 0:
        return display
    cleaned: list[str] = []
    for r in rows:
        if r.count(r"\left") != r.count(r"\right"):
            return display
        line = _strip_single_top_level_amp(r)
        if not line:
            return display
        cleaned.append(line)
    if len(cleaned) < 2:
        return display
    return "\n\n".join(f"$$ {ln} $$" for ln in cleaned)


def unpack_aligned_only(display: str) -> str:
    """Unpack top-level ``$$ \\begin{aligned} ... \\end{aligned} $$`` into separate ``$$ ... $$`` blocks."""
    m = _ALIGNED_ONLY_BLOCK_RE.fullmatch(display)
    if not m:
        return display
    body = m.group("body").strip()
    if not body or _UNSAFE_INSIDE_ALIGN_RE.search(body) or r"\\%" in body:
        return display
    raw_rows = _split_top_level_rows(body)
    if not raw_rows:
        return display
    cleaned: list[str] = []
    for raw in raw_rows:
        s = raw.strip()
        if not s:
            continue
        if s.count(r"\left") != s.count(r"\right"):
            return display
        line = _strip_single_top_level_amp(s)
        if not line or line.startswith(("&", "\\\\")):
            return display
        cleaned.append(line)
    if len(cleaned) < 2 or len(cleaned) > 12 or not any(_REL_RE.search(ln) for ln in cleaned):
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


def _paren_balance(expr: str) -> int:
    d = 0
    for i, ch in enumerate(expr):
        if i > 0 and expr[i - 1] == "\\":
            continue
        if ch == "(":
            d += 1
        elif ch == ")":
            d -= 1
    return d


def rejoin_unbalanced_paren_display_math(chunk: str) -> tuple[str, int]:
    """Rejoin adjacent ``$$...$$`` blocks separated only by whitespace across unclosed ``(`` / ``)``."""
    if "$$" not in chunk or "(" not in chunk or ")" not in chunk:
        return chunk, 0
    matches = list(_DISPLAY_DOLLAR_RE.finditer(chunk))
    if len(matches) < 2:
        return chunk, 0
    out: list[str] = []
    pos = 0
    merges = 0
    i = 0
    while i < len(matches):
        m0 = matches[i]
        out.append(chunk[pos : m0.start()])
        cur = m0.group(1).strip()
        end_idx = m0.end()
        bal = _paren_balance(cur)
        j = i + 1
        while bal > 0 and j < len(matches):
            mj = matches[j]
            if chunk[end_idx : mj.start()].strip() != "":
                break
            nxt = mj.group(1).strip()
            b_nxt = _paren_balance(nxt)
            if b_nxt < 0 and abs(bal + b_nxt) < bal:
                cur = cur + " " + nxt
                bal += b_nxt
                end_idx = mj.end()
                merges += 1
                j += 1
            else:
                break
        if j > i + 1:
            out.append("$$\n" + cur + "\n$$")
        else:
            out.append(chunk[m0.start() : m0.end()])
        pos = end_idx
        i = j
    out.append(chunk[pos:])
    return ("".join(out) if merges else chunk), merges


def dedup_consecutive_identical_tables(chunk: str) -> tuple[str, int]:
    """Remove strictly identical consecutive HTML ``<table>...</table>`` duplicates (len >= 150) in O(N) time."""
    if "<table" not in chunk.lower():
        return chunk, 0
    out: list[str] = []
    pos = 0
    removed = 0
    prev_tbl: str | None = None
    prev_end = -1
    for m in _HTML_TABLE_SPAN_RE.finditer(chunk):
        cur_tbl = m.group(0)
        if (
            prev_tbl is not None
            and len(cur_tbl) >= 150
            and cur_tbl == prev_tbl
            and chunk[prev_end : m.start()].strip() == ""
        ):
            removed += 1
            pos = m.end()
            prev_end = m.end()
            continue
        out.append(chunk[pos : m.end()])
        pos = m.end()
        prev_tbl = cur_tbl
        prev_end = m.end()
    if not removed:
        return chunk, 0
    out.append(chunk[pos:])
    return "".join(out), removed


def trim_repetition_loops(chunk: str) -> tuple[str, int]:
    """Truncate pathological repeated identical non-table/non-math prose lines (``>= 4`` consecutive, len >= 8)."""
    lines = chunk.splitlines()
    if len(lines) < 12:
        return chunk, 0
    out: list[str] = []
    run_line: str | None = None
    run_cnt = 0
    trimmed = 0
    in_table = 0
    in_display_math = False
    for ln in lines:
        low = ln.lower()
        n_open = len(re.findall(r"<table\b", low))
        n_close = len(re.findall(r"</table\s*>", low))
        is_tbl_line = in_table > 0 or n_open > 0 or "<tr" in low or "<td" in low or "<th" in low
        in_table = max(0, in_table + n_open - n_close)
        s = ln.strip()
        n_dd = s.count("$$") - s.count(r"\$$")
        is_math_or_pipe = in_display_math or n_dd > 0 or s.startswith("|") or r"\\" in s
        if n_dd % 2 == 1:
            in_display_math = not in_display_math
        is_structural = is_tbl_line or is_math_or_pipe
        if (not is_structural) and s and len(s) >= 8 and s == run_line:
            run_cnt += 1
            if run_cnt <= 3:
                out.append(ln)
            else:
                trimmed += 1
        else:
            run_line = None if is_structural else s
            run_cnt = 1
            out.append(ln)
    if not trimmed:
        return chunk, 0
    return ("\n".join(out) + ("\n" if chunk.endswith("\n") else "")), trimmed


def rejoin_fragmented_unit_exponents(chunk: str) -> tuple[str, int]:
    """Rejoin fragmented inline numeric-unit exponents (e.g. ``5.076 m $^{2}$`` -> ``$5.076\\,\\text{m}^{2}$``)."""
    if "$" not in chunk or "^" not in chunk:
        return chunk, 0
    cnt = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal cnt
        cnt += 1
        num, unit, exp = m.group(1), m.group(2), m.group(3)
        return "$" + num + r"\,\text{" + unit + "}" + exp + "$"

    return _UNIT_EXP_RE.sub(_repl, chunk), cnt


def escape_prose_xml_tags(chunk: str) -> tuple[str, int]:
    """Wrap raw non-HTML XML tags in Markdown prose with inline code spans (skips valid HTML & inline math)."""
    if "<" not in chunk or ">" not in chunk:
        return chunk, 0
    hits = 0

    def _wrap(m: re.Match[str]) -> str:
        nonlocal hits
        name = (m.group("open") or m.group("close") or "").lower()
        if name in _VALID_HTML_TAGS or name.startswith(_URI_SCHEME_PREFIXES):
            return m.group(0)
        hits += 1
        return f"`{m.group(0)}`"

    if "$" not in chunk:
        return _RAW_PROSE_XML_TAG_RE.sub(_wrap, chunk), hits
    out: list[str] = []
    pos = 0
    for mm in _INLINE_MATH_SKIP_RE.finditer(chunk):
        if mm.start() > pos:
            out.append(_RAW_PROSE_XML_TAG_RE.sub(_wrap, chunk[pos : mm.start()]))
        out.append(mm.group(0))
        pos = mm.end()
    if pos < len(chunk):
        out.append(_RAW_PROSE_XML_TAG_RE.sub(_wrap, chunk[pos:]))
    return "".join(out), hits


def apply_export_canonicalization(
    md_text: str,
    *,
    grids: bool = True,
    marks: bool = True,
    table_typography: bool = True,
    aligned_only: bool = True,
    array_derivations: bool = True,
    latex_validity: bool = True,
    paren_rejoin: bool = False,
    unit_exponents: bool = True,
    table_dedup: bool = True,
    loop_trim: bool = True,
    pure_arith: bool = True,
    split_numbers: bool = True,
    math_percent: bool = True,
    prose_xml: bool = True,
) -> tuple[str, dict[str, int]]:
    """Apply conservative, idempotent Markdown/HTML/LaTeX export canonicalization rules."""
    if not md_text or not any(
        (
            grids,
            marks,
            table_typography,
            aligned_only,
            array_derivations,
            latex_validity,
            paren_rejoin,
            unit_exponents,
            table_dedup,
            loop_trim,
            pure_arith,
            split_numbers,
            math_percent,
            prose_xml,
        )
    ):
        return md_text, {}
    counts: Counter[str] = Counter()
    out = md_text

    if loop_trim:
        out, n_trim = _apply_outside_code(out, trim_repetition_loops)
        if n_trim:
            counts["loop_trim"] += n_trim
    if table_dedup and "<table" in out.lower():
        out, n_dedup = _apply_outside_code(out, dedup_consecutive_identical_tables)
        if n_dedup:
            counts["table_dedup"] += n_dedup
    if paren_rejoin and "$$" in out and "(" in out and ")" in out:
        out, n_paren = _apply_outside_code(out, rejoin_unbalanced_paren_display_math)
        if n_paren:
            counts["paren_rejoin"] += n_paren

    def _transform(match: re.Match[str]) -> str:
        original = match[0]
        if match["display"]:
            cur = original
            if split_numbers:
                fixed = normalize_split_math_decimals(cur)
                if fixed != cur:
                    counts["split_numbers"] += 1
                    cur = fixed
            if math_percent:
                fixed_pct = normalize_math_percent(cur)
                if fixed_pct != cur:
                    counts["math_percent"] += 1
                    cur = fixed_pct
            if latex_validity:
                fixed_lv, lv_ch = repair_display_latex_validity(cur)
                if lv_ch:
                    counts["latex_validity"] += 1
                    cur = fixed_lv
            if grids:
                nxt = ruled_grid_to_html(cur)
                if nxt != cur:
                    counts["grid"] += 1
                    return nxt
            def _maybe_unwrap_split_arith(split_out: str) -> str:
                if not pure_arith:
                    return split_out
                parts = split_out.split("\n\n")
                unwrapped_parts: list[str] = []
                any_unwrapped = False
                for part in parts:
                    u = unwrap_pure_arithmetic(part)
                    if u != part:
                        any_unwrapped = True
                    unwrapped_parts.append(u)
                if any_unwrapped:
                    counts["pure_arith"] += 1
                    return "\n\n".join(unwrapped_parts)
                return split_out

            if array_derivations:
                nxt = split_continuation_array_derivations(cur)
                if nxt != cur:
                    counts["array_derivations"] += 1
                    return _maybe_unwrap_split_arith(nxt)
            if aligned_only:
                nxt = unpack_aligned_only(cur)
                if nxt != cur:
                    counts["aligned_only"] += 1
                    return _maybe_unwrap_split_arith(nxt)
            if pure_arith:
                nxt = unwrap_pure_arithmetic(cur)
                if nxt != cur:
                    counts["pure_arith"] += 1
                    return nxt
            return cur
        if match["table"]:
            cur = original
            if marks:
                nxt = localize_cjk_table_marks(cur)
                if nxt != cur:
                    counts["marks"] += 1
                    cur = nxt
            if table_typography:
                nxt = normalize_table_typography(cur)
                if nxt != cur:
                    counts["table_typography"] += 1
                    cur = nxt
            return cur
        return original

    out = BLOCK_RE.sub(_transform, out)
    need_inline = "$" in out and (
        (split_numbers and "." in out)
        or (math_percent and "%" in out)
        or (unit_exponents and "^" in out)
        or (latex_validity and r"\begin{align" in out)
    )
    need_xml = prose_xml and ("<" in out and ">" in out)
    if need_inline or need_xml:

        def _fix_inline(m: re.Match[str]) -> str:
            body = m.group(1)
            if not _is_plausible_inline_math(body):
                return m.group(0)
            cur = body
            if split_numbers:
                fixed = normalize_split_math_decimals(cur)
                if fixed != cur:
                    counts["split_numbers"] += 1
                    cur = fixed
            if math_percent:
                fixed_pct = normalize_math_percent(cur)
                if fixed_pct != cur:
                    counts["math_percent"] += 1
                    cur = fixed_pct
            return f"${cur}$" if cur != body else m.group(0)

        def _fix_inline_display(m: re.Match[str]) -> str:
            body = m.group(1)
            cur = body
            if split_numbers:
                fixed = normalize_split_math_decimals(cur)
                if fixed != cur:
                    counts["split_numbers"] += 1
                    cur = fixed
            if math_percent:
                fixed_pct = normalize_math_percent(cur)
                if fixed_pct != cur:
                    counts["math_percent"] += 1
                    cur = fixed_pct
            if latex_validity:
                fixed_na, na_ch = fix_illegal_nested_align(cur)
                if na_ch:
                    counts["latex_validity"] += 1
                    cur = fixed_na
            return f"$${cur}$$" if cur != body else m.group(0)

        def _rewrite_nonblock(chunk: str) -> str:
            cur = chunk
            if unit_exponents and "$" in cur and "^" in cur:
                cur, u_n = rejoin_fragmented_unit_exponents(cur)
                if u_n:
                    counts["unit_exponents"] += u_n
            if need_inline:
                if "$$" in cur:
                    cur = _INLINE_DISPLAY_MATH_RE.sub(_fix_inline_display, cur)
                cur = _INLINE_MATH_RE.sub(_fix_inline, cur)
            if need_xml:
                cur, xml_n = escape_prose_xml_tags(cur)
                if xml_n:
                    counts["prose_xml"] += xml_n
            return cur

        parts: list[str] = []
        pos = 0
        for m in BLOCK_RE.finditer(out):
            if m.start() > pos:
                parts.append(_rewrite_nonblock(out[pos : m.start()]))
            parts.append(m.group(0))
            pos = m.end()
        if pos < len(out):
            parts.append(_rewrite_nonblock(out[pos:]))
        out = "".join(parts)
    return out, dict(counts)
