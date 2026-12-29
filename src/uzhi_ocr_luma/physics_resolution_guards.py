"""Pure-physics resolution guards & table-formula conservation invariants for Adaptive 1.5-Stage.

Zero GPU / zero heavy ML dependencies (stdlib only):
  1. `check_formula_swallow_violation`: linear-time guard guaranteeing no table rewrite can
     drop outside-table `$$...$$` or `\\[...\\]` display formulas (ReDoS-safe, ignores
     fenced code blocks, escaped delimiters, inline `$...$`, and formulas inside `<table>`).
  2. `compute_2mp_formula_upscale_size` + `should_accept_2mp_formula_upscale`: pure-physics
     1.5x LANCZOS upscale sizing (with extreme-aspect edge cap) & strict monotonic acceptance
     gate for 1.0-2.5MP 150-DPI formula scans (0.00ms no-op on 4K camera captures >= 5.0MP).
  3. `should_accept_nyquist_38mp_table`: hardened Render-Back visual-verification gate for
     4K (>= 5.0MP) 3.8MP anti-aliased LANCZOS table candidates (0.00ms no-op on 2MP scans).
"""

from __future__ import annotations

import re

# Linear non-backtracking HTML table & fenced-code matchers (O(N) even on 10k+ unclosed tags).
_TABLE_BLOCK_RE = re.compile(r"<table\b[^<>]*>(?:(?!</?table\b)[\s\S])*?</table\s*>", re.IGNORECASE)
_FENCED_CODE_RE = re.compile(r"```(?:(?!```)[\s\S])*?```")

# Single-pass linear lexer: consumes inline `$...$` before checking `$$...$$` / `\[...\]`
# so adjacent inline math like `$a$$b$ ... $c$$d$` is never misclassified as a display block.
_FORMULA_LEX_RE = re.compile(
    r"(?P<inline>(?<!\\)\$(?!\$)(?!\s)(?:\\\$|[^\$\n])+?(?<!\s)(?<!\\)\$)"
    r"|(?P<disp_dollar>(?<!\\)(?<!\$)\$\$(?!\$)(?:(?!\$\$)[\s\S])+?(?<!\\)\$\$)"
    r"|(?P<disp_bracket>(?<!\\)\\\[(?:(?!(?<!\\)\\\[)(?!(?<!\\)\\\])[\s\S])+?(?<!\\)\\\])"
)


def count_display_formulas_outside_tables(md_text: str) -> int:
    """Count unescaped `$$...$$` and `\\[...\\]` display formulas outside tables & code fences."""
    if not md_text:
        return 0
    cleaned = _TABLE_BLOCK_RE.sub(" ", md_text) if "</table" in md_text.lower() else md_text
    if "```" in cleaned:
        cleaned = _FENCED_CODE_RE.sub(" ", cleaned)
    # Neutralize paired backslashes so LaTeX row breaks (`$$a \\$$`) still close while `\$$` stays escaped.
    cleaned = cleaned.replace("\\\\", "  ")
    return sum(
        1
        for m in _FORMULA_LEX_RE.finditer(cleaned)
        if m.lastgroup in ("disp_dollar", "disp_bracket")
    )


def check_formula_swallow_violation(prev_md: str, next_md: str) -> tuple[bool, int, int]:
    """Return `(violated, prev_count, next_count)` when a rewrite drops outside-table display formulas."""
    prev_n = count_display_formulas_outside_tables(prev_md)
    next_n = count_display_formulas_outside_tables(next_md)
    return (next_n < prev_n), prev_n, next_n


def compute_2mp_formula_upscale_size(
    img_w: int,
    img_h: int,
    *,
    min_pixels: int = 1_000_000,
    max_pixels: int = 2_500_000,
    max_scale: float = 1.5,
    target_pixels: int = 5_000_000,
    max_edge: int = 8192,
) -> tuple[int, int, float] | None:
    """Compute `(target_w, target_h, scale)` for 1.0-2.5MP scans, or `None` outside that band."""
    if img_w <= 0 or img_h <= 0:
        return None
    px = int(img_w) * int(img_h)
    if not (min_pixels <= px <= max_pixels):
        return None
    edge_cap = float(max_edge) / float(max(img_w, img_h))
    scale = min(float(max_scale), (float(target_pixels) / float(px)) ** 0.5, edge_cap)
    if scale <= 1.01:
        return None
    uw = max(28, int(round(img_w * scale)))
    uh = max(28, int(round(img_h * scale)))
    return uw, uh, scale


def should_accept_2mp_formula_upscale(
    cur_md: str,
    cand_md: str,
    *,
    cand_loop: bool,
    cand_unclosed: bool,
    cand_tables_valid: bool,
    min_len_ratio: float = 0.85,
    min_table_len_ratio: float = 0.70,
) -> tuple[bool, str]:
    """Strict monotonic acceptance gate for 2MP formula-scan 1.5x LANCZOS upscale."""
    if not cand_md or not cand_md.strip():
        return False, "empty"
    if cand_loop or cand_unclosed:
        return False, "loop_or_unclosed"
    if len(cand_md.strip()) < int(min_len_ratio * max(1, len(cur_md.strip()))):
        return False, "truncated_vs_s1"
    cur_fm = count_display_formulas_outside_tables(cur_md)
    cand_fm = count_display_formulas_outside_tables(cand_md)
    if cand_fm < cur_fm:
        return False, "dropped_display_formulas"
    cur_tbls = _TABLE_BLOCK_RE.findall(cur_md)
    cand_tbls = _TABLE_BLOCK_RE.findall(cand_md)
    if len(cand_tbls) != len(cur_tbls):
        return False, "table_count_changed"
    if cand_tbls:
        if not cand_tables_valid:
            return False, "invalid_or_ragged_table"
        for cur_t, cand_t in zip(cur_tbls, cand_tbls, strict=True):
            if len(cand_t.strip()) < int(min_table_len_ratio * max(1, len(cur_t.strip()))):
                return False, "table_truncated_vs_s1"
    return True, "accepted"


def should_accept_nyquist_38mp_table(
    s1_tbl: str,
    lp_tbl: str,
    *,
    lp_valid: bool,
    lp_ragged: bool,
    lp_loop: bool,
    lp_rows: int,
    lp_cols: int,
    lp_nonempty: int,
    token_f1: float,
    rb_avail: bool,
    rb_delta: float,
    hyb_delta: float,
    cand_col_collapse: bool,
    s1_loop: bool = False,
    min_token_f1: float = 0.35,
    min_len_ratio: float = 0.72,
    min_rb_delta: float = 0.042,
    min_hyb_delta: float = 0.015,
) -> tuple[bool, str]:
    """Hardened Render-Back visual-verification gate for 4K 3.8MP Nyquist table upgrades."""
    if not lp_valid or lp_ragged or lp_loop or cand_col_collapse:
        return False, "lp_invalid_or_collapsed"
    if lp_rows < 2 or lp_cols < 2 or lp_nonempty < 4:
        return False, "lp_too_small"
    if token_f1 < min_token_f1:
        return False, "low_token_overlap"
    if s1_loop:
        return True, "s1_loop_rescue"
    if len(lp_tbl) < int(min_len_ratio * max(1, len(s1_tbl))):
        return False, "lp_truncated_vs_s1"
    if not rb_avail or rb_delta < min_rb_delta or hyb_delta < min_hyb_delta:
        return False, "rb_visual_not_better"
    return True, "accepted"
