"""Unified long-page & dense-document anti-truncation controller.

Detects single-pass decoding truncation and GDN repetitive degeneration in strictly
linear O(N) time (zero backtracking / zero ReDoS) and plans bounded, monotonic recovery:
1. Monotonic ``max_tokens`` escalation within a safe ceiling (``4096 -> 8192 -> 10240``,
   hard ceiling ``12288``) on standard-aspect pages.
2. ``P2-Strips v3`` (``broadsheet_strips_p2``) divide-and-conquer strip recovery when
   already at high token budget, on broadsheet/multi-column pages, or on GDN tail loops
   where fresh shorter strip context breaks state drift.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field
from typing import Any

from uzhi_ocr_luma.runaway_guard import TRUNCATED_FINISH_REASONS, detect_semantic_or_structural_runaway

TOKEN_ESCALATION_LADDER: tuple[int, ...] = (4096, 8192, 10240)
MAX_SAFE_TOKENS: int = 12288
DEFAULT_BUDGET_SATURATION_RATIO: float = 0.96
DEFAULT_TAIL_LOOP_MIN_REPEATS: int = 6
DEFAULT_TABLE_ROW_LOOP_MIN_REPEATS: int = 12

_TABLE_OPEN_RE = re.compile(r"<table(?:\s|>)", re.IGNORECASE)
_TABLE_CLOSE_RE = re.compile(r"</table>", re.IGNORECASE)
_TR_OPEN_RE = re.compile(r"<tr(?:\s|>)", re.IGNORECASE)
_TR_CLOSE_RE = re.compile(r"</tr>", re.IGNORECASE)
_LATEX_BEGIN_RE = re.compile(r"\\begin\{([A-Za-z*]{1,32})\}")
_LATEX_END_RE = re.compile(r"\\end\{([A-Za-z*]{1,32})\}")
_HTML_TAG_STRIP_RE = re.compile(r"<[^<>]{0,80}>")
_HTML_FRAGMENT_RE = re.compile(r"(?:</?(?:table|thead|tbody|tfoot|tr|td|th|br)\b[^<>]*>|<[^<>]*$|^[a-zA-Z0-9=\"'\s/\-]+>)")
_TABLE_PLACEHOLDER_TOKEN_RE = re.compile(
    r"(?:不适用|适用|无|是|否|\b(?:n/a|na|nil|none|null)\b|[¥$€£￥%‰,./:+\-—–~()（）\s\d]+)",
    re.IGNORECASE,
)
_RULE_ONLY_RE = re.compile(r"^[\s\-=_.*~|+#—–]+$")
_INT_LINE_RE = re.compile(r"^\d{1,6}$")
_UNCLOSED_TRAILING_TAG_RE = re.compile(r"<[a-zA-Z][^<>]{0,120}$")
_SAFE_END_CHARS: frozenset[str] = frozenset("。！？.!?：:;；)）]】}>\"'”’—…$%`~*")


@dataclass(frozen=True)
class TruncationAssessment:
    """Deterministic structural & budget assessment of a single-pass OCR output."""

    is_truncated: bool
    severity: str
    reasons: tuple[str, ...]
    finish_reason: str
    has_unclosed_table: bool
    has_unclosed_tr: bool
    has_unclosed_formula: bool
    has_tail_repetition_loop: bool
    has_abrupt_cutoff: bool
    budget_saturated: bool
    under_covered_density: bool
    estimated_tokens: int
    max_tokens_used: int | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LongPageRecoveryPlan:
    """Bounded recovery action emitted by ``plan_long_page_recovery``."""

    action: str  # "none" | "escalate_max_tokens" | "p2_strips_v3" | "truncate_tail_fallback" | "exhausted"
    next_max_tokens: int
    use_p2_strips: bool
    reason: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _strip_fenced_code_linear(text: str) -> str:
    if "```" not in text and "~~~" not in text:
        return text
    kept: list[str] = []
    in_fence = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            in_fence = not in_fence
            continue
        if not in_fence:
            kept.append(line)
    return "\n".join(kept)


def _find_balanced_table_spans_linear(text: str) -> list[tuple[int, int]]:
    """Find balanced ``<table>...</table>`` spans in strict monotonic two-cursor O(N) time."""
    if not text:
        return []
    low = text.lower()
    if "<table" not in low or "</table>" not in low:
        return []
    n = len(low)
    spans: list[tuple[int, int]] = []
    stack: list[int] = []
    nxt_open = low.find("<table", 0)
    nxt_close = low.find("</table>", 0)
    while nxt_open >= 0 or nxt_close >= 0:
        if nxt_open >= 0 and (nxt_close < 0 or nxt_open < nxt_close):
            after = nxt_open + 6
            if after == n or low[after] in " \t\r\n>/":
                stack.append(nxt_open)
            nxt_open = low.find("<table", after)
        else:
            end = nxt_close + 8
            if stack:
                start = stack.pop()
                while spans and spans[-1][0] >= start:
                    spans.pop()
                spans.append((start, end))
            nxt_close = low.find("</table>", end)
    return spans


def _strip_balanced_tables_linear(text: str) -> str:
    spans = _find_balanced_table_spans_linear(text)
    if not spans:
        return text
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            pieces.append(text[cursor:start])
        pieces.append(" ")
        cursor = end
    if cursor < len(text):
        pieces.append(text[cursor:])
    return "".join(pieces)


def _has_unbalanced_display_math_linear(clean_text: str) -> bool:
    if "$$" not in clean_text:
        return False
    outside = _strip_balanced_tables_linear(clean_text)
    count, i, n = 0, 0, len(outside)
    while i < n - 1:
        if outside[i] == "$" and outside[i + 1] == "$" and (i == 0 or outside[i - 1] != "\\"):
            count += 1
            i += 2
        else:
            i += 1
    return (count % 2) == 1


def _is_benign_scaffold(chunk: str) -> bool:
    """Return True for table tags, numeric/placeholder cell fragments, and rule dividers."""
    s = chunk.strip()
    if not s or _RULE_ONLY_RE.match(s):
        return True
    stripped = _HTML_FRAGMENT_RE.sub(" ", _HTML_TAG_STRIP_RE.sub(" ", s)).replace("|", " ").strip()
    if not stripped:
        return True
    residual = _TABLE_PLACEHOLDER_TOKEN_RE.sub("", stripped).strip()
    return not residual


def _extract_tr_rows_linear(text: str) -> list[str]:
    low = text.lower()
    if "<tr" not in low or "</tr>" not in low:
        return []
    rows: list[str] = []
    pos, n = 0, len(low)
    while pos < n:
        s = low.find("<tr", pos)
        if s < 0:
            break
        after = s + 3
        if after < n and low[after] not in " \t\r\n>/":
            pos = after
            continue
        e = low.find("</tr>", after)
        if e < 0:
            break
        rows.append(text[s : e + 5].strip())
        pos = e + 5
    return rows


def _scan_tail_period_repeats(stripped_tail: str, min_repeats: int) -> tuple[int, int]:
    n_st = len(stripped_tail)
    max_rep, best_p = 0, 0
    max_p = min(128, n_st // max(2, min_repeats))
    for period in range(6, max_p + 1):
        unit = stripped_tail[n_st - period : n_st]
        if _is_benign_scaffold(unit):
            continue
        reps, cursor = 1, n_st - period
        while cursor >= period and stripped_tail[cursor - period : cursor] == unit:
            reps += 1
            cursor -= period
        if reps > max_rep:
            max_rep, best_p = reps, period
            if max_rep >= min_repeats:
                break
    return max_rep, best_p


def _detect_table_row_loop_linear(tail: str, *, min_row_repeats: int) -> tuple[int, str]:
    """Detect verbatim repeated non-placeholder HTML/Markdown table rows in O(N) time."""
    tr_rows = [r for r in _extract_tr_rows_linear(tail) if not _is_benign_scaffold(r)]
    md_rows = [
        ln.strip()
        for ln in tail.splitlines()
        if ln.count("|") >= 2 and not _is_benign_scaffold(ln)
    ]
    best_cnt, best_row = 0, ""
    for pool in (tr_rows, md_rows):
        if pool:
            row, cnt = collections.Counter(pool).most_common(1)[0]
            if cnt > best_cnt:
                best_cnt, best_row = cnt, row
    return (best_cnt if best_cnt >= min_row_repeats else 0), best_row


def _detect_tail_repetition_linear(
    text: str,
    *,
    has_unclosed_table: bool = False,
    min_repeats: int = DEFAULT_TAIL_LOOP_MIN_REPEATS,
) -> tuple[bool, dict[str, Any]]:
    """Detect GDN repetitive degeneration in O(N) without false-flagging clean financial tables."""
    tail = text[-4096:]
    if len(tail) < 60:
        return False, {"tail_chars": len(tail), "max_line_repeats": 0, "max_ngram_repeats": 0, "tail_period_repeats": 0}

    row_rep, top_row = _detect_table_row_loop_linear(tail, min_row_repeats=DEFAULT_TABLE_ROW_LOOP_MIN_REPEATS)

    # Separate prose from balanced HTML tables (full-text O(N) strip so huge balanced tables
    # spanning >4KB don't leak trailing <tr> fragments into prose n-gram scans) and MD pipe rows.
    prose_tail = _strip_balanced_tables_linear(text)[-4096:]
    prose_lines = [ln for ln in prose_tail.splitlines() if ln.count("|") < 2]
    prose_text = "\n".join(prose_lines)
    eff_min = DEFAULT_TABLE_ROW_LOOP_MIN_REPEATS if has_unclosed_table and "<td" in prose_tail.lower() else min_repeats

    lines = [ln.strip() for ln in prose_lines if len(ln.strip()) >= 8 and not _is_benign_scaffold(ln)]
    top_line, max_line_rep = collections.Counter(lines).most_common(1)[0] if lines else ("", 0)

    max_ng_rep, top_ng = 0, ""
    for win, stride in ((20, 10), (32, 16)):
        if len(prose_text) < win * eff_min:
            continue
        counts = collections.Counter(
            prose_text[i : i + win]
            for i in range(0, len(prose_text) - win + 1, stride)
            if not _is_benign_scaffold(prose_text[i : i + win])
        )
        if counts:
            cand_ng, cand_rep = counts.most_common(1)[0]
            if cand_rep > max_ng_rep:
                max_ng_rep, top_ng = cand_rep, cand_ng

    max_period_rep, best_period = _scan_tail_period_repeats(prose_text[-1024:].rstrip(), eff_min)

    count_run, prev_val = 0, None
    for ln in reversed([ln.strip() for ln in prose_text[-1500:].splitlines() if ln.strip()]):
        if _INT_LINE_RE.match(ln):
            val = int(ln)
            if prev_val is None or prev_val - val == 1:
                count_run += 1
                prev_val = val
                continue
        break

    is_loop = (
        row_rep >= DEFAULT_TABLE_ROW_LOOP_MIN_REPEATS
        or max_line_rep >= eff_min
        or max_ng_rep >= eff_min
        or max_period_rep >= eff_min
        or count_run >= 12
    )
    return is_loop, {
        "tail_chars": len(tail),
        "max_table_row_repeats": int(row_rep),
        "max_line_repeats": int(max_line_rep),
        "max_ngram_repeats": int(max_ng_rep),
        "tail_period_repeats": int(max_period_rep),
        "tail_period_len": int(best_period),
        "tail_count_run": int(count_run),
        "preview": (top_row or top_line or top_ng)[:60],
    }


def _estimate_token_count_linear(text: str) -> int:
    if not text:
        return 0
    cjk = sum(
        1
        for ch in text
        if 0x4E00 <= (c := ord(ch)) <= 0x9FFF or 0x3400 <= c <= 0x4DBF or 0x3000 <= c <= 0x303F
    )
    return int(round(cjk * 1.15 + (len(text) - cjk) * 0.30))


def _has_unclosed_latex_env(clean_text: str) -> bool:
    if "\\begin{" not in clean_text:
        return False
    begins = collections.Counter(_LATEX_BEGIN_RE.findall(clean_text))
    ends = collections.Counter(_LATEX_END_RE.findall(clean_text))
    return any(cnt > ends.get(env, 0) for env, cnt in begins.items())


def _evaluate_density_under_coverage(
    nonws_chars: int,
    expected_density_hint: float | dict[str, Any] | None,
) -> tuple[bool, int | None]:
    if expected_density_hint is None:
        return False, None
    if isinstance(expected_density_hint, (int, float)):
        exp_min = float(expected_density_hint)
        return (exp_min >= 400.0 and nonws_chars < int(round(0.35 * exp_min))), None
    if isinstance(expected_density_hint, dict):
        tok_override = (
            max(0, int(expected_density_hint["completion_tokens"]))
            if expected_density_hint.get("completion_tokens") is not None
            else None
        )
        exp_min = float(expected_density_hint.get("expected_min_chars", 0.0) or 0.0)
        readable_blocks = int(expected_density_hint.get("layout_readable_blocks", 0) or 0)
        under = (exp_min >= 400.0 and nonws_chars < int(round(0.35 * exp_min))) or (
            readable_blocks >= 25 and nonws_chars < 250
        )
        return under, tok_override
    return False, None


def detect_output_truncation(
    text: str,
    finish_reason: str | None = None,
    max_tokens_used: int | None = None,
    expected_density_hint: float | dict[str, Any] | None = None,
    *,
    budget_saturation_ratio: float = DEFAULT_BUDGET_SATURATION_RATIO,
    tail_loop_min_repeats: int = DEFAULT_TAIL_LOOP_MIN_REPEATS,
) -> TruncationAssessment:
    """Detect length truncation, structural cutoff, GDN loops, and severe under-coverage in O(N)."""
    raw = text or ""
    clean = _strip_fenced_code_linear(raw)
    fr = (finish_reason or "").strip().lower()
    nonws_chars = len("".join(raw.split()))

    open_tbl, close_tbl = len(_TABLE_OPEN_RE.findall(clean)), len(_TABLE_CLOSE_RE.findall(clean))
    open_tr, close_tr = len(_TR_OPEN_RE.findall(clean)), len(_TR_CLOSE_RE.findall(clean))
    has_unclosed_table, has_unclosed_tr = (open_tbl != close_tbl), (open_tr > close_tr)
    has_unclosed_formula = _has_unbalanced_display_math_linear(clean)
    has_tail_loop, loop_diag = _detect_tail_repetition_linear(
        raw, has_unclosed_table=has_unclosed_table, min_repeats=tail_loop_min_repeats
    )
    if not has_tail_loop:
        runaway_hit, runaway_reason, _ = detect_semantic_or_structural_runaway(raw)
        if runaway_hit:
            has_tail_loop = True
            loop_diag = {**loop_diag, "runaway_reason": runaway_reason}

    under_covered, tok_override = _evaluate_density_under_coverage(nonws_chars, expected_density_hint)
    est_tokens = tok_override if tok_override is not None else _estimate_token_count_linear(raw)
    budget_saturated = bool(
        max_tokens_used and int(max_tokens_used) > 0
        and est_tokens >= int(round(float(max_tokens_used) * float(budget_saturation_ratio)))
    )
    is_fr_trunc = fr in TRUNCATED_FINISH_REASONS
    stripped_end = clean.rstrip()
    trailing_incomplete = bool(_UNCLOSED_TRAILING_TAG_RE.search(stripped_end) or _has_unclosed_latex_env(clean))
    has_abrupt_cutoff = trailing_incomplete or bool(
        len(stripped_end) >= 120
        and stripped_end[-1] not in _SAFE_END_CHARS
        and (budget_saturated or under_covered or is_fr_trunc)
    )
    reasons = tuple(
        label
        for flag, label in (
            (fr == "length", "finish_reason_length"),
            (fr == "loop_abort", "finish_reason_loop_abort"),
            (has_unclosed_table, "unclosed_table"),
            (has_unclosed_tr, "unclosed_tr"),
            (has_unclosed_formula, "unclosed_display_formula"),
            (has_tail_loop, "tail_repetition_loop"),
            (budget_saturated, "token_budget_saturated"),
            (has_abrupt_cutoff, "abrupt_cutoff"),
            (under_covered, "density_under_coverage"),
        )
        if flag
    )
    severe = any((is_fr_trunc, has_unclosed_table, has_unclosed_tr, has_unclosed_formula, has_tail_loop, len(reasons) >= 2))
    return TruncationAssessment(
        is_truncated=bool(reasons),
        severity="severe" if severe else ("moderate" if reasons else "none"),
        reasons=reasons,
        finish_reason=fr,
        has_unclosed_table=has_unclosed_table,
        has_unclosed_tr=has_unclosed_tr,
        has_unclosed_formula=has_unclosed_formula,
        has_tail_repetition_loop=has_tail_loop,
        has_abrupt_cutoff=has_abrupt_cutoff,
        budget_saturated=budget_saturated,
        under_covered_density=under_covered,
        estimated_tokens=est_tokens,
        max_tokens_used=int(max_tokens_used) if max_tokens_used is not None else None,
        diagnostics={
            "nonws_chars": nonws_chars, "open_tables": open_tbl, "close_tables": close_tbl,
            "open_trs": open_tr, "close_trs": close_tr, "trailing_incomplete_markup": trailing_incomplete, **loop_diag,
        },
    )


def _next_token_rung(current_max_tokens: int) -> int | None:
    cur = max(0, int(current_max_tokens))
    for rung in TOKEN_ESCALATION_LADDER:
        if cur < rung:
            return min(MAX_SAFE_TOKENS, rung)
    return MAX_SAFE_TOKENS if cur < MAX_SAFE_TOKENS else None


def _plan_loop_recovery(
    cur_budget: int,
    *,
    dense_strip_eligible: bool,
    attempt: int,
    diag: dict[str, Any],
) -> LongPageRecoveryPlan:
    if dense_strip_eligible:
        return LongPageRecoveryPlan(
            action="p2_strips_v3",
            next_max_tokens=min(MAX_SAFE_TOKENS, max(cur_budget, 4096)),
            use_p2_strips=True,
            reason="repetition_loop_p2_strips_recovery",
            diagnostics=diag,
        )
    nxt = _next_token_rung(cur_budget)
    if nxt is not None and attempt < 2:
        return LongPageRecoveryPlan(
            action="escalate_max_tokens",
            next_max_tokens=nxt,
            use_p2_strips=False,
            reason="repetition_loop_bounded_retry",
            diagnostics=diag,
        )
    return LongPageRecoveryPlan(
        action="truncate_tail_fallback",
        next_max_tokens=min(MAX_SAFE_TOKENS, cur_budget),
        use_p2_strips=False,
        reason="repetition_loop_truncate_fallback",
        diagnostics=diag,
    )


def plan_long_page_recovery(
    assessment: TruncationAssessment,
    current_max_tokens: int,
    page_width: int,
    page_height: int,
    dense_strip_eligible: bool = False,
    *,
    attempt: int = 0,
) -> LongPageRecoveryPlan:
    """Plan deterministic bounded recovery for truncated or looping long-page outputs."""
    cur_budget = max(1, int(current_max_tokens))
    w, h = max(1, int(page_width)), max(1, int(page_height))
    page_pixels = w * h
    aspect = max(w, h) / float(min(w, h))
    is_broadsheet_geom = (page_pixels >= 5_000_000) or (aspect >= 1.85 and page_pixels >= 3_500_000)
    diag: dict[str, Any] = {
        "current_max_tokens": cur_budget,
        "page_pixels": page_pixels,
        "aspect_ratio": round(aspect, 3),
        "is_broadsheet_geom": is_broadsheet_geom,
        "dense_strip_eligible": bool(dense_strip_eligible),
        "attempt": int(attempt),
    }

    if not assessment.is_truncated:
        return LongPageRecoveryPlan("none", cur_budget, False, "output_complete", diag)
    if assessment.has_tail_repetition_loop:
        return _plan_loop_recovery(cur_budget, dense_strip_eligible=dense_strip_eligible, attempt=attempt, diag=diag)
    if dense_strip_eligible and is_broadsheet_geom:
        return LongPageRecoveryPlan(
            "p2_strips_v3", min(MAX_SAFE_TOKENS, max(cur_budget, 8192)), True, "broadsheet_dense_p2_strips", diag
        )
    if cur_budget < 8192:
        return LongPageRecoveryPlan("escalate_max_tokens", 8192, False, "escalate_budget_to_8192", diag)
    if cur_budget < 10240:
        if dense_strip_eligible and attempt >= 2:
            return LongPageRecoveryPlan("p2_strips_v3", min(MAX_SAFE_TOKENS, cur_budget), True, "high_budget_p2_strips_recovery", diag)
        return LongPageRecoveryPlan("escalate_max_tokens", 10240, False, "escalate_budget_to_10240", diag)
    if dense_strip_eligible:
        return LongPageRecoveryPlan("p2_strips_v3", min(MAX_SAFE_TOKENS, cur_budget), True, "ceiling_budget_p2_strips_recovery", diag)
    nxt_final = _next_token_rung(cur_budget)
    if nxt_final is not None and attempt < 3:
        return LongPageRecoveryPlan("escalate_max_tokens", nxt_final, False, f"escalate_budget_to_{nxt_final}", diag)
    return LongPageRecoveryPlan("exhausted", min(MAX_SAFE_TOKENS, cur_budget), False, "recovery_budget_ceiling_reached", diag)


def is_recovery_candidate_better(
    orig_text: str,
    orig_assess: TruncationAssessment,
    cand_text: str,
    cand_assess: TruncationAssessment,
) -> bool:
    """Return True iff recovery candidate strictly improves completeness without new defects."""
    if not (cand_text or "").strip():
        return False
    if cand_assess.has_tail_repetition_loop and not orig_assess.has_tail_repetition_loop:
        return False
    orig_nonws = len("".join((orig_text or "").split()))
    cand_nonws = len("".join(cand_text.split()))
    if not cand_assess.is_truncated and orig_assess.is_truncated:
        min_keep = max(40, int(round(0.25 * orig_nonws))) if orig_assess.has_tail_repetition_loop else int(round(0.85 * orig_nonws))
        return cand_nonws >= min_keep
    if len(cand_assess.reasons) < len(orig_assess.reasons) and cand_nonws >= int(round(0.90 * orig_nonws)):
        return True
    return (
        len(cand_assess.reasons) == len(orig_assess.reasons)
        and cand_nonws > int(round(1.15 * orig_nonws))
        and not cand_assess.has_tail_repetition_loop
    )


def _loop_peak(diag: dict[str, Any]) -> int:
    return max(
        int(diag.get("max_line_repeats", 0)),
        int(diag.get("max_ngram_repeats", 0)),
        int(diag.get("tail_period_repeats", 0)),
    )


def is_tail_truncation_better(
    orig_text: str,
    orig_assess: TruncationAssessment,
    cand_text: str,
    cand_assess: TruncationAssessment,
) -> bool:
    """Acceptance gate for in-place ``truncate_tail_fallback`` trimming (may remove >75% loop garbage)."""
    if not (cand_text or "").strip() or len(cand_text) >= len(orig_text or ""):
        return False
    orig_nonws, cand_nonws = len("".join((orig_text or "").split())), len("".join(cand_text.split()))
    if cand_nonws < min(12, orig_nonws):
        return False
    if (cand_assess.has_unclosed_table and not orig_assess.has_unclosed_table) or (
        cand_assess.has_unclosed_formula and not orig_assess.has_unclosed_formula
    ):
        return False
    if not cand_assess.has_tail_repetition_loop:
        return True
    return _loop_peak(cand_assess.diagnostics) < _loop_peak(orig_assess.diagnostics)


__all__ = [
    "DEFAULT_BUDGET_SATURATION_RATIO", "DEFAULT_TABLE_ROW_LOOP_MIN_REPEATS", "DEFAULT_TAIL_LOOP_MIN_REPEATS",
    "MAX_SAFE_TOKENS", "TOKEN_ESCALATION_LADDER", "LongPageRecoveryPlan", "TruncationAssessment",
    "detect_output_truncation", "is_recovery_candidate_better", "is_tail_truncation_better", "plan_long_page_recovery",
]
