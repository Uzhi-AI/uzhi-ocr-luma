"""Domain-agnostic strict O(N) structural & entropic runaway detector and portrait strip planner.

Catches non-repeating VLM decoding failures that evade exact n-gram loop guards without quadratic
regex backtracking or offset drift on multi-line structured documents:
1. ``delimiter_free_run``: long single-line runs outside balanced tables/math/code/URIs lacking
   sentence punctuation and structural markup.
2. ``english_word_salad_runaway``: single-pass O(N) sliding-window detector for high-unique
   open-class English synonym walks with near-zero grammatical function words, commas, or
   sentence-ending punctuation.
3. ``cjk_synonym_runaway``: whitespace-tolerant punctuation-free CJK runs with high character
   churn and near-zero grammatical particles.
4. ``unclosed_table_runaway``: runaway unclosed ``<table>`` HTML streams detected via repeated
   substantive ``<tr>`` rows or stalled low-entropy megatable streams (never aborting healthy
   large streaming financial tables solely on raw byte size).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

TRUNCATED_FINISH_REASONS = frozenset({"length", "loop_abort"})

_TABLE_TAG_RE = re.compile(r"<(/?)table(?:\s|>|$)", re.IGNORECASE)
_TR_OPEN_RE = re.compile(r"<tr(?:\s|>)", re.IGNORECASE)
_TR_CLOSE_RE = re.compile(r"</tr\s*>", re.IGNORECASE)
_URL_OR_DATA_RE = re.compile(r"(?:https?://\S+|data:[^\s)\"']+)", re.IGNORECASE)
_INLINE_CODE_RE = re.compile(r"`[^`\n]{1,4000}`")
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$[^$\n]{1,4000}\$(?!\$)")
_SENTENCE_PUNCT_RE = re.compile(r"[。！？.!?;；:：]")
_EN_WORD_TOK_RE = re.compile(r"[A-Za-z][A-Za-z'\-]{1,23}")
_ACCENT_LATIN_RE = re.compile(r"[\u00c0-\u024f]")
_CAMEL_CASE_RE = re.compile(r"[a-z][A-Z]")
_CJK_WS_SPAN_RE = re.compile(r"[\u4e00-\u9fff \t\r\n]{260,}")
_STRUCT_MARK_RE = re.compile(r"<(?:td|tr|th|table)\b|\$\$|\\begin\{", re.IGNORECASE)
_TABLE_PLACEHOLDER_RE = re.compile(
    r"^(?:不适用|适用|暂无(?:数据)?|无|空|是|否|n/?a|none|null|nil|[-—–_./,\s0-9%]+)$",
    re.IGNORECASE,
)

_EN_FUNCTION_WORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "and", "for", "is", "are", "was", "were", "be",
        "been", "being", "with", "by", "on", "at", "that", "this", "these", "those", "as",
        "from", "or", "not", "it", "its", "have", "has", "had", "will", "shall", "may",
        "can", "could", "would", "should", "which", "who", "whom", "whose", "where", "when",
        "if", "then", "than", "into", "over", "under", "between", "through", "during", "such",
        # Major European Latin-script closed-class function words (FR/ES/DE/IT/PT/NL) to avoid non-English FPs
        "le", "la", "les", "de", "du", "des", "et", "en", "au", "aux", "par", "pour", "dans",
        "sur", "avec", "une", "un", "qui", "que", "est", "sont", "el", "los", "las", "del",
        "con", "por", "para", "una", "se", "der", "die", "das", "und", "mit", "von", "zu",
        "den", "dem", "ein", "eine", "nicht", "ist", "il", "di", "che", "per", "non", "gli",
        "nel", "della", "da", "em", "os", "dos", "com", "van", "het", "een", "voor", "met",
    }
)
_CJK_PARTICLES = frozenset("的了在是和与及为对将把被等中上下不可有之于其而以或则即")


def _strip_html_tags_linear(text: str) -> str:
    """Strip HTML tags in strict O(N) time with bounded C-level lookahead (zero O(N^2) `<` scans)."""
    if "<" not in text:
        return text
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "<":
            close = text.find(">", i + 1, i + 258)
            if close != -1 and text.find("<", i + 1, close) == -1:
                out.append(" ")
                i = close + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _mask_inline_tags_same_len(text: str) -> str:
    """Replace short ``<...>`` tags with exact-length spaces in strict O(N) time."""
    if "<" not in text:
        return text
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "<":
            close = text.find(">", i + 1, i + 66)
            if close != -1 and text.find("<", i + 1, close) == -1:
                seg = text[i : close + 1]
                out.append("".join("\n" if c == "\n" else " " for c in seg))
                i = close + 1
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _find_balanced_delimited_spans_linear(
    text: str, delim: str, *, skip_spans: Sequence[tuple[int, int]] = ()
) -> list[tuple[int, int]]:
    """Find ONLY properly closed ``delim ... delim`` spans in strict O(N) time.

    Never masks unmatched trailing openers to EOF (preventing an unclosed ``$$`` or ````` from
    blinding runaway detection on the remainder of the page).
    """
    if delim not in text:
        return []
    spans: list[tuple[int, int]] = []
    pos = 0
    dlen = len(delim)
    n = len(text)
    si = 0
    n_skip = len(skip_spans)

    def _next_outside_skip(start_pos: int) -> int:
        nonlocal si
        p = start_pos
        while p < n:
            idx = text.find(delim, p)
            if idx < 0:
                return -1
            while si < n_skip and skip_spans[si][1] <= idx:
                si += 1
            if si < n_skip and skip_spans[si][0] <= idx < skip_spans[si][1]:
                p = skip_spans[si][1]
                continue
            return idx
        return -1

    while pos < n:
        s = _next_outside_skip(pos)
        if s < 0:
            break
        e = _next_outside_skip(s + dlen)
        if e < 0:
            break
        spans.append((s, e + dlen))
        pos = e + dlen
    return spans


def parse_fence_line(line: str) -> tuple[str, int, bool] | None:
    """Parse a CommonMark block fence line into ``(char, run_len, has_info_text)`` or ``None``."""
    leading_spaces = len(line) - len(line.lstrip(" "))
    if leading_spaces > 3:
        return None
    stripped = line[leading_spaces:].rstrip("\r\n \t")
    if len(stripped) < 3:
        return None
    ch = stripped[0]
    if ch not in ("`", "~"):
        return None
    run_len = len(stripped) - len(stripped.lstrip(ch))
    if run_len < 3:
        return None
    after = stripped[run_len:]
    if (ch * 3) in after:
        return None
    return ch, run_len, bool(after.strip())


def _find_balanced_fence_spans_linear(text: str) -> list[tuple[int, int]]:
    """Find balanced CommonMark code fences in strict O(N) time without cross-pairing or unmatched-opener blinding."""
    if "```" not in text and "~~~" not in text:
        return []
    tokens: list[tuple[int, int, str, int, bool]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        end = pos + len(line)
        parsed = parse_fence_line(line)
        if parsed is not None:
            tokens.append((pos, end, parsed[0], parsed[1], parsed[2]))
        pos = end
    if len(tokens) < 2:
        return []
    n_tok = len(tokens)
    max_close_bt = [0] * n_tok
    max_close_tl = [0] * n_tok
    best_bt = best_tl = 0
    for i in range(n_tok - 1, -1, -1):
        max_close_bt[i] = best_bt
        max_close_tl[i] = best_tl
        _, _, ch, run_len, has_info = tokens[i]
        if not has_info:
            if ch == "`" and run_len > best_bt:
                best_bt = run_len
            elif ch == "~" and run_len > best_tl:
                best_tl = run_len
    spans: list[tuple[int, int]] = []
    open_state: tuple[str, int, int] | None = None
    for i, (s, e, ch, run_len, has_info) in enumerate(tokens):
        if open_state is None:
            avail = max_close_bt[i] if ch == "`" else max_close_tl[i]
            if avail >= run_len:
                open_state = (ch, run_len, s)
        else:
            o_ch, o_len, o_start = open_state
            if ch == o_ch and run_len >= o_len and not has_info:
                spans.append((o_start, e))
                open_state = None
    return spans


def _find_balanced_table_spans_linear(
    text: str, *, skip_spans: Sequence[tuple[int, int]] = ()
) -> tuple[list[tuple[int, int]], int | None]:
    """Scan ``<table`` / ``</table>`` outside fenced code in strict O(N) time."""
    if "<" not in text:
        return [], None
    stack: list[int] = []
    closed: list[tuple[int, int]] = []
    si = 0
    n_skip = len(skip_spans)
    for m in _TABLE_TAG_RE.finditer(text):
        pos = m.start()
        while si < n_skip and skip_spans[si][1] <= pos:
            si += 1
        if si < n_skip and skip_spans[si][0] <= pos < skip_spans[si][1]:
            continue
        if m.group(1) != "/":
            stack.append(pos)
        elif stack:
            start = stack.pop()
            if not stack:
                closed.append((start, m.end()))
    unclosed_start = stack[0] if stack else None
    return closed, unclosed_start


def _mask_balanced_structured_spans(
    text: str,
    fenced_spans: list[tuple[int, int]],
    closed_tables: list[tuple[int, int]],
) -> str:
    """Replace balanced structured spans with exact 1:1 length spaces/newlines in strict O(N) time."""
    if not text:
        return ""
    spans: list[tuple[int, int]] = list(fenced_spans)
    spans.extend(closed_tables)
    spans.extend(_find_balanced_delimited_spans_linear(text, "$$", skip_spans=fenced_spans))
    if "http" in text.lower() or "data:" in text.lower():
        spans.extend((m.start(), m.end()) for m in _URL_OR_DATA_RE.finditer(text))
    if "`" in text:
        spans.extend((m.start(), m.end()) for m in _INLINE_CODE_RE.finditer(text))
    if "$" in text:
        for m in _INLINE_MATH_RE.finditer(text):
            body = m.group(0)[1:-1]
            if any(ch in body for ch in ("\\", "^", "_", "=", "{", "}")):
                spans.append((m.start(), m.end()))
    if not spans:
        return text
    spans.sort()
    out: list[str] = []
    cur = 0
    for s, e in spans:
        if e <= cur:
            continue
        s = max(s, cur)
        if s > cur:
            out.append(text[cur:s])
        seg = text[s:e]
        out.append("".join("\n" if ch == "\n" else " " for ch in seg))
        cur = e
    if cur < len(text):
        out.append(text[cur:])
    return "".join(out)


def _detect_unclosed_table_runaway(text: str, unclosed_start: int | None) -> tuple[bool, str, int | None]:
    """Detect genuinely stalled/repeating unclosed ``<table>`` streams without false-aborting big tables."""
    if unclosed_start is None:
        return False, "", None
    tail = text[unclosed_start:]
    low = tail.lower()
    if "<tr" not in low:
        if len(tail) >= 32_000:
            return True, "unclosed_table_bytes_runaway", unclosed_start
        return False, "", None

    tr_count = 0
    substantive_rows = 0
    unique_rows: set[str] = set()
    run = 0
    prev = ""
    run_start_abs = unclosed_start
    pos = 0
    n = len(tail)
    while pos < n:
        mo = _TR_OPEN_RE.search(tail, pos)
        if mo is None:
            break
        tr_count += 1
        mc = _TR_CLOSE_RE.search(tail, mo.end())
        if mc is None:
            if (n - mo.end()) >= 24_000:
                return True, "unclosed_table_bytes_runaway", unclosed_start + mo.start()
            break
        inner = tail[mo.end() : mc.start()]
        pos = mc.end()
        if len(inner) > 4096:
            inner = inner[:4096]
        norm = " ".join(_strip_html_tags_linear(inner).split())
        if (
            len(norm) >= 4
            and not all(_TABLE_PLACEHOLDER_RE.fullmatch(tok) for tok in norm.split())
            and any(ch.isalpha() or "\u4e00" <= ch <= "\u9fff" for ch in norm)
        ):
            substantive_rows += 1
            unique_rows.add(norm)
            if norm == prev:
                run += 1
                if run >= 18:
                    return True, "unclosed_table_row_repeat", run_start_abs
            else:
                prev = norm
                run = 1
                run_start_abs = unclosed_start + mo.start()
        else:
            prev = ""
            run = 0
        if tr_count > 500 and substantive_rows >= 40 and (len(unique_rows) / float(substantive_rows)) < 0.25:
            return True, "unclosed_table_rows_runaway", unclosed_start

    if len(tail) >= 96_000:
        last_close = low.rfind("</tr")
        stalled_no_tr = last_close < 0 or (len(tail) - last_close) >= 16_000
        low_entropy = substantive_rows >= 30 and (len(unique_rows) / float(substantive_rows)) < 0.25
        if stalled_no_tr or low_entropy:
            return True, "unclosed_table_bytes_runaway", unclosed_start
    return False, "", None


def _detect_delimiter_free_run(masked: str) -> tuple[bool, str, int | None]:
    off = 0
    for ln in masked.splitlines(keepends=True):
        s = ln.strip()
        if len(s) >= 1400 and not _STRUCT_MARK_RE.search(s):
            has_spaces = " " in s
            if has_spaces or _CJK_WS_SPAN_RE.search(s):
                nonws = "".join(s.split())
                if len(nonws) >= 1200:
                    punct_cnt = len(_SENTENCE_PUNCT_RE.findall(s))
                    comma_cnt = s.count(",") + s.count("，") + s.count("、")
                    if punct_cnt == 0 and comma_cnt < 15:
                        return True, "delimiter_free_run", off
                    if (punct_cnt / float(len(nonws))) < 0.0015 and comma_cnt < 15:
                        return True, "low_punctuation_monologue_run", off
        off += len(ln)
    return False, "", None


def _detect_english_word_salad(masked: str) -> tuple[bool, str, int | None]:
    """Single-pass O(N) 80-word sliding window for non-repeating English synonym free-association."""
    if len(masked) < 420:
        return False, "", None
    clean = _mask_inline_tags_same_len(masked)
    tokens: list[tuple[str, int, int, bool]] = []
    for m in _EN_WORD_TOK_RE.finditer(clean):
        w = m.group(0)
        is_camel = bool(_CAMEL_CASE_RE.search(w))
        tokens.append((w.lower(), m.start(), m.end(), is_camel))
    win = 80
    if len(tokens) < win:
        return False, "", None

    # Precompute cumulative gap signals between consecutive English words in O(N).
    n_tok = len(tokens)
    p_comma = [0] * n_tok
    p_sent = [0] * n_tok
    p_nl = [0] * n_tok
    p_bullet = [0] * n_tok
    for i in range(1, n_tok):
        gap = clean[tokens[i - 1][2] : tokens[i][1]]
        c_inc = gap.count(",") + gap.count(";")
        # Count sentence-ending punctuation, excluding numbered list prefixes like "12.".
        s_inc = 0
        for gi, ch in enumerate(gap):
            if ch in "!?。！？；：":
                s_inc += 1
            elif ch == "." and not (gi > 0 and gap[gi - 1].isdigit()):
                s_inc += 1
        nl_inc = gap.count("\n")
        b_inc = gap.count("|") + gap.count("•")
        p_comma[i] = p_comma[i - 1] + c_inc
        p_sent[i] = p_sent[i - 1] + s_inc
        p_nl[i] = p_nl[i - 1] + nl_inc
        p_bullet[i] = p_bullet[i - 1] + b_inc

    freq: dict[str, int] = {}
    uniq = 0
    func_cnt = 0
    camel_cnt = 0

    def _add(idx: int) -> None:
        nonlocal uniq, func_cnt, camel_cnt
        lw, _, _, is_cm = tokens[idx]
        c = freq.get(lw, 0)
        if c == 0:
            uniq += 1
        freq[lw] = c + 1
        if lw in _EN_FUNCTION_WORDS:
            func_cnt += 1
        if is_cm:
            camel_cnt += 1

    def _rem(idx: int) -> None:
        nonlocal uniq, func_cnt, camel_cnt
        lw, _, _, is_cm = tokens[idx]
        c = freq[lw] - 1
        if c == 0:
            del freq[lw]
            uniq -= 1
        else:
            freq[lw] = c
        if lw in _EN_FUNCTION_WORDS:
            func_cnt -= 1
        if is_cm:
            camel_cnt -= 1

    for i in range(win):
        _add(i)

    for left in range(0, n_tok - win + 1):
        right = left + win - 1
        if left > 0:
            _rem(left - 1)
            _add(right)
        span_commas = p_comma[right] - p_comma[left]
        span_sent = p_sent[right] - p_sent[left]
        span_nl = p_nl[right] - p_nl[left]
        span_bullets = p_bullet[right] - p_bullet[left]
        if (
            (uniq / float(win)) >= 0.50
            and func_cnt <= 1
            and camel_cnt <= 4
            and span_commas <= 4
            and span_sent <= 1
            and span_nl <= 8
            and span_bullets <= 2
            and len(_ACCENT_LATIN_RE.findall(clean[tokens[left][1] : tokens[right][2]])) < 3
        ):
            return True, "english_word_salad_runaway", tokens[left][1]
    return False, "", None


def _detect_cjk_synonym_runaway(masked: str) -> tuple[bool, str, int | None]:
    """Strict O(N) non-backtracking whitespace-tolerant CJK synonym free-association detector."""
    if len(masked) < 260:
        return False, "", None
    for m in _CJK_WS_SPAN_RE.finditer(masked):
        seg = m.group(0)
        cjk = "".join(seg.split())
        n_c = len(cjk)
        if n_c < 260:
            continue
        nl_cnt = seg.count("\n")
        if (nl_cnt / float(n_c)) >= 0.06:
            continue
        uniq_ratio = len(set(cjk)) / float(n_c)
        particle_ratio = sum(1 for ch in cjk if ch in _CJK_PARTICLES) / float(n_c)
        if uniq_ratio >= 0.42 and particle_ratio <= 0.015:
            first_cjk_rel = len(seg) - len(seg.lstrip(" \t\r\n"))
            return True, "cjk_synonym_runaway", m.start() + first_cjk_rel
    return False, "", None


def detect_semantic_or_structural_runaway(text: str) -> tuple[bool, str, int | None]:
    """Detect non-repeating structural/entropic runaway tails in strict O(N) time.

    Returns ``(is_runaway, reason, cut_offset)`` where ``cut_offset`` is an exact character index
    into ``text`` (never shifted by multi-line masked spans).
    """
    if not text or len(text) < 260:
        return False, "", None
    fenced_spans = _find_balanced_fence_spans_linear(text)
    closed_tables, unclosed_start = _find_balanced_table_spans_linear(text, skip_spans=fenced_spans)
    hit, reason, cut = _detect_unclosed_table_runaway(text, unclosed_start)
    if hit:
        return True, reason, cut
    masked = _mask_balanced_structured_spans(text, fenced_spans, closed_tables)
    for fn in (_detect_delimiter_free_run, _detect_english_word_salad, _detect_cjk_synonym_runaway):
        hit, reason, cut = fn(masked)
        if hit:
            return True, reason, cut
    return False, "", None


def trim_runaway_tail(text: str, *, cut_offset: int | None = None) -> str:
    """Trim runaway tail cleanly back to the last intact structural boundary before ``cut_offset``."""
    if not text:
        return text
    cut = cut_offset
    if cut is None:
        hit, _, detected_cut = detect_semantic_or_structural_runaway(text)
        if not hit or detected_cut is None:
            return text
        cut = detected_cut
    cut = max(0, min(len(text), int(cut)))
    prefix = text[:cut]
    candidates = [0]
    tbl_close = prefix.lower().rfind("</table>")
    if tbl_close >= 0:
        candidates.append(tbl_close + len("</table>"))
    tr_close = prefix.lower().rfind("</tr>")
    if tr_close >= 0 and prefix.lower().rfind("<table") > tbl_close:
        candidates.append(tr_close + len("</tr>"))
    math_close = prefix.rfind("$$")
    if math_close >= 0 and (prefix[: math_close + 2].count("$$") % 2 == 0):
        candidates.append(math_close + 2)
    para_break = prefix.rfind("\n\n")
    if para_break >= 0:
        candidates.append(para_break)
    best = max(candidates)
    trimmed_base = prefix[:best] if best > 0 else prefix
    if trimmed_base.count("$$") % 2 == 1:
        unmatched_dd = trimmed_base.rfind("$$")
        if unmatched_dd >= 0:
            trimmed_base = trimmed_base[:unmatched_dd]
    trimmed = trimmed_base.rstrip()
    return (trimmed + "\n") if trimmed else ""


def build_portrait_recovery_strips(
    img_w: int,
    img_h: int,
    layout_blocks: Sequence[Any] | None = None,
    *,
    target_strips: int = 3,
    pad_px: int = 16,
) -> list[tuple[int, int, int, int]]:
    """Plan 2-3 horizontal recovery strips for portrait pages, cutting only in inter-block gaps.

    Clamps overlap padding strictly inside each gap so adjacent tables/blocks are never sliced.
    Returns ``[]`` for landscape or tiny pages where horizontal slicing would cut across columns.
    """
    n_strips = max(2, min(4, int(target_strips)))
    if img_w < 64 or img_h < 256 or img_h <= img_w:
        return []
    intervals: list[tuple[float, float]] = []
    for blk in layout_blocks or ():
        aabb_fn = getattr(blk, "aabb", None)
        if not callable(aabb_fn):
            continue
        _, y1, _, y2 = aabb_fn(img_w, img_h)
        y1_c, y2_c = max(0.0, float(y1)), min(float(img_h), float(y2))
        if y2_c > y1_c:
            intervals.append((y1_c, y2_c))
    if not intervals:
        step = img_h / float(n_strips)
        return [
            (0, max(0, int(round(i * step)) - (pad_px if i > 0 else 0)),
             img_w, min(img_h, int(round((i + 1) * step)) + (pad_px if i + 1 < n_strips else 0)))
            for i in range(n_strips)
        ]

    intervals.sort()
    merged: list[tuple[float, float]] = []
    for y1, y2 in intervals:
        if merged and y1 <= merged[-1][1] + 4.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], y2))
        else:
            merged.append((y1, y2))

    # Store (midpoint, prev_block_bottom, next_block_top) for exact gap-clamped padding.
    gaps: list[tuple[float, float, float]] = [
        (0.5 * (merged[i][1] + merged[i + 1][0]), merged[i][1], merged[i + 1][0])
        for i in range(len(merged) - 1)
        if merged[i + 1][0] - merged[i][1] >= 4.0
    ]
    min_strip_h = 48
    chosen: list[tuple[int, float, float]] = []
    for idx in range(1, n_strips):
        target_y = img_h * (idx / float(n_strips))
        lo, hi = img_h * ((idx - 0.45) / float(n_strips)), img_h * ((idx + 0.45) / float(n_strips))
        valid = [
            g
            for g in gaps
            if lo <= g[0] <= hi
            and g[0] >= min_strip_h
            and (img_h - g[0]) >= min_strip_h
            and all(abs(g[0] - c[0]) >= max(float(min_strip_h), img_h * 0.12) for c in chosen)
        ]
        if valid:
            best = min(valid, key=lambda g: abs(g[0] - target_y))
            chosen.append((int(round(best[0])), best[1], best[2]))
    chosen.sort(key=lambda item: item[0])
    if not chosen:
        return []

    strips: list[tuple[int, int, int, int]] = []
    prev_y = 0
    prev_lo_clamp = 0
    for cut_y, block_above_bot, block_below_top in chosen:
        half_gap = max(0, int((block_below_top - block_above_bot) // 2))
        eff_pad = min(pad_px, half_gap)
        sy1 = max(prev_lo_clamp, prev_y - eff_pad) if strips else 0
        sy2 = min(int(math.floor(block_below_top)), cut_y + eff_pad)
        if sy2 - sy1 >= min_strip_h:
            strips.append((0, sy1, img_w, sy2))
            prev_y = cut_y
            prev_lo_clamp = max(0, int(math.ceil(block_above_bot)))
    final_sy1 = max(prev_lo_clamp, prev_y - min(pad_px, max(0, prev_y - prev_lo_clamp)))
    if img_h - final_sy1 >= min_strip_h:
        strips.append((0, final_sy1, img_w, img_h))
    return strips
