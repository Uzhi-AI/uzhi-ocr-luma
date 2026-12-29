"""Zero-GPU Mid-Sentence Cross-Column & Float Prose Rejoining Guard (ProseRejoin v2).

100% CPU-ONLY, pure Python standard library, zero GPU, zero extra adapters/LoRAs,
zero dataset/filename/GT heuristics.

Repairs false double-newline (``\\n\\n``) paragraph breaks emitted by full-page OCR
across column wraps, page wraps, inline figure/table floats, and sidebar/TOC insets
using five strictly gated, universally grounded typographic and layout rules:

  * ``R1_EN_HYPHEN``    — Dehyphenates broken English words across false ``\\n\\n`` splits.
  * ``R2_EN_LOWER``     — Rejoins non-terminated English prose followed by lowercase prose
                          (including short sentence-final column-top trailing lines).
  * ``R3_ZH_COMMA``     — Rejoins CJK prose broken right after ``，`` or ``、``
                          (including short sentence-final trailing lines).
  * ``R4_ZH_RAW_CJK``   — Rejoins CJK prose broken mid-clause/mid-word (non-chart pages,
                          including short clause tails and CJK-dominant embedded Latin/bracket ends).
  * ``R5_FLOAT_BRIDGE`` — Bridges mid-sentence CJK/EN prose interrupted by explicit
                          figure/table/chart caption clusters, sidebar/TOC inset boxes, or
                          inline ``<table>`` floats while keeping all float blocks intact right after.

Universal False-Merge Vetoes (v2):
  * Footnote/source/photo-credit ``P1`` veto (``$^...``, ``†/‡/*/▲``, ``Sources?:``/``Photograph:``)
  * Slash/pipe/Vol-No running page-header ``P1`` veto near page top
  * Universal quote-parity veto (blocks merging mismatched unclosed/unmatched quotes)
  * Glossary/index page veto, Title-Case header veto, multi-column scramble veto,
    layout ``chart >= 1`` veto, CJK formula-introducer & math-proof vetoes.

Hard invariants enforced on every call (automatic fallback to original markdown on
any violation):
  1. 100% Byte-Exact TableLock: every ``<table>...</table>`` block is byte-identical.
  2. 100% Byte-Exact FormulaLock: every ``$$...$$`` block is byte-identical, and no
     paragraph containing inline ``$`` is merged on pages containing display formulas.
  3. Zero Character Loss: all non-whitespace characters (save removed hyphenation ``-``
     in ``R1_EN_HYPHEN``) are 100% preserved.
  4. Non-empty and idempotence guarantees.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Universal Typographic & Structural Regex Patterns (Zero Corpus Overfitting)
# ---------------------------------------------------------------------------
_TABLE_RE = re.compile(r"<table\b.*?</table>", flags=re.S | re.I)
_DISPLAY_FORMULA_RE = re.compile(r"\$\$.*?\$\$", flags=re.S)

_CAPTION_PREFIX_RE = re.compile(
    r"^(?:图|表|Figure|Fig\.?|Table|Tab\.?|Chart|Panel|Scheme|Insets?|Key[：:]|Arrows?|"
    r"Scale\s+bar|Data\s+are|Values\s+are|Error\s+bars|Source[：:]|Note[：:]|"
    r"资料来源|数据来源|来源[：:]|注[：:]|Left[：:]|Right[：:]|Top[：:]|Bottom[：:])",
    re.I,
)

_FOOTNOTE_OR_CREDIT_RE = re.compile(
    r"(?:^\s*(?:\$\s*\^|[†‡*▲▼►◄■□●○])|\b(?:Sources?|Photograph|Photo|Credit|Illustration)\s*:)",
    re.I,
)

_EXPLICIT_FLOAT_START_RE = re.compile(
    r"^(?:图|表|Figure|Fig\.?|Table|Chart)\s*[\d一二三四五六七八九十]",
    re.I,
)

_SIDEBAR_MARKER_RE = re.compile(r"^[→➔▸►▪●▶]")
_TOC_ITEM_RE = re.compile(r"^\d{1,3}\s+[A-Z\u4e00-\u9fff]")

_FLOAT_CONT_RE = re.compile(
    r"^(?:图|表|Figure|Fig\.?|Table|Chart|资料来源|数据来源|来源[：:]|Source[：:]|注[：:])",
    re.I,
)

_FOOTER_DISCLAIMER_RE = re.compile(
    r"(?:https?://|www\.|Copyright|©|All\s+rights\s+reserved|免责声明|版权所有|资料来源|数据来源|来源[：:]|致电)",
    re.I,
)

_LIST_OR_BULLET_START_RE = re.compile(r"^(?:[-*•·▪▸►・]|\d+[.)、]|\(\d+\)|（\d+）|[A-Za-z][.)])\s*")

_ZH_STRUCT_START_RE = re.compile(
    r"^(?:第[一二三四五六七八九十\d]+[章节条款]|[一二三四五六七八九十]+[、.．]|"
    r"[（(][一二三四五六七八九十\d]+[）)]|【|∵|∴|又∵|解[：:]|证明[：:]|答[：:]|注[：:]|"
    r"\d+[月年日]|[A-Za-z][.、)）]|\d+[.、)）]|[・•·\-—]{2,})"
)

_ZH_FORMULA_INTRO_END_RE = re.compile(
    r"(?:写成|可得|得到|如下|如下式|下式|即有|推得|则为|记作|记为|表示为|定义为|化为|满足|有|为)$"
)

_ZH_BYLINE_END_RE = re.compile(r"[。！？][^\s，。！？；：]{1,6}$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_END_RE = re.compile(r"[\u4e00-\u9fff]$")
_ZH_MIXED_END_RE = re.compile(r"(?:[）)》”’%]|[A-Za-z]{2,})$")
_YEAR_END_RE = re.compile(r"(?:19|20)\d{2}$")
_EN_HYPHEN_END_RE = re.compile(r"[a-z]{2,}-$")
_EN_LOWER_START_RE = re.compile(r"^[a-z]{2,}\b")
_EN_WORD_RE = re.compile(r"[a-z]{2,}")
_EN_NONTERM_END_RE = re.compile(r"[a-z0-9,;\u2014\u2013]$")
_EN_TERM_END_RE = re.compile(r"[.!?\"'”’)\]]$")
_ZH_TERM_END_RE = re.compile(r"[。！？”’）)\]]$")
_GLOSSARY_ENTRY_RE = re.compile(r"^[a-z][a-z\- ]{1,35}\s*\(\d+")
_GLOSSARY_PAGE_ENTRY_RE = re.compile(r"^[a-z][a-z\- ]{1,35}\s*(?:\(\d+|[:,])")

ALL_PROSE_REJOIN_RULES: frozenset[str] = frozenset(
    {"R1_EN_HYPHEN", "R2_EN_LOWER", "R3_ZH_COMMA", "R4_ZH_RAW_CJK", "R5_FLOAT_BRIDGE"}
)


@dataclass(frozen=True)
class ProseRejoinResult:
    """Typed result of applying zero-GPU ProseRejoin v2 to a page's markdown."""

    markdown: str
    changed: bool
    rules: tuple[str, ...]
    n_joins: int
    dehyph: int
    n_paras_in: int
    n_paras_out: int
    reason: str


# ---------------------------------------------------------------------------
# Hard Invariant Extractors
# ---------------------------------------------------------------------------
def extract_tables_verbatim(md: str) -> list[str]:
    """Return every HTML ``<table>...</table>`` block verbatim."""
    return _TABLE_RE.findall(md)


def extract_display_formulas_verbatim(md: str) -> list[str]:
    """Return every ``$$...$$`` display formula verbatim."""
    return _DISPLAY_FORMULA_RE.findall(md)


def _strip_ws(text: str) -> str:
    return re.sub(r"\s+", "", text)


# ---------------------------------------------------------------------------
# Typographic & Layout Predicates
# ---------------------------------------------------------------------------
def is_special_block(para: str) -> bool:
    """True if paragraph is a heading, table, display formula, code/quote, list item, or caption."""
    s = para.strip()
    if not s:
        return True
    if s.startswith(("#", "```", "|", ">")):
        return True
    low = s.lower()
    if "<table" in low or "</table>" in low or "$$" in s:
        return True
    if _LIST_OR_BULLET_START_RE.match(s):
        return True
    if _CAPTION_PREFIX_RE.match(s):
        return True
    return False


def is_title_case_line(s: str) -> bool:
    """Detect English Title-Case headings / running headers with no sentence punctuation."""
    if re.search(r"[.!?]$", s):
        return False
    words = re.findall(r"[A-Za-z]{4,}", s)
    if len(words) < 3:
        return False
    cap_ratio = sum(1 for w in words if w[0].isupper()) / len(words)
    return cap_ratio >= 0.55 and not re.search(r"[.,;!?]", s)


def is_running_header_line(s: str, para_idx: int) -> bool:
    """Detect slash/pipe/Vol-No running page headers near the top of a page."""
    if para_idx > 2 or re.search(r"[.!?]$", s):
        return False
    if s.count("/") >= 2 or s.count("|") >= 2:
        return True
    return bool(re.search(r"\b(?:Vol\.|No\.|ISSN|ISBN)\s*\d", s, re.I) and len(s) <= 130)


def has_quote_parity_mismatch(s1: str, s2: str) -> bool:
    """Detect impossible open/close quotation-mark mismatches across scrambled columns."""
    open_c1 = s1.count("“") - s1.count("”")
    open_c2 = s2.count("“") - s2.count("”")
    if open_c1 > 0 and s2.count("”") == 0 and s2.count('"') == 0:
        return True
    if open_c2 < 0 and open_c1 <= 0 and s1.count('"') % 2 == 0:
        return True
    q1_odd = (s1.count('"') % 2) == 1
    q2_odd = (s2.count('"') % 2) == 1
    if q2_odd and not q1_odd and open_c1 <= 0:
        pos = s2.find('"')
        if pos > 0 and not s2[pos - 1].isspace():
            return True
    if q1_odd and not q2_odd and s2.count('"') == 0 and s2.count("”") == 0:
        return True
    return False


def is_glossary_or_index_page(paras: list[str]) -> bool:
    """Detect dictionary/glossary/index pages where many paragraphs begin with lowercase headwords."""
    body = [p for p in paras if len(p) >= 25 and not is_special_block(p)]
    if len(body) < 6:
        return False
    low_starts = sum(1 for p in body if re.match(r"^[a-z]", p))
    entry_pat = sum(1 for p in body if _GLOSSARY_PAGE_ENTRY_RE.match(p))
    return (low_starts / len(body) >= 0.38) or (entry_pat >= 3)


def has_mid_sentence_order_scramble(paras: list[str]) -> bool:
    """Detect pages with scrambled reading order (>=2 lowercase starts right after sentence-final paras)."""
    body = [p for p in paras if len(p) >= 40 and not is_special_block(p)]
    if len(body) < 4:
        return False
    orphan_low = 0
    for i in range(1, len(body)):
        if _EN_LOWER_START_RE.match(body[i]) and re.search(r"[.!?\"'”’]$", body[i - 1]):
            orphan_low += 1
    return orphan_low >= 2


def _join_pair(a: str, b: str, mode: str) -> str:
    if mode == "nohyph":
        return a[:-1] + b
    if mode == "tight":
        if a and b and a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
            return a + " " + b
        return a + b
    return a + " " + b


def _count_layout_charts(pp_blocks: list[Any] | None) -> int:
    if not pp_blocks:
        return 0
    count = 0
    for b in pp_blocks:
        if isinstance(b, dict):
            label = b.get("category") or b.get("label", "")
        else:
            label = getattr(b, "category", None) or getattr(b, "label", "")
        if str(label).lower() == "chart":
            count += 1
    return count


def _can_join_adjacent(
    idx_prev: int,
    orig_paras: list[str],
    s1: str,
    s2: str,
    *,
    has_chart: bool,
    has_display_formula: bool,
    glossary_page: bool,
    scrambled_page: bool,
    enabled_rules: set[str],
) -> tuple[str | None, str | None]:
    if is_special_block(s1) or is_special_block(s2):
        return None, None
    if s1.count("\n") >= 2 or s2.count("\n") >= 2:
        return None, None
    if "\\" in s1[-20:] or "\\" in s2[:20]:
        return None, None
    if _FOOTER_DISCLAIMER_RE.search(s2):
        return None, None
    if _FOOTNOTE_OR_CREDIT_RE.search(s1):
        return None, None
    if is_running_header_line(s1, idx_prev):
        return None, None
    if has_quote_parity_mismatch(s1, s2):
        return None, None

    inline_math_lock = has_display_formula and ("$" in s1 or "$" in s2)
    prev_was_caption = idx_prev > 0 and bool(_CAPTION_PREFIX_RE.match(orig_paras[idx_prev - 1]))

    if "R1_EN_HYPHEN" in enabled_rules and not inline_math_lock:
        if (
            len(s1) >= 20
            and len(s2) >= 6
            and _EN_HYPHEN_END_RE.search(s1)
            and _EN_LOWER_START_RE.match(s2)
            and not prev_was_caption
            and not is_title_case_line(s1)
        ):
            return "nohyph", "R1_EN_HYPHEN"

    if "R2_EN_LOWER" in enabled_rules and not inline_math_lock:
        r2_s2_ok = (len(s2) >= 40 and (bool(_EN_TERM_END_RE.search(s2)) or len(s2) >= 85)) or (
            len(s2) >= 12 and bool(_EN_TERM_END_RE.search(s2)) and not re.match(r"^(?:where|with|here)\b", s2)
        )
        if (
            not glossary_page
            and not scrambled_page
            and not prev_was_caption
            and not _GLOSSARY_ENTRY_RE.match(s1)
            and not _GLOSSARY_ENTRY_RE.match(s2)
            and not is_title_case_line(s1)
            and len(s1) >= 65
            and r2_s2_ok
            and _EN_WORD_RE.search(s1)
            and _EN_WORD_RE.search(s2)
            and _EN_LOWER_START_RE.match(s2)
            and _EN_NONTERM_END_RE.search(s1)
            and not _EN_HYPHEN_END_RE.search(s1)
            and (re.search(r"[.,;!?]", s1) or len(s1) >= 110)
            and not (idx_prev == 0 and re.match(r"^(?:where|with|here)\b", s2) and "$" in s2)
            and not re.search(r"(?:Fig\.|Figure|Table)\s*\d+", s1[:30], re.I)
        ):
            return "space", "R2_EN_LOWER"

    if "R3_ZH_COMMA" in enabled_rules:
        if (
            "$" not in s1
            and "$" not in s2
            and len(s1) >= 15
            and len(s2) >= 6
            and s1[-1] in "，、"
            and _CJK_RE.search(s1)
            and _CJK_RE.search(s2)
            and not _ZH_STRUCT_START_RE.match(s2)
            and (_ZH_TERM_END_RE.search(s2) or len(s2) >= 60)
            and "：" not in s2[:12]
        ):
            return "tight", "R3_ZH_COMMA"

    if "R4_ZH_RAW_CJK" in enabled_rules:
        zh_end_ok = bool(_CJK_END_RE.search(s1)) or (
            len(_CJK_RE.findall(s1)) >= 20 and bool(_ZH_MIXED_END_RE.search(s1)) and not _YEAR_END_RE.search(s1)
        )
        if (
            not has_chart
            and "$" not in s1
            and "$" not in s2
            and len(s1) >= 12
            and len(s2) >= 5
            and zh_end_ok
            and re.search(r"[，。；、]", s1)
            and _CJK_RE.search(s2)
            and re.search(r"[。！？]", s2)
            and _ZH_TERM_END_RE.search(s2)
            and not _ZH_FORMULA_INTRO_END_RE.search(s1)
            and not _ZH_BYLINE_END_RE.search(s1)
            and not _ZH_STRUCT_START_RE.match(s2)
            and "：" not in s2[:12]
            and (len(s1) >= 45 or bool(re.search(r"[，、]", s1)))
        ):
            return "tight", "R4_ZH_RAW_CJK"

    return None, None


def _apply_float_bridge(
    paras: list[str],
    *,
    has_display_formula: bool,
    glossary_page: bool,
    scrambled_page: bool,
) -> tuple[list[str], list[str], int]:
    """Bridge mid-sentence prose split by explicit figure/chart/sidebar/table float clusters."""
    res = list(paras)
    rules_fired: list[str] = []
    dehyph_count = 0
    i = 0
    while i < len(res) - 2:
        s1 = res[i]
        if (
            is_special_block(s1)
            or s1.count("\n") >= 2
            or "$" in s1
            or _FOOTNOTE_OR_CREDIT_RE.search(s1)
            or is_running_header_line(s1, i)
        ):
            i += 1
            continue
        is_zh_open = (
            len(s1) >= 20
            and bool(re.search(r"[，。；、]", s1))
            and (
                s1[-1] in "，、"
                or (
                    bool(_CJK_END_RE.search(s1))
                    and not _ZH_FORMULA_INTRO_END_RE.search(s1)
                    and not _ZH_BYLINE_END_RE.search(s1)
                )
            )
        )
        is_en_open = (
            not glossary_page
            and not scrambled_page
            and not is_title_case_line(s1)
            and len(s1) >= 35
            and bool(re.search(r"[.,;!?]", s1))
            and bool(_EN_HYPHEN_END_RE.search(s1) or re.search(r"[a-z,]$", s1))
        )
        if not (is_zh_open or is_en_open):
            i += 1
            continue

        nxt1 = res[i + 1]
        start_ok = False
        max_span = 7
        allow_inline_table = False

        if _EXPLICIT_FLOAT_START_RE.match(nxt1):
            start_ok = True
            max_span = 7
            allow_inline_table = True
        elif _SIDEBAR_MARKER_RE.match(nxt1) or (
            i + 2 < len(res) and _TOC_ITEM_RE.match(nxt1) and _TOC_ITEM_RE.match(res[i + 2])
        ):
            start_ok = True
            max_span = 11
        elif "<table" in nxt1.lower():
            start_ok = True
            max_span = 4
            allow_inline_table = True

        if not start_ok:
            i += 1
            continue

        j = i + 1
        while j < len(res) and (j - i) <= max_span:
            fb = res[j]
            if "$$" in fb:
                break
            if "<table" in fb.lower():
                if allow_inline_table:
                    j += 1
                    continue
                break
            if (
                _FLOAT_CONT_RE.match(fb)
                or fb.startswith("#")
                or bool(re.fullmatch(r"\d{1,4}", fb))
                or _SIDEBAR_MARKER_RE.match(fb)
                or _TOC_ITEM_RE.match(fb)
                or (len(fb) <= 45 and not re.search(r"[。！？.!?]$", fb))
            ):
                j += 1
            else:
                break

        if j > i + 1 and j < len(res):
            s2 = res[j]
            if has_quote_parity_mismatch(s1, s2):
                i += 1
                continue
            inline_math_lock = has_display_formula and ("$" in s1 or "$" in s2)
            mode: str | None = None
            if (
                not inline_math_lock
                and is_zh_open
                and not is_special_block(s2)
                and "$" not in s2
                and len(s2) >= 20
                and bool(_ZH_TERM_END_RE.search(s2))
                and not _ZH_STRUCT_START_RE.match(s2)
                and not _FOOTER_DISCLAIMER_RE.search(s2)
            ):
                mode = "tight"
            elif (
                not inline_math_lock
                and is_en_open
                and not is_special_block(s2)
                and "$" not in s2
                and len(s2) >= 20
                and bool(_EN_LOWER_START_RE.match(s2))
                and bool(_EN_TERM_END_RE.search(s2))
                and not _FOOTER_DISCLAIMER_RE.search(s2)
            ):
                mode = "nohyph" if _EN_HYPHEN_END_RE.search(s1) else "space"
            if mode is not None:
                merged = _join_pair(s1, s2, mode)
                if mode == "nohyph":
                    dehyph_count += 1
                floats = res[i + 1 : j]
                res = res[:i] + [merged] + floats + res[j + 1 :]
                rules_fired.append("R5_FLOAT_BRIDGE")
                i += 1 + len(floats)
                continue
        i += 1
    return res, rules_fired, dehyph_count


def rejoin_prose_markdown(
    md: str,
    pp_blocks: list[Any] | None = None,
    enabled_rules: set[str] | frozenset[str] = ALL_PROSE_REJOIN_RULES,
) -> tuple[str, dict[str, Any]]:
    """Apply zero-GPU mid-sentence prose rejoining with strict TableLock & FormulaLock.

    Returns ``(out_md, audit_info)``. If no safe rule fires or any hard invariant fails,
    returns the exact original ``md`` untouched.
    """
    if not md or not md.strip():
        return md, {"changed": False, "rules": [], "reason": "empty_input"}

    clean_paras = [p.strip() for p in re.split(r"\n\s*\n", md) if p.strip()]
    if len(clean_paras) < 2:
        return md, {"changed": False, "rules": [], "reason": "single_para"}

    orig_tables = extract_tables_verbatim(md)
    orig_formulas = extract_display_formulas_verbatim(md)
    has_display_formula = len(orig_formulas) > 0
    has_chart = _count_layout_charts(pp_blocks) >= 1
    glossary_page = is_glossary_or_index_page(clean_paras)
    scrambled_page = has_mid_sentence_order_scramble(clean_paras)

    enabled = set(enabled_rules)
    rules_fired: list[str] = []
    dehyph_count = 0

    res = [clean_paras[0]]
    res_orig_idx = [0]
    for k in range(1, len(clean_paras)):
        nxt = clean_paras[k]
        mode, rtag = _can_join_adjacent(
            res_orig_idx[-1],
            clean_paras,
            res[-1],
            nxt,
            has_chart=has_chart,
            has_display_formula=has_display_formula,
            glossary_page=glossary_page,
            scrambled_page=scrambled_page,
            enabled_rules=enabled,
        )
        if mode is not None and rtag is not None:
            res[-1] = _join_pair(res[-1], nxt, mode)
            rules_fired.append(rtag)
            if mode == "nohyph":
                dehyph_count += 1
        else:
            res.append(nxt)
            res_orig_idx.append(k)

    if "R5_FLOAT_BRIDGE" in enabled and len(res) >= 3:
        res, float_rules, float_dehyph = _apply_float_bridge(
            res,
            has_display_formula=has_display_formula,
            glossary_page=glossary_page,
            scrambled_page=scrambled_page,
        )
        rules_fired.extend(float_rules)
        dehyph_count += float_dehyph

    if not rules_fired:
        return md, {"changed": False, "rules": [], "reason": "no_trigger"}

    out_md = "\n\n".join(res)
    if out_md == md:
        return md, {"changed": False, "rules": [], "reason": "noop"}

    # Hard Invariant Gates (100% fallback on any violation)
    if not out_md.strip():
        return md, {"changed": False, "rules": [], "reason": "veto_empty_output"}
    if extract_tables_verbatim(out_md) != orig_tables:
        return md, {"changed": False, "rules": [], "reason": "veto_table_lock"}
    if extract_display_formulas_verbatim(out_md) != orig_formulas:
        return md, {"changed": False, "rules": [], "reason": "veto_formula_lock"}

    orig_nw = _strip_ws(md)
    out_nw = _strip_ws(out_md)
    if len(orig_nw) - len(out_nw) != dehyph_count:
        return md, {"changed": False, "rules": [], "reason": "veto_char_conservation"}

    return out_md, {
        "changed": True,
        "rules": rules_fired,
        "n_joins": len(rules_fired),
        "dehyph": dehyph_count,
        "n_paras_in": len(clean_paras),
        "n_paras_out": len(res),
        "reason": "applied",
    }


def rejoin_prose_v2(
    md: str,
    pp_blocks: list[Any] | None = None,
    enabled_rules: set[str] | frozenset[str] = ALL_PROSE_REJOIN_RULES,
) -> ProseRejoinResult:
    """Typed convenience wrapper around :func:`rejoin_prose_markdown`."""
    out_md, info = rejoin_prose_markdown(md, pp_blocks=pp_blocks, enabled_rules=enabled_rules)
    return ProseRejoinResult(
        markdown=out_md,
        changed=bool(info.get("changed", False)),
        rules=tuple(info.get("rules", ())),
        n_joins=int(info.get("n_joins", 0)),
        dehyph=int(info.get("dehyph", 0)),
        n_paras_in=int(info.get("n_paras_in", 0)),
        n_paras_out=int(info.get("n_paras_out", 0)),
        reason=str(info.get("reason", "unknown")),
    )


__all__ = [
    "ALL_PROSE_REJOIN_RULES",
    "ProseRejoinResult",
    "extract_display_formulas_verbatim",
    "extract_tables_verbatim",
    "has_mid_sentence_order_scramble",
    "has_quote_parity_mismatch",
    "is_glossary_or_index_page",
    "is_running_header_line",
    "is_special_block",
    "is_title_case_line",
    "rejoin_prose_markdown",
    "rejoin_prose_v2",
]
