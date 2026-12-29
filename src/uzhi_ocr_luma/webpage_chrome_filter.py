"""General structural denoiser for webpage / portal chrome boilerplate.

Removes top/bottom peripheral navigation menus, breadcrumb trails, isolated UI utility /
copyright / filing footers, and sidebar link lists using strictly general structural and
geometric multi-signal criteria — ZERO site-specific URLs, brand names, or document titles.

Strictly opt-in (``UZHI_OCR_LUMA_ENABLE_CHROME_DENOISE=false`` by default) and enforces
byte-exact ``TableLock + FormulaLock`` plus accounting/financial statement protection so
academic PDFs, financial tables, formulas, and body prose have zero unintended deletion.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_MAX_CHROME_BLOCK_CHARS = 1200
_MAX_PERIPHERAL_EDGE_BLOCKS = 7

# Strictly linear O(N) patterns (zero nested quantifiers, zero ReDoS).
_FINANCIAL_RE = re.compile(
    r"(?:\d+\.\d+|(?<![A-Za-z0-9,])\d{1,3}(?:,\d{3})+|\d\s*%"
    r"|\d\s*(?:元|万元|亿元|美元|港元|股|万股|亿股|RMB|USD|CNY|HKD|EUR)"
    r"|[¥$€£]\s*\d)"
)
_INLINE_MATH_CMD_RE = re.compile(r"\\(?:frac|sum|int|sqrt|alpha|beta|gamma|left|right|begin)\b")
_MD_PIPE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_MD_LINK_LINE_RE = re.compile(r"^\s*(?:[-*•·▪▸►]\s*)?\[[^\[\]\n]{1,60}\]\([^\(\)\n]{1,240}\)\s*$")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•·▪▸►→>»›]|\[[xX ]?\])\s*")
_NUMBERED_ITEM_RE = re.compile(
    r"^\s*(?:[-*•·▪▸►]\s*)?"
    r"(?:\d{1,3}[.)、]|[(（]\d{1,3}[)）]|[一二三四五六七八九十百千]+[、.）)]|[(（][一二三四五六七八九十百千]+[)）]"
    r"|第[一二三四五六七八九十百千\d]+[条章节项])\s*"
)
_KV_LINE_RE = re.compile(r"^\s*[^：:\n|｜/／>»›]{1,14}[：:]\s*\S+")
_SENTENCE_END_RE = re.compile(r"[。！？]|[.!?](?:\s|$)")
_BREADCRUMB_LOC_PREFIX_RE = re.compile(
    r"^(?:当前位置|您的位置|所在位置|位置|you\s+are\s+here|location|path)\s*[：:]\s*",
    re.IGNORECASE,
)
_BREADCRUMB_SPLIT_RE = re.compile(r"\s*(?:>>|[>»›→])\s*")
_BREADCRUMB_NAV_CUE_RE = re.compile(
    r"(?:首页|主页|信息披露|公告中心|新闻中心|资讯中心|投资者关系|投资者服务|网站地图|"
    r"\b(?:home|news|disclosures?|announcements?|investors?|filings?|portal)\b)",
    re.IGNORECASE,
)
_MATH_COMPARE_RE = re.compile(r"(?:\d|[a-zA-Z])\s*[<>]\s*(?:\d|[a-zA-Z])")
_EMAIL_OR_AUTHOR_HINT_RE = re.compile(r"@|^(?:keywords|关键词|摘要|abstract)\s*[：:]", re.IGNORECASE)
_COPYRIGHT_MARKER_RE = re.compile(r"(?:©|\bcopyright\b|\ball\s+rights\s+reserved\b|版权所有)", re.IGNORECASE)
_ICP_FILING_RE = re.compile(
    r"(?:[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼])?"
    r"(?:ICP|公网安)[备证号]\s*[\dA-Za-z-]{4,24}",
    re.IGNORECASE,
)
_UI_ACTION_TOKEN_RE = re.compile(
    r"(?:打印本页|打印|分享到|分享|收藏本页|收藏|关闭窗口|返回顶部|回到顶部|字号|大\s*中\s*小|"
    r"登录|注册|搜索|网站地图|隐私政策|免责声明|联系我们|关于我们|帮助中心|上一篇|下一篇|"
    r"简体中文|繁体中文|繁体|"
    r"\b(?:print|share|bookmark|close\s+window|back\s+to\s+top|sign\s+in|log\s*in|register|"
    r"search|sitemap|privacy\s+policy|terms\s+of\s+use|disclaimer|contact\s+us|about\s+us|"
    r"help\s+center|font\s+size)\b)",
    re.IGNORECASE,
)
_NAV_CUE_RE = re.compile(
    r"(?:首页|主页|登录|注册|搜索|公告|资讯|新闻|动态|披露|服务|关于我们|联系我们|帮助中心|"
    r"网站地图|隐私政策|免责声明|投资者|中文|繁体|"
    r"\b(?:home|news|about|contact|help|login|sign\s*in|register|search|policy|privacy|"
    r"disclaimer|sitemap|disclosures?|investors?|english|products?|solutions?|support)\b)",
    re.IGNORECASE,
)
_SIDEBAR_NAV_CUE_RE = re.compile(
    r"(?:首页|主页|公告|资讯|新闻|动态|披露|报告|投资者|互动|问答|导航|栏目|频道|关于我们|"
    r"联系我们|帮助中心|网站地图|登录|注册|"
    r"\b(?:home|news|filings?|reports?|releases?|disclosures?|investors?|governance|faq|"
    r"about|contact|help|menu)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _BlockEntry:
    index: int
    text: str
    zone: str
    has_bbox: bool


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_tables_linear(text: str) -> list[str]:
    """Extract balanced ``<table>...</table>`` spans in strict monotonic two-cursor O(N) time."""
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
    return [text[s:e] for s, e in spans]


def _extract_display_formulas_linear(text: str) -> list[str]:
    """Extract ``$$...$$`` display formulas outside fenced code blocks in O(N) time."""
    if "$$" not in text:
        return []
    out, i, n, in_fence, open_start = [], 0, len(text), False, -1
    while i < n:
        if (i == 0 or text[i - 1] == "\n") and (text.startswith("```", i) or text.startswith("~~~", i)):
            in_fence = not in_fence
            nl = text.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if not in_fence and text.startswith("$$", i) and (i == 0 or text[i - 1] != "\\"):
            if open_start < 0:
                open_start = i
            else:
                out.append(text[open_start : i + 2])
                open_start = -1
            i += 2
            continue
        i += 1
    return out


def _split_markdown_blocks_linear(markdown_text: str) -> list[str]:
    """Split Markdown into atomic blocks in strict O(N), never splitting tables, math, or code fences."""
    if not markdown_text or not markdown_text.strip():
        return []
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = in_math = False
    table_depth = 0
    for line in markdown_text.splitlines():
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            in_fence = not in_fence
            cur.append(line)
            continue
        if not in_fence:
            low = s.lower()
            if "<table" in low:
                idx = 0
                while (hit := low.find("<table", idx)) >= 0:
                    nxt = hit + 6
                    if nxt == len(low) or low[nxt] in " \t\r\n>/":
                        table_depth += 1
                    idx = nxt
            if "</table>" in low and table_depth > 0:
                table_depth = max(0, table_depth - low.count("</table>"))
            if table_depth == 0 and "$$" in s:
                n_dd = sum(1 for k in range(len(s) - 1) if s[k : k + 2] == "$$" and (k == 0 or s[k - 1] != "\\"))
                if n_dd % 2 == 1:
                    in_math = not in_math
        if not s and not in_fence and not in_math and table_depth == 0:
            if cur:
                blk = "\n".join(cur).strip()
                if blk:
                    blocks.append(blk)
                cur = []
            continue
        cur.append(line)
    if cur and (blk := "\n".join(cur).strip()):
        blocks.append(blk)
    return blocks


def _has_financial_or_protected_content(block: str) -> bool:
    """Protect tables, formulas, code fences, accounting numbers, and substantive prose."""
    low = block.lower()
    if any(tok in low for tok in ("<table", "</table>", "<tr", "<td", "<th")):
        return True
    if "$$" in block or "```" in block or "~~~" in block or _INLINE_MATH_CMD_RE.search(block):
        return True
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) >= 2 and any(_MD_PIPE_SEP_RE.match(ln) for ln in lines[:4]):
        return True
    if len(block) > _MAX_CHROME_BLOCK_CHARS or _FINANCIAL_RE.search(block):
        return True
    has_legal_footer = bool(_COPYRIGHT_MARKER_RE.search(block) or _ICP_FILING_RE.search(block))
    if not has_legal_footer:
        sentence_ends = _SENTENCE_END_RE.findall(block)
        if len(sentence_ends) >= 2 or (len(sentence_ends) == 1 and len(block) >= 60):
            return True
        if len(block) >= 260:
            return True
    return False


def _extract_block_bbox_zone(blk_obj: Any, *, default_w: float, default_h: float) -> tuple[str | None, str]:
    if isinstance(blk_obj, dict):
        text = str(blk_obj.get("text") or blk_obj.get("content") or "").strip()
        bbox = blk_obj.get("bbox")
        pw = float(blk_obj.get("page_width") or default_w or 0.0)
        ph = float(blk_obj.get("page_height") or default_h or 0.0)
    else:
        text = str(getattr(blk_obj, "text", "") or "").strip()
        bbox = getattr(blk_obj, "bbox", None)
        pw = float(getattr(blk_obj, "page_width", 0.0) or default_w or 0.0)
        ph = float(getattr(blk_obj, "page_height", 0.0) or default_h or 0.0)
        if bbox is None and callable(getattr(blk_obj, "aabb", None)) and pw > 0 and ph > 0:
            bbox = blk_obj.aabb(int(pw), int(ph))
    if bbox is None or len(bbox) != 4 or pw <= 0.0 or ph <= 0.0:
        return None, text
    x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if max(x1, y1) <= 1.05 and pw > 10.0 and ph > 10.0:
        nx0, ny0, nx1, ny1 = x0, y0, x1, y1
    else:
        nx0, ny0, nx1, ny1 = x0 / pw, y0 / ph, x1 / pw, y1 / ph
    bw = max(0.0, nx1 - nx0)
    if ny1 <= 0.08:
        return "top_extreme", text
    if ny0 >= 0.92:
        return "bottom_extreme", text
    if ny1 <= 0.16 and bw >= 0.30:
        return "top", text
    if ny0 >= 0.86 and bw >= 0.30:
        return "bottom", text
    if bw <= 0.28 and (nx0 <= 0.08 or nx1 >= 0.92) and 0.06 <= ny0 <= 0.90:
        return "sidebar", text
    return "body", text


def _build_block_entries(markdown_text: str, blocks: Sequence[Any] | None) -> list[_BlockEntry]:
    raw_blocks = _split_markdown_blocks_linear(markdown_text)
    if not raw_blocks and blocks:
        raw_blocks = [
            str(b.get("text", "") if isinstance(b, dict) else getattr(b, "text", "")).strip() for b in blocks
        ]
        raw_blocks = [b for b in raw_blocks if b]
    if not raw_blocks:
        return []
    geo_by_idx: dict[int, str] = {}
    geo_by_text: dict[str, str] = {}
    if blocks:
        max_x = max(
            (float(bb[2]) for b in blocks if (bb := b.get("bbox") if isinstance(b, dict) else getattr(b, "bbox", None)) and len(bb) == 4),
            default=0.0,
        )
        max_y = max(
            (float(bb[3]) for b in blocks if (bb := b.get("bbox") if isinstance(b, dict) else getattr(b, "bbox", None)) and len(bb) == 4),
            default=0.0,
        )
        for idx, b in enumerate(blocks):
            zone, btxt = _extract_block_bbox_zone(b, default_w=max_x, default_h=max_y)
            if zone is not None:
                geo_by_idx[idx] = zone
                if btxt:
                    geo_by_text.setdefault(" ".join(btxt.split()), zone)
    same_len = blocks is not None and len(blocks) == len(raw_blocks)
    return [
        _BlockEntry(index=i, text=t, zone=z, has_bbox=True)
        if (z := (geo_by_idx.get(i) if same_len else geo_by_text.get(" ".join(t.split())))) is not None
        else _BlockEntry(index=i, text=t, zone="body", has_bbox=False)
        for i, t in enumerate(raw_blocks)
    ]


def _classify_nav_bar(block: str) -> tuple[str, list[str]] | None:
    if _EMAIL_OR_AUTHOR_HINT_RE.search(block):
        return None
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines or len(lines) > 3 or any(ln.startswith("#") for ln in lines):
        return None
    # Never treat multi-line pipe tables as navigation bars
    if sum(1 for ln in lines if "|" in ln or "｜" in ln) >= 2:
        return None
    joined = " ".join(lines)
    if _SENTENCE_END_RE.search(joined) or _KV_LINE_RE.match(joined):
        return None
    nav_cue_hits = {m.group(0).strip().lower() for m in _NAV_CUE_RE.finditer(joined)}
    md_link_cnt = joined.count("](")
    if len(nav_cue_hits) < 2 and md_link_cnt < 2:
        return None
    for sep_label, seps in (("pipe", ("|", "｜")), ("slash", ("/", "／")), ("dot", ("·", "•"))):
        if sum(joined.count(s) for s in seps) < 3:
            continue
        tmp = joined.replace(seps[1], seps[0])
        items = [tok.strip(" \t[]()（）【】") for tok in tmp.split(seps[0]) if tok.strip(" \t[]()（）【】")]
        if len(items) < 4:
            continue
        short_ratio = sum(1 for tok in items if len(tok) <= 22 and len(tok.split()) <= 3) / float(len(items))
        median_len = sorted(len(tok) for tok in items)[len(items) // 2]
        if short_ratio < 0.80 or median_len > 16:
            continue
        return (
            "peripheral_nav_bar",
            [f"sep={sep_label}", f"items={len(items)}", f"cues={len(nav_cue_hits)}", f"median_len={median_len}"],
        )
    return None


def _classify_breadcrumb(block: str) -> tuple[str, list[str]] | None:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) != 1 or lines[0].startswith("#"):
        return None
    line = lines[0]
    if _SENTENCE_END_RE.search(line) or _MATH_COMPARE_RE.search(line):
        return None
    has_loc_prefix = bool(_BREADCRUMB_LOC_PREFIX_RE.match(line))
    body = _BREADCRUMB_LOC_PREFIX_RE.sub("", line, count=1) if has_loc_prefix else line
    parts = [p.strip(" \t[]()（）") for p in _BREADCRUMB_SPLIT_RE.split(body) if p.strip(" \t[]()（）")]
    if len(parts) < 3 or max(len(p) for p in parts) > 28:
        return None
    median_len = sorted(len(p) for p in parts)[len(parts) // 2]
    if median_len > 16:
        return None
    # Strictly require an explicit location prefix, portal root cue, or markdown link syntax
    has_nav_cue = has_loc_prefix or bool(_BREADCRUMB_NAV_CUE_RE.search(body)) or "](" in body
    if not has_nav_cue:
        return None
    return "peripheral_breadcrumb", [f"segments={len(parts)}", f"median_len={median_len}"]


def _classify_ui_footer_chrome(block: str, *, extreme_peripheral: bool) -> tuple[str, list[str]] | None:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines or len(lines) > 5 or len(block) > 260 or any(ln.startswith("#") for ln in lines):
        return None
    joined = " ".join(lines)
    signals: list[str] = []
    if _COPYRIGHT_MARKER_RE.search(joined):
        signals.append("copyright_marker")
    if _ICP_FILING_RE.search(joined):
        signals.append("icp_filing_marker")
    ui_hits = {m.group(0).strip().lower() for m in _UI_ACTION_TOKEN_RE.finditer(joined)}
    if len(ui_hits) >= 2:
        signals.append(f"ui_controls={len(ui_hits)}")
    if not signals:
        return None
    if _SENTENCE_END_RE.search(joined) and "copyright_marker" not in signals and "icp_filing_marker" not in signals:
        return None
    if extreme_peripheral or len(signals) >= 2 or len(ui_hits) >= 3:
        return "peripheral_ui_footer_chrome", signals
    return None


def _classify_sidebar_links(
    block: str,
    *,
    is_sidebar_bbox: bool,
    adjacent_to_chrome: bool,
) -> tuple[str, list[str]] | None:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    min_lines = 3 if is_sidebar_bbox else 4
    if len(lines) < min_lines or len(lines) > 30:
        return None
    if any(ln.startswith("#") or _NUMBERED_ITEM_RE.match(ln) for ln in lines):
        return None
    if all(_MD_LINK_LINE_RE.match(ln) for ln in lines):
        return "peripheral_sidebar_links", ["all_markdown_links", f"lines={len(lines)}"]
    if not (is_sidebar_bbox or adjacent_to_chrome):
        return None
    cleaned = [_BULLET_PREFIX_RE.sub("", ln).strip() for ln in lines]
    if any(_SENTENCE_END_RE.search(c) or _KV_LINE_RE.match(c) or not c or len(c) > 26 for c in cleaned):
        return None
    median_len = sorted(len(c) for c in cleaned)[len(cleaned) // 2]
    if median_len > 18:
        return None
    if not is_sidebar_bbox:
        nav_line_hits = sum(1 for c in cleaned if _SIDEBAR_NAV_CUE_RE.search(c))
        if nav_line_hits < 2 or float(nav_line_hits) / float(len(cleaned)) < 0.50:
            return None
    sig = "sidebar_bbox" if is_sidebar_bbox else "adjacent_peripheral_links"
    return "peripheral_sidebar_links", [sig, f"lines={len(lines)}", f"median_len={median_len}"]


def _evaluate_chrome_candidate(
    entry: _BlockEntry,
    *,
    in_peripheral_edge: bool,
    extreme_peripheral: bool,
    adjacent_to_chrome: bool,
) -> tuple[str, list[str]] | None:
    if _has_financial_or_protected_content(entry.text):
        return None
    if entry.zone == "sidebar":
        return _classify_sidebar_links(entry.text, is_sidebar_bbox=True, adjacent_to_chrome=adjacent_to_chrome)
    if not in_peripheral_edge:
        return None
    for fn in (_classify_breadcrumb, _classify_nav_bar):
        if (hit := fn(entry.text)) is not None:
            return hit
    if (ui_hit := _classify_ui_footer_chrome(entry.text, extreme_peripheral=extreme_peripheral)) is not None:
        return ui_hit
    return _classify_sidebar_links(entry.text, is_sidebar_bbox=False, adjacent_to_chrome=adjacent_to_chrome)


def _select_chrome_removals(entries: list[_BlockEntry]) -> dict[int, tuple[str, str, list[str]]]:
    removals: dict[int, tuple[str, str, list[str]]] = {}
    n = len(entries)
    for entry in entries:
        if entry.has_bbox and entry.zone != "body":
            hit = _evaluate_chrome_candidate(
                entry,
                in_peripheral_edge=entry.zone in {"top_extreme", "top", "bottom_extreme", "bottom"},
                extreme_peripheral=entry.zone in {"top_extreme", "bottom_extreme"},
                adjacent_to_chrome=False,
            )
            if hit is not None:
                removals[entry.index] = (entry.zone, hit[0], hit[1])

    for indices, default_zone, extreme_set in (
        (range(min(n, _MAX_PERIPHERAL_EDGE_BLOCKS)), "top", {0, 1, 2}),
        (range(n - 1, max(0, n - _MAX_PERIPHERAL_EDGE_BLOCKS) - 1, -1), "bottom", {n - 1, n - 2, n - 3}),
    ):
        had_chrome = any(i in removals for i in indices)
        for i in indices:
            entry = entries[i]
            if entry.index in removals:
                had_chrome = True
                continue
            if entry.has_bbox and entry.zone == "body":
                break
            hit = _evaluate_chrome_candidate(
                entry,
                in_peripheral_edge=True,
                extreme_peripheral=(i in extreme_set or entry.zone.endswith("_extreme")),
                adjacent_to_chrome=had_chrome,
            )
            if hit is None:
                break
            removals[entry.index] = (entry.zone if entry.has_bbox else default_zone, hit[0], hit[1])
            had_chrome = True
    return removals


def _build_denoise_diag(
    orig: str,
    out_text: str,
    *,
    in_sha: str,
    total_blocks: int,
    removed_records: list[dict[str, Any]],
    preserved_tables: int,
    preserved_formulas: int,
    locks_ok: bool,
    aborted_reason: str | None = None,
) -> dict[str, Any]:
    active = aborted_reason is None
    return {
        "enabled": True,
        "changed": out_text != orig,
        "input_sha256": in_sha,
        "output_sha256": _sha256_text(out_text),
        "total_blocks": total_blocks,
        "removed_count": len(removed_records) if active else 0,
        "removed_chars": sum(int(r["chars"]) for r in removed_records) if active else 0,
        "removed_blocks": removed_records if active else [],
        "preserved_tables": preserved_tables,
        "preserved_formulas": preserved_formulas,
        "locks_verified": locks_ok,
        "aborted_reason": aborted_reason,
    }


def denoise_webpage_chrome(
    markdown_text: str,
    blocks: Sequence[Any] | None = None,
    *,
    max_removal_char_ratio: float = 0.60,
) -> tuple[str, dict[str, Any]]:
    """Remove general webpage/portal chrome while strictly locking tables, formulas & financials."""
    orig = markdown_text or ""
    in_sha = _sha256_text(orig)
    orig_tables = _extract_tables_linear(orig)
    orig_formulas = _extract_display_formulas_linear(orig)
    entries = _build_block_entries(orig, blocks)
    removals = _select_chrome_removals(entries) if entries else {}
    if not removals:
        return orig, _build_denoise_diag(
            orig, orig, in_sha=in_sha, total_blocks=len(entries), removed_records=[],
            preserved_tables=len(orig_tables), preserved_formulas=len(orig_formulas), locks_ok=True,
        )

    kept_blocks: list[str] = []
    removed_records: list[dict[str, Any]] = []
    for entry in entries:
        rem = removals.get(entry.index)
        if rem is None:
            kept_blocks.append(entry.text)
        else:
            zone, reason, signals = rem
            removed_records.append(
                {
                    "index": entry.index, "zone": zone, "reason": reason,
                    "signals": list(signals), "chars": len(entry.text),
                    "preview": entry.text.replace("\n", " ")[:80], "sha256": _sha256_text(entry.text),
                }
            )

    if not kept_blocks:
        return orig, _build_denoise_diag(
            orig, orig, in_sha=in_sha, total_blocks=len(entries), removed_records=removed_records,
            preserved_tables=len(orig_tables), preserved_formulas=len(orig_formulas),
            locks_ok=True, aborted_reason="aborted_empty_output",
        )

    cleaned = "\n\n".join(kept_blocks) + ("\n" if orig.endswith("\n") else "")
    orig_nonws, cleaned_nonws = len("".join(orig.split())), len("".join(cleaned.split()))
    if orig_nonws > 0 and float(orig_nonws - cleaned_nonws) / float(orig_nonws) > float(max_removal_char_ratio):
        return orig, _build_denoise_diag(
            orig, orig, in_sha=in_sha, total_blocks=len(entries), removed_records=removed_records,
            preserved_tables=len(orig_tables), preserved_formulas=len(orig_formulas),
            locks_ok=True, aborted_reason="aborted_over_removal_guard",
        )

    locks_ok = (
        _extract_tables_linear(cleaned) == orig_tables
        and _extract_display_formulas_linear(cleaned) == orig_formulas
    )
    if not locks_ok:
        return orig, _build_denoise_diag(
            orig, orig, in_sha=in_sha, total_blocks=len(entries), removed_records=removed_records,
            preserved_tables=len(orig_tables), preserved_formulas=len(orig_formulas),
            locks_ok=False, aborted_reason="aborted_table_or_formula_lock",
        )
    return cleaned, _build_denoise_diag(
        orig, cleaned, in_sha=in_sha, total_blocks=len(entries), removed_records=removed_records,
        preserved_tables=len(orig_tables), preserved_formulas=len(orig_formulas), locks_ok=True,
    )


__all__ = ["denoise_webpage_chrome"]
