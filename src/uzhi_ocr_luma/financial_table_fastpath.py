"""Financial table fast-path analysis, decimal anomaly detection, and safe row-band splicing.

Eliminates blind multi-view full-page VLM re-decoding on mathematically & visually verified
tables with empty-padded section-divider rows while flagging decimal/thousands OCR anomalies
for targeted high-resolution cell-locked row-band refinement.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from uzhi_ocr_luma.table_paradigm_prover import (
    audit_single_table_neuro_symbolic,
    parse_financial_decimal,
    parse_html_table_cells,
)
from uzhi_ocr_luma.zero_lora_v14plus_refiner import analyze_table_html_dom

_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.I | re.S)
_CELL_RE = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")

_SKIP_COL_HEADER_RE = re.compile(
    r"(?:附注|注释|备注|\bnote[s]?\b|\bcode\b|代码|编号|序号|日期|\bdate\b|版本|\bver(?:sion)?\b|\bid\b)",
    re.I,
)
_DATE_DOT_RE = re.compile(r"^(19|20)\d{2}\.(0?[1-9]|1[0-2])\.(0?[1-9]|[12]\d|3[01])$")
_SHORT_SEC_CODE_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}$")
_MULTI_DOT_NUM_RE = re.compile(r"^[+-]?(?:\d[\d,]*)(?:\.\d+){2,}$")
_BROKEN_COMMA_GROUP_RE = re.compile(r"^[+-]?\d+(?:,\d+)+(?:\.\d+)?$")
_VALID_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_COLON_DECIMAL_RE = re.compile(r"^[+-]?\d[\d,.]*[:;]\d{2}$")
_MALFORMED_DOT_COMMA_RE = re.compile(r"(?:\.,|,\.|\.\d+,\d+)")


def strip_financial_wrappers(raw: str) -> str:
    s = (raw or "").strip().replace("\u00a0", " ").replace("，", ",").replace("．", ".")
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    if s.endswith(("%", "％")):
        s = s[:-1].strip()
    s = re.sub(r"^(?:[¥￥$€£]|(?:RMB|USD|HKD|EUR)(?:\b|(?=\d|[+-]))|\s)+", "", s)
    return re.sub(r"[\*†‡#]+$", "", s).strip()


_strip_financial_wrappers = strip_financial_wrappers


def _digit_count(text: str) -> int:
    return sum(1 for ch in text if ch.isdigit())


def _classify_decimal_anomaly(text: str) -> str | None:
    s = strip_financial_wrappers(text)
    digits = _digit_count(s)
    if digits < 3 or _DATE_DOT_RE.fullmatch(s) or _SHORT_SEC_CODE_RE.fullmatch(s):
        return None
    if _MALFORMED_DOT_COMMA_RE.search(s) and re.fullmatch(r"[+-]?[\d,.\s]+", s):
        return "malformed_decimal_comma_mix"
    if digits >= 4 and _COLON_DECIMAL_RE.fullmatch(s):
        return "colon_decimal_ocr_error"
    if digits >= 4 and _MULTI_DOT_NUM_RE.fullmatch(s):
        return "multi_dot_thousands_error"
    if "," in s and _BROKEN_COMMA_GROUP_RE.fullmatch(s) and not _VALID_THOUSANDS_RE.fullmatch(s):
        return "broken_thousands_comma_group"
    return None


def _row1_looks_like_skip_header(cells: Sequence[Any]) -> bool:
    row1 = [c for c in cells if c.row == 1 and c.text.strip()]
    if not row1:
        return False
    return all(parse_financial_decimal(c.text)[0] is None for c in row1) and any(
        _SKIP_COL_HEADER_RE.search(c.text) for c in row1
    )


def _resolve_header_rows_for_anomalies(cells: Sequence[Any], n_rows: int) -> set[int]:
    header_rows = {0}
    has_row0_span = False
    limit = min(3, n_rows)
    for c in cells:
        if c.is_header and c.row < limit:
            header_rows.add(c.row)
        if c.row == 0 and (c.rowspan > 1 or c.colspan > 1):
            has_row0_span = True
    if n_rows > 2 and (has_row0_span or _row1_looks_like_skip_header(cells)):
        header_rows.add(1)
    return header_rows


def _collect_skip_cols(cells: Sequence[Any], header_rows: set[int]) -> set[int]:
    col_headers: dict[int, str] = {}
    for c in cells:
        if c.row in header_rows:
            for cc in range(c.col, c.col + c.colspan):
                col_headers[cc] = (col_headers.get(cc, "") + " " + c.text.strip()).strip()
    return {col for col, hdr in col_headers.items() if _SKIP_COL_HEADER_RE.search(hdr)}


def detect_decimal_separator_anomalies(table_html: str) -> list[dict[str, Any]]:
    """Detect OCR-corrupted decimal dots or thousands commas in numeric columns (multi-row header aware)."""
    if not table_html:
        return []
    try:
        n_rows, n_cols, cells = parse_html_table_cells(table_html)
    except ValueError:
        return []
    if n_rows < 2 or n_cols < 2:
        return []

    header_rows = _resolve_header_rows_for_anomalies(cells, n_rows)
    skip_cols = _collect_skip_cols(cells, header_rows)
    anomalies: list[dict[str, Any]] = []
    for c in cells:
        if c.row in header_rows or c.col == 0 or c.col in skip_cols:
            continue
        reason = _classify_decimal_anomaly(c.text)
        if reason is not None:
            anomalies.append({"row": c.row, "col": c.col, "text": c.text.strip(), "reason": reason})
    return anomalies


def is_dom_clean(dom: Any) -> bool:
    """Return True when parsed table DOM has zero structural defects."""
    return bool(
        dom.parseable
        and (not dom.is_ragged)
        and (not dom.has_unclosed_tags)
        and (not dom.has_empty_tr)
        and (not dom.col_collapsed)
        and (not dom.has_rowspan_overflow)
    )


def _count_body_structure_stats(table_html: str) -> tuple[int, int, int, int]:
    trs = _TR_RE.findall(table_html or "")
    if len(trs) < 2:
        return 0, 0, 0, 0
    body_rows = sec_rows = numeric_rows = numeric_cells = 0
    for tr in trs[1:]:
        cs = _CELL_RE.findall(tr)
        if not cs:
            continue
        body_rows += 1
        texts = [_TAG_RE.sub("", inner).strip() for _, _, inner in cs]
        nonempty = [i for i, t in enumerate(texts) if t]
        if len(nonempty) == 1 and nonempty[0] == 0:
            sec_rows += 1
            continue
        row_nums = sum(1 for t in texts[1:] if t and parse_financial_decimal(t)[0] is not None)
        if row_nums > 0:
            numeric_rows += 1
            numeric_cells += row_nums
    return body_rows, sec_rows, numeric_rows, numeric_cells


def _is_audit_clean(eff_audit: dict[str, Any]) -> bool:
    return bool(
        eff_audit.get("valid_parse")
        and eff_audit.get("area_conserved")
        and int(eff_audit.get("collapsed_multi_num_count", 0)) == 0
        and int(eff_audit.get("accounting_failed", 0)) == 0
    )


def _meets_verified_section_criteria(
    eff_dom: Any,
    eff_audit: dict[str, Any],
    stats: tuple[int, int, int, int],
    *,
    v1_rb: float | None,
    v1_topo: float | None,
) -> bool:
    body_rows, sec_rows, numeric_rows, numeric_cells = stats
    if body_rows < 7 or sec_rows < 1 or sec_rows > int(0.35 * body_rows):
        return False
    num_row_ratio = numeric_rows / float(max(1, body_rows - sec_rows))
    if int(eff_audit.get("accounting_checked", 0)) >= 1 and num_row_ratio >= 0.45:
        return True
    vis_verified = v1_rb is not None and v1_topo is not None and float(v1_rb) >= 0.65 and float(v1_topo) >= 0.58
    return bool(
        vis_verified
        and eff_dom.num_rows >= 14
        and eff_dom.mode_cols >= 4
        and num_row_ratio >= 0.55
        and numeric_cells >= 12
    )


def is_benign_financial_section_table(
    table_html: str,
    *,
    dom: Any | None = None,
    audit: dict[str, Any] | None = None,
    v1_rb: float | None = None,
    v1_topo: float | None = None,
) -> bool:
    """Return True when empty-padded col-0 rows are verified section dividers (language-agnostic)."""
    if not table_html:
        return False
    eff_dom = dom if dom is not None else analyze_table_html_dom(table_html)
    if (not is_dom_clean(eff_dom)) or eff_dom.num_rows < 8 or eff_dom.mode_cols < 3:
        return False
    eff_audit = audit if audit is not None else audit_single_table_neuro_symbolic(table_html)
    if (not _is_audit_clean(eff_audit)) or detect_decimal_separator_anomalies(table_html):
        return False
    return _meets_verified_section_criteria(
        eff_dom, eff_audit, _count_body_structure_stats(table_html), v1_rb=v1_rb, v1_topo=v1_topo
    )


def plan_suspect_row_bands(
    n_rows: int,
    suspect_rows: Sequence[int],
    *,
    context_rows: int = 1,
    max_bands: int = 3,
) -> list[tuple[int, int]]:
    """Cluster 0-based suspect body row indices into <=``max_bands`` inclusive bands."""
    if n_rows < 4 or not suspect_rows:
        return []
    valid = sorted({int(r) for r in suspect_rows if 1 <= int(r) < n_rows})
    if not valid:
        return []
    raw_bands: list[list[int]] = []
    for r in valid:
        lo, hi = max(1, r - context_rows), min(n_rows - 1, r + context_rows)
        if raw_bands and lo <= raw_bands[-1][1] + 2:
            raw_bands[-1][1] = max(raw_bands[-1][1], hi)
        else:
            raw_bands.append([lo, hi])
    covered = sum(b[1] - b[0] + 1 for b in raw_bands)
    if covered > int(0.60 * max(1, n_rows - 1)):
        return []
    return [(b[0], b[1]) for b in raw_bands[:max_bands]]


def crop_table_row_band_highres(
    table_crop: Image.Image,
    n_rows: int,
    band: tuple[int, int],
    *,
    header_rows: int = 1,
    target_min_width: int = 1800,
    max_pixels: int = 2_400_000,
) -> Image.Image:
    """Crop header + suspect row band from ``table_crop`` and upscale to crisp ~300-DPI clarity."""
    cw, ch = table_crop.size
    row_h = float(ch) / float(max(1, n_rows))
    hdr_y2 = min(ch, max(12, int(math.ceil((header_rows + 0.35) * row_h))))
    band_y1 = max(0, int(math.floor((band[0] - 0.6) * row_h)))
    band_y2 = min(ch, int(math.ceil((band[1] + 1.6) * row_h)))
    if band_y2 <= band_y1 + 8:
        band_y1, band_y2 = 0, ch

    if band_y1 <= hdr_y2 + 4:
        strip = table_crop.crop((0, 0, cw, band_y2))
    else:
        hdr = table_crop.crop((0, 0, cw, hdr_y2))
        body = table_crop.crop((0, band_y1, cw, band_y2))
        sep_h = 6
        strip = Image.new("RGB", (cw, hdr.height + sep_h + body.height), (255, 255, 255))
        strip.paste(hdr, (0, 0))
        ImageDraw.Draw(strip).line((0, hdr.height + sep_h // 2, cw, hdr.height + sep_h // 2), fill=(180, 180, 180), width=2)
        strip.paste(body, (0, hdr.height + sep_h))
        hdr.close()
        body.close()

    sw, sh = strip.size
    scale = max(1.0, min(2.2, float(target_min_width) / float(max(1, sw))))
    if int(sw * scale) * int(sh * scale) > max_pixels:
        scale = math.sqrt(float(max_pixels) / float(max(1, sw * sh)))
    if scale > 1.05:
        resized = strip.resize((max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))), Image.Resampling.LANCZOS)
        strip.close()
        strip = resized
    out = ImageOps.expand(strip, border=16, fill=(255, 255, 255))
    strip.close()
    return out


def _norm_row_label(text: str) -> str:
    return re.sub(r"[\s:：()（）\-—_]+", "", (text or "").lower())


def _extract_simple_tr_cells(tr_html: str) -> list[tuple[str, str, str]] | None:
    cells = _CELL_RE.findall(tr_html)
    if not cells or any("rowspan" in a.lower() or "colspan" in a.lower() for _, a, _ in cells):
        return None
    return cells


def _row_col0_label(cells: list[tuple[str, str, str]] | None, mode_cols: int) -> str:
    if cells is None or len(cells) != mode_cols:
        return ""
    return _norm_row_label(_TAG_RE.sub("", cells[0][2]))


def _index_unique_band_rows(
    band_trs: Sequence[str], mode_cols: int
) -> dict[str, list[tuple[str, str, str]]]:
    parsed: list[tuple[str, list[tuple[str, str, str]]]] = []
    counts: Counter[str] = Counter()
    for tr in band_trs:
        cells = _extract_simple_tr_cells(tr)
        lbl = _row_col0_label(cells, mode_cols)
        if lbl and cells is not None:
            parsed.append((lbl, cells))
            counts[lbl] += 1
    return {lbl: cells for lbl, cells in parsed if counts[lbl] == 1}


def _rebuild_tr_updating_suspect_cols(
    base_tr: str,
    base_cells: list[tuple[str, str, str]],
    cand_cells: list[tuple[str, str, str]],
    allowed_cols: set[int] | None,
) -> tuple[str, int]:
    """Rebuild ``<tr>`` preserving col-0 label, cell tags/attrs, and non-suspect cells verbatim."""
    new_parts: list[str] = []
    changed = 0
    for c_idx, ((b_tag, b_attrs, b_inner), (_c_tag, _c_attrs, c_inner)) in enumerate(zip(base_cells, cand_cells, strict=True)):
        if c_idx == 0 or (allowed_cols is not None and c_idx not in allowed_cols) or ("<" in c_inner or ">" in c_inner):
            new_parts.append(f"<{b_tag}{b_attrs}>{b_inner}</{b_tag}>")
            continue
        if c_inner != b_inner:
            changed += 1
        new_parts.append(f"<{b_tag}{b_attrs}>{c_inner}</{b_tag}>")
    if changed == 0:
        return base_tr, 0
    open_m = re.match(r"<tr\b[^>]*>", base_tr, flags=re.I)
    open_tag = open_m.group(0) if open_m else "<tr>"
    return f"{open_tag}{''.join(new_parts)}</tr>", changed


def _apply_band_row_updates(
    base_trs: list[str],
    base_parsed: list[list[tuple[str, str, str]] | None],
    unique_cands: dict[str, list[tuple[str, str, str]]],
    band: tuple[int, int],
    *,
    mode_cols: int,
    suspect_cells_by_row: dict[int, set[int]] | None,
) -> tuple[list[str], int]:
    base_labels = [_row_col0_label(cells, mode_cols) for cells in base_parsed]
    base_counts = Counter(lbl for lbl in base_labels if lbl)
    lo, hi = max(1, band[0]), min(len(base_trs) - 1, band[1])
    new_trs, replaced = list(base_trs), 0
    for r_idx in range(lo, hi + 1):
        lbl, b_cells = base_labels[r_idx], base_parsed[r_idx]
        if not lbl or b_cells is None or base_counts[lbl] != 1 or lbl not in unique_cands:
            continue
        if suspect_cells_by_row is not None and r_idx not in suspect_cells_by_row:
            continue
        allowed = suspect_cells_by_row.get(r_idx) if suspect_cells_by_row is not None else None
        rebuilt, ch = _rebuild_tr_updating_suspect_cols(new_trs[r_idx], b_cells, unique_cands[lbl], allowed)
        if ch > 0:
            new_trs[r_idx] = rebuilt
            replaced += 1
    return new_trs, replaced


def splice_refined_band_rows(
    base_html: str,
    band_html: str,
    band: tuple[int, int],
    mode_cols: int,
    *,
    suspect_cells_by_row: dict[int, set[int]] | None = None,
) -> tuple[str, int]:
    """Splice exact-unique-label rows within ``band`` updating ONLY suspect numeric cells."""
    base_trs = _TR_RE.findall(base_html or "")
    band_trs = _TR_RE.findall(band_html or "")
    if not base_trs or not band_trs or any("rowspan" in tr.lower() for tr in base_trs):
        return base_html, 0
    unique_cands = _index_unique_band_rows(band_trs, mode_cols)
    if not unique_cands:
        return base_html, 0
    base_parsed = [_extract_simple_tr_cells(tr) for tr in base_trs]
    new_trs, replaced = _apply_band_row_updates(
        base_trs, base_parsed, unique_cands, band, mode_cols=mode_cols, suspect_cells_by_row=suspect_cells_by_row
    )
    if replaced == 0:
        return base_html, 0
    tr_iter = iter(new_trs)
    return _TR_RE.sub(lambda _m: next(tr_iter), base_html, count=len(new_trs)), replaced


__all__ = [
    "crop_table_row_band_highres", "detect_decimal_separator_anomalies",
    "is_benign_financial_section_table", "is_dom_clean",
    "plan_suspect_row_bands", "splice_refined_band_rows", "strip_financial_wrappers",
]
