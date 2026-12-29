"""General physics- and structure-driven guard for red-seal-occluded table recrops.

Protects financial, judicial, and contract tables covered by dense red ink stamps from:
1. Destructive blind horizontal/vertical sub-strip re-cropping across seal-occluded borders.
2. Unsuppressed red ink bleeding into secondary table crops.
3. Secondary recrop regressions that drop numeric tokens, corrupt decimal points into colons
   (e.g. ``1,234.56`` -> ``1,234:56``), or blank out numeric cells compared to 1-pass output.

Reuses ``detect_red_seal_in_crop`` anti-red-header guards (Guards A/B/C) and adds a
top-margin red-header-on-white spatial guard so red letterhead banners and compact red table
headers are never misflagged.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from PIL import Image, ImageOps

from uzhi_ocr_luma.zero_lora_v150_pipeline import detect_red_seal_in_crop, suppress_red_seal_rgb

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional fallback
    np = None  # type: ignore[assignment]

_RED_HEADER_REASONS: frozenset[str] = frozenset(
    {
        "excessive_red_fill",
        "solid_red_header_band",
        "solid_red_header_col",
        "white_on_red_header_text",
    }
)
# All numeric/colon patterns exclude `,` in their negative lookbehind -> strictly O(N), zero ReDoS.
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9,])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_DECIMAL_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9,])(\d{1,3}(?:,\d{3})*|\d+)\.(\d{1,4})(?!\d)")
_COLON_PAIR_RE = re.compile(r"(?<![A-Za-z0-9:,])(\d{1,3}(?:,\d{3})*|\d+):(\d{1,4})(?!\d|:\d)")
_HAS_DIGIT_RE = re.compile(r"\d")
_LONE_LT_RE = re.compile(r"<(?![/A-Za-z!?])")
_MIN_SEAL_OVERLAP_RED_RATIO = 0.002


@dataclass(frozen=True)
class SealTableRiskAssessment:
    """Spatial & chromatic assessment of red-seal occlusion risk inside a table crop."""

    has_dense_interior_seal: bool
    seal_ratio: float
    interior_seal_ratio: float
    top_margin_only: bool
    red_header_rejected: bool
    block_substrip_recrop: bool
    reason: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProtectedTableCrop:
    """Border-preserving table crop produced by ``protect_seal_occluded_table_crop``."""

    image: Image.Image
    risk: SealTableRiskAssessment
    suppressed: bool
    allow_substrip_recrop: bool
    padded_px: int


@dataclass(frozen=True)
class NumericIntegrityDecision:
    """Numeric conservation verdict comparing 1-pass table HTML against a recropped candidate."""

    accepted: bool
    reason: str
    numeric_retention: float
    pass1_numeric_tokens: int
    recrop_numeric_tokens: int
    pass1_colon_corruptions: int
    recrop_colon_corruptions: int
    pass1_numeric_cells: int
    recrop_numeric_cells: int
    pass1_empty_cells: int
    recrop_empty_cells: int


class _CellTextExtractor(HTMLParser):
    """Linear O(N) HTML cell text extractor for numeric integrity audits."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cells: list[str] = []
        self._in_cell = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"td", "th"}:
            if self._in_cell:
                self.cells.append("".join(self._buf).strip())
            self._in_cell = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"td", "th"} and self._in_cell:
            self.cells.append("".join(self._buf).strip())
            self._in_cell = False
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._buf.append(data)

    def finalize(self) -> list[str]:
        if self._in_cell:
            self.cells.append("".join(self._buf).strip())
            self._in_cell = False
            self._buf = []
        return self.cells


def _extract_table_cells(table_html: str) -> list[str]:
    if not table_html:
        return []
    low = table_html.lower()
    if "<td" not in low and "<th" not in low:
        return []
    parser = _CellTextExtractor()
    parser.feed(_LONE_LT_RE.sub(" ", table_html))
    parser.close()
    return parser.finalize()


def _compute_spatial_red_stats(
    rgb: Image.Image,
    *,
    top_margin_frac: float,
) -> tuple[float, float, float, int, float, float]:
    """Return ``(full_ratio, interior_ratio, top_share, interior_rows, top25_share, below25_ratio)``."""
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return 0.0, 0.0, 0.0, 0, 0.0, 0.0

    top_h = max(1, min(h - 1, int(round(float(h) * float(top_margin_frac))))) if h > 1 else 1
    y25 = max(top_h, min(h - 1, int(round(float(h) * 0.25)))) if h > 1 else 1
    y_bot = max(top_h + 1, min(h, int(round(float(h) * 0.96))))
    x_l = max(0, min(w - 1, int(round(float(w) * 0.03))))
    x_r = max(x_l + 1, min(w, int(round(float(w) * 0.97))))

    if np is not None:
        arr = np.asarray(rgb, dtype=np.int16)
        red_mask = (arr[..., 0] - np.maximum(arr[..., 1], arr[..., 2])) > 30
        total_red = int(np.sum(red_mask))
        full_ratio = float(total_red) / float(w * h)
        if total_red == 0:
            return 0.0, 0.0, 0.0, 0, 0.0, 0.0
        top_share = float(np.sum(red_mask[:top_h, :])) / float(total_red)
        top25_share = float(np.sum(red_mask[:y25, :])) / float(total_red)
        below25 = red_mask[y25:, :]
        below25_ratio = float(np.mean(below25)) if below25.size else 0.0
        interior = red_mask[top_h:y_bot, x_l:x_r]
        interior_ratio = float(np.mean(interior)) if interior.size else 0.0
        interior_red_rows = int(np.sum(np.any(interior, axis=1))) if interior.size else 0
        return full_ratio, interior_ratio, top_share, interior_red_rows, top25_share, below25_ratio

    getter = getattr(rgb, "get_flattened_data", None)
    pixels = list(getter()) if callable(getter) else list(rgb.getdata())
    total_red = top_red = top25_red = below25_red = interior_red = 0
    interior_total = max(1, (y_bot - top_h) * (x_r - x_l))
    below25_total = max(1, (h - y25) * w)
    interior_row_hits: set[int] = set()
    for idx, (pr, pg, pb) in enumerate(pixels):
        if (pr - (pg if pg >= pb else pb)) > 30:
            total_red += 1
            ry, rx = divmod(idx, w)
            if ry < top_h:
                top_red += 1
            if ry < y25:
                top25_red += 1
            else:
                below25_red += 1
            if top_h <= ry < y_bot and x_l <= rx < x_r:
                interior_red += 1
                interior_row_hits.add(ry)
    if total_red == 0:
        return 0.0, 0.0, 0.0, 0, 0.0, 0.0
    return (
        float(total_red) / float(w * h),
        float(interior_red) / float(interior_total),
        float(top_red) / float(total_red),
        len(interior_row_hits),
        float(top25_red) / float(total_red),
        float(below25_red) / float(below25_total),
    )


def _make_risk(
    *,
    has_seal: bool,
    seal_ratio: float,
    interior_ratio: float,
    reason: str,
    diagnostics: dict[str, Any],
    top_margin_only: bool = False,
    red_header_rejected: bool = False,
) -> SealTableRiskAssessment:
    return SealTableRiskAssessment(
        has_dense_interior_seal=has_seal,
        seal_ratio=round(seal_ratio, 6),
        interior_seal_ratio=round(interior_ratio, 6),
        top_margin_only=top_margin_only,
        red_header_rejected=red_header_rejected,
        block_substrip_recrop=has_seal,
        reason=reason,
        diagnostics=diagnostics,
    )


def _classify_seal_risk(
    *,
    detected: bool,
    seal_overlap: bool,
    base_reason: str,
    red_ratio: float,
    interior_ratio: float,
    top_share: float,
    top25_share: float,
    below25_ratio: float,
    interior_red_rows: int,
    crop_h: int,
    dense_interior_thresh: float,
    diag: dict[str, Any],
) -> SealTableRiskAssessment:
    if not detected:
        return _make_risk(
            has_seal=False, seal_ratio=red_ratio, interior_ratio=interior_ratio,
            reason=base_reason or "no_red_seal", diagnostics=diag,
            red_header_rejected=base_reason in _RED_HEADER_REASONS,
        )
    if seal_overlap:
        if red_ratio <= _MIN_SEAL_OVERLAP_RED_RATIO:
            return _make_risk(
                has_seal=False, seal_ratio=red_ratio, interior_ratio=interior_ratio,
                reason="seal_overlap_no_red_ink", diagnostics=diag,
            )
        return _make_risk(
            has_seal=True, seal_ratio=red_ratio, interior_ratio=interior_ratio,
            reason="seal_layout_overlap_interior", diagnostics=diag,
        )
    is_top_header = (top_share >= 0.85 and interior_ratio < dense_interior_thresh) or (
        top25_share >= 0.92 and below25_ratio < 0.001
    )
    if is_top_header:
        return _make_risk(
            has_seal=False, seal_ratio=red_ratio, interior_ratio=interior_ratio,
            reason="top_margin_red_header_only", diagnostics=diag,
            top_margin_only=True, red_header_rejected=True,
        )
    if interior_ratio < dense_interior_thresh:
        return _make_risk(
            has_seal=False, seal_ratio=red_ratio, interior_ratio=interior_ratio,
            reason="below_interior_seal_thresh", diagnostics=diag,
        )
    if interior_red_rows < max(8, int(round(0.025 * float(crop_h)))):
        return _make_risk(
            has_seal=False, seal_ratio=red_ratio, interior_ratio=interior_ratio,
            reason="thin_red_rule_only", diagnostics=diag, red_header_rejected=True,
        )
    return _make_risk(
        has_seal=True, seal_ratio=red_ratio, interior_ratio=interior_ratio,
        reason="dense_interior_red_seal", diagnostics=diag,
    )


def assess_table_red_seal_risk(
    crop_image: Image.Image,
    *,
    seal_overlap: bool = False,
    red_ratio_thresh: float = 0.008,
    dense_interior_thresh: float = 0.006,
    top_margin_frac: float = 0.14,
) -> SealTableRiskAssessment:
    """Assess whether a table crop has genuine dense interior red-seal occlusion.

    Reuses ``detect_red_seal_in_crop`` anti-colored-header guards (Guards A/B/C), requires
    non-trivial red ink even when ``seal_overlap=True``, and rejects top-band red-on-white
    letterheads / compact table headers (up to 25% crop height when rows below are red-free).
    """
    rgb = crop_image if crop_image.mode == "RGB" else crop_image.convert("RGB")
    owns_rgb = rgb is not crop_image
    try:
        w, h = rgb.size
        if w <= 0 or h <= 0:
            return _make_risk(has_seal=False, seal_ratio=0.0, interior_ratio=0.0, reason="empty_crop", diagnostics={})
        detected, red_ratio, meta = detect_red_seal_in_crop(
            rgb, seal_overlap=seal_overlap, red_ratio_thresh=red_ratio_thresh
        )
        full_ratio, interior_ratio, top_share, interior_rows, top25_share, below25_ratio = _compute_spatial_red_stats(
            rgb, top_margin_frac=top_margin_frac
        )
        diag: dict[str, Any] = {
            **meta,
            "full_red_ratio": round(full_ratio, 6),
            "interior_seal_ratio": round(interior_ratio, 6),
            "top_red_share": round(top_share, 4),
            "top25_red_share": round(top25_share, 4),
            "below25_red_ratio": round(below25_ratio, 6),
            "interior_red_rows": int(interior_rows),
        }
        return _classify_seal_risk(
            detected=detected,
            seal_overlap=seal_overlap,
            base_reason=str(meta.get("reason", "")),
            red_ratio=red_ratio,
            interior_ratio=interior_ratio,
            top_share=top_share,
            top25_share=top25_share,
            below25_ratio=below25_ratio,
            interior_red_rows=interior_rows,
            crop_h=h,
            dense_interior_thresh=float(dense_interior_thresh),
            diag=diag,
        )
    finally:
        if owns_rgb:
            rgb.close()


def protect_seal_occluded_table_crop(
    crop_image: Image.Image,
    *,
    seal_overlap: bool = False,
    risk: SealTableRiskAssessment | None = None,
    pad_px: int = 16,
    red_ratio_thresh: float = 0.008,
    dense_interior_thresh: float = 0.006,
) -> ProtectedTableCrop:
    """Prepare a border-preserving, red-seal-suppressed table crop when dense seal occlusion exists."""
    assessed = (
        risk
        if risk is not None
        else assess_table_red_seal_risk(
            crop_image,
            seal_overlap=seal_overlap,
            red_ratio_thresh=red_ratio_thresh,
            dense_interior_thresh=dense_interior_thresh,
        )
    )
    if not assessed.has_dense_interior_seal:
        return ProtectedTableCrop(
            image=crop_image.convert("RGB").copy(),
            risk=assessed,
            suppressed=False,
            allow_substrip_recrop=True,
            padded_px=0,
        )
    suppressed_img, _ = suppress_red_seal_rgb(crop_image)
    eff_pad = max(0, int(pad_px))
    if eff_pad > 0:
        out_img = ImageOps.expand(suppressed_img, border=eff_pad, fill=(255, 255, 255))
        suppressed_img.close()
    else:
        out_img = suppressed_img
    return ProtectedTableCrop(
        image=out_img, risk=assessed, suppressed=True, allow_substrip_recrop=False, padded_px=eff_pad
    )


def _extract_numeric_stats(
    cells: list[str],
) -> tuple[collections.Counter[str], collections.Counter[str], collections.Counter[str]]:
    """Return ``(all_canonical_nums, core_financial_nums, bare_long_serials)``."""
    all_nums: collections.Counter[str] = collections.Counter()
    core_fin: collections.Counter[str] = collections.Counter()
    serials: collections.Counter[str] = collections.Counter()
    for cell in cells:
        for match in _NUM_TOKEN_RE.finditer(cell):
            raw_tok = match.group(0)
            canon = raw_tok.replace(",", "")
            all_nums[canon] += 1
            if "." in raw_tok or "," in raw_tok:
                core_fin[canon] += 1
            elif len(canon) > 12:
                serials[canon] += 1
    return all_nums, core_fin, serials


def _extract_decimal_pairs(cells: list[str]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for cell in cells:
        for match in _DECIMAL_TOKEN_RE.finditer(cell):
            pairs.add((match.group(1).replace(",", ""), match.group(2)))
    return pairs


def _extract_colon_counts(
    cells: list[str],
) -> tuple[int, collections.Counter[tuple[str, str]], collections.Counter[tuple[str, str]]]:
    """Return ``(strong_count, short_pair_counts, all_pair_counts)`` without double-counting."""
    strong = 0
    short_pairs: collections.Counter[tuple[str, str]] = collections.Counter()
    all_pairs: collections.Counter[tuple[str, str]] = collections.Counter()
    for cell in cells:
        for match in _COLON_PAIR_RE.finditer(cell):
            raw_lhs, rhs = match.group(1), match.group(2)
            canon = (raw_lhs.replace(",", ""), rhs)
            all_pairs[canon] += 1
            if "," in raw_lhs or len(raw_lhs) >= 3:
                strong += 1
            else:
                short_pairs[canon] += 1
    return strong, short_pairs, all_pairs


def _has_balanced_table_tags(html: str) -> bool:
    """Return True iff ``<table>``/``</table>`` tags are non-empty and properly nested in order."""
    low = (html or "").lower()
    if "<table" not in low or "</table>" not in low:
        return False
    n, depth, opens = len(low), 0, 0
    nxt_open, nxt_close = low.find("<table", 0), low.find("</table>", 0)
    while nxt_open >= 0 or nxt_close >= 0:
        if nxt_open >= 0 and (nxt_close < 0 or nxt_open < nxt_close):
            after = nxt_open + 6
            if after == n or low[after] in " \t\r\n>/":
                depth += 1
                opens += 1
            nxt_open = low.find("<table", after)
        else:
            depth -= 1
            if depth < 0:
                return False
            nxt_close = low.find("</table>", nxt_close + 8)
    return opens >= 1 and depth == 0


def _compute_repair_aware_retention(
    p1_nums: collections.Counter[str],
    rc_nums: collections.Counter[str],
    p1_core_fin: collections.Counter[str],
    p1_serials: collections.Counter[str],
    p1_colon_pairs: collections.Counter[tuple[str, str]],
) -> tuple[float, int, int]:
    """Compute numeric token retention crediting colon->decimal repairs & ignoring removed seal serials."""
    adj_p1 = collections.Counter(p1_nums)
    # 1. Credit genuine colon-to-decimal repairs (e.g. `1,234:56` in 1-pass repaired to `1,234.56` in recrop).
    for (lhs, rhs), p1_c in p1_colon_pairs.items():
        dec_tok = f"{lhs}.{rhs}"
        repaired_gain = max(0, rc_nums.get(dec_tok, 0) - adj_p1.get(dec_tok, 0))
        credit = min(p1_c, repaired_gain)
        if credit > 0 and adj_p1.get(lhs, 0) >= credit and adj_p1.get(rhs, 0) >= credit:
            adj_p1[lhs] -= credit
            adj_p1[rhs] -= credit
            adj_p1[dec_tok] += credit
    # 2. Ignore removed >12-digit unformatted seal serial numbers when core financial numbers stay intact.
    if p1_serials and p1_core_fin:
        core_tot = sum(p1_core_fin.values())
        core_matched = sum((p1_core_fin & rc_nums).values())
        if core_tot > 0 and float(core_matched) / float(core_tot) >= 0.95:
            for serial_tok, cnt in p1_serials.items():
                removed = max(0, cnt - rc_nums.get(serial_tok, 0))
                if removed > 0:
                    adj_p1[serial_tok] = max(0, adj_p1.get(serial_tok, 0) - removed)

    p1_total = sum(v for v in adj_p1.values() if v > 0)
    rc_total = sum(rc_nums.values())
    matched = sum((adj_p1 & rc_nums).values())
    retention = 1.0 if p1_total == 0 else float(matched) / float(p1_total)
    return retention, p1_total, rc_total


def evaluate_seal_table_numeric_integrity(
    pass1_html: str,
    recrop_html: str,
    *,
    min_numeric_retention: float = 0.92,
    max_colon_decimal_increase: int = 0,
    max_empty_numeric_cell_loss: int = 1,
) -> NumericIntegrityDecision:
    """Verify a recropped seal-occluded table preserves numeric integrity over 1-pass output."""
    p1_cells = _extract_table_cells(pass1_html)
    rc_cells = _extract_table_cells(recrop_html)
    p1_nums, p1_core_fin, p1_serials = _extract_numeric_stats(p1_cells)
    rc_nums, _, _ = _extract_numeric_stats(rc_cells)
    p1_dec_pairs = _extract_decimal_pairs(p1_cells)
    p1_strong, p1_short_pairs, p1_all_colon_pairs = _extract_colon_counts(p1_cells)
    rc_strong, rc_short_pairs, _ = _extract_colon_counts(rc_cells)

    # Symmetric colon-corruption delta: compares both strong corruptions AND per-pair short increases
    # for keys matching 1-pass decimals (so existing legitimate `10:30` alongside `10.30` never false-vetoes).
    p1_pair_hits = sum(p1_short_pairs.get(k, 0) for k in p1_dec_pairs)
    rc_pair_hits = sum(rc_short_pairs.get(k, 0) for k in p1_dec_pairs)
    pair_increase = sum(max(0, rc_short_pairs.get(k, 0) - p1_short_pairs.get(k, 0)) for k in p1_dec_pairs)
    colon_increase = max(0, rc_strong - p1_strong) + pair_increase
    p1_colons = p1_strong + p1_pair_hits
    rc_colons = rc_strong + rc_pair_hits

    retention, p1_total, rc_total = _compute_repair_aware_retention(
        p1_nums, rc_nums, p1_core_fin, p1_serials, p1_all_colon_pairs
    )
    p1_num_cells = sum(1 for c in p1_cells if _HAS_DIGIT_RE.search(c))
    rc_num_cells = sum(1 for c in rc_cells if _HAS_DIGIT_RE.search(c))
    p1_empty = sum(1 for c in p1_cells if not c.strip())
    rc_empty = sum(1 for c in rc_cells if not c.strip())

    def _verdict(accepted: bool, reason: str) -> NumericIntegrityDecision:
        return NumericIntegrityDecision(
            accepted=accepted, reason=reason, numeric_retention=round(retention, 4),
            pass1_numeric_tokens=p1_total, recrop_numeric_tokens=rc_total,
            pass1_colon_corruptions=p1_colons, recrop_colon_corruptions=rc_colons,
            pass1_numeric_cells=p1_num_cells, recrop_numeric_cells=rc_num_cells,
            pass1_empty_cells=p1_empty, recrop_empty_cells=rc_empty,
        )

    if not rc_cells or (_has_balanced_table_tags(pass1_html) and not _has_balanced_table_tags(recrop_html)):
        return _verdict(False, "reject_seal_invalid_recrop")
    if colon_increase > max(0, int(max_colon_decimal_increase)):
        return _verdict(False, "reject_seal_colon_decimal_corruption")
    if (
        p1_num_cells >= 2
        and rc_num_cells < p1_num_cells - max(0, int(max_empty_numeric_cell_loss))
        and rc_empty > p1_empty
    ):
        return _verdict(False, "reject_seal_empty_numeric_cells")
    if p1_total >= 2 and retention < float(min_numeric_retention):
        return _verdict(False, "reject_seal_numeric_token_loss")
    return _verdict(True, "seal_numeric_integrity_ok")


__all__ = [
    "NumericIntegrityDecision",
    "ProtectedTableCrop",
    "SealTableRiskAssessment",
    "assess_table_red_seal_risk",
    "evaluate_seal_table_numeric_integrity",
    "protect_seal_occluded_table_crop",
]
