"""Zero-LoRA Pure-Physics Document Refinement Primitives & Gates.

100% single-weight compatible (zero extra LoRAs, zero external VLMs, zero dataset/filename/GT
heuristics). Encapsulates the verified pure-physics primitives and acceptance gates of
the Uzhi-OCR Luma 3.1 zero-LoRA document parsing refinement stack:

  * **Table Pillar**:
      - ``P4_ROTATED_90_UPRIGHT`` (:func:`detect_rotated_90_table_crop`,
        :func:`evaluate_v150_p4_upright_breakthrough`)
      - ``V149_G2_A2_VISUAL_UNCOLLAPSE`` locked to ``cand_tr == orig_tr``
        (:func:`evaluate_v149_visual_uncollapse`)
      - ``V149c_HEADER_ROW_RECOVERY`` (:func:`evaluate_v149c_header_row_recovery`)
      - ``V149c_DETABULATED_COMPACT_GRID_REPLACE``
        (:func:`replace_detabulated_compact_grid_in_markdown`)
      - True HTML5 ``rowspan``-aware occupancy grid width calculation
        (:func:`compute_rowspan_aware_row_widths`) & LaTeX-strip guard
        (:func:`has_severe_latex_strip`)
  * **Formula Pillar (Adaptive-Pad Best-of-N Visual Render-Back)**:
      - Height-proportional adaptive vertical padding (:func:`compute_adaptive_formula_pad`)
      - Minimal deterministic syntax healing (:func:`heal_vlm_latex_syntax_minimal`)
      - Whitespace-safe ``\\quad`` anomaly resolution lock
        (:func:`check_suspicious_quad_ops_resolved`)
  * **Universal Markdown Lock Verifier**:
      - 100% byte-exact ``TableLock``, ``FormulaLock``, and optional ``ProseLock``
        (:func:`verify_v150_markdown_locks`)
"""

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass
from typing import Any

from uzhi_ocr_luma.prose_rejoin_v2 import (
    extract_display_formulas_verbatim,
    extract_tables_verbatim,
)
from uzhi_ocr_luma.zero_lora_v14plus_refiner import strip_tables_and_display_formulas

try:
    import cv2  # type: ignore[import-not-found]
    import numpy as np
except Exception:  # pragma: no cover - optional hybrid extra
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

_TR_BLOCK_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_CELL_BLOCK_RE = re.compile(r"<(td|th)\b([^>]*)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_ATTR_INT_RE = re.compile(r"""\b(rowspan|colspan)\s*=\s*(?:"(\d+)"|'(\d+)'|(\d+))""", re.IGNORECASE)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")
_UNICODE_MATH_PUNCT_MAP: dict[str, str] = {
    "，": ",",
    "；": ";",
    "：": ":",
    "（": "(",
    "）": ")",
    "【": "[",
    "】": "]",
    "−": "-",
    "–": "-",
    "—": "-",
    "×": r"\times ",
    "÷": r"\div ",
    "≤": r"\le ",
    "≥": r"\ge ",
    "≠": r"\ne ",
    "≈": r"\approx ",
    "∞": r"\infty ",
}
_DELIM_SIZE_SLASH_RE = re.compile(r"\\(?:big|Big|bigg|Bigg)[lr]?(?=\s|$)")


# ---------------------------------------------------------------------------
# Typed Decision Records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RotatedTableDetection:
    """Pure-CPU morphological detection result for 90°/270° sideways tables."""

    width: int
    height: int
    aspect_h_over_w: float
    cc_merge_ratio: float
    proj_ratio: float
    is_rot90_candidate: bool


@dataclass(frozen=True)
class V150GateDecision:
    """Decision record for pure-physics zero-LoRA visual acceptance gates."""

    accepted: bool
    reason: str
    details: dict[str, Any]


# ---------------------------------------------------------------------------
# Table Pillar: P4_ROTATED_90_UPRIGHT & Rowspan-Aware DOM Geometry
# ---------------------------------------------------------------------------
def detect_rotated_90_table_crop(
    crop_rgb: Any,
    *,
    min_cc_merge_ratio: float = 1.60,
    min_aspect_h_over_w: float = 1.25,
) -> RotatedTableDetection:
    """100% pure-CPU zero-GT physical detector for 90°/270° sideways rotated tables.

    Removes long horizontal/vertical table rulings via morphological opening, then compares
    connected-component counts after ``9x1`` horizontal vs ``1x9`` vertical dilation:
      - Upright text: horizontal dilation merges characters into words (``n_h << n_v``).
      - Sideways 90°/270° text: vertical dilation merges characters into words
        (``cc_merge_ratio = n_h / n_v >= 1.60``).
    """
    if cv2 is None or np is None:
        return RotatedTableDetection(0, 0, 0.0, 0.0, 0.0, False)

    arr: Any
    if hasattr(crop_rgb, "convert"):
        arr = np.asarray(crop_rgb.convert("L"), dtype=np.uint8)
    else:
        raw = np.asarray(crop_rgb)
        if raw.ndim == 3:
            arr = cv2.cvtColor(raw.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            arr = raw.astype(np.uint8)

    if arr.ndim != 2:
        return RotatedTableDetection(0, 0, 0.0, 0.0, 0.0, False)

    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < 80 or w < 80:
        return RotatedTableDetection(w, h, 0.0, 0.0, 0.0, False)

    stride = max(1, max(h, w) // 900)
    gray = arr[::stride, ::stride]
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, bw.shape[1] // 4), 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, bw.shape[0] // 4)))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kh)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kv)
    text_bw = cv2.subtract(bw, cv2.bitwise_or(h_lines, v_lines))

    k_hd = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    k_vd = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
    n_h, _ = cv2.connectedComponents(cv2.dilate(text_bw, k_hd))
    n_v, _ = cv2.connectedComponents(cv2.dilate(text_bw, k_vd))
    cc_merge_ratio = float(n_h) / float(max(1, n_v))

    row_p = text_bw.mean(axis=1).astype(np.float64)
    col_p = text_bw.mean(axis=0).astype(np.float64)
    var_h = float(np.var(row_p)) / max(1e-6, float(np.mean(row_p)) ** 2)
    var_v = float(np.var(col_p)) / max(1e-6, float(np.mean(col_p)) ** 2)
    proj_ratio = var_v / max(1e-6, var_h)
    aspect_hw = float(h) / float(max(1, w))

    is_cand = (cc_merge_ratio >= min_cc_merge_ratio) and (aspect_hw >= min_aspect_h_over_w)
    return RotatedTableDetection(
        width=w,
        height=h,
        aspect_h_over_w=round(aspect_hw, 4),
        cc_merge_ratio=round(cc_merge_ratio, 4),
        proj_ratio=round(proj_ratio, 4),
        is_rot90_candidate=is_cand,
    )


_TRIVIAL_SCRIPT_MATH_RE = re.compile(
    r"\$\s*[_^]\s*(?:\{[A-Za-z0-9+\-,]{1,4}\}|[A-Za-z0-9])\s*\$"
)
_CELL_MATH_WRAP_RE = re.compile(
    r"\\(?:mathrm|text|textbf|mathit|mathbf|operatorname)\s*\{([^{}]*)\}"
)
_CELL_MATH_SYM_MAP: tuple[tuple[str, str], ...] = (
    (r"\uparrow", "↑"),
    (r"\downarrow", "↓"),
    (r"\leftrightarrow", "↔"),
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\to", "→"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\times", "×"),
    (r"\div", "÷"),
    (r"\cdot", "·"),
    (r"\leqslant", "≤"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geqslant", "≥"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\ne", "≠"),
    (r"\approx", "≈"),
    (r"\sim", "~"),
    (r"\infty", "∞"),
    (r"\circ", "°"),
    (r"\ast", "*"),
    (r"\star", "*"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\epsilon", "ε"),
    (r"\kappa", "κ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\nu", "ν"),
    (r"\pi", "π"),
    (r"\rho", "ρ"),
    (r"\sigma", "σ"),
    (r"\tau", "τ"),
    (r"\phi", "φ"),
    (r"\varphi", "φ"),
    (r"\chi", "χ"),
    (r"\psi", "ψ"),
    (r"\omega", "ω"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\Omega", "Ω"),
    (r"\Gamma", "Γ"),
)


def _cell_math_plain_signature(cell_inner: str) -> str:
    """Normalize cell inner HTML into a canonical plain-text signature for exact math restoration."""
    s = html_lib.unescape(_TAG_STRIP_RE.sub("", cell_inner)).replace("$", "")
    for _ in range(3):
        s2 = _CELL_MATH_WRAP_RE.sub(r"\1", s)
        if s2 == s:
            break
        s = s2
    for tex_sym, uni_sym in _CELL_MATH_SYM_MAP:
        if tex_sym in s:
            s = s.replace(tex_sym, uni_sym)
    for noise in (r"\left", r"\right", r"\,", r"\;", r"\!"):
        if noise in s:
            s = s.replace(noise, "")
    return re.sub(r"[\^_\{\}\s]+", "", s)


def restore_v1_cell_math_formatting(v1_html: str, cand_html: str) -> str:
    """Restore exact inline ``$...$`` cell markup from ``v1_html`` onto matching plain cells.

    Applies strictly when a cell in ``cand_html`` lacks ``$`` delimiters and its normalized
    plain-text signature uniquely matches a ``$``-bearing cell in ``v1_html``. Pure CPU,
    deterministic, and strictly idempotent.
    """
    if not v1_html or not cand_html or "$" not in v1_html:
        return cand_html
    sig_map: dict[str, set[str]] = {}
    for _, _, inner in _CELL_BLOCK_RE.findall(v1_html):
        if "$" not in inner:
            continue
        sig = _cell_math_plain_signature(inner)
        if sig:
            sig_map.setdefault(sig, set()).add(inner.strip())
    unique_map = {k: next(iter(vals)) for k, vals in sig_map.items() if len(vals) == 1}
    if not unique_map:
        return cand_html

    def _replace_cell(m: re.Match[str]) -> str:
        tag, attrs, inner = m.group(1), m.group(2), m.group(3)
        if "$" in inner:
            return m.group(0)
        sig = _cell_math_plain_signature(inner)
        restored = unique_map.get(sig)
        if restored is None:
            return m.group(0)
        return f"<{tag}{attrs}>{restored}</{tag}>"

    return _CELL_BLOCK_RE.sub(_replace_cell, cand_html)


def has_severe_latex_strip(
    orig_html: str,
    cand_html: str,
    *,
    ignore_trivial_scripts: bool = False,
) -> bool:
    """Detect severe stripping of inline LaTeX ``$`` delimiters inside table cells.

    When ``ignore_trivial_scripts=True`` (used for 90°-rotated upright table rescues),
    bare subscript/superscript footnote markers such as ``$_{50}$`` or ``$^{a}$``
    containing zero LaTeX commands or math operators are excluded from the strip count.
    """
    orig_s = _TRIVIAL_SCRIPT_MATH_RE.sub("", orig_html) if ignore_trivial_scripts else orig_html
    cand_s = _TRIVIAL_SCRIPT_MATH_RE.sub("", cand_html) if ignore_trivial_scripts else cand_html
    orig_dollars = orig_s.count("$")
    cand_dollars = cand_s.count("$")
    return orig_dollars >= 4 and cand_dollars < 0.5 * orig_dollars


def compute_rowspan_aware_row_widths(table_html: str) -> list[int]:
    """Compute true HTML5 occupancy-grid column width of each ``<tr>`` accounting for ``rowspan``/``colspan``."""
    rows = _TR_BLOCK_RE.findall(table_html or "")
    if not rows:
        return []
    occupied: dict[tuple[int, int], bool] = {}
    widths: list[int] = []
    for r_idx, row_inner in enumerate(rows):
        cells = _CELL_BLOCK_RE.findall(row_inner)
        c_idx = 0
        max_col = 0
        for _, attrs, _ in cells:
            while occupied.get((r_idx, c_idx), False):
                c_idx += 1
            rspan = 1
            cspan = 1
            for m in _ATTR_INT_RE.finditer(attrs):
                val = int(m.group(2) or m.group(3) or m.group(4) or "1")
                if m.group(1).lower() == "rowspan":
                    rspan = max(1, min(val, 200))
                else:
                    cspan = max(1, min(val, 200))
            for dr in range(rspan):
                for dc in range(cspan):
                    occupied[(r_idx + dr, c_idx + dc)] = True
            c_idx += cspan
            if c_idx > max_col:
                max_col = c_idx
        while occupied.get((r_idx, max_col), False):
            max_col += 1
        widths.append(max_col)
    return widths


def _extract_table_rows_text(table_html: str) -> list[list[str]]:
    rows_out: list[list[str]] = []
    for row_inner in _TR_BLOCK_RE.findall(table_html or ""):
        cells: list[str] = []
        for _, _, inner in _CELL_BLOCK_RE.findall(row_inner):
            txt = html_lib.unescape(_TAG_STRIP_RE.sub(" ", inner))
            cells.append(" ".join(txt.split()))
        if cells:
            rows_out.append(cells)
    return rows_out


def evaluate_v150_p4_upright_breakthrough(
    *,
    v1_rb: float,
    cand_rb: float,
    v1_topo: float,
    delta_topo: float,
    orig_cols: int,
    cand_cols: int,
    delta_empty_cells: int,
    num_pres: float,
    tok_f1: float,
    v1_struct_factor: float = 1.0,
    cand_struct_factor: float = 1.0,
    cand_span_balance_ok: bool = True,
    cand_col_collapse: bool = False,
) -> V150GateDecision:
    """Evaluate ``ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH`` on upright-rotated tables.

    Requires massive double-positive visual verification on the upright crop alongside
    genuine structural correction (column count change + empty-cell reduction).
    """
    raw_rb_delta = round((cand_rb / max(0.5, cand_struct_factor)) - (v1_rb / max(0.5, v1_struct_factor)), 6)
    details = {
        "v1_rb": v1_rb,
        "cand_rb": cand_rb,
        "v1_topo": v1_topo,
        "raw_rb_delta": raw_rb_delta,
        "delta_topo": delta_topo,
        "orig_cols": orig_cols,
        "cand_cols": cand_cols,
        "delta_empty_cells": delta_empty_cells,
        "num_pres": num_pres,
        "tok_f1": tok_f1,
    }
    if not cand_span_balance_ok or cand_col_collapse:
        return V150GateDecision(False, "reject_v150_p4_dom_integrity", details)
    visual_ok = (raw_rb_delta >= 0.080 and delta_topo >= 0.070) or (
        raw_rb_delta >= 0.100 and delta_topo >= 0.020 and delta_empty_cells <= -10
    )
    ok = (
        v1_rb < 0.50
        and v1_topo < 0.50
        and cand_cols != orig_cols
        and delta_empty_cells <= -5
        and num_pres >= 0.80
        and tok_f1 >= 0.65
        and visual_ok
        and cand_rb >= 0.48
    )
    if ok:
        return V150GateDecision(True, "ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH", details)
    return V150GateDecision(False, "reject_v150_p4_below_breakthrough", details)


def evaluate_v149_visual_uncollapse(
    *,
    orig_tr: int,
    cand_tr: int,
    v1_col_collapse: bool,
    cand_col_collapse: bool,
    raw_rb_delta: float,
    delta_topo: float,
    char_pres: float,
    num_pres: float,
    cand_rb: float,
) -> V150GateDecision:
    """Evaluate ``V149_G2_A2_VISUAL_UNCOLLAPSE`` locked strictly to ``cand_tr == orig_tr``.

    Pure horizontal column un-collapse with zero row-shifting (blocks row-shift traps
    while preserving genuine horizontal un-collapse wins).
    """
    details = {
        "orig_tr": orig_tr,
        "cand_tr": cand_tr,
        "fixed_col_collapse": v1_col_collapse and not cand_col_collapse,
        "raw_rb_delta": raw_rb_delta,
        "delta_topo": delta_topo,
        "char_pres": char_pres,
        "num_pres": num_pres,
        "cand_rb": cand_rb,
    }
    if cand_tr != orig_tr:
        return V150GateDecision(False, "reject_v149_uncollapse_row_shift", details)
    ok = (
        v1_col_collapse
        and not cand_col_collapse
        and raw_rb_delta >= 0.020
        and delta_topo >= 0.025
        and char_pres >= 0.90
        and num_pres >= 0.95
        and cand_rb >= 0.45
    )
    if ok:
        return V150GateDecision(True, "ACCEPT_V149_G2_A2_VISUAL_UNCOLLAPSE", details)
    return V150GateDecision(False, "reject_v149_uncollapse_below_gate", details)


def evaluate_v149c_header_row_recovery(
    *,
    n_agree: int,
    orig_tr: int,
    cand_tr: int,
    orig_cols: int,
    cand_cols: int,
    orig_blank_rows: int,
    cand_blank_rows: int,
    orig_spans: int,
    cand_spans: int,
    char_pres: float,
    num_pres: float,
    vis_char_delta: int,
    raw_rb_delta: float,
    delta_topo: float,
    cand_rb: float,
    added_row_nonempty_counts: list[int],
) -> V150GateDecision:
    """Evaluate ``ACCEPT_V149c_HEADER_ROW_RECOVERY`` (multi-view missing header row recovery).

    Requires >=3 independent views agreeing on exact ``orig_tr + 1`` rows, preserved column
    count and spans, zero added blank rows, >=2 non-empty cells in the added row (blocking
    single-cell caption banners), and strong double-positive Render-Back + Topology gain.
    """
    details = {
        "n_agree": n_agree,
        "orig_tr": orig_tr,
        "cand_tr": cand_tr,
        "orig_cols": orig_cols,
        "cand_cols": cand_cols,
        "raw_rb_delta": raw_rb_delta,
        "delta_topo": delta_topo,
        "added_row_nonempty_counts": list(added_row_nonempty_counts),
    }
    ok = (
        n_agree >= 3
        and cand_tr == orig_tr + 1
        and cand_cols == orig_cols
        and cand_blank_rows <= orig_blank_rows
        and cand_spans >= orig_spans
        and char_pres >= 0.97
        and num_pres >= 0.99
        and vis_char_delta >= 4
        and raw_rb_delta >= 0.020
        and delta_topo >= 0.030
        and cand_rb >= 0.45
        and bool(added_row_nonempty_counts)
        and min(added_row_nonempty_counts) >= 2
    )
    if ok:
        return V150GateDecision(True, "ACCEPT_V149c_HEADER_ROW_RECOVERY", details)
    return V150GateDecision(False, "reject_v149c_header_row_recovery", details)


def replace_detabulated_compact_grid_in_markdown(
    md_text: str,
    candidate_table_html: str,
    *,
    min_cols: int = 3,
    min_rows: int = 3,
    max_rows: int = 25,
    min_nonempty_cells: int = 8,
    min_nonempty_ratio: float = 0.50,
    max_median_cell_len: int = 8,
    max_p90_cell_len: int = 12,
    min_row_recall: float = 0.90,
    min_row_precision: float = 0.85,
    min_overall_recall: float = 0.95,
) -> tuple[str, V150GateDecision]:
    """Replace an exact contiguous ``N``-line de-tabulated compact prose grid with ``<table>``.

    Enforces 100% byte-exact ``FormulaLock`` and never modifies existing ``<table>`` blocks.
    """
    rows = _extract_table_rows_text(candidate_table_html)
    num_rows = len(rows)
    if num_rows < min_rows or num_rows > max_rows:
        return md_text, V150GateDecision(False, "reject_grid_row_bounds", {"num_rows": num_rows})

    col_counts = [len(r) for r in rows]
    mode_cols = max(set(col_counts), key=col_counts.count)
    all_cells = [c for r in rows for c in r]
    nonempty = [c for c in all_cells if c]
    if mode_cols < min_cols or len(nonempty) < min_nonempty_cells:
        return md_text, V150GateDecision(
            False,
            "reject_grid_compactness",
            {"mode_cols": mode_cols, "nonempty_cells": len(nonempty)},
        )
    ne_ratio = len(nonempty) / max(1, len(all_cells))
    lens = sorted(len(c) for c in nonempty)
    med_len = lens[len(lens) // 2]
    p90_len = lens[min(len(lens) - 1, int(0.9 * (len(lens) - 1)))]
    if ne_ratio < min_nonempty_ratio or med_len > max_median_cell_len or p90_len > max_p90_cell_len:
        return md_text, V150GateDecision(
            False,
            "reject_grid_cell_length",
            {"ne_ratio": round(ne_ratio, 4), "med_len": med_len, "p90_len": p90_len},
        )

    row_token_sets = [[t.lower() for t in _TOKEN_RE.findall(" ".join(r))] for r in rows]
    all_table_tokens = [t for rt in row_token_sets for t in rt]
    if not all_table_tokens:
        return md_text, V150GateDecision(False, "reject_grid_no_tokens", {})

    lines = md_text.splitlines(keepends=True)
    # Build line-level locked mask (skip lines inside <table> or $$...$$)
    locked = [False] * len(lines)
    in_tbl = False
    in_fm = False
    for idx, line in enumerate(lines):
        low = line.lower()
        if "<table" in low:
            in_tbl = True
        if "$$" in line:
            if line.count("$$") % 2 == 1:
                in_fm = not in_fm
            locked[idx] = True
        if in_tbl or in_fm:
            locked[idx] = True
        if "</table>" in low:
            in_tbl = False

    nonempty_line_indices = [i for i, ln in enumerate(lines) if ln.strip() and not locked[i]]
    orig_formulas = extract_display_formulas_verbatim(md_text)

    for start_pos in range(0, len(nonempty_line_indices) - num_rows + 1):
        span_line_idxs = nonempty_line_indices[start_pos : start_pos + num_rows]
        # Must be contiguous (allow at most single blank lines between rows, zero locked lines inside)
        lo, hi = span_line_idxs[0], span_line_idxs[-1]
        if any(locked[k] for k in range(lo, hi + 1)):
            continue
        if (hi - lo + 1) > num_rows * 2:
            continue

        row_ok = True
        matched_toks = 0
        for r_i, line_idx in enumerate(span_line_idxs):
            line_toks = [t.lower() for t in _TOKEN_RE.findall(lines[line_idx])]
            t_toks = row_token_sets[r_i]
            if not t_toks or not line_toks:
                row_ok = False
                break
            t_set = set(t_toks)
            l_set = set(line_toks)
            inter = len(t_set & l_set)
            rec = inter / len(t_set)
            prec = inter / len(l_set)
            if rec < min_row_recall or prec < min_row_precision:
                row_ok = False
                break
            matched_toks += sum(1 for t in t_toks if t in l_set)
        if not row_ok:
            continue

        overall_rec = matched_toks / len(all_table_tokens)
        if overall_rec < min_overall_recall:
            continue

        trailing = "\n" if lines[hi].endswith("\n") else ""
        new_lines = lines[:lo] + [candidate_table_html.strip() + trailing] + lines[hi + 1 :]
        out_md = "".join(new_lines)
        if extract_display_formulas_verbatim(out_md) != orig_formulas:
            return md_text, V150GateDecision(False, "veto_formula_lock", {})
        return out_md, V150GateDecision(
            True,
            "ACCEPT_V149c_DETABULATED_COMPACT_GRID_REPLACE",
            {
                "num_rows": num_rows,
                "mode_cols": mode_cols,
                "overall_recall": round(overall_rec, 4),
                "line_span": [lo, hi],
            },
        )

    return md_text, V150GateDecision(False, "reject_grid_no_contiguous_prose_match", {})


# ---------------------------------------------------------------------------
# Formula Pillar: Adaptive Height Padding, Minimal Stage-A Heal & \quad Lock
# ---------------------------------------------------------------------------
def compute_adaptive_formula_pad(box_h: int | float, *, min_pad: int = 2, max_pad: int = 10, ratio: float = 0.12) -> int:
    """Height-proportional vertical crop padding eliminating adjacent-line bleed on tight formulas."""
    return min(max_pad, max(min_pad, round(ratio * float(box_h))))


def heal_vlm_latex_syntax_minimal(latex: str) -> str:
    """Minimal deterministic syntax healing for VLM formula drafts before pdflatex verification."""
    out = (latex or "").strip()
    for ch, repl in _UNICODE_MATH_PUNCT_MAP.items():
        if ch in out:
            out = out.replace(ch, repl)
    out = _DELIM_SIZE_SLASH_RE.sub("", out)
    chars: list[str] = []
    depth = 0
    i = 0
    n = len(out)
    while i < n:
        if out[i] == "\\" and i + 1 < n:
            chars.append(out[i : i + 2])
            i += 2
            continue
        if out[i] == "{":
            depth += 1
            chars.append("{")
        elif out[i] == "}":
            if depth > 0:
                depth -= 1
                chars.append("}")
        else:
            chars.append(out[i])
        i += 1
    if depth > 0:
        chars.append("}" * depth)
    return "".join(chars).strip()


def check_suspicious_quad_ops_resolved(orig_latex: str, cand_latex: str) -> bool:
    """True ONLY when candidate genuinely reduces ``\\quad`` occurrences (blocks whitespace-only tricks)."""
    return cand_latex.count(r"\quad") < orig_latex.count(r"\quad")


# ---------------------------------------------------------------------------
# Universal Lock Verifier
# ---------------------------------------------------------------------------
def verify_v150_markdown_locks(
    orig_md: str,
    new_md: str,
    *,
    lock_tables: bool = True,
    lock_formulas: bool = True,
    lock_prose: bool = False,
) -> tuple[bool, str]:
    """Verify byte-exact ``TableLock``, ``FormulaLock``, and optional ``ProseLock``."""
    if lock_tables and extract_tables_verbatim(new_md) != extract_tables_verbatim(orig_md):
        return False, "table_lock_violated"
    if lock_formulas and extract_display_formulas_verbatim(new_md) != extract_display_formulas_verbatim(orig_md):
        return False, "formula_lock_violated"
    if lock_prose and strip_tables_and_display_formulas(new_md) != strip_tables_and_display_formulas(orig_md):
        return False, "prose_lock_violated"
    return True, "ok"


__all__ = [
    "RotatedTableDetection",
    "V150GateDecision",
    "check_suspicious_quad_ops_resolved",
    "compute_adaptive_formula_pad",
    "compute_rowspan_aware_row_widths",
    "detect_rotated_90_table_crop",
    "evaluate_v149_visual_uncollapse",
    "evaluate_v149c_header_row_recovery",
    "evaluate_v150_p4_upright_breakthrough",
    "has_severe_latex_strip",
    "heal_vlm_latex_syntax_minimal",
    "replace_detabulated_compact_grid_in_markdown",
    "restore_v1_cell_math_formatting",
    "verify_v150_markdown_locks",
]
