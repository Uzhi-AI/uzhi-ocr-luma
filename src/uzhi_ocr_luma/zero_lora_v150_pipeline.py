"""Live Online Zero-LoRA General-Purpose Visual Self-Verification Pipeline.

100% single-weight compatible (zero extra LoRAs, zero external research-dir imports,
zero C-class narrow rules, zero dataset/filename/GT heuristics). Orchestrates the
verified general-purpose visual refinement stages directly inside
``AdaptiveHybrid1p5Engine``:

  * **Stage 3 (Multi-Scale Table & Formula Consensus)**:
      - Live Multi-Scale Zero-LoRA Table Consensus (``evaluate_zero_lora_v14plus_table_consensus``)
      - Live 4-View Cross-Modal Display Formula MBR (``apply_multiview_formula_mbr_to_markdown``)
  * **Stage 4A (`P4_ROT90`)**:
      - Pure-CPU 90°/270° rotated table detection + 0-VLM orientation confirmation +
        4-view upright Render-Back/Topology breakthrough rescue
        (``ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH``)
  * **Stage 4B (Uncapped `W1` Direct Unlock + `Best-of-4` Render-Back + General Physical Table Rescue)**:
      - De-tabulated compact grid missing-table in-place recovery
        (``replace_detabulated_compact_grid_in_markdown``) when high-confidence layout
        tables exceed Stage-1 ``<table>`` count under 100% FormulaLock + existing-TableLock
      - Full-page uncapped all-suspicious-tables Best-of-4 diverse multi-view rescue with
        strict ``G1..G7`` zero-regression guards, ``W1`` direct unlock, row-locked horizontal
        column un-collapse (``evaluate_v149_visual_uncollapse``), 3-view consensus missing
        header-row recovery (``evaluate_v149c_header_row_recovery``), and ``P1_GIANT_ROW_CHUNK``
        fallback for giant high-res tables
  * **Stage 4C (`pdflatex` Compile Repair + Render-Back Display Formula Visual Rescue)**:
      - Zero-VLM Stage-A ``pdflatex`` compile repair (``ACCEPT_V147_PDFLATEX_COMPILE_REPAIR``)
      - Adaptive-pad Best-of-3 visual formula re-read with ``G4A..G4E`` zero-regression locks
        and graceful no-op fallback if ``pdflatex`` is absent

Every table/formula mutation is strictly verified by ``verify_v150_markdown_locks``.
"""

from __future__ import annotations

import asyncio
import collections
import difflib
import inspect
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

from uzhi_ocr_luma.broadsheet_strips_p2 import (
    DEFAULT_P2_MIN_BODY_BLOCKS,
    DEFAULT_P2_MIN_CHARS,
    DEFAULT_P2_MIN_STRIPS,
    SemanticStrip,
    build_broadsheet_strips,
    render_masked_strip_image,
    should_trigger_broadsheet_strips,
    stitch_strip_markdowns,
)
from uzhi_ocr_luma.config import PDFIUM_RENDER_LOCK
from uzhi_ocr_luma.financial_table_fastpath import (
    detect_decimal_separator_anomalies,
    is_benign_financial_section_table,
)
from uzhi_ocr_luma.financial_table_refinement import (
    ParallelStripeOptions,
    PreRescueContext,
    RowBandRefineOptions,
    try_financial_table_prerescue,
)
from uzhi_ocr_luma.formula_mbr_consensus import (
    DEFAULT_FORMULA_MBR_CONFIG,
    apply_multiview_formula_mbr_to_markdown,
    extract_display_formulas,
)
from uzhi_ocr_luma.pathb_hygiene import repair_spilling_rowspan_html
from uzhi_ocr_luma.prose_rejoin_v2 import (
    extract_display_formulas_verbatim,
    extract_tables_verbatim,
)
from uzhi_ocr_luma.render_back_table_verifier import (
    CELLMATH_TABLE_PROMPT,
    score_table_candidates_batch,
    score_table_visual_alignment,
    table_needs_cellmath_view,
)
from uzhi_ocr_luma.table_multitable_pairing import (
    TABLE_TOKEN_RE,
    block_aabb_and_conf,
    collect_bipartite_candidate_table_blocks,
    dedup_overlapping_table_blocks,
    extract_table_tokens,
    insert_omitted_tables_preserving_locks,
    pair_residual_truncated_spans,
    resolve_table_layout_pairs,
    should_accept_omitted_layout_table,
    solve_bipartite_table_matching,
    strip_leaked_caption_row0,
)
from uzhi_ocr_luma.table_paradigm_prover import audit_single_table_neuro_symbolic
from uzhi_ocr_luma.visual_diff_table_refiner import (
    VISUAL_DIFF_PROMPT_TEMPLATE,
    call_visual_diff_vllm_async,
    canonicalize_html_tables,
    compose_vertical_visual_diff_image,
    crop_table_safe,
    detect_table_structural_defects,
    validate_refined_table_html_with_reason,
)
from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
    NUM_TOKEN_RE,
    TABLE_RE,
    ZeroLoraTableRecord,
    _cell_visible_text,
    _parse_table_dom_lossless,
    _visible_text_latex_invariant,
    analyze_table_html_dom,
    apply_span_locked_refinement,
    check_zero_lora_table_safety,
    compute_table_observable_metrics,
    evaluate_zero_lora_v14plus_table_consensus,
    extract_locked_spans,
    has_table_repetition_loop_pure,
    is_strictly_balanced_latex_pure,
    normalize_display_formula_p9c,
    normalize_table_html_p9c,
)
from uzhi_ocr_luma.zero_lora_v150_weapons import (
    check_suspicious_quad_ops_resolved,
    compute_adaptive_formula_pad,
    compute_rowspan_aware_row_widths,
    detect_rotated_90_table_crop,
    evaluate_v149_visual_uncollapse,
    evaluate_v149c_header_row_recovery,
    evaluate_v150_p4_upright_breakthrough,
    has_severe_latex_strip,
    heal_vlm_latex_syntax_minimal,
    replace_detabulated_compact_grid_in_markdown,
    restore_v1_cell_math_formatting,
    verify_v150_markdown_locks,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional hybrid extra
    np = None  # type: ignore[assignment]

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional hybrid extra
    cv2 = None  # type: ignore[assignment]

try:
    import pypdfium2 as pdfium  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - core dep normally present
    pdfium = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# General VLM Prompts (Zero Corpus / Domain Hardcoding)
# ---------------------------------------------------------------------------

TABLE_CROP_PROMPT = (
    "Parse the table in this cropped image into a single valid HTML <table>...</table> "
    "preserving every row, column, header, colspan, rowspan, inline LaTeX formula, and exact visible text. "
    "Output only the HTML table."
)

TABLE_EXPLICIT_PROMPT = (
    "Extract the table in this image as a single valid HTML <table>...</table> "
    "preserving all rows, columns, headers, merged cells, and exact visible text. "
    "Output only the HTML table."
)

TILE_TABLE_PROMPT = (
    "Extract every table visible in this document crop as clean HTML <table>...</table>. "
    "Output each complete table clearly. If no table is present, output NONE."
)

STRICT_FORMULA_PROMPT = (
    "Transcribe ONLY the single mathematical formula centered in this tightly cropped image into "
    "valid LaTeX wrapped in $$...$$. Preserve EVERY symbol, minus sign (-), plus sign (+), small "
    "subscript/superscript, Greek letter, fraction, array/matrix row and column, and every bracket "
    "or parenthesis verbatim. Never replace minus signs with spaces or \\quad, ignore any clipped "
    "edge pixels from other lines, and output ONLY $$...$$."
)

DETAIL_FORMULA_PROMPT = (
    "Read this high-resolution zoomed mathematical formula crop carefully and transcribe ONLY this "
    "formula verbatim as valid LaTeX inside $$...$$. Pay special attention to subtle subscripts, "
    "superscripts, Greek letters, minus signs (-), arrows/operators, and distinguishing horizontal "
    "rules in array tables (\\begin{array}) from fractions (\\frac). Output ONLY $$...$$."
)

_FORMULA_TEX_TEMPLATE = r"""
\documentclass[12pt]{article}
\usepackage[landscape]{geometry}
\geometry{a4paper,scale=0.98}
\pagestyle{empty}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{upgreek}
\usepackage{amssymb}
\usepackage{xcolor}
\begin{document}
\begin{displaymath}
%s
\end{displaymath}
\end{document}
"""

_FORMULA_TEX_TEMPLATE_ZH = r"""
\documentclass[12pt]{article}
\usepackage[landscape]{geometry}
\geometry{a4paper,scale=0.98}
\pagestyle{empty}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{upgreek}
\usepackage{CJK}
\usepackage{amssymb}
\usepackage{xcolor}
\begin{document}
\begin{CJK}{UTF8}{gkai}
\begin{displaymath}
%s
\end{displaymath}
\end{CJK}
\end{document}
"""

_TOKEN_RE = TABLE_TOKEN_RE
_TR_BLOCK_RE = re.compile(r"<tr\b[^>]*>[\s\S]*?</tr>", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_ALIGN_ENV_RE = re.compile(r"\\begin\{(split|align|alignedat|alignat|eqnarray)\*?\}(.+?)\\end\{\1\*?\}", re.DOTALL)
_VIS_TOK_RE = re.compile(
    r"\\begin\{[A-Za-z*]+\}(?:\{[^{}]*\})?|\\end\{[A-Za-z*]+\}|\\[A-Za-z]+\*?|\\.|[\u4e00-\u9fff]|[A-Za-z0-9]|[^\s]"
)
_IGNORED_LAYOUT_TOKS: frozenset[str] = frozenset(
    {
        "{",
        "}",
        r"\quad",
        r"\qquad",
        r"\,",
        r"\;",
        r"\:",
        r"\!",
        r"\ ",
        r"\left",
        r"\right",
        r"\big",
        r"\Big",
        r"\bigg",
        r"\Bigg",
        r"\bigl",
        r"\bigr",
        r"\Bigl",
        r"\Bigr",
        r"\displaystyle",
        r"\textstyle",
        r"\limits",
        r"\nolimits",
    }
)
_PROSE_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|textrm|textit|textbf|operatorname)\s*\{([^{}]*)\}")
_MATH_STOPWORDS: frozenset[str] = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "log",
        "ln",
        "exp",
        "lim",
        "sup",
        "inf",
        "max",
        "min",
        "det",
        "dim",
        "ker",
        "deg",
        "gcd",
        "mod",
        "hom",
        "div",
        "sgn",
        "arg",
        "id",
        "im",
        "re",
        "tr",
        "dx",
        "dy",
        "dt",
        "ds",
        "and",
        "for",
        "if",
        "or",
        "where",
        "with",
    }
)

VlmCallFn = Callable[..., str | Awaitable[str]]
TableVisualScorerFn = Callable[[Image.Image, str, Sequence[str]], list[dict[str, Any]]]
FormulaRendererFn = Callable[[str], tuple[bool, int, Any | None, list[str]]]

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Async VLM Sampling Adapter & Image Crop Helpers
# ---------------------------------------------------------------------------


def _vlm_accepts_sampling(vlm_fn: VlmCallFn) -> bool:
    try:
        sig = inspect.signature(vlm_fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "temperature" in params


async def invoke_vlm_view(
    vlm_fn: VlmCallFn,
    image: Image.Image,
    prompt: str,
    max_tokens: int,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> str:
    """Invoke VLM callable cleanly, forwarding sampling kwargs only when supported."""
    if _vlm_accepts_sampling(vlm_fn):
        res = vlm_fn(image, prompt, int(max_tokens), temperature=temperature, top_p=top_p)
    else:
        res = vlm_fn(image, prompt, int(max_tokens))
    if inspect.isawaitable(res):
        res = await res
    return str(res or "")


def _resize_capped(im: Image.Image, scale: float, *, max_pixels: int = 3_500_000) -> Image.Image:
    w, h = im.size
    if w <= 0 or h <= 0:
        return im.copy()
    eff = float(scale)
    if (w * eff) * (h * eff) > max_pixels:
        eff = math.sqrt(float(max_pixels) / float(max(1, w * h)))
    if 0.97 <= eff <= 1.03:
        return im.copy()
    return im.resize((max(28, int(round(w * eff))), max(28, int(round(h * eff)))), Image.Resampling.LANCZOS)


def _micro_deskew_and_gentle_clahe(rgb_im: Image.Image) -> Image.Image:
    """Gentle micro-deskew (0.5° <= |angle| <= 4.0°) + mild LAB-CLAHE (graceful no-op without cv2)."""
    if cv2 is None or np is None:
        return rgb_im.copy()
    arr = np.asarray(rgb_im.convert("RGB"), dtype=np.uint8)
    if arr.size == 0 or arr.shape[0] < 16 or arr.shape[1] < 16:
        return rgb_im.copy()
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=max(40, arr.shape[1] // 8),
        minLineLength=max(40, arr.shape[1] // 6),
        maxLineGap=12,
    )
    if lines is not None:
        raw_lines = np.asarray(lines)
        pts = raw_lines.reshape(-1, 4) if raw_lines.size >= 4 else np.empty((0, 4))
        angles = [
            math.degrees(math.atan2(float(ln[3] - ln[1]), float(ln[2] - ln[0])))
            for ln in pts
            if abs(float(ln[2] - ln[0])) >= 30.0
            and abs(math.degrees(math.atan2(float(ln[3] - ln[1]), float(ln[2] - ln[0])))) <= 4.5
        ]
        if len(angles) >= 3:
            med_ang = float(np.median(angles))
            if 0.5 <= abs(med_ang) <= 4.0:
                h, w = arr.shape[:2]
                mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), med_ang, 1.0)
                arr = np.asarray(
                    cv2.warpAffine(
                        arr,
                        mat,
                        (w, h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    ),
                    dtype=np.uint8,
                )
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enh = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(l_ch)
    return Image.fromarray(cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2RGB))


def _rotate_pil_direction(im: Image.Image, direction: str) -> Image.Image:
    if direction == "rot90_cw":
        return im.transpose(Image.Transpose.ROTATE_270)
    if direction == "rot90_ccw":
        return im.transpose(Image.Transpose.ROTATE_90)
    return im.copy()


def _pil_flat_pixels(im: Image.Image) -> list[Any]:
    getter = getattr(im, "get_flattened_data", None)
    return list(getter()) if callable(getter) else list(im.getdata())


def suppress_red_seal_rgb(img: Image.Image) -> tuple[Image.Image, float]:
    """Physics-based selective red-seal optical suppression v2 with black-under-red stroke recovery.

    Computes ``redness = R - max(G, B)`` in float32 and ``red_ratio = mean(redness > 30.0)``.
    For red pixels (``redness > 18.0``, ``mask = clip((redness - 18.0) / 32.0, 0.0, 1.0)``):
    estimates the red-stamp paper-background R level ``bg_r = clip(percentile(R[redness > 45], 80), 205, 252)``
    (fallback ``235.0``) and stretches ``[bg_r - 105.0, bg_r - 10.0]`` with gamma ``1.8`` into
    ``[20.0, 255.0]`` so red ink on white paper disappears cleanly while semi-opaque black text
    underneath red stamps regains crisp dark stroke contrast. Non-red pixels (``redness <= 18.0``)
    remain 100% untouched.
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return rgb.copy(), 0.0
    if np is not None:
        arr_u8 = np.asarray(rgb, dtype=np.uint8)
        r_i16 = arr_u8[..., 0].astype(np.int16)
        gb_max = np.maximum(arr_u8[..., 1], arr_u8[..., 2]).astype(np.int16)
        redness = r_i16 - gb_max
        red_ratio = float(np.mean(redness > 30))
        active = redness > 18
        if not np.any(active):
            return rgb.copy(), red_ratio
        strong_red = redness > 45
        if np.any(strong_red):
            bg_r = float(np.clip(np.percentile(arr_u8[..., 0][strong_red].astype(np.float32), 80.0), 205.0, 252.0))
        else:
            bg_r = 235.0
        lo = bg_r - 105.0
        hi = bg_r - 10.0
        r_act = arr_u8[..., 0][active].astype(np.float32)
        mask_act = np.minimum((redness[active].astype(np.float32) - 18.0) / 32.0, 1.0)
        t = np.clip((r_act - lo) / (hi - lo), 0.0, 1.0)
        r_rec = np.where(r_act >= hi, 255.0, 20.0 + (t**1.8) * 235.0)
        arr_act = arr_u8[active].astype(np.float32)
        m_col = mask_act[:, None]
        blended = np.clip(np.rint(arr_act * (1.0 - m_col) + r_rec[:, None] * m_col), 0.0, 255.0).astype(np.uint8)
        out = arr_u8.copy()
        out[active] = blended
        return Image.fromarray(out, mode="RGB"), red_ratio

    # Pure-PIL fallback when numpy is unavailable
    pixels = _pil_flat_pixels(rgb)
    if not pixels:
        return rgb.copy(), 0.0
    red_cnt = 0
    has_masked = False
    strong_red_rs: list[int] = []
    for pr, pg, pb in pixels:
        redness = float(pr - max(pg, pb))
        if redness > 30.0:
            red_cnt += 1
        if redness > 18.0:
            has_masked = True
        if redness > 45.0:
            strong_red_rs.append(int(pr))
    red_ratio = float(red_cnt) / float(len(pixels))
    if not has_masked:
        return rgb.copy(), red_ratio
    if strong_red_rs:
        strong_red_rs.sort()
        pos = 0.80 * float(len(strong_red_rs) - 1)
        i0 = int(math.floor(pos))
        i1 = min(len(strong_red_rs) - 1, i0 + 1)
        frac = pos - float(i0)
        p80 = float(strong_red_rs[i0]) * (1.0 - frac) + float(strong_red_rs[i1]) * frac
        bg_r = max(205.0, min(252.0, p80))
    else:
        bg_r = 235.0
    lo = bg_r - 105.0
    hi = bg_r - 10.0
    span = hi - lo
    out_pixels: list[tuple[int, int, int]] = []
    for pr, pg, pb in pixels:
        redness = float(pr - max(pg, pb))
        if redness <= 18.0:
            out_pixels.append((pr, pg, pb))
        else:
            m = min(1.0, (redness - 18.0) / 32.0)
            inv = 1.0 - m
            if float(pr) >= hi:
                r_rec = 255.0
            else:
                t_val = max(0.0, min(1.0, (float(pr) - lo) / span))
                r_rec = 20.0 + (t_val**1.8) * 235.0
            nr = max(0, min(255, int(round(pr * inv + r_rec * m))))
            ng = max(0, min(255, int(round(pg * inv + r_rec * m))))
            nb = max(0, min(255, int(round(pb * inv + r_rec * m))))
            out_pixels.append((nr, ng, nb))
    out_im = Image.new("RGB", (w, h))
    out_im.putdata(out_pixels)
    return out_im, red_ratio


def compute_laplacian_blur_var(img: Image.Image) -> float:
    """Compute grayscale Laplacian sharpness variance (cv2 with numpy/PIL fallbacks)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < 3 or h < 3:
        return 0.0
    if cv2 is not None and np is not None:
        arr = np.asarray(rgb, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if np is not None:
        gray_f = np.asarray(rgb.convert("L"), dtype=np.float64)
        lap = (
            gray_f[:-2, 1:-1]
            + gray_f[2:, 1:-1]
            + gray_f[1:-1, :-2]
            + gray_f[1:-1, 2:]
            - 4.0 * gray_f[1:-1, 1:-1]
        )
        return float(lap.var())
    gray_im = rgb.convert("L")
    pix = _pil_flat_pixels(gray_im)
    vals: list[float] = []
    for y in range(1, h - 1):
        row_off = y * w
        for x in range(1, w - 1):
            c = pix[row_off + x]
            v = (
                pix[row_off - w + x]
                + pix[row_off + w + x]
                + pix[row_off + x - 1]
                + pix[row_off + x + 1]
                - 4 * c
            )
            vals.append(float(v))
    if not vals:
        return 0.0
    mean_v = sum(vals) / len(vals)
    return sum((v - mean_v) ** 2 for v in vals) / len(vals)


INK_BLUR_VAR_THRESH: float = 800.0


def _dilate_bool_3x3_np(mask: Any) -> Any:
    """Pure-numpy 3x3 binary dilation (1-pixel Chebyshev expansion)."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    h, w = mask.shape
    return (
        p[0:h, 0:w]
        | p[0:h, 1 : w + 1]
        | p[0:h, 2 : w + 2]
        | p[1 : h + 1, 0:w]
        | p[1 : h + 1, 1 : w + 1]
        | p[1 : h + 1, 2 : w + 2]
        | p[2 : h + 2, 0:w]
        | p[2 : h + 2, 1 : w + 1]
        | p[2 : h + 2, 2 : w + 2]
    )


def compute_ink_laplacian_blur_var(img: Image.Image) -> float:
    """Compute ink-localized grayscale Laplacian sharpness variance (invariant to white margins).

    Identifies ink pixels (``gray < 225``; returns ``0.0`` if fewer than 20 ink pixels),
    dilates the ink mask by 2 pixels (5x5 neighborhood) so both strokes and their immediate
    ink-to-paper edge transitions are covered, and returns the 4-neighbor Laplacian variance
    strictly over that ink+edge ROI.
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < 3 or h < 3:
        return 0.0
    if cv2 is not None and np is not None:
        arr = np.asarray(rgb, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        ink_mask = (gray < 225).astype(np.uint8)
        if int(ink_mask.sum()) < 20:
            return 0.0
        edge_roi = cv2.dilate(ink_mask, np.ones((5, 5), dtype=np.uint8), iterations=1).astype(bool)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(np.var(lap[edge_roi]))
    if np is not None:
        gray_f = np.asarray(rgb.convert("L"), dtype=np.float64)
        ink_mask = gray_f < 225.0
        if int(np.sum(ink_mask)) < 20:
            return 0.0
        edge_roi = _dilate_bool_3x3_np(_dilate_bool_3x3_np(ink_mask))
        padded = np.pad(gray_f, 1, mode="reflect")
        lap = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * gray_f
        )
        return float(np.var(lap[edge_roi]))
    # Pure-PIL fallback when numpy is unavailable
    gray_im = rgb.convert("L")
    pix = _pil_flat_pixels(gray_im)
    ink_pts = [(idx % w, idx // w) for idx, v in enumerate(pix) if v < 225]
    if len(ink_pts) < 20:
        return 0.0
    roi = bytearray(w * h)
    for ix, iy in ink_pts:
        y0 = max(1, iy - 2)
        y1 = min(h - 2, iy + 2)
        x0 = max(1, ix - 2)
        x1 = min(w - 2, ix + 2)
        for y in range(y0, y1 + 1):
            row_off = y * w
            for x in range(x0, x1 + 1):
                roi[row_off + x] = 1
    vals: list[float] = []
    for y in range(1, h - 1):
        row_off = y * w
        for x in range(1, w - 1):
            if roi[row_off + x]:
                c = pix[row_off + x]
                v = (
                    pix[row_off - w + x]
                    + pix[row_off + w + x]
                    + pix[row_off + x - 1]
                    + pix[row_off + x + 1]
                    - 4 * c
                )
                vals.append(float(v))
    if not vals:
        return 0.0
    mean_v = sum(vals) / len(vals)
    return sum((v - mean_v) ** 2 for v in vals) / len(vals)


def _apply_gentle_unsharp_mask(
    img: Image.Image,
    *,
    sigma: float = 1.0,
    amount: float = 1.45,
) -> Image.Image:
    """Apply gentle Unsharp Mask (sigma=1.0, amount=1.45) to sharpen blurry decimals/commas."""
    rgb = img.convert("RGB")
    if rgb.width < 3 or rgb.height < 3:
        return rgb.copy()
    if cv2 is not None and np is not None:
        arr = np.asarray(rgb, dtype=np.float32)
        blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
        diff = arr - blurred
        active = np.abs(diff) >= 2.0
        sharpened = np.where(active, arr + float(amount) * diff, arr)
        out = np.clip(np.rint(sharpened), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")
    return rgb.filter(
        ImageFilter.UnsharpMask(
            radius=float(sigma),
            percent=max(1, int(round(float(amount) * 100.0))),
            threshold=2,
        )
    )


def sharpen_blurry_crop(
    img: Image.Image,
    blur_var_thresh: float = 280.0,
    *,
    sigma: float = 1.0,
    amount: float = 1.45,
    use_ink_metric: bool = False,
) -> tuple[Image.Image, float]:
    """Compute Laplacian variance (global or ink-localized) and apply gentle Unsharp Mask when below threshold."""
    rgb = img.convert("RGB")
    if use_ink_metric:
        blur_var = compute_ink_laplacian_blur_var(rgb)
        if ((blur_var > 1e-3) or (float(blur_var_thresh) > 1e6)) and (blur_var < float(blur_var_thresh)):
            return _apply_gentle_unsharp_mask(rgb, sigma=sigma, amount=amount), blur_var
        return rgb.copy(), blur_var
    blur_var = compute_laplacian_blur_var(rgb)
    if blur_var < float(blur_var_thresh):
        return _apply_gentle_unsharp_mask(rgb, sigma=sigma, amount=amount), blur_var
    return rgb.copy(), blur_var


def _bbox_overlaps_any(bbox: Sequence[int], boxes: Sequence[Sequence[int]]) -> bool:
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    for ob in boxes:
        ox1, oy1, ox2, oy2 = int(ob[0]), int(ob[1]), int(ob[2]), int(ob[3])
        if min(x2, ox2) > max(x1, ox1) and min(y2, oy2) > max(y1, oy1):
            return True
    return False


def _extract_seal_boxes(
    layout: Any | None,
    *,
    img_w: int,
    img_h: int,
    min_conf: float = 0.30,
) -> list[tuple[int, int, int, int]]:
    if layout is None or not hasattr(layout, "blocks_by_category"):
        return []
    seal_blks = layout.blocks_by_category("seal", min_conf=min_conf)
    return [blk.aabb(img_w, img_h) for blk in seal_blks]


def _max_contiguous_true_1d(flags: Sequence[bool] | Any) -> int:
    best = 0
    cur = 0
    for val in flags:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _box_mean_2d(mask_f: Any, ksize: int) -> Any:
    """Zero-padded k×k box filter mean (cv2 with bit-exact O(H·W) numpy integral-image fallback)."""
    if cv2 is not None:
        return cv2.boxFilter(mask_f, ddepth=-1, ksize=(ksize, ksize), normalize=True, borderType=cv2.BORDER_CONSTANT)
    pad = ksize // 2
    padded = np.pad(mask_f, ((pad + 1, pad), (pad + 1, pad)), mode="constant", constant_values=0.0)
    ii = padded.cumsum(axis=0).cumsum(axis=1)
    h, w = mask_f.shape
    box_sum = (
        ii[ksize : ksize + h, ksize : ksize + w]
        - ii[:h, ksize : ksize + w]
        - ii[ksize : ksize + h, :w]
        + ii[:h, :w]
    )
    return box_sum / float(ksize * ksize)


def detect_red_seal_in_crop(
    img: Image.Image,
    *,
    seal_overlap: bool = False,
    red_ratio_thresh: float = 0.008,
) -> tuple[bool, float, dict[str, Any]]:
    """Detect genuine stamped red seals while rejecting colored red table headers, rows, and banners.

    1. Computes ``redness = R - max(G, B)``, ``red_mask = redness > 30.0``, ``red_ratio = mean(red_mask)``.
    2. If ``seal_overlap`` is ``True`` (explicit layout ``seal`` overlap): returns ``True`` immediately.
    3. If ``red_ratio <= red_ratio_thresh``: returns ``False``.
    4. When ``seal_overlap`` is ``False``, applies three physics-based anti-colored-header guards:
       - Guard A (``excessive_red_fill``): ``red_ratio > 0.22`` (red-background poster/slide table).
       - Guard B (``solid_red_header_band`` / ``solid_red_header_col``): contiguous band of
         ``>= max(6, min(18, round(1.5% * H)))`` rows with ``row_red_frac >= 0.55`` (or analogous
         solid vertical red header column).
       - Guard C (``white_on_red_header_text``): DPI-normalized solid filled red interior
         (``solid_interior_frac >= 0.72``) combined with enclosed near-white foreground letters
         (``R,G,B >= 225``, ``local_red_5x5 >= 0.35`` and ``local_red_15x15 >= 0.50``,
         ``white_in_red_ratio >= 0.010`` and count ``>= 20``).
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return (
            bool(seal_overlap),
            0.0,
            {"reason": "seal_layout_overlap" if seal_overlap else "empty_image", "red_ratio": 0.0},
        )

    if np is not None:
        arr = np.asarray(rgb, dtype=np.float32)
        redness = arr[..., 0] - np.maximum(arr[..., 1], arr[..., 2])
        red_mask = redness > 30.0
        red_ratio = float(np.mean(red_mask))
        if seal_overlap:
            return True, red_ratio, {"reason": "seal_layout_overlap", "red_ratio": round(red_ratio, 6)}
        if red_ratio <= float(red_ratio_thresh):
            return False, red_ratio, {"reason": "below_red_ratio", "red_ratio": round(red_ratio, 6)}

        # Guard A: Excessive solid red coverage (red-background graphic/poster/slide table)
        if red_ratio > 0.22:
            return False, red_ratio, {"reason": "excessive_red_fill", "red_ratio": round(red_ratio, 6)}

        # Guard B: Solid horizontal red header band / colored row shading (+ vertical red header column)
        row_red_frac = np.mean(red_mask, axis=1)
        max_row_red_frac = float(row_red_frac.max()) if row_red_frac.size else 0.0
        min_band_rows = max(6, min(18, int(round(0.015 * float(h)))))
        max_row_run_55 = _max_contiguous_true_1d(row_red_frac >= 0.55)
        if max_row_run_55 >= min_band_rows:
            return (
                False,
                red_ratio,
                {
                    "reason": "solid_red_header_band",
                    "red_ratio": round(red_ratio, 6),
                    "max_row_red_frac": round(max_row_red_frac, 4),
                    "max_row_run_55": max_row_run_55,
                    "min_band_rows": min_band_rows,
                },
            )

        col_red_frac = np.mean(red_mask, axis=0)
        max_col_red_frac = float(col_red_frac.max()) if col_red_frac.size else 0.0
        min_band_cols = max(6, min(18, int(round(0.015 * float(w)))))
        max_col_run_55 = _max_contiguous_true_1d(col_red_frac >= 0.55)
        if max_col_run_55 >= min_band_cols:
            return (
                False,
                red_ratio,
                {
                    "reason": "solid_red_header_col",
                    "red_ratio": round(red_ratio, 6),
                    "max_row_red_frac": round(max_row_red_frac, 4),
                    "max_col_red_frac": round(max_col_red_frac, 4),
                    "max_col_run_55": max_col_run_55,
                    "min_band_cols": min_band_cols,
                },
            )

        # Guard C: White-on-red foreground text carved inside a solid filled red header/cell
        # Normalize long edge <= 1600px so 5x5 solidity and 15x15 enclosure remain DPI-invariant.
        if max(w, h) > 1600:
            sc = 1600.0 / float(max(w, h))
            probe_im = rgb.resize(
                (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
                Image.Resampling.BILINEAR,
            )
            try:
                arr_s = np.asarray(probe_im, dtype=np.float32)
            finally:
                probe_im.close()
            red_mask_s = (arr_s[..., 0] - np.maximum(arr_s[..., 1], arr_s[..., 2])) > 30.0
        else:
            arr_s = arr
            red_mask_s = red_mask

        red_count_s = int(np.sum(red_mask_s))
        if red_count_s > 0:
            red_f = red_mask_s.astype(np.float32)
            local_red_5x5 = _box_mean_2d(red_f, 5)
            local_red_15x15 = _box_mean_2d(red_f, 15)
            solid_interior_frac = float(np.mean(local_red_5x5[red_mask_s] >= 0.85))
            near_white = (arr_s[..., 0] >= 225.0) & (arr_s[..., 1] >= 225.0) & (arr_s[..., 2] >= 225.0)
            white_in_red_mask = near_white & (local_red_5x5 >= 0.35) & (local_red_15x15 >= 0.50)
            white_in_red_count = int(np.sum(white_in_red_mask))
            white_in_red_ratio = float(white_in_red_count) / float(red_count_s)
        else:
            solid_interior_frac = 0.0
            white_in_red_count = 0
            white_in_red_ratio = 0.0

        meta = {
            "red_ratio": round(red_ratio, 6),
            "max_row_red_frac": round(max_row_red_frac, 4),
            "max_col_red_frac": round(max_col_red_frac, 4),
            "solid_interior_frac": round(solid_interior_frac, 4),
            "white_in_red_ratio": round(white_in_red_ratio, 4),
            "white_in_red_count": white_in_red_count,
        }
        if solid_interior_frac >= 0.72 and white_in_red_ratio >= 0.010 and white_in_red_count >= 20:
            meta["reason"] = "white_on_red_header_text"
            return False, red_ratio, meta

        meta["reason"] = "red_seal_detected"
        return True, red_ratio, meta

    # Pure-PIL fallback when numpy is unavailable
    pixels = _pil_flat_pixels(rgb)
    if not pixels:
        return (
            bool(seal_overlap),
            0.0,
            {"reason": "seal_layout_overlap" if seal_overlap else "empty_image", "red_ratio": 0.0},
        )
    row_red_counts = [0] * h
    col_red_counts = [0] * w
    red_cnt = 0
    for idx, (pr, pg, pb) in enumerate(pixels):
        if (pr - max(pg, pb)) > 30:
            red_cnt += 1
            row_red_counts[idx // w] += 1
            col_red_counts[idx % w] += 1
    red_ratio = float(red_cnt) / float(len(pixels))
    if seal_overlap:
        return True, red_ratio, {"reason": "seal_layout_overlap", "red_ratio": round(red_ratio, 6)}
    if red_ratio <= float(red_ratio_thresh):
        return False, red_ratio, {"reason": "below_red_ratio", "red_ratio": round(red_ratio, 6)}
    if red_ratio > 0.22:
        return False, red_ratio, {"reason": "excessive_red_fill", "red_ratio": round(red_ratio, 6)}
    min_band_rows = max(6, min(18, int(round(0.015 * float(h)))))
    max_row_red_frac = max((c / float(w) for c in row_red_counts), default=0.0)
    max_row_run_55 = _max_contiguous_true_1d([(c / float(w)) >= 0.55 for c in row_red_counts])
    if max_row_run_55 >= min_band_rows:
        return (
            False,
            red_ratio,
            {
                "reason": "solid_red_header_band",
                "red_ratio": round(red_ratio, 6),
                "max_row_red_frac": round(max_row_red_frac, 4),
                "max_row_run_55": max_row_run_55,
                "min_band_rows": min_band_rows,
            },
        )
    min_band_cols = max(6, min(18, int(round(0.015 * float(w)))))
    max_col_red_frac = max((c / float(h) for c in col_red_counts), default=0.0)
    max_col_run_55 = _max_contiguous_true_1d([(c / float(h)) >= 0.55 for c in col_red_counts])
    if max_col_run_55 >= min_band_cols:
        return (
            False,
            red_ratio,
            {
                "reason": "solid_red_header_col",
                "red_ratio": round(red_ratio, 6),
                "max_row_red_frac": round(max_row_red_frac, 4),
                "max_col_red_frac": round(max_col_red_frac, 4),
                "max_col_run_55": max_col_run_55,
                "min_band_cols": min_band_cols,
            },
        )
    return (
        True,
        red_ratio,
        {
            "reason": "red_seal_detected",
            "red_ratio": round(red_ratio, 6),
            "max_row_red_frac": round(max_row_red_frac, 4),
            "max_col_red_frac": round(max_col_red_frac, 4),
        },
    )


def _compute_crop_red_ratio(img: Image.Image) -> float:
    rgb = img.convert("RGB")
    if rgb.width <= 0 or rgb.height <= 0:
        return 0.0
    if np is not None:
        arr = np.asarray(rgb, dtype=np.float32)
        redness = arr[..., 0] - np.maximum(arr[..., 1], arr[..., 2])
        return float(np.mean(redness > 30.0))
    pixels = _pil_flat_pixels(rgb)
    if not pixels:
        return 0.0
    return float(sum(1 for r, g, b in pixels if (r - max(g, b)) > 30)) / float(len(pixels))


def _count_table_empty_rows(table_html: str) -> int:
    """Count blank rows and multi-column value-empty rows (cols 1+ empty) in an HTML table."""
    count = 0
    for r in _TR_BLOCK_RE.findall(table_html or ""):
        cells = re.findall(r"<(td|th)\b([^>]*)>([\s\S]*?)</\1>", r, re.IGNORECASE)
        if not cells:
            count += 1
            continue
        texts = [_clean_row_text(inner) for _, _, inner in cells]
        if not any(texts):
            count += 1
        elif (
            len(cells) >= 3
            and not any("colspan" in attr.lower() for _, attr, _ in cells)
            and not any(texts[1:])
        ):
            count += 1
    return count


def should_force_dense_table_refinement(
    table_html: str,
    crop_h: int,
    page_h: int,
    *,
    has_red_seal: bool = False,
    blur_var: float = 2000.0,
    blur_var_thresh: float = INK_BLUR_VAR_THRESH,
) -> tuple[bool, dict[str, Any]]:
    """Detect tall/dense tables (`>=20` rows or `crop_h/page_h >= 0.52`) with red-seal, blur, or `>=4` empty rows."""
    n_rows = len(_TR_BLOCK_RE.findall(table_html or ""))
    height_ratio = float(max(0, crop_h)) / float(max(1, page_h))
    empty_rows = _count_table_empty_rows(table_html)
    is_tall_dense = (n_rows >= 20) or (height_ratio >= 0.52)
    is_blurry = (float(blur_var) > 1e-3) and (float(blur_var) < float(blur_var_thresh))
    has_risk = bool(has_red_seal) or is_blurry or (empty_rows >= 4)
    return (is_tall_dense and has_risk), {
        "n_rows": n_rows,
        "height_ratio": round(height_ratio, 4),
        "empty_rows": empty_rows,
        "has_red_seal": bool(has_red_seal),
        "blur_var": round(float(blur_var), 2),
        "is_blurry": is_blurry,
        "is_tall_dense": is_tall_dense,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Table Structural Similarity & Token / Caption Guards
# ---------------------------------------------------------------------------


class _RowStructParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[int, int, str]]] = []
        self._cur_row: list[tuple[int, int, str]] | None = None
        self._in_cell = False
        self._cs = 1
        self._rs = 1
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th"):
            if self._cur_row is None:
                self._cur_row = []
            self._in_cell = True
            self._cs, self._rs = 1, 1
            self._buf = []
            for k, v in attrs:
                kl = k.lower()
                if kl == "colspan" and v and v.strip().isdigit():
                    self._cs = max(1, int(v.strip()))
                elif kl == "rowspan" and v and v.strip().isdigit():
                    self._rs = max(1, int(v.strip()))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            if self._cur_row is not None:
                self._cur_row.append((self._rs, self._cs, " ".join("".join(self._buf).split())))
            self._in_cell = False
            self._buf = []
        elif t == "tr" and self._cur_row is not None:
            self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._buf.append(data)


def compute_pairwise_teds_pair(html_a: str, html_b: str) -> tuple[float, float]:
    """Fast pure-stdlib structural + content table similarity ``(teds_approx, teds_s_approx)``."""
    if html_a == html_b:
        return 1.0, 1.0
    pa, pb = _RowStructParser(), _RowStructParser()
    pa.feed(html_a)
    pb.feed(html_b)

    def _toks(rows: list[list[tuple[int, int, str]]]) -> tuple[list[str], list[str]]:
        s_t: list[str] = []
        c_t: list[str] = []
        for row in rows:
            s_t.append("<tr>")
            c_t.append("<tr>")
            for rs, cs, txt in row:
                tag = f"<td r={rs} c={cs}>"
                s_t.append(tag)
                c_t.append(f"{tag}{txt}")
            s_t.append("</tr>")
            c_t.append("</tr>")
        return s_t, c_t

    sa, ca = _toks(pa.rows)
    sb, cb = _toks(pb.rows)
    if sa == sb and sa:
        teds_fast = difflib.SequenceMatcher(None, ca, cb, autojunk=False).ratio() if (ca or cb) else 1.0
        return round(float(teds_fast), 5), 1.0
    teds_s = difflib.SequenceMatcher(None, sa, sb, autojunk=False).ratio() if (sa or sb) else 0.0
    teds = difflib.SequenceMatcher(None, ca, cb, autojunk=False).ratio() if (ca or cb) else 0.0
    return round(float(teds), 5), round(float(teds_s), 5)


_extract_tokens = extract_table_tokens


def _token_f1(html_a: str, html_b: str) -> float:
    c1, c2 = _extract_tokens(html_a), _extract_tokens(html_b)
    n1, n2 = sum(c1.values()), sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    return (2.0 * sum((c1 & c2).values())) / float(n1 + n2)


def _clean_row_text(row_html: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", row_html).split()).lower()


def _added_rows_duplicate_surrounding_prose(v1_html: str, cand_html: str, ctx_before: str, ctx_after: str) -> bool:
    r_old = {_clean_row_text(r) for r in _TR_BLOCK_RE.findall(v1_html)}
    r_new = [_clean_row_text(r) for r in _TR_BLOCK_RE.findall(cand_html)]
    ctx = (ctx_before + "\n" + ctx_after).lower()
    return any(len(r) >= 4 and r not in r_old and r in ctx for r in r_new)


def _added_row_is_fullwidth_banner(v1_html: str, cand_html: str, mode_cols: int) -> bool:
    if mode_cols < 2:
        return False
    r_old = {_clean_row_text(r) for r in _TR_BLOCK_RE.findall(v1_html)}
    for r in _TR_BLOCK_RE.findall(cand_html):
        txt = _clean_row_text(r)
        if txt and txt not in r_old and len(re.findall(r"<t[dh]\b", r, re.IGNORECASE)) == 1:
            return True
    return False


def _count_blank_rows(table_html: str) -> int:
    return sum(1 for r in _TR_BLOCK_RE.findall(table_html or "") if not _clean_row_text(r))


def _row_nonempty_cell_count(row_html: str) -> int:
    cells = re.findall(r"<(td|th)\b[^>]*>([\s\S]*?)</\1>", row_html or "", re.IGNORECASE)
    return sum(1 for _, inner in cells if _clean_row_text(inner))


def _find_single_added_row_nonempty_counts(v1_html: str, cand_html: str) -> list[int]:
    """Identify the single inserted row when ``cand_tr == orig_tr + 1`` and return its non-empty cell count."""
    v1_rows = _TR_BLOCK_RE.findall(v1_html or "")
    cand_rows = _TR_BLOCK_RE.findall(cand_html or "")
    n_old = len(v1_rows)
    if len(cand_rows) != n_old + 1 or n_old == 0:
        return []
    old_txt = [_clean_row_text(r) for r in v1_rows]
    new_txt = [_clean_row_text(r) for r in cand_rows]

    prefix = [0.0] * (n_old + 1)
    for i in range(n_old):
        prefix[i + 1] = prefix[i] + difflib.SequenceMatcher(None, old_txt[i], new_txt[i], autojunk=False).ratio()
    suffix = [0.0] * (n_old + 1)
    for i in range(n_old - 1, -1, -1):
        suffix[i] = suffix[i + 1] + difflib.SequenceMatcher(None, old_txt[i], new_txt[i + 1], autojunk=False).ratio()

    best_k = max(range(n_old + 1), key=lambda k: prefix[k] + suffix[k])
    return [_row_nonempty_cell_count(cand_rows[best_k])]


def _count_nonlocked_prose_lines(md_text: str) -> int:
    lines = (md_text or "").splitlines()
    in_tbl = False
    in_fm = False
    count = 0
    for line in lines:
        low = line.lower()
        locked = False
        if "<table" in low:
            in_tbl = True
        if "$$" in line:
            if line.count("$$") % 2 == 1:
                in_fm = not in_fm
            locked = True
        if in_tbl or in_fm:
            locked = True
        if "</table>" in low:
            in_tbl = False
        if (not locked) and line.strip():
            count += 1
    return count


def _existing_tables_preserved(prev_tables: Sequence[str], new_tables: Sequence[str], added_html: str) -> bool:
    if len(new_tables) != len(prev_tables) + 1:
        return False
    target = added_html.strip()
    removed = False
    remaining: list[str] = []
    for tbl in new_tables:
        if (not removed) and tbl == target:
            removed = True
            continue
        remaining.append(tbl)
    return removed and remaining == list(prev_tables)


def _is_clean_table_dom(html: str) -> bool:
    if not html:
        return False
    dom = analyze_table_html_dom(html)
    return (
        dom.parseable
        and not dom.has_unclosed_tags
        and not dom.is_ragged
        and not dom.has_empty_tr
        and not dom.col_collapsed
        and not dom.has_rowspan_overflow
        and dom.num_rows >= 2
        and dom.mode_cols >= 2
        and not has_table_repetition_loop_pure(html)
    )


def _sorted_layout_blocks(blocks: Sequence[Any], *, img_w: int, img_h: int) -> list[tuple[Any, tuple[int, int, int, int]]]:
    items: list[tuple[int, int, int, Any, tuple[int, int, int, int]]] = []
    for blk in blocks:
        raw_bb = blk.aabb(img_w, img_h) if hasattr(blk, "aabb") else tuple(int(round(x)) for x in blk["bbox"])
        bb: tuple[int, int, int, int] = (int(raw_bb[0]), int(raw_bb[1]), int(raw_bb[2]), int(raw_bb[3]))
        rank = int(getattr(blk, "reading_order_rank", 9999))
        items.append((rank, bb[1], bb[0], blk, bb))
    items.sort(key=lambda x: (x[0], x[1], x[2]))
    return [(it[3], it[4]) for it in items]


def _match_table_html_to_v1_idx(
    cand_html: str,
    v1_toks_list: list[collections.Counter[str]],
    *,
    min_f1: float = 0.45,
    min_margin: float = 0.12,
) -> int:
    if not v1_toks_list or not cand_html:
        return -1
    ct = _extract_tokens(cand_html)
    n_c = sum(ct.values())
    if n_c == 0:
        return -1
    scored: list[tuple[float, int]] = []
    for idx, vt in enumerate(v1_toks_list):
        n_v = sum(vt.values())
        f1 = (2.0 * sum((ct & vt).values())) / float(n_c + n_v) if n_v > 0 else 0.0
        scored.append((f1, idx))
    scored.sort(key=lambda x: -x[0])
    best_f1, best_idx = scored[0]
    second_f1 = scored[1][0] if len(scored) >= 2 else 0.0
    if best_f1 < min_f1:
        return -1
    if len(v1_toks_list) >= 2 and (best_f1 - second_f1) < min_margin:
        return -1
    return best_idx


# ---------------------------------------------------------------------------
# Stage 3: Live Multi-Scale Table Consensus + 4-View Display Formula MBR
# ---------------------------------------------------------------------------


async def _run_v14plus_table_consensus_pass(
    image: Image.Image,
    cur_md: str,
    tbl_spans: Sequence[Any],
    flagged_tbl_idxs: Sequence[int],
    tbl_boxes: dict[int, tuple[int, int, int, int]],
    n_pp_tables: int,
    v2f_md: str,
    v2h_md: str,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    crop_max_tokens: int,
    seal_boxes: Sequence[Sequence[int]] = (),
) -> tuple[str, int]:
    """Run Stage-3A Multi-Scale Zero-LoRA Table Consensus under strict Prose+Formula Lock."""
    calls = 0
    v1_toks = [_extract_tokens(sp.text) for sp in tbl_spans]
    v2f_map: dict[int, str] = {}
    for t in TABLE_RE.findall(v2f_md):
        idx = _match_table_html_to_v1_idx(t, v1_toks)
        if idx >= 0 and idx not in v2f_map:
            v2f_map[idx] = t
    v2h_map: dict[int, str] = {}
    for t in TABLE_RE.findall(v2h_md):
        idx = _match_table_html_to_v1_idx(t, v1_toks)
        if idx >= 0 and idx not in v2h_map:
            v2h_map[idx] = t

    v3_map: dict[int, str] = {}
    v3s_map: dict[int, str] = {}
    v3_targets = [tidx for tidx in flagged_tbl_idxs if tidx in tbl_boxes]
    if v3_targets:
        async def _run_v3_pair(tidx: int) -> tuple[int, str, str, int]:
            x1, y1, x2, y2 = tbl_boxes[tidx]
            raw_c = image.crop((max(0, x1 - 16), max(0, y1 - 16), min(image.width, x2 + 16), min(image.height, y2 + 16)))
            seal_hit = _bbox_overlaps_any((x1, y1, x2, y2), seal_boxes) if seal_boxes else False
            has_red_seal, _red_ratio, _ = detect_red_seal_in_crop(raw_c, seal_overlap=seal_hit)
            work_c = raw_c
            try:
                if has_red_seal:
                    work_c, _ = suppress_red_seal_rgb(raw_c)
                blur_v = compute_ink_laplacian_blur_var(work_c)
                is_blurry = (blur_v > 1e-3) and (blur_v < INK_BLUR_VAR_THRESH)
                scaled_c = _resize_capped(work_c, 2.2 if has_red_seal else 2.0, max_pixels=3_500_000)
                if has_red_seal or is_blurry:
                    sharp_c = _apply_gentle_unsharp_mask(scaled_c, sigma=1.0, amount=1.45)
                    scaled_c.close()
                    scaled_c = sharp_c
                crop_v3 = ImageOps.expand(scaled_c, border=24, fill=(255, 255, 255))
                scaled_c.close()
            finally:
                if work_c is not raw_c:
                    work_c.close()
                raw_c.close()
            sp_txt = tbl_spans[tidx].text
            dom_s = analyze_table_html_dom(sp_txt)
            run_v3s = bool(
                (dom_s.colspan_count + dom_s.rowspan_count) >= 1
                or _has_empty_padded_section_rows(sp_txt)
                or _has_empty_padded_header_group(sp_txt)
                or max(n_pp_tables, len(tbl_spans)) >= 4
            )
            try:
                if run_v3s:
                    raw_v3, raw_v3s = await asyncio.gather(
                        invoke_vlm_view(vlm_fn, crop_v3, TABLE_CROP_PROMPT, crop_max_tokens),
                        invoke_vlm_view(vlm_fn, crop_v3, TABLE_EXPLICIT_PROMPT, crop_max_tokens),
                    )
                    c_inc = 2
                else:
                    raw_v3 = await invoke_vlm_view(vlm_fn, crop_v3, TABLE_CROP_PROMPT, crop_max_tokens)
                    raw_v3s = ""
                    c_inc = 1
            finally:
                crop_v3.close()
            ts = TABLE_RE.findall(raw_v3)
            ts_s = TABLE_RE.findall(raw_v3s) if raw_v3s else []
            return tidx, (max(ts, key=len) if ts else ""), (max(ts_s, key=len) if ts_s else ""), c_inc

        v3_results = await asyncio.gather(*(_run_v3_pair(tidx) for tidx in v3_targets))
        for tidx, tbl_html, tbl_html_s, c_inc in v3_results:
            calls += c_inc
            if tbl_html:
                v3_map[tidx] = tbl_html
            if tbl_html_s:
                v3s_map[tidx] = tbl_html_s

    table_repl: dict[int, str] = {}
    for tidx in flagged_tbl_idxs:
        views: dict[str, str] = {}
        if tidx in v2f_map:
            views["v2f"] = v2f_map[tidx]
        if tidx in v2h_map:
            views["v2h"] = v2h_map[tidx]
        if tidx in v3_map:
            views["v3"] = v3_map[tidx]
        if tidx in v3s_map:
            views["v3s"] = v3s_map[tidx]

        if not views:
            continue
        rec = ZeroLoraTableRecord(
            v1_html=tbl_spans[tidx].text,
            views=views,
            table_idx=tidx,
            n_pp_tables=max(n_pp_tables, len(tbl_spans)),
            n_md_tables=len(tbl_spans),
        )
        dec = evaluate_zero_lora_v14plus_table_consensus(
            rec,
            table_crop_lora_name="",
            enable_clean_guard=True,
            enable_p9c=True,
        )
        if dec.upgraded and dec.winner_html != tbl_spans[tidx].text:
            # X1 (v3.1.19): Enforce Stage-4B structural/sibling/rowspan/2-row prose-split guards
            # on Stage-3 table consensus upgrades too (outside_prose_md="" avoids vetoing genuine
            # Stage-3 full-page multi-scale text recoveries while blocking sibling bleed & splits).
            v1_s3_p9c, _ = normalize_table_html_p9c(tbl_spans[tidx].text)
            sib_tbls_s3 = [tbl_spans[j].text for j in range(len(tbl_spans)) if j != tidx]
            s3_ok, s3_why = check_stage4b_bbox_bleed_and_col0_clip(
                v1_s3_p9c,
                dec.winner_html,
                "",
                sibling_tables_md=sib_tbls_s3,
            )
            if not s3_ok:
                events.append(
                    {
                        "pillar": "v14plus_multiscale_table_consensus",
                        "table_idx": tidx,
                        "accepted": False,
                        "winner_view": dec.winner_view,
                        "reason": s3_why,
                    }
                )
                continue
            table_repl[tidx] = dec.winner_html
            events.append(
                {
                    "pillar": "v14plus_multiscale_table_consensus",
                    "table_idx": tidx,
                    "accepted": True,
                    "winner_view": dec.winner_view,
                    "reason": dec.reason,
                }
            )
    if table_repl:
        cand_md = apply_span_locked_refinement(cur_md, table_replacements=table_repl, strict_verify=True)
        ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=True)
        if ok_lock:
            cur_md = cand_md
    return cur_md, calls


async def _run_v14plus_formula_mbr_pass(
    image: Image.Image,
    cur_md: str,
    pp_fms: Sequence[Any],
    v2f_md: str,
    v2h_md: str,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
) -> tuple[str, int]:
    """Run Stage-3B 4-View Cross-Modal Display Formula MBR under strict Table+Prose Lock."""
    calls = 0
    v2f_fms = extract_display_formulas(v2f_md)
    v2h_fms = extract_display_formulas(v2h_md)
    sorted_pp_f = _sorted_layout_blocks(pp_fms, img_w=image.width, img_h=image.height)
    crop_targets = sorted_pp_f[:16]
    if crop_targets:
        async def _read_formula_crop(bb: tuple[int, int, int, int]) -> str:
            bh = max(1, bb[3] - bb[1])
            py = compute_adaptive_formula_pad(bh)
            px = min(20, max(8, round(0.18 * bh)))
            raw_f = image.crop((max(0, bb[0] - px), max(0, bb[1] - py), min(image.width, bb[2] + px), min(image.height, bb[3] + py)))
            up_f = ImageOps.expand(_resize_capped(raw_f, 2.2, max_pixels=2_500_000), border=20, fill=(255, 255, 255))
            raw_f.close()
            try:
                raw_out = await invoke_vlm_view(vlm_fn, up_f, STRICT_FORMULA_PROMPT, 1024)
            finally:
                up_f.close()
            return extract_clean_latex_from_vlm(raw_out)

        raw_fms = await asyncio.gather(*(_read_formula_crop(bb) for _blk, bb in crop_targets))
        calls += len(raw_fms)
        v3_fms = [cleaned for cleaned in raw_fms if cleaned]
    else:
        v3_fms = []

    fm_md, fm_events = apply_multiview_formula_mbr_to_markdown(
        cur_md,
        v2f_formulas=v2f_fms,
        v2h_formulas=v2h_fms,
        v3_formulas=v3_fms,
        config=DEFAULT_FORMULA_MBR_CONFIG,
    )
    if fm_events:
        fm_md = apply_span_locked_refinement(
            fm_md, formula_transform=lambda _i, f: normalize_display_formula_p9c(f)[0], strict_verify=True
        )
        ok_lock, _ = verify_v150_markdown_locks(cur_md, fm_md, lock_tables=True, lock_formulas=False, lock_prose=True)
        if ok_lock:
            cur_md = fm_md
            for ev in fm_events:
                events.append(
                    {
                        "pillar": "v14plus_formula_mbr_4view",
                        "eq_idx": ev.eq_idx,
                        "accepted": True,
                        "tier": ev.tier,
                        "pair_sim": round(ev.pair_sim, 5),
                    }
                )
    return cur_md, calls


def _has_empty_padded_section_rows(table_html: str) -> bool:
    """Detect multi-column tables with >=2 empty-padded single-cell section-divider rows in the body."""
    if not table_html:
        return False
    trs = re.findall(r"<tr\b[^>]*>(.*?)</tr>", table_html, flags=re.I | re.S)
    if len(trs) < 6:
        return False
    # Header rows (first 1-2 rows) may legitimately carry rowspan; skip tables whose body already uses rowspan.
    if any(re.search(r"rowspan\s*=", tr, re.I) for tr in trs[2:]):
        return False
    cell_re = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
    rows_cells = [cell_re.findall(tr) for tr in trs]
    widths = [len(cs) for cs in rows_cells if cs and not any("colspan" in a.lower() or "rowspan" in a.lower() for _, a, _ in cs)]
    if not widths:
        widths = [len(cs) for cs in rows_cells]
    if not widths:
        return False
    modal_w = max(set(widths), key=widths.count)
    if modal_w < 3:
        return False
    num_rows = 0
    populated_rows = 0
    total_empty = 0
    cand_rows = 0
    for cs in rows_cells:
        if len(cs) != modal_w or any("colspan" in a.lower() or "rowspan" in a.lower() for _, a, _ in cs):
            continue
        texts = [re.sub(r"<[^>]+>", "", inner).strip() for _, _, inner in cs]
        total_empty += sum(1 for t in texts if not t)
        nonempty = [i for i, t in enumerate(texts) if t]
        if len(nonempty) >= 2:
            populated_rows += 1
            if any(re.search(r"\d", texts[i]) for i in nonempty[1:]):
                num_rows += 1
        elif len(nonempty) == 1 and nonempty[0] == 0:
            lbl = texts[0]
            if (
                1 <= len(lbl) <= 44
                and not re.search(r"\d", lbl)
                and not any(w in lbl.lower() for w in ("total", "合计", "小计", "注：", "注:"))
            ):
                cand_rows += 1
    min_cands = 3 if modal_w == 3 else 2
    if cand_rows < min_cands:
        return False
    if num_rows >= max(3, int(0.45 * len(trs))):
        return True
    return modal_w >= 4 and total_empty >= 8 and populated_rows >= max(4, int(0.55 * len(trs)))


def _has_empty_padded_header_group(table_html: str) -> bool:
    """Detect tables whose top header row has a label padded by >=3 empty cells over populated body cols."""
    if not table_html or re.search(r"rowspan\s*=", table_html, re.I):
        return False
    trs = re.findall(r"<tr\b[^>]*>(.*?)</tr>", table_html, flags=re.I | re.S)
    if len(trs) < 4:
        return False
    cell_re = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
    rows_cells = [cell_re.findall(tr) for tr in trs]
    widths = [len(cs) for cs in rows_cells]
    if not widths:
        return False
    modal_w = max(set(widths), key=widths.count)
    if modal_w < 5 or len(rows_cells[0]) != modal_w:
        return False
    if any("colspan" in a.lower() for _, a, _ in rows_cells[0]):
        return False
    hdr_texts = [re.sub(r"<[^>]+>", "", inner).strip() for _, _, inner in rows_cells[0]]
    # Look for a non-empty header label followed by >=3 consecutive empty cells
    run_found = False
    i = 0
    while i < modal_w:
        if hdr_texts[i]:
            j = i + 1
            while j < modal_w and not hdr_texts[j]:
                j += 1
            if (j - i - 1) >= 3:
                run_found = True
                break
            i = j
        else:
            i += 1
    if not run_found:
        return False
    # Verify body rows are densely populated across columns (at least half of body rows have >= modal_w - 1 non-empty)
    pop_body = 0
    for cs in rows_cells[1:]:
        if len(cs) == modal_w:
            ne = sum(1 for _, _, inner in cs if re.sub(r"<[^>]+>", "", inner).strip())
            if ne >= modal_w - 1:
                pop_body += 1
    return pop_body >= max(2, int(0.50 * (len(rows_cells) - 1)))


def _has_all_placeholder_data_row(table_html: str) -> bool:
    """Detect rectangular tables with a non-header row whose value cells are all dash placeholders.

    Such rows can indicate silently dropped right-hand columns on multi-column numeric tables.
    """
    if not table_html:
        return False
    trs = re.findall(r"<tr\b[^>]*>(.*?)</tr>", table_html, flags=re.I | re.S)
    if len(trs) < 4:
        return False
    cell_re = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
    placeholders = {"—", "–", "-", "--", "−"}
    for tr_inner in trs[1:]:
        cs = cell_re.findall(tr_inner)
        if len(cs) < 3 or any("colspan" in a.lower() for _, a, _ in cs):
            continue
        texts = [re.sub(r"<[^>]+>", "", inner).strip() for _, _, inner in cs]
        if texts[0] and all(t in placeholders for t in texts[1:]):
            return True
    return False


def uncollapse_parallel_kv_two_row_tables(
    cur_md: str,
    events: list[dict[str, Any]],
) -> str:
    """Uncollapse a 2-row table whose second row packs >=3 parallel ordered ``Key: Value`` fields per column.

    Pure CPU (0 VLM calls), strictly verified under ``FormulaLock`` and ``ProseLock``:
    - Applies only to 2-row uniform-width tables (``cols >= 2``) without spans or nested lists/tables.
    - Every cell in row 1 must begin with the first shared key and contain ``>= 2`` ``Key:`` / ``Key：``
      segments, with at least ``3`` distinct key labels shared across all columns in the exact same order.
    - Reconstructs aligned rows preserving all visible text verbatim; any trailing keys present in only
      a subset of columns are emitted as trailing aligned rows with empty cells in the remaining columns.
    """
    if not cur_md or "<table" not in cur_md.lower():
        return cur_md
    tbl_spans, _, _ = extract_locked_spans(cur_md)
    if not tbl_spans:
        return cur_md

    tr_re = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
    cell_re = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
    open_re = re.compile(r"^(<table\b[^>]*>)", re.I)
    kv_split_re = re.compile(r"(?:^|\s+)([\u4e00-\u9fffA-Za-z]{2,8}\s*[：:])")

    def _parse_kv_segments(cell_text: str) -> list[tuple[str, str]]:
        matches = list(kv_split_re.finditer(cell_text))
        if not matches or matches[0].start() != 0:
            return []
        segs: list[tuple[str, str]] = []
        for i, m in enumerate(matches):
            key = re.sub(r"\s*[：:]$", "", m.group(1)).strip()
            seg_start = m.start(1)
            seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(cell_text)
            val = cell_text[seg_start:seg_end].strip()
            if not key or not val:
                return []
            segs.append((key, val))
        return segs

    replacements: dict[int, str] = {}
    for tidx, sp in enumerate(tbl_spans):
        tbl = sp.text
        low = tbl.lower()
        if "colspan" in low or "rowspan" in low or "<ul" in low or "<li" in low or low.count("<table") > 1:
            continue
        m_open = open_re.match(tbl)
        if not m_open:
            continue
        trs = tr_re.findall(tbl)
        if len(trs) != 2:
            continue
        r0_cells = cell_re.findall(trs[0])
        r1_cells = cell_re.findall(trs[1])
        if len(r0_cells) < 2 or len(r0_cells) != len(r1_cells):
            continue
        parsed_cols = [_parse_kv_segments(re.sub(r"<[^>]+>", "", inner).strip()) for _, _, inner in r1_cells]
        if any(len(segs) < 2 for segs in parsed_cols) or max(len(segs) for segs in parsed_cols) < 3:
            continue
        col_keys = [[k for k, _ in segs] for segs in parsed_cols]
        # Require unique keys within each cell to prevent ambiguous realignment
        if any(len(set(ks)) != len(ks) for ks in col_keys):
            continue
        common_keys: list[str] = [k for k in col_keys[0] if all(k in ks for ks in col_keys[1:])]
        if len(common_keys) < 3:
            continue
        # Every column must start with common_keys[0] and list all shared keys in ascending order
        order_ok = True
        for ks in col_keys:
            if ks[0] != common_keys[0]:
                order_ok = False
                break
            idxs = [ks.index(k) for k in common_keys]
            if idxs != sorted(idxs):
                order_ok = False
                break
        if not order_ok:
            continue

        all_keys: list[str] = list(common_keys)
        for ks in col_keys:
            for k in ks:
                if k not in all_keys:
                    all_keys.append(k)

        out_rows = [f"<tr>{trs[0]}</tr>"]
        for key in all_keys:
            row_cells: list[str] = []
            for segs in parsed_cols:
                val = next((v for k2, v in segs if k2 == key), "")
                row_cells.append(f"<td>{val}</td>")
            out_rows.append("<tr>" + "".join(row_cells) + "</tr>")
        new_tbl = m_open.group(1) + "".join(out_rows) + "</table>"
        # Verify 100% lossless per-column character conservation (modulo inter-segment whitespace)
        col_lossless = True
        for segs, (_, _, raw_inner) in zip(parsed_cols, r1_cells, strict=True):
            orig_col = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", raw_inner))
            new_col = re.sub(r"\s+", "", "".join(v for _, v in segs))
            if orig_col != new_col:
                col_lossless = False
                break
        if not col_lossless:
            continue
        replacements[tidx] = new_tbl
        events.append(
            {
                "pillar": "v150_uncollapse_parallel_kv_2row",
                "table_idx": tidx,
                "accepted": True,
                "new_rows": len(out_rows),
                "shared_keys": len(common_keys),
            }
        )

    if not replacements:
        return cur_md
    cand_md = apply_span_locked_refinement(cur_md, table_replacements=replacements, strict_verify=True)
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=True)
    return cand_md if ok_lock else cur_md


def collapse_bullet_split_prose_3row_tables(
    cur_md: str,
    events: list[dict[str, Any]],
    *,
    max_rows: int = 5,
) -> str:
    """Losslessly re-merge a single-record 3..5-row prose table fractured along bullet items.

    Requires strict structural invariants: no row/col spans, ``3 <= rows <= max_rows`` and
    ``>=3`` rectangular columns, short digit-free non-empty header row, rich digit-free prose
    body (``>=300`` visible chars, zero numeric-only cells), explicit bullet markers on every
    body row in column 0 (leading glyph bullets or ``<ul><li>`` list wrappers), and at least
    one blank non-leading cell populated in another body row. Preserves 100% of every column's
    visible characters in reading order.
    """
    if not cur_md or "<table" not in cur_md.lower():
        return cur_md
    tbl_spans, _, _ = extract_locked_spans(cur_md)
    if not tbl_spans:
        return cur_md
    open_re = re.compile(r"^\s*(<table\b[^>]*>)", re.I)
    tr_re = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
    cell_re = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
    outer_ul_re = re.compile(r"^\s*<ul\b[^>]*>(.*)</ul>\s*$", re.I | re.S)
    num_only_re = re.compile(r"^[\d,.\-+%$¥€£()/\s]+$")
    bullets = ("·", "•", "●", "▪")
    replacements: dict[int, str] = {}

    def _is_bullet_cell(raw_inner: str, plain_text: str) -> bool:
        if plain_text.startswith(bullets):
            return True
        low = raw_inner.lower()
        return "<ul" in low and "<li" in low

    def _merge_column_html(parts: list[str]) -> str:
        nonempty = [p.strip() for p in parts if p.strip()]
        if len(nonempty) <= 1:
            return nonempty[0] if nonempty else ""
        cleaned: list[str] = []
        for p in nonempty:
            m_ul = outer_ul_re.match(p)
            if m_ul:
                # Flatten redundant outer list wrappers so merged prose cells stay valid single-level HTML.
                body = re.sub(r"</?li\b[^>]*>", "", m_ul.group(1), flags=re.I).strip()
                cleaned.append(body)
            else:
                cleaned.append(p)
        return "".join(cleaned)

    for tidx, sp in enumerate(tbl_spans):
        tbl = sp.text
        if re.search(r"\b(?:rowspan|colspan)\s*=", tbl, re.I):
            continue
        m_open = open_re.match(tbl)
        if not m_open:
            continue
        trs = tr_re.findall(tbl)
        if not (3 <= len(trs) <= max(3, max_rows)):
            continue
        raw_rows = [cell_re.findall(tr) for tr in trs]
        n_cols = len(raw_rows[0])
        if n_cols < 3 or any(len(r) != n_cols for r in raw_rows):
            continue
        plain_rows = [[re.sub(r"<[^>]+>", "", inner).strip() for _, _, inner in r] for r in raw_rows]
        r0 = plain_rows[0]
        body_raw = raw_rows[1:]
        body_plain = plain_rows[1:]
        if not all(0 < len(c) <= 12 and not re.search(r"\d", c) for c in r0):
            continue
        all_nonempty = [c for br in body_plain for c in br if c]
        vis_body = sum(len(re.sub(r"\s+", "", c)) for c in all_nonempty)
        if vis_body < 300:
            continue
        if any(num_only_re.fullmatch(c) for c in all_nonempty):
            continue
        if not all(_is_bullet_cell(br[0][2], bp[0]) for br, bp in zip(body_raw, body_plain, strict=True)):
            continue
        if not any(
            any(bp[ci] == "" for bp in body_plain) and any(bp[ci] != "" for bp in body_plain)
            for ci in range(1, n_cols)
        ):
            continue

        hdr_html = "".join(f"<{tag}{attrs}>{inner}</{tag}>" for tag, attrs, inner in raw_rows[0])
        merged_cells: list[str] = []
        col_ok = True
        for ci in range(n_cols):
            tag1, attrs1, _ = body_raw[0][ci]
            parts = [br[ci][2] for br in body_raw]
            val = _merge_column_html(parts)
            orig_col = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", "".join(parts)))
            new_col = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", val))
            if orig_col != new_col:
                col_ok = False
                break
            merged_cells.append(f"<{tag1}{attrs1}>{val}</{tag1}>")
        if not col_ok:
            continue
        new_tbl = f"{m_open.group(1)}<tr>{hdr_html}</tr><tr>{''.join(merged_cells)}</tr></table>"
        replacements[tidx] = new_tbl
        events.append(
            {
                "pillar": "v150_collapse_bullet_split_prose_3row",
                "table_idx": tidx,
                "accepted": True,
                "n_cols": n_cols,
                "orig_rows": len(trs),
            }
        )

    if not replacements:
        return cur_md
    cand_md = apply_span_locked_refinement(cur_md, table_replacements=replacements, strict_verify=True)
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=True)
    return cand_md if ok_lock else cur_md


def deinterleave_parallel_kv_prose_blocks(
    cur_md: str,
    events: list[dict[str, Any]],
) -> str:
    """De-interleave horizontally concatenated multi-column parallel ``Key: Value`` prose blocks.

    Pure CPU (0 VLM calls), strictly verified under ``TableLock``, ``FormulaLock``, and 100%
    non-whitespace character conservation:
    - Applies only to prose paragraphs outside ``<table>...</table>`` and display-formula spans.
    - Requires a contiguous run of ``>= 2`` lines where every line repeats a single ``Key:`` /
      ``Key：`` label exactly ``K`` times (``2 <= K <= 4``), with identical ``K`` across the run
      and ``>= 2`` distinct keys.
    - Optionally aligns 1-2 immediately preceding header/address lines in the same paragraph when
      they cleanly partition into exactly ``K`` non-empty column segments without losing a character.
    """
    if not cur_md or ("\n" not in cur_md) or ((":" not in cur_md) and ("：" not in cur_md)):
        return cur_md

    tbl_spans, fm_spans, _ = extract_locked_spans(cur_md)
    locked = sorted([(sp.start, sp.end) for sp in tbl_spans] + [(sp.start, sp.end) for sp in fm_spans])

    kv_split_re = re.compile(r"(?:^|\s+)([\u4e00-\u9fffA-Za-z]{2,8}\s*[：:])")
    addr_split_re = re.compile(r"((?:层|室|\d+[fF]|Floor|Suite))\s+(?=[\u4e00-\u9fffA-Za-z])")

    def _parse_parallel_kv_line(line: str) -> tuple[str, list[str]] | None:
        s = line.strip()
        matches = list(kv_split_re.finditer(s))
        if len(matches) < 2 or len(matches) > 4 or matches[0].start() != 0:
            return None
        keys: list[str] = []
        segs: list[str] = []
        for i, m in enumerate(matches):
            key = re.sub(r"\s*[：:]$", "", m.group(1)).strip()
            seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(s)
            seg = s[m.start(1) : seg_end].strip()
            if not key or not seg or len(seg) <= len(key) + 1:
                return None
            keys.append(key)
            segs.append(seg)
        if len(set(keys)) != 1:
            return None
        if re.sub(r"\s+", "", "".join(segs)) != re.sub(r"\s+", "", s):
            return None
        return keys[0], segs

    def _split_pre_line_into_k(line: str, k: int) -> list[str] | None:
        s = line.strip()
        if not s or ("：" in s) or (":" in s) or re.search(r"[。！？!?]", s):
            return None
        toks = s.split()
        if len(toks) == k and all(1 <= len(t) <= 24 for t in toks):
            return toks
        parts = [p.strip() for p in addr_split_re.sub(lambda m: m.group(1) + "\x00", s).split("\x00") if p.strip()]
        if len(parts) == k and all(len(p) >= 4 for p in parts):
            if re.sub(r"\s+", "", "".join(parts)) == re.sub(r"\s+", "", s):
                return parts
        return None

    def _transform_prose_chunk(chunk: str) -> tuple[str, int]:
        para_parts = re.split(r"(\n\s*\n)", chunk)
        n_changed = 0
        out_parts: list[str] = []
        for idx, part in enumerate(para_parts):
            if idx % 2 == 1 or "\n" not in part:
                out_parts.append(part)
                continue
            lines = part.split("\n")
            parsed = [_parse_parallel_kv_line(ln) for ln in lines]
            # Locate maximal contiguous runs of >=2 parallel KV lines with matching column count K
            new_blocks: list[str] = []
            i = 0
            changed_here = False
            while i < len(lines):
                if parsed[i] is None:
                    new_blocks.append(lines[i])
                    i += 1
                    continue
                k = len(parsed[i][1])  # type: ignore[index]
                j = i
                seen_keys: set[str] = set()
                while j < len(lines) and parsed[j] is not None and len(parsed[j][1]) == k:  # type: ignore[index]
                    seen_keys.add(parsed[j][0])  # type: ignore[index]
                    j += 1
                run_len = j - i
                if run_len < 2 or len(seen_keys) < 2:
                    new_blocks.extend(lines[i:j])
                    i = j
                    continue
                # Pull up to 2 immediately preceding non-empty lines from new_blocks if cleanly K-splittable
                pre_rows: list[list[str]] = []
                pulled_raw: list[str] = []
                for _ in range(2):
                    if not new_blocks or not new_blocks[-1].strip():
                        break
                    cand_split = _split_pre_line_into_k(new_blocks[-1], k)
                    if cand_split is None:
                        break
                    pre_rows.insert(0, cand_split)
                    pulled_raw.insert(0, new_blocks.pop())
                col_rows = pre_rows + [parsed[r][1] for r in range(i, j)]  # type: ignore[index]
                reordered = "\n\n".join("\n\n".join(row[c] for row in col_rows) for c in range(k))
                orig_slice = "\n".join(pulled_raw + lines[i:j])
                if collections.Counter(re.sub(r"\s+", "", orig_slice)) != collections.Counter(re.sub(r"\s+", "", reordered)):
                    new_blocks.extend(pulled_raw)
                    new_blocks.extend(lines[i:j])
                else:
                    new_blocks.append(reordered)
                    changed_here = True
                    n_changed += 1
                    events.append(
                        {
                            "pillar": "v150_deinterleave_parallel_kv_prose",
                            "accepted": True,
                            "columns": k,
                            "kv_rows": run_len,
                            "header_rows": len(pre_rows),
                        }
                    )
                i = j
            if changed_here:
                out_parts.append("\n\n".join(b for b in new_blocks if b != ""))
            else:
                out_parts.append(part)
        return "".join(out_parts), n_changed

    pieces: list[str] = []
    pos = 0
    total_changed = 0
    for s, e in locked:
        if pos < s:
            t_chunk, ch = _transform_prose_chunk(cur_md[pos:s])
            pieces.append(t_chunk)
            total_changed += ch
        pieces.append(cur_md[s:e])
        pos = e
    if pos < len(cur_md):
        t_chunk, ch = _transform_prose_chunk(cur_md[pos:])
        pieces.append(t_chunk)
        total_changed += ch

    if total_changed == 0:
        return cur_md
    cand_md = "".join(pieces)
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=True, lock_formulas=True, lock_prose=False)
    return cand_md if ok_lock else cur_md


def split_stacked_tables_on_empty_separator(
    cur_md: str,
    layout: Any | None,
    events: list[dict[str, Any]],
    *,
    min_conf: float = 0.65,
) -> str:
    """Split a falsely merged stacked ``<table>`` along an all-empty interior separator ``<tr>``
    when layout detects more high-confidence tables than Stage-1 and the row immediately after
    the empty separator repeats >=50% (and >=2 cells) of row 0's column headers with >=4 rows
    in both resulting sub-tables. Zero VLM calls; strictly verifies FormulaLock + ProseLock.
    """
    if layout is None or not cur_md or "<table" not in cur_md.lower():
        return cur_md
    tbl_spans, _, _ = extract_locked_spans(cur_md)
    pp_tbls_hi = layout.blocks_by_category("table", min_conf=min_conf)
    if not tbl_spans or len(pp_tbls_hi) <= len(tbl_spans):
        return cur_md

    tr_re = re.compile(r"<tr\b[^>]*>.*?</tr>", re.I | re.S)
    cell_re = re.compile(r"<(t[dh])\b[^>]*>(.*?)</\1>", re.I | re.S)
    open_re = re.compile(r"^(<table\b[^>]*>)", re.I)

    replacements: dict[int, str] = {}
    for tidx, sp in enumerate(tbl_spans):
        tbl = sp.text
        if re.search(r"rowspan\s*=", tbl, re.I):
            continue
        m_open = open_re.match(tbl)
        if not m_open:
            continue
        open_tag = m_open.group(1)
        tr_matches = tr_re.findall(tbl)
        if len(tr_matches) < 9:
            continue
        rows_txt = [
            [re.sub(r"<[^>]+>", "", inner).strip() for _, inner in cell_re.findall(tr_s)]
            for tr_s in tr_matches
        ]
        split_idx = -1
        for i in range(4, len(rows_txt) - 4):
            if rows_txt[i] and all(c == "" for c in rows_txt[i]):
                top_hdr, bot_hdr = rows_txt[0], rows_txt[i + 1]
                if len(top_hdr) >= 3 and len(top_hdr) == len(bot_hdr):
                    nt = sum(1 for c in top_hdr if c)
                    nb = sum(1 for c in bot_hdr if c)
                    matches = sum(1 for a, b in zip(top_hdr, bot_hdr, strict=True) if a and a == b)
                    if matches >= 2 and (matches / float(max(1, min(nt, nb)))) >= 0.50:
                        split_idx = i
                        break
        if split_idx < 0:
            continue
        top_html = open_tag + "".join(tr_matches[:split_idx]) + "</table>"
        bot_html = open_tag + "".join(tr_matches[split_idx + 1 :]) + "</table>"
        replacements[tidx] = f"{top_html}\n\n{bot_html}"
        events.append(
            {
                "pillar": "v150_stacked_table_empty_sep_split",
                "table_idx": tidx,
                "accepted": True,
                "top_rows": split_idx,
                "bot_rows": len(tr_matches) - split_idx - 1,
                "pp_tables_hi": len(pp_tbls_hi),
            }
        )
    if not replacements:
        return cur_md
    out_parts: list[str] = []
    cursor = 0
    for tidx, sp in enumerate(tbl_spans):
        out_parts.append(cur_md[cursor : sp.start])
        out_parts.append(replacements.get(tidx, sp.text))
        cursor = sp.end
    out_parts.append(cur_md[cursor:])
    cand_md = "".join(out_parts)
    # Surrounding prose & formulas are byte-identical; only "\n\n" was inserted between split tables.
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=False)
    prose_orig = re.sub(r"\s+", "", TABLE_RE.sub("", cur_md))
    prose_cand = re.sub(r"\s+", "", TABLE_RE.sub("", cand_md))
    return cand_md if (ok_lock and prose_orig == prose_cand) else cur_md


def convert_pure_math_matrix_tables_to_array(
    cur_md: str,
    events: list[dict[str, Any]],
) -> str:
    """Convert a pure-math HTML matrix/array ``<table>`` on a display-formula page into a LaTeX ``\\begin{array}`` block.

    Fires strictly (0 VLM calls) when:
    - The page already contains ``>= 2`` display formulas (``$$...$$``).
    - The HTML ``<table>`` is rectangular (``2 <= rows <= 6``, ``2 <= cols <= 6``, uniform row width),
      has zero ``colspan``/``rowspan`` and zero nested HTML lists/tables, and ``4 <= cells <= 25``.
    - Every single cell is non-empty, wrapped in a single inline math expression ``$...$`` of length
      ``<= 28`` with zero CJK characters and zero multi-word prose, and at least one cell contains
      LaTeX/math syntax (``_``, ``^``, ``\\``, ``+``, ``-``, ``=``, ``<``, ``>``).
    """
    if not cur_md or "<table" not in cur_md.lower() or "$$" not in cur_md:
        return cur_md
    tbl_spans, fm_spans, _ = extract_locked_spans(cur_md)
    if not tbl_spans or len(fm_spans) < 2:
        return cur_md

    tr_re = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
    cell_re = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    prose_pair_re = re.compile(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}")
    math_syntax_re = re.compile(r"[_^\\+\-=<>]")

    replacements: dict[int, str] = {}
    for tidx, sp in enumerate(tbl_spans):
        tbl = sp.text
        low = tbl.lower()
        if "colspan" in low or "rowspan" in low or "<ul" in low or "<li" in low or low.count("<table") > 1:
            continue
        trs = tr_re.findall(tbl)
        if not (2 <= len(trs) <= 6):
            continue
        rows_math: list[list[str]] = []
        col_count = -1
        all_ok = True
        has_math_op = False
        for tr_inner in trs:
            cs = cell_re.findall(tr_inner)
            if not (2 <= len(cs) <= 6):
                all_ok = False
                break
            if col_count < 0:
                col_count = len(cs)
            elif len(cs) != col_count:
                all_ok = False
                break
            row_vals: list[str] = []
            for _tag, _attrs, raw_inner in cs:
                txt = re.sub(r"<[^>]+>", "", raw_inner).strip()
                if not (txt.startswith("$") and txt.endswith("$") and txt.count("$") == 2):
                    all_ok = False
                    break
                inner_math = txt[1:-1].strip()
                if (
                    not inner_math
                    or len(inner_math) > 28
                    or cjk_re.search(inner_math)
                    or prose_pair_re.search(inner_math)
                ):
                    all_ok = False
                    break
                if math_syntax_re.search(inner_math):
                    has_math_op = True
                row_vals.append(inner_math)
            if not all_ok:
                break
            rows_math.append(row_vals)
        total_cells = len(rows_math) * max(0, col_count)
        if (not all_ok) or (not has_math_op) or not (4 <= total_cells <= 25):
            continue
        col_spec = "|".join(["c"] * col_count)
        body_lines = [" & ".join(r) for r in rows_math]
        latex_arr = (
            "$$\n\\begin{array}{"
            + col_spec
            + "}\n"
            + " \\\\\n\\hline\n".join(body_lines)
            + "\n\\end{array}\n$$"
        )
        replacements[tidx] = latex_arr
        events.append(
            {
                "pillar": "v150_pure_math_matrix_to_array",
                "table_idx": tidx,
                "accepted": True,
                "rows": len(rows_math),
                "cols": col_count,
            }
        )

    if not replacements:
        return cur_md
    out_parts: list[str] = []
    cursor = 0
    for tidx, sp in enumerate(tbl_spans):
        out_parts.append(cur_md[cursor : sp.start])
        out_parts.append(replacements.get(tidx, sp.text))
        cursor = sp.end
    out_parts.append(cur_md[cursor:])
    return "".join(out_parts)


async def run_v14plus_multiview_consensus(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    default_prompt: str,
    max_tokens: int = 8192,
    crop_max_tokens: int = 4096,
    enable_table_consensus: bool = True,
    enable_formula_mbr: bool = True,
    force_table_mbr: bool = False,
    force_formula_mbr: bool = False,
    formula_mbr_syntactic_only: bool = False,
    skip_downscaled_fullpage_views: bool = False,
    max_input_pixels: int = 8_294_400,
    enable_financial_table_fastpath: bool = True,
    defer_intact_tables_to_stage4b: bool = False,
    table_visual_scorer: TableVisualScorerFn = score_table_candidates_batch,
) -> tuple[str, int]:
    """Run live Zero-LoRA Multi-Scale Table Consensus & 4-View Formula MBR under ProseLock."""
    tbl_spans, fm_spans, _ = extract_locked_spans(cur_md)
    pp_tbls = layout.blocks_by_category("table", min_conf=0.45) if layout is not None else []
    pp_fms = layout.blocks_by_category("display_formula", min_conf=0.45) if layout is not None else []

    flagged_tbl_idxs: list[int] = []
    tbl_boxes: dict[int, tuple[int, int, int, int]] = {}
    any_v1_damaged = False
    any_hdr_group = False
    if enable_table_consensus and tbl_spans:
        sorted_pp_t = _sorted_layout_blocks(pp_tbls, img_w=image.width, img_h=image.height)
        paired_1to1 = len(sorted_pp_t) == len(tbl_spans) and len(sorted_pp_t) > 0
        dense_highres = (image.width * image.height >= 3_500_000) and (max(len(pp_tbls), len(tbl_spans)) >= 4)
        for tidx, sp in enumerate(tbl_spans):
            dom = analyze_table_html_dom(sp.text)
            damaged = (
                (not dom.parseable)
                or dom.is_ragged
                or dom.has_body_or_trailing_empty_tr
                or dom.has_unclosed_tags
                or dom.has_rowspan_overflow
                or dom.col_collapsed
            )
            if damaged:
                any_v1_damaged = True
            has_sec_rows = _has_empty_padded_section_rows(sp.text)
            has_hdr_group = _has_empty_padded_header_group(sp.text)
            if has_hdr_group:
                any_hdr_group = True
            vis_weak = False
            vm_rb: float | None = None
            vm_topo: float | None = None
            if paired_1to1:
                bb = sorted_pp_t[tidx][1]
                tbl_boxes[tidx] = bb
                if not damaged and not force_table_mbr and not dense_highres:
                    need_vis_check = (not has_hdr_group) and (not has_sec_rows or enable_financial_table_fastpath)
                    if need_vis_check:
                        rb_c = image.crop((max(0, bb[0] - 4), max(0, bb[1] - 4), min(image.width, bb[2] + 4), min(image.height, bb[3] + 4)))
                        try:
                            vm = (await asyncio.to_thread(table_visual_scorer, rb_c, sp.text, [sp.text]))[0]
                        finally:
                            rb_c.close()
                        if vm.get("rb_available"):
                            vm_rb, vm_topo = float(vm.get("v1_rb", 1.0)), float(vm.get("v1_topo", 1.0))
                            if (
                                vm_rb < 0.56
                                or vm_topo < 0.50
                                or (dom.num_rows == 2 and vm_topo < 0.56)
                                or bool(vm.get("v1_col_collapse", False))
                            ):
                                vis_weak = True
            if (
                has_sec_rows
                and enable_financial_table_fastpath
                and (not damaged)
                and (not force_table_mbr)
                and (not vis_weak)
                and is_benign_financial_section_table(sp.text, dom=dom, v1_rb=vm_rb, v1_topo=vm_topo)
            ):
                has_sec_rows = False
                events.append(
                    {
                        "pillar": "v321_financial_section_fastpath",
                        "stage": "stage3",
                        "table_idx": tidx,
                        "exempted": True,
                        "reason": "verified_section_dividers",
                    }
                )
            has_sec_div = has_sec_rows or has_hdr_group
            if force_table_mbr or damaged or dense_highres or has_sec_div or vis_weak:
                flagged_tbl_idxs.append(tidx)

    need_formula_mbr = False
    if enable_formula_mbr and fm_spans:
        if force_formula_mbr:
            need_formula_mbr = True
        else:
            for sp in fm_spans:
                inner = sp.text[2:-2].strip()
                if (not is_strictly_balanced_latex_pure(inner)) or bool(detect_general_tex_anomalies(inner)):
                    need_formula_mbr = True
                    break
            if (not formula_mbr_syntactic_only) and (not need_formula_mbr) and len(pp_fms) == len(fm_spans) and pp_fms:
                for blk in pp_fms:
                    bb = blk.aabb(image.width, image.height)
                    if (bb[3] - bb[1]) <= 40:
                        need_formula_mbr = True
                        break

    if not flagged_tbl_idxs and not need_formula_mbr:
        return cur_md, 0

    # On pages already downscaled beyond max_input_pixels, full-page v2f (4.5MP) and v2h (8.29MP)
    # cannot exceed Stage-1 resolution; defer intact-grid tables to Stage-4B native-res crop rescue.
    if (
        skip_downscaled_fullpage_views
        and (image.width * image.height) > int(max_input_pixels) > 0
        and (not need_formula_mbr)
        and (not force_table_mbr)
        and (not any_v1_damaged)
    ):
        return cur_md, 0

    # When Stage-4B targeted crop/row-band/stripe rescue is active and only intact tables with
    # paired layout bboxes are flagged, skip redundant full-page v2f/v2h re-decodes.
    if (
        defer_intact_tables_to_stage4b
        and flagged_tbl_idxs
        and (not need_formula_mbr)
        and (not force_table_mbr)
        and (not any_v1_damaged)
        and (not any_hdr_group)
        and all(tidx in tbl_boxes for tidx in flagged_tbl_idxs)
    ):
        events.append(
            {
                "pillar": "v321_stage3_defer_to_stage4b",
                "flagged_tables": len(flagged_tbl_idxs),
                "deferred": True,
            }
        )
        return cur_md, 0

    calls = 0
    v2f_im = _resize_capped(image, 1.25, max_pixels=4_500_000)
    v2h_im = _resize_capped(image, 1.55, max_pixels=8_294_400)
    try:
        v2f_md, v2h_md = await asyncio.gather(
            invoke_vlm_view(vlm_fn, v2f_im, default_prompt, max_tokens),
            invoke_vlm_view(vlm_fn, v2h_im, default_prompt, max_tokens),
        )
        calls += 2
    finally:
        v2f_im.close()
        v2h_im.close()

    pre_md = cur_md
    seal_boxes = _extract_seal_boxes(layout, img_w=image.width, img_h=image.height)
    if flagged_tbl_idxs:
        cur_md, c_tbl = await _run_v14plus_table_consensus_pass(
            image,
            cur_md,
            tbl_spans,
            flagged_tbl_idxs,
            tbl_boxes,
            len(pp_tbls),
            v2f_md,
            v2h_md,
            vlm_fn,
            events,
            crop_max_tokens=crop_max_tokens,
            seal_boxes=seal_boxes,
        )
        calls += c_tbl
    if need_formula_mbr:
        cur_md, c_fm = await _run_v14plus_formula_mbr_pass(image, cur_md, pp_fms, v2f_md, v2h_md, vlm_fn, events)
        calls += c_fm

    ok_final, _ = verify_v150_markdown_locks(pre_md, cur_md, lock_tables=False, lock_formulas=False, lock_prose=True)
    return (cur_md if ok_final else pre_md), calls


# ---------------------------------------------------------------------------
# Stage 4A & 4B: Render-Back Best-of-4 + P4_ROT90 + Giant Row-Chunk Table Rescue
# ---------------------------------------------------------------------------


def _compute_safe_horizontal_pads(
    bbox: Sequence[int],
    layout_blocks: Sequence[Any] | None,
    img_w: int,
    img_h: int,
    *,
    base_pad_x: int = 36,
    max_pad_x: int = 72,
    min_pad_x: int = 12,
) -> tuple[int, int]:
    """Compute layout-aware horizontal crop padding that expands on clear margins and clamps before neighbors."""
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    desired = min(int(max_pad_x), max(int(base_pad_x), int(round(0.05 * bw))))
    pad_l = desired
    pad_r = desired
    if not layout_blocks:
        return pad_l, pad_r
    for blk in layout_blocks:
        try:
            ob, conf = block_aabb_and_conf(blk, img_w, img_h)
        except Exception:  # noqa: BLE001
            continue
        if conf < 0.30:
            continue
        ox1, oy1, ox2, oy2 = ob
        ow, oh = max(1, ox2 - ox1), max(1, oy2 - oy1)
        ov_y = max(0, min(y2, oy2) - max(y1, oy1))
        if ov_y < 0.15 * float(min(bh, oh)):
            continue
        # Skip the target block itself or strongly overlapping detections of the same table
        ov_x = max(0, min(x2, ox2) - max(x1, ox1))
        inter = ov_x * ov_y
        union = (bw * bh) + (ow * oh) - inter
        if union > 0 and (float(inter) / float(union)) >= 0.30:
            continue
        if ox2 <= x1 + 8:
            gap_l = max(0, x1 - ox2)
            pad_l = min(pad_l, max(int(min_pad_x), gap_l // 2))
        elif ox1 >= x2 - 8:
            gap_r = max(0, ox1 - x2)
            pad_r = min(pad_r, max(int(min_pad_x), gap_r // 2))
    return pad_l, pad_r


def build_v148_four_views(
    rgb_page: Image.Image,
    bbox: Sequence[int],
    *,
    v1_html: str = "",
    default_prompt: str = "",
    max_pixels: int = 3_500_000,
    large_crop_max_pixels: int = 6_000_000,
    layout_blocks: Sequence[Any] | None = None,
    highres_ondemand_enabled: bool = False,
    seal_boxes: Sequence[Sequence[int]] | None = None,
    has_red_seal: bool | None = None,
    red_ratio_thresh: float = 0.008,
    blur_var_thresh: float = INK_BLUR_VAR_THRESH,
    protect_all_seal_views: bool = False,
) -> tuple[list[dict[str, Any]], Image.Image]:
    """Build 4 diverse, independent high-res views + Render-Back crop (red-seal & blur aware)."""
    iw, ih = rgb_page.size
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    raw_box_px = max(1, (x2 - x1) * (y2 - y1))
    eff_max_pixels = (
        min(int(large_crop_max_pixels), max(int(max_pixels), raw_box_px))
        if highres_ondemand_enabled
        else int(max_pixels)
    )
    rb_crop_raw = rgb_page.crop((max(0, x1 - 4), max(0, y1 - 4), min(iw, x2 + 4), min(ih, y2 + 4)))
    seal_overlap = _bbox_overlaps_any((x1, y1, x2, y2), seal_boxes) if seal_boxes else False
    if has_red_seal is not None:
        red_seal_detected = bool(has_red_seal)
    else:
        red_seal_detected, _, _ = detect_red_seal_in_crop(
            rb_crop_raw,
            seal_overlap=seal_overlap,
            red_ratio_thresh=float(red_ratio_thresh),
        )
    if red_seal_detected:
        rb_crop, _ = suppress_red_seal_rgb(rb_crop_raw)
        rb_crop_raw.close()
    else:
        rb_crop = rb_crop_raw

    blur_var = compute_ink_laplacian_blur_var(rb_crop)
    is_blurry = (blur_var > 1e-3) and (blur_var < float(blur_var_thresh))

    raw16 = rgb_page.crop((max(0, x1 - 16), max(0, y1 - 16), min(iw, x2 + 16), min(ih, y2 + 16)))
    raw24 = rgb_page.crop((max(0, x1 - 24), max(0, y1 - 24), min(iw, x2 + 24), min(ih, y2 + 24)))
    if highres_ondemand_enabled:
        pad_l, pad_r = _compute_safe_horizontal_pads((x1, y1, x2, y2), layout_blocks, iw, ih)
    else:
        pad_l, pad_r = 36, 36
    raw36 = rgb_page.crop((max(0, x1 - pad_l), max(0, y1 - 36), min(iw, x2 + pad_r), min(ih, y2 + 36)))
    work16 = raw16
    work36 = raw36
    try:
        if red_seal_detected and protect_all_seal_views:
            work16, _ = suppress_red_seal_rgb(raw16)
            work36, _ = suppress_red_seal_rgb(raw36)
        v1_scaled = _resize_capped(work16, 2.0, max_pixels=eff_max_pixels)
        v1_im = ImageOps.expand(v1_scaled, border=24, fill=(255, 255, 255))
        v1_scaled.close()

        if red_seal_detected:
            raw24_clean, _ = suppress_red_seal_rgb(raw24)
            v2_scaled = _resize_capped(raw24_clean, 2.2, max_pixels=eff_max_pixels)
            raw24_clean.close()
            v2_enh = _apply_gentle_unsharp_mask(v2_scaled, sigma=1.0, amount=1.45)
            v2_scaled.close()
            v2_im = ImageOps.expand(v2_enh, border=24, fill=(255, 255, 255))
            v2_enh.close()
            v2_view_id = "v2_redseal_clean_2p2x"
        else:
            v2_scaled = _resize_capped(raw24, 2.0, max_pixels=eff_max_pixels)
            v2_enh = _micro_deskew_and_gentle_clahe(v2_scaled)
            v2_scaled.close()
            if is_blurry:
                v2_sharp = _apply_gentle_unsharp_mask(v2_enh, sigma=1.0, amount=1.45)
                v2_enh.close()
                v2_enh = v2_sharp
            v2_im = ImageOps.expand(v2_enh, border=24, fill=(255, 255, 255))
            v2_enh.close()
            v2_view_id = "v2_clahe2x_t0"

        v3_scale = 1.8 if (highres_ondemand_enabled and max(pad_l, pad_r) >= 48) else 1.5
        v3_im = _resize_capped(work36, v3_scale, max_pixels=eff_max_pixels)

        v4_scaled = _resize_capped(work16, 2.2, max_pixels=eff_max_pixels)
        if is_blurry:
            v4_sharp = _apply_gentle_unsharp_mask(v4_scaled, sigma=1.0, amount=1.45)
            v4_scaled.close()
            v4_scaled = v4_sharp
        v4_im = ImageOps.expand(v4_scaled, border=24, fill=(255, 255, 255))
        v4_scaled.close()
    finally:
        if work16 is not raw16:
            work16.close()
        if work36 is not raw36:
            work36.close()
        raw16.close()
        raw24.close()
        raw36.close()

    needs_math = bool(v1_html) and table_needs_cellmath_view(v1_html)
    if default_prompt and needs_math:
        # Native document prompt preserves inline LaTeX cell formatting on math-bearing tables
        # while keeping clean crop prompts for non-math tables and explicit-span diversity.
        v1_prompt = default_prompt
        v3_prompt = default_prompt
    else:
        v1_prompt = TABLE_CROP_PROMPT
        has_sec_div = bool(v1_html) and (
            _has_empty_padded_section_rows(v1_html) or _has_empty_padded_header_group(v1_html)
        )
        if highres_ondemand_enabled and default_prompt and not has_sec_div:
            v3_prompt = default_prompt
        else:
            v3_prompt = CELLMATH_TABLE_PROMPT if (not v1_html or needs_math) else TABLE_CROP_PROMPT
    views = [
        {"view_id": "v1_tight2x_t0", "image": v1_im, "prompt": v1_prompt, "temperature": 0.0, "top_p": 1.0},
        {"view_id": v2_view_id, "image": v2_im, "prompt": TABLE_EXPLICIT_PROMPT, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "v3_ctx1p5x_t0", "image": v3_im, "prompt": v3_prompt, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "v4_tight2p2x_t0", "image": v4_im, "prompt": TABLE_CROP_PROMPT, "temperature": 0.0, "top_p": 1.0},
    ]
    return views, rb_crop


def _build_v150_highres_ondemand_view(
    rgb_page: Image.Image,
    bbox: Sequence[int],
    *,
    default_prompt: str = "",
    layout_blocks: Sequence[Any] | None = None,
    max_pixels: int = 6_000_000,
    has_red_seal: bool = False,
    is_blurry: bool = False,
) -> tuple[list[dict[str, Any]], Image.Image]:
    """Build 1 deterministic native high-res crop view (`T=0`) with layout-safe padding + RB crop."""
    iw, ih = rgb_page.size
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    rb_crop_raw = rgb_page.crop((max(0, x1 - 4), max(0, y1 - 4), min(iw, x2 + 4), min(ih, y2 + 4)))
    if has_red_seal:
        rb_crop, _ = suppress_red_seal_rgb(rb_crop_raw)
        rb_crop_raw.close()
    else:
        rb_crop = rb_crop_raw

    pad_l, pad_r = _compute_safe_horizontal_pads(
        (x1, y1, x2, y2), layout_blocks, iw, ih, base_pad_x=16, max_pad_x=24, min_pad_x=8
    )
    raw = rgb_page.crop((max(0, x1 - pad_l), max(0, y1 - 24), min(iw, x2 + pad_r), min(ih, y2 + 24)))
    try:
        work = raw
        if has_red_seal:
            work, _ = suppress_red_seal_rgb(raw)
        v_scaled = _resize_capped(work, 1.5, max_pixels=max_pixels)
        if work is not raw:
            work.close()
        if has_red_seal or is_blurry:
            v_sharp = _apply_gentle_unsharp_mask(v_scaled, sigma=1.0, amount=1.45)
            v_scaled.close()
            v_scaled = v_sharp
        v_im = ImageOps.expand(v_scaled, border=24, fill=(255, 255, 255))
        v_scaled.close()
    finally:
        raw.close()
    prompt = default_prompt if default_prompt else TABLE_CROP_PROMPT
    return (
        [{"view_id": "v1_highres_ondemand_t0", "image": v_im, "prompt": prompt, "temperature": 0.0, "top_p": 1.0}],
        rb_crop,
    )


def _build_v150_focused_clean_view(
    rgb_page: Image.Image,
    bbox: Sequence[int],
    *,
    has_red_seal: bool,
    is_blurry: bool,
    max_pixels: int = 3_500_000,
) -> tuple[list[dict[str, Any]], Image.Image]:
    """Build a single fast deterministic clean view (`v2_redseal_clean_2p2x` or `v2_blur_sharp_2p2x`) + RB crop."""
    iw, ih = rgb_page.size
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    rb_crop_raw = rgb_page.crop((max(0, x1 - 4), max(0, y1 - 4), min(iw, x2 + 4), min(ih, y2 + 4)))
    if has_red_seal:
        rb_crop, _ = suppress_red_seal_rgb(rb_crop_raw)
        rb_crop_raw.close()
    else:
        rb_crop = rb_crop_raw

    raw24 = rgb_page.crop((max(0, x1 - 24), max(0, y1 - 24), min(iw, x2 + 24), min(ih, y2 + 24)))
    try:
        if has_red_seal:
            raw24_clean, _ = suppress_red_seal_rgb(raw24)
            v_scaled = _resize_capped(raw24_clean, 2.2, max_pixels=max_pixels)
            raw24_clean.close()
            v_enh = _apply_gentle_unsharp_mask(v_scaled, sigma=1.0, amount=1.45)
            v_scaled.close()
            v_im = ImageOps.expand(v_enh, border=24, fill=(255, 255, 255))
            v_enh.close()
            view_id = "v2_redseal_clean_2p2x"
            prompt = TABLE_EXPLICIT_PROMPT
        else:
            v_scaled = _resize_capped(raw24, 2.2, max_pixels=max_pixels)
            if is_blurry:
                v_enh = _apply_gentle_unsharp_mask(v_scaled, sigma=1.0, amount=1.45)
                v_scaled.close()
            else:
                v_enh = v_scaled
            v_im = ImageOps.expand(v_enh, border=24, fill=(255, 255, 255))
            v_enh.close()
            view_id = "v2_blur_sharp_2p2x"
            prompt = TABLE_CROP_PROMPT
    finally:
        raw24.close()

    return (
        [{"view_id": view_id, "image": v_im, "prompt": prompt, "temperature": 0.0, "top_p": 1.0}],
        rb_crop,
    )


def build_p4_upright_four_views(
    rgb_page: Image.Image,
    bbox: Sequence[int],
    *,
    direction: str,
    v1_html: str = "",
    default_prompt: str = "",
    max_pixels: int = 3_500_000,
) -> tuple[list[dict[str, Any]], Image.Image]:
    """Build 4 diverse upright views + upright Render-Back crop for a confirmed 90°/270° table."""
    iw, ih = rgb_page.size
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    tight_raw = rgb_page.crop((max(0, x1 - 4), max(0, y1 - 4), min(iw, x2 + 4), min(ih, y2 + 4)))
    pad16_raw = rgb_page.crop((max(0, x1 - 16), max(0, y1 - 16), min(iw, x2 + 16), min(ih, y2 + 16)))
    try:
        rb_crop_upright = _rotate_pil_direction(tight_raw, direction)
        up16 = _rotate_pil_direction(pad16_raw, direction)
    finally:
        tight_raw.close()
        pad16_raw.close()

    try:
        v1_im = ImageOps.expand(_resize_capped(up16, 1.8, max_pixels=max_pixels), border=24, fill=(255, 255, 255))
        v2_im = ImageOps.expand(_resize_capped(up16, 2.2, max_pixels=max_pixels), border=28, fill=(255, 255, 255))
        v3_im = ImageOps.expand(_resize_capped(rb_crop_upright, 1.6, max_pixels=max_pixels), border=20, fill=(255, 255, 255))
        v4_im = ImageOps.expand(_resize_capped(up16, 2.0, max_pixels=max_pixels), border=24, fill=(255, 255, 255))
    finally:
        up16.close()

    # Keep explicit table crop prompts for upright 90/270-degree views to preserve full row recall;
    # cluster_clean_table_views losslessly restores inline LaTeX cell markup from v1.
    u1_prompt = TABLE_CROP_PROMPT
    views = [
        {"view_id": "p4_u1_1p8x_t0", "image": v1_im, "prompt": u1_prompt, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "p4_u2_2p2x_expl", "image": v2_im, "prompt": TABLE_EXPLICIT_PROMPT, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "p4_u3_1p6x_tight", "image": v3_im, "prompt": u1_prompt, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "p4_u4_2p0x_expl", "image": v4_im, "prompt": TABLE_EXPLICIT_PROMPT, "temperature": 0.0, "top_p": 1.0},
    ]
    return views, rb_crop_upright


def confirm_upright_rotation_zero_gt(
    crop_rgb: Image.Image,
    v1_html: str,
    *,
    table_visual_scorer: TableVisualScorerFn = score_table_candidates_batch,
) -> dict[str, Any]:
    """0-VLM orientation confirmation comparing ``v1`` visual alignment on ``0°`` vs ``90°CW`` vs ``90°CCW``."""
    v1_p9c, _ = normalize_table_html_p9c(v1_html)
    crop_cw = _rotate_pil_direction(crop_rgb, "rot90_cw")
    crop_ccw = _rotate_pil_direction(crop_rgb, "rot90_ccw")
    try:
        m0 = table_visual_scorer(crop_rgb, v1_p9c, [v1_p9c])[0]
        mcw = table_visual_scorer(crop_cw, v1_p9c, [v1_p9c])[0]
        mccw = table_visual_scorer(crop_ccw, v1_p9c, [v1_p9c])[0]
    finally:
        crop_cw.close()
        crop_ccw.close()

    if not (m0.get("rb_available") and mcw.get("rb_available") and mccw.get("rb_available")):
        return {"confirmed": False, "best_dir": "rot90_cw", "reason": "rb_unavailable"}

    rb0, tp0 = float(m0.get("v1_rb", 0.0)), float(m0.get("v1_topo", 0.0))
    rb_cw, tp_cw = float(mcw.get("v1_rb", 0.0)), float(mcw.get("v1_topo", 0.0))
    rb_ccw, tp_ccw = float(mccw.get("v1_rb", 0.0)), float(mccw.get("v1_topo", 0.0))

    if (rb_cw + 0.35 * tp_cw) >= (rb_ccw + 0.35 * tp_ccw):
        best_dir, best_rb, best_tp = "rot90_cw", rb_cw, tp_cw
    else:
        best_dir, best_rb, best_tp = "rot90_ccw", rb_ccw, tp_ccw

    confirmed = (
        (best_rb >= rb0 + 0.04)
        or (best_tp >= tp0 + 0.10)
        or (best_rb >= rb0 + 0.015 and best_tp >= tp0 + 0.050)
    ) and (best_rb >= rb0 - 0.05)
    return {
        "confirmed": bool(confirmed),
        "best_dir": best_dir,
        "rb_0": round(rb0, 4),
        "topo_0": round(tp0, 4),
        "upright_rb": round(best_rb, 4),
        "upright_topo": round(best_tp, 4),
    }


def _count_ragged_rows(table_html: str, mode_cols: int) -> int:
    """Count rows whose rowspan-aware visual column width differs from ``mode_cols``."""
    widths = compute_rowspan_aware_row_widths(table_html)
    if not widths:
        return 9999
    return sum(1 for w in widths if w != int(mode_cols))


def cluster_clean_table_views(
    v1_p9c: str,
    view_htmls: dict[str, str],
    *,
    allow_near_clean_broken_rescue: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Normalize, DOM-filter, and cluster agreeing views (``TEDS_S >= 0.94, TEDS >= 0.88``)."""
    clean_items: list[tuple[str, str]] = []
    near_clean_items: list[tuple[str, str]] = []
    view_status: dict[str, str] = {}
    v1_dollars = v1_p9c.count("$")
    v1_dom = analyze_table_html_dom(v1_p9c) if allow_near_clean_broken_rescue else None
    for vid, raw_h in view_htmls.items():
        if not raw_h:
            view_status[vid] = "empty"
            continue
        p9c, _ = normalize_table_html_p9c(raw_h)
        p9c_rs, rs_fixed = repair_spilling_rowspan_html(p9c)
        if rs_fixed:
            p9c = p9c_rs
        if v1_dollars >= 4:
            p9c = restore_v1_cell_math_formatting(v1_p9c, p9c)
        if not _is_clean_table_dom(p9c):
            view_status[vid] = "dom_unhealthy"
            if allow_near_clean_broken_rescue and v1_dom is not None:
                c_dom = analyze_table_html_dom(p9c)
                if (
                    c_dom.parseable
                    and (not c_dom.has_unclosed_tags)
                    and (not c_dom.has_rowspan_overflow)
                    and (not c_dom.col_collapsed)
                    and (not has_table_repetition_loop_pure(p9c))
                    and c_dom.num_rows >= max(2, v1_dom.num_rows)
                    and c_dom.mode_cols >= v1_dom.mode_cols + 1
                    and _count_ragged_rows(p9c, c_dom.mode_cols) <= max(2, int(0.15 * max(1, c_dom.num_rows)))
                ):
                    near_clean_items.append((vid, p9c))
            continue
        t_v1, ts_v1 = compute_pairwise_teds_pair(v1_p9c, p9c)
        if p9c == v1_p9c or (t_v1 == 1.0 and ts_v1 == 1.0):
            view_status[vid] = "identical_to_v1"
            continue
        view_status[vid] = "clean_distinct"
        clean_items.append((vid, p9c))

    if (not clean_items) and near_clean_items:
        for vid, p9c in near_clean_items:
            view_status[vid] = "near_clean_col_rescue"
            clean_items.append((vid, p9c))

    clusters: list[list[tuple[str, str]]] = []
    for vid, ch in clean_items:
        placed = False
        for cl in clusters:
            t, ts = compute_pairwise_teds_pair(ch, cl[0][1])
            if ts >= 0.94 and t >= 0.88:
                cl.append((vid, ch))
                placed = True
                break
        if not placed:
            clusters.append([(vid, ch)])

    out: list[dict[str, Any]] = []
    for cl in clusters:
        t0_members = [m for m in cl if "_t02" not in m[0]]
        pool = t0_members if t0_members else cl
        if v1_dollars >= 4 and len(pool) > 1:
            rep_vid, rep_html = max(pool, key=lambda m: min(m[1].count("$"), v1_dollars))
        elif len(pool) > 1:
            clean_pref = [m for m in pool if m[0] in ("v2_redseal_clean_2p2x", "v2_blur_sharp_2p2x")]
            rep_vid, rep_html = clean_pref[0] if clean_pref else pool[0]
        else:
            rep_vid, rep_html = pool[0]
        out.append({"rep_view": rep_vid, "cand_html": rep_html, "agree_views": [m[0] for m in cl], "n_agree": len({m[0] for m in cl})})
    return out, view_status


_EMPTY_PAREN_PLACEHOLDER_RE = re.compile(r"^[\(\（\[\【][\)\）\]\】]$")
_VALID_FIN_THOUSANDS_RE = re.compile(r"^[+-]?(?:\(?[$¥€£]?)?\d{1,3}(?:,\d{3})+(?:\.\d{2,4})?\)?$")


def _extract_table_cell_rows(table_html: str) -> list[list[str]]:
    parsed = _parse_table_dom_lossless(table_html)
    if parsed is not None:
        _, rows, _ = parsed
        return [[_cell_visible_text(c.inner_html) for c in row] for row in rows]
    parser = _RowStructParser()
    parser.feed(table_html or "")
    return [[txt for _rs, _cs, txt in row] for row in parser.rows]


def _analyze_samegrid_cell_recovery(v1_p9c: str, cand_p9c: str) -> dict[str, Any]:
    """Compare aligned cells on an identical-grid table to detect genuine red-seal/blur content recovery."""
    v1_rows = _extract_table_cell_rows(v1_p9c)
    cand_rows = _extract_table_cell_rows(cand_p9c)
    orig_digits_total = len(re.findall(r"\d", _visible_text_latex_invariant(v1_p9c)))
    cand_digits_total = len(re.findall(r"\d", _visible_text_latex_invariant(cand_p9c)))
    any_digit_drop = cand_digits_total < orig_digits_total

    filled_empty_or_paren = False
    header_or_note_char_recovery = False
    fin_punct_improved = 0
    fin_punct_degraded = 0
    non_punct_orig_nums: list[str] = []
    non_punct_cand_nums: list[str] = []

    aligned = len(v1_rows) == len(cand_rows) and len(v1_rows) > 0
    if aligned:
        for r1, r2 in zip(v1_rows, cand_rows, strict=True):
            if len(r1) != len(r2):
                aligned = False
                break
            for old_txt, new_txt in zip(r1, r2, strict=True):
                o_cmp = re.sub(r"\s+", "", old_txt)
                n_cmp = re.sub(r"\s+", "", new_txt)
                if o_cmp == n_cmp:
                    if o_cmp:
                        non_punct_orig_nums.extend(x.replace(",", "") for x in NUM_TOKEN_RE.findall(old_txt))
                        non_punct_cand_nums.extend(x.replace(",", "") for x in NUM_TOKEN_RE.findall(new_txt))
                    continue

                old_digits = re.findall(r"\d", o_cmp)
                new_digits = re.findall(r"\d", n_cmp)
                if len(new_digits) < len(old_digits):
                    any_digit_drop = True

                # (a) Empty cell or empty-paren placeholder `( )` / `（）` / `()` filled with content
                if not o_cmp and len(n_cmp) >= 1:
                    filled_empty_or_paren = True
                elif _EMPTY_PAREN_PLACEHOLDER_RE.fullmatch(o_cmp) and len(
                    re.sub(r"[\(\（\[\【\)\）\]\】]", "", n_cmp)
                ) >= 1:
                    filled_empty_or_paren = True

                # (c) Short/header/note cell character recovery without losing digits (e.g. `附注` -> `附注五`)
                o_norm = o_cmp.replace("（", "(").replace("）", ")")
                n_norm = n_cmp.replace("（", "(").replace("）", ")")
                digits_preserved_in_cell = (
                    len(new_digits) >= len(old_digits)
                    and not (collections.Counter(old_digits) - collections.Counter(new_digits))
                )
                if (
                    o_norm
                    and digits_preserved_in_cell
                    and len(n_norm) >= len(o_norm) + 1
                    and (o_norm in n_norm or n_norm in o_norm)
                ):
                    header_or_note_char_recovery = True

                # (d) Financial comma/dot punctuation improvement with identical digits
                o_nosep = re.sub(r"[,\.\s]", "", o_cmp)
                n_nosep = re.sub(r"[,\.\s]", "", n_cmp)
                is_fin_punct_pair = False
                if len(old_digits) >= 4 and o_nosep == n_nosep:
                    o_valid = bool(_VALID_FIN_THOUSANDS_RE.fullmatch(o_cmp))
                    n_valid = bool(_VALID_FIN_THOUSANDS_RE.fullmatch(n_cmp))
                    if n_valid and not o_valid:
                        fin_punct_improved += 1
                        is_fin_punct_pair = True
                    elif o_valid and not n_valid:
                        fin_punct_degraded += 1
                if not is_fin_punct_pair:
                    non_punct_orig_nums.extend(x.replace(",", "") for x in NUM_TOKEN_RE.findall(old_txt))
                    non_punct_cand_nums.extend(x.replace(",", "") for x in NUM_TOKEN_RE.findall(new_txt))

    fin_punct_fix = (fin_punct_improved > 0) and (fin_punct_degraded == 0)
    if non_punct_orig_nums:
        c_ref = collections.Counter(non_punct_orig_nums)
        c_cand = collections.Counter(non_punct_cand_nums)
        inter = sum(min(cnt, c_cand.get(k, 0)) for k, cnt in c_ref.items())
        non_punct_num_pres = round(float(inter) / float(len(non_punct_orig_nums)), 4)
    else:
        non_punct_num_pres = 1.0

    return {
        "aligned": aligned,
        "any_digit_drop": any_digit_drop,
        "filled_empty_or_paren": filled_empty_or_paren,
        "header_or_note_char_recovery": header_or_note_char_recovery,
        "financial_punct_fix": fin_punct_fix,
        "non_punct_num_pres": non_punct_num_pres,
        "non_punct_orig_num_count": len(non_punct_orig_nums),
    }


def _evaluate_samegrid_g1_recovery(
    v1_p9c: str,
    cand_p9c: str,
    obs: Any,
    dom_v1: Any,
    dom_c: Any,
    *,
    n_agree: int,
    has_red_seal: bool,
    is_low_blur: bool,
    is_downscaled_page: bool = False,
    v1_rb: float,
    cand_rb: float,
    raw_rb_delta: float,
    topo_avail: bool,
    delta_topo: float,
    audit: dict[str, Any],
) -> tuple[bool, str, dict[str, Any]]:
    """Evaluate bounded same-grid cell recovery (red-seal/blur, downscaled high-res, or 3-of-4 consensus)."""
    if has_red_seal or is_low_blur:
        rec = _analyze_samegrid_cell_recovery(v1_p9c, cand_p9c)
        audit["cell_recovery"] = rec
        if rec["financial_punct_fix"]:
            num_pres_ok = rec["non_punct_orig_num_count"] < 4 or rec["non_punct_num_pres"] >= 0.99
        else:
            num_pres_ok = obs.orig_num_count < 4 or obs.num_pres >= 0.99
        genuine_recovery = (
            rec["filled_empty_or_paren"]
            or (obs.delta_empty_cells < 0 and obs.vis_char_delta >= 0)
            or rec["header_or_note_char_recovery"]
            or rec["financial_punct_fix"]
            or (is_low_blur and (cand_rb - v1_rb) >= 0.015)
        )
        if (
            dom_c.is_healthy
            and (not obs.cand_has_loop)
            and obs.cand_tr == obs.orig_tr
            and dom_c.mode_cols == dom_v1.mode_cols
            and obs.char_pres >= 0.96
            and (not rec["any_digit_drop"])
            and num_pres_ok
            and obs.delta_empty_cells <= 0
            and obs.vis_char_delta >= 0
            and raw_rb_delta >= -0.025
            and genuine_recovery
        ):
            return True, "ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY", audit
    if is_downscaled_page:
        rec_ds = _analyze_samegrid_cell_recovery(v1_p9c, cand_p9c)
        audit["cell_recovery"] = rec_ds
        vis_confirmed = (
            (n_agree >= 2 and raw_rb_delta >= 0.008 and (not topo_avail or delta_topo >= 0.002))
            or (raw_rb_delta >= 0.025 and topo_avail and delta_topo >= 0.015)
        )
        if (
            dom_c.is_healthy
            and (not obs.cand_has_loop)
            and obs.cand_tr == obs.orig_tr
            and dom_c.mode_cols == dom_v1.mode_cols
            and obs.char_pres >= 0.94
            and (not rec_ds["any_digit_drop"])
            and obs.delta_empty_cells <= 0
            and obs.vis_char_delta >= 0
            and cand_rb >= 0.50
            and vis_confirmed
        ):
            return True, "ACCEPT_V150_DOWNSCALED_HIGHRES_CELL_RECOVERY", audit
    if (
        n_agree >= 3
        and dom_c.is_healthy
        and (not obs.cand_has_loop)
        and obs.char_pres >= 0.96
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.999)
        and obs.delta_empty_cells <= 0
        and obs.vis_char_delta >= 0
        and raw_rb_delta >= 0.007
        and topo_avail
        and delta_topo >= 0.002
        and cand_rb >= 0.48
    ):
        rec_hc = _analyze_samegrid_cell_recovery(v1_p9c, cand_p9c)
        audit["cell_recovery"] = rec_hc
        if not rec_hc["any_digit_drop"]:
            return True, "ACCEPT_V150_HIGH_CONSENSUS_VISUAL_CELL_UPGRADE", audit
    return False, "reject_G1_identical_structure_churn", audit


def evaluate_v148_table_candidate_gate(
    v1_p9c: str,
    cand_p9c: str,
    *,
    n_agree: int,
    grid_n_agree: int | None = None,
    span_struct_n_agree: int | None = None,
    ctx_before: str = "",
    ctx_after: str = "",
    vis_metrics: dict[str, Any] | None = None,
    require_topo: bool = True,
    enable_visual_uncollapse: bool = True,
    enable_header_row_recovery: bool = True,
    ignore_trivial_latex_scripts: bool = False,
    has_red_seal: bool = False,
    is_low_blur: bool = False,
    is_downscaled_page: bool = False,
    enable_highres_ondemand_gates: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Evaluate a clean table candidate against general ``G1..G7`` + ``W1`` + ``T1..T4`` + physical visual gates."""
    obs = compute_table_observable_metrics(v1_p9c, cand_p9c)
    dom_v1, dom_c = obs.v1_health, obs.cand_health
    v1_broken = (
        (not dom_v1.parseable)
        or dom_v1.is_ragged
        or dom_v1.has_unclosed_tags
        or dom_v1.col_collapsed
        or dom_v1.has_rowspan_overflow
    )
    vm = vis_metrics or {}
    v1_teds, v1_teds_s = compute_pairwise_teds_pair(v1_p9c, cand_p9c)
    tok_f1 = round(_token_f1(v1_p9c, cand_p9c), 5)
    audit: dict[str, Any] = {
        "n_agree": n_agree,
        "v1_broken": v1_broken,
        "v1_teds": v1_teds,
        "v1_teds_s": v1_teds_s,
        "token_f1": tok_f1,
        "orig_tr": obs.orig_tr,
        "cand_tr": obs.cand_tr,
        "orig_cols": dom_v1.mode_cols,
        "cand_cols": dom_c.mode_cols,
        "char_pres": obs.char_pres,
        "num_pres": obs.num_pres,
        "vis_char_delta": obs.vis_char_delta,
        "vis_char_ratio": obs.vis_char_ratio,
        "delta_empty_cells": obs.delta_empty_cells,
        "vis_metrics": vm,
    }

    if has_severe_latex_strip(v1_p9c, cand_p9c, ignore_trivial_scripts=ignore_trivial_latex_scripts):
        return False, "reject_v150_latex_strip", audit

    orig_br, cand_br = len(re.findall(r"<br\b", v1_p9c, re.IGNORECASE)), len(re.findall(r"<br\b", cand_p9c, re.IGNORECASE))
    if obs.cand_tr < obs.orig_tr and (obs.cand_tr < max(2, int(math.floor(0.50 * obs.orig_tr))) or cand_br > orig_br + 1):
        return False, "reject_G6_tr_to_br_row_collapse", audit
    if not v1_broken:
        if obs.orig_tr < 2 or (obs.cand_tr > obs.orig_tr and orig_br > 0 and obs.vis_char_delta <= 2):
            return False, "reject_G6_single_row_or_br_split", audit
        if dom_v1.nonempty_cells < 6:
            return False, "reject_G7_trivial_empty_form_box", audit

    if not vm.get("rb_available"):
        return False, "reject_V148_rb_unavailable", audit
    rb_delta = float(vm.get("rb_delta", -1.0))
    v1_rb, cand_rb = float(vm.get("v1_rb", 1.0)), float(vm.get("cand_rb", 0.0))
    v1_sf, cand_sf = float(vm.get("v1_struct_factor", 1.0)), float(vm.get("cand_struct_factor", 0.0))
    raw_rb_delta = round((cand_rb / max(0.5, cand_sf)) - (v1_rb / max(0.5, v1_sf)), 6)
    audit["raw_rb_delta"] = raw_rb_delta
    if cand_sf < v1_sf:
        return False, "reject_V148_struct_factor_drop", audit

    topo_avail = bool(vm.get("topo_available", False))
    if not topo_avail and require_topo:
        return False, "reject_V148_topo_unavailable", audit
    v1_topo = float(vm.get("v1_topo", 1.0)) if topo_avail else 1.0
    delta_topo = float(vm.get("delta_topo", 0.0)) if topo_avail else 0.0
    v1_cc, cand_cc = bool(vm.get("v1_col_collapse", False)), bool(vm.get("cand_col_collapse", False))
    if cand_cc and not v1_cc:
        return False, "reject_V148_new_col_collapse", audit
    if not bool(vm.get("cand_span_balance_ok", True)):
        return False, "reject_V148_span_unbalanced", audit
    fixed_cc = v1_cc and not cand_cc

    # Tier 1: Broken/Ragged v1 DOM rescue
    if v1_broken:
        row_drop_safe = (obs.cand_tr >= obs.orig_tr) or (obs.delta_empty_cells <= -10)
        if (
            dom_c.is_healthy
            and row_drop_safe
            and obs.char_pres >= 0.85
            and (obs.orig_num_count < 4 or obs.num_pres >= 0.85)
            and raw_rb_delta >= 0.020
            and (delta_topo >= 0.015 or fixed_cc)
            and (n_agree >= 2 or raw_rb_delta >= 0.050)
        ):
            return True, "ACCEPT_V148_T1_BROKEN_V1_RESCUE", audit
        # Severely broken/collapsed v1 rescue when a wider-margin high-res crop recovers a dropped
        # column with minor residual raggedness (<=15% rows) and simultaneous RB + Topology gains.
        if (
            enable_highres_ondemand_gates
            and (v1_rb < 0.35 or v1_cc)
            and dom_c.parseable
            and (not dom_c.has_unclosed_tags)
            and (not dom_c.has_rowspan_overflow)
            and (not dom_c.col_collapsed)
            and (not obs.cand_has_loop)
            and dom_c.mode_cols >= dom_v1.mode_cols + 1
            and _count_ragged_rows(cand_p9c, dom_c.mode_cols) <= max(2, int(0.15 * max(1, dom_c.num_rows)))
            and obs.cand_tr >= obs.orig_tr
            and obs.char_pres >= 0.88
            and (obs.orig_num_count < 4 or obs.num_pres >= 0.90)
            and obs.vis_char_delta >= 0
            and raw_rb_delta >= 0.010
            and topo_avail
            and delta_topo >= 0.010
        ):
            return True, "ACCEPT_V150_T1_NEAR_CLEAN_COL_RESCUE", audit
        return False, "reject_T1_broken_v1_unconfirmed", audit

    same_grid = (obs.orig_tr == obs.cand_tr) and (dom_v1.mode_cols == dom_c.mode_cols)
    if v1_teds_s >= 0.985 and same_grid:
        return _evaluate_samegrid_g1_recovery(
            v1_p9c,
            cand_p9c,
            obs,
            dom_v1,
            dom_c,
            n_agree=n_agree,
            has_red_seal=has_red_seal,
            is_low_blur=is_low_blur,
            is_downscaled_page=is_downscaled_page,
            v1_rb=v1_rb,
            cand_rb=cand_rb,
            raw_rb_delta=raw_rb_delta,
            topo_avail=topo_avail,
            delta_topo=delta_topo,
            audit=audit,
        )

    if obs.cand_tr > obs.orig_tr and (
        _added_rows_duplicate_surrounding_prose(v1_p9c, cand_p9c, ctx_before, ctx_after)
        or _added_row_is_fullwidth_banner(v1_p9c, cand_p9c, dom_c.mode_cols)
    ):
        return False, "reject_G4_external_caption_pull", audit

    # High-res on-demand Silent Dropped-Column Recovery (evaluated before G2 empty-cell lock because
    # recovering a dropped column on a multi-row table can legitimately include 1-2 blank header/stub cells).
    if (
        enable_highres_ondemand_gates
        and dom_c.is_healthy
        and (not obs.cand_has_loop)
        and dom_c.mode_cols >= dom_v1.mode_cols + 1
        and obs.orig_tr >= 3
        and obs.orig_tr - (1 if is_downscaled_page else 0) <= obs.cand_tr <= obs.orig_tr + 2
        and obs.delta_nonempty_cells >= max(4, int(math.ceil(0.55 * obs.orig_tr)))
        and obs.delta_empty_cells <= max(2, int(round(0.25 * obs.orig_tr)))
        and obs.char_pres >= 0.955
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.980)
        and obs.vis_char_delta >= 8
        and cand_rb >= 0.50
        and rb_delta >= -0.050
    ):
        col_agree_hd = max(n_agree, int(grid_n_agree) if grid_n_agree is not None else n_agree)
        strong_single_both = topo_avail and rb_delta >= 0.025 and delta_topo >= 0.025 and obs.char_pres >= 0.990
        strong_single_topo = (
            topo_avail
            and obs.cand_tr == obs.orig_tr
            and delta_topo >= 0.030
            and cand_rb >= 0.62
            and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
            and obs.delta_empty_cells <= 2
        )
        downscaled_full_col_recovery = (
            is_downscaled_page
            and obs.delta_empty_cells <= 0
            and obs.delta_nonempty_cells >= max(10, int(0.75 * obs.orig_tr))
            and obs.vis_char_delta >= 50
            and obs.char_pres >= 0.980
            and (obs.orig_num_count < 4 or obs.num_pres >= 0.980)
            and raw_rb_delta >= 0.010
            and cand_rb >= 0.65
            and (not topo_avail or delta_topo >= -0.055)
        )
        if (
            (col_agree_hd >= 2 and obs.cand_tr >= obs.orig_tr and topo_avail and delta_topo >= 0.025)
            or (strong_single_both and obs.cand_tr >= obs.orig_tr)
            or strong_single_topo
            or downscaled_full_col_recovery
        ):
            return True, "ACCEPT_V148_T2D_LOSSLESS_COL_RECOVERY", audit

    def _try_visual_uncollapse() -> tuple[bool, str, dict[str, Any]] | None:
        if not enable_visual_uncollapse:
            return None
        dec_uc = evaluate_v149_visual_uncollapse(
            orig_tr=obs.orig_tr,
            cand_tr=obs.cand_tr,
            v1_col_collapse=v1_cc,
            cand_col_collapse=cand_cc,
            raw_rb_delta=raw_rb_delta,
            delta_topo=delta_topo,
            char_pres=obs.char_pres,
            num_pres=obs.num_pres,
            cand_rb=cand_rb,
        )
        if dec_uc.accepted:
            return True, dec_uc.reason, {**audit, **dec_uc.details}
        return None

    def _try_header_row_recovery() -> tuple[bool, str, dict[str, Any]] | None:
        if not enable_header_row_recovery or obs.cand_tr != obs.orig_tr + 1:
            return None
        added_counts = _find_single_added_row_nonempty_counts(v1_p9c, cand_p9c)
        dec_hr = evaluate_v149c_header_row_recovery(
            n_agree=n_agree,
            orig_tr=obs.orig_tr,
            cand_tr=obs.cand_tr,
            orig_cols=dom_v1.mode_cols,
            cand_cols=dom_c.mode_cols,
            orig_blank_rows=_count_blank_rows(v1_p9c),
            cand_blank_rows=_count_blank_rows(cand_p9c),
            orig_spans=dom_v1.colspan_count + dom_v1.rowspan_count,
            cand_spans=dom_c.colspan_count + dom_c.rowspan_count,
            char_pres=obs.char_pres,
            num_pres=obs.num_pres,
            vis_char_delta=obs.vis_char_delta,
            raw_rb_delta=raw_rb_delta,
            delta_topo=delta_topo,
            cand_rb=cand_rb,
            added_row_nonempty_counts=added_counts,
        )
        if dec_hr.accepted:
            return True, dec_hr.reason, {**audit, **dec_hr.details}
        return None

    def _try_samegrid_rowspan_realign() -> tuple[bool, str, dict[str, Any]] | None:
        if not same_grid or v1_teds_s >= 0.985 or n_agree < 2 or obs.vis_char_delta < 0 or cand_rb < 0.35:
            return None
        num_ok = obs.orig_num_count < 4 or obs.num_pres >= 0.999
        if not num_ok:
            return None
        # Sub-tier 2c-4: 100% lossless vertical rowspan consolidation (symmetric to Tier 2b colspan
        # consolidation: collapses >=2 empty filler cells into >=2 new rowspans with identical visible
        # text, numbers, row/col grid, and non-empty cell count, confirmed by >=2 crop views + RB gain).
        if (
            dom_c.rowspan_count >= dom_v1.rowspan_count + 2
            and obs.delta_empty_cells <= -2
            and obs.delta_nonempty_cells == 0
            and obs.vis_char_delta == 0
            and obs.char_pres >= 0.998
            and rb_delta >= 0.003
            and (not topo_avail or delta_topo >= -0.065)
        ):
            return True, "ACCEPT_V148_T2C_SAMEGRID_ROWSPAN", audit
        if cand_rb < 0.45:
            return None
        # Sub-tier 2c-1: multi-view same-grid rowspan count fix with zero/tiny empty-cell shift
        if (
            dom_c.rowspan_count != dom_v1.rowspan_count
            and obs.delta_empty_cells <= 2
            and obs.char_pres >= 0.990
            and ((rb_delta >= 0.020 and delta_topo >= -0.005) or (delta_topo >= 0.030 and rb_delta >= -0.015))
        ):
            return True, "ACCEPT_V148_T2C_SAMEGRID_ROWSPAN", audit
        # Sub-tier 2c-2: 3-of-4 consensus same-grid rowspan realignment with positive Render-Back
        if (
            n_agree >= 3
            and dom_c.rowspan_count >= 1
            and obs.delta_empty_cells <= 1
            and obs.char_pres >= 0.950
            and rb_delta >= 0.020
            and (not topo_avail or delta_topo >= -0.050)
        ):
            return True, "ACCEPT_V148_T2C_SAMEGRID_ROWSPAN", audit
        return None

    # G2 zero-regression empty-cell lock, unlocking strictly row-locked horizontal un-collapse,
    # 3-view consensus missing header-row recovery, and same-grid rowspan realignment.
    if obs.delta_empty_cells > 0:
        uc_hit = _try_visual_uncollapse()
        if uc_hit is not None:
            return uc_hit
        hr_hit = _try_header_row_recovery()
        if hr_hit is not None:
            return hr_hit
        rs_hit = _try_samegrid_rowspan_realign()
        if rs_hit is not None:
            return rs_hit
        return False, "reject_G2_empty_cell_inflation", audit

    # Sub-tier 2a: 3-of-4 consensus single phantom/caption row removal on long tables (zero digit
    # loss, strong simultaneous Render-Back + Topology improvement). Evaluated before the non-same-grid
    # G1 guard so only this strictly bounded 1-row removal bypasses v1_teds_s >= 0.985 on long tables.
    if (
        n_agree >= 3
        and obs.orig_tr >= 8
        and obs.cand_tr == obs.orig_tr - 1
        and dom_c.mode_cols == dom_v1.mode_cols
        and obs.delta_empty_cells <= 0
        and obs.char_pres >= 0.975
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.999)
        and rb_delta >= 0.045
        and cand_rb >= 0.50
        and topo_avail
        and delta_topo >= 0.010
    ):
        return True, "ACCEPT_V148_T2_CONSENSUS_STRUCTURAL", audit

    if v1_teds_s >= 0.985 and dom_c.mode_cols == dom_v1.mode_cols:
        return False, "reject_G1_identical_structure_churn", audit

    # Tier 2: Multi-View Structural Consensus
    ok_t2, _ = check_zero_lora_table_safety(obs, min_char_pres=0.990, min_num_pres=0.995, require_non_shrinking_vis_chars=True)
    if (
        n_agree >= 2
        and ok_t2
        and not (obs.cand_tr > obs.orig_tr and obs.vis_char_delta > 0)
        and rb_delta >= 0.020
        and cand_rb >= 0.42
        and (delta_topo >= 0.005 or fixed_cc)
    ):
        return True, "ACCEPT_V148_T2_CONSENSUS_STRUCTURAL", audit

    # Tier 2b: Zero-Loss Horizontal Colspan Consolidation
    # Consolidating consecutive empty filler <td></td> cells into <td colspan="k"> keeps identical
    # visible text & row/col grid while slightly shifting full-grid border ink, so allow bounded rb tolerance.
    _t2b_grid_ok = (
        ok_t2
        and obs.cand_tr == obs.orig_tr
        and dom_c.mode_cols == dom_v1.mode_cols
        and obs.delta_nonempty_cells == 0
        and dom_c.colspan_count > dom_v1.colspan_count
    )
    _t2b_std_vis = rb_delta >= -0.025 and (not topo_avail or delta_topo >= -0.025)
    _span_agree = max(n_agree, int(span_struct_n_agree) if span_struct_n_agree is not None else n_agree)
    _heavy_multi_divider = (
        obs.delta_empty_cells <= -15
        and dom_c.colspan_count >= dom_v1.colspan_count + 3
        and obs.char_pres >= 0.995
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
    )
    _mid_multi_divider = (
        n_agree >= 2
        and obs.delta_empty_cells <= -8
        and dom_c.colspan_count >= dom_v1.colspan_count + 3
    )
    _mid_multi_divider_3v = (
        enable_highres_ondemand_gates
        and n_agree >= 2
        and obs.delta_empty_cells <= -8
        and dom_c.colspan_count >= dom_v1.colspan_count + 2
        and dom_c.rowspan_count <= dom_v1.rowspan_count
        and obs.char_pres >= 0.988
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
        and cand_rb >= 0.45
        and rb_delta >= -0.045
        and (not topo_avail or delta_topo >= -0.055)
    )
    _heavy_consensus_divider = (
        (
            n_agree >= 2
            or (
                _span_agree >= 2
                and obs.char_pres >= 0.995
                and (obs.orig_num_count < 4 or obs.num_pres >= 0.999)
            )
        )
        and obs.delta_empty_cells <= -16
        and dom_c.colspan_count >= dom_v1.colspan_count + (2 if enable_highres_ondemand_gates else 4)
        and obs.char_pres >= 0.992
        and dom_c.rowspan_count <= dom_v1.rowspan_count + 2
        and rb_delta >= -0.055
        and (not topo_avail or delta_topo >= -0.075)
    )
    _extreme_deterministic_divider = (
        obs.delta_empty_cells <= -25
        and dom_c.colspan_count >= dom_v1.colspan_count + 4
        and obs.char_pres >= 0.995
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.999)
        and dom_c.rowspan_count <= dom_v1.rowspan_count + 1
        and cand_rb >= 0.50
        and rb_delta >= -0.055
        and (not topo_avail or delta_topo >= -0.075)
    )
    _det_sec_div_consolidation = (
        enable_highres_ondemand_gates
        and _has_empty_padded_section_rows(v1_p9c)
        and dom_c.is_healthy
        and (not obs.cand_has_loop)
        and obs.cand_tr == obs.orig_tr
        and dom_c.mode_cols == dom_v1.mode_cols
        and obs.delta_nonempty_cells == 0
        and dom_c.rowspan_count == dom_v1.rowspan_count
        and obs.delta_empty_cells <= -12
        and dom_c.colspan_count >= dom_v1.colspan_count + 3
        and obs.vis_char_delta >= 0
        and obs.char_pres >= 0.960
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
        and cand_rb >= 0.55
        and rb_delta >= -0.045
        and (not topo_avail or delta_topo >= -0.055)
    )
    if (
        _t2b_grid_ok
        and (
            (
                (n_agree >= 3 or _heavy_multi_divider or _mid_multi_divider)
                and obs.delta_empty_cells <= -4
                and dom_c.rowspan_count <= dom_v1.rowspan_count
                and _t2b_std_vis
            )
            or _mid_multi_divider_3v
            or _heavy_consensus_divider
            or _extreme_deterministic_divider
        )
    ) or _det_sec_div_consolidation:
        return True, "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION", audit

    rs_hit = _try_samegrid_rowspan_realign()
    if rs_hit is not None:
        return rs_hit

    # Tier 2d: 100%-Lossless Silent Dropped-Column Recovery
    # When Stage-1 produces a clean rectangular table that silently dropped right-hand column(s),
    # multi-view high-res crops recover the missing columns & numbers with 100% lossless v1 fidelity,
    # zero empty-cell inflation, and a large visual column-topology gain (+delta_topo >= 0.040).
    # Count cross-cluster agreement on the exact expanded (num_rows, mode_cols) grid so minor
    # header-colspan phrasing differences on compact tables cannot split valid column consensus.
    cand_num_count = len(NUM_TOKEN_RE.findall(re.sub(r"<[^>]+>", " ", cand_p9c)))
    col_recovery_agree = max(n_agree, int(grid_n_agree) if grid_n_agree is not None else n_agree)
    if (
        col_recovery_agree >= 2
        and obs.cand_tr == obs.orig_tr
        and obs.orig_tr >= 3
        and dom_c.mode_cols >= dom_v1.mode_cols + 1
        and obs.delta_nonempty_cells >= max(4, obs.orig_tr - 1)
        and obs.delta_empty_cells <= 0
        and obs.char_pres >= 0.995
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
        and cand_num_count >= obs.orig_num_count + 2
        and obs.vis_char_delta >= 8
        and topo_avail
        and delta_topo >= 0.040
        and cand_rb >= 0.50
        and rb_delta >= -0.090
    ):
        return True, "ACCEPT_V148_T2D_LOSSLESS_COL_RECOVERY", audit

    # W1 Direct Unlock: Strict zero-loss Render-Back + VisualTableTopology unlock
    ok_w1, _ = check_zero_lora_table_safety(obs, min_char_pres=0.995, min_num_pres=0.995, require_non_shrinking_vis_chars=True)
    if (
        ok_w1
        and not (obs.cand_tr > obs.orig_tr and obs.vis_char_delta > 0)
        and rb_delta >= 0.045
        and raw_rb_delta >= 0.030
        and cand_rb >= 0.45
        and (delta_topo >= 0.010 or fixed_cc)
    ):
        return True, ("ACCEPT_W1_RB_TOPO_COLLAPSE_FIX" if fixed_cc else "ACCEPT_W1_RB_TOPO_DIRECT_UNLOCK"), audit

    # Tier 3: Single High-Confidence Complex Span Unlock
    has_spans = (dom_v1.colspan_count + dom_v1.rowspan_count + dom_c.colspan_count + dom_c.rowspan_count) >= 1
    if (
        (has_spans or max(dom_v1.total_cells, dom_c.total_cells) >= 16)
        and ok_w1
        and not (obs.cand_tr > obs.orig_tr and obs.vis_char_delta > 0)
        and rb_delta >= 0.040
        and cand_rb >= 0.42
        and (delta_topo >= 0.020 or fixed_cc)
    ):
        return True, "ACCEPT_V148_T3_SINGLE_STRONG_RB_TOPO", audit

    # Tier 4: Visual Breakthrough Rescue for Visually Garbled/Truncated v1
    high_fidelity_dedup_topo = (
        rb_delta >= 0.100
        and delta_topo >= 0.020
        and obs.char_pres >= 0.990
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.990)
        and obs.vis_char_delta >= 0
        and obs.delta_empty_cells <= 0
        and tok_f1 >= 0.95
    )
    v1_has_nested_list = bool(re.search(r"<(?:ul|ol|li)\b", v1_p9c, re.IGNORECASE))
    cand_has_nested_list = bool(re.search(r"<(?:ul|ol|li)\b", cand_p9c, re.IGNORECASE))
    list_row_split_breakthrough = (
        v1_has_nested_list
        and (not cand_has_nested_list)
        and obs.cand_tr < obs.orig_tr
        and obs.char_pres >= 0.995
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
        and obs.delta_empty_cells <= 0
        and rb_delta >= 0.080
        and cand_rb >= 0.54
        and (not topo_avail or delta_topo >= 0.030)
    )
    if (
        ((v1_rb < 0.68) or (topo_avail and v1_topo < 0.55))
        and (n_agree >= 2 or list_row_split_breakthrough)
        and rb_delta >= 0.070
        and cand_rb >= 0.48
        and (delta_topo >= 0.035 or fixed_cc or high_fidelity_dedup_topo or list_row_split_breakthrough)
        and tok_f1 >= 0.45
        and obs.cand_tr >= max(2, int(math.floor(0.50 * obs.orig_tr)))
        and obs.tr_ratio <= 3.0
        and not (obs.cand_tr > obs.orig_tr and obs.vis_char_delta < 0)
        and not (dom_c.mode_cols < dom_v1.mode_cols and obs.vis_char_delta < 0)
    ):
        if obs.char_pres >= 0.80 and (obs.orig_num_count < 4 or obs.num_pres >= 0.85):
            return True, "ACCEPT_V148_T4_VISUAL_BREAKTHROUGH", audit
        if obs.vis_char_ratio >= 1.50 and obs.cand_tr >= obs.orig_tr and obs.char_pres >= 0.55:
            return True, "ACCEPT_V148_T4_TRUNCATION_BREAKTHROUGH", audit

    # Tier 4b: Zero-loss truncated content recovery (when v1 dropped substantial body text
    # and/or split phantom rows, and diverse high-res view recovers it with strong Render-Back gain)
    if (
        ((v1_rb < 0.62) or (topo_avail and v1_topo < 0.55))
        and (n_agree >= 2 or (rb_delta >= 0.060 and cand_rb >= 0.54 and obs.char_pres >= 0.995))
        and obs.char_pres >= 0.980
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.990)
        and obs.vis_char_delta >= 120
        and obs.vis_char_ratio >= 1.15
        and obs.delta_empty_cells <= 0
        and rb_delta >= 0.050
        and cand_rb >= 0.52
        and (not topo_avail or delta_topo >= -0.040)
        and obs.cand_tr >= max(2, int(math.floor(0.50 * obs.orig_tr)))
        and obs.tr_ratio <= 2.0
    ):
        return True, "ACCEPT_V148_T4_CONTENT_RECOVERY_BREAKTHROUGH", audit

    # General physical row-locked horizontal un-collapse & 3-view missing header-row recovery
    uc_hit = _try_visual_uncollapse()
    if uc_hit is not None:
        return uc_hit
    hr_hit = _try_header_row_recovery()
    if hr_hit is not None:
        return hr_hit

    return False, "reject_V148_below_all_tiers", audit


def evaluate_v150_p4_candidate_gate(
    v1_p9c: str,
    cand_p9c: str,
    *,
    n_agree: int,
    ctx_before: str = "",
    ctx_after: str = "",
    vis_metrics: dict[str, Any] | None = None,
    require_topo: bool = True,
    enable_visual_uncollapse: bool = True,
    enable_header_row_recovery: bool = True,
    has_red_seal: bool = False,
    is_low_blur: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Hardened zero-regression gate for ``P4_ROT90`` upright rotated table rescue."""
    vm = vis_metrics or {}
    obs = compute_table_observable_metrics(v1_p9c, cand_p9c)
    dom_v1, dom_c = obs.v1_health, obs.cand_health

    def _check_massive_upright_breakthrough() -> tuple[bool, str, dict[str, Any]]:
        orig_br, cand_br = v1_p9c.lower().count("<br"), cand_p9c.lower().count("<br")
        g6a_bad = obs.cand_tr < obs.orig_tr and (obs.cand_tr < max(2, int(math.floor(0.50 * obs.orig_tr))) or cand_br > orig_br + 1)
        g4_bad = obs.cand_tr > obs.orig_tr and (
            _added_rows_duplicate_surrounding_prose(v1_p9c, cand_p9c, ctx_before, ctx_after)
            or _added_row_is_fullwidth_banner(v1_p9c, cand_p9c, dom_c.mode_cols)
        )
        if not dom_c.is_healthy or g6a_bad or g4_bad or not vm.get("rb_available") or (require_topo and not vm.get("topo_available")):
            return False, "reject_v150_p4_guard", {"vis_metrics": vm}
        if float(vm.get("cand_struct_factor", 0.0)) < float(vm.get("v1_struct_factor", 1.0)):
            return False, "reject_v150_p4_struct_drop", {"vis_metrics": vm}
        dec_bt = evaluate_v150_p4_upright_breakthrough(
            v1_rb=float(vm.get("v1_rb", 1.0)),
            cand_rb=float(vm.get("cand_rb", 0.0)),
            v1_topo=float(vm.get("v1_topo", 1.0)),
            delta_topo=float(vm.get("delta_topo", 0.0)),
            orig_cols=dom_v1.mode_cols,
            cand_cols=dom_c.mode_cols,
            delta_empty_cells=obs.delta_empty_cells,
            num_pres=1.0 if obs.orig_num_count < 4 else obs.num_pres,
            tok_f1=round(_token_f1(v1_p9c, cand_p9c), 5),
            v1_struct_factor=float(vm.get("v1_struct_factor", 1.0)),
            cand_struct_factor=float(vm.get("cand_struct_factor", 0.0)),
            cand_span_balance_ok=bool(vm.get("cand_span_balance_ok", True)),
            cand_col_collapse=bool(vm.get("cand_col_collapse", False)) and not bool(vm.get("v1_col_collapse", False)),
        )
        return dec_bt.accepted, dec_bt.reason, dec_bt.details

    if has_severe_latex_strip(v1_p9c, cand_p9c, ignore_trivial_scripts=True):
        ok_bt, why_bt, det_bt = _check_massive_upright_breakthrough()
        return ok_bt, (why_bt if ok_bt else "reject_v150_latex_strip"), det_bt

    ok_base, why_base, aud = evaluate_v148_table_candidate_gate(
        v1_p9c,
        cand_p9c,
        n_agree=n_agree,
        ctx_before=ctx_before,
        ctx_after=ctx_after,
        vis_metrics=vm,
        require_topo=require_topo,
        enable_visual_uncollapse=enable_visual_uncollapse,
        enable_header_row_recovery=enable_header_row_recovery,
        ignore_trivial_latex_scripts=True,
        has_red_seal=has_red_seal,
        is_low_blur=is_low_blur,
    )
    if ok_base or why_base not in ("reject_V148_below_all_tiers", "reject_G2_empty_cell_inflation"):
        return ok_base, why_base, aud

    ok_bt, why_bt, det_bt = _check_massive_upright_breakthrough()
    if ok_bt:
        return True, why_bt, {**aud, **det_bt}
    return False, why_base, aud


def _select_best_table_cluster(
    v1_p9c: str,
    clusters: list[dict[str, Any]],
    vis_list: list[dict[str, Any]],
    *,
    ctx_before: str,
    ctx_after: str,
    p4_mode: bool = False,
    enable_visual_uncollapse: bool = True,
    enable_header_row_recovery: bool = True,
    has_red_seal: bool = False,
    is_low_blur: bool = False,
    is_downscaled_page: bool = False,
    enable_highres_ondemand_gates: bool = False,
) -> tuple[bool, str, str, dict[str, Any]]:
    gate_fn = evaluate_v150_p4_candidate_gate if p4_mode else evaluate_v148_table_candidate_gate
    passing: list[dict[str, Any]] = []
    last_reason = "no_passing_cluster"
    cluster_doms = [analyze_table_html_dom(cl["cand_html"]) for cl in clusters]
    grid_views: dict[tuple[int, int], set[str]] = collections.defaultdict(set)
    span_struct_views: dict[tuple[int, int, int, int], set[str]] = collections.defaultdict(set)
    for cl, dom_cl in zip(clusters, cluster_doms, strict=True):
        views_cl = cl.get("agree_views") or [cl.get("rep_view", "")]
        grid_views[(dom_cl.num_rows, dom_cl.mode_cols)].update(views_cl)
        span_struct_views[(dom_cl.num_rows, dom_cl.mode_cols, dom_cl.colspan_count, dom_cl.rowspan_count)].update(
            views_cl
        )
    for cl, vm, dom_c in zip(clusters, vis_list, cluster_doms, strict=True):
        gate_kwargs: dict[str, Any] = {
            "n_agree": cl["n_agree"],
            "ctx_before": ctx_before,
            "ctx_after": ctx_after,
            "vis_metrics": vm,
            "require_topo": True,
            "enable_visual_uncollapse": enable_visual_uncollapse,
            "enable_header_row_recovery": enable_header_row_recovery,
            "has_red_seal": has_red_seal,
            "is_low_blur": is_low_blur,
        }
        if not p4_mode:
            gate_kwargs["grid_n_agree"] = len(grid_views[(dom_c.num_rows, dom_c.mode_cols)])
            gate_kwargs["span_struct_n_agree"] = len(
                span_struct_views[(dom_c.num_rows, dom_c.mode_cols, dom_c.colspan_count, dom_c.rowspan_count)]
            )
            gate_kwargs["is_downscaled_page"] = is_downscaled_page
            gate_kwargs["enable_highres_ondemand_gates"] = enable_highres_ondemand_gates
        ok, why, aud = gate_fn(v1_p9c, cl["cand_html"], **gate_kwargs)
        if ok:
            vis_score = float(vm.get("rb_delta") or 0.0) + 0.6 * float(vm.get("delta_topo") or 0.0)
            score = vis_score + 0.015 * float(cl["n_agree"])
            vis_chars = len(re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", cl["cand_html"])))
            passing.append(
                {
                    "score": score,
                    "vis_score": vis_score,
                    "why": why,
                    "cand_html": cl["cand_html"],
                    "audit": {**aud, "agree_views": cl["agree_views"]},
                    "dom": dom_c,
                    "spans": dom_c.colspan_count + dom_c.rowspan_count,
                    "empty_cells": dom_c.empty_cells,
                    "vis_chars": vis_chars,
                    "vm": vm,
                }
            )
        else:
            last_reason = why
    if not passing:
        return False, last_reason, v1_p9c, {}

    winner = max(passing, key=lambda x: x["score"])
    # Lossless empty-cell consolidation tie-breaker: when two passing clusters have the exact same
    # row/col grid, identical non-empty cell count, lossless visible text, and near-tied visual
    # scores, prefer the cluster that cleanly consolidates >=4 empty filler cells into >=2 explicit
    # colspan/rowspan attributes instead of letting a small n_agree bonus pick unmerged filler cells.
    if len(passing) >= 2:
        w_dom = winner["dom"]
        tol_chars = max(4, int(0.01 * max(1, winner["vis_chars"])))
        challengers = [
            c
            for c in passing
            if c is not winner
            and c["dom"].num_rows == w_dom.num_rows
            and c["dom"].mode_cols == w_dom.mode_cols
            and c["dom"].nonempty_cells == w_dom.nonempty_cells
            and abs(c["vis_chars"] - winner["vis_chars"]) <= tol_chars
            and c["empty_cells"] <= winner["empty_cells"] - 4
            and c["spans"] >= winner["spans"] + 2
            and c["vis_score"] >= winner["vis_score"] - 0.010
            and c["score"] >= winner["score"] - 0.035
            and bool(c["vm"].get("cand_span_balance_ok", True))
            and not bool(c["vm"].get("cand_col_collapse", False))
        ]
        if challengers:
            winner = min(challengers, key=lambda c: (c["empty_cells"], -c["vis_score"], -c["score"]))
            winner["audit"] = {**winner["audit"], "tie_break": "lossless_empty_cell_consolidation"}
    return True, winner["why"], winner["cand_html"], winner["audit"]


async def run_v150_p4_rot90_table_rescue(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    crop_max_tokens: int = 4096,
    default_prompt: str = "",
    table_visual_scorer: TableVisualScorerFn = score_table_candidates_batch,
    enable_visual_uncollapse: bool = True,
    enable_header_row_recovery: bool = True,
) -> tuple[str, int, set[int]]:
    """Stage 4A: Pure-physics ``P4_ROT90`` 90°/270° rotated table upright breakthrough."""
    if layout is None:
        return cur_md, 0, set()
    tbl_spans, _, _ = extract_locked_spans(cur_md)
    sorted_pp, _pair_mode = resolve_table_layout_pairs(
        tbl_spans, layout, img_w=image.width, img_h=image.height, base_min_conf=0.45
    )
    if not tbl_spans or len(sorted_pp) != len(tbl_spans):
        return cur_md, 0, set()

    calls = 0
    replacements: dict[int, str] = {}
    rescued_idxs: set[int] = set()

    for tidx, (sp, (_blk, bb)) in enumerate(zip(tbl_spans, sorted_pp, strict=True)):
        v1_dom = analyze_table_html_dom(sp.text)
        if v1_dom.num_rows < 2 or v1_dom.nonempty_cells < 6:
            continue
        x0, y0, x1, y1 = bb
        if (x1 - x0) < 80 or (y1 - y0) < 80:
            continue
        crop = image.crop((max(0, x0 - 4), max(0, y0 - 4), min(image.width, x1 + 4), min(image.height, y1 + 4)))
        try:
            rot_det = await asyncio.to_thread(detect_rotated_90_table_crop, crop)
            if not rot_det.is_rot90_candidate:
                continue
            conf = await asyncio.to_thread(confirm_upright_rotation_zero_gt, crop, sp.text, table_visual_scorer=table_visual_scorer)
        finally:
            crop.close()
        if not conf.get("confirmed"):
            continue

        views, rb_upright = build_p4_upright_four_views(
            image, bb, direction=str(conf["best_dir"]), v1_html=sp.text, default_prompt=default_prompt
        )
        view_htmls: dict[str, str] = {}
        try:
            async def _run_p4_view(vw: dict[str, Any]) -> tuple[str, str, int]:
                try:
                    raw = await invoke_vlm_view(
                        vlm_fn,
                        vw["image"],
                        vw["prompt"],
                        max(crop_max_tokens, 6144),
                        temperature=vw["temperature"],
                        top_p=vw["top_p"],
                    )
                    ts = TABLE_RE.findall(raw)
                    return str(vw["view_id"]), (max(ts, key=len) if ts else ""), 1
                except Exception:
                    return str(vw["view_id"]), "", 0

            p4_results = await asyncio.gather(*(_run_p4_view(vw) for vw in views))
            for vid, tbl_h, c_inc in p4_results:
                calls += c_inc
                view_htmls[vid] = tbl_h
            v1_p9c, _ = normalize_table_html_p9c(sp.text)
            clusters, _ = cluster_clean_table_views(v1_p9c, view_htmls)
            if clusters:
                vis_list = await asyncio.to_thread(table_visual_scorer, rb_upright, v1_p9c, [c["cand_html"] for c in clusters])
                ok, why, win_html, aud = _select_best_table_cluster(
                    v1_p9c,
                    clusters,
                    vis_list,
                    ctx_before=cur_md[max(0, sp.start - 250) : sp.start],
                    ctx_after=cur_md[sp.end : min(len(cur_md), sp.end + 200)],
                    p4_mode=True,
                    enable_visual_uncollapse=enable_visual_uncollapse,
                    enable_header_row_recovery=enable_header_row_recovery,
                )
                events.append(
                    {
                        "pillar": "v150_p4_rot90_upright",
                        "table_idx": tidx,
                        "direction": conf["best_dir"],
                        "accepted": ok,
                        "reason": why,
                    }
                )
                if ok:
                    replacements[tidx] = win_html
                    rescued_idxs.add(tidx)
        finally:
            rb_upright.close()
            for vw in views:
                vw["image"].close()

    if not replacements:
        return cur_md, calls, rescued_idxs
    cand_md = apply_span_locked_refinement(cur_md, table_replacements=replacements, strict_verify=True)
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=True)
    return (cand_md if ok_lock else cur_md), calls, (rescued_idxs if ok_lock else set())


# ---------------------------------------------------------------------------
# Giant Row-Chunked Table Helpers (P1_GIANT_ROW_CHUNK)
# ---------------------------------------------------------------------------


def plan_giant_row_chunks(
    crop_rgb: Image.Image,
    *,
    target_chunk_px: int = 2_800_000,
    min_chunks: int = 2,
    max_chunks: int = 5,
    max_chunk_render_px: int = 4_000_000,
    overlap_px: int = 0,
    force_header: bool = False,
    clean_red_seal: bool = False,
    sharpen_blurry: bool = False,
    blur_var_thresh: float = INK_BLUR_VAR_THRESH,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Slice a giant/dense table crop along horizontal minimum-ink seams, prepending header."""
    if np is None:
        return [], {"use_header": False}
    rgb = crop_rgb.convert("RGB")
    owned_rgb: list[Image.Image] = []
    if clean_red_seal:
        cleaned, _ = suppress_red_seal_rgb(rgb)
        owned_rgb.append(cleaned)
        rgb = cleaned
    if sharpen_blurry:
        sharpened, _ = sharpen_blurry_crop(rgb, blur_var_thresh=blur_var_thresh, use_ink_metric=True)
        owned_rgb.append(sharpened)
        rgb = sharpened
    w, h = rgb.size
    gray = np.asarray(rgb, dtype=np.uint8).mean(axis=2)
    row_ink = (gray < (float(np.percentile(gray, 85)) - 25.0)).mean(axis=1)
    p15 = float(np.percentile(row_ink, 15))

    hdr_lo, hdr_hi = max(24, int(round(0.04 * h))), max(44, min(h // 3, int(round(0.18 * h))))
    y_hdr = hdr_lo + int(np.argmin(row_ink[hdr_lo:hdr_hi])) if hdr_hi > hdr_lo else hdr_lo
    hdr_ink = float(row_ink[min(h - 1, y_hdr)])
    use_header = (hdr_ink <= max(0.025, p15 + 0.01)) and (30 <= y_hdr <= int(0.22 * h))
    if force_header and (not use_header) and (30 <= y_hdr <= int(0.22 * h)):
        use_header = True

    n_chunks = max(min_chunks, min(max_chunks, int(math.ceil(float(w * h) / float(target_chunk_px)))))
    body_start = y_hdr if use_header else 0
    step = float(max(1, h - body_start)) / float(n_chunks)
    rad = max(32, min(160, int(round(step * 0.22))))
    cuts: list[int] = [0]
    for k in range(1, n_chunks):
        ty = int(round(body_start + k * step))
        lo, hi = max(cuts[-1] + 64, ty - rad), min(h - 64, ty + rad)
        cuts.append(ty if hi <= lo else (lo + int(np.argmin(row_ink[lo:hi]))))
    cuts.append(h)

    eff_overlap = max(0, int(overlap_px))
    hdr_im = rgb.crop((0, 0, w, y_hdr)) if use_header else None
    chunks: list[Image.Image] = []
    try:
        for idx in range(len(cuts) - 1):
            y0, y1 = cuts[idx], cuts[idx + 1]
            y0_eff = max(body_start, y0 - eff_overlap) if (idx > 0 and eff_overlap > 0) else y0
            if idx == 0 or hdr_im is None:
                band = rgb.crop((0, y0_eff, w, y1))
            else:
                body = rgb.crop((0, y0_eff, w, y1))
                band = Image.new("RGB", (w, hdr_im.height + 8 + body.height), (255, 255, 255))
                band.paste(hdr_im, (0, 0))
                band.paste(body, (0, hdr_im.height + 8))
                body.close()
            scaled = _resize_capped(band, 1.0, max_pixels=max_chunk_render_px)
            band.close()
            chunks.append(ImageOps.expand(scaled, border=16, fill=(255, 255, 255)))
            scaled.close()
    finally:
        if hdr_im is not None:
            hdr_im.close()
        for tmp_im in owned_rgb:
            tmp_im.close()
    return chunks, {
        "use_header": use_header,
        "n_chunks": len(chunks),
        "cuts": cuts,
        "overlap_px": eff_overlap,
    }


def stitch_row_chunked_tables(chunk_htmls: Sequence[str], *, expect_repeated_header: bool = True) -> tuple[str | None, str]:
    """Stitch horizontal table chunks using rowspan-aware widths and repeated-header deduplication."""
    if len(chunk_htmls) < 2:
        return None, "stitch_too_few_chunks"
    raw_rows: list[list[str]] = []
    raw_widths: list[list[int]] = []
    for idx, raw in enumerate(chunk_htmls):
        if not raw or "<table" not in raw.lower():
            return None, f"stitch_chunk_{idx}_missing_table"
        p9c, _ = normalize_table_html_p9c(raw)
        dom = analyze_table_html_dom(p9c)
        trs = _TR_BLOCK_RE.findall(p9c)
        if not dom.parseable or dom.has_unclosed_tags or len(trs) < 2:
            return None, f"stitch_chunk_{idx}_unhealthy"
        widths = compute_rowspan_aware_row_widths(p9c)
        raw_rows.append(trs)
        raw_widths.append(widths if len(widths) == len(trs) else [dom.mode_cols] * len(trs))

    c0 = raw_rows[0]
    hdr_max = min(4, max(1, len(c0) - 2))
    body_chunks: list[list[str]] = [list(c0)]
    width_chunks: list[list[int]] = [list(raw_widths[0])]
    hdr_drops: list[int] = []

    for idx in range(1, len(raw_rows)):
        rows, r_w = raw_rows[idx], raw_widths[idx]
        h_drop = 0
        if expect_repeated_header:
            for k in range(hdr_max, 0, -1):
                if k < len(rows) and min(difflib.SequenceMatcher(None, _clean_row_text(c0[j]), _clean_row_text(rows[j]), autojunk=False).ratio() for j in range(k)) >= 0.72:
                    h_drop = k
                    break
        hdr_drops.append(h_drop)
        body, b_w = rows[h_drop:], r_w[h_drop:]
        if body and body_chunks[-1]:
            prev_rows = body_chunks[-1]
            max_ov = min(3, len(prev_rows), len(body) - 1)
            ov_drop = 0
            for ov_k in range(max_ov, 0, -1):
                if all(
                    difflib.SequenceMatcher(
                        None,
                        _clean_row_text(prev_rows[-ov_k + j]),
                        _clean_row_text(body[j]),
                        autojunk=False,
                    ).ratio()
                    >= 0.90
                    for j in range(ov_k)
                ):
                    ov_drop = ov_k
                    break
            if ov_drop > 0:
                body, b_w = body[ov_drop:], b_w[ov_drop:]
        if not body:
            return None, f"stitch_chunk_{idx}_empty_body"
        body_chunks.append(body)
        width_chunks.append(b_w)

    pos_hd = [d for d in hdr_drops if d > 0]
    c0_hdr = collections.Counter(pos_hd).most_common(1)[0][0] if (expect_repeated_header and pos_hd) else 0
    chunk_modes: list[int] = []
    for idx, bw in enumerate(width_chunks):
        eval_w = [w for w in (bw[c0_hdr:] if (idx == 0 and c0_hdr > 0 and len(bw) - c0_hdr >= 3) else bw) if w > 0]
        if not eval_w:
            return None, f"stitch_chunk_{idx}_no_cells"
        m_w, m_cnt = collections.Counter(eval_w).most_common(1)[0]
        if (m_cnt / float(len(eval_w))) < 0.85:
            return None, f"stitch_chunk_{idx}_body_ragged"
        chunk_modes.append(m_w)
    if len(set(chunk_modes)) != 1:
        return None, "stitch_col_mismatch_across_chunks"

    full_p9c, _ = normalize_table_html_p9c("<table>" + "".join(r for br in body_chunks for r in br) + "</table>")
    return (full_p9c, "stitch_ok") if _is_clean_table_dom(full_p9c) else (None, "stitch_full_dom_unhealthy")


def evaluate_v149_giant_chunk_gate(v1_p9c: str, stitched_p9c: str, vis_metrics: dict[str, Any]) -> tuple[bool, str]:
    """Zero-GT gate for giant row-chunked stitched tables."""
    if stitched_p9c == v1_p9c:
        return False, "skip_giant_identical"
    if has_severe_latex_strip(v1_p9c, stitched_p9c):
        return False, "reject_giant_latex_strip"
    obs = compute_table_observable_metrics(v1_p9c, stitched_p9c)
    dom_v1, dom_c = obs.v1_health, obs.cand_health
    if not dom_c.is_healthy or dom_c.num_rows < 2 or dom_c.mode_cols < 2 or obs.cand_has_loop:
        return False, "reject_giant_dom_unhealthy"
    if obs.cand_tr < max(2, int(math.floor(0.80 * obs.orig_tr))) or obs.cand_tr > int(math.ceil(1.30 * obs.orig_tr)):
        return False, "reject_giant_row_count_drift"
    if dom_c.mode_cols < dom_v1.mode_cols or obs.char_pres < 0.78 or not (0.88 <= obs.vis_char_ratio <= 1.38):
        return False, "reject_giant_content_or_col_drift"
    if not vis_metrics.get("rb_available") or not vis_metrics.get("topo_available"):
        return False, "reject_giant_vis_unavailable"
    v1_rb, cand_rb = float(vis_metrics.get("v1_rb", 1.0)), float(vis_metrics.get("cand_rb", 0.0))
    v1_sf, cand_sf = float(vis_metrics.get("v1_struct_factor", 1.0)), float(vis_metrics.get("cand_struct_factor", 0.0))
    if cand_sf < v1_sf or (bool(vis_metrics.get("cand_col_collapse")) and not bool(vis_metrics.get("v1_col_collapse"))) or not bool(vis_metrics.get("cand_span_balance_ok", True)):
        return False, "reject_giant_vis_regression"
    raw_rb_delta = (cand_rb / max(0.5, cand_sf)) - (v1_rb / max(0.5, v1_sf))
    v1_topo, delta_topo = float(vis_metrics.get("v1_topo", 1.0)), float(vis_metrics.get("delta_topo", 0.0))
    fixed_cc = bool(vis_metrics.get("v1_col_collapse")) and not bool(vis_metrics.get("cand_col_collapse"))
    min_dtp = 0.005 if v1_topo < 0.60 else 0.015
    if raw_rb_delta >= 0.020 and cand_rb >= 0.45 and (delta_topo >= min_dtp or fixed_cc):
        return True, "ACCEPT_V149_P1_GIANT_ROW_CHUNK"
    return False, "reject_giant_below_visual_threshold"


def _build_tall_broadsheet_tiles(rgb_page: Image.Image) -> list[tuple[str, Image.Image]]:
    """Build overlapping full-resolution 4x2 strip tiles for tall narrow dense broadsheets."""
    w, h = rgb_page.size
    n_rows = 4 if (float(h) / float(max(1, w))) >= 1.8 else 3
    n_cols = 2
    ov_x = int(round(w * 0.10))
    ov_y = int(round(h * 0.08))
    step_x = w / float(n_cols)
    step_y = h / float(n_rows)
    tiles: list[tuple[str, Image.Image]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            x0 = max(0, int(round(c * step_x)) - (ov_x if c > 0 else 0))
            x1 = min(w, int(round((c + 1) * step_x)) + (ov_x if c < n_cols - 1 else 0))
            y0 = max(0, int(round(r * step_y)) - (ov_y if r > 0 else 0))
            y1 = min(h, int(round((r + 1) * step_y)) + (ov_y if r < n_rows - 1 else 0))
            raw_crop = rgb_page.crop((x0, y0, x1, y1))
            try:
                tiles.append((f"r{r}c{c}", _resize_capped(raw_crop, 1.0, max_pixels=2_800_000)))
            finally:
                raw_crop.close()
    return tiles


def _try_accept_detab_candidate(
    current_md: str,
    cand_p9c: str,
    orig_formulas: Sequence[str],
    events: list[dict[str, Any]],
    *,
    event_meta: dict[str, Any],
    log_reject: bool,
) -> tuple[str, bool]:
    """Attempt lock-verified in-place replacement of a de-tabulated prose grid with ``cand_p9c``."""
    cur_tables = extract_tables_verbatim(current_md)
    cand_md, dec = replace_detabulated_compact_grid_in_markdown(
        current_md,
        cand_p9c,
        min_row_recall=0.90,
        min_row_precision=0.85,
        min_overall_recall=0.95,
    )
    if dec.accepted:
        new_tables = extract_tables_verbatim(cand_md)
        formulas_ok = extract_display_formulas_verbatim(cand_md) == list(orig_formulas)
        tables_ok = _existing_tables_preserved(cur_tables, new_tables, cand_p9c)
        if formulas_ok and tables_ok:
            events.append(
                {
                    "pillar": "v150_detabulated_compact_grid_recovery",
                    **event_meta,
                    "accepted": True,
                    "reason": dec.reason,
                    "details": dec.details,
                }
            )
            return cand_md, True
        if log_reject:
            events.append(
                {
                    "pillar": "v150_detabulated_compact_grid_recovery",
                    **event_meta,
                    "accepted": False,
                    "reason": "veto_existing_table_or_formula_lock",
                }
            )
        return current_md, False
    if log_reject:
        events.append(
            {
                "pillar": "v150_detabulated_compact_grid_recovery",
                **event_meta,
                "accepted": False,
                "reason": dec.reason,
            }
        )
    return current_md, False


def _find_recovered_table_span_idxs(current_md: str, recovered_htmls: Sequence[str]) -> set[int]:
    """Locate span indices of freshly recovered tables in ``current_md``."""
    recovered_idxs: set[int] = set()
    if not recovered_htmls:
        return recovered_idxs
    remaining = list(recovered_htmls)
    for tidx, sp in enumerate(extract_locked_spans(current_md)[0]):
        sp_clean = sp.text.strip()
        if sp_clean in remaining:
            recovered_idxs.add(tidx)
            remaining.remove(sp_clean)
    return recovered_idxs


async def _recover_tall_broadsheet_detab_grids(
    image: Image.Image,
    cur_md: str,
    orig_formulas: Sequence[str],
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    crop_max_tokens: int,
) -> tuple[str, int, set[int]]:
    """Recover de-tabulated compact grids on tall narrow broadsheets using vertical tiles."""
    current_md = cur_md
    calls = 0
    recovered_htmls: list[str] = []
    tiles = _build_tall_broadsheet_tiles(image)
    try:
        async def _run_tile(tid: str, tim: Image.Image) -> tuple[str, str, int]:
            try:
                raw_out = await invoke_vlm_view(vlm_fn, tim, TILE_TABLE_PROMPT, crop_max_tokens)
                return tid, raw_out, 1
            except Exception:
                return tid, "", 0

        tile_res = await asyncio.gather(*(_run_tile(tid, tim) for tid, tim in tiles))
    finally:
        for _, tim in tiles:
            tim.close()

    tile_cands: list[str] = []
    for _tid, raw_out, c_inc in tile_res:
        calls += c_inc
        for th in TABLE_RE.findall(raw_out):
            p9c, _ = normalize_table_html_p9c(th)
            if _is_clean_table_dom(p9c) and not any(_token_f1(p9c, prev) >= 0.80 for prev in tile_cands):
                tile_cands.append(p9c)

    for cand_idx, cand_p9c in enumerate(tile_cands):
        cur_tables = extract_tables_verbatim(current_md)
        if cur_tables and max(_token_f1(cand_p9c, et) for et in cur_tables) >= 0.45:
            continue
        current_md, ok = _try_accept_detab_candidate(
            current_md,
            cand_p9c,
            orig_formulas,
            events,
            event_meta={"mode": "tall_broadsheet_tiles", "cand_idx": cand_idx},
            log_reject=False,
        )
        if ok:
            recovered_htmls.append(cand_p9c.strip())
    return current_md, calls, _find_recovered_table_span_idxs(current_md, recovered_htmls)


async def run_v150_detabulated_compact_grid_recovery(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    min_conf: float = 0.60,
    max_layout_tables: int = 8,
    crop_max_tokens: int = 4096,
    v0_probe_cache_out: dict[tuple[int, int, int, int], tuple[str, int]] | None = None,
    detab_attempted_boxes_out: set[tuple[int, int, int, int]] | None = None,
) -> tuple[str, int, set[int]]:
    """Recover missing de-tabulated compact grids in-place when layout detects more tables than Stage-1,
    or on tall narrow multi-table broadsheets where compact grids may be emitted as prose lines.

    Strictly enforces ``row_recall >= 0.90``, ``row_precision >= 0.85``, ``overall_recall >= 0.95``,
    100% byte-exact ``FormulaLock``, and 100% byte-exact preservation of all existing ``<table>`` blocks.
    """
    if layout is None or not (cur_md or "").strip():
        return cur_md, 0, set()
    pp_tbls_hi = dedup_overlapping_table_blocks(
        layout.blocks_by_category("table", min_conf=min_conf),
        img_w=image.width,
        img_h=image.height,
    )
    orig_tables = extract_tables_verbatim(cur_md)
    if _count_nonlocked_prose_lines(cur_md) < 3:
        return cur_md, 0, set()

    has_layout_deficit = len(pp_tbls_hi) > len(orig_tables) and len(pp_tbls_hi) <= max_layout_tables
    max_n_tbls = max(len(pp_tbls_hi), len(orig_tables))
    is_tall_broadsheet = (
        (not has_layout_deficit)
        and image.height >= 3000
        and (float(image.height) / float(max(1, image.width))) >= 1.8
        and 4 <= max_n_tbls <= max_layout_tables
    )
    if not has_layout_deficit and not is_tall_broadsheet:
        return cur_md, 0, set()

    orig_formulas = extract_display_formulas_verbatim(cur_md)
    if is_tall_broadsheet:
        return await _recover_tall_broadsheet_detab_grids(
            image, cur_md, orig_formulas, vlm_fn, events, crop_max_tokens=crop_max_tokens
        )

    current_md = cur_md
    calls = 0
    recovered_htmls: list[str] = []
    sorted_hi = _sorted_layout_blocks(pp_tbls_hi, img_w=image.width, img_h=image.height)

    for blk_idx, (_blk, bb) in enumerate(sorted_hi):
        cur_tables = extract_tables_verbatim(current_md)
        if len(cur_tables) >= len(pp_tbls_hi):
            break
        x1, y1, x2, y2 = bb
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            continue
        raw_tbl, c_inc, probe_budget, _err = await _probe_table_box_v0_html(
            image, bb, vlm_fn, crop_max_tokens=crop_max_tokens
        )
        calls += c_inc
        if not raw_tbl:
            continue
        if v0_probe_cache_out is not None:
            v0_probe_cache_out[bb] = (raw_tbl, probe_budget)
        cand_p9c, _ = normalize_table_html_p9c(raw_tbl)
        if not _is_clean_table_dom(cand_p9c):
            events.append(
                {
                    "pillar": "v150_detabulated_compact_grid_recovery",
                    "layout_table_idx": blk_idx,
                    "accepted": False,
                    "reason": "reject_grid_dom_unhealthy",
                }
            )
            continue
        if cur_tables and max(_token_f1(cand_p9c, et) for et in cur_tables) >= 0.55:
            continue
        if detab_attempted_boxes_out is not None:
            detab_attempted_boxes_out.add(bb)

        current_md, ok = _try_accept_detab_candidate(
            current_md,
            cand_p9c,
            orig_formulas,
            events,
            event_meta={"layout_table_idx": blk_idx},
            log_reject=True,
        )
        if ok:
            recovered_htmls.append(cand_p9c.strip())

    return current_md, calls, _find_recovered_table_span_idxs(current_md, recovered_htmls)


def _adaptive_table_crop_max_tokens(base_max_tokens: int, v1_html: str, dom: Any) -> int:
    """General token-budget scaling for dense/giant table crops so HTML output is not truncated."""
    base = max(1024, int(base_max_tokens))
    html_len = len(v1_html or "")
    n_rows = int(getattr(dom, "num_rows", 0) or 0)
    n_cells = int(getattr(dom, "nonempty_cells", 0) or 0)
    if html_len >= 2400 or n_rows >= 14 or n_cells >= 60:
        est = max(8192, int(html_len * 1.6))
        return min(10240, max(base, est))
    return base


_STAGE4B_PROSE_WORD_RE = re.compile(r"[A-Za-z]{3,}|[\u4e00-\u9fff]{2,}")
_STAGE4B_COL0_TOK_RE = re.compile(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]")
_STAGE4B_TR_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_STAGE4B_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_STAGE4B_CELL_ATTR_RE = re.compile(r"<t[dh]\b([^>]*)>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_STAGE4B_ROWSPAN_VAL_RE = re.compile(r"rowspan\s*=\s*['\"]?(\d+)", re.IGNORECASE)


def _extract_rowspan_values(html_s: str) -> list[int]:
    return [int(m.group(1)) for m in _STAGE4B_ROWSPAN_VAL_RE.finditer(html_s or "") if int(m.group(1)) >= 2]


def _extract_rowspan_cells(html_frag: str) -> list[str]:
    out: list[str] = []
    for attrs, body in _STAGE4B_CELL_ATTR_RE.findall(html_frag or ""):
        m = _STAGE4B_ROWSPAN_VAL_RE.search(attrs)
        if m and int(m.group(1)) >= 2:
            txt = re.sub(r"<[^>]+>", " ", body).strip()
            if txt:
                out.append(txt)
    return out


def _extract_non_rowspan_cells(html_frag: str) -> list[str]:
    out: list[str] = []
    for attrs, body in _STAGE4B_CELL_ATTR_RE.findall(html_frag or ""):
        m = _STAGE4B_ROWSPAN_VAL_RE.search(attrs)
        if m and int(m.group(1)) >= 2:
            continue
        txt = re.sub(r"<[^>]+>", " ", body).strip()
        if txt:
            out.append(txt)
    return out


def _extract_non_numeric_prose_tokens(text: str) -> list[str]:
    plain = re.sub(r"<[^>]+>", " ", text or "")
    # Strip LaTeX command names (\frac, \partial, \mathrm, etc.) so math markup is never mistaken for prose bleed
    plain = re.sub(r"\\[A-Za-z]+", " ", plain)
    out: list[str] = []
    for m in _STAGE4B_PROSE_WORD_RE.finditer(plain):
        tok = m.group(0)
        if tok.isascii():
            out.append(tok.lower())
        else:
            # CJK character bigrams capture multi-character prose phrases robustly
            if len(tok) == 2:
                out.append(tok)
            else:
                for i in range(len(tok) - 1):
                    out.append(tok[i : i + 2])
    return out


def check_stage4b_bbox_bleed_and_col0_clip(
    v1_html: str,
    cand_html: str,
    outside_prose_md: str = "",
    *,
    sibling_tables_md: Sequence[str] = (),
) -> tuple[bool, str]:
    """Guard table crop replacements against outside-prose bleed, sibling-table bleed, or col-0 clipping."""
    dom_v1 = analyze_table_html_dom(v1_html)
    dom_c = analyze_table_html_dom(cand_html)

    if sibling_tables_md and len(cand_html) >= int(1.35 * max(1, len(v1_html))):
        def _content_tok_counter(html_s: str) -> collections.Counter[str]:
            plain_s = re.sub(r"\\[A-Za-z]+", " ", re.sub(r"<[^>]+>", " ", html_s or ""))
            return collections.Counter(t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(plain_s))

        added_all = _content_tok_counter(cand_html) - _content_tok_counter(v1_html)
        if sum(added_all.values()) >= 6:
            for sib in sibling_tables_md:
                sib_cnt = _content_tok_counter(sib)
                n_sib = sum(sib_cnt.values())
                if n_sib < 8:
                    continue
                n_ov = sum((added_all & sib_cnt).values())
                if n_ov >= 6 and (n_ov / float(n_sib)) >= 0.40:
                    return False, "reject_G4_sibling_table_bleed"

    v1_prose = collections.Counter(_extract_non_numeric_prose_tokens(v1_html))
    cand_prose = collections.Counter(_extract_non_numeric_prose_tokens(cand_html))
    added_prose = cand_prose - v1_prose
    n_added = sum(added_prose.values())
    n_cand = sum(cand_prose.values())

    if n_added >= 4 and outside_prose_md:
        page_prose = set(_extract_non_numeric_prose_tokens(outside_prose_md))
        n_bleed = sum(cnt for tok, cnt in added_prose.items() if tok in page_prose)
        bleed_ratio = n_bleed / float(max(1, n_added))
        if dom_c.num_rows > dom_v1.num_rows:
            if n_bleed >= 3 and bleed_ratio >= 0.30:
                return False, "reject_G4_outside_prose_bleed"
        elif n_added >= 10 and n_bleed >= 6 and bleed_ratio >= 0.45:
            return False, "reject_G4_outside_prose_bleed"

    if dom_v1.is_healthy and (not dom_v1.col_collapsed) and n_added >= 6 and n_cand > 0:
        v1_nums = len(NUM_TOKEN_RE.findall(re.sub(r"<[^>]+>", " ", v1_html)))
        cand_nums = len(NUM_TOKEN_RE.findall(re.sub(r"<[^>]+>", " ", cand_html)))
        if (
            (n_added / float(n_cand)) > 0.35
            and dom_c.num_rows > dom_v1.num_rows
            and (cand_nums - v1_nums) <= 1
        ):
            return False, "reject_G4_nonnumeric_prose_bleed"

    if dom_v1.is_healthy and (not dom_v1.col_collapsed):
        v1_col0_toks: list[str] = []
        for tr_inner in _STAGE4B_TR_RE.findall(v1_html):
            cells = _STAGE4B_CELL_RE.findall(tr_inner)
            if not cells:
                continue
            c0_txt = re.sub(r"<[^>]+>", " ", cells[0]).strip()
            if c0_txt:
                v1_col0_toks.extend(t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(c0_txt))
        if len(v1_col0_toks) >= 4:
            v1_c0_cnt = collections.Counter(v1_col0_toks)
            cand_all_txt = re.sub(r"<[^>]+>", " ", cand_html)
            cand_all_cnt = collections.Counter(t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(cand_all_txt))
            c0_pres = sum((v1_c0_cnt & cand_all_cnt).values()) / float(sum(v1_c0_cnt.values()))
            if c0_pres < 0.60:
                return False, "reject_G4_col0_truncation"

        # W1 (v3.1.18): Healthy 2-row prose-column bullet-split & text-drop guard.
        # An intact 2-row >=3-col table with zero empty cells and rich prose (>=250 visible chars)
        # must never be fractured into >=3 rows that introduce empty cells or synthetic rowspans
        # without substantial new text, or drop >=8% of Stage-1's visible characters.
        if (
            dom_v1.num_rows == 2
            and dom_v1.empty_cells == 0
            and dom_v1.rowspan_count == 0
            and dom_v1.mode_cols >= 3
            and dom_c.num_rows > dom_v1.num_rows
        ):
            vis_v1_2r = len(re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", v1_html or "")))
            if vis_v1_2r >= 250:
                vis_c_2r = len(re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", cand_html or "")))
                if (
                    (dom_c.empty_cells >= 1 or dom_c.rowspan_count >= 1) and vis_c_2r <= vis_v1_2r + 30
                ) or vis_c_2r < int(0.92 * vis_v1_2r):
                    return False, "reject_G4_2row_prose_split"

        # W2 (v3.1.18): Boundary multi-column data-row clip & deep-rowspan collapse guards:
        # a tight table bbox crop must never silently clip off a genuine multi-column top/bottom
        # row or fracture a deep vertical rowspan of a healthy Stage-1 table.
        if dom_c.num_rows < dom_v1.num_rows:
            v1_rs_vals = _extract_rowspan_values(v1_html)
            cand_rs_vals = _extract_rowspan_values(cand_html)
            max_rs_v1 = max(v1_rs_vals, default=1)
            max_rs_c = max(cand_rs_vals, default=1)
            row_drop = dom_v1.num_rows - dom_c.num_rows
            if max_rs_v1 >= 4 and max_rs_c < (max_rs_v1 - row_drop) and max_rs_c <= int(0.65 * max_rs_v1):
                return False, "reject_G4_rowspan_collapse"

            v1_trs = _STAGE4B_TR_RE.findall(v1_html)
            cand_trs = _STAGE4B_TR_RE.findall(cand_html)
            if len(v1_trs) >= 2:
                cand_all_txt = re.sub(r"<[^>]+>", " ", cand_html)
                cand_all_cnt = collections.Counter(t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(cand_all_txt))
                cand_nr_toks = [
                    t.lower()
                    for c_txt in _extract_non_rowspan_cells(cand_html)
                    for t in _STAGE4B_COL0_TOK_RE.findall(c_txt)
                ]
                cand_nr_cnt = collections.Counter(cand_nr_toks)
                out_toks = (
                    set(t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(outside_prose_md))
                    if outside_prose_md
                    else set()
                )
                boundary_pairs = (
                    (v1_trs[0], cand_trs[0] if cand_trs else ""),
                    (v1_trs[-1], cand_trs[-1] if cand_trs else ""),
                )
                for b_tr, c_tr in boundary_pairs:
                    b_cells = [re.sub(r"<[^>]+>", " ", c).strip() for c in _STAGE4B_CELL_RE.findall(b_tr)]
                    nonempty_b = [c for c in b_cells if c]
                    if len(nonempty_b) >= 2:
                        b_toks = [t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(" ".join(nonempty_b))]
                        if len(b_toks) >= 2:
                            b_cnt = collections.Counter(b_toks)
                            b_pres = sum((b_cnt & cand_all_cnt).values()) / float(sum(b_cnt.values()))
                            if b_pres < 0.30:
                                out_ov = sum(1 for t in b_toks if t in out_toks) / float(len(b_toks))
                                if out_ov < 0.70:
                                    return False, "reject_G4_boundary_row_clip"
                    if _extract_rowspan_values(b_tr):
                        nr_cells = _extract_non_rowspan_cells(b_tr)
                        if len(nr_cells) >= 2:
                            nr_toks = [t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(" ".join(nr_cells))]
                            if len(nr_toks) >= 2:
                                nr_cnt = collections.Counter(nr_toks)
                                nr_pres = sum((nr_cnt & cand_nr_cnt).values()) / float(sum(nr_cnt.values()))
                                b_rs_toks = [
                                    t.lower()
                                    for c_txt in _extract_rowspan_cells(b_tr)
                                    for t in _STAGE4B_COL0_TOK_RE.findall(c_txt)
                                ]
                                b_rs_cnt = collections.Counter(b_rs_toks)
                                c_tr_txt = re.sub(r"<[^>]+>", " ", c_tr)
                                c_tr_cnt = collections.Counter(
                                    t.lower() for t in _STAGE4B_COL0_TOK_RE.findall(c_tr_txt)
                                )
                                c_tr_excess = c_tr_cnt - b_rs_cnt
                                b_row_pres = sum((nr_cnt & c_tr_excess).values()) / float(sum(nr_cnt.values()))
                                if nr_pres < 0.30 and b_row_pres < 0.60:
                                    out_ov = sum(1 for t in nr_toks if t in out_toks) / float(len(nr_toks))
                                    if out_ov < 0.70:
                                        return False, "reject_G4_boundary_row_clip"

        # Extreme single-table crop bloat guard on healthy non-collapsed Stage-1 tables.
        if len(cand_html) >= int(1.75 * max(1, len(v1_html))):
            vis_v1 = len(re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", v1_html or "")))
            vis_c = len(re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", cand_html or "")))
            if (
                dom_c.num_rows <= dom_v1.num_rows
                and vis_c <= int(1.30 * max(1, vis_v1))
                and dom_c.empty_cells >= max(20, 2 * max(1, dom_v1.empty_cells))
                and (dom_c.empty_cells - dom_v1.empty_cells) >= 16
            ):
                return False, "reject_G4_empty_cell_bloat"
            if (
                dom_c.num_rows <= dom_v1.num_rows + 1
                and vis_v1 >= 80
                and vis_c > int(1.75 * vis_v1)
                and dom_v1.mode_cols >= 3
                and dom_c.mode_cols >= max(dom_v1.mode_cols + 3, int(1.75 * dom_v1.mode_cols))
            ):
                return False, "reject_G4_crop_column_bloat"

    return True, "ok"


async def _probe_table_box_v0_html(
    image: Image.Image,
    bb: tuple[int, int, int, int],
    vlm_fn: VlmCallFn,
    *,
    crop_max_tokens: int,
) -> tuple[str, int, int, str | None]:
    """Run a single deterministic 2x tight crop read for content-verified multi-table pairing.

    Returns ``(table_html, calls_inc, token_budget_used, error_name)``.
    """
    x1, y1, x2, y2 = bb
    w, h = x2 - x1, y2 - y1
    if w < 24 or h < 24:
        return "", 0, 0, None
    eff_tokens = max(int(crop_max_tokens), 8192 if (w * h) >= 1_500_000 else int(crop_max_tokens))
    raw_c = image.crop((max(0, x1 - 16), max(0, y1 - 16), min(image.width, x2 + 16), min(image.height, y2 + 16)))
    scaled_c = _resize_capped(raw_c, 2.0, max_pixels=3_500_000)
    crop_im = ImageOps.expand(scaled_c, border=24, fill=(255, 255, 255))
    if scaled_c is not raw_c:
        scaled_c.close()
    raw_c.close()
    try:
        raw_out = await invoke_vlm_view(
            vlm_fn,
            crop_im,
            TABLE_CROP_PROMPT,
            eff_tokens,
            temperature=0.0,
            top_p=1.0,
        )
        ts = TABLE_RE.findall(raw_out)
        return (max(ts, key=len) if ts else ""), 1, eff_tokens, None
    except Exception as exc:  # noqa: BLE001
        return "", 0, 0, type(exc).__name__
    finally:
        crop_im.close()


async def _probe_table_pair_visual_triggers(
    image: Image.Image,
    v1_p9c: str,
    dom: Any,
    v1_broken: bool,
    bb: tuple[int, int, int, int],
    *,
    seal_boxes: Sequence[tuple[int, int, int, int]],
    n_layout_tbls: int,
    n_span_tbls: int,
    table_visual_scorer: TableVisualScorerFn,
    enable_broadsheet_highres_trigger: bool = True,
    require_low_rb_or_dom_trigger: bool = False,
    enable_highres_ondemand_recovery: bool = False,
    max_input_pixels: int = 8_294_400,
    enable_financial_table_fastpath: bool = True,
) -> dict[str, Any] | None:
    """Run Gate-0 visual probe on ``(v1_p9c, bb)`` and return trigger metadata, or ``None`` if skipped."""
    x1, y1, x2, y2 = bb
    rb_probe = image.crop((max(0, x1 - 4), max(0, y1 - 4), min(image.width, x2 + 4), min(image.height, y2 + 4)))
    rb_probe_eval = rb_probe
    try:
        seal_overlap = _bbox_overlaps_any(bb, seal_boxes) if seal_boxes else False
        has_red_seal, _red_ratio, _ = detect_red_seal_in_crop(rb_probe, seal_overlap=seal_overlap)
        if has_red_seal:
            rb_probe_eval, _ = suppress_red_seal_rgb(rb_probe)
        blur_var = compute_ink_laplacian_blur_var(rb_probe_eval)
        is_blurry = (blur_var > 1e-3) and (blur_var < INK_BLUR_VAR_THRESH)
        probe_vm = (await asyncio.to_thread(table_visual_scorer, rb_probe_eval, v1_p9c, [v1_p9c]))[0]
    finally:
        if rb_probe_eval is not rb_probe:
            rb_probe_eval.close()
        rb_probe.close()

    if not probe_vm.get("rb_available"):
        return None
    v1_rb = float(probe_vm.get("v1_rb", 1.0))
    v1_topo = float(probe_vm.get("v1_topo", 1.0))
    v1_hyb = float(probe_vm.get("v1_hyb", 1.0))
    v1_cc = bool(probe_vm.get("v1_col_collapse", False))
    span_ok = bool(probe_vm.get("cand_span_balance_ok", True))

    reasons: list[str] = []
    if v1_broken or not span_ok:
        reasons.append("V148_DOM_BROKEN")
    has_spans_probe = (dom.colspan_count + dom.rowspan_count) >= 1
    has_sec_div_probe = _has_empty_padded_section_rows(v1_p9c)
    fin_proof_failed = 0
    fin_decimal_anomalies = 0
    if enable_financial_table_fastpath and (not v1_broken) and dom.num_rows >= 4 and dom.mode_cols >= 3:
        fin_audit = audit_single_table_neuro_symbolic(v1_p9c)
        fin_proof_failed = int(fin_audit.get("accounting_failed", 0))
        fin_decimal_anomalies = len(detect_decimal_separator_anomalies(v1_p9c))
        if has_sec_div_probe and (
            is_benign_financial_section_table(v1_p9c, dom=dom, audit=fin_audit, v1_rb=v1_rb, v1_topo=v1_topo)
            or (
                (fin_proof_failed > 0 or fin_decimal_anomalies > 0)
                and v1_rb >= 0.65
                and v1_topo >= 0.58
                and v1_hyb >= 0.38
                and not (has_spans_probe and v1_rb < 0.62)
            )
        ):
            has_sec_div_probe = False
    has_placeholder_row_probe = _has_all_placeholder_data_row(v1_p9c) and v1_topo < 0.58
    if v1_rb < 0.56 or v1_hyb < 0.38 or (has_spans_probe and v1_rb < 0.62) or has_sec_div_probe:
        reasons.append("V148_LOW_RB_OR_T3")
    if fin_proof_failed > 0 or fin_decimal_anomalies > 0:
        reasons.append("V321_FINANCIAL_PROOF_ANOMALY")
    if v1_cc or v1_topo < 0.48 or (v1_topo < 0.53 and v1_rb < 0.65) or has_placeholder_row_probe:
        reasons.append("V148_TOPO_MISMATCH")
    if enable_broadsheet_highres_trigger and (image.width * image.height) >= 8_300_000 and max(n_layout_tbls, n_span_tbls) >= 4:
        reasons.append("V148_BROADSHEET_HIGHRES")
    img_px = max(1, image.width * image.height)
    img_scale = min(1.0, math.sqrt(float(max_input_pixels) / float(img_px))) if max_input_pixels > 0 else 1.0
    is_downscaled_page = img_scale < 0.85
    ondemand_reasons: list[str] = []
    if enable_highres_ondemand_recovery:
        if img_px > int(max_input_pixels) > 0 and (
            dom.num_rows >= 15
            or dom.nonempty_cells >= 60
            or (img_scale < 0.80 and dom.nonempty_cells >= 12)
        ):
            ondemand_reasons.append("V150_DOWNSCALED_DENSE_TABLE")
        if dom.mode_cols >= 6 and dom.num_rows >= 4 and (v1_rb - v1_topo) >= 0.14 and v1_topo < 0.56:
            ondemand_reasons.append("V150_WIDE_TOPO_COL_DEFICIT")
        reasons.extend(ondemand_reasons)
    dense_fin_force, _ = should_force_dense_table_refinement(
        v1_p9c,
        y2 - y1,
        image.height,
        has_red_seal=has_red_seal,
        blur_var=blur_var,
    )
    if dense_fin_force:
        reasons.append("V148_DENSE_TALL_FINANCIAL_GUARD")
    dense_guard_only = reasons == ["V148_DENSE_TALL_FINANCIAL_GUARD"]
    if (not reasons) or (dense_guard_only and (not has_red_seal) and (not is_blurry)):
        return None
    has_primary = (
        ("V148_DOM_BROKEN" in reasons)
        or ("V148_LOW_RB_OR_T3" in reasons)
        or ("V321_FINANCIAL_PROOF_ANOMALY" in reasons)
    )
    has_opt_fin = dense_fin_force and (has_red_seal or is_blurry)
    has_ondemand = bool(ondemand_reasons)
    if require_low_rb_or_dom_trigger:
        if not (has_primary or has_opt_fin or has_ondemand):
            return None
    proof_anomaly_only = bool(
        "V321_FINANCIAL_PROOF_ANOMALY" in reasons
        and all(r in {"V321_FINANCIAL_PROOF_ANOMALY", "V148_DENSE_TALL_FINANCIAL_GUARD"} for r in reasons)
        and (not has_opt_fin)
        and (not v1_cc)
        and span_ok
    )
    ondemand_single_view_only = bool(has_ondemand and (not has_primary) and (not has_opt_fin) and (not v1_cc) and span_ok)

    has_structural_issue = bool(
        v1_broken
        or v1_cc
        or (not span_ok)
        or v1_rb < 0.56
        or v1_hyb < 0.38
        or v1_topo < 0.48
        or (v1_topo < 0.53 and v1_rb < 0.65)
        or has_placeholder_row_probe
        or ("V148_TOPO_MISMATCH" in reasons)
        or (
            "V148_LOW_RB_OR_T3" in reasons
            and not (
                has_sec_div_probe
                and v1_rb >= 0.56
                and v1_hyb >= 0.38
                and not (has_spans_probe and v1_rb < 0.62)
            )
        )
    )
    return {
        "reasons": reasons,
        "dense_guard_only": dense_guard_only,
        "ondemand_single_view_only": ondemand_single_view_only,
        "proof_anomaly_only": proof_anomaly_only,
        "fin_proof_failed": fin_proof_failed,
        "fin_decimal_anomalies": fin_decimal_anomalies,
        "is_downscaled_page": is_downscaled_page,
        "dense_fin_force": dense_fin_force,
        "has_red_seal": has_red_seal,
        "is_blurry": is_blurry,
        "has_sec_div_probe": has_sec_div_probe,
        "has_placeholder_row_probe": has_placeholder_row_probe,
        "has_structural_issue": has_structural_issue,
        "v1_rb": v1_rb,
        "v1_topo": v1_topo,
        "v1_cc": v1_cc,
        "span_ok": span_ok,
    }


async def _run_table_bestof4_views(
    cur_md: str,
    tidx: int,
    sp: Any,
    v1_p9c: str,
    dom: Any,
    v1_broken: bool,
    views: Sequence[dict[str, Any]],
    rb_crop: Image.Image,
    probe: dict[str, Any],
    *,
    eff_crop_max_tokens: int,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    table_visual_scorer: TableVisualScorerFn,
    enable_visual_uncollapse: bool,
    enable_header_row_recovery: bool,
    precomputed_v0: tuple[str, int] | None,
    detect_swap: bool,
    enable_highres_ondemand_recovery: bool = False,
) -> tuple[str | None, int, bool, tuple[str, int] | None, bool]:
    """Run ``v0`` (with cache reuse, swap detection, and early exit) + Best-of-4 consensus scoring."""
    calls = 0
    view_htmls: dict[str, str] = {}
    cached_std_v0: tuple[str, int] | None = None
    early_exit = False

    async def _run_rb_view(vw: dict[str, Any]) -> tuple[str, str, int]:
        try:
            raw = await invoke_vlm_view(
                vlm_fn,
                vw["image"],
                vw["prompt"],
                eff_crop_max_tokens,
                temperature=vw["temperature"],
                top_p=vw["top_p"],
            )
            ts = TABLE_RE.findall(raw)
            return str(vw["view_id"]), (max(ts, key=len) if ts else ""), 1
        except Exception:
            return str(vw["view_id"]), "", 0

    if views:
        is_std_v0 = str(views[0].get("view_id")) == "v1_tight2x_t0" and views[0].get("prompt") == TABLE_CROP_PROMPT
        can_reuse_v0 = (
            precomputed_v0 is not None
            and bool(precomputed_v0[0])
            and int(precomputed_v0[1]) >= eff_crop_max_tokens
            and is_std_v0
        )
        if can_reuse_v0 and precomputed_v0 is not None:
            v0_id, cand_raw, c0_inc, v0_budget = str(views[0]["view_id"]), precomputed_v0[0], 0, int(precomputed_v0[1])
        else:
            v0_id, cand_raw, c0_inc = await _run_rb_view(views[0])
            v0_budget = eff_crop_max_tokens
        calls += c0_inc
        view_htmls[v0_id] = cand_raw
        if cand_raw and is_std_v0:
            cached_std_v0 = (cand_raw, v0_budget)

        if detect_swap and cand_raw:
            c0_chk, _ = normalize_table_html_p9c(cand_raw)
            if (
                sum(_extract_tokens(v1_p9c).values()) >= 4
                and sum(_extract_tokens(c0_chk).values()) >= 4
                and _token_f1(v1_p9c, c0_chk) < 0.35
            ):
                return None, calls, True, cached_std_v0, False

        if (
            cand_raw
            and (not v1_broken)
            and (not probe["has_sec_div_probe"])
            and (not probe["has_placeholder_row_probe"])
            and (not probe["has_red_seal"])
            and (not probe["is_blurry"])
            and (not probe["dense_fin_force"])
            and probe["span_ok"]
            and (not probe["v1_cc"])
            and (probe["v1_topo"] >= 0.60 or (probe["v1_rb"] >= 0.55 and probe["v1_topo"] >= 0.50))
        ):
            c0_p9c, _ = normalize_table_html_p9c(cand_raw)
            dom_c0 = analyze_table_html_dom(c0_p9c)
            if (
                dom_c0.is_healthy
                and dom_c0.num_rows == dom.num_rows
                and dom_c0.mode_cols == dom.mode_cols
                and compute_pairwise_teds_pair(v1_p9c, c0_p9c)[1] >= 0.990
                and _token_f1(v1_p9c, c0_p9c) >= 0.985
            ):
                early_exit = True
        if (not early_exit) and len(views) > 1:
            for vid, tbl_h, c_inc in await asyncio.gather(*(_run_rb_view(vw) for vw in views[1:])):
                calls += c_inc
                view_htmls[vid] = tbl_h

    ctx_before_tbl = cur_md[max(0, sp.start - 500) : sp.start]
    if ctx_before_tbl.strip():
        for _vk, _vh in list(view_htmls.items()):
            if _vh:
                view_htmls[_vk] = strip_leaked_caption_row0(v1_p9c, _vh, ctx_before_tbl)
    allow_near_clean = bool(
        enable_highres_ondemand_recovery
        and v1_broken
        and (probe["v1_rb"] < 0.35 or probe["v1_cc"])
    )
    clusters, view_status = cluster_clean_table_views(
        v1_p9c,
        view_htmls,
        allow_near_clean_broken_rescue=allow_near_clean,
    )
    bo4_why = ""
    chosen_html: str | None = None
    if clusters:
        vis_list = await asyncio.to_thread(table_visual_scorer, rb_crop, v1_p9c, [c["cand_html"] for c in clusters])
        ok, bo4_why, win_html, _aud = _select_best_table_cluster(
            v1_p9c,
            clusters,
            vis_list,
            ctx_before=ctx_before_tbl,
            ctx_after=cur_md[sp.end : min(len(cur_md), sp.end + 250)],
            p4_mode=False,
            enable_visual_uncollapse=enable_visual_uncollapse,
            enable_header_row_recovery=enable_header_row_recovery,
            has_red_seal=probe["has_red_seal"],
            is_low_blur=probe["is_blurry"],
            is_downscaled_page=bool(probe.get("is_downscaled_page", False)),
            enable_highres_ondemand_gates=enable_highres_ondemand_recovery,
        )
        if ok:
            outside_prose_md = TABLE_RE.sub("\n\n", cur_md)
            sib_tbls = [t for t in extract_tables_verbatim(cur_md) if t != sp.text]
            bleed_ok, bleed_why = check_stage4b_bbox_bleed_and_col0_clip(
                v1_p9c, win_html, outside_prose_md, sibling_tables_md=sib_tbls
            )
            if not bleed_ok:
                ok = False
                bo4_why = bleed_why
        events.append(
            {
                "pillar": "v150_renderback_bestof4_table",
                "table_idx": tidx,
                "triggers": probe["reasons"],
                "accepted": ok,
                "reason": bo4_why,
            }
        )
        if ok:
            chosen_html = normalize_table_html_p9c(win_html)[0]

    # Track whether multi-view Bo4 already confirmed Stage-1's exact (num_rows, mode_cols)
    # grid on a non-broken, non-collapsed table (preserving v3.1.8 giant_dense_fin skip).
    bo4_confirmed_same_grid = False
    if (chosen_html is None) and (not v1_broken) and (not probe["v1_cc"]) and probe["span_ok"]:
        n_same_grid_views = sum(1 for st in view_status.values() if st == "identical_to_v1")
        has_same_grid_cluster = False
        for cl in clusters:
            cl_dom = analyze_table_html_dom(cl["cand_html"])
            if cl_dom.num_rows == dom.num_rows and cl_dom.mode_cols == dom.mode_cols:
                has_same_grid_cluster = True
                n_same_grid_views += int(cl.get("n_agree", 0))
        min_same_grid_views = 1 if (early_exit or len(views) == 1) else 2
        if (
            (clusters and bo4_why == "reject_G1_identical_structure_churn" and has_same_grid_cluster)
            or n_same_grid_views >= min_same_grid_views
        ):
            bo4_confirmed_same_grid = True
    return chosen_html, calls, False, cached_std_v0, bo4_confirmed_same_grid


async def _try_giant_row_chunk_fallback(
    rb_crop: Image.Image,
    v1_p9c: str,
    dom: Any,
    tidx: int,
    probe: dict[str, Any],
    *,
    v1_broken: bool,
    bo4_confirmed_same_grid: bool,
    eff_crop_max_tokens: int,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    table_visual_scorer: TableVisualScorerFn,
    cur_md: str = "",
    sp_text: str = "",
    max_chunks: int | None = None,
) -> tuple[str | None, int]:
    """Run row-chunking fallback for giant tall tables when Best-of-4 does not accept."""
    if max_chunks is not None and int(max_chunks) < 2:
        return None, 0
    cw, ch = rb_crop.size
    reasons = probe["reasons"]
    giant_standard = (
        ch >= 1600
        and (cw * ch) >= 3_500_000
        and (
            probe["has_structural_issue"]
            or ("V148_BROADSHEET_HIGHRES" in reasons and (probe["v1_rb"] < 0.65 or probe["v1_topo"] < 0.55))
        )
    )
    giant_dense_fin_severe = bool(
        v1_broken or probe["v1_cc"] or (not probe["span_ok"]) or (probe["v1_rb"] < 0.48) or (probe["v1_topo"] < 0.45)
    )
    giant_dense_fin = (
        probe["has_structural_issue"]
        and giant_dense_fin_severe
        and (not bo4_confirmed_same_grid)
        and probe["dense_fin_force"]
        and (dom.num_rows >= 28 or ch >= 1400 or (cw * ch) >= 2_500_000)
    )
    if not (giant_standard or giant_dense_fin):
        return None, 0

    ov_px = max(24, min(64, int(round(ch * 0.025)))) if giant_dense_fin else 0
    tgt_px = 1_800_000 if giant_dense_fin else 2_800_000
    if max_chunks is not None:
        tgt_px = max(tgt_px, int(math.ceil(float(cw * ch) / float(int(max_chunks)))) + 1)
    chunks, ch_meta = await asyncio.to_thread(
        plan_giant_row_chunks,
        rb_crop,
        target_chunk_px=tgt_px,
        overlap_px=ov_px,
        force_header=giant_dense_fin,
        clean_red_seal=probe["has_red_seal"],
        sharpen_blurry=probe["is_blurry"],
    )
    if len(chunks) < 2 or (max_chunks is not None and len(chunks) > int(max_chunks)):
        for ch_im in chunks:
            ch_im.close()
        return None, 0

    ch_htmls: list[str] = []
    calls = 0
    try:
        raw_chunks = await asyncio.gather(
            *(invoke_vlm_view(vlm_fn, ch_im, TABLE_CROP_PROMPT, eff_crop_max_tokens) for ch_im in chunks)
        )
        calls += len(raw_chunks)
        for raw_c in raw_chunks:
            ts = TABLE_RE.findall(raw_c)
            ch_htmls.append(max(ts, key=len) if ts else "")
    finally:
        for ch_im in chunks:
            ch_im.close()

    stitched, st_why = stitch_row_chunked_tables(ch_htmls, expect_repeated_header=bool(ch_meta.get("use_header")))
    if stitched is None:
        events.append({"pillar": "v149_giant_row_chunk", "table_idx": tidx, "triggers": reasons, "accepted": False, "reason": st_why})
        return None, calls
    vm_g = (await asyncio.to_thread(table_visual_scorer, rb_crop, v1_p9c, [stitched]))[0]
    ok_g, why_g = evaluate_v149_giant_chunk_gate(v1_p9c, stitched, vm_g)
    if ok_g and cur_md:
        outside_prose_md = TABLE_RE.sub("\n\n", cur_md)
        sib_tbls = [t for t in extract_tables_verbatim(cur_md) if t != sp_text] if sp_text else []
        bleed_ok, bleed_why = check_stage4b_bbox_bleed_and_col0_clip(
            v1_p9c, stitched, outside_prose_md, sibling_tables_md=sib_tbls
        )
        if not bleed_ok:
            ok_g, why_g = False, bleed_why
    events.append({"pillar": "v149_giant_row_chunk", "table_idx": tidx, "triggers": reasons, "accepted": ok_g, "reason": why_g})
    return (stitched if ok_g else None), calls


async def _rescue_single_table_pair(
    image: Image.Image,
    cur_md: str,
    tidx: int,
    sp: Any,
    bb: tuple[int, int, int, int],
    *,
    seal_boxes: Sequence[tuple[int, int, int, int]],
    n_layout_tbls: int,
    n_span_tbls: int,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    crop_max_tokens: int,
    default_prompt: str,
    table_visual_scorer: TableVisualScorerFn,
    enable_visual_uncollapse: bool,
    enable_header_row_recovery: bool,
    precomputed_v0: tuple[str, int] | None = None,
    detect_swap: bool = False,
    enable_broadsheet_highres_trigger: bool = True,
    require_low_rb_or_dom_trigger: bool = False,
    max_views: int = 0,
    enable_highres_ondemand_recovery: bool = False,
    max_input_pixels: int = 8_294_400,
    layout_blocks: Sequence[Any] | None = None,
    enable_seal_table_guard: bool = False,
    enable_financial_table_fastpath: bool = True,
    call_budget_remaining: int | None = None,
) -> tuple[str | None, int, bool, tuple[str, int] | None]:
    """Run Gate-0 + Render-Back Best-of-4 + Giant Row-Chunk rescue for one paired ``(span, bbox)``."""
    v1_p9c, v1_p9c_rules = normalize_table_html_p9c(sp.text)
    p9c_fallback = v1_p9c if ("p9c_financial_thousands_dot_fix" in v1_p9c_rules and v1_p9c != sp.text) else None
    if call_budget_remaining is not None and call_budget_remaining <= 0:
        return p9c_fallback, 0, False, None
    dom = analyze_table_html_dom(v1_p9c)
    v1_broken = (
        (not dom.parseable)
        or dom.is_ragged
        or dom.has_unclosed_tags
        or dom.has_empty_tr
        or dom.col_collapsed
        or dom.has_rowspan_overflow
    )
    if (not v1_broken) and (dom.num_rows < 2 or dom.nonempty_cells < 6):
        return p9c_fallback, 0, False, None

    probe = await _probe_table_pair_visual_triggers(
        image, v1_p9c, dom, v1_broken, bb, seal_boxes=seal_boxes, n_layout_tbls=n_layout_tbls,
        n_span_tbls=n_span_tbls, table_visual_scorer=table_visual_scorer,
        enable_broadsheet_highres_trigger=enable_broadsheet_highres_trigger,
        require_low_rb_or_dom_trigger=require_low_rb_or_dom_trigger,
        enable_highres_ondemand_recovery=enable_highres_ondemand_recovery,
        max_input_pixels=max_input_pixels, enable_financial_table_fastpath=enable_financial_table_fastpath,
    )
    if probe is None:
        return p9c_fallback, 0, False, None

    seal_guard_active = False
    seal_guard_reason = ""
    if enable_seal_table_guard and probe["has_red_seal"]:
        from uzhi_ocr_luma.seal_table_guard import assess_table_red_seal_risk

        x1_s, y1_s, x2_s, y2_s = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
        raw_seal_probe = image.crop(
            (max(0, x1_s - 4), max(0, y1_s - 4), min(image.width, x2_s + 4), min(image.height, y2_s + 4))
        )
        try:
            seal_ov = _bbox_overlaps_any(bb, seal_boxes) if seal_boxes else False
            seal_risk = assess_table_red_seal_risk(raw_seal_probe, seal_overlap=seal_ov)
            seal_guard_active = bool(seal_risk.has_dense_interior_seal)
            seal_guard_reason = seal_risk.reason
        finally:
            raw_seal_probe.close()

    eff_crop_max_tokens = _adaptive_table_crop_max_tokens(crop_max_tokens, v1_p9c, dom)
    pre_calls = 0
    budget_left: int | None = call_budget_remaining
    stripe_attempted = False
    if enable_financial_table_fastpath:
        early_html, v1_p9c, pre_calls, budget_left, stripe_attempted, stop_early = await try_financial_table_prerescue(
            PreRescueContext(
                image=image, bbox=bb, v1_p9c=v1_p9c, dom=dom, tidx=tidx, probe=probe,
                v1_broken=v1_broken, seal_guard_active=seal_guard_active, budget_left=budget_left,
            ),
            events,
            RowBandRefineOptions(
                vlm_fn=vlm_fn, invoke_view_fn=invoke_vlm_view, crop_max_tokens=eff_crop_max_tokens,
                has_red_seal=bool(probe["has_red_seal"]), is_blurry=bool(probe["is_blurry"]),
                suppress_red_seal_fn=suppress_red_seal_rgb, max_bands=3,
            ),
            ParallelStripeOptions(
                vlm_fn=vlm_fn, invoke_view_fn=invoke_vlm_view, plan_chunks_fn=plan_giant_row_chunks,
                stitch_chunks_fn=stitch_row_chunked_tables, eval_gate_fn=evaluate_v149_giant_chunk_gate,
                bleed_check_fn=check_stage4b_bbox_bleed_and_col0_clip, table_visual_scorer=table_visual_scorer,
                table_crop_prompt=TABLE_CROP_PROMPT, eff_crop_max_tokens=eff_crop_max_tokens,
                cur_md=cur_md, sp_text=sp.text, min_rows=48,
            ),
        )
        if v1_p9c != sp.text:
            p9c_fallback = v1_p9c
            dom = analyze_table_html_dom(v1_p9c)
        if stop_early:
            return (early_html if early_html is not None else p9c_fallback), pre_calls, False, None

    if probe["dense_guard_only"]:
        views, rb_crop = _build_v150_focused_clean_view(
            image, bb, has_red_seal=probe["has_red_seal"], is_blurry=probe["is_blurry"]
        )
    elif probe.get("ondemand_single_view_only"):
        views, rb_crop = _build_v150_highres_ondemand_view(
            image,
            bb,
            default_prompt=default_prompt,
            layout_blocks=layout_blocks,
            has_red_seal=probe["has_red_seal"],
            is_blurry=probe["is_blurry"],
        )
    else:
        views, rb_crop = build_v148_four_views(
            image,
            bb,
            v1_html=v1_p9c,
            default_prompt=default_prompt,
            layout_blocks=layout_blocks,
            highres_ondemand_enabled=enable_highres_ondemand_recovery,
            seal_boxes=seal_boxes,
            has_red_seal=probe["has_red_seal"],
            protect_all_seal_views=seal_guard_active,
        )
        eff_max_views = max_views
        if budget_left is not None:
            eff_max_views = budget_left if eff_max_views <= 0 else min(eff_max_views, budget_left)
        if eff_max_views > 0 and len(views) > eff_max_views:
            for extra_vw in views[eff_max_views:]:
                extra_vw["image"].close()
            views = views[:eff_max_views]
    try:
        chosen_html, pair_calls, swapped, cached_std_v0, bo4_confirmed_same_grid = await _run_table_bestof4_views(
            cur_md, tidx, sp, v1_p9c, dom, v1_broken, views, rb_crop, probe,
            eff_crop_max_tokens=eff_crop_max_tokens, vlm_fn=vlm_fn, events=events,
            table_visual_scorer=table_visual_scorer, enable_visual_uncollapse=enable_visual_uncollapse,
            enable_header_row_recovery=enable_header_row_recovery, precomputed_v0=precomputed_v0,
            detect_swap=detect_swap, enable_highres_ondemand_recovery=enable_highres_ondemand_recovery,
        )
        if swapped:
            return None, pre_calls + pair_calls, True, cached_std_v0
        if chosen_html is not None and seal_guard_active:
            from uzhi_ocr_luma.seal_table_guard import evaluate_seal_table_numeric_integrity

            num_dec = evaluate_seal_table_numeric_integrity(v1_p9c, chosen_html)
            if not num_dec.accepted:
                events.append({"pillar": "seal_table_guard", "table_idx": tidx, "accepted": False, "reason": num_dec.reason, "numeric_retention": num_dec.numeric_retention})
                chosen_html = None
        if chosen_html is None and not probe.get("ondemand_single_view_only"):
            rem_giant = max(0, budget_left - pair_calls) if budget_left is not None else None
            if seal_guard_active:
                events.append({"pillar": "seal_table_guard", "table_idx": tidx, "action": "skip_substrip_recrop", "accepted": True, "reason": seal_guard_reason})
            elif (not stripe_attempted) and (rem_giant is None or rem_giant >= 2):
                chosen_html, g_calls = await _try_giant_row_chunk_fallback(
                    rb_crop, v1_p9c, dom, tidx, probe, v1_broken=v1_broken,
                    bo4_confirmed_same_grid=bo4_confirmed_same_grid, eff_crop_max_tokens=eff_crop_max_tokens,
                    vlm_fn=vlm_fn, events=events, table_visual_scorer=table_visual_scorer,
                    cur_md=cur_md, sp_text=sp.text, max_chunks=rem_giant,
                )
                pair_calls += g_calls
        if chosen_html is None:
            chosen_html = p9c_fallback
        return chosen_html, pre_calls + pair_calls, False, cached_std_v0
    finally:
        rb_crop.close()
        for vw in views:
            vw["image"].close()


async def _apply_unmatched_bipartite_recovery(
    image: Image.Image,
    out_md: str,
    bipartite_boxes: Sequence[tuple[Any, tuple[int, int, int, int]]],
    box_htmls_p9c: Sequence[str],
    match: Any,
    *,
    events: list[dict[str, Any]],
    table_visual_scorer: TableVisualScorerFn,
    enable_compact_grid_recovery: bool,
    compact_grid_min_conf: float,
    detab_attempted_boxes: set[tuple[int, int, int, int]],
) -> str:
    """Recover unmatched high-confidence omitted or de-tabulated layout tables after replacements."""
    cur_tables_existing = extract_tables_verbatim(out_md)
    omitted_insertions: list[tuple[int | None, str, int, dict[str, Any]]] = []
    detab_candidates: list[tuple[int, tuple[int, int, int, int], str]] = []

    for bi in match.unmatched_box_idxs:
        cand_p9c = box_htmls_p9c[bi]
        if not cand_p9c:
            continue
        blk_i, bb_i = bipartite_boxes[bi]
        _, box_conf = block_aabb_and_conf(blk_i, image.width, image.height)
        x1, y1, x2, y2 = bb_i
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        rb_om = image.crop((max(0, x1 - 4), max(0, y1 - 4), min(image.width, x2 + 4), min(image.height, y2 + 4)))
        try:
            vis_om = (await asyncio.to_thread(table_visual_scorer, rb_om, cand_p9c, [cand_p9c]))[0]
        finally:
            rb_om.close()
        ok_om, why_om, aud_om = should_accept_omitted_layout_table(
            cand_p9c,
            out_md,
            cur_tables_existing,
            box_conf=box_conf,
            box_area=box_area,
            vis_metrics=vis_om,
        )
        if ok_om:
            anchor_idx: int | None = None
            for prev_bi in range(bi - 1, -1, -1):
                if prev_bi in match.box_to_span:
                    anchor_idx = match.box_to_span[prev_bi]
                    break
            if anchor_idx is None and any(nxt_bi in match.box_to_span for nxt_bi in range(bi + 1, len(bipartite_boxes))):
                anchor_idx = -1
            omitted_insertions.append((anchor_idx, cand_p9c, bi, aud_om))
            cur_tables_existing.append(cand_p9c)
        else:
            events.append(
                {
                    "pillar": "v150_omitted_layout_table_recovery",
                    "box_idx": bi,
                    "accepted": False,
                    "reason": why_om,
                    "audit": aud_om,
                }
            )
            if (
                enable_compact_grid_recovery
                and box_conf >= compact_grid_min_conf
                and bb_i not in detab_attempted_boxes
                and _is_clean_table_dom(cand_p9c)
            ):
                detab_candidates.append((bi, bb_i, cand_p9c))

    if omitted_insertions:
        next_md, inserted_n = insert_omitted_tables_preserving_locks(
            out_md,
            insertions=[(anc, html) for anc, html, _, _ in omitted_insertions],
        )
        ok_insert = inserted_n == len(omitted_insertions)
        if ok_insert:
            out_md = next_md
        for _anc, _html, bi, aud_om in omitted_insertions:
            events.append(
                {
                    "pillar": "v150_omitted_layout_table_recovery",
                    "box_idx": bi,
                    "accepted": ok_insert,
                    "reason": "ACCEPT_V150_OMITTED_LAYOUT_TABLE_RECOVERY" if ok_insert else "veto_omitted_lock_check",
                    "audit": aud_om,
                }
            )

    if detab_candidates:
        orig_formulas_detab = extract_display_formulas_verbatim(out_md)
        for bi, _bb_i, cand_p9c in detab_candidates:
            cur_tbls_now = extract_tables_verbatim(out_md)
            if cur_tbls_now and max(_token_f1(cand_p9c, et) for et in cur_tbls_now) >= 0.45:
                continue
            cand_md, dec = replace_detabulated_compact_grid_in_markdown(
                out_md,
                cand_p9c,
                min_row_recall=0.90,
                min_row_precision=0.85,
                min_overall_recall=0.95,
            )
            if dec.accepted:
                new_tbls_now = extract_tables_verbatim(cand_md)
                if (
                    extract_display_formulas_verbatim(cand_md) == orig_formulas_detab
                    and _existing_tables_preserved(cur_tbls_now, new_tbls_now, cand_p9c)
                ):
                    out_md = cand_md
                    events.append(
                        {
                            "pillar": "v150_bipartite_detabulated_grid_recovery",
                            "box_idx": bi,
                            "accepted": True,
                            "reason": dec.reason,
                        }
                    )
    return out_md


async def _run_multitable_bipartite_rescue(
    image: Image.Image,
    cur_md: str,
    tbl_spans: Sequence[Any],
    bipartite_boxes: Sequence[tuple[Any, tuple[int, int, int, int]]],
    *,
    seal_boxes: Sequence[tuple[int, int, int, int]],
    skip: set[int],
    v0_cache_by_box: dict[tuple[int, int, int, int], tuple[str, int]],
    preswap_replacements: dict[int, str],
    preswap_done_idxs: set[int],
    swap_triggered: bool,
    pair_strategy: str,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    crop_max_tokens: int,
    default_prompt: str,
    table_visual_scorer: TableVisualScorerFn,
    enable_visual_uncollapse: bool,
    enable_header_row_recovery: bool,
    enable_compact_grid_recovery: bool,
    compact_grid_min_conf: float,
    detab_attempted_boxes: set[tuple[int, int, int, int]],
    enable_broadsheet_highres_trigger: bool = True,
    require_low_rb_or_dom_trigger: bool = False,
    max_views: int = 0,
    enable_highres_ondemand_recovery: bool = False,
    max_input_pixels: int = 8_294_400,
    layout_blocks: Sequence[Any] | None = None,
    enable_seal_table_guard: bool = False,
    enable_financial_table_fastpath: bool = True,
    page_budget_remaining: int | None = None,
) -> tuple[str, int]:
    """Content-verified 1-to-1 bipartite pairing, swap fallback guard, and unmatched-table recovery."""
    if page_budget_remaining is not None and page_budget_remaining <= 0:
        return cur_md, 0
    calls = 0

    uncached_bis = [
        bi for bi, (_blk, bb) in enumerate(bipartite_boxes)
        if not ((cached := v0_cache_by_box.get(bb)) is not None and cached[0])
    ]
    allowed_probe_bis = set(
        uncached_bis[: max(0, int(page_budget_remaining))] if page_budget_remaining is not None else uncached_bis
    )

    async def _fetch_missing(bi: int, bb: tuple[int, int, int, int]) -> tuple[int, str, int, int, str | None]:
        cached = v0_cache_by_box.get(bb)
        if cached is not None and cached[0]:
            return bi, cached[0], 0, cached[1], None
        if bi not in allowed_probe_bis:
            return bi, "", 0, crop_max_tokens, None
        html_v0, c_v0, budget_v0, err_v0 = await _probe_table_box_v0_html(image, bb, vlm_fn, crop_max_tokens=crop_max_tokens)
        return bi, html_v0, c_v0, budget_v0, err_v0

    fetched = await asyncio.gather(*(_fetch_missing(bi, bb) for bi, (_blk, bb) in enumerate(bipartite_boxes)))
    box_htmls_raw: list[tuple[str, int] | None] = [None] * len(bipartite_boxes)
    box_htmls_p9c: list[str] = [""] * len(bipartite_boxes)
    probe_errors: dict[int, str] = {}
    for bi, raw_h, c_v0, budget_v0, err_v0 in fetched:
        calls += c_v0
        if err_v0:
            probe_errors[bi] = err_v0
        if raw_h:
            box_htmls_raw[bi] = (raw_h, budget_v0)
            box_htmls_p9c[bi] = normalize_table_html_p9c(raw_h)[0]

    sp_p9c_list = [normalize_table_html_p9c(sp.text)[0] for sp in tbl_spans]
    match = solve_bipartite_table_matching(box_htmls_p9c, sp_p9c_list, min_f1=0.40)

    # B1 guard: If swap_triggered on a same-count page (len(boxes) == len(spans)), verify an actual
    # reading-order swap or improved match count exists. If match.swap_count == 0 and bipartite does
    # not beat positional matching, the low-F1 span was simply a truncated/corrupted Stage-1 table in
    # its true positional slot — fall back to positional 1-to-1 rescue and NEVER insert a duplicate!
    positional_fallback = False
    if swap_triggered and len(bipartite_boxes) == len(tbl_spans):
        pos_matched = sum(1 for i in range(len(tbl_spans)) if _token_f1(box_htmls_p9c[i], sp_p9c_list[i]) >= 0.40)
        if match.swap_count == 0 and len(match.span_to_box) <= pos_matched:
            positional_fallback = True

    # Residual B1 guard: when not taking full positional fallback (partial swap on 3+ tables or
    # len(boxes) != len(spans)), pair remaining truncated Stage-1 spans to their residual layout boxes
    # so truncated spans are rescued in-place instead of skipped and risking omitted-table duplication.
    if not positional_fallback:
        match = pair_residual_truncated_spans(match, box_htmls_p9c, sp_p9c_list)

    events.append(
        {
            "pillar": "v150_multitable_bipartite_pairing",
            "trigger": "swap_detected" if swap_triggered else pair_strategy,
            "mode": "positional_fallback" if positional_fallback else "bipartite",
            "n_boxes": len(bipartite_boxes),
            "n_spans": len(tbl_spans),
            "matched": len(match.span_to_box),
            "swaps": match.swap_count,
            "unmatched_boxes": len(match.unmatched_box_idxs),
            **({"probe_errors": probe_errors} if probe_errors else {}),
        }
    )

    replacements: dict[int, str] = {}
    if positional_fallback:
        for tidx in range(len(tbl_spans)):
            if tidx in skip:
                continue
            if tidx in preswap_done_idxs:
                if tidx in preswap_replacements:
                    replacements[tidx] = preswap_replacements[tidx]
                continue
            if page_budget_remaining is not None and calls >= page_budget_remaining:
                break
            rep_html, c_inc, _, _ = await _rescue_single_table_pair(
                image, cur_md, tidx, tbl_spans[tidx], bipartite_boxes[tidx][1],
                seal_boxes=seal_boxes, n_layout_tbls=len(bipartite_boxes), n_span_tbls=len(tbl_spans),
                vlm_fn=vlm_fn, events=events, crop_max_tokens=crop_max_tokens, default_prompt=default_prompt,
                table_visual_scorer=table_visual_scorer, enable_visual_uncollapse=enable_visual_uncollapse,
                enable_header_row_recovery=enable_header_row_recovery, precomputed_v0=box_htmls_raw[tidx],
                detect_swap=False, enable_broadsheet_highres_trigger=enable_broadsheet_highres_trigger,
                require_low_rb_or_dom_trigger=require_low_rb_or_dom_trigger, max_views=max_views,
                enable_highres_ondemand_recovery=enable_highres_ondemand_recovery, max_input_pixels=max_input_pixels,
                layout_blocks=layout_blocks, enable_seal_table_guard=enable_seal_table_guard,
                enable_financial_table_fastpath=enable_financial_table_fastpath,
                call_budget_remaining=(max(0, page_budget_remaining - calls) if page_budget_remaining is not None else None),
            )
            calls += c_inc
            if rep_html is not None:
                replacements[tidx] = rep_html
    else:
        for tidx in sorted(match.span_to_box):
            if tidx in skip:
                continue
            if page_budget_remaining is not None and calls >= page_budget_remaining:
                break
            bi = match.span_to_box[tidx]
            if swap_triggered and tidx in preswap_done_idxs and bi == tidx:
                if tidx in preswap_replacements:
                    replacements[tidx] = preswap_replacements[tidx]
                continue
            rep_html, c_inc, _, _ = await _rescue_single_table_pair(
                image, cur_md, tidx, tbl_spans[tidx], bipartite_boxes[bi][1],
                seal_boxes=seal_boxes, n_layout_tbls=len(bipartite_boxes), n_span_tbls=len(tbl_spans),
                vlm_fn=vlm_fn, events=events, crop_max_tokens=crop_max_tokens, default_prompt=default_prompt,
                table_visual_scorer=table_visual_scorer, enable_visual_uncollapse=enable_visual_uncollapse,
                enable_header_row_recovery=enable_header_row_recovery, precomputed_v0=box_htmls_raw[bi],
                detect_swap=False, enable_broadsheet_highres_trigger=enable_broadsheet_highres_trigger,
                require_low_rb_or_dom_trigger=require_low_rb_or_dom_trigger, max_views=max_views,
                enable_highres_ondemand_recovery=enable_highres_ondemand_recovery, max_input_pixels=max_input_pixels,
                layout_blocks=layout_blocks, enable_seal_table_guard=enable_seal_table_guard,
                enable_financial_table_fastpath=enable_financial_table_fastpath,
                call_budget_remaining=(max(0, page_budget_remaining - calls) if page_budget_remaining is not None else None),
            )
            calls += c_inc
            if rep_html is not None:
                replacements[tidx] = rep_html

    out_md = cur_md
    if replacements:
        cand_md = apply_span_locked_refinement(out_md, table_replacements=replacements, strict_verify=True)
        ok_lock, _ = verify_v150_markdown_locks(out_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=True)
        if ok_lock:
            out_md = cand_md

    allow_omitted_recovery = (not positional_fallback) and (
        (len(tbl_spans) >= 2) or (len(bipartite_boxes) > len(tbl_spans))
    )
    if allow_omitted_recovery and match.unmatched_box_idxs:
        out_md = await _apply_unmatched_bipartite_recovery(
            image,
            out_md,
            bipartite_boxes,
            box_htmls_p9c,
            match,
            events=events,
            table_visual_scorer=table_visual_scorer,
            enable_compact_grid_recovery=enable_compact_grid_recovery,
            compact_grid_min_conf=compact_grid_min_conf,
            detab_attempted_boxes=detab_attempted_boxes,
        )
    return out_md, calls


async def run_v150_renderback_table_rescue(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    skip_table_idxs: set[int] | None = None,
    crop_max_tokens: int = 4096,
    default_prompt: str = "",
    table_visual_scorer: TableVisualScorerFn = score_table_candidates_batch,
    enable_visual_uncollapse: bool = True,
    enable_header_row_recovery: bool = True,
    enable_compact_grid_recovery: bool = True,
    compact_grid_min_conf: float = 0.60,
    enable_multitable_bipartite_pairing: bool = True,
    enable_broadsheet_highres_trigger: bool = True,
    require_low_rb_or_dom_trigger: bool = False,
    max_views: int = 0,
    enable_highres_ondemand_recovery: bool = False,
    max_input_pixels: int = 8_294_400,
    enable_seal_table_guard: bool = False,
    enable_financial_table_fastpath: bool = True,
    max_table_rescue_calls_per_page: int = 0,
) -> tuple[str, int]:
    """Stage 4B: Uncapped Render-Back Best-of-4 + Multi-Table Content Pairing + Giant Row-Chunk rescue."""
    if layout is None:
        return cur_md, 0
    calls = 0
    skip = set(skip_table_idxs or ())
    v0_cache_by_box: dict[tuple[int, int, int, int], tuple[str, int]] = {}
    detab_attempted_boxes: set[tuple[int, int, int, int]] = set()

    if enable_compact_grid_recovery:
        cur_md, grid_calls, grid_idxs = await run_v150_detabulated_compact_grid_recovery(
            image,
            cur_md,
            layout,
            vlm_fn,
            events,
            min_conf=compact_grid_min_conf,
            crop_max_tokens=crop_max_tokens,
            v0_probe_cache_out=v0_cache_by_box,
            detab_attempted_boxes_out=detab_attempted_boxes,
        )
        calls += grid_calls
        skip.update(grid_idxs)

    tbl_spans, _, _ = extract_locked_spans(cur_md)
    if not tbl_spans:
        return cur_md, calls

    sorted_pp, pair_strategy = resolve_table_layout_pairs(
        tbl_spans,
        layout,
        img_w=image.width,
        img_h=image.height,
        base_min_conf=0.45,
        compact_grid_min_conf=compact_grid_min_conf,
    )
    seal_boxes = _extract_seal_boxes(layout, img_w=image.width, img_h=image.height)
    layout_blocks = list(getattr(layout, "blocks", ()) or ())

    bipartite_boxes: list[tuple[Any, tuple[int, int, int, int]]] = []
    use_bipartite = False
    if len(sorted_pp) != len(tbl_spans):
        if enable_multitable_bipartite_pairing:
            bipartite_boxes = collect_bipartite_candidate_table_blocks(
                layout,
                img_w=image.width,
                img_h=image.height,
                min_conf=compact_grid_min_conf,
                fallback_min_conf=0.45,
                max_boxes=24,
            )
            use_bipartite = bool(bipartite_boxes)
        if not use_bipartite:
            return cur_md, calls
    elif pair_strategy != "exact_base":
        events.append(
            {
                "pillar": "v150_table_layout_pairing",
                "strategy": pair_strategy,
                "matched_tables": len(sorted_pp),
                "resolved": True,
            }
        )

    replacements: dict[int, str] = {}
    preswap_done_idxs: set[int] = set()
    swap_triggered = False

    page_budget: int | None = int(max_table_rescue_calls_per_page) if int(max_table_rescue_calls_per_page) > 0 else None
    if not use_bipartite:
        detect_swap_flag = enable_multitable_bipartite_pairing and (len(tbl_spans) >= 2)
        for tidx, (sp, (_blk, bb)) in enumerate(zip(tbl_spans, sorted_pp, strict=True)):
            if tidx in skip:
                continue
            if page_budget is not None and calls >= page_budget:
                events.append(
                    {
                        "pillar": "v321_page_rescue_budget_cap",
                        "table_idx": tidx,
                        "calls_used": calls,
                        "budget": page_budget,
                    }
                )
                break
            rep_html, c_inc, swapped, std_v0 = await _rescue_single_table_pair(
                image,
                cur_md,
                tidx,
                sp,
                bb,
                seal_boxes=seal_boxes,
                n_layout_tbls=len(sorted_pp),
                n_span_tbls=len(tbl_spans),
                vlm_fn=vlm_fn,
                events=events,
                crop_max_tokens=crop_max_tokens,
                default_prompt=default_prompt,
                table_visual_scorer=table_visual_scorer,
                enable_visual_uncollapse=enable_visual_uncollapse,
                enable_header_row_recovery=enable_header_row_recovery,
                precomputed_v0=v0_cache_by_box.get(bb),
                detect_swap=detect_swap_flag,
                enable_broadsheet_highres_trigger=enable_broadsheet_highres_trigger,
                require_low_rb_or_dom_trigger=require_low_rb_or_dom_trigger,
                max_views=max_views,
                enable_highres_ondemand_recovery=enable_highres_ondemand_recovery,
                max_input_pixels=max_input_pixels,
                layout_blocks=layout_blocks,
                enable_seal_table_guard=enable_seal_table_guard,
                enable_financial_table_fastpath=enable_financial_table_fastpath,
                call_budget_remaining=(max(0, page_budget - calls) if page_budget is not None else None),
            )
            calls += c_inc
            if std_v0 is not None:
                v0_cache_by_box[bb] = std_v0
            if swapped:
                swap_triggered = True
                bipartite_boxes = sorted_pp
                use_bipartite = True
                break
            preswap_done_idxs.add(tidx)
            if rep_html is not None:
                replacements[tidx] = rep_html

    if use_bipartite and bipartite_boxes:
        out_md, bip_calls = await _run_multitable_bipartite_rescue(
            image,
            cur_md,
            tbl_spans,
            bipartite_boxes,
            seal_boxes=seal_boxes,
            skip=skip,
            v0_cache_by_box=v0_cache_by_box,
            preswap_replacements=replacements,
            preswap_done_idxs=preswap_done_idxs,
            swap_triggered=swap_triggered,
            pair_strategy=pair_strategy,
            vlm_fn=vlm_fn,
            events=events,
            crop_max_tokens=crop_max_tokens,
            default_prompt=default_prompt,
            table_visual_scorer=table_visual_scorer,
            enable_visual_uncollapse=enable_visual_uncollapse,
            enable_header_row_recovery=enable_header_row_recovery,
            enable_compact_grid_recovery=enable_compact_grid_recovery,
            compact_grid_min_conf=compact_grid_min_conf,
            detab_attempted_boxes=detab_attempted_boxes,
            enable_broadsheet_highres_trigger=enable_broadsheet_highres_trigger,
            require_low_rb_or_dom_trigger=require_low_rb_or_dom_trigger,
            max_views=max_views,
            enable_highres_ondemand_recovery=enable_highres_ondemand_recovery,
            max_input_pixels=max_input_pixels,
            layout_blocks=layout_blocks,
            enable_seal_table_guard=enable_seal_table_guard,
            enable_financial_table_fastpath=enable_financial_table_fastpath,
            page_budget_remaining=(max(0, page_budget - calls) if page_budget is not None else None),
        )
        return out_md, calls + bip_calls

    if not replacements:
        return cur_md, calls
    cand_md = apply_span_locked_refinement(cur_md, table_replacements=replacements, strict_verify=True)
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=True)
    return (cand_md if ok_lock else cur_md), calls


# ---------------------------------------------------------------------------
# Stage 4C: pdflatex Compile Repair + Render-Back Display Formula Visual Rescue
# ---------------------------------------------------------------------------


@dataclass
class FormulaRenderBackMetrics:
    compile_pass: bool
    tex_rc: int
    nonblank: bool
    rb_valid: bool = False
    crop_w: int = 0
    crop_h: int = 0
    crop_ar: float = 0.0
    tex_ar: float = 0.0
    aspect_log_err: float = 9.9
    dens_log_err: float = 9.9
    rb_cos: float = 0.0
    rb_dice: float = 0.0
    proj_corr: float = 0.0
    rb_score: float = -1.0
    errors: list[str] = field(default_factory=list)


def is_pdflatex_formula_renderer_available() -> bool:
    """Return True iff ``pdflatex`` and at least one PDF rasterizer (``pdftoppm``/``magick``/``pypdfium2``) exist."""
    if shutil.which("pdflatex") is None:
        return False
    return (shutil.which("pdftoppm") is not None) or (shutil.which("magick") is not None) or (pdfium is not None)


def extract_clean_latex_from_vlm(raw_text: str) -> str:
    s = _THINK_TAG_RE.sub("", str(raw_text or "")).strip()
    if "<think>" in s.lower():
        return ""
    s = re.sub(r"^```(?:latex|tex|math)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s).strip()
    m_dd = re.search(r"\$\$(.*?)\$\$", s, re.DOTALL)
    if m_dd:
        return m_dd.group(1).strip()
    m_br = re.search(r"\\\[(.*?)\\\]", s, re.DOTALL)
    if m_br:
        return m_br.group(1).strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        return s[1:-1].strip()
    return s


def extract_math_tokens(latex: str) -> list[str]:
    return [
        m.group(0)
        for m in _VIS_TOK_RE.finditer(latex)
        if not m.group(0).startswith((r"\begin{", r"\end{")) and m.group(0) not in _IGNORED_LAYOUT_TOKS
    ]


def math_token_f1(latex_a: str, latex_b: str) -> float:
    ta, tb = extract_math_tokens(latex_a), extract_math_tokens(latex_b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    overlap = sum((collections.Counter(ta) & collections.Counter(tb)).values())
    return (2.0 * overlap) / float(len(ta) + len(tb))


def math_token_recall(v1_latex: str, cand_latex: str) -> float:
    ta, tb = extract_math_tokens(v1_latex), extract_math_tokens(cand_latex)
    if not ta:
        return 1.0
    if not tb:
        return 0.0
    return sum((collections.Counter(ta) & collections.Counter(tb)).values()) / float(len(ta))


def _extract_prose_words_in_latex(latex: str) -> set[str]:
    words: set[str] = set()
    for m in _PROSE_WRAPPER_RE.finditer(latex):
        for chunk in re.split(r"~|\\[,;:! ]|\\quad|\\qquad|\s{2,}", m.group(1)):
            collapsed = re.sub(r"\b([A-Za-z])\s+(?=[A-Za-z]\b)", r"\1", chunk.strip())
            collapsed = re.sub(r"\b([A-Za-z])\s+(?=[A-Za-z]\b)", r"\1", collapsed)
            for w in re.findall(r"[A-Za-z]{2,}", collapsed.lower()):
                if w not in _MATH_STOPWORDS:
                    words.add(w)
    for w in re.findall(r"\b[A-Za-z]{3,}\b", re.sub(r"\\[A-Za-z]+", " ", latex).lower()):
        if w not in _MATH_STOPWORDS:
            words.add(w)
    return words


_EQNUM_LEAD_RE = re.compile(
    r"^\s*(?:\\left)?\(\s*([0-9A-Za-z][0-9A-Za-z.\- ]{0,11})\s*(?:\\right)?\)\s*(?:\\(?:q?quad|hspace\*?\{[^{}]*\}|,|;)\s*)+"
)
_EQNUM_TRAIL_RE = re.compile(
    r"(?:\\(?:q?quad|hspace\*?\{[^{}]*\})\s*)+(?:\\left)?\(\s*([0-9A-Za-z][0-9A-Za-z.\- ]{0,11})\s*(?:\\right)?\)\s*$"
)
_EQNUM_TAG_RE = re.compile(r"\\tag\s*\{\s*([0-9A-Za-z.\- ]{1,12})\s*\}")


def _has_external_prose_pull(v1_latex: str, cand_latex: str, ctx_before: str, ctx_after: str) -> bool:
    v1_compact = re.sub(r"\s+", "", v1_latex)
    adj_before = ctx_before[-80:] if ctx_before else ""
    adj_after = ctx_after[:80] if ctx_after else ""
    for pat in (_EQNUM_LEAD_RE, _EQNUM_TRAIL_RE, _EQNUM_TAG_RE):
        m_eq = pat.search(cand_latex)
        if not m_eq:
            continue
        compact_tag = re.sub(r"\s+", "", m_eq.group(1))
        if not re.search(r"\d", compact_tag):
            continue
        if f"({compact_tag})" in v1_compact or f"\\tag{{{compact_tag}}}" in v1_compact:
            continue
        adj_pat = (
            r"(?<![0-9A-Za-z])\(\s*"
            + r"\s*".join(re.escape(ch) for ch in compact_tag)
            + r"\s*\)(?![0-9A-Za-z])"
        )
        if re.search(adj_pat, adj_before) or re.search(adj_pat, adj_after):
            return True
    added = _extract_prose_words_in_latex(cand_latex) - _extract_prose_words_in_latex(v1_latex)
    v1_cjk = set(_CJK_RE.findall(v1_latex))
    cand_cjk_new = [c for c in _CJK_RE.findall(cand_latex) if c not in v1_cjk]
    if len(cand_cjk_new) >= 4:
        ctx_cjk = set(_CJK_RE.findall(ctx_before + ctx_after))
        if sum(1 for c in cand_cjk_new if c in ctx_cjk) >= 3:
            return True
    if not added:
        return False
    if len(added) >= 3:
        return True
    ctx_words = set(re.findall(r"[A-Za-z]{2,}", (ctx_before + " " + ctx_after).lower()))
    return len(added & ctx_words) >= 2


def find_tight_math_quad_spans(tex: str) -> list[tuple[int, int, str]]:
    if r"\quad" not in tex or (r"\hline" in tex and r"\begin{array}" in tex):
        return []
    prose_ends = {m.end() for m in re.finditer(r"\\(?:text|mathrm|textbf|operatorname|mbox)\s*\{[^{}]*\}", tex)}
    sub_ranges: list[tuple[int, int]] = []
    for m in re.finditer(r"_\s*\{", tex):
        i, depth = m.end(), 1
        while i < len(tex) and depth > 0:
            depth += 1 if tex[i] == "{" else (-1 if tex[i] == "}" else 0)
            i += 1
        if depth == 0:
            sub_ranges.append((m.end(), i - 1))

    spans: list[tuple[int, int, str]] = []
    for m in re.finditer(r"\\quad(?![A-Za-z])", tex):
        st, ed = m.start(), m.end()
        if st == 0 or tex[st - 1].isspace():
            continue
        left, right = tex[:st], tex[ed:].lstrip()
        if not left or not right or len(left) in prose_ends:
            continue
        if any(left.endswith(tok) for tok in (",", ";", ":", "=", "<", ">", "\\\\", "&", "+", "-", "(", "[", "{", "|", "\\quad")):
            continue
        if re.search(r"\\end\{[a-zA-Z*]+\}(?:\^\{?[^{}\s]+\}?)?$", left) or re.search(r"(?<![\\A-Za-z])[A-Za-z]{2,}$", left):
            continue
        if re.match(r"^(?:\\(?:text|mathrm|textbf|mbox|begin|end|quad|qquad|le|ge|leq|geq|neq|approx|sim|to|rightarrow|implies|iff|forall|exists|in)\b|[,;:=<>+\\&)\]}])", right):
            continue
        if re.fullmatch(r"[A-Za-z]{1,4}\.?", right) or re.match(r"^[A-Za-z]{2,}\s+", right):
            continue
        if any(a <= st < b for a, b in sub_ranges):
            spans.append((st, ed, "sub"))
            continue
        clause_end = re.search(r"(?:\\\\|&|,|;|\.\s|\|)", right)
        clause = right[: clause_end.start()] if clause_end else right
        if re.search(r"(?:=|<|>|\\le|\\ge|\\leq|\\geq|\\neq|\\approx|\\in\b)", clause) or re.match(r"^[A-Za-z]{3,}(?![_\^(\[])", right):
            continue
        if re.search(r"(?:(?<![A-Za-z])[A-Za-z]|[\)\]\}])$", left) and re.match(
            r"^(?:[0-9]+|[A-Za-z](?:_\{?[^{}\s]{1,12}\}?|\^[^{}\s]{1,6}|\([^()]{1,16}\)|\[[^\[\]]{1,24}\]|(?![A-Za-z]{2}))|\\frac\b|\\left\(|\\sqrt\b)",
            right,
        ):
            spans.append((st, ed, "arith"))
    return spans


_FRAC_WRAPPED_BORDERED_ARRAY_RE = re.compile(
    r"\\frac\s*\{\s*\\left\|\s*\\begin\{array\}\s*\{([lcr\s]+)\}(.*?)\\end\{array\}\s*\\right\|\s*\}\s*\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}",
    re.S,
)


def unwrap_frac_wrapped_bordered_array(latex: str) -> str:
    """Deterministically rewrite a bordered 2-row array misread as ``\\frac{\\left|\\begin{array}...\\right|}{label}``.

    Produces the canonical bordered array ``\\begin{array}{c|...} & row0 \\\\ \\hline label & row1 \\end{array}``
    as a candidate that is ONLY accepted when confirmed by ``pdflatex`` Render-Back ink alignment.
    """
    if not latex or r"\frac" not in latex or r"\begin{array}" not in latex:
        return latex

    def _repl(m: re.Match[str]) -> str:
        spec = re.sub(r"\s+", "", m.group(1))
        body = m.group(2).strip()
        denom = m.group(3).strip()
        if len(spec) < 2 or not denom or len(denom) > 32 or r"\begin{" in denom or r"\\" in denom:
            return m.group(0)
        rows = [r.strip() for r in body.split(r"\\") if r.strip()]
        if len(rows) != 2:
            return m.group(0)
        return rf"\begin{{array}}{{c|{spec}}} & {rows[0]} \\ \hline {denom} & {rows[1]} \end{{array}}"

    return _FRAC_WRAPPED_BORDERED_ARRAY_RE.sub(_repl, latex)


_SCOPED_LR_DELIM_PATTERN = (
    r"(?:\\(?:langle|rangle|lfloor|rfloor|lceil|rceil|lbrace|rbrace|lbrack|rbrack|"
    r"lvert|rvert|lVert|rVert|vert|Vert|backslash|uparrow|downarrow|updownarrow|"
    r"Uparrow|Downarrow|Updownarrow|\{|\}|\|)|[.\(\)\[\]|/<>])"
)
_SCOPED_LR_TOKEN_RE = re.compile(
    rf"(?P<begin>\\begin\s*\{{(?:array|tabular|subarray)\}}"
    rf"(?:\s*\[[^\]\n]{{0,16}}\])?(?:\s*\{{[^{{}}\n]{{0,48}}\}})?|"
    rf"\\begin\s*\{{[A-Za-z*]+\}})|"
    rf"(?P<end>\\end\s*\{{[A-Za-z*]+\}})|"
    rf"(?P<rowbreak>\\\\(?:\s*\*)?(?:\s*\[[^\]\n]{{0,24}}\])?)|"
    rf"(?P<esc_amp>\\&)|"
    rf"(?P<amp>&)|"
    rf"(?P<left>\\left(?![A-Za-z])\s*(?P<ldelim>{_SCOPED_LR_DELIM_PATTERN}))|"
    rf"(?P<right>\\right(?![A-Za-z])\s*(?P<rdelim>{_SCOPED_LR_DELIM_PATTERN}))",
    re.S,
)
_LR_DELIM_DOWNGRADE_RE = re.compile(
    rf"\\(?:left|right)(?![A-Za-z])\s*(?P<delim>{_SCOPED_LR_DELIM_PATTERN})"
)


def balance_scoped_left_right_delimiters(latex: str) -> str:
    """Balance ``\\left``/``\\right`` pairs respecting LaTeX environment & alignment-cell scopes.

    In LaTeX math mode, ``\\left`` and ``\\right`` cannot cross ``&``, ``\\\\``, or
    ``\\begin{...}``/``\\end{...}`` boundaries. This pure-CPU stack pass:
    - Closes any dangling ``\\left`` inside an alignment cell right before ``&``, ``\\\\``,
      or ``\\end{...}`` with ``\\right.``.
    - Drops unmatched invisible ``\\right.`` tokens (e.g. trailing ``\\end{aligned} \\right. \\right.``)
      and pairs unmatched visible ``\\right<delim>`` tokens with ``\\left.`` at the start of the
      same scope/cell.
    - Returns ``latex`` verbatim whenever every scope and cell is already balanced.
    """
    if not latex or (r"\left" not in latex and r"\right" not in latex):
        return latex

    out: list[str] = []
    # Each stack frame is [open_left_depth, cell_start_out_idx]
    stack: list[list[int]] = [[0, 0]]
    cursor = 0
    changed = False

    def _append_close_dots(count: int, trailing_space: bool) -> None:
        dots = " ".join(r"\right." for _ in range(count))
        lead = "" if (not out or out[-1].endswith((" ", "\t", "\n"))) else " "
        trail = " " if trailing_space else ""
        out.append(f"{lead}{dots}{trail}")

    for m in _SCOPED_LR_TOKEN_RE.finditer(latex):
        start, end = m.span()
        if start > cursor:
            out.append(latex[cursor:start])
        tok = m.group(0)
        kind = m.lastgroup

        if kind == "begin":
            out.append(tok)
            stack.append([0, len(out)])
        elif kind == "end":
            cur = stack[-1]
            if cur[0] > 0:
                _append_close_dots(cur[0], trailing_space=True)
                cur[0] = 0
                changed = True
            out.append(tok)
            if len(stack) > 1:
                stack.pop()
        elif kind in ("rowbreak", "amp"):
            if len(stack) > 1:
                cur = stack[-1]
                if cur[0] > 0:
                    _append_close_dots(cur[0], trailing_space=True)
                    cur[0] = 0
                    changed = True
                out.append(tok)
                cur[1] = len(out)
            else:
                out.append(tok)
        elif kind == "left":
            stack[-1][0] += 1
            out.append(tok)
        elif kind == "right":
            cur = stack[-1]
            rdelim = (m.group("rdelim") or "").strip()
            if cur[0] > 0:
                cur[0] -= 1
                out.append(tok)
            else:
                changed = True
                if rdelim == ".":
                    # Drop stray invisible \right. (also trim one preceding space if present)
                    if out and out[-1].endswith(" "):
                        out[-1] = out[-1][:-1]
                else:
                    # Pair unmatched visible \right<delim> with \left. at start of current cell/scope
                    insert_idx = cur[1]
                    if insert_idx < len(out) and out[insert_idx].startswith((" ", "\t", "\n")):
                        out.insert(insert_idx, r" \left.")
                    else:
                        out.insert(insert_idx, r"\left. ")
                    out.append(tok)
        else:
            out.append(tok)
        cursor = end

    if cursor < len(latex):
        out.append(latex[cursor:])

    while stack:
        cur = stack.pop()
        if cur[0] > 0:
            _append_close_dots(cur[0], trailing_space=False)
            changed = True

    return "".join(out) if changed else latex


def downgrade_mismatched_left_right_delimiters(latex: str) -> str:
    """Last-resort compile-failure fallback converting extensible ``\\left``/``\\right`` to static delimiters.

    Strips invisible ``\\left.``/``\\right.`` tokens and turns ``\\left[``/``\\right)`` into ``[``/``)``
    while keeping 100% of visible math symbols intact. Only intended for formulas that still fail
    ``pdflatex`` compilation after scoped balancing and multi-view rescue.
    """
    if not latex or (r"\left" not in latex and r"\right" not in latex):
        return latex

    def _repl(m: re.Match[str]) -> str:
        delim = (m.group("delim") or "").strip()
        return "" if delim == "." else delim

    out = _LR_DELIM_DOWNGRADE_RE.sub(_repl, latex)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def detect_general_tex_anomalies(latex: str) -> list[str]:
    """Detect 100% general math-grammar & structural LaTeX anomalies."""
    flags: list[str] = []
    cleaned = re.sub(r"\\[\(\)\[\]\{\}\|]", " ", latex)
    p_diff, b_diff = abs(cleaned.count("(") - cleaned.count(")")), abs(cleaned.count("[") - cleaned.count("]"))
    if p_diff >= 2:
        flags.append("severe_unbalanced_paren")
    elif p_diff == 1:
        flags.append("unbalanced_paren")
    if b_diff >= 2:
        flags.append("severe_unbalanced_bracket")
    elif b_diff == 1:
        flags.append("unbalanced_bracket")
    if (r"\left" in latex or r"\right" in latex) and balance_scoped_left_right_delimiters(latex) != latex:
        flags.append("unbalanced_scoped_left_right")
    if re.search(r"\d+\.\d+\.\d+", latex):
        flags.append("double_decimal")
    if re.search(r"\\frac\s*\{[^{}]*\\begin\{(?:array|matrix|bmatrix|pmatrix|vmatrix)", latex):
        flags.append("frac_wraps_array")
    if re.search(r"\\int\b", latex) and "]" in cleaned and "[" not in cleaned:
        flags.append("int_unmatched_bracket")
    for _m_pb in re.finditer(r"\\left\|([A-Za-z0-9_{}]+)\\right\|", latex):
        if f"[{_m_pb.group(1)}]" in latex:
            flags.append("mixed_pipe_bracket")
            break
    if find_tight_math_quad_spans(latex):
        flags.append("suspicious_quad_ops")
    return flags


def extract_tight_formula_ink_mask(gray: Any, *, is_scan: bool) -> Any | None:
    if np is None or gray.size == 0:
        return None
    if is_scan:
        bg, fg = float(np.percentile(gray, 90)), float(np.percentile(gray, 0.5))
        if bg - fg < 15.0:
            return None
        ink = gray < (bg - 0.30 * (bg - fg))
    else:
        ink = gray < 245
    ys, xs = np.nonzero(ink)
    if len(ys) < 12:
        return None
    return ink[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].astype(np.float32)


def score_formula_ink_alignment(crop_ink: Any, tex_ink: Any) -> dict[str, float]:
    assert np is not None
    ch, cw = crop_ink.shape
    th, tw = tex_ink.shape
    crop_ar, tex_ar = cw / max(1.0, float(ch)), tw / max(1.0, float(th))
    aspect_log_err = abs(math.log(max(0.05, tex_ar) / max(0.05, crop_ar)))
    target_h, target_w = 48, min(320, max(48, int(round(48 * math.sqrt(crop_ar * tex_ar)))))

    def _canvas(mask_f: Any) -> Any:
        im = Image.fromarray((mask_f * 255.0).astype(np.uint8), mode="L").resize((target_w, target_h), Image.Resampling.BILINEAR)
        return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32) / 255.0

    c_arr, t_arr = _canvas(crop_ink), _canvas(tex_ink)
    rb_cos = float(np.sum(c_arr * t_arr) / max(1e-6, float(np.linalg.norm(c_arr) * np.linalg.norm(t_arr))))
    cb, tb = c_arr > 0.12, t_arr > 0.12
    rb_dice = float(2.0 * np.sum(cb & tb) / max(1.0, float(np.sum(cb) + np.sum(tb))))

    def _corr(a: Any, b: Any) -> float:
        a0, b0 = a - float(a.mean()), b - float(b.mean())
        d = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        return float(np.sum(a0 * b0) / d) if d > 1e-6 else 0.0

    proj_corr = 0.5 * (max(0.0, _corr(c_arr.mean(axis=1), t_arr.mean(axis=1))) + max(0.0, _corr(c_arr.mean(axis=0), t_arr.mean(axis=0))))
    dens_log_err = abs(math.log(max(0.1, min(10.0, float(tex_ink.mean() / max(1e-4, float(crop_ink.mean())))))))
    rb_score = 0.40 * rb_cos + 0.30 * rb_dice + 0.30 * proj_corr - 0.35 * min(1.0, aspect_log_err)
    return {
        "crop_ar": round(crop_ar, 3),
        "tex_ar": round(tex_ar, 3),
        "aspect_log_err": round(aspect_log_err, 4),
        "dens_log_err": round(dens_log_err, 4),
        "rb_cos": round(rb_cos, 4),
        "rb_dice": round(rb_dice, 4),
        "proj_corr": round(proj_corr, 4),
        "rb_score": round(rb_score, 4),
    }


def _wrap_chinese_in_text(latex_text: str) -> str:
    latex_text = re.sub(r"\\text\s*\{", r"\\text{", latex_text)

    def _repl(m: re.Match[str]) -> str:
        zh = m.group(0)
        if re.search(r"\\text\s*\{$", latex_text[: m.start()]) and re.match(r"\s*\}", latex_text[m.end() :]):
            return zh
        return f"\\text{{{zh}}}"

    return _CJK_RUN_RE.sub(_repl, latex_text)


_PDFLATEX_THREAD_SEM = threading.Semaphore(min(12, max(4, (os.cpu_count() or 4) // 4)))


def render_latex_to_ink_local(latex: str, *, timeout_sec: int = 12) -> tuple[bool, int, Any | None, list[str]]:
    """Compile display LaTeX via local ``pdflatex`` + rasterizer (graceful no-op if unavailable)."""
    inner = (latex or "").strip()
    if not inner:
        return False, 1, None, ["empty_formula"]
    pdflatex_bin = shutil.which("pdflatex")
    if not pdflatex_bin or np is None:
        return False, -1, None, ["pdflatex_unavailable"]

    pdftoppm_bin, magick_bin = shutil.which("pdftoppm"), shutil.which("magick")
    with _PDFLATEX_THREAD_SEM, tempfile.TemporaryDirectory(prefix="luma_v150_tex_") as wd:
        body = _ALIGN_ENV_RE.sub(r"\\begin{aligned}\2\\end{aligned}", inner.replace("\n", " "))
        if _CJK_RE.search(body):
            tpl, body = _FORMULA_TEX_TEMPLATE_ZH, _wrap_chinese_in_text(body.replace("，", ", ").replace("：", ": ").replace("；", "; "))
        else:
            tpl = _FORMULA_TEX_TEMPLATE
        tex_p, pdf_p = os.path.join(wd, "f.tex"), os.path.join(wd, "f.pdf")
        Path(tex_p).write_text(tpl % body, encoding="utf-8")
        try:
            proc = subprocess.run([pdflatex_bin, "-interaction=nonstopmode", f"-output-directory={wd}", tex_p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_sec)
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            return False, -999, None, ["timeout"]
        if not (os.path.exists(pdf_p) and os.path.getsize(pdf_p) > 0):
            return False, rc, None, ["compile_failed"]

        tex_ink: Any | None = None
        if pdftoppm_bin:
            pref = os.path.join(wd, "p")
            p2 = subprocess.run([pdftoppm_bin, "-png", "-r", "150", "-f", "1", "-l", "1", pdf_p, pref], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_sec)
            if p2.returncode == 0 and os.path.exists(pref + "-1.png"):
                with Image.open(pref + "-1.png") as rim:
                    tex_ink = extract_tight_formula_ink_mask(np.asarray(rim.convert("L"), dtype=np.uint8), is_scan=False)
        elif magick_bin:
            png_p = os.path.join(wd, "f.png")
            p2 = subprocess.run([magick_bin, "-density", "150", f"{pdf_p}[0]", png_p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_sec)
            if p2.returncode == 0 and os.path.exists(png_p):
                with Image.open(png_p) as rim:
                    tex_ink = extract_tight_formula_ink_mask(np.asarray(rim.convert("L"), dtype=np.uint8), is_scan=False)
        elif pdfium is not None:
            with PDFIUM_RENDER_LOCK:
                doc = pdfium.PdfDocument(pdf_p)
                try:
                    page = doc[0]
                    try:
                        bmp = page.render(scale=150.0 / 72.0)
                        try:
                            tex_ink = extract_tight_formula_ink_mask(
                                np.asarray(bmp.to_pil().convert("L"), dtype=np.uint8), is_scan=False
                            )
                        finally:
                            bmp.close()
                    finally:
                        page.close()
                finally:
                    doc.close()
        return (tex_ink is not None), rc, tex_ink, ([] if tex_ink is not None else ["render_blank"])


def _heal_formula_candidate(latex: str) -> str:
    out = heal_vlm_latex_syntax_minimal(latex)
    out = balance_scoped_left_right_delimiters(out)
    return re.sub(r"(?<!\\)%", r"\\%", out)


def classify_formula_physical_triggers(
    *,
    rb: FormulaRenderBackMetrics,
    anoms: Sequence[str],
    rb_low_thresh: float = 0.34,
    aspect_err_thresh: float = 0.52,
    tiny_crop_h: int = 52,
    tiny_crop_rb_ceil: float = 0.82,
    ultra_wide_ar: float = 20.0,
) -> tuple[list[str], float]:
    tags: list[str] = []
    prio = 0.0
    if not rb.compile_pass:
        tags.append("T4_pdflatex_fail")
        prio += 5.0
    hard = {
        "frac_wraps_array",
        "double_decimal",
        "int_unmatched_bracket",
        "mixed_pipe_bracket",
        "suspicious_quad_ops",
        "severe_unbalanced_paren",
        "severe_unbalanced_bracket",
        "unbalanced_scoped_left_right",
    }
    matched = sorted(set(anoms) & hard)
    if matched:
        tags.extend(f"T3_{a}" for a in matched)
        prio += 3.5 + 0.5 * len(matched)
    if ("unbalanced_paren" in anoms or "unbalanced_bracket" in anoms) and rb.rb_valid and rb.rb_score < 0.55:
        tags.append("T3_unbalanced_delim_low_rb")
        prio += 2.5
    if rb.compile_pass and rb.rb_valid and rb.crop_w > 0 and rb.crop_h > 0:
        if rb.rb_score < rb_low_thresh:
            tags.append("T1a_rb_visual_low")
            prio += 2.0 + max(0.0, rb_low_thresh - rb.rb_score) * 4.0
        if rb.aspect_log_err > aspect_err_thresh:
            tags.append("T1b_aspect_distorted")
            prio += 1.5 + min(1.5, rb.aspect_log_err - aspect_err_thresh)
        if rb.crop_ar >= ultra_wide_ar and rb.rb_score < 0.55:
            tags.append("T1c_ultra_wide_low_rb")
            prio += 1.8
        if rb.crop_h <= tiny_crop_h and rb.rb_score < tiny_crop_rb_ceil:
            tags.append("T2_tiny_crop_low_res")
            prio += 1.2 + (tiny_crop_h - rb.crop_h) / 52.0
    return tags, round(prio, 4)


def build_adaptive_formula_three_views(
    img: Image.Image,
    bbox: Sequence[int | float],
    *,
    white_border: int = 24,
    max_pixels: int = 3_500_000,
) -> list[tuple[Image.Image, float, str]]:
    """Build 3 height-proportional adaptive-padding formula views (eliminating neighbor-line bleed)."""
    w, h = img.size
    bw, bh = max(1.0, float(bbox[2] - bbox[0])), max(1.0, float(bbox[3] - bbox[1]))
    specs = [
        (0, 2.5, 0.0, STRICT_FORMULA_PROMPT, False),
        (1, 3.0, 0.0, DETAIL_FORMULA_PROMPT, bh <= 64.0),
        (2, 2.2, 0.0, STRICT_FORMULA_PROMPT, False),
    ]
    tiny_scale_floor = min(4.8, 160.0 / max(bh, 16.0)) if bh <= 52.0 else 0.0
    views: list[tuple[Image.Image, float, str]] = []
    for vidx, scale, temp, prompt, sharpen in specs:
        eff_scale = max(scale, tiny_scale_floor) if tiny_scale_floor > 0.0 else scale
        if vidx == 0:
            py, px = compute_adaptive_formula_pad(bh, min_pad=2, max_pad=10, ratio=0.12), min(20, max(8, int(round(0.18 * bh))))
        elif vidx == 1:
            py, px = compute_adaptive_formula_pad(bh, min_pad=3, max_pad=14, ratio=0.16), min(24, max(10, int(round(0.22 * bh))))
        else:
            py, px = compute_adaptive_formula_pad(bh, min_pad=2, max_pad=8, ratio=0.10), min(18, max(8, int(round(0.15 * bh))))
        px = min(px, max(8, int(round(0.08 * bw))))
        x0, y0 = max(0, int(round(bbox[0])) - px), max(0, int(round(bbox[1])) - py)
        x1, y1 = min(w, int(round(bbox[2])) + px), min(h, int(round(bbox[3])) + py)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            x0, y0, x1, y1 = 0, 0, w, h
        crop = img.crop((x0, y0, x1, y1)).convert("RGB")
        if np is not None:
            gray = np.asarray(crop.convert("L"), dtype=np.uint8)
            dyn = float(np.percentile(gray, 95) - np.percentile(gray, 0.5))
            if 12.0 < dyn < 110.0:
                crop = ImageOps.autocontrast(crop, cutoff=1)
        up = _resize_capped(crop, eff_scale, max_pixels=max_pixels)
        crop.close()
        if sharpen:
            up = up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=3))
        if white_border > 0:
            up_b = ImageOps.expand(up, border=white_border, fill=(255, 255, 255))
            up.close()
            up = up_b
        views.append((up, temp, prompt))
    return views


def select_and_evaluate_formula_bestofn(
    *,
    v1_latex: str,
    rb_v1: FormulaRenderBackMetrics,
    candidates: Sequence[tuple[str, str, FormulaRenderBackMetrics]],
    ctx_before: str = "",
    ctx_after: str = "",
    min_rb_gain: float = 0.035,
) -> tuple[bool, str, str, dict[str, Any]]:
    """Select best Render-Back formula candidate across N views under full G4A..G4D locks."""
    valid = [
        (src, lat.strip(), rbm)
        for src, lat, rbm in candidates
        if lat.strip()
        and rbm.compile_pass
        and rbm.nonblank
        and ("$$" not in lat)
        and ("<think>" not in lat.lower())
        and (len(lat) <= 12_000)
        and (not re.search(r"(.{10,60})\1{4,}", lat))
    ]
    if not valid:
        return False, "reject_G1_no_valid_pdflatex_cand", v1_latex, {}
    valid.sort(key=lambda t: (t[2].rb_score, -t[2].aspect_log_err), reverse=True)

    v1_anoms = detect_general_tex_anomalies(v1_latex)
    v1_toks = extract_math_tokens(v1_latex)
    v1_len, v1_minus = max(1, len(v1_toks)), v1_toks.count("-")
    v1_cjk = collections.Counter(_CJK_RE.findall(v1_latex))
    last_rej: tuple[str, dict[str, Any]] = ("reject_G3_insufficient_rb_gain", {})

    for idx, (src, cand, rb_cand) in enumerate(valid):
        cand_anoms = detect_general_tex_anomalies(cand)
        resolved = set(v1_anoms) - set(cand_anoms)
        if "suspicious_quad_ops" in resolved and not check_suspicious_quad_ops_resolved(v1_latex, cand):
            resolved.discard("suspicious_quad_ops")
        new_anoms = set(cand_anoms) - set(v1_anoms)
        v1_f1, v1_rec = math_token_f1(v1_latex, cand), math_token_recall(v1_latex, cand)
        cand_toks = extract_math_tokens(cand)
        len_ratio = len(cand_toks) / float(v1_len)
        rb_delta, ar_delta = rb_cand.rb_score - rb_v1.rb_score, rb_cand.aspect_log_err - rb_v1.aspect_log_err
        cand_cjk = collections.Counter(_CJK_RE.findall(cand))
        cjk_rec = (sum((v1_cjk & cand_cjk).values()) / float(sum(v1_cjk.values()))) if v1_cjk else 1.0
        peer_f1s = [math_token_f1(cand, ol) for j, (_os, ol, _orb) in enumerate(valid) if j != idx]
        best_peer_f1 = max(peer_f1s) if peer_f1s else 0.0
        audit = {"source": src, "v1_f1": round(v1_f1, 4), "best_peer_f1": round(best_peer_f1, 4), "rb_delta": round(rb_delta, 4), "ar_delta": round(ar_delta, 4)}

        if new_anoms:
            last_rej = (f"reject_G1_new_tex_anomaly:{','.join(sorted(new_anoms))}", audit)
            continue
        if rb_v1.compile_pass and (not resolved) and v1_f1 >= 0.995:
            last_rej = ("reject_G1_trivial_churn", audit)
            continue
        if _has_external_prose_pull(v1_latex, cand, ctx_before, ctx_after):
            last_rej = ("reject_G4_external_prose_pull", audit)
            continue
        if rb_v1.compile_pass:
            # Reject crop-injected bold/roman heading text (e.g. `\mathbf{E i g e n v a l u e t e s t}`)
            # not present in Stage-1 formula.
            _v1_compact = re.sub(r"\s+", "", v1_latex).lower()
            _heading_bleed = False
            for _bm in re.finditer(r"\\(?:mathbf|mathrm|textbf|text)\s*\{([^{}]{8,80})\}", cand):
                _letters = re.sub(r"[^A-Za-z]+", "", _bm.group(1)).lower()
                if len(_letters) >= 8 and _letters not in _v1_compact:
                    _heading_bleed = True
                    break
            if _heading_bleed:
                last_rej = ("reject_G4_heading_prose_bleed", audit)
                continue
        if rb_v1.compile_pass and ("frac_wraps_array" not in resolved):
            if v1_rec < 0.80 or v1_f1 < 0.55:
                last_rej = ("reject_G4_mispair_or_truncation", audit)
                continue
            if len_ratio < 0.85:
                last_rej = ("reject_G4_token_shrinkage", audit)
                continue
            if cjk_rec < 1.0:
                last_rej = ("reject_G4_cjk_loss", audit)
                continue
            if (not resolved) and cand_toks.count("-") < v1_minus:
                last_rej = ("reject_G4_minus_sign_loss", audit)
                continue
            if not resolved:
                if (
                    (r"\operatorname*" in cand and r"\operatorname*" not in v1_latex)
                    or (cand.count(r"\;") >= v1_latex.count(r"\;") + 2)
                    or ("=" in v1_latex and r"\equiv" not in v1_latex and r"\equiv" in cand and "=" not in cand)
                    or (
                        r"\mathbf" in v1_latex
                        and bool(re.search(r"\{\s*\\bf\b", cand))
                        and not bool(re.search(r"\{\s*\\bf\b", v1_latex))
                    )
                ):
                    last_rej = ("reject_G4_crop_spacing_or_op_drift", audit)
                    continue
                if rb_v1.rb_score >= 0.35 and len_ratio < 0.95:
                    v1_nums = collections.Counter(re.findall(r"\d+", v1_latex))
                    cand_nums = collections.Counter(re.findall(r"\d+", cand))
                    if sum(cand_nums.values()) < sum(v1_nums.values()) and any(
                        cand_nums[k] < cnt for k, cnt in v1_nums.items()
                    ):
                        last_rej = ("reject_G4_number_truncation", audit)
                        continue

        if not rb_v1.compile_pass:
            if best_peer_f1 >= 0.85:
                return True, "ACCEPT_V149_PDFLATEX_RESCUE", cand, audit
            last_rej = ("reject_compile_rescue_disagree", audit)
            continue
        if resolved:
            if (
                "frac_wraps_array" in resolved
                and rb_cand.compile_pass
                and rb_cand.rb_score >= 0.50
                and rb_delta >= 0.25
                and ar_delta <= -0.15
            ):
                return True, f"ACCEPT_V149_ANOMALY_FIX:{','.join(sorted(resolved))}", cand, audit
            rb_floor = -0.035 if ("mixed_pipe_bracket" in resolved and best_peer_f1 >= 0.96) else -0.015
            if best_peer_f1 >= 0.90 and rb_delta >= rb_floor and ar_delta <= 0.15:
                return True, f"ACCEPT_V149_ANOMALY_FIX:{','.join(sorted(resolved))}", cand, audit
            last_rej = ("reject_anomaly_path_unconfirmed", audit)
            continue
        if (rb_v1.aspect_log_err < 0.45) and not (0.85 <= len_ratio <= 1.65):
            last_rej = ("reject_G3_extreme_len_drift", audit)
            continue
        strong = (best_peer_f1 >= 0.88) and (rb_delta >= 0.15) and (ar_delta <= -0.08)
        std = (best_peer_f1 >= 0.92) and (rb_delta >= min_rb_gain) and (ar_delta <= 0.08)
        if strong or std:
            return True, ("ACCEPT_V149_STRONG_RB_BESTOFN" if strong else "ACCEPT_V149_RENDER_BACK_BESTOFN"), cand, audit
        last_rej = ("reject_G2_or_G3_unconfirmed", audit)

    return False, last_rej[0], v1_latex, last_rej[1]


def _score_formula_against_crop_sync(
    crop_gray: Any,
    latex: str,
    *,
    allow_heal: bool,
    renderer: FormulaRendererFn,
) -> tuple[str, FormulaRenderBackMetrics]:
    used = latex
    cp, rc, tex_ink, errs = renderer(used)
    if ((not cp) or rc != 0) and allow_heal:
        hl = _heal_formula_candidate(latex)
        if hl and hl != latex:
            cp2, rc2, ink2, err2 = renderer(hl)
            if cp2 and rc2 == 0:
                used, cp, rc, tex_ink, errs = hl, cp2, rc2, ink2, err2
    ch, cw = crop_gray.shape[:2]
    crop_ink = extract_tight_formula_ink_mask(crop_gray, is_scan=True)
    if crop_ink is not None and tex_ink is not None:
        sc = score_formula_ink_alignment(crop_ink, tex_ink)
        return used, FormulaRenderBackMetrics(
            compile_pass=cp,
            tex_rc=rc,
            nonblank=True,
            rb_valid=True,
            crop_w=cw,
            crop_h=ch,
            crop_ar=sc["crop_ar"],
            tex_ar=sc["tex_ar"],
            aspect_log_err=sc["aspect_log_err"],
            dens_log_err=sc["dens_log_err"],
            rb_cos=sc["rb_cos"],
            rb_dice=sc["rb_dice"],
            proj_corr=sc["proj_corr"],
            rb_score=sc["rb_score"],
            errors=errs,
        )
    return used, FormulaRenderBackMetrics(
        compile_pass=cp,
        tex_rc=rc,
        nonblank=(tex_ink is not None),
        rb_valid=False,
        crop_w=cw,
        crop_h=ch,
        crop_ar=round(cw / max(1.0, float(ch)), 3),
        errors=errs,
    )


_STAGE4C_SIBLING_MIN_TOKENS = 4


def check_stage4c_sibling_formula_guard(
    v1_latex: str,
    cand_latex: str,
    sibling_formulas: Sequence[str],
    *,
    is_1to1: bool,
) -> tuple[bool, str]:
    """Guard Stage-4C formula replacements against sibling-equation overwrites & merged-box duplication.

    Brings Stage-4C to parity with Stage-3B ``formula_mbr_consensus.py`` sibling-collision protection:
      1. Non-1to1 sibling-collision veto: refuse replacing ``eq[i]`` with a crop candidate that
         matches a distinct sibling formula ``eq[j]`` at least as closely as ``eq[i]`` itself.
      2. Merged-sibling box veto: refuse candidates that expand ``eq[i]`` by ``>= 1.50x`` while
         absorbing ``>= 65%`` of a sibling formula's math tokens.
    """
    if not sibling_formulas:
        return True, "ok"
    v1_s = (v1_latex or "").strip()
    cand_s = (cand_latex or "").strip()
    if not v1_s or not cand_s:
        return True, "ok"
    def _norm_eq_lhs(tex: str) -> str:
        if "=" not in tex:
            return ""
        lhs = tex.split("=", 1)[0]
        lhs = re.sub(r"\\[,;:! ]|[\s{}]+", "", lhs).strip()
        return lhs if len(lhs) >= 2 else ""

    lhs_v1 = _norm_eq_lhs(v1_s)
    lhs_cand = _norm_eq_lhs(cand_s)
    self_f1 = math_token_f1(v1_s, cand_s)
    len_ratio = len(cand_s) / float(max(1, len(v1_s)))
    v1_cnt = collections.Counter(extract_math_tokens(v1_s))
    cand_cnt = collections.Counter(extract_math_tokens(cand_s))
    added_cnt = cand_cnt - v1_cnt
    for sib in sibling_formulas:
        sib_s = (sib or "").strip()
        sib_toks = extract_math_tokens(sib_s)
        if not sib_s or len(sib_toks) < _STAGE4C_SIBLING_MIN_TOKENS:
            continue
        v1_sib_f1 = math_token_f1(v1_s, sib_s)
        if (not is_1to1) and v1_sib_f1 < 0.92:
            cand_sib_f1 = math_token_f1(cand_s, sib_s)
            if cand_sib_f1 >= self_f1 - 0.02:
                # X2 (v3.1.19): Defining-LHS identity exemption. When cand explicitly preserves
                # v1's exact LHS symbol (e.g. m_{r^2} = ...) while the sibling defines a different
                # symbol (e.g. m_e = ...), and cand is structurally distinct from the sibling
                # (cand_sib_f1 < 0.96, self_f1 >= 0.65), it is a genuine RHS repair, not a copy.
                lhs_sib = _norm_eq_lhs(sib_s)
                if (
                    lhs_v1
                    and lhs_v1 == lhs_cand
                    and lhs_sib
                    and lhs_sib != lhs_cand
                    and self_f1 >= 0.65
                    and cand_sib_f1 < 0.96
                ):
                    continue
                return (
                    False,
                    f"reject_G4_sibling_formula_collision(sib_f1={cand_sib_f1:.3f},self_f1={self_f1:.3f})",
                )
        if len_ratio >= 1.50 and added_cnt:
            sib_cnt = collections.Counter(sib_toks)
            added_sib_rec = sum((added_cnt & sib_cnt).values()) / float(max(1, sum(sib_cnt.values())))
            if added_sib_rec >= 0.65:
                return (
                    False,
                    f"reject_G4_merged_sibling_formula(len_ratio={len_ratio:.2f},added_sib_rec={added_sib_rec:.3f})",
                )
    return True, "ok"


async def run_v150_formula_visual_rescue(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    default_prompt: str = "",
    formula_renderer: FormulaRendererFn | None = None,
    max_per_page: int = 6,
) -> tuple[str, int]:
    """Stage 4C: ``pdflatex`` compile repair + Render-Back adaptive-pad Best-of-3 formula rescue (no-op if unavailable)."""
    _, fm_spans, _ = extract_locked_spans(cur_md)
    if not fm_spans or layout is None or np is None:
        return cur_md, 0
    pp_fms = layout.blocks_by_category("display_formula", min_conf=0.45)
    if not pp_fms:
        return cur_md, 0

    renderer = formula_renderer or render_latex_to_ink_local
    if formula_renderer is None and not is_pdflatex_formula_renderer_available():
        events.append({"pillar": "v150_formula_visual_rescue", "applied": False, "reason": "pdflatex_unavailable"})
        return cur_md, 0

    sorted_pp = _sorted_layout_blocks(pp_fms, img_w=image.width, img_h=image.height)
    calls = 0

    # Stage 4C-0: Unify horizontally fragmented single-line display formula
    # Fires strictly when PP-DocLayoutV4 detects 1 wide high-conf display_formula box (ar >= 5.0),
    # and all >=3 display formula spans on the page form one contiguous prose-free run of short
    # non-equation fragments (len <= 40, no '=', '\\begin{', or '\\\\').
    if (
        default_prompt
        and len(sorted_pp) == 1
        and len(fm_spans) >= 3
        and float(sorted_pp[0][0].confidence) >= 0.80
    ):
        bb0 = sorted_pp[0][1]
        bw0, bh0 = max(1, bb0[2] - bb0[0]), max(1, bb0[3] - bb0[1])
        all_consec = all(
            cur_md[fm_spans[i].end : fm_spans[i + 1].start].strip() == ""
            for i in range(len(fm_spans) - 1)
        )
        inners = [sp.text[2:-2].strip() for sp in fm_spans]
        all_short_frag = all(
            (0 < len(x) <= 40) and ("=" not in x) and (r"\begin{" not in x) and (r"\\" not in x)
            for x in inners
        )
        if (bw0 / float(bh0)) >= 5.0 and all_consec and all_short_frag:
            px, py = max(10, int(0.18 * bh0)), max(4, int(0.16 * bh0))
            crop_u = image.crop(
                (max(0, bb0[0] - px), max(0, bb0[1] - py), min(image.width, bb0[2] + px), min(image.height, bb0[3] + py))
            )
            union_in = " ".join(inners)
            v1_digs = collections.Counter(re.findall(r"\d+", union_in))
            unify_attempts = (
                (2.5, default_prompt),
                (1.5, STRICT_FORMULA_PROMPT),
            )
            try:
                for u_scale, u_prompt in unify_attempts:
                    up_u = ImageOps.expand(
                        _resize_capped(crop_u, u_scale, max_pixels=3_500_000), border=24, fill=(255, 255, 255)
                    )
                    try:
                        raw_u = await invoke_vlm_view(vlm_fn, up_u, u_prompt, 1024, temperature=0.0)
                        calls += 1
                    except Exception:
                        raw_u = ""
                    finally:
                        up_u.close()
                    cand_u = extract_clean_latex_from_vlm(raw_u)
                    if not (cand_u and "$$" not in cand_u and not detect_general_tex_anomalies(cand_u)):
                        continue
                    cand_digs = collections.Counter(re.findall(r"\d+", cand_u))
                    rec_u = math_token_recall(union_in, cand_u)
                    cp_u, _rc_u, ink_u, _errs_u = await asyncio.to_thread(renderer, cand_u)
                    if cp_u and ink_u is not None and rec_u >= 0.98 and cand_digs == v1_digs:
                        unified_span = f"$$ {cand_u.strip()} $$"
                        cand_md_u = cur_md[: fm_spans[0].start] + unified_span + cur_md[fm_spans[-1].end :]
                        ok_tbl, _ = verify_v150_markdown_locks(
                            cur_md, cand_md_u, lock_tables=True, lock_formulas=False, lock_prose=False
                        )
                        if ok_tbl:
                            events.append(
                                {
                                    "pillar": "v150_formula_fragment_unify",
                                    "fragments": len(fm_spans),
                                    "accepted": True,
                                    "reason": "ACCEPT_V150_WIDE_SINGLEBOX_FRAGMENT_UNIFY",
                                }
                            )
                            return cand_md_u, calls
            finally:
                crop_u.close()

    is_1to1 = len(sorted_pp) == len(fm_spans)
    stage_a_repl: dict[int, str] = {}
    flagged: list[tuple[float, int, Any, tuple[int, int, int, int], FormulaRenderBackMetrics, list[str]]] = []

    def _wrap_formula_span(sp_text: str, new_inner: str) -> str:
        open_d = "$$" if sp_text.startswith("$$") else r"\["
        close_d = "$$" if sp_text.endswith("$$") else r"\]"
        lead = "\n" if sp_text.startswith(f"{open_d}\n") else " "
        trail = "\n" if sp_text.endswith(f"\n{close_d}") else " "
        return f"{open_d}{lead}{new_inner.strip()}{trail}{close_d}"

    def _score_rendered_against_crop(
        crop_gray: Any,
        cp: bool,
        rc: int,
        tex_ink: Any | None,
        errs: list[str],
    ) -> FormulaRenderBackMetrics:
        ch, cw = crop_gray.shape[:2]
        crop_ink = extract_tight_formula_ink_mask(crop_gray, is_scan=True)
        if crop_ink is not None and tex_ink is not None:
            sc = score_formula_ink_alignment(crop_ink, tex_ink)
            return FormulaRenderBackMetrics(
                compile_pass=cp,
                tex_rc=rc,
                nonblank=True,
                rb_valid=True,
                crop_w=cw,
                crop_h=ch,
                crop_ar=sc["crop_ar"],
                tex_ar=sc["tex_ar"],
                aspect_log_err=sc["aspect_log_err"],
                dens_log_err=sc["dens_log_err"],
                rb_cos=sc["rb_cos"],
                rb_dice=sc["rb_dice"],
                proj_corr=sc["proj_corr"],
                rb_score=sc["rb_score"],
                errors=errs,
            )
        return FormulaRenderBackMetrics(
            compile_pass=cp,
            tex_rc=rc,
            nonblank=(tex_ink is not None),
            rb_valid=False,
            crop_w=cw,
            crop_h=ch,
            crop_ar=round(cw / max(1.0, float(ch)), 3),
            errors=errs,
        )

    def _probe_formula_sync(
        fi: int,
        sp: Any,
        cand_bbs: list[tuple[int, int, int, int]],
        anoms: list[str],
    ) -> tuple[str, Any]:
        inner = sp.text[2:-2].strip()
        cp, rc, tex_ink, errs = renderer(inner)
        best_bb = cand_bbs[0]
        best_rb: FormulaRenderBackMetrics | None = None
        for bb in cand_bbs:
            crop_g = np.asarray(
                image.crop((max(0, bb[0] - 4), max(0, bb[1] - 4), min(image.width, bb[2] + 4), min(image.height, bb[3] + 4))).convert("L"),
                dtype=np.uint8,
            )
            rbm = _score_rendered_against_crop(crop_g, cp, rc, tex_ink, errs)
            if best_rb is None or rbm.rb_score > best_rb.rb_score:
                best_bb, best_rb = bb, rbm
        assert best_rb is not None

        if (not best_rb.compile_pass) or best_rb.tex_rc != 0:
            healed = _heal_formula_candidate(inner)
            if healed and healed != inner:
                crop_g = np.asarray(
                    image.crop((max(0, best_bb[0] - 4), max(0, best_bb[1] - 4), min(image.width, best_bb[2] + 4), min(image.height, best_bb[3] + 4))).convert("L"),
                    dtype=np.uint8,
                )
                _, rbm_h = _score_formula_against_crop_sync(crop_g, healed, allow_heal=False, renderer=renderer)
                new_anoms = set(detect_general_tex_anomalies(healed)) - set(anoms)
                if rbm_h.compile_pass and rbm_h.tex_rc == 0 and rbm_h.nonblank and not new_anoms:
                    return "stage_a", (fi, _wrap_formula_span(sp.text, healed))

        has_hard_struct_anom = "frac_wraps_array" in anoms
        if (not is_1to1) and (not has_hard_struct_anom) and best_rb.compile_pass and best_rb.tex_rc == 0 and best_rb.rb_score < 0.05:
            return "skip", None
        tags, prio = classify_formula_physical_triggers(rb=best_rb, anoms=anoms)
        if tags:
            return "flagged", (prio, fi, sp, best_bb, best_rb, tags)
        return "skip", None

    probe_tasks: list[Awaitable[tuple[str, Any]]] = []
    for fi, sp in enumerate(fm_spans):
        inner = sp.text[2:-2].strip()
        anoms = detect_general_tex_anomalies(inner)
        if is_1to1:
            cand_bbs = [sorted_pp[fi][1]]
        elif "frac_wraps_array" in anoms and abs(len(sorted_pp) - len(fm_spans)) <= 2:
            # W4 (v3.1.18): Corrupted \frac{\begin{array}...} distorts tex_ar heavily, so pair to
            # the reading-order nearest layout box rather than matching a distant tall matrix box.
            near_j = int(round(fi * float(len(sorted_pp) - 1) / float(max(1, len(fm_spans) - 1))))
            near_j = max(0, min(len(sorted_pp) - 1, near_j))
            cand_bbs = [sorted_pp[near_j][1]]
        elif anoms:
            rel = fi / max(1.0, float(len(fm_spans)))
            ordered_pp = sorted(
                enumerate(sorted_pp),
                key=lambda item: abs((item[0] / max(1.0, float(len(sorted_pp)))) - rel),
            )
            cand_bbs = [
                bb for j, (_, bb) in ordered_pp if abs((j / max(1.0, float(len(sorted_pp)))) - rel) <= 0.45
            ] or [bb for _, (_, bb) in ordered_pp]
        else:
            continue
        probe_tasks.append(asyncio.to_thread(_probe_formula_sync, fi, sp, cand_bbs, anoms))

    if probe_tasks:
        for kind, payload in await asyncio.gather(*probe_tasks):
            if kind == "stage_a":
                fi_a, wrapped = payload
                stage_a_repl[fi_a] = wrapped
                events.append(
                    {
                        "pillar": "v150_formula_visual_rescue",
                        "eq_idx": fi_a,
                        "triggers": ["T4_pdflatex_fail"],
                        "accepted": True,
                        "reason": "ACCEPT_V147_PDFLATEX_COMPILE_REPAIR",
                    }
                )
            elif kind == "flagged":
                flagged.append(payload)

    replacements: dict[int, str] = dict(stage_a_repl)
    if flagged:
        flagged.sort(key=lambda x: (-x[0], x[1]))
        if max_per_page > 0:
            flagged = flagged[:max_per_page]

        scored_by_fi: dict[int, list[tuple[str, str, FormulaRenderBackMetrics]]] = {}
        shifted_fis: set[int] = set()
        aligned_count = 0

        async def _rescue_one_formula(
            fi: int,
            sp: Any,
            bb: tuple[int, int, int, int],
        ) -> tuple[int, list[tuple[str, str, FormulaRenderBackMetrics]], int, bool, bool]:
            inner = sp.text[2:-2].strip()
            views = build_adaptive_formula_three_views(image, bb)
            crop_g = np.asarray(
                image.crop((max(0, bb[0] - 4), max(0, bb[1] - 4), min(image.width, bb[2] + 4), min(image.height, bb[3] + 4))).convert("L"),
                dtype=np.uint8,
            )
            cands: list[tuple[str, str, FormulaRenderBackMetrics]] = []
            local_calls = 0

            async def _run_fm_view(vidx: int, vim: Image.Image, temp: float, prompt: str) -> tuple[tuple[str, str, FormulaRenderBackMetrics] | None, int]:
                try:
                    raw = await invoke_vlm_view(vlm_fn, vim, prompt, 2048, temperature=temp)
                except Exception:
                    return None, 0
                draft = extract_clean_latex_from_vlm(raw)
                if not draft:
                    return None, 1
                used, rbm = await asyncio.to_thread(_score_formula_against_crop_sync, crop_g, draft, allow_heal=True, renderer=renderer)
                return (f"vlm_v{vidx}_t{temp:.2f}", used, rbm), 1

            try:
                early_exit = False
                if views:
                    vim0, temp0, prompt0 = views[0]
                    c0, inc0 = await _run_fm_view(0, vim0, temp0, prompt0)
                    local_calls += inc0
                    if c0 is not None:
                        cands.append(c0)
                        if math_token_f1(inner, c0[1]) >= 0.995 and not detect_general_tex_anomalies(inner):
                            early_exit = True
                if (not early_exit) and len(views) > 1:
                    rest = await asyncio.gather(
                        *(_run_fm_view(vidx, vim, temp, prompt) for vidx, (vim, temp, prompt) in enumerate(views[1:], start=1))
                    )
                    for cand_item, inc_i in rest:
                        local_calls += inc_i
                        if cand_item is not None:
                            cands.append(cand_item)
            finally:
                for vim, _, _ in views:
                    vim.close()
            rec0 = math_token_recall(inner, cands[0][1]) if cands else 1.0
            f10 = math_token_f1(inner, cands[0][1]) if cands else 1.0
            shifted = bool(is_1to1 and cands and rec0 < 0.40 and f10 < 0.35)
            aligned = bool(is_1to1 and cands and (rec0 >= 0.70 or f10 >= 0.55))
            # Synthesize Render-Back verified bordered-array unwrap candidates whenever frac_wraps_array occurs
            synth_sources = [("det_v1_unwrap", inner)] + [(f"det_{src}_unwrap", lat) for src, lat, _ in cands]
            seen_synth: set[str] = set()
            for s_tag, s_tex in synth_sources:
                unwrapped = unwrap_frac_wrapped_bordered_array(s_tex)
                if unwrapped != s_tex and unwrapped not in seen_synth:
                    seen_synth.add(unwrapped)
                    u_used, u_rbm = await asyncio.to_thread(
                        _score_formula_against_crop_sync, crop_g, unwrapped, allow_heal=True, renderer=renderer
                    )
                    cands.append((s_tag, u_used, u_rbm))
            return fi, cands, local_calls, shifted, aligned

        rescue_results = await asyncio.gather(
            *(_rescue_one_formula(fi, sp, bb) for _prio, fi, sp, bb, _rb_v1, _tags in flagged)
        )
        for fi, cands, local_calls, shifted, aligned in rescue_results:
            calls += local_calls
            scored_by_fi[fi] = cands
            if shifted:
                shifted_fis.add(fi)
            if aligned:
                aligned_count += 1

        page_shifted = bool(is_1to1 and shifted_fis)
        if page_shifted:
            events.append({"pillar": "v150_formula_visual_rescue", "accepted": False, "reason": "reject_G4_page_pairing_shifted"})
        else:
            for _prio, fi, sp, _bb, rb_v1, tags in flagged:
                cands = scored_by_fi.get(fi, [])
                if not cands:
                    continue
                inner = sp.text[2:-2].strip()
                ok, why, win_lat, _aud = select_and_evaluate_formula_bestofn(
                    v1_latex=inner,
                    rb_v1=rb_v1,
                    candidates=cands,
                    ctx_before=cur_md[max(0, sp.start - 250) : sp.start],
                    ctx_after=cur_md[sp.end : min(len(cur_md), sp.end + 250)],
                )
                if ok and (not is_1to1) and len(extract_math_tokens(inner)) >= 4:
                    non_1to1_f1 = math_token_f1(inner, win_lat)
                    if non_1to1_f1 < 0.50:
                        ok = False
                        why = f"reject_G4_non_1to1_low_token_sim({non_1to1_f1:.3f})"
                if ok:
                    sib_fms = [fm_spans[j].text[2:-2].strip() for j in range(len(fm_spans)) if j != fi]
                    sib_ok, sib_why = check_stage4c_sibling_formula_guard(
                        inner, win_lat, sib_fms, is_1to1=is_1to1
                    )
                    if not sib_ok:
                        ok = False
                        why = sib_why
                events.append({"pillar": "v150_formula_visual_rescue", "eq_idx": fi, "triggers": tags, "accepted": ok, "reason": why})
                if ok:
                    replacements[fi] = _wrap_formula_span(sp.text, win_lat)

        # Last-resort 0-VLM compile-failure delimiter downgrade: if any flagged formula is still
        # uncompilable after multi-view rescue (rejected, empty candidates, or G4 page-shift reject),
        # try converting extensible \left/\right delimiters to static delimiters without relying on crop.
        for _prio, fi, sp, _bb, rb_v1, _tags in flagged:
            if fi in replacements or (rb_v1.compile_pass and rb_v1.tex_rc == 0):
                continue
            inner = sp.text[2:-2].strip()
            deg = downgrade_mismatched_left_right_delimiters(inner)
            inner_no_lr_dots = re.sub(r"\\(?:left|right)(?![A-Za-z])\s*\.", "", inner)
            if deg and deg != inner and math_token_recall(inner_no_lr_dots, deg) >= 0.99:
                cp_d, rc_d, ink_d, _errs_d = await asyncio.to_thread(renderer, deg)
                if cp_d and rc_d == 0 and ink_d is not None:
                    replacements[fi] = _wrap_formula_span(sp.text, deg)
                    events.append(
                        {
                            "pillar": "v150_formula_compile_delim_downgrade",
                            "eq_idx": fi,
                            "accepted": True,
                            "reason": "ACCEPT_V150_COMPILE_FAIL_DELIM_DOWNGRADE",
                        }
                    )

    if not replacements:
        return cur_md, calls
    cand_md = apply_span_locked_refinement(cur_md, formula_replacements=replacements, strict_verify=True)
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=True, lock_formulas=False, lock_prose=True)
    return (cand_md if ok_lock else cur_md), calls


# ---------------------------------------------------------------------------
# Opt-In Stage Hooks: P2-Strips v3 & Exp-2B v2 Visual-Diff Table Refiner
# ---------------------------------------------------------------------------


async def _decode_p2_strip_one(
    image: Image.Image,
    strip: SemanticStrip,
    layout_blocks: Sequence[Any],
    vlm_fn: VlmCallFn,
    prompt_doc: str,
) -> tuple[int, str, bool]:
    strip_im = await asyncio.to_thread(render_masked_strip_image, image, strip, layout_blocks)
    prompt = TABLE_CROP_PROMPT if strip.is_dedicated_table else prompt_doc
    max_toks = 8192 if strip.is_dedicated_table else 4096
    try:
        raw = await invoke_vlm_view(vlm_fn, strip_im, prompt, max_toks, temperature=0.0, top_p=1.0)
        return strip.strip_idx, raw, False
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "P2-Strips v3 strip_idx=%d decode failed (%s: %s); will fallback to Pass-1.",
            strip.strip_idx,
            type(exc).__name__,
            exc,
        )
        return strip.strip_idx, "", True
    finally:
        strip_im.close()


async def run_v150_broadsheet_strips_p2(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    enable: bool = False,
    default_prompt: str = "",
    min_chars: int = DEFAULT_P2_MIN_CHARS,
    min_body_blocks: int = DEFAULT_P2_MIN_BODY_BLOCKS,
    min_strips: int = DEFAULT_P2_MIN_STRIPS,
    apply_pathb: bool = False,
    enable_p7_zero_table_flatten: bool = True,
    enable_short_line_consolidation: bool = True,
) -> tuple[str, int]:
    """Opt-in P2-Strips v3 broadsheet divide-and-conquer hook (strictly default OFF)."""
    if not enable or not cur_md or layout is None:
        return cur_md, 0
    layout_blocks = getattr(layout, "blocks", None)
    if not layout_blocks:
        return cur_md, 0

    strips: list[SemanticStrip] = await asyncio.to_thread(
        build_broadsheet_strips, layout, image.width, image.height
    )
    triggered, trig_reason = should_trigger_broadsheet_strips(
        cur_md,
        layout_blocks,
        img_w=image.width,
        img_h=image.height,
        strips=strips,
        min_chars=min_chars,
        min_body_blocks=min_body_blocks,
        min_strips=min_strips,
    )
    if not triggered:
        return cur_md, 0

    prompt_doc = default_prompt or (
        "Extract all readable content from the image in natural human reading order and output "
        "the result as a single Markdown document."
    )
    results = await asyncio.gather(
        *(_decode_p2_strip_one(image, st, layout_blocks, vlm_fn, prompt_doc) for st in strips)
    )
    results.sort(key=lambda item: item[0])
    failed_strips = sum(1 for _, _, failed in results if failed)
    calls = len(results) - failed_strips

    final_md, accepted, stitch_reason, stitch_stats = await asyncio.to_thread(
        stitch_strip_markdowns,
        [txt for _, txt, _ in results],
        cur_md,
        layout_blocks=layout_blocks,
        failed_strips=failed_strips,
        apply_pathb=apply_pathb,
        enable_p7_zero_table_flatten=enable_p7_zero_table_flatten,
        enable_short_line_consolidation=enable_short_line_consolidation,
    )
    events.append(
        {
            "pillar": "p2_broadsheet_strips",
            "triggered": True,
            "accepted": accepted,
            "reason": stitch_reason,
            "trigger_reason": trig_reason,
            "n_strips": len(strips),
            "vlm_calls": calls,
            **stitch_stats,
        }
    )
    return final_md, calls


def _prepare_vdiff_table_job_sync(
    image: Image.Image,
    table_idx: int,
    table_html: str,
    box: tuple[int, int, int, int],
    *,
    trigger_mode: str,
) -> dict[str, Any] | None:
    crop = crop_table_safe(image, box)
    rb = score_table_visual_alignment(crop, table_html)
    if trigger_mode == "all":
        triggered, reasons = True, ["trigger_all"]
    else:
        triggered, reasons = detect_table_structural_defects(table_html, rb_metrics=rb)
    if not triggered:
        crop.close()
        return None
    canon_html = canonicalize_html_tables(table_html)
    composite = compose_vertical_visual_diff_image(crop, canon_html)
    return {
        "table_idx": table_idx,
        "orig_html": table_html,
        "crop": crop,
        "old_rb": rb,
        "reasons": reasons,
        "composite": composite,
        "prompt": VISUAL_DIFF_PROMPT_TEMPLATE.format(current_html=canon_html),
    }


def _collect_sorted_vdiff_table_boxes(layout: Any, img_w: int, img_h: int) -> list[tuple[int, int, int, int]]:
    blocks = getattr(layout, "blocks", None) or []
    tbl_blks = [b for b in blocks if getattr(b, "category", "") == "table" and float(getattr(b, "confidence", 0.0)) >= 0.40]
    tbl_blks.sort(key=lambda b: (int(getattr(b, "reading_order_rank", 0)), b.aabb(img_w, img_h)[1], b.aabb(img_w, img_h)[0]))
    return [b.aabb(img_w, img_h) for b in tbl_blks]


def _resolve_vdiff_endpoint_or_skip(
    *,
    visual_diff_url: str,
    visual_diff_model: str,
    primary_vllm_url: str,
    vdiff_vlm_fn: VlmCallFn | None,
    events: list[dict[str, Any]],
) -> tuple[str, str, bool]:
    effective_model = (visual_diff_model or "").strip()
    effective_url = (visual_diff_url or primary_vllm_url or "").strip()
    if vdiff_vlm_fn is None and not effective_model:
        _logger.warning(
            "Visual-diff table refiner enabled but UZHI_OCR_LUMA_VISUAL_DIFF_MODEL is unset; skipping cleanly."
        )
        events.append(
            {
                "pillar": "visual_diff_table_refiner",
                "accepted": False,
                "skipped": True,
                "reason": "missing_visual_diff_model",
            }
        )
        return effective_url, effective_model, False
    if vdiff_vlm_fn is None and not effective_url:
        _logger.warning("Visual-diff table refiner enabled but no vLLM URL is configured; skipping cleanly.")
        events.append(
            {
                "pillar": "visual_diff_table_refiner",
                "accepted": False,
                "skipped": True,
                "reason": "missing_visual_diff_url",
            }
        )
        return effective_url, effective_model, False
    return effective_url, effective_model, True


async def _refine_one_vdiff_job(
    job: dict[str, Any],
    *,
    effective_url: str,
    effective_model: str,
    api_key: str,
    timeout_sec: float,
    vdiff_vlm_fn: VlmCallFn | None,
    http_client: Any | None,
) -> tuple[int, str | None, str, list[str]]:
    try:
        if vdiff_vlm_fn is not None:
            raw_out = await invoke_vlm_view(
                vdiff_vlm_fn,
                job["composite"],
                job["prompt"],
                6144,
                temperature=0.0,
                top_p=1.0,
            )
        else:
            raw_out = await call_visual_diff_vllm_async(
                job["composite"],
                job["prompt"],
                vllm_url=effective_url,
                model=effective_model,
                api_key=api_key,
                timeout_sec=timeout_sec,
                http_client=http_client,
            )
        validated, reason = await asyncio.to_thread(
            validate_refined_table_html_with_reason,
            job["orig_html"],
            raw_out,
            orig_crop_img=job["crop"],
            old_rb=job["old_rb"],
        )
        return int(job["table_idx"]), validated, reason, list(job["reasons"])
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "Visual-diff table refiner failed on table_idx=%d (%s: %s); keeping Pass-1 HTML.",
            job["table_idx"],
            type(exc).__name__,
            exc,
        )
        return int(job["table_idx"]), None, f"error:{type(exc).__name__}", list(job["reasons"])
    finally:
        job["composite"].close()
        job["crop"].close()


def _commit_vdiff_replacements(
    cur_md: str,
    refined_results: Sequence[tuple[int, str | None, str, list[str]]],
    events: list[dict[str, Any]],
) -> str:
    replacements: dict[int, str] = {}
    for t_idx, cand_html, reason, triggers in refined_results:
        if cand_html is not None:
            replacements[t_idx] = cand_html
        events.append(
            {
                "pillar": "visual_diff_table_refiner",
                "table_idx": t_idx,
                "triggers": triggers,
                "accepted": cand_html is not None,
                "reason": reason,
            }
        )
    if not replacements:
        return cur_md
    cand_md = apply_span_locked_refinement(cur_md, table_replacements=replacements, strict_verify=True)
    ok_lock, _ = verify_v150_markdown_locks(cur_md, cand_md, lock_tables=False, lock_formulas=True, lock_prose=True)
    return cand_md if ok_lock else cur_md


async def run_v150_visual_diff_table_refiner(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    events: list[dict[str, Any]],
    *,
    enable: bool = False,
    visual_diff_url: str = "",
    visual_diff_model: str = "",
    primary_vllm_url: str = "",
    api_key: str = "EMPTY",
    trigger_mode: str = "strict_structural",
    timeout_sec: float = 120.0,
    vdiff_vlm_fn: VlmCallFn | None = None,
    http_client: Any | None = None,
) -> tuple[str, int]:
    """Opt-in Exp-2B v2 Visual Render-and-Diff Table Refiner hook (strictly default OFF)."""
    if not enable or not cur_md or layout is None:
        return cur_md, 0
    table_spans, _, _ = extract_locked_spans(cur_md)
    if not table_spans:
        return cur_md, 0

    effective_url, effective_model, ready = _resolve_vdiff_endpoint_or_skip(
        visual_diff_url=visual_diff_url,
        visual_diff_model=visual_diff_model,
        primary_vllm_url=primary_vllm_url,
        vdiff_vlm_fn=vdiff_vlm_fn,
        events=events,
    )
    if not ready:
        return cur_md, 0

    boxes = _collect_sorted_vdiff_table_boxes(layout, image.width, image.height)
    if len(boxes) != len(table_spans):
        events.append(
            {
                "pillar": "visual_diff_table_refiner",
                "accepted": False,
                "skipped": True,
                "reason": "table_box_count_mismatch",
                "n_boxes": len(boxes),
                "n_spans": len(table_spans),
            }
        )
        return cur_md, 0

    eff_mode = "all" if (trigger_mode or "").strip().lower() == "all" else "strict_structural"
    prep_tasks = [
        asyncio.to_thread(_prepare_vdiff_table_job_sync, image, t_idx, sp.text, box, trigger_mode=eff_mode)
        for t_idx, (sp, box) in enumerate(zip(table_spans, boxes, strict=True))
    ]
    jobs = [job for job in await asyncio.gather(*prep_tasks) if job is not None]
    if not jobs:
        return cur_md, 0

    refined_results = await asyncio.gather(
        *(
            _refine_one_vdiff_job(
                job,
                effective_url=effective_url,
                effective_model=effective_model,
                api_key=api_key,
                timeout_sec=timeout_sec,
                vdiff_vlm_fn=vdiff_vlm_fn,
                http_client=http_client,
            )
            for job in jobs
        )
    )
    return _commit_vdiff_replacements(cur_md, refined_results, events), len(jobs)


__all__ = [
    "DETAIL_FORMULA_PROMPT",
    "FormulaRenderBackMetrics",
    "INK_BLUR_VAR_THRESH",
    "STRICT_FORMULA_PROMPT",
    "TABLE_CROP_PROMPT",
    "TABLE_EXPLICIT_PROMPT",
    "balance_scoped_left_right_delimiters",
    "build_adaptive_formula_three_views",
    "build_p4_upright_four_views",
    "build_v148_four_views",
    "check_stage4b_bbox_bleed_and_col0_clip",
    "check_stage4c_sibling_formula_guard",
    "classify_formula_physical_triggers",
    "cluster_clean_table_views",
    "compute_ink_laplacian_blur_var",
    "compute_laplacian_blur_var",
    "compute_pairwise_teds_pair",
    "confirm_upright_rotation_zero_gt",
    "convert_pure_math_matrix_tables_to_array",
    "deinterleave_parallel_kv_prose_blocks",
    "detect_general_tex_anomalies",
    "detect_red_seal_in_crop",
    "downgrade_mismatched_left_right_delimiters",
    "evaluate_v148_table_candidate_gate",
    "evaluate_v149_giant_chunk_gate",
    "evaluate_v150_p4_candidate_gate",
    "extract_clean_latex_from_vlm",
    "extract_math_tokens",
    "extract_tight_formula_ink_mask",
    "is_pdflatex_formula_renderer_available",
    "math_token_f1",
    "math_token_recall",
    "plan_giant_row_chunks",
    "render_latex_to_ink_local",
    "run_v14plus_multiview_consensus",
    "run_v150_broadsheet_strips_p2",
    "run_v150_detabulated_compact_grid_recovery",
    "run_v150_formula_visual_rescue",
    "run_v150_p4_rot90_table_rescue",
    "run_v150_renderback_table_rescue",
    "run_v150_visual_diff_table_refiner",
    "score_formula_ink_alignment",
    "select_and_evaluate_formula_bestofn",
    "sharpen_blurry_crop",
    "should_force_dense_table_refinement",
    "split_stacked_tables_on_empty_separator",
    "stitch_row_chunked_tables",
    "suppress_red_seal_rgb",
    "uncollapse_parallel_kv_two_row_tables",
    "unwrap_frac_wrapped_bordered_array",
]
