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

from uzhi_ocr_luma.config import PDFIUM_RENDER_LOCK
from uzhi_ocr_luma.formula_mbr_consensus import (
    DEFAULT_FORMULA_MBR_CONFIG,
    apply_multiview_formula_mbr_to_markdown,
    extract_display_formulas,
)
from uzhi_ocr_luma.prose_rejoin_v2 import (
    extract_display_formulas_verbatim,
    extract_tables_verbatim,
)
from uzhi_ocr_luma.render_back_table_verifier import (
    CELLMATH_TABLE_PROMPT,
    score_table_candidates_batch,
    table_needs_cellmath_view,
)
from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
    NUM_TOKEN_RE,
    TABLE_RE,
    ZeroLoraTableRecord,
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

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]", re.IGNORECASE)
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


def _extract_tokens(text: str) -> collections.Counter[str]:
    clean = " ".join(re.sub(r"<[^>]+>", " ", text).split()).lower()
    return collections.Counter(_TOKEN_RE.findall(clean))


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
            crop_v3 = ImageOps.expand(_resize_capped(raw_c, 2.0, max_pixels=3_500_000), border=24, fill=(255, 255, 255))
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
    """Detect multi-column numeric tables with >=2 empty-padded single-cell section-divider rows."""
    if not table_html or re.search(r"rowspan\s*=", table_html, re.I):
        return False
    trs = re.findall(r"<tr\b[^>]*>(.*?)</tr>", table_html, flags=re.I | re.S)
    if len(trs) < 6:
        return False
    cell_re = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
    rows_cells = [cell_re.findall(tr) for tr in trs]
    widths = [len(cs) for cs in rows_cells]
    if not widths:
        return False
    modal_w = max(set(widths), key=widths.count)
    if modal_w < 3:
        return False
    num_rows = 0
    cand_rows = 0
    for cs in rows_cells:
        if len(cs) != modal_w or any("colspan" in a.lower() for _, a, _ in cs):
            continue
        texts = [re.sub(r"<[^>]+>", "", inner).strip() for _, _, inner in cs]
        nonempty = [i for i, t in enumerate(texts) if t]
        if len(nonempty) >= 2:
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
    return cand_rows >= min_cands and num_rows >= max(3, int(0.45 * len(trs)))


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
    table_visual_scorer: TableVisualScorerFn = score_table_candidates_batch,
) -> tuple[str, int]:
    """Run live Zero-LoRA Multi-Scale Table Consensus & 4-View Formula MBR under ProseLock."""
    tbl_spans, fm_spans, _ = extract_locked_spans(cur_md)
    pp_tbls = layout.blocks_by_category("table", min_conf=0.45) if layout is not None else []
    pp_fms = layout.blocks_by_category("display_formula", min_conf=0.45) if layout is not None else []

    flagged_tbl_idxs: list[int] = []
    tbl_boxes: dict[int, tuple[int, int, int, int]] = {}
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
            has_sec_div = _has_empty_padded_section_rows(sp.text) or _has_empty_padded_header_group(sp.text)
            vis_weak = False
            if paired_1to1:
                bb = sorted_pp_t[tidx][1]
                tbl_boxes[tidx] = bb
                if not damaged and not force_table_mbr and not dense_highres and not has_sec_div:
                    rb_c = image.crop((max(0, bb[0] - 4), max(0, bb[1] - 4), min(image.width, bb[2] + 4), min(image.height, bb[3] + 4)))
                    try:
                        vm = (await asyncio.to_thread(table_visual_scorer, rb_c, sp.text, [sp.text]))[0]
                    finally:
                        rb_c.close()
                    if vm.get("rb_available") and (
                        float(vm.get("v1_rb", 1.0)) < 0.56
                        or float(vm.get("v1_topo", 1.0)) < 0.50
                        or (dom.num_rows == 2 and float(vm.get("v1_topo", 1.0)) < 0.56)
                        or bool(vm.get("v1_col_collapse", False))
                    ):
                        vis_weak = True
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
            if not need_formula_mbr and len(pp_fms) == len(fm_spans) and pp_fms:
                for blk in pp_fms:
                    bb = blk.aabb(image.width, image.height)
                    if (bb[3] - bb[1]) <= 40:
                        need_formula_mbr = True
                        break

    if not flagged_tbl_idxs and not need_formula_mbr:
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
    if flagged_tbl_idxs:
        cur_md, c_tbl = await _run_v14plus_table_consensus_pass(
            image, cur_md, tbl_spans, flagged_tbl_idxs, tbl_boxes, len(pp_tbls), v2f_md, v2h_md, vlm_fn, events, crop_max_tokens=crop_max_tokens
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


def build_v148_four_views(
    rgb_page: Image.Image,
    bbox: Sequence[int],
    *,
    v1_html: str = "",
    default_prompt: str = "",
    max_pixels: int = 3_500_000,
) -> tuple[list[dict[str, Any]], Image.Image]:
    """Build 4 diverse, independent high-res views + tight unmodified Render-Back crop."""
    iw, ih = rgb_page.size
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    rb_crop = rgb_page.crop((max(0, x1 - 4), max(0, y1 - 4), min(iw, x2 + 4), min(ih, y2 + 4)))

    raw16 = rgb_page.crop((max(0, x1 - 16), max(0, y1 - 16), min(iw, x2 + 16), min(ih, y2 + 16)))
    raw24 = rgb_page.crop((max(0, x1 - 24), max(0, y1 - 24), min(iw, x2 + 24), min(ih, y2 + 24)))
    raw36 = rgb_page.crop((max(0, x1 - 36), max(0, y1 - 36), min(iw, x2 + 36), min(ih, y2 + 36)))
    try:
        v1_im = ImageOps.expand(_resize_capped(raw16, 2.0, max_pixels=max_pixels), border=24, fill=(255, 255, 255))
        v2_scaled = _resize_capped(raw24, 2.0, max_pixels=max_pixels)
        v2_enh = _micro_deskew_and_gentle_clahe(v2_scaled)
        v2_scaled.close()
        v2_im = ImageOps.expand(v2_enh, border=24, fill=(255, 255, 255))
        v2_enh.close()
        v3_im = _resize_capped(raw36, 1.5, max_pixels=max_pixels)
        v4_im = ImageOps.expand(_resize_capped(raw16, 2.2, max_pixels=max_pixels), border=24, fill=(255, 255, 255))
    finally:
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
        v3_prompt = CELLMATH_TABLE_PROMPT if (not v1_html or needs_math) else TABLE_CROP_PROMPT
    views = [
        {"view_id": "v1_tight2x_t0", "image": v1_im, "prompt": v1_prompt, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "v2_clahe2x_t0", "image": v2_im, "prompt": TABLE_EXPLICIT_PROMPT, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "v3_ctx1p5x_t0", "image": v3_im, "prompt": v3_prompt, "temperature": 0.0, "top_p": 1.0},
        {"view_id": "v4_tight2p2x_t02", "image": v4_im, "prompt": TABLE_CROP_PROMPT, "temperature": 0.20, "top_p": 0.90},
    ]
    return views, rb_crop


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
        {"view_id": "p4_u4_2p0x_t02", "image": v4_im, "prompt": TABLE_EXPLICIT_PROMPT, "temperature": 0.20, "top_p": 0.90},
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


def cluster_clean_table_views(
    v1_p9c: str,
    view_htmls: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Normalize, DOM-filter, and cluster agreeing views (``TEDS_S >= 0.94, TEDS >= 0.88``)."""
    clean_items: list[tuple[str, str]] = []
    view_status: dict[str, str] = {}
    v1_dollars = v1_p9c.count("$")
    for vid, raw_h in view_htmls.items():
        if not raw_h:
            view_status[vid] = "empty"
            continue
        p9c, _ = normalize_table_html_p9c(raw_h)
        if v1_dollars >= 4:
            p9c = restore_v1_cell_math_formatting(v1_p9c, p9c)
        if not _is_clean_table_dom(p9c):
            view_status[vid] = "dom_unhealthy"
            continue
        t_v1, ts_v1 = compute_pairwise_teds_pair(v1_p9c, p9c)
        if p9c == v1_p9c or (t_v1 == 1.0 and ts_v1 == 1.0):
            view_status[vid] = "identical_to_v1"
            continue
        view_status[vid] = "clean_distinct"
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
        else:
            rep_vid, rep_html = pool[0]
        out.append({"rep_view": rep_vid, "cand_html": rep_html, "agree_views": [m[0] for m in cl], "n_agree": len({m[0] for m in cl})})
    return out, view_status


def evaluate_v148_table_candidate_gate(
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
    ignore_trivial_latex_scripts: bool = False,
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
            row_drop_safe
            and obs.char_pres >= 0.85
            and (obs.orig_num_count < 4 or obs.num_pres >= 0.85)
            and raw_rb_delta >= 0.020
            and (delta_topo >= 0.015 or fixed_cc)
            and (n_agree >= 2 or raw_rb_delta >= 0.050)
        ):
            return True, "ACCEPT_V148_T1_BROKEN_V1_RESCUE", audit
        return False, "reject_T1_broken_v1_unconfirmed", audit

    same_grid = (obs.orig_tr == obs.cand_tr) and (dom_v1.mode_cols == dom_c.mode_cols)
    if v1_teds_s >= 0.985 and same_grid:
        return False, "reject_G1_identical_structure_churn", audit

    if obs.cand_tr > obs.orig_tr and (
        _added_rows_duplicate_surrounding_prose(v1_p9c, cand_p9c, ctx_before, ctx_after)
        or _added_row_is_fullwidth_banner(v1_p9c, cand_p9c, dom_c.mode_cols)
    ):
        return False, "reject_G4_external_caption_pull", audit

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
    _heavy_consensus_divider = (
        n_agree >= 2
        and obs.delta_empty_cells <= -20
        and dom_c.colspan_count >= dom_v1.colspan_count + 4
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
    if _t2b_grid_ok and (
        (
            (n_agree >= 3 or _heavy_multi_divider or _mid_multi_divider)
            and obs.delta_empty_cells <= -4
            and dom_c.rowspan_count <= dom_v1.rowspan_count
            and _t2b_std_vis
        )
        or _heavy_consensus_divider
        or _extreme_deterministic_divider
    ):
        return True, "ACCEPT_V148_T2_COLSPAN_CONSOLIDATION", audit

    rs_hit = _try_samegrid_rowspan_realign()
    if rs_hit is not None:
        return rs_hit

    # Tier 2d: 100%-Lossless Silent Dropped-Column Recovery
    # When Stage-1 produces a clean rectangular table that silently dropped right-hand column(s),
    # multi-view high-res crops recover the missing columns & numbers with 100% lossless v1 fidelity,
    # zero empty-cell inflation, and a large visual column-topology gain (+delta_topo >= 0.040).
    cand_num_count = len(NUM_TOKEN_RE.findall(re.sub(r"<[^>]+>", " ", cand_p9c)))
    if (
        n_agree >= 2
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
) -> tuple[bool, str, str, dict[str, Any]]:
    gate_fn = evaluate_v150_p4_candidate_gate if p4_mode else evaluate_v148_table_candidate_gate
    passing: list[dict[str, Any]] = []
    last_reason = "no_passing_cluster"
    for cl, vm in zip(clusters, vis_list, strict=True):
        ok, why, aud = gate_fn(
            v1_p9c,
            cl["cand_html"],
            n_agree=cl["n_agree"],
            ctx_before=ctx_before,
            ctx_after=ctx_after,
            vis_metrics=vm,
            require_topo=True,
            enable_visual_uncollapse=enable_visual_uncollapse,
            enable_header_row_recovery=enable_header_row_recovery,
        )
        if ok:
            vis_score = float(vm.get("rb_delta") or 0.0) + 0.6 * float(vm.get("delta_topo") or 0.0)
            score = vis_score + 0.015 * float(cl["n_agree"])
            dom_c = analyze_table_html_dom(cl["cand_html"])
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
    pp_tbls = layout.blocks_by_category("table", min_conf=0.45)
    if not tbl_spans or len(pp_tbls) != len(tbl_spans):
        return cur_md, 0, set()

    sorted_pp = _sorted_layout_blocks(pp_tbls, img_w=image.width, img_h=image.height)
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
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Slice a giant high-res table crop along horizontal minimum-ink seams, prepending header."""
    if np is None:
        return [], {"use_header": False}
    rgb = crop_rgb.convert("RGB")
    w, h = rgb.size
    gray = np.asarray(rgb, dtype=np.uint8).mean(axis=2)
    row_ink = (gray < (float(np.percentile(gray, 85)) - 25.0)).mean(axis=1)
    p15 = float(np.percentile(row_ink, 15))

    hdr_lo, hdr_hi = max(24, int(round(0.04 * h))), max(44, min(h // 3, int(round(0.18 * h))))
    y_hdr = hdr_lo + int(np.argmin(row_ink[hdr_lo:hdr_hi])) if hdr_hi > hdr_lo else hdr_lo
    hdr_ink = float(row_ink[min(h - 1, y_hdr)])
    use_header = (hdr_ink <= max(0.025, p15 + 0.01)) and (30 <= y_hdr <= int(0.22 * h))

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

    hdr_im = rgb.crop((0, 0, w, y_hdr)) if use_header else None
    chunks: list[Image.Image] = []
    try:
        for idx in range(len(cuts) - 1):
            y0, y1 = cuts[idx], cuts[idx + 1]
            if idx == 0 or hdr_im is None:
                band = rgb.crop((0, y0, w, y1))
            else:
                body = rgb.crop((0, y0, w, y1))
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
    return chunks, {"use_header": use_header, "n_chunks": len(chunks), "cuts": cuts}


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
        if body and body_chunks[-1] and difflib.SequenceMatcher(None, _clean_row_text(body_chunks[-1][-1]), _clean_row_text(body[0]), autojunk=False).ratio() >= 0.90:
            body, b_w = body[1:], b_w[1:]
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
) -> tuple[str, int, set[int]]:
    """Recover missing de-tabulated compact grids in-place when layout detects more tables than Stage-1,
    or on tall narrow multi-table broadsheets where compact grids may be emitted as prose lines.

    Strictly enforces ``row_recall >= 0.90``, ``row_precision >= 0.85``, ``overall_recall >= 0.95``,
    100% byte-exact ``FormulaLock``, and 100% byte-exact preservation of all existing ``<table>`` blocks.
    """
    if layout is None or not (cur_md or "").strip():
        return cur_md, 0, set()
    pp_tbls_hi = layout.blocks_by_category("table", min_conf=min_conf)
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
    current_md = cur_md
    calls = 0
    recovered_htmls: list[str] = []

    if is_tall_broadsheet:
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
                if not _is_clean_table_dom(p9c):
                    continue
                if any(_token_f1(p9c, prev) >= 0.80 for prev in tile_cands):
                    continue
                tile_cands.append(p9c)

        for cand_idx, cand_p9c in enumerate(tile_cands):
            cur_tables = extract_tables_verbatim(current_md)
            if cur_tables and max(_token_f1(cand_p9c, et) for et in cur_tables) >= 0.45:
                continue
            cand_md, dec = replace_detabulated_compact_grid_in_markdown(
                current_md,
                cand_p9c,
                min_row_recall=0.90,
                min_row_precision=0.85,
                min_overall_recall=0.95,
            )
            if dec.accepted:
                new_tables = extract_tables_verbatim(cand_md)
                formulas_ok = extract_display_formulas_verbatim(cand_md) == orig_formulas
                tables_ok = _existing_tables_preserved(cur_tables, new_tables, cand_p9c)
                if formulas_ok and tables_ok:
                    current_md = cand_md
                    recovered_htmls.append(cand_p9c.strip())
                    events.append(
                        {
                            "pillar": "v150_detabulated_compact_grid_recovery",
                            "mode": "tall_broadsheet_tiles",
                            "cand_idx": cand_idx,
                            "accepted": True,
                            "reason": dec.reason,
                            "details": dec.details,
                        }
                    )
        recovered_idxs = set()
        if recovered_htmls:
            remaining = list(recovered_htmls)
            for tidx, sp in enumerate(extract_locked_spans(current_md)[0]):
                sp_clean = sp.text.strip()
                if sp_clean in remaining:
                    recovered_idxs.add(tidx)
                    remaining.remove(sp_clean)
        return current_md, calls, recovered_idxs

    sorted_hi = _sorted_layout_blocks(pp_tbls_hi, img_w=image.width, img_h=image.height)

    for blk_idx, (_blk, bb) in enumerate(sorted_hi):
        cur_tables = extract_tables_verbatim(current_md)
        if len(cur_tables) >= len(pp_tbls_hi):
            break
        x1, y1, x2, y2 = bb
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            continue
        raw_c = image.crop((max(0, x1 - 16), max(0, y1 - 16), min(image.width, x2 + 16), min(image.height, y2 + 16)))
        crop_im = ImageOps.expand(_resize_capped(raw_c, 2.0, max_pixels=3_500_000), border=24, fill=(255, 255, 255))
        raw_c.close()
        try:
            raw_out = await invoke_vlm_view(vlm_fn, crop_im, TABLE_CROP_PROMPT, crop_max_tokens)
            calls += 1
        finally:
            crop_im.close()
        ts = TABLE_RE.findall(raw_out)
        if not ts:
            continue
        cand_p9c, _ = normalize_table_html_p9c(max(ts, key=len))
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

        cand_md, dec = replace_detabulated_compact_grid_in_markdown(
            current_md,
            cand_p9c,
            min_row_recall=0.90,
            min_row_precision=0.85,
            min_overall_recall=0.95,
        )
        if dec.accepted:
            new_tables = extract_tables_verbatim(cand_md)
            formulas_ok = extract_display_formulas_verbatim(cand_md) == orig_formulas
            tables_ok = _existing_tables_preserved(cur_tables, new_tables, cand_p9c)
            if formulas_ok and tables_ok:
                current_md = cand_md
                recovered_htmls.append(cand_p9c.strip())
                events.append(
                    {
                        "pillar": "v150_detabulated_compact_grid_recovery",
                        "layout_table_idx": blk_idx,
                        "accepted": True,
                        "reason": dec.reason,
                        "details": dec.details,
                    }
                )
            else:
                events.append(
                    {
                        "pillar": "v150_detabulated_compact_grid_recovery",
                        "layout_table_idx": blk_idx,
                        "accepted": False,
                        "reason": "veto_existing_table_or_formula_lock",
                    }
                )
        else:
            events.append(
                {
                    "pillar": "v150_detabulated_compact_grid_recovery",
                    "layout_table_idx": blk_idx,
                    "accepted": False,
                    "reason": dec.reason,
                }
            )

    recovered_idxs = set()
    if recovered_htmls:
        remaining = list(recovered_htmls)
        for tidx, sp in enumerate(extract_locked_spans(current_md)[0]):
            sp_clean = sp.text.strip()
            if sp_clean in remaining:
                recovered_idxs.add(tidx)
                remaining.remove(sp_clean)
    return current_md, calls, recovered_idxs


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
) -> tuple[str, int]:
    """Stage 4B: Uncapped Render-Back Best-of-4 + Physical Table Weapons + Giant Row-Chunk table rescue."""
    if layout is None:
        return cur_md, 0
    calls = 0
    skip = set(skip_table_idxs or ())

    if enable_compact_grid_recovery:
        cur_md, grid_calls, grid_idxs = await run_v150_detabulated_compact_grid_recovery(
            image,
            cur_md,
            layout,
            vlm_fn,
            events,
            min_conf=compact_grid_min_conf,
            crop_max_tokens=crop_max_tokens,
        )
        calls += grid_calls
        skip.update(grid_idxs)

    tbl_spans, _, _ = extract_locked_spans(cur_md)
    pp_tbls = layout.blocks_by_category("table", min_conf=0.45)
    if tbl_spans and len(pp_tbls) != len(tbl_spans):
        pp_tbls_hi = layout.blocks_by_category("table", min_conf=compact_grid_min_conf)
        if len(pp_tbls_hi) == len(tbl_spans):
            pp_tbls = pp_tbls_hi
    if not tbl_spans or len(pp_tbls) != len(tbl_spans):
        return cur_md, calls

    sorted_pp = _sorted_layout_blocks(pp_tbls, img_w=image.width, img_h=image.height)
    orig_px = image.width * image.height
    replacements: dict[int, str] = {}

    for tidx, (sp, (_blk, bb)) in enumerate(zip(tbl_spans, sorted_pp, strict=True)):
        if tidx in skip:
            continue
        v1_p9c, _ = normalize_table_html_p9c(sp.text)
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
            continue

        x1, y1, x2, y2 = bb
        rb_probe = image.crop((max(0, x1 - 4), max(0, y1 - 4), min(image.width, x2 + 4), min(image.height, y2 + 4)))
        try:
            probe_vm = (await asyncio.to_thread(table_visual_scorer, rb_probe, v1_p9c, [v1_p9c]))[0]
        finally:
            rb_probe.close()

        if not probe_vm.get("rb_available"):
            continue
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
        has_placeholder_row_probe = _has_all_placeholder_data_row(v1_p9c) and v1_topo < 0.58
        if v1_rb < 0.56 or v1_hyb < 0.38 or (has_spans_probe and v1_rb < 0.62) or has_sec_div_probe:
            reasons.append("V148_LOW_RB_OR_T3")
        if v1_cc or v1_topo < 0.48 or has_placeholder_row_probe:
            reasons.append("V148_TOPO_MISMATCH")
        if orig_px >= 8_300_000 and max(len(pp_tbls), len(tbl_spans)) >= 4:
            reasons.append("V148_BROADSHEET_HIGHRES")
        if not reasons:
            continue

        views, rb_crop = build_v148_four_views(image, bb, v1_html=v1_p9c, default_prompt=default_prompt)
        view_htmls: dict[str, str] = {}
        accepted = False
        try:
            async def _run_rb_view(vw: dict[str, Any]) -> tuple[str, str, int]:
                try:
                    raw = await invoke_vlm_view(
                        vlm_fn,
                        vw["image"],
                        vw["prompt"],
                        crop_max_tokens,
                        temperature=vw["temperature"],
                        top_p=vw["top_p"],
                    )
                    ts = TABLE_RE.findall(raw)
                    return str(vw["view_id"]), (max(ts, key=len) if ts else ""), 1
                except Exception:
                    return str(vw["view_id"]), "", 0

            early_exit = False
            if views:
                v0_id, cand_raw, c0_inc = await _run_rb_view(views[0])
                calls += c0_inc
                view_htmls[v0_id] = cand_raw
                # Zero-loss fast-path early exit: when v1 is DOM-healthy AND grid topology already
                # matches (v1_topo >= 0.60, or v1_rb >= 0.55 and v1_topo >= 0.50) and deterministic
                # view_0 confirms the exact same grid & text, skip views 1..3 to cut wasted VLM calls
                # by 75%. When topology is misaligned (v1_topo < 0.60 and v1_rb < 0.55), always run
                # all 4 views for visual breakthrough.
                if (
                    cand_raw
                    and (not v1_broken)
                    and (not has_sec_div_probe)
                    and (not has_placeholder_row_probe)
                    and span_ok
                    and (not v1_cc)
                    and (v1_topo >= 0.60 or (v1_rb >= 0.55 and v1_topo >= 0.50))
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
                    rest_results = await asyncio.gather(*(_run_rb_view(vw) for vw in views[1:]))
                    for vid, tbl_h, c_inc in rest_results:
                        calls += c_inc
                        view_htmls[vid] = tbl_h
            ctx_before_tbl = cur_md[max(0, sp.start - 250) : sp.start]
            # Strip an accidentally pulled single-cell full-width caption row 0 from crop views
            # when that exact caption text already lives in ctx_before_tbl and v1 row 0 is multi-cell.
            if ctx_before_tbl.strip():
                _norm_ctx_b = re.sub(r"\s+", "", ctx_before_tbl)
                _v1_trs_b = re.findall(r"<tr\b[^>]*>.*?</tr>", v1_p9c, flags=re.I | re.S)
                _v1_r0_cells = re.findall(r"<t[dh]\b[^>]*>", _v1_trs_b[0], flags=re.I) if _v1_trs_b else []
                if len(_v1_r0_cells) >= 2:
                    for _vk, _vh in list(view_htmls.items()):
                        if not _vh:
                            continue
                        _c_trs = re.findall(r"<tr\b[^>]*>.*?</tr>", _vh, flags=re.I | re.S)
                        if len(_c_trs) == len(_v1_trs_b) + 1:
                            _c0_cs = re.findall(r"<(t[dh])\b([^>]*)>(.*?)</\1>", _c_trs[0], flags=re.I | re.S)
                            if len(_c0_cs) == 1 and ("colspan" in _c0_cs[0][1].lower()):
                                _ban_txt = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", _c0_cs[0][2]))
                                if len(_ban_txt) >= 2 and _ban_txt in _norm_ctx_b:
                                    view_htmls[_vk] = _vh.replace(_c_trs[0], "", 1)
            clusters, _ = cluster_clean_table_views(v1_p9c, view_htmls)
            if clusters:
                vis_list = await asyncio.to_thread(table_visual_scorer, rb_crop, v1_p9c, [c["cand_html"] for c in clusters])
                ok, why, win_html, _aud = _select_best_table_cluster(
                    v1_p9c,
                    clusters,
                    vis_list,
                    ctx_before=ctx_before_tbl,
                    ctx_after=cur_md[sp.end : min(len(cur_md), sp.end + 200)],
                    p4_mode=False,
                    enable_visual_uncollapse=enable_visual_uncollapse,
                    enable_header_row_recovery=enable_header_row_recovery,
                )
                events.append({"pillar": "v150_renderback_bestof4_table", "table_idx": tidx, "triggers": reasons, "accepted": ok, "reason": why})
                if ok:
                    replacements[tidx] = win_html
                    accepted = True

            # Giant high-res row-chunk fallback when Best-of-4 did not already rescue a giant table
            cw, ch = rb_crop.size
            if (not accepted) and ch >= 1600 and (cw * ch) >= 3_500_000 and (v1_broken or v1_rb < 0.65 or v1_topo < 0.55):
                chunks, ch_meta = await asyncio.to_thread(plan_giant_row_chunks, rb_crop)
                if len(chunks) >= 2:
                    ch_htmls: list[str] = []
                    try:
                        raw_chunks = await asyncio.gather(
                            *(invoke_vlm_view(vlm_fn, ch_im, TABLE_CROP_PROMPT, crop_max_tokens) for ch_im in chunks)
                        )
                        calls += len(raw_chunks)
                        for raw_c in raw_chunks:
                            ts = TABLE_RE.findall(raw_c)
                            ch_htmls.append(max(ts, key=len) if ts else "")
                    finally:
                        for ch_im in chunks:
                            ch_im.close()
                    stitched, st_why = stitch_row_chunked_tables(ch_htmls, expect_repeated_header=bool(ch_meta.get("use_header")))
                    if stitched is not None:
                        vm_g = (await asyncio.to_thread(table_visual_scorer, rb_crop, v1_p9c, [stitched]))[0]
                        ok_g, why_g = evaluate_v149_giant_chunk_gate(v1_p9c, stitched, vm_g)
                        events.append({"pillar": "v149_giant_row_chunk", "table_idx": tidx, "accepted": ok_g, "reason": why_g})
                        if ok_g:
                            replacements[tidx] = stitched
                    else:
                        events.append({"pillar": "v149_giant_row_chunk", "table_idx": tidx, "accepted": False, "reason": st_why})
        finally:
            rb_crop.close()
            for vw in views:
                vw["image"].close()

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


def _has_external_prose_pull(v1_latex: str, cand_latex: str, ctx_before: str, ctx_after: str) -> bool:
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
        (2, 2.5, 0.20, STRICT_FORMULA_PROMPT, False),
    ]
    views: list[tuple[Image.Image, float, str]] = []
    for vidx, scale, temp, prompt, sharpen in specs:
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
        up = _resize_capped(crop, scale, max_pixels=max_pixels)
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

        if (not is_1to1) and best_rb.compile_pass and best_rb.tex_rc == 0 and best_rb.rb_score < 0.05:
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


__all__ = [
    "DETAIL_FORMULA_PROMPT",
    "FormulaRenderBackMetrics",
    "STRICT_FORMULA_PROMPT",
    "TABLE_CROP_PROMPT",
    "TABLE_EXPLICIT_PROMPT",
    "balance_scoped_left_right_delimiters",
    "build_adaptive_formula_three_views",
    "build_p4_upright_four_views",
    "build_v148_four_views",
    "classify_formula_physical_triggers",
    "cluster_clean_table_views",
    "compute_pairwise_teds_pair",
    "confirm_upright_rotation_zero_gt",
    "convert_pure_math_matrix_tables_to_array",
    "detect_general_tex_anomalies",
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
    "run_v150_detabulated_compact_grid_recovery",
    "run_v150_formula_visual_rescue",
    "run_v150_p4_rot90_table_rescue",
    "run_v150_renderback_table_rescue",
    "score_formula_ink_alignment",
    "select_and_evaluate_formula_bestofn",
    "split_stacked_tables_on_empty_separator",
    "stitch_row_chunked_tables",
    "uncollapse_parallel_kv_two_row_tables",
    "unwrap_frac_wrapped_bordered_array",
]
