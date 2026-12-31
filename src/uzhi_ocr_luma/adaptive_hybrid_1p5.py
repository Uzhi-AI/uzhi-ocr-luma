"""1.5-Stage Adaptive Hybrid Engine (1-Stage-First + Selective PP-DocLayoutV4 Refinement).

Opt-in pipeline mode (``pipeline_mode="adaptive_1p5"``) ideal for single-pass VLMs such as
``uzhi-ocr-luma-3.1`` (0.85B) as well as full-page ``uzhi-ocr-prism-3.1`` serving:

- **Fast Path (~90–96% normal pages)**: Executes 1-Pass full-page VLM untouched
  (1 VLM call/page, zero cascade error, NEVER overwrites healthy 1-Pass tables).
  Setting ``enable_layout_sidecar=False`` (or ``pipeline_mode="pure_1stage"``) cleanly
  falls back to Pure 1-Stage mode.
- **Selective Refinement (~4–10% hard pages, 100% general triggers)**:
  - **P1**: Loop / unclosed-HTML truncation recovery via D2RO white-canvas cluster
    re-read (with short-list paragraph compaction) + ``max_tokens=16384`` retry;
  - **P2**: Self-verified ``PP-DocLayoutV4`` ``deform`` orientation (90/180/270°) & skew guard;
  - **P3a**: Split-table unification;
  - **P3b**: Missed-table-only 4-corner polygon unwarp + 24px pad + gated LAB-CLAHE
    in-place flat-text splicing (strictly NEVER overwriting healthy 1-Pass tables);
  - **P3c**: Bounded dense-broadsheet cluster upgrade (``3 <= pp_tables <= 25``);
  - **P4**: Prose-trapped ``$$...$$`` unwrapping;
  - **P5**: ``PP-DocLayoutV4``-confirmed display-formula delimiter restoration
    (requiring BOTH LHS & RHS around ``=``; never mangles fill-in-the-blank prompts);
  - **P6**: 72-DPI low-resolution full-page ``3.0x`` Lanczos upscaling (``W*H < 620,000``)
    with anti-loss table grid guard and formula-only splice fallback;
  - **P7**: Zero-table-page false-positive ``<table>`` flattening (``max_pp_tbl_conf == 0.0``);
  - **P8**: XeLaTeX display-formula trailing ``\\\\`` hygiene;
  - Optional ``strip_running_headers_footers=True`` visual chrome masking + gated
    CIELAB yellowed-paper enhancement.
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import inspect
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from html.parser import HTMLParser
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]

from uzhi_ocr_luma.config import is_uzhi_layout_backend
from uzhi_ocr_luma.export_canon import apply_export_canonicalization
from uzhi_ocr_luma.formula_mbr_consensus import (
    DEFAULT_FORMULA_MBR_CONFIG,
    apply_multiview_formula_mbr_to_markdown,
)
from uzhi_ocr_luma.pathb_hygiene import (
    apply_pathb_hygiene,
    repair_unclosed_tables_before_next_block,
)
from uzhi_ocr_luma.pathb_hygiene import (
    repair_unclosed_table_html_fragment as repair_unclosed_table_html_fragment,
)
from uzhi_ocr_luma.physics_resolution_guards import (
    check_formula_swallow_violation,
    compute_2mp_formula_upscale_size,
    should_accept_2mp_formula_upscale,
    should_accept_nyquist_38mp_table,
)
from uzhi_ocr_luma.pp_doclayout_v4 import (
    PROTECTED_BODY_CLASSES,
    RUNNING_CHROME_CLASSES,
    LayoutPageResult,
    PPDocLayoutV4Block,
    aabb_iou_and_ioa,
    enhance_yellowed_paper_cielab,
    mask_running_chrome_image,
)
from uzhi_ocr_luma.prose_rejoin_v2 import rejoin_prose_markdown
from uzhi_ocr_luma.render_back_table_verifier import score_table_candidates_batch
from uzhi_ocr_luma.runaway_guard import (
    TRUNCATED_FINISH_REASONS,
    build_portrait_recovery_strips,
    detect_semantic_or_structural_runaway,
    trim_runaway_tail,
)
from uzhi_ocr_luma.table_mbr_consensus import (
    TableMbrRecord,
    build_v134_stages,
    evaluate_mbr_cascade,
)
from uzhi_ocr_luma.text_precision_rescue import run_text_precision_rescue
from uzhi_ocr_luma.uvdoc_dewarp import (
    UVDocDewarper,
    _ensure_rgb_pil,
    gated_flat_field_illumination,
    is_digital_clean,
    optical_deskew_image,
)
from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
    BBOX_IMG_RE,
    ZeroLoraTableRecord,
    apply_span_locked_refinement,
    evaluate_zero_lora_v14plus_table_consensus,
    normalize_display_formula_p9c,
    normalize_table_html_p9c,
    should_allow_stage0_geometry_mutation,
    verify_prose_byte_lock,
)
from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    INK_BLUR_VAR_THRESH,
    FormulaRendererFn,
    TableVisualScorerFn,
    check_stage4b_bbox_bleed_and_col0_clip,
    collapse_bullet_split_prose_3row_tables,
    compute_ink_laplacian_blur_var,
    convert_pure_math_matrix_tables_to_array,
    deinterleave_parallel_kv_prose_blocks,
    detect_red_seal_in_crop,
    run_v14plus_multiview_consensus,
    run_v150_broadsheet_strips_p2,
    run_v150_detabulated_compact_grid_recovery,
    run_v150_formula_visual_rescue,
    run_v150_p4_rot90_table_rescue,
    run_v150_renderback_table_rescue,
    run_v150_visual_diff_table_refiner,
    sharpen_blurry_crop,
    split_stacked_tables_on_empty_separator,
    suppress_red_seal_rgb,
    uncollapse_parallel_kv_two_row_tables,
)
from uzhi_ocr_luma.zero_lora_v150_weapons import verify_v150_markdown_locks

DEFAULT_DOCUMENT_PROMPT = (
    "Transcribe this entire document page accurately into clean GitHub-flavored Markdown. "
    "Output tables as valid HTML <table>...</table> preserving all rows, columns, and spans, "
    "display equations as $$ ... $$, and inline math as $...$."
)

TABLE_EXPLICIT_PROMPT = (
    "Extract the table in this image as a single valid HTML <table>...</table> "
    "preserving all rows, columns, headers, merged cells, and exact visible text. "
    "Output only the HTML table."
)

_TABLE_RE = re.compile(r"<table\b[^>]*>[\s\S]*?</table>", re.I)
_DISP_MATH_RE = re.compile(r"\$\$([\s\S]*?)\$\$")
_DISP_ANY_RE = re.compile(r"\$\$([\s\S]*?)\$\$|\\\[([\s\S]*?)\\\]")
_STRIP_HTML_RE = re.compile(r"<[^>]+>")
_CODE_FENCE_SPAN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]{0,3}\1[ \t]*$", re.M)
_BBOX_IMG_TAG_RE = re.compile(r'<img\s+[^>]*src=["\']images/bbox_[^"\']*["\'][^>]*/?>', re.I)
_TD_TAG_RE = re.compile(r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)", re.I | re.S)
_LIT_NEWLINE_RE = re.compile(r"\\n(?![a-zA-Z])|\\n(?=[A-Z][a-z])")
_INLINE_MATH_SPLIT_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\$(?:\\.|[^$\\])+\$)")
_TR_HTML_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
_CELL_HTML_RE = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</\1>", re.I | re.S)
_COLSPAN_ATTR_RE = re.compile(r'colspan\s*=\s*["\']?(\d+)', re.I)
_DOT_LEADER_ROW_RE = re.compile(r"^(.+?)\s*(\.{3,}|…+|·{3,})\s*(\S{1,12})$")
_BULLET_TD_HTML_RE = re.compile(r"<(t[dh])\b([^>]*)>((?:•\s*[^<]+(?:<br\s*/?>)?)+)</\1>", re.I)
_NUMERIC_ENDASH_RE = re.compile(r"(?<=\d)[–—](?=\d)")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
_NUM_TOKEN_RE = re.compile(r"(?<![a-zA-Z])\d+(?:[.,]\d+)*%?")
_PROSE_WORD_RE = re.compile(r"[A-Za-z]{3,}|[\u4e00-\u9fff]{2,}")
_LATIN_PROSE_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_PROSE_TOKEN_RE = re.compile(r"[a-z]{3,}|[A-Z][a-z]{2,}|[\u4e00-\u9fff]{2,}")
_SHORT_UNIT_TEX_RE = re.compile(r"\\(?:text|mathrm)\s*\{([A-Za-z0-9\s\.\-/°%]{1,6})\}")
_BARE_EQ_RE = re.compile(r"^[A-Za-z0-9\s\+\-\*\/×÷=\.\(\),<>≤≥\^_{}\\]+$")
_STRONG_MATH_RE = re.compile(
    r"(\\frac|\\sqrt|\\sum|\\int|\\prod|\\times|\\div|\\leq|\\geq|\\neq|\\approx|\\sim|"
    r"\\triangle|\\therefore|\\because|\\Rightarrow|\\rightarrow|\\left|\\right|\\cdot|\\parallel|\\perp|\\angle|[=<>≤≥≠≈])"
)
_MATH_OP_RE = re.compile(r"(?:[=<>≤≥≠≈\^_]|\\(?:frac|sqrt|sum|int|prod|times|div|leq|geq|neq|approx))")
_TRAILING_BS_ENV_RE = re.compile(
    r"\\\\\s*(?=\\end\{(?:aligned\*?|align\*?|array|cases|gathered?)\})"
)
_NUM_ITEM_PREFIX_RE = re.compile(r"^(\d{1,4}\.)\s+(.*)$")
_INLINE_MATH_SPAN_RE = re.compile(r"\$([^$\n]+)\$")
_ROWBREAK_DELIM_RE = re.compile(r"(?<!\\)((?:\\\\)+)([{(])")
_PLAIN_EQ_FORBIDDEN_PUNCT_RE = re.compile(r"[。？！?!；;：:]")
_PLAIN_EQ_LIST_PREFIX_RE = re.compile(r"^(?:[①-⑩]|[（(]\d+[）)]|\d+[.、)）]|[-*•])")
_INLINE_BOX_CMD_RE = re.compile(r"\\Box(?![A-Za-z])")
_STRICT_INLINE_EQ_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)")
_LEADING_LOGIC_SYM_MATH_RE = re.compile(r"(?m)^([ \t]*)([∴∵])[ \t]+\$([^$\n]+?)\$[ \t]*$")
_SHORT_SUBHEADING_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z]{2,6}$")
_READING_CATS = frozenset(
    {
        "text",
        "doc_title",
        "paragraph_title",
        "abstract",
        "content",
        "table",
        "display_formula",
        "aside_text",
        "footnote",
        "reference",
        "reference_content",
        "vertical_text",
        "algorithm",
        "figure_title",
        "header",
        "footer",
        "number",
    }
)


class LayoutDetectorProtocol(Protocol):
    """Minimal protocol satisfied by ``PPDocLayoutV4Detector`` or ``HTTPPPDocLayoutV4Client``."""

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        ...


VLMCallable = Callable[[Image.Image, str, int], str | Awaitable[str]]


@dataclass
class AdaptiveHybridConfig:
    """Configuration for the opt-in 1.5-Stage Adaptive Hybrid Engine."""

    enable_layout_sidecar: bool = True
    parallel_stage1_layout: bool = True
    layout_conf_threshold: float = 0.30
    strip_running_headers_footers: bool = False
    uzhi_strip_chrome_bands: bool = False
    strip_bbox_imgs: bool = False
    enable_short_line_consolidation: bool = True
    enable_yellowed_paper_enhance: bool = False
    # Stage 0A / 0B: Physics-gated UVDoc 3D dewarp, optical-gated deskew & heavy-shadow flat-field
    # Strictly behind is_digital_clean veto (0/200 clean-PDF FP, 0/50 flatbed scan FP).
    # `None` auto-enables Stage 0A deskew & Stage 0B flat-field whenever `enable_uvdoc_dewarp=True`,
    # keeping default digital-PDF fast-path overhead at 0.00 ms while protecting camera-photo pipelines.
    enable_uvdoc_dewarp: bool = False
    enable_optical_deskew: bool | None = None
    enable_flat_field_shadow_restore: bool | None = None
    flat_field_rgb_p50_thresh: float = 175.0
    flat_field_bg_range_thresh: float = 70.0
    default_prompt: str = DEFAULT_DOCUMENT_PROMPT
    table_explicit_prompt: str = TABLE_EXPLICIT_PROMPT
    max_input_pixels: int = 8_294_400
    max_tokens: int = 8192
    crop_max_tokens: int = 4096
    max_page_wall_sec: float = 90.0
    max_recovery_calls_per_page: int = 32
    # P1: Repetition-loop & unclosed-HTML recovery (Stage-0A monotonicity + Universal P1 retry)
    enable_p1_loop_recovery: bool = True
    enable_p1_universal_retry: bool = True
    p1_upscale_max_pixels_trigger: int = 6_500_000
    p1_upscale_factor: float = 1.40
    p1_downscale_factor: float = 0.92
    p1_downscale_pixel_ratio: float = 0.85
    loop_min_chars: int = 2000
    loop_min_line_repeats: int = 12
    loop_min_tail_ngram_repeats: int = 15
    loop_dense_min_blocks: int = 25
    cluster_max_pixels: int = 3_500_000
    cluster_max_tokens: int = 6144
    # P2
    enable_p2_deform_guard: bool = True
    deform_quad_prob_thresh: float = 0.90
    deform_skew_deg_thresh: float = 5.0
    # P3
    enable_p3a_split_unify: bool = True
    split_conf_thresh: float = 0.65
    split_max_pp_tables: int = 6
    split_max_gap_chars: int = 320
    split_pad_x_px: int = 36
    split_pad_y_px: int = 48
    split_upscale_factor: float = 2.0
    split_max_pixels: int = 3_500_000
    enable_p3b_missed_table_only: bool = True
    missed_conf_thresh: float = 0.65
    missed_max_pp_tables: int = 16
    missed_table_pad_px: int = 24
    enable_p3b_merged_table_split: bool = True
    merged_split_min_gap_px: int = 12
    merged_split_max_iou: float = 0.02
    enable_p3c_broadsheet_clusters: bool = True
    broadsheet_conf_thresh: float = 0.55
    broadsheet_min_pixels: int = 5_000_000
    broadsheet_min_blocks: int = 50
    broadsheet_min_tables: int = 3
    broadsheet_max_tables: int = 25
    broadsheet_max_clusters: int = 24
    # P3c-v2: Full-width table-safe vertical bands for tall / physically-downscaled pages
    enable_p3c_vertical_bands: bool = True
    vertband_tall_aspect_thresh: float = 1.75
    vertband_tall_min_pixels: int = 4_500_000
    vertband_max_pixels: int = 7_500_000
    vertband_band_max_tokens: int = 12288
    # P3d: In-domain full-page high-res structural recovery for ragged Stage-1 tables
    enable_p3d_ragged_fullpage: bool = True
    ragged_fullpage_max_orig_pixels: int = 6_500_000
    ragged_fullpage_scale_factor: float = 1.50
    ragged_fullpage_target_pixels: int = 8_000_000
    # P3c-v3: Universal broadsheet + ragged table crop upgrade (min_short_side=600, G1/G2/G3/G4)
    enable_p3c_crop_upgrade: bool = True
    p3c_crop_min_short_side: int = 600
    p3c_crop_max_pixels: int = 4_500_000
    p3c_crop_broadsheet_min_pixels: int = 3_800_000
    p3c_crop_broadsheet_min_blocks: int = 40
    p3c_crop_max_tables: int = 25
    # P3e: Universal 90-deg rotated landscape table upright crop re-read
    enable_p3e_rotated_table_upright: bool = True
    p3e_min_aspect_ratio: float = 1.85
    p3e_min_cols: int = 6
    p3e_min_short_side: int = 800
    p3e_max_pixels: int = 4_500_000
    # P4-P9 (strict P5b-2 visually-confirmed formula un-merge; P5b-1 omitted for 100% zero overfitting)
    enable_p4_prose_math_unwrap: bool = True
    prose_math_min_len: int = 350
    prose_math_min_cjk: int = 25
    prose_math_min_words: int = 35
    enable_p5_formula_restore: bool = True
    formula_min_standalone_lines: int = 2
    formula_pp_max_conf_thresh: float = 0.90
    formula_math_list_min_pp_blocks: int = 5
    formula_math_list_min_lines: int = 4
    enable_p5b_formula_refinement: bool = True
    p5b_pp_conf_thresh: float = 0.40
    p5b_unmerge_conf_thresh: float = 0.90
    p5b_max_pp_formulas: int = 25
    p5b_min_token_coverage: float = 0.80
    # Opt-in pure-physics resolution guards (v3.6.0-Unified; strictly default OFF)
    enable_p5_2mp_formula_upscale: bool = False
    enable_p3_nyquist_38mp_table: bool = False
    p5b_crop_min_short_side: int = 160
    enable_p6_lowres_upscale: bool = True
    lowres_max_pixels: int = 620_000
    lowres_scale_factor: float = 3.0
    lowres_target_pixels: int = 4_200_000
    lowres_min_text_ratio: float = 0.96
    lowres_formula_splice_min_sim: float = 0.60
    layout_backend: str = "pp_doclayout_v4"
    enable_p7_zero_table_flatten: bool = True
    p7_allow_under_uzhi_layout: bool = True  # Guarded P7 under uzhi_layout_v1 (callout/prose-box structural guard below 0.65)
    p7_uzhi_min_table_conf: float = 0.65
    p7_uzhi_callout_only_mode: bool = True
    zero_table_max_rows: int = 15
    enable_p8_xelatex_hygiene: bool = True
    enable_p9_table_html_hygiene: bool = True
    # Opt-in canonical-HTML multi-view Table MBR, V-Judge LoRA & 4-View Display Formula MBR
    enable_multiview_table_mbr: bool = False
    table_crop_lora_name: str = ""
    table_crop_fallback_lora_name: str = ""
    vjudge_lora_name: str = ""
    mbr_dense_min_tables: int = 4
    enable_multiview_formula_mbr: bool = False
    # Zero-LoRA HTML/LaTeX hardening (auto-active in unified adaptive_1p5 mode)
    enable_p9c_table_html_normalizer: bool = False
    enable_zero_lora_v14plus_hardening: bool = False
    enable_prose_byte_lock: bool = False
    enable_prose_rejoin_v2: bool | None = None
    stage0_max_slide_sat: float = 15.0
    # Unified Zero-LoRA general visual self-verification pipeline:
    # None (default) auto-activates when enable_layout_sidecar=True and zero LoRA adapters are configured.
    enable_zero_lora_v150_weapons: bool | None = None
    enable_v150_multiview_consensus: bool = True
    enable_v150_table_consensus: bool | None = None
    enable_v150_formula_consensus: bool | None = None
    v150_formula_consensus_syntactic_only: bool = False
    enable_v150_renderback_table_rescue: bool = True
    v150_renderback_broadsheet_trigger: bool = True
    v150_renderback_require_low_rb_or_dom: bool = False
    v150_renderback_max_views: int = 0
    enable_financial_table_fastpath: bool = True
    v150_max_table_rescue_calls_per_page: int = 0
    enable_v150_highres_ondemand_recovery: bool = False
    enable_v150_p4_rot90_rescue: bool = True
    enable_v150_formula_visual_rescue: bool = True
    v150_max_formulas_per_page: int = 12
    enable_pathb_hygiene: bool = False
    enable_export_canonicalization: bool = True
    # General physical table gates & guarded text precision rescue (enabled by default in adaptive_1p5)
    enable_table_visual_uncollapse: bool = True
    enable_table_header_row_recovery: bool = True
    enable_table_compact_grid_recovery: bool = True
    enable_multitable_bipartite_pairing: bool = True
    enable_text_precision_rescue: bool = True
    disable_p6_pre_upscale_on_tables: bool = True
    # Opt-in P2-Strips v3 Broadsheet Divide-and-Conquer (strictly default OFF)
    enable_broadsheet_strips_p2: bool = False
    p2_min_chars: int = 9500
    p2_min_body_blocks: int = 35
    p2_min_strips: int = 3
    # Opt-in Exp-2B v2 Visual Render-and-Diff Table Refiner (strictly default OFF)
    enable_visual_diff_table_refiner: bool = False
    visual_diff_url: str = ""
    visual_diff_model: str = ""
    visual_diff_primary_vllm_url: str = ""
    visual_diff_api_key: str = "EMPTY"
    visual_diff_trigger_mode: str = "strict_structural"
    visual_diff_timeout_sec: float = 120.0
    # Long & hard document guards:
    enable_seal_table_guard: bool = True
    enable_chrome_denoise: bool = False
    enable_long_page_guard: bool = False
    enable_document_postproc_v46: bool = False
    enable_table_paradigm_prover: bool = False
    table_grid_field_onnx_path: str = ""


@dataclass
class AdaptiveHybridPageResult:
    """Output and telemetry of a single page processed by ``AdaptiveHybrid1p5Engine``."""

    markdown: str
    mode: str
    refined: bool
    vlm_calls: int
    events: list[dict[str, Any]] = field(default_factory=list)
    layout_result: LayoutPageResult | None = None
    elapsed_ms: float = 0.0
    layout_ms: float = 0.0
    stage1_vlm_ms: float = 0.0
    refine_vlm_ms: float = 0.0
    parallel_overlapped: bool = False


@dataclass(frozen=True)
class TableGridStats:
    """Structural summary of an HTML ``<table>`` for anti-loss verification gates."""

    valid_html: bool
    num_rows: int
    mode_cols: int
    max_cols: int
    ragged_rows: int
    is_ragged: bool
    nonempty_cells: int
    rowspan_count: int
    colspan_count: int
    numeric_tokens: int


class _TableHTMLAnalyzer(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_table = 0
        self.in_row = False
        self.in_cell = False
        self.rows: list[list[tuple[int, int, str]]] = []
        self._cur_row: list[tuple[int, int, str]] = []
        self._cur_cell_txt: list[str] = []
        self._cur_rs = 1
        self._cur_cs = 1
        self.rowspan_count = 0
        self.colspan_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            self.in_table += 1
        elif t == "tr" and self.in_table > 0:
            self.in_row = True
            self._cur_row = []
        elif t in ("td", "th") and self.in_row:
            self.in_cell = True
            self._cur_cell_txt = []
            amap = {k.lower(): (v or "") for k, v in attrs}
            self._cur_rs = _parse_span(amap.get("rowspan", "1"))
            self._cur_cs = _parse_span(amap.get("colspan", "1"))
            self.rowspan_count += int(self._cur_rs > 1)
            self.colspan_count += int(self._cur_cs > 1)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self.in_cell:
            self._cur_row.append((self._cur_rs, self._cur_cs, "".join(self._cur_cell_txt).strip()))
            self.in_cell = False
        elif t == "tr" and self.in_row:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self.in_row = False
        elif t == "table" and self.in_table > 0:
            self.in_table -= 1

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self._cur_cell_txt.append(data)


def _parse_span(val: str) -> int:
    try:
        return max(1, min(64, int(str(val).strip())))
    except (TypeError, ValueError):
        return 1


def analyze_table_grid(table_html: str) -> TableGridStats:
    """Parse an HTML ``<table>`` into deterministic grid regularity and cell statistics."""
    low = table_html.lower()
    valid_tags = "<table" in low and "</table>" in low and "<tr" in low
    parser = _TableHTMLAnalyzer()
    try:
        parser.feed(table_html)
    except Exception:
        return TableGridStats(False, 0, 0, 0, 0, True, 0, 0, 0, 0)
    if not parser.rows:
        return TableGridStats(False, 0, 0, 0, 0, True, 0, 0, 0, 0)
    active: dict[int, int] = {}
    widths: list[int] = []
    nonempty, num_toks = 0, 0
    for row in parser.rows:
        col = 0
        for rs, cs, txt in row:
            while active.get(col, 0) > 0:
                col += 1
            for off in range(cs):
                if rs > 1:
                    active[col + off] = max(active.get(col + off, 0), rs)
            col += cs
            if txt:
                nonempty += 1
                num_toks += len(_NUM_TOKEN_RE.findall(txt))
        while active.get(col, 0) > 0:
            col += 1
        widths.append(col)
        active = {k: v - 1 for k, v in active.items() if v > 1}
    mode_cols = collections.Counter(widths).most_common(1)[0][0]
    ragged = sum(1 for w in widths if w != mode_cols)
    return TableGridStats(
        valid_html=valid_tags and parser.in_table == 0,
        num_rows=len(parser.rows),
        mode_cols=mode_cols,
        max_cols=max(widths),
        ragged_rows=ragged,
        is_ragged=ragged > 0,
        nonempty_cells=nonempty,
        rowspan_count=parser.rowspan_count,
        colspan_count=parser.colspan_count,
        numeric_tokens=num_toks,
    )


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


def _word_tokens(text: str) -> collections.Counter[str]:
    return collections.Counter(_WORD_TOKEN_RE.findall(_strip_html(text).lower()))


def _token_f1_and_jaccard(a: str, b: str) -> tuple[float, float, float, float]:
    ta, tb = _word_tokens(a), _word_tokens(b)
    sa, sb = sum(ta.values()), sum(tb.values())
    if sa == 0 or sb == 0:
        return 0.0, 0.0, 0.0, 0.0
    inter = sum((ta & tb).values())
    rec, prec = inter / float(sa), inter / float(sb)
    f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0.0 else 0.0
    return rec, prec, f1, inter / float(max(1, sa + sb - inter))


def _char_preservation(src: str, cand: str) -> tuple[float, int, int]:
    ca = collections.Counter(re.sub(r"\s+", "", _strip_html(src).lower()))
    cb = collections.Counter(re.sub(r"\s+", "", _strip_html(cand).lower()))
    sa, sb = sum(ca.values()), sum(cb.values())
    return (1.0, 0, sb) if sa == 0 else (sum((ca & cb).values()) / float(sa), sa, sb)


def _numeric_preservation(src: str, cand: str) -> tuple[float, int]:
    na = collections.Counter(_NUM_TOKEN_RE.findall(_strip_html(src)))
    nb = collections.Counter(_NUM_TOKEN_RE.findall(_strip_html(cand)))
    sa = sum(na.values())
    return (1.0, 0) if sa == 0 else (sum((na & nb).values()) / float(sa), sa)


def _has_table_repetition_loop(table_html: str) -> bool:
    rows = [re.sub(r"\s+", " ", _strip_html(r)).strip() for r in re.findall(r"<tr\b[^>]*>([\s\S]*?)</tr>", table_html, re.I)]
    nonempty = [r for r in rows if len(r) >= 8]
    return len(nonempty) >= 12 and collections.Counter(nonempty).most_common(1)[0][1] >= 10


def _resize_max_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    w, h = image.size
    if max_pixels <= 0 or (w * h) <= max_pixels:
        return image
    scale = (float(max_pixels) / float(max(1, w * h))) ** 0.5
    return image.resize((max(28, int(round(w * scale))), max(28, int(round(h * scale)))), Image.Resampling.LANCZOS)


def _order_quad_corners(pts: Sequence[Sequence[float]]) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()
    return np.stack([p[int(np.argmin(s))], p[int(np.argmin(d))], p[int(np.argmax(s))], p[int(np.argmax(d))]], axis=0)


def _pad_clean_border(img_bgr: np.ndarray, pad_px: int = 24) -> np.ndarray:
    if pad_px <= 0 or img_bgr.size == 0:
        return img_bgr
    h, w = img_bgr.shape[:2]
    strip = max(1, min(6, h // 10, w // 10))
    edges = np.concatenate(
        [img_bgr[:strip].reshape(-1, 3), img_bgr[-strip:].reshape(-1, 3), img_bgr[:, :strip].reshape(-1, 3), img_bgr[:, -strip:].reshape(-1, 3)],
        axis=0,
    )
    med = np.median(edges, axis=0)
    val = (255, 255, 255) if float(np.mean(med)) >= 225.0 else (int(round(med[0])), int(round(med[1])), int(round(med[2])))
    return cv2.copyMakeBorder(img_bgr, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=val)


def _gated_lab_clahe(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr.size == 0 or img_bgr.shape[0] < 16 or img_bgr.shape[1] < 16:
        return img_bgr
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    h, w = l_ch.shape
    cell_bg = [
        float(np.percentile(l_ch[(r * h) // 4 : ((r + 1) * h) // 4, (c * w) // 4 : ((c + 1) * w) // 4], 80))
        for r in range(4)
        for c in range(4)
    ]
    if float(np.std(cell_bg)) < 14.0 and (max(cell_bg) - min(cell_bg)) < 38.0 and float(np.median(l_ch)) >= 175.0:
        return img_bgr
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    lab[:, :, 0] = np.clip(0.65 * l_eq.astype(np.float32) + 0.35 * l_ch.astype(np.float32), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def prepare_table_polygon_crop(image: Image.Image, block: PPDocLayoutV4Block, *, pad_px: int = 24) -> Image.Image:
    """4-corner polygon perspective unwarp + 24px clean border pad + gated LAB-CLAHE (with PIL fallback)."""
    rgb = _ensure_rgb_pil(image)
    owns_rgb = rgb is not image
    try:
        if cv2 is None or rgb.width < 16 or rgb.height < 16:
            x1, y1, x2, y2 = block.aabb(rgb.width, rgb.height)
            crop = rgb.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
            try:
                return ImageOps.expand(crop, border=max(0, int(pad_px)), fill=(255, 255, 255))
            finally:
                crop.close()
        bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    finally:
        if owns_rgb:
            rgb.close()
    h_img, w_img = bgr.shape[:2]
    if len(block.polygon) == 4:
        quad = _order_quad_corners(block.polygon)
        center = quad.mean(axis=0, keepdims=True)
        vecs = quad - center
        lens = np.linalg.norm(vecs, axis=1, keepdims=True)
        quad_exp = quad + vecs * (np.maximum(lens * 0.015, 6.0) / np.maximum(lens, 1e-6))
        quad_exp[:, 0] = np.clip(quad_exp[:, 0], 0.0, float(w_img - 1))
        quad_exp[:, 1] = np.clip(quad_exp[:, 1], 0.0, float(h_img - 1))
        w_out = max(32, int(round(max(np.linalg.norm(quad_exp[1] - quad_exp[0]), np.linalg.norm(quad_exp[2] - quad_exp[3])))))
        h_out = max(32, int(round(max(np.linalg.norm(quad_exp[3] - quad_exp[0]), np.linalg.norm(quad_exp[2] - quad_exp[1])))))
        dst = np.array([[0.0, 0.0], [w_out - 1.0, 0.0], [w_out - 1.0, h_out - 1.0], [0.0, h_out - 1.0]], dtype=np.float32)
        warped = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(quad_exp.astype(np.float32), dst), (w_out, h_out), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    else:
        x1, y1, x2, y2 = block.aabb(w_img, h_img)
        warped = bgr[y1:y2, x1:x2]
    out_bgr = _pad_clean_border(_gated_lab_clahe(warped), pad_px=pad_px)
    return Image.fromarray(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB), mode="RGB")


def has_unclosed_table_html(md_text: str) -> bool:
    return len(re.findall(r"<table\b[^>]*>", md_text, re.I)) != len(re.findall(r"</table\s*>", md_text, re.I))


def has_unclosed_display_formula(md_text: str) -> bool:
    """Return True when unescaped ``$$`` display-math delimiters outside tables/code fences are unbalanced."""
    if "$$" not in md_text:
        return False
    stripped = _TABLE_RE.sub(" ", md_text)
    stripped = re.sub(r"```.*?```", " ", stripped, flags=re.S)
    return (len(re.findall(r"(?<!\\)\$\$", stripped)) % 2) == 1


_TABLE_TAG_RE = re.compile(r"<(/?)table(?:\s|>|$)", re.IGNORECASE)


def _closed_html_table_line_mask(raw_lines: list[str]) -> list[bool]:
    """Mark lines inside balanced ``<table>...</table>`` blocks; unclosed tables never mask trailing loops."""
    mask = [False] * len(raw_lines)
    open_stack: list[int] = []
    for i, raw_ln in enumerate(raw_lines):
        for m in _TABLE_TAG_RE.finditer(raw_ln):
            if m.group(1) == "/":
                if open_stack:
                    start_i = open_stack.pop()
                    for j in range(start_i, i + 1):
                        mask[j] = True
            else:
                open_stack.append(i)
    return mask


_V331_NUM_NORM_RE = re.compile(r"[0-9一二三四五六七八九十百千万〇零]+")
_V331_TBL_STRIP_RE = re.compile(r"<table\b.*?</table>", re.I | re.S)


def _detect_linear_contiguous_loop_v331(text: str, *, min_p: int = 5, max_p: int = 200, min_reps: int = 8) -> str:
    """Strict O(N) contiguous repeat detector on non-table text (zero regex backtracking)."""
    clean = _V331_TBL_STRIP_RE.sub("\n", text)
    n = len(clean)
    if n < min_p * 4:
        return ""
    last_pos: dict[str, int] = {}
    i = 0
    limit = n - min_p
    while i <= limit:
        key = clean[i : i + min_p]
        prev = last_pos.get(key)
        if prev is None:
            last_pos[key] = i
            i += 1
            continue
        p = i - prev
        if p < min_p or p > max_p:
            last_pos[key] = i
            i += 1
            continue
        unit = clean[prev:i]
        lo = unit.lower()
        if not unit.strip() or "<td" in lo or "td>" in lo or "<tr" in lo or "tr>" in lo or "<th" in lo or "th>" in lo:
            last_pos[key] = i
            i += 1
            continue
        if re.fullmatch(r"[\s\.\-_=~*#<>|]+", unit):
            last_pos[key] = i
            i += 1
            continue
        j = i
        reps = 1
        while j + p <= n and clean[j : j + p] == unit:
            reps += 1
            j += p
        is_prose = ("\\" not in unit) and ("$" not in unit)
        if is_prose and p >= 36:
            req = 4
        elif is_prose and p >= 24:
            req = 5
        else:
            req = min_reps
        if reps >= req:
            return f"linear_loop(p={p},x{reps}:{unit[:24]!r})"
        last_pos[key] = i
        i += 1
    return ""


def _detect_short_consec_prose_loop_v36(md_text: str) -> str:
    """Zero-FP detector for >=6 strictly consecutive identical non-table non-math prose lines (len>=2)."""
    lines = [ln.strip() for ln in (md_text or "").splitlines() if ln.strip()]
    if len(lines) < 6:
        return ""
    run = 1
    best_run = 1
    best_ln = ""
    for i in range(1, len(lines)):
        ln = lines[i]
        lo = ln.lower()
        is_struct = (
            "<td" in lo
            or "<tr" in lo
            or "<table" in lo
            or "</table>" in lo
            or ln.startswith("|")
            or "$$" in ln
            or "\\" in ln
            or re.fullmatch(r"[-_=*#•·.\d\s]+", ln) is not None
        )
        if not is_struct and len(ln) >= 2 and ln == lines[i - 1]:
            run += 1
            if run > best_run:
                best_run = run
                best_ln = ln
        else:
            run = 1
    if best_run >= 6:
        return f"consec_line_loop(x{best_run}:{best_ln[:24]!r})"
    return ""


def _detect_short_stub_loop_v36(md_text: str) -> bool:
    """Detect degenerate short-stub loops (len<450) with >=4 consecutive identical prose lines (len>=3); gated by n_rb>=12."""
    if not md_text or len(md_text) >= 450:
        return False
    lines = [ln.strip() for ln in md_text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    run = 1
    for i in range(1, len(lines)):
        ln = lines[i]
        lo = ln.lower()
        is_struct = (
            "<td" in lo
            or "<tr" in lo
            or "<table" in lo
            or "</table>" in lo
            or ln.startswith("|")
            or "$$" in ln
            or "\\" in ln
        )
        if not is_struct and len(ln) >= 3 and ln == lines[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    return False


def detect_severe_repetition_loop(
    md_text: str,
    *,
    min_chars: int = 2000,
    min_line_repeats: int = 12,
    min_tail_ngram_repeats: int = 15,
) -> tuple[bool, dict[str, Any]]:
    n_chars = len(md_text)
    runaway_hit, runaway_reason, _ = detect_semantic_or_structural_runaway(md_text)
    if runaway_hit:
        return True, {
            "chars": n_chars,
            "top_line_cnt": 0,
            "short_run_max": 0,
            "tail_ng_max": 0,
            "tail_count_run": 0,
            "runaway_reason": runaway_reason,
            "norm_tot_max": 0,
            "norm_consec_max": 0,
            "linear_loop": "",
            "top_line_preview": "",
        }
    if n_chars < min(min_chars, 1200):
        return False, {"chars": n_chars}
    # 1) O(N) contiguous repeat detector on non-table text & short consecutive prose line loops
    lin_hit = _detect_linear_contiguous_loop_v331(md_text) or _detect_short_consec_prose_loop_v36(md_text)
    raw_lines = md_text.splitlines()
    in_closed_tbl = _closed_html_table_line_mask(raw_lines)
    lines = [ln.strip() for ln in raw_lines if len(ln.strip()) >= 8]
    top_line, top_cnt = collections.Counter(lines).most_common(1)[0] if lines else ("", 0)
    # 2) Numeral-normalized prose/heading template loop (e.g. incrementing Chinese/Arabic numbered headings)
    norm_counts: collections.Counter[str] = collections.Counter()
    norm_consec_max = 0
    cur_norm, cur_norm_run = "", 0
    for idx_ln, raw_ln in enumerate(raw_lines):
        s_ln = raw_ln.strip()
        if not s_ln:
            continue
        lo = s_ln.lower()
        is_struct = (
            in_closed_tbl[idx_ln]
            or "<td" in lo
            or "td>" in lo
            or "<tr" in lo
            or "<table" in lo
            or s_ln.startswith("|")
            or "$$" in s_ln
            or "\\" in s_ln
        )
        if is_struct or len(s_ln) < 8:
            cur_norm, cur_norm_run = "", 0
            continue
        nl, n_nums = _V331_NUM_NORM_RE.subn("#", s_ln)
        # Only flag incrementing heading/counter templates (1..2 numeral spans); 0-numeral repeats are
        # handled by top_cnt, and >=3 distinct numeric fields (e.g. financial records) are structured data.
        if 1 <= n_nums <= 2 and len(re.sub(r"[\s#\W_]+", "", nl)) >= 10:
            norm_counts[nl] += 1
            if nl == cur_norm:
                cur_norm_run += 1
            else:
                cur_norm, cur_norm_run = nl, 1
            if cur_norm_run > norm_consec_max:
                norm_consec_max = cur_norm_run
        else:
            cur_norm, cur_norm_run = "", 0
    norm_tot_max = norm_counts.most_common(1)[0][1] if norm_counts else 0
    # Also detect consecutive short/single-char non-table alpha/CJK repetition runs (e.g. '陈\n\n陈\n\n...' x5200).
    short_run_max, short_run_line = 0, ""
    cur_short, cur_short_cnt = "", 0
    for idx_ln, raw_ln in enumerate(raw_lines):
        low_ln = raw_ln.lower()
        s_ln = raw_ln.strip()
        if not s_ln:
            continue
        if in_closed_tbl[idx_ln] or "|" in s_ln or "<td" in low_ln or "<th" in low_ln or "<tr" in low_ln:
            cur_short, cur_short_cnt = "", 0
            continue
        if 1 <= len(s_ln) < 8 and any(ch.isalpha() for ch in s_ln):
            if s_ln == cur_short:
                cur_short_cnt += 1
            else:
                cur_short, cur_short_cnt = s_ln, 1
            if cur_short_cnt > short_run_max:
                short_run_max, short_run_line = cur_short_cnt, cur_short
        else:
            cur_short, cur_short_cnt = "", 0
    # 3) Phase-aliasing-free stride=2 tail n-gram scan (non-table, non-display-math)
    tail = md_text[-4000:]
    ng_max = 0
    if len(tail) > 500:
        tail_clean = re.sub(r"\$\$.*?\$\$", " ", _V331_TBL_STRIP_RE.sub(" ", tail), flags=re.S)
        pos_map: dict[str, list[int]] = {}
        for idx_t in range(0, max(0, len(tail_clean) - 20), 2):
            w = tail_clean[idx_t : idx_t + 20]
            lo_w = w.lower()
            if "\\" in w or "$" in w or "<td" in lo_w or "td>" in lo_w or "<tr" in lo_w:
                continue
            if len(re.sub(r"[\s\d\W_]+", "", w)) < 10:
                continue
            lst = pos_map.get(w)
            if lst is None:
                pos_map[w] = [idx_t]
            elif idx_t - lst[-1] >= 12:
                lst.append(idx_t)
        if pos_map:
            _, pos_list = max(pos_map.items(), key=lambda kv: len(kv[1]))
            ng_max = len(pos_list)
        ng_leg = collections.Counter(tail[i : i + 20] for i in range(0, len(tail) - 20, 10))
        if ng_leg:
            leg_ng, leg_max = ng_leg.most_common(1)[0]
            if not (
                "<td" in leg_ng.lower()
                or "<tr" in leg_ng.lower()
                or "</td" in leg_ng.lower()
                or "</tr" in leg_ng.lower()
            ):
                if leg_max > ng_max:
                    ng_max = leg_max
    # Detect tail consecutive-integer counting loops (e.g. `630\n\n631\n\n632...\n\n665`)
    tail_nonempty = [ln.strip() for ln in md_text[-2000:].splitlines() if ln.strip()]
    tail_count_run = 0
    if len(tail_nonempty) >= 20:
        prev_val: int | None = None
        for ln in reversed(tail_nonempty):
            if re.fullmatch(r"\d{1,6}", ln):
                val = int(ln)
                if prev_val is None or prev_val - val == 1:
                    tail_count_run += 1
                    prev_val = val
                    continue
            break
    ng_thresh = min(min_tail_ngram_repeats, 12) if n_chars >= min_chars else min_tail_ngram_repeats
    is_loop = (
        bool(lin_hit)
        or (n_chars >= min_chars and top_cnt >= min_line_repeats)
        or (n_chars >= min_chars and short_run_max >= min_line_repeats)
        or (n_chars >= min_chars and ng_max >= ng_thresh)
        or norm_tot_max >= max(min_line_repeats + 3, 15)
        or norm_consec_max >= 6
        or tail_count_run >= 20
    )
    return is_loop, {
        "chars": n_chars,
        "top_line_cnt": int(top_cnt),
        "short_run_max": int(short_run_max),
        "tail_ng_max": int(ng_max),
        "tail_count_run": int(tail_count_run),
        "runaway_reason": "",
        "norm_tot_max": int(norm_tot_max),
        "norm_consec_max": int(norm_consec_max),
        "linear_loop": lin_hit,
        "top_line_preview": (top_line if top_cnt >= short_run_max else short_run_line)[:60],
    }


def _collapse_inline_repeats_linear(text: str, *, min_period: int = 6, max_period: int = 128, min_repeats: int = 6) -> str:
    """Collapse consecutive repeated substrings (period 6..128, >=6 repeats) in strict O(N) time."""
    n = len(text)
    if n < min_period * min_repeats:
        return text
    out: list[str] = []
    emit_from = 0
    last_pos: dict[str, int] = {}
    i = 0
    limit = n - min_period
    while i <= limit:
        key = text[i : i + min_period]
        prev = last_pos.get(key)
        if prev is None or prev < emit_from:
            last_pos[key] = i
            i += 1
            continue
        p = i - prev
        if p < min_period:
            # Keep earliest anchor so runs like "a"*200000 or "ab"*100000 hit p == min_period cleanly.
            i += 1
            continue
        if p > max_period:
            last_pos[key] = i
            i += 1
            continue
        unit = text[prev:i]
        if not unit.strip():
            last_pos[key] = i
            i += 1
            continue
        j = i
        reps = 1
        while j + p <= n and text[j : j + p] == unit:
            reps += 1
            j += p
        if reps >= min_repeats:
            # Also consume a trailing partial copy of `unit` if the loop was cut off at EOF/EOL.
            rem = n - j
            if 0 < rem < p and unit.startswith(text[j:n]):
                j = n
            out.append(text[emit_from : prev + p])
            emit_from = j
            last_pos.clear()
            i = j
            continue
        last_pos[key] = i
        i += 1
    if emit_from == 0:
        return text
    if emit_from < n:
        out.append(text[emit_from:])
    return "".join(out)


def truncate_tail_repetition_loop(md_text: str) -> str:
    runaway_hit, _, runaway_cut = detect_semantic_or_structural_runaway(md_text)
    if runaway_hit:
        md_text = trim_runaway_tail(md_text, cut_offset=runaway_cut)
        if not detect_severe_repetition_loop(md_text, min_chars=200)[0]:
            return md_text
    seen: collections.Counter[str] = collections.Counter()
    out_lines: list[str] = []
    raw_lines = md_text.splitlines()
    in_closed_tbl = _closed_html_table_line_mask(raw_lines)
    idx = 0
    n_lines = len(raw_lines)
    while idx < n_lines:
        ln = raw_lines[idx]
        low_ln = ln.lower()
        s = ln.strip()
        if (
            not in_closed_tbl[idx]
            and "|" not in s
            and "<td" not in low_ln
            and "<th" not in low_ln
            and "<tr" not in low_ln
            and 1 <= len(s) < 8
            and any(ch.isalpha() for ch in s)
        ):
            # Collapse >= 12 consecutive identical short/single-char alpha/CJK lines (skipping blank separators).
            run_end = idx + 1
            matches = 1
            while run_end < n_lines:
                rs = raw_lines[run_end].strip()
                if not rs:
                    run_end += 1
                    continue
                if not in_closed_tbl[run_end] and rs == s:
                    matches += 1
                    run_end += 1
                    continue
                break
            if matches >= 12:
                out_lines.append(ln)
                idx = run_end
                continue
        if len(s) >= 6:
            # Collapse >= 6 consecutive identical non-trivial lines down to 1 copy.
            run_end = idx + 1
            while run_end < n_lines and raw_lines[run_end].strip() == s:
                run_end += 1
            if run_end - idx >= 6:
                seen[s] += 1
                if seen[s] <= 4:
                    out_lines.append(ln)
                idx = run_end
                continue
        if len(s) >= 8:
            seen[s] += 1
            if seen[s] > 4:
                idx += 1
                continue
        out_lines.append(ln)
        idx += 1
    collapsed = _collapse_inline_repeats_linear("\n".join(out_lines))
    return collapsed + ("\n" if md_text.endswith("\n") else "")


def compact_short_list_blocks(md_text: str) -> str:
    blks = [b.strip() for b in md_text.split("\n\n") if b.strip()]
    if len(blks) < 12 or (sum(len(b) for b in blks) / len(blks)) >= 35.0:
        return md_text
    compacted: list[str] = []
    buf: list[str] = []
    for b in blks:
        if b.startswith("#") or "<table" in b.lower() or "$$" in b or len(b) > 55:
            if buf:
                compacted.append("\n".join(buf))
                buf = []
            compacted.append(b)
        else:
            buf.append(b)
    if buf:
        compacted.append("\n".join(buf))
    return "\n\n".join(compacted)


def build_visual_broadsheet_gutter_strips(
    image: Image.Image,
    *,
    min_strips: int = 3,
    max_strips: int = 5,
    max_valley_ink_density: float = 0.03,
) -> list[tuple[int, int, int, int]]:
    """Partition an ultra-high-resolution landscape broadsheet along pure-CPU ink-projection gutters.

    Used strictly as an error-recovery fallback in P1 when Stage-1 hit a repetition loop or
    length truncation and layout under-segmented a multi-column broadsheet below
    ``loop_dense_min_blocks``. Returns ``[]`` if clean low-ink vertical column gutters are not
    present, ensuring zero impact on non-columnar images.
    """
    w, h = image.size
    if w < 1600 or h < 1000 or w < int(h * 1.15):
        return []
    scale = min(1.0, 1200.0 / float(max(w, h)))
    sw = max(64, int(round(w * scale)))
    sh = max(64, int(round(h * scale)))
    gray = image.convert("L")
    try:
        small = gray.resize((sw, sh), Image.Resampling.BILINEAR)
        try:
            arr = np.asarray(small, dtype=np.uint8)
        finally:
            small.close()
    finally:
        gray.close()

    ink = (arr < 210).astype(np.float32)
    row_dens = ink.mean(axis=1)
    y_lo, y_hi = int(0.04 * sh), int(0.22 * sh)
    header_y = 0
    if y_hi > y_lo + 4:
        best_ry = y_lo + int(np.argmin(row_dens[y_lo:y_hi]))
        if float(row_dens[best_ry]) <= 0.015:
            header_y = int(round(best_ry / scale))

    body_ink = ink[int(round(header_y * scale)) :, :]
    if body_ink.shape[0] < 32:
        return []
    col_dens = body_ink.mean(axis=0)
    kernel = np.ones(3, dtype=np.float32) / 3.0
    sm = np.convolve(col_dens, kernel, mode="same")

    n_strips = max(min_strips, min(max_strips, int(round(float(w) / 1400.0))))
    cuts_x: list[int] = []
    rad = max(8, int(round(sw * 0.07)))
    for s in range(1, n_strips):
        center = int(round(sw * float(s) / float(n_strips)))
        lo = max(int(0.06 * sw), center - rad)
        hi = min(int(0.94 * sw), center + rad)
        if hi <= lo:
            return []
        bx = lo + int(np.argmin(sm[lo:hi]))
        if float(sm[bx]) > max_valley_ink_density:
            return []
        x_orig = int(round(bx / scale))
        if cuts_x and x_orig - cuts_x[-1] < int(0.10 * w):
            return []
        cuts_x.append(x_orig)

    if len(cuts_x) < min_strips - 1:
        return []

    strips: list[tuple[int, int, int, int]] = []
    if header_y >= 40:
        strips.append((0, 0, w, min(h, header_y + 10)))
    xs = [0, *cuts_x, w]
    y0_body = max(0, header_y - 6) if header_y >= 40 else 0
    for idx in range(len(xs) - 1):
        sx1 = max(0, xs[idx] - (8 if idx > 0 else 0))
        sx2 = min(w, xs[idx + 1] + (8 if idx + 1 < len(xs) - 1 else 0))
        if sx2 - sx1 >= 120:
            strips.append((sx1, y0_body, sx2, h))
    return strips


def build_d2ro_reading_clusters(
    blocks: Sequence[PPDocLayoutV4Block],
    img_w: int,
    img_h: int,
    *,
    max_w_frac: float = 0.42,
    max_h_frac: float = 0.46,
    max_blocks_per_cluster: int = 24,
) -> list[tuple[tuple[int, int, int, int], list[tuple[int, int, int, int]]]]:
    ordered = sorted((b for b in blocks if b.category in _READING_CATS), key=lambda b: b.reading_order_rank)
    if not ordered:
        return []
    clusters: list[tuple[tuple[int, int, int, int], list[tuple[int, int, int, int]]]] = []
    cur_box: tuple[int, int, int, int] | None = None
    cur_members: list[tuple[int, int, int, int]] = []
    for blk in ordered:
        bb = blk.aabb(img_w, img_h)
        if cur_box is None:
            cur_box, cur_members = bb, [bb]
            continue
        nx1, ny1, nx2, ny2 = min(cur_box[0], bb[0]), min(cur_box[1], bb[1]), max(cur_box[2], bb[2]), max(cur_box[3], bb[3])
        gap_x = max(0, bb[0] - cur_box[2], cur_box[0] - bb[2])
        gap_y = max(0, bb[1] - cur_box[3], cur_box[1] - bb[3])
        if (
            (nx2 - nx1) <= max_w_frac * img_w
            and (ny2 - ny1) <= max_h_frac * img_h
            and len(cur_members) < max_blocks_per_cluster
            and gap_x <= 0.28 * img_w
            and gap_y <= 0.25 * img_h
        ):
            cur_box = (nx1, ny1, nx2, ny2)
            cur_members.append(bb)
        else:
            clusters.append((cur_box, cur_members))
            cur_box, cur_members = bb, [bb]
    if cur_box is not None:
        clusters.append((cur_box, cur_members))
    return clusters


def build_d2ro_table_clusters(
    table_blocks: Sequence[PPDocLayoutV4Block],
    img_w: int,
    img_h: int,
    *,
    max_clusters: int = 24,
) -> list[tuple[int, int, int, int]]:
    ordered = sorted(table_blocks, key=lambda b: b.reading_order_rank)
    boxes = [b.aabb(img_w, img_h) for b in ordered]
    if len(boxes) <= max_clusters:
        return boxes
    clusters: list[list[int]] = []
    for bb in boxes:
        placed = False
        for cl in clusters:
            nx1, ny1, nx2, ny2 = min(cl[0], bb[0]), min(cl[1], bb[1]), max(cl[2], bb[2]), max(cl[3], bb[3])
            if (nx2 - nx1) <= 0.42 * img_w and (ny2 - ny1) <= 0.42 * img_h:
                cl[0], cl[1], cl[2], cl[3] = nx1, ny1, nx2, ny2
                placed = True
                break
        if not placed:
            clusters.append(list(bb))
    return [(c[0], c[1], c[2], c[3]) for c in clusters[:max_clusters]]


_P3B_DISP_FM_RE = re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]")
_P3B_CODE_STRUCT_RE = re.compile(r"\b(?:struct|typedef|class|enum)\b[\s\S]{0,600}\{[\s\S]{1,1200}\}\s*;")
_P3B_CODE_COMMENT_LINE_RE = re.compile(r";[^\n]*(?<!:)//")
_P3B_MCQ_CLOZE_LINE_RE = re.compile(
    r"^\s*\d+\s*[\.．、]?\s*A\s*[\.．、]\s*\S+.*B\s*[\.．、]\s*\S+.*C\s*[\.．、]\s*\S+",
    re.IGNORECASE,
)


def _p3b_slice_violates_formula_lock(replaced_blks: Sequence[str]) -> tuple[bool, int]:
    """Return ``(violates, n_formula_spans)`` if P3b would overwrite display formulas with a table."""
    if not replaced_blks:
        return False, 0
    n_fm_spans = 0
    n_fm_blks = 0
    for blk in replaced_blks:
        s = (blk or "").strip()
        spans = _P3B_DISP_FM_RE.findall(s)
        n_fm_spans += len(spans)
        if spans or (s.startswith("$$") and s.endswith("$$")) or (s.startswith(r"\[") and s.endswith(r"\]")):
            n_fm_blks += 1
    violates = n_fm_spans >= 2 or (n_fm_blks >= 1 and n_fm_blks * 2 >= len(replaced_blks))
    return violates, n_fm_spans


def _p3b_slice_violates_prose_or_code_lock(replaced_blks: Sequence[str]) -> tuple[bool, str]:
    """Return ``(violates, reason)`` if P3b would overwrite a C/code struct or numbered MCQ cloze list."""
    if not replaced_blks:
        return False, ""
    joined = "\n".join((b or "").strip() for b in replaced_blks if (b or "").strip())
    if not joined:
        return False, ""
    if _P3B_CODE_STRUCT_RE.search(joined):
        return True, "reject_p3b_code_block_lock"
    lines = [ln.strip() for ln in joined.splitlines() if ln.strip()]
    if sum(1 for ln in lines if _P3B_CODE_COMMENT_LINE_RE.search(ln)) >= 3:
        return True, "reject_p3b_code_block_lock"
    if sum(1 for ln in lines if _P3B_MCQ_CLOZE_LINE_RE.match(ln)) >= 3:
        return True, "reject_p3b_mcq_cloze_lock"
    return False, ""


def _is_spurious_mcq_cloze_table(tbl_html: str) -> bool:
    """Return True if an HTML table is actually a numbered multiple-choice cloze option list (``>=3`` & ``>=70%`` rows)."""
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", tbl_html, re.IGNORECASE | re.DOTALL)
    if len(rows) < 3:
        return False
    mcq_rows = 0
    for r in rows:
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
            for c in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", r, re.IGNORECASE | re.DOTALL)
        ]
        joined = " ".join(c for c in cells if c)
        if _P3B_MCQ_CLOZE_LINE_RE.match(joined):
            mcq_rows += 1
    return mcq_rows >= 3 and mcq_rows * 10 >= len(rows) * 7


_BBOX_IMG_COORDS_RE = re.compile(
    r'<img\b[^>]*\bsrc=["\']images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.[^"\']+["\'][^>]*/?>',
    re.IGNORECASE,
)
_ISOLATED_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_LATIN_SCRIPT_CHAR_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")
_CJK_DATE_UNIT_SET = frozenset("年月日号期卷")
_DOT_LEADER_TAIL_RE = re.compile(r"(?:\.\s*){6,}$")


def find_img_overlapping_tables(
    md_text: str,
    table_blocks: Sequence[PPDocLayoutV4Block],
    img_w: int,
    img_h: int,
    *,
    min_conf: float = 0.70,
    min_ioa: float = 0.65,
    min_iou: float = 0.45,
) -> list[tuple[re.Match[str], tuple[float, float, float, float], list[PPDocLayoutV4Block]]]:
    """Match ``<img src="images/bbox_..."/>`` tags overlapping high-conf layout table boxes."""
    if not md_text or "images/bbox_" not in md_text or not table_blocks or img_w <= 0 or img_h <= 0:
        return []
    hi_tbls = [b for b in table_blocks if b.category == "table" and b.confidence >= float(min_conf)]
    if not hi_tbls:
        return []
    matches: list[tuple[re.Match[str], tuple[float, float, float, float], list[PPDocLayoutV4Block]]] = []
    for m in _BBOX_IMG_COORDS_RE.finditer(md_text):
        x1, y1, x2, y2 = (int(m.group(i)) for i in range(1, 5))
        if x2 <= x1 or y2 <= y1:
            continue
        img_box = (x1 / 1000.0 * img_w, y1 / 1000.0 * img_h, x2 / 1000.0 * img_w, y2 / 1000.0 * img_h)
        overlapped: list[PPDocLayoutV4Block] = []
        for blk in hi_tbls:
            tb = blk.aabb(img_w, img_h)
            iou, ioa_t_in_i, _ = aabb_iou_and_ioa(tb, img_box)
            if ioa_t_in_i >= float(min_ioa) or iou >= float(min_iou):
                overlapped.append(blk)
        if overlapped:
            overlapped.sort(
                key=lambda b: (int(getattr(b, "reading_order_rank", 9999)), float(b.aabb(img_w, img_h)[1]))
            )
            matches.append((m, img_box, overlapped))
    return matches


def scrub_isolated_cjk_on_latin_page(md_text: str) -> tuple[str, int]:
    """Scrub isolated 1-4 char CJK hallucinations on overwhelmingly Latin/European pages (zero-FP date guard)."""
    if not md_text or not _ISOLATED_CJK_RUN_RE.search(md_text):
        return md_text, 0
    plain = re.sub(r"<[^>]+>", " ", md_text)
    n_latin = len(_LATIN_SCRIPT_CHAR_RE.findall(plain))
    runs = list(_ISOLATED_CJK_RUN_RE.finditer(plain))
    n_cjk = sum(len(m.group(0)) for m in runs)
    if n_latin < 120 or n_cjk == 0 or n_cjk > 12:
        return md_text, 0
    if (n_cjk / float(n_latin + n_cjk)) > 0.015:
        return md_text, 0
    if any(len(m.group(0)) > 4 for m in runs):
        return md_text, 0

    def _scrub_chunk(chunk: str) -> tuple[str, int]:
        removed = 0
        out_parts: list[str] = []
        last = 0
        for m in _ISOLATED_CJK_RUN_RE.finditer(chunk):
            tok = m.group(0)
            st, ed = m.start(), m.end()
            prev_ch = chunk[st - 1] if st > 0 else ""
            next_ch = chunk[ed] if ed < len(chunk) else ""
            # Protect genuine CJK date/unit tokens attached to digits (e.g. `2023年1月1日`, `第3期`)
            if len(tok) == 1 and (
                (tok in _CJK_DATE_UNIT_SET and prev_ch.isdigit()) or (tok == "第" and next_ch.isdigit())
            ):
                continue
            out_parts.append(chunk[last:st])
            need_space = bool(
                prev_ch
                and next_ch
                and _LATIN_SCRIPT_CHAR_RE.match(prev_ch)
                and _LATIN_SCRIPT_CHAR_RE.match(next_ch)
            )
            if need_space:
                out_parts.append(" ")
            last = ed
            removed += 1
        if removed == 0:
            return chunk, 0
        out_parts.append(chunk[last:])
        return "".join(out_parts), removed

    fence_spans = [(m.start(), m.end()) for m in _CODE_FENCE_SPAN_RE.finditer(md_text)]
    if not fence_spans:
        return _scrub_chunk(md_text)
    out: list[str] = []
    total = 0
    cursor = 0
    for st, ed in sorted(fence_spans):
        if cursor < st:
            seg, cnt = _scrub_chunk(md_text[cursor:st])
            out.append(seg)
            total += cnt
        out.append(md_text[st:ed])
        cursor = ed
    if cursor < len(md_text):
        seg, cnt = _scrub_chunk(md_text[cursor:])
        out.append(seg)
        total += cnt
    return ("".join(out), total) if total > 0 else (md_text, 0)


def is_zero_alnum_stage1_output(md_text: str) -> bool:
    """Return True if non-empty Stage-1 output contains zero alphanumeric characters (e.g. ``___``)."""
    if not md_text or not md_text.strip():
        return False
    stripped = BBOX_IMG_RE.sub("", md_text).strip()
    if not stripped:
        return False
    return not any(ch.isalnum() for ch in stripped)


def is_dot_leader_truncated_output(md_text: str, *, max_chars: int = 400) -> bool:
    """Return True if Stage-1 truncated early (`< max_chars`) inside a TOC/index dot-leader run."""
    s = (md_text or "").strip()
    return 0 < len(s) < int(max_chars) and bool(_DOT_LEADER_TAIL_RE.search(s))


def can_run_uzhi_multicol_column_recovery(
    reading_blocks: Sequence[PPDocLayoutV4Block],
    img_w: int,
    img_h: int,
    *,
    min_blocks: int = 2,
    max_blocks: int = 7,
) -> bool:
    """Return True if 2-7 large reading blocks span >=2 distinct columns and >=25% page area."""
    if not (min_blocks <= len(reading_blocks) <= max_blocks) or img_w <= 0 or img_h <= 0:
        return False
    page_area = float(img_w * img_h)
    total_area = 0.0
    x_centers: list[float] = []
    for b in reading_blocks:
        x1, y1, x2, y2 = b.aabb(img_w, img_h)
        total_area += max(0.0, (x2 - x1) * (y2 - y1))
        x_centers.append(0.5 * (x1 + x2))
    if (total_area / page_area) < 0.25:
        return False
    return (max(x_centers) - min(x_centers)) >= 0.25 * float(img_w)


def find_inplace_splice_span(md_text: str, cand_html: str, *, min_jaccard: float = 0.38) -> tuple[int, int, float] | None:
    blocks = md_text.split("\n\n")
    best: tuple[int, int, float] | None = None
    for i in range(len(blocks)):
        for j in range(i + 1, min(len(blocks) + 1, i + 7)):
            seg = blocks[i:j]
            if any("<table" in b.lower() or re.match(r"^\s*#{1,6}\s+", b) for b in seg):
                break
            jacc = _token_f1_and_jaccard("\n\n".join(seg), cand_html)[3]
            if jacc >= min_jaccard and (best is None or jacc > best[2]):
                best = (i, j, jacc)
    return best


def _extract_first_row_cells(tbl_html: str) -> list[str]:
    m_tr = re.search(r"<tr\b[^>]*>(.*?)</tr>", tbl_html, re.IGNORECASE | re.DOTALL)
    if not m_tr:
        return []
    return [
        re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
        for c in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", m_tr.group(1), re.IGNORECASE | re.DOTALL)
    ]


def evaluate_split_table_unify_gate(pass1_tables: Sequence[str], zoom_html: str, z_st: TableGridStats) -> tuple[bool, str]:
    if len(pass1_tables) < 2 or not z_st.valid_html or z_st.is_ragged or z_st.num_rows < 3 or z_st.max_cols < 2:
        return False, "reject_unify_invalid"
    if _has_table_repetition_loop(zoom_html):
        return False, "reject_unify_loop"
    # Never merge two distinct stacked tables that each start with their own full multi-column header
    # sharing identical non-empty column headers (e.g. `(百万元) | 2021A..2025E` + `盈利和估值 | 2021A..2025E`),
    # while still allowing genuinely split single tables whose parts start with colspan section banners.
    for pt_a, pt_b in zip(pass1_tables, pass1_tables[1:], strict=False):
        st_a, st_b = analyze_table_grid(pt_a), analyze_table_grid(pt_b)
        if not (st_a.valid_html and not st_a.is_ragged and st_b.valid_html and not st_b.is_ragged):
            continue
        r0_a, r0_b = _extract_first_row_cells(pt_a), _extract_first_row_cells(pt_b)
        if len(r0_a) >= 3 and len(r0_a) == len(r0_b):
            tail_a, tail_b = r0_a[1:], r0_b[1:]
            nonempty_tail = sum(1 for x in tail_a if x)
            if nonempty_tail >= 2 and tail_a == tail_b and r0_a[0] != r0_b[0]:
                return False, "reject_unify_distinct_repeated_headers"
    combined = "\n".join(pass1_tables)
    _, _, f1, _ = _token_f1_and_jaccard(combined, zoom_html)
    char_pres, p_chars, z_chars = _char_preservation(combined, zoom_html)
    num_pres, p_nums = _numeric_preservation(combined, zoom_html)
    len_ratio = z_chars / float(max(1, p_chars))
    part_recalls = [_token_f1_and_jaccard(pt, zoom_html)[0] for pt in pass1_tables]
    part_rows = [analyze_table_grid(pt).num_rows for pt in pass1_tables]
    if min(part_recalls) < 0.72 or f1 < 0.84 or char_pres < 0.88 or (p_nums >= 4 and num_pres < 0.88):
        return False, "reject_unify_low_preserve"
    if not (0.85 <= len_ratio <= 1.40) or z_st.num_rows < max(part_rows) + 2 or z_st.num_rows < int(round(sum(part_rows) * 0.75)):
        return False, "reject_unify_rows_or_len"
    return True, "accept_split_table_unified"


def are_table_boxes_cleanly_separated(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    *,
    max_iou: float = 0.02,
    min_gap_px: int = 12,
) -> tuple[bool, float, int]:
    """Check whether two pixel AABBs are non-overlapping (`IoU < max_iou`) and cleanly separated (`gap >= min_gap_px`)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    if area_a <= 0 or area_b <= 0:
        return False, 1.0, 0
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = area_a + area_b - inter
    iou = inter / float(max(1, union))
    v_gap = max(by1 - ay2, ay1 - by2)
    h_gap = max(bx1 - ax2, ax1 - bx2)
    sep_gap = max(v_gap, h_gap)
    return (iou < max_iou and sep_gap >= min_gap_px), iou, sep_gap


def is_fluent_upright_cjk_stage1(
    cur_md: str,
    *,
    min_cjk: int = 80,
    min_cjk_ratio: float = 0.60,
) -> tuple[bool, int, float]:
    """Return ``(is_fluent, n_cjk, cjk_ratio)`` when unrotated Stage-1 markdown is already clean fluent CJK.

    Protects upright vertical-column classical CJK pages (``historical_document``) from
    false ``±90°`` deform rotations where a layout deform head mistakes vertical CJK
    columns for ``90°``-rotated horizontal text.
    """
    if not cur_md or not cur_md.strip():
        return False, 0, 0.0
    if has_unclosed_table_html(cur_md) or has_unclosed_display_formula(cur_md):
        return False, 0, 0.0
    is_loop, _ = detect_severe_repetition_loop(cur_md)
    if is_loop:
        return False, 0, 0.0
    non_ws = re.sub(r"\s+", "", cur_md)
    if not non_ws:
        return False, 0, 0.0
    n_cjk = len(_CJK_RE.findall(non_ws))
    ratio = n_cjk / float(len(non_ws))
    return (n_cjk >= min_cjk and ratio >= min_cjk_ratio), n_cjk, ratio


def is_vertical_column_text_layout(
    layout: LayoutPageResult,
    img_w: int,
    img_h: int,
    *,
    min_blocks: int = 3,
    min_median_hw: float = 2.0,
) -> tuple[bool, int, float]:
    """Return ``(is_vertical, n_text_blocks, median_hw)`` for tall vertical-column CJK layouts."""
    if img_w <= 0 or img_h <= 0:
        return False, 0, 0.0
    hws: list[float] = []
    for blk in layout.blocks:
        if blk.category not in ("text", "paragraph_title", "doc_title", "aside_text"):
            continue
        x0, y0, x1, y1 = blk.aabb(img_w, img_h)
        bw = max(1.0, float(x1 - x0))
        bh = max(0.0, float(y1 - y0))
        if bh >= 16.0:
            hws.append(bh / bw)
    if len(hws) < min_blocks:
        return False, len(hws), 0.0
    hws.sort()
    mid = len(hws) // 2
    med_hw = hws[mid] if (len(hws) % 2 == 1) else 0.5 * (hws[mid - 1] + hws[mid])
    return (med_hw >= min_median_hw), len(hws), med_hw


def _html_row_has_full_width_colspan(tr_html: str, mode_cols: int) -> bool:
    """Return True when a ``<tr>`` consists of a single section-banner cell spanning ``>= mode_cols``."""
    if mode_cols < 3:
        return False
    cells = re.findall(r"<t[dh]\b([^>]*)>([\s\S]*?)</t[dh]>", tr_html, re.I)
    if len(cells) != 1:
        return False
    attrs, inner = cells[0]
    m_cs = re.search(r"colspan\s*=\s*['\"]?(\d+)", attrs, re.I)
    if not m_cs:
        return False
    try:
        span = int(m_cs.group(1))
    except ValueError:
        return False
    text = re.sub(r"<[^>]+>", "", inner).strip()
    return span >= mode_cols and bool(text)


def _are_tightly_stacked_equal_width_table_boxes(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    layout: LayoutPageResult,
    img_w: int,
    img_h: int,
    *,
    min_x_iou: float = 0.92,
    max_gap_y_ratio: float = 0.025,
) -> bool:
    """Return True when two table boxes are vertically stacked with identical horizontal span
    and zero intervening non-table layout blocks in the vertical gap between them.
    """
    if img_w <= 0 or img_h <= 0:
        return False
    top, bot = (box_a, box_b) if box_a[1] <= box_b[1] else (box_b, box_a)
    inter_x = max(0, min(top[2], bot[2]) - max(top[0], bot[0]))
    union_x = max(1, max(top[2], bot[2]) - min(top[0], bot[0]))
    if (inter_x / float(union_x)) < min_x_iou:
        return False
    gap_ratio = (bot[1] - top[3]) / float(img_h)
    if not (-0.01 <= gap_ratio <= max_gap_y_ratio):
        return False
    ux0, ux1 = min(top[0], bot[0]), max(top[2], bot[2])
    pad_y = max(2, int(round(0.005 * img_h)))
    for ob in layout.blocks:
        if ob.category == "table":
            continue
        ox0, oy0, ox1, oy1 = ob.aabb(img_w, img_h)
        ocy = 0.5 * (oy0 + oy1)
        if (top[3] - pad_y) <= ocy <= (bot[1] + pad_y):
            o_ix = max(0, min(ox1, ux1) - max(ox0, ux0))
            if o_ix <= 0.10 * union_x:
                continue
            # Ignore low-confidence internal section sub-header echoes overlapping heavily into
            # either table box (e.g. a mid-table banner row tagged as low-conf caption at the
            # top edge of the lower panel), while strictly respecting confident intervening text
            # or caption blocks that sit cleanly between two genuinely separate tables.
            oh = max(1.0, float(oy1 - oy0))
            ov_top = max(0.0, float(min(oy1, top[3]) - max(oy0, top[1]))) / oh
            ov_bot = max(0.0, float(min(oy1, bot[3]) - max(oy0, bot[1]))) / oh
            conf = float(getattr(ob, "confidence", 1.0))
            if conf < 0.60 and (max(ov_top, ov_bot) >= 0.25 or conf < 0.45):
                continue
            return False
    return True


def is_multisection_single_table_pair(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    merged_html: str,
    layout: LayoutPageResult,
    img_w: int,
    img_h: int,
) -> bool:
    """Return True when two stacked equal-width layout boxes correspond to one multi-section
    HTML table (uniform ``mode_cols >= 3`` with an internal full-width ``colspan`` section banner).
    """
    if not _are_tightly_stacked_equal_width_table_boxes(box_a, box_b, layout, img_w, img_h):
        return False
    st = analyze_table_grid(merged_html)
    if not st.valid_html or st.mode_cols < 3 or st.num_rows < 6:
        return False
    trs = re.findall(r"<tr\b[^>]*>[\s\S]*?</tr>", merged_html, re.I)
    return any(_html_row_has_full_width_colspan(tr, st.mode_cols) for tr in trs[2:-1])


def coalesce_uzhi_multisection_stacked_tables(
    cur_md: str,
    pp_tbl_65: Sequence[PPDocLayoutV4Block],
    layout: LayoutPageResult,
    img_w: int,
    img_h: int,
) -> tuple[list[PPDocLayoutV4Block], bool]:
    """Coalesce a tightly-stacked equal-width Uzhi table box pair into one union box for P3a
    when Stage-1 HTML already has two zero-gap consecutive same-width tables both starting with
    a full-width ``colspan`` section header (e.g., two-panel academic tables).
    """
    blks = list(pp_tbl_65)
    matches = list(_TABLE_RE.finditer(cur_md))
    if len(blks) < 2 or len(matches) < 2:
        return blks, False
    has_multisection_pair = False
    for k in range(len(matches) - 1):
        if cur_md[matches[k].end() : matches[k + 1].start()].strip():
            continue
        t_a, t_b = matches[k].group(0), matches[k + 1].group(0)
        st_a, st_b = analyze_table_grid(t_a), analyze_table_grid(t_b)
        if not (st_a.valid_html and st_b.valid_html and st_a.mode_cols >= 3 and st_a.mode_cols == st_b.mode_cols):
            continue
        trs_a = re.findall(r"<tr\b[^>]*>[\s\S]*?</tr>", t_a, re.I)
        trs_b = re.findall(r"<tr\b[^>]*>[\s\S]*?</tr>", t_b, re.I)
        if (
            trs_a
            and trs_b
            and _html_row_has_full_width_colspan(trs_a[0], st_a.mode_cols)
            and _html_row_has_full_width_colspan(trs_b[0], st_b.mode_cols)
        ):
            has_multisection_pair = True
            break
    if not has_multisection_pair:
        return blks, False

    ordered = sorted(blks, key=lambda b: (b.aabb(img_w, img_h)[1], b.aabb(img_w, img_h)[0]))
    merged_out: list[PPDocLayoutV4Block] = []
    used: set[int] = set()
    did_coalesce = False
    for i in range(len(ordered)):
        if i in used:
            continue
        bi = ordered[i]
        box_i = bi.aabb(img_w, img_h)
        merged_j = -1
        for j in range(i + 1, len(ordered)):
            if j in used:
                continue
            box_j = ordered[j].aabb(img_w, img_h)
            if _are_tightly_stacked_equal_width_table_boxes(box_i, box_j, layout, img_w, img_h):
                merged_j = j
                break
        if merged_j >= 0:
            bj = ordered[merged_j]
            box_j = bj.aabb(img_w, img_h)
            ux0, uy0 = float(min(box_i[0], box_j[0])), float(min(box_i[1], box_j[1]))
            ux1, uy1 = float(max(box_i[2], box_j[2])), float(max(box_i[3], box_j[3]))
            merged_out.append(
                PPDocLayoutV4Block(
                    category="table",
                    label=bi.label,
                    confidence=min(float(bi.confidence), float(bj.confidence)),
                    polygon=((ux0, uy0), (ux1, uy0), (ux1, uy1), (ux0, uy1)),
                    reading_order_rank=min(int(bi.reading_order_rank), int(bj.reading_order_rank)),
                )
            )
            used.add(i)
            used.add(merged_j)
            did_coalesce = True
        else:
            merged_out.append(bi)
            used.add(i)
    return (merged_out if did_coalesce else blks), did_coalesce


def evaluate_merged_table_split_gate(
    merged_html: str,
    cand_tbl_1: str,
    cand_tbl_2: str,
    *,
    min_char_recall: float = 0.85,
    min_healthy_char_recall: float = 0.99,
    min_num_recall: float = 0.90,
    max_len_ratio: float = 1.35,
) -> tuple[bool, str]:
    """P3b_merged_table_split gate: split 1 falsely-merged HTML table into 2 cleanly separated tables.

    General zero-GT physical anti-loss invariant:
      - Rejects splitting a healthy, non-ragged ``v1`` table when it exhibits zero internal
        column-count discontinuity or raggedness (``st_m.valid_html and not st_m.is_ragged``
        and ``st1.mode_cols == st2.mode_cols == st_m.mode_cols``), blocking lossy splits of
        healthy multi-panel tables that share a uniform grid.
      - Rejects splitting a healthy/non-ragged ``v1`` table if ``c1 + c2`` loses visible
        characters (``char_rec < min_healthy_char_recall``, default 0.99).
      - Preserves genuine broken/ragged merge rescues at ``min_char_recall=0.85``.
    """
    st_m = analyze_table_grid(merged_html)
    st1 = analyze_table_grid(cand_tbl_1)
    st2 = analyze_table_grid(cand_tbl_2)
    if (
        not st1.valid_html
        or st1.is_ragged
        or st1.num_rows < 2
        or st1.max_cols < 2
        or st1.nonempty_cells < 2
        or _has_table_repetition_loop(cand_tbl_1)
    ):
        return False, "reject_split_cand1_invalid"
    if (
        not st2.valid_html
        or st2.is_ragged
        or st2.num_rows < 2
        or st2.max_cols < 2
        or st2.nonempty_cells < 2
        or _has_table_repetition_loop(cand_tbl_2)
    ):
        return False, "reject_split_cand2_invalid"
    if _token_f1_and_jaccard(cand_tbl_1, cand_tbl_2)[3] >= 0.85:
        return False, "reject_split_duplicate_crops"
    if len(cand_tbl_1) + len(cand_tbl_2) > max_len_ratio * float(max(1, len(merged_html))):
        return False, "reject_split_len_inflation"

    v1_healthy = st_m.valid_html and not st_m.is_ragged
    has_col_discontinuity = (
        (not st_m.valid_html)
        or st_m.is_ragged
        or (st1.mode_cols != st2.mode_cols)
        or (st1.mode_cols != st_m.mode_cols)
        or (st2.mode_cols != st_m.mode_cols)
    )
    if v1_healthy and not has_col_discontinuity:
        return False, "reject_split_healthy_no_col_discontinuity"

    combined = cand_tbl_1 + "\n\n" + cand_tbl_2
    char_rec, _, _ = _char_preservation(merged_html, combined)
    if v1_healthy and char_rec < min_healthy_char_recall:
        return False, "reject_split_healthy_char_loss"
    if char_rec < min_char_recall:
        return False, "reject_split_low_char_recall"
    num_rec, p_nums = _numeric_preservation(merged_html, combined)
    if p_nums >= 1 and num_rec < min_num_recall:
        return False, "reject_split_low_num_recall"
    return True, "accept_merged_table_split"


def evaluate_broadsheet_upgrade_gate(p1_html: str, tile_html: str, p_st: TableGridStats, z_st: TableGridStats) -> tuple[bool, str]:
    if not z_st.valid_html or z_st.is_ragged or z_st.num_rows < 2 or z_st.max_cols < 2 or _has_table_repetition_loop(tile_html):
        return False, "reject_tile_invalid"
    rec, _, f1, _ = _token_f1_and_jaccard(p1_html, tile_html)
    char_pres, p_chars, z_chars = _char_preservation(p1_html, tile_html)
    num_pres, p_nums = _numeric_preservation(p1_html, tile_html)
    len_ratio = z_chars / float(max(1, p_chars))
    if (p_st.rowspan_count + p_st.colspan_count) >= 2 and (z_st.rowspan_count + z_st.colspan_count) == 0 and len_ratio < 1.15:
        return False, "reject_tile_dropped_spans"
    if (not p_st.valid_html or p_st.is_ragged) and f1 >= 0.72 and char_pres >= 0.90 and (p_nums < 4 or num_pres >= 0.88):
        if z_st.num_rows >= p_st.num_rows and z_st.mode_cols >= p_st.mode_cols and z_st.nonempty_cells >= p_st.nonempty_cells:
            return True, "accept_tile_anomaly_fixed"
    cell_gain = z_st.nonempty_cells - p_st.nonempty_cells
    if (
        rec >= 0.90
        and char_pres >= 0.92
        and (p_nums < 4 or num_pres >= 0.90)
        and 1.10 <= len_ratio <= 2.60
        and z_st.num_rows >= p_st.num_rows
        and z_st.mode_cols >= p_st.mode_cols
        and cell_gain >= max(4, int(round(0.15 * max(1, p_st.nonempty_cells))))
    ):
        return True, "accept_broadsheet_truncation_recovered"
    return False, "reject_no_verified_gain"


def _is_prose_trapped_math_body(
    body: str,
    *,
    min_len: int = 350,
    min_cjk: int = 25,
    min_prose_words: int = 35,
) -> bool:
    """Return True when a long ``$$...$$`` block is overwhelmingly natural-language prose."""
    if len(body) < min_len:
        return False
    if len(_CJK_RE.findall(body)) >= min_cjk:
        return True
    no_cmds = re.sub(r"\\[A-Za-z]+", " ", body)
    prose_words = _LATIN_PROSE_WORD_RE.findall(no_cmds)
    if len(prose_words) < min_prose_words:
        return False
    non_ws = re.sub(r"\s+", "", no_cmds)
    if not non_ws:
        return False
    prose_chars = sum(len(w) for w in prose_words)
    math_ops = len(_MATH_OP_RE.findall(body))
    return (prose_chars / float(len(non_ws))) >= 0.55 and (math_ops / float(max(1, len(prose_words)))) < 0.15


def unwrap_prose_trapped_display_math(
    md_text: str,
    pp_fm_count: int,
    *,
    min_len: int = 350,
    min_cjk: int = 25,
    min_prose_words: int = 35,
    extreme_min_len: int = 450,
    extreme_min_cjk: int = 35,
) -> tuple[str, int]:
    """P4: Unwrap long natural-language prose blocks trapped inside ``$$...$$``.

    When ``pp_fm_count == 0``, applies the full prose-trapped heuristic; when
    ``pp_fm_count > 0``, still unwraps extreme CJK prose-trapped blocks
    (``len >= extreme_min_len`` and ``cjk >= extreme_min_cjk``) that cannot be
    valid standalone display formulas.
    """
    if "$$" not in md_text:
        return md_text, 0
    changed = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal changed
        body = m.group(1)
        if pp_fm_count > 0:
            should_unwrap = len(body) >= extreme_min_len and len(_CJK_RE.findall(body)) >= extreme_min_cjk
        else:
            should_unwrap = _is_prose_trapped_math_body(
                body,
                min_len=min_len,
                min_cjk=min_cjk,
                min_prose_words=min_prose_words,
            )
        if should_unwrap:
            changed += 1
            s = body.strip()
            for pat in (r"\\left\s*\\\{", r"\\right\s*\.", r"\\begin\{aligned\*?\}", r"\\end\{aligned\*?\}", r"\\Bigg\]", r"\\Big\]"):
                s = re.sub(pat, " ", s)
            return "\n\n".join(
                c for ln in re.split(r"\\\\", s) if (c := re.sub(r"\s{2,}", " ", re.sub(r"\s*&\s*", " ", re.sub(r"^\s*&\s*", "", ln.strip()))).strip())
            )
        return m.group(0)

    return _DISP_MATH_RE.sub(_repl, md_text), changed


def _is_bare_equation_line(s: str) -> bool:
    if len(s) < 3 or len(s) > 40 or "=" not in s:
        return False
    lhs, _, rhs = s.partition("=")
    if not lhs.strip() or not rhs.strip() or _PROSE_WORD_RE.search(s) or not _BARE_EQ_RE.match(s):
        return False
    return bool(re.search(r"\d", s)) and bool(re.search(r"[a-zA-Z\+\-\*\/×÷]", s))


_WORKSHEET_MC_OPTIONS_RE = re.compile(r"(?:^|\s)[A-D][.．、]\s.*(?:\s|$)[B-D][.．、]\s")
_WORKSHEET_CHOICE_MARK_RE = re.compile(r"[○◯〇□▢]|\\(?:bigcirc|square|Box)\b")
_WORKSHEET_FILL_BLANK_RE = re.compile(
    r"(?:^|[=+\-×÷*/\s{])[(（]\s*(?:\\(?:quad|qquad|enspace|thinspace|hspace\{[^}]*\}|[,;:! ])|_+|\s*)\s*[)）]"
)
_WORKSHEET_RUBRIC_ELLIPSIS_RE = re.compile(r"(?:…{2,}|\.{4,})\s*\d+")
_WORKSHEET_PROOF_STEP_RE = re.compile(r"^(?:\\(?:because|therefore)\b|[∵∴])")
_MATH_ITEM_REL_OP_RE = re.compile(
    r"[=+\-<>^]|\\(?:times|div|pm|mp|le|ge|leq|geq|neq|approx|equiv|sim|sum|int|prod|lim|cdot)\b"
)


def _is_worksheet_exercise_line(s: str) -> bool:
    """Detect worksheet multiple-choice, comparison-circle, fill-in-the-blank, grading-rubric, or proof-step lines."""
    if not s:
        return False
    stripped_math = s.lstrip(" \t$")
    return bool(
        _WORKSHEET_MC_OPTIONS_RE.search(s)
        or _WORKSHEET_CHOICE_MARK_RE.search(s)
        or _WORKSHEET_FILL_BLANK_RE.search(s)
        or _WORKSHEET_RUBRIC_ELLIPSIS_RE.search(s)
        or _WORKSHEET_PROOF_STEP_RE.match(stripped_math)
    )


def _is_standalone_pure_inline_math(line: str) -> bool:
    s_clean = re.sub(r"[,.;，。；]+$", "", line.strip()).strip()
    if not (s_clean.startswith("$") and s_clean.endswith("$")) or s_clean.startswith("$$"):
        return False
    if _is_worksheet_exercise_line(s_clean):
        return False
    inner = s_clean[1:-1].strip()
    if len(inner) < 3 or "$" in inner:
        return False
    no_units = _SHORT_UNIT_TEX_RE.sub(" ", inner)
    if r"\text{" in no_units or r"\mathrm{" in no_units or not _STRONG_MATH_RE.search(no_units):
        return False
    return not bool(_PROSE_TOKEN_RE.search(re.sub(r"\\[A-Za-z]+", " ", no_units)))


def build_table_safe_vertical_bands(
    img_w: int,
    img_h: int,
    table_blocks: Sequence[PPDocLayoutV4Block],
    *,
    n_bands: int = 2,
    overlap_frac: float = 0.04,
    table_pad_px: int = 64,
) -> list[tuple[int, int]]:
    """Build full-width vertical bands ``(y1, y2)`` that never slice any detected table block."""
    n = max(2, int(n_bands))
    tbbs = [b.aabb(img_w, img_h) for b in table_blocks]
    step = img_h / float(n)
    bands: list[tuple[int, int]] = []
    for k in range(n):
        y1 = max(0, int(k * step - overlap_frac * img_h))
        y2 = min(img_h, int((k + 1) * step + overlap_frac * img_h))
        for _bx1, by1, _bx2, by2 in tbbs:
            ymid = 0.5 * (by1 + by2)
            if (k * step <= ymid < (k + 1) * step) or (k == n - 1 and ymid >= (k + 1) * step):
                y1 = min(y1, max(0, by1 - table_pad_px))
                y2 = max(y2, min(img_h, by2 + table_pad_px))
        bands.append((y1, y2))
    return bands


def _crop_context_upscaled(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    *,
    pad_x: int = 36,
    pad_y: int = 48,
    scale_factor: float = 2.0,
    max_pixels: int = 3_500_000,
) -> Image.Image:
    """Context-padded crop with bounded Lanczos upscaling for crisp small-cell table reading."""
    w, h = image.size
    x1 = max(0, bbox[0] - pad_x)
    y1 = max(0, bbox[1] - pad_y)
    x2 = min(w, bbox[2] + pad_x)
    y2 = min(h, bbox[3] + pad_y)
    crop = image.crop((x1, y1, x2, y2))
    cw, ch = crop.size
    if cw * ch <= 0:
        return crop
    if scale_factor > 1.05 and cw * ch < max_pixels:
        eff_scale = min(float(scale_factor), (float(max_pixels) / float(cw * ch)) ** 0.5)
        if eff_scale > 1.05:
            resized = crop.resize(
                (max(28, int(round(cw * eff_scale))), max(28, int(round(ch * eff_scale)))),
                Image.Resampling.LANCZOS,
            )
            crop.close()
            return resized
    elif cw * ch > max_pixels > 0:
        eff_scale = (float(max_pixels) / float(cw * ch)) ** 0.5
        resized = crop.resize(
            (max(28, int(round(cw * eff_scale))), max(28, int(round(ch * eff_scale)))),
            Image.Resampling.LANCZOS,
        )
        crop.close()
        return resized
    return crop


def evaluate_structural_recovery_gate(
    pass1_html: str,
    cand_html: str,
    p_stats: TableGridStats,
    z_stats: TableGridStats,
    *,
    min_char_pres: float = 0.90,
    min_num_pres: float = 0.90,
    min_f1: float = 0.78,
) -> tuple[bool, str]:
    """Strict zero-regression gate: accept only when valid, non-ragged candidate recovers missing grid structure."""
    if not z_stats.valid_html or z_stats.is_ragged or z_stats.num_rows < 2 or z_stats.max_cols < 2:
        return False, "reject_invalid_or_ragged"
    if _has_table_repetition_loop(cand_html):
        return False, "reject_loop"
    rec, _, f1, _ = _token_f1_and_jaccard(pass1_html, cand_html)
    char_pres, p_chars, z_chars = _char_preservation(pass1_html, cand_html)
    num_pres, p_nums = _numeric_preservation(pass1_html, cand_html)
    len_ratio = z_chars / float(max(1, p_chars))
    if rec < 0.90 or char_pres < min_char_pres or (p_nums >= 4 and num_pres < min_num_pres):
        return False, "reject_low_preservation"
    if not (0.90 <= len_ratio <= 2.60):
        return False, "reject_len_drift"
    if z_stats.num_rows < p_stats.num_rows or z_stats.mode_cols < p_stats.mode_cols:
        return False, "reject_grid_shrink"
    if (p_stats.rowspan_count + p_stats.colspan_count) >= 2 and (z_stats.rowspan_count + z_stats.colspan_count) == 0 and len_ratio < 1.15:
        return False, "reject_dropped_spans"
    cell_gain = z_stats.nonempty_cells - p_stats.nonempty_cells
    recovered_cols = z_stats.mode_cols > p_stats.mode_cols
    recovered_rows = z_stats.num_rows > p_stats.num_rows and cell_gain >= 2
    recovered_cells = cell_gain >= max(4, int(round(0.10 * max(1, p_stats.nonempty_cells))))
    if not (recovered_cols or recovered_rows or recovered_cells):
        return False, "reject_no_structural_gain"
    if not recovered_cols and f1 < min(min_f1, 0.78):
        return False, "reject_low_f1"
    return True, "accept_structural_recovery"


def _parse_pure_math_item_line(line: str) -> tuple[str, str] | None:
    """Parse a pure math/algebraic item line (optional leading ``N.`` + ``$...$`` and/or bare algebraic/numeric terms, zero prose)."""
    s = line.strip()
    if not s or "$$" in s:
        return None
    if _is_worksheet_exercise_line(s):
        return None
    prefix = ""
    rest = s
    m_num = _NUM_ITEM_PREFIX_RE.match(s)
    if m_num:
        prefix, rest = m_num.group(1), m_num.group(2).strip()
    if not rest:
        return None
    if "$" in rest:
        remainder = _INLINE_MATH_SPAN_RE.sub(" ", rest)
        if _PROSE_WORD_RE.search(remainder) or re.search(r"[\u4e00-\u9fff]", remainder):
            return None
        n_inl_spans = len(_INLINE_MATH_SPAN_RE.findall(rest))
        merged = re.sub(r"\s{2,}", " ", _INLINE_MATH_SPAN_RE.sub(lambda m: m.group(1).strip(), rest)).strip()
        # Reject unnumbered lists of disconnected values/fractions with zero algebraic or relational operators
        # (e.g. `$\frac{3}{8}$ $\frac{4}{9}$ 0.625 0.5 $\frac{9}{10}$` on elementary math worksheets).
        if (not prefix) and n_inl_spans >= 2 and not _MATH_ITEM_REL_OP_RE.search(merged):
            return None
    else:
        if not prefix or _PROSE_WORD_RE.search(rest) or re.search(r"[\u4e00-\u9fff]", rest):
            return None
        if not re.fullmatch(r"[+\-\d\s.,()/\[\]a-zA-Z\^_{}]+", rest):
            return None
        if not (re.search(r"\d", rest) and re.search(r"[a-zA-Z\^_+\-]", rest)):
            return None
        merged = rest
    if not merged:
        return None
    if _PROSE_TOKEN_RE.search(re.sub(r"\\[A-Za-z]+", " ", _SHORT_UNIT_TEX_RE.sub(" ", merged))):
        return None
    return prefix, merged


def _safe_formula_promotion_line_mask(lines: Sequence[str]) -> list[bool]:
    """Return True only for lines strictly outside existing `$$...$$` and `<table>...</table>` blocks."""
    mask: list[bool] = []
    in_disp = False
    in_tbl = False
    for ln in lines:
        s = ln.strip()
        low = s.lower()
        starts_tbl = "<table" in low
        ends_tbl = "</table>" in low
        if in_tbl:
            mask.append(False)
            if ends_tbl:
                in_tbl = False
            continue
        if starts_tbl:
            mask.append(False)
            if not ends_tbl:
                in_tbl = True
            continue
        n_dd = s.count("$$")
        if in_disp:
            mask.append(False)
            if n_dd % 2 == 1:
                in_disp = False
            continue
        if n_dd > 0:
            mask.append(False)
            if n_dd % 2 == 1:
                in_disp = True
            continue
        mask.append(True)
    return mask


def restore_display_formula_delimiters(
    md_text: str,
    pp_formula_blocks: Sequence[PPDocLayoutV4Block],
    *,
    min_standalone_lines: int = 2,
    pp_max_conf_thresh: float = 0.90,
    math_list_min_pp_blocks: int = 5,
    math_list_min_lines: int = 4,
    partial_min_pp_deficit: int = 4,
    allow_mixed_standalone_fallback: bool = False,
) -> tuple[str, int, str]:
    """P5: Visually-confirmed restoration of collapsed display-formula ``$$...$$`` delimiters.

    Strictly requires visual ``PP-DocLayoutV4`` ``display_formula`` confirmation (never
    mutates Markdown numbered lists or prose without visual layout confirmation).
    Also handles partial display-formula collapse (e.g., pages where VLM emitted
    a few ``$$...$$`` blocks while collapsing dozens of numbered/standalone equations to
    inline ``$...$``) whenever visual ``PP-DocLayoutV4`` confirms at least
    ``partial_min_pp_deficit`` additional ``display_formula`` blocks beyond existing ``$$``.
    """
    if r"\[" in md_text:
        return md_text, 0, "has_display_math"
    n_existing_disp = len(_DISP_MATH_RE.findall(md_text))
    visual_ok = bool(pp_formula_blocks) and max(b.confidence for b in pp_formula_blocks) >= pp_max_conf_thresh
    if not visual_ok:
        # Strict zero-FP fallback for Uzhi-Layout when short textbook equations (e.g. standalone
        # pure inline-math lines + bare algebraic lines like `x=1200`) coexist on a page with
        # zero existing display-math blocks.
        if allow_mixed_standalone_fallback and n_existing_disp == 0:
            lines_fb = md_text.splitlines()
            n_bare_fb = sum(1 for ln in lines_fb if _is_bare_equation_line(ln.strip()))
            n_inl_fb = sum(
                1
                for ln in lines_fb
                if _is_standalone_pure_inline_math(ln)
                and "=" in ln
                and not re.sub(r"[,.;，。；]+$", "", ln.strip()).rstrip("$").rstrip().endswith("=")
            )
            if not (n_inl_fb >= 2 and n_bare_fb >= 1 and (n_inl_fb + n_bare_fb) <= 10):
                return md_text, 0, ("no_pp_formula" if not pp_formula_blocks else "low_pp_formula_conf")
        else:
            return md_text, 0, ("no_pp_formula" if not pp_formula_blocks else "low_pp_formula_conf")

    partial_mode = n_existing_disp > 0
    if partial_mode and len(pp_formula_blocks) < max(int(math_list_min_pp_blocks), n_existing_disp + int(partial_min_pp_deficit)):
        return md_text, 0, "has_display_math"

    lines = md_text.splitlines()
    safe_mask = _safe_formula_promotion_line_mask(lines) if partial_mode else [True] * len(lines)

    # P5a (standalone bare/inline equations): run ONLY when the page has ZERO existing $$ blocks
    # so valid inline fill-in-the-blank lines on pages with existing $$ are never disturbed.
    if not partial_mode:
        n_bare = sum(1 for ln, ok in zip(lines, safe_mask, strict=True) if ok and _is_bare_equation_line(ln.strip()))
        n_inline = sum(1 for ln, ok in zip(lines, safe_mask, strict=True) if ok and _is_standalone_pure_inline_math(ln))
        if (n_bare + n_inline) >= max(1, int(min_standalone_lines)):
            out: list[str] = []
            changed = 0
            for ln, ok in zip(lines, safe_mask, strict=True):
                s = ln.strip()
                if ok and _is_bare_equation_line(s):
                    tex = s.replace("÷", r" \div ").replace("×", r" \times ")
                    out.append(f"$$ {tex} $$")
                    changed += 1
                elif ok and _is_standalone_pure_inline_math(s):
                    sc = re.sub(r"[,.;，。；]+$", "", s).strip()
                    out.append(f"$$ {sc[1:-1].strip()} $$")
                    changed += 1
                else:
                    out.append(ln)
            if changed > 0:
                return "\n".join(out) + ("\n" if md_text.endswith("\n") else ""), changed, f"visual_confirmed(bare={n_bare},inline={n_inline},pp_fm={len(pp_formula_blocks)})"

    if len(pp_formula_blocks) >= max(1, int(math_list_min_pp_blocks)):
        parsed = [_parse_pure_math_item_line(ln) if ok else None for ln, ok in zip(lines, safe_mask, strict=True)]
        n_math_items = sum(1 for item in parsed if item is not None)
        n_numbered_items = sum(1 for item in parsed if item is not None and bool(item[0]))
        min_items_req = max(8, int(math_list_min_lines)) if partial_mode else max(1, int(math_list_min_lines))
        numbered_ok = (not partial_mode) or (n_numbered_items >= 4)
        if n_math_items >= min_items_req and numbered_ok:
            out_list: list[str] = []
            changed = 0
            for ln, item in zip(lines, parsed, strict=True):
                if item is not None:
                    prefix, expr = item
                    out_list.append(f"{prefix}\n\n$$ {expr} $$" if prefix else f"$$ {expr} $$")
                    changed += 1
                else:
                    out_list.append(ln)
            tag = "visual_confirmed_math_list_partial" if partial_mode else "visual_confirmed_math_list"
            return "\n".join(out_list) + ("\n" if md_text.endswith("\n") else ""), changed, f"{tag}(items={n_math_items},pp_fm={len(pp_formula_blocks)})"

    return md_text, 0, "too_few_standalone_math_lines"


def merge_lowres_upscaled_output(
    base_md: str,
    cand_md: str,
    *,
    min_text_ratio: float = 0.96,
    formula_splice_min_sim: float = 0.60,
) -> tuple[str, str, dict[str, Any]]:
    """P6: Safely integrate a 3x-upscaled full-page re-read with anti-loss table/text/bbox-img guards."""
    b_txt = len(re.sub(r"\s+", "", _DISP_MATH_RE.sub(" ", _TABLE_RE.sub(" ", base_md))))
    c_txt = len(re.sub(r"\s+", "", _DISP_MATH_RE.sub(" ", _TABLE_RE.sub(" ", cand_md))))
    txt_ratio = c_txt / float(max(1, b_txt))
    base_tbls = _TABLE_RE.findall(base_md)
    cand_matches = list(_TABLE_RE.finditer(cand_md))
    base_bbox_imgs = len(BBOX_IMG_RE.findall(base_md))
    cand_bbox_imgs = len(BBOX_IMG_RE.findall(cand_md))
    diag: dict[str, Any] = {
        "txt_ratio": round(txt_ratio, 4),
        "tables_kept_base": 0,
        "formulas_spliced": 0,
        "base_bbox_imgs": base_bbox_imgs,
        "cand_bbox_imgs": cand_bbox_imgs,
    }

    if txt_ratio >= min_text_ratio and len(cand_matches) == len(base_tbls) and cand_bbox_imgs >= base_bbox_imgs:
        if not base_tbls:
            return cand_md, "accept_lowres_fullpage_guarded", diag
        pieces, cursor = [], 0
        for idx, m in enumerate(cand_matches):
            b_tbl, c_tbl = base_tbls[idx], m.group(0)
            b_st, c_st = analyze_table_grid(b_tbl), analyze_table_grid(c_tbl)
            keep_base = (
                (b_st.valid_html and not b_st.is_ragged)
                or (not c_st.valid_html)
                or (not b_st.is_ragged and c_st.is_ragged)
                or (c_st.num_rows < b_st.num_rows)
                or (c_st.mode_cols < b_st.mode_cols)
                or (c_st.nonempty_cells < int(round(0.90 * max(1, b_st.nonempty_cells))))
                or ((b_st.rowspan_count + b_st.colspan_count) == 0 and (c_st.rowspan_count + c_st.colspan_count) > 0)
            )
            pieces.extend([cand_md[cursor : m.start()], b_tbl if keep_base else c_tbl])
            diag["tables_kept_base"] += int(keep_base)
            cursor = m.end()
        pieces.append(cand_md[cursor:])
        return "".join(pieces), "accept_lowres_fullpage_guarded", diag

    base_fm = list(_DISP_MATH_RE.finditer(base_md))
    cand_fm = [m.group(1) for m in _DISP_MATH_RE.finditer(cand_md)]
    if not base_fm or not cand_fm:
        return base_md, "reject_lowres_drift_no_formulas", diag
    used, pieces, cursor, spliced = set(), [], 0, 0
    for bm in base_fm:
        bn = re.sub(r"\s+", "", bm.group(1))
        best_i, best_sim = -1, 0.0
        for ci, cb in enumerate(cand_fm):
            if ci in used:
                continue
            cn = re.sub(r"\s+", "", cb)
            if cn and (sim := SequenceMatcher(None, bn, cn).ratio()) > best_sim:
                best_sim, best_i = sim, ci
        pieces.append(base_md[cursor : bm.start()])
        if best_i >= 0 and best_sim >= formula_splice_min_sim and cand_fm[best_i].strip() != bm.group(1).strip():
            used.add(best_i)
            pieces.append(f"$$ {cand_fm[best_i].strip()} $$")
            spliced += 1
        else:
            pieces.append(bm.group(0))
        cursor = bm.end()
    pieces.append(base_md[cursor:])
    diag["formulas_spliced"] = spliced
    return ("".join(pieces), "accept_lowres_formula_only_splice", diag) if spliced > 0 else (base_md, "reject_lowres_no_safe_change", diag)


def flatten_html_table_to_lines(tbl_html: str) -> str:
    lines_out: list[str] = []
    for rh in re.findall(r"<tr\b[^>]*>([\s\S]*?)</tr>", tbl_html, re.I):
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh]\b[^>]*>([\s\S]*?)</t[dh]>", rh, re.I)]
        if ln := " ".join(c for c in cells if c):
            lines_out.append(ln)
    return "\n".join(lines_out)


def _is_spurious_callout_or_prose_box_table(
    tbl_html: str,
    *,
    require_prose_for_1col: bool = False,
) -> bool:
    """Return True when a small HTML ``<table>`` is structurally a callout/email/prose box or MCQ cloze.

    Strictly preserves genuine multi-column borderless data tables (including 2-column
    ``rowspan`` tables) while catching:
      1. MCQ fill-in-the-blank cloze boxes (``_is_spurious_mcq_cloze_table``);
      2. Single-column callout / learning-objective frames (``max_cols <= 1``; when
         ``require_prose_for_1col=True``, requires prose length ``>= 45`` chars without
         stock-ticker arrow markers so compact financial cards stay untouched);
      3. Single-cell-dominant message/email/notice boxes (``max_cols <= 2``, ``num_rows >= 3``,
         ``rowspan_count == 0``, and ``>= 60%`` of rows consisting of a single full-width cell).
    """
    if _is_spurious_mcq_cloze_table(tbl_html):
        return True
    st = analyze_table_grid(tbl_html)
    if not st.valid_html or st.num_rows < 1:
        return False
    if st.max_cols <= 1:
        if require_prose_for_1col:
            plain = re.sub(r"<[^>]+>", " ", tbl_html)
            plain = re.sub(r"\s+", " ", plain).strip()
            if len(plain) < 45 or re.search(r"[↗↘→←]|\.{4,}", plain):
                return False
        return True
    if st.max_cols <= 2 and st.num_rows >= 3 and st.rowspan_count == 0:
        trs = re.findall(r"<tr\b[^>]*>[\s\S]*?</tr>", tbl_html, re.I)
        if trs:
            single_cell_rows = sum(1 for tr in trs if len(re.findall(r"<t[dh]\b", tr, re.I)) == 1)
            if (single_cell_rows / float(len(trs))) >= 0.60:
                return True
    return False


def flatten_zero_table_page_spurious_tables(
    md_text: str,
    pp_blocks: Sequence[PPDocLayoutV4Block],
    *,
    max_rows: int = 15,
    min_table_conf: float = 0.0,
    extra_max_table_conf: float = 0.0,
    require_spurious_structure: bool = False,
    allow_unconditional_structural_callout: bool = False,
) -> tuple[str, int]:
    """P7: Flatten spurious small ``<table>`` blocks when no layout table exceeds ``min_table_conf``."""
    if not pp_blocks or "<table" not in md_text.lower():
        return md_text, 0
    max_tbl_conf = max(
        float(extra_max_table_conf),
        max((b.confidence for b in pp_blocks if b.category == "table"), default=0.0),
    )
    allow_all_small = False
    if min_table_conf > 0.0:
        allow_all_small = max_tbl_conf < min_table_conf
    else:
        if max_tbl_conf > 0.0:
            return md_text, 0
        allow_all_small = True
    n_page_tables = len(_TABLE_RE.findall(md_text))
    changed = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal changed
        tbl = m.group(0)
        if len(re.findall(r"<tr\b", tbl, re.I)) > max_rows:
            return tbl
        if require_spurious_structure:
            if allow_all_small:
                if not _is_spurious_callout_or_prose_box_table(tbl):
                    return tbl
            elif allow_unconditional_structural_callout and n_page_tables <= 2 and max_tbl_conf < 0.85:
                if not _is_spurious_callout_or_prose_box_table(tbl, require_prose_for_1col=True):
                    return tbl
            elif not _is_spurious_mcq_cloze_table(tbl):
                return tbl
        elif not allow_all_small and not _is_spurious_mcq_cloze_table(tbl):
            return tbl
        flat = flatten_html_table_to_lines(tbl)
        if not flat.strip():
            return tbl
        changed += 1
        return flat

    return _TABLE_RE.sub(_repl, md_text), changed


def _balance_unclosed_latex_braces(body: str) -> str:
    """Escape-aware LaTeX brace-stack repair & row-break delimiter whitespace disambiguation (P8b).

    1. Insert a single space between a row-break ``\\\\`` and an immediately following ``{`` or ``(``
       (semantically identical in TeX; prevents mis-lexing ``\\\\{`` / ``\\\\(`` as escaped ``\\{`` / ``\\(``).
    2. Track true unescaped ``{`` / ``}`` depth (skipping ``\\X`` 2-char escapes):
       - Drop 1-2 provably illegal negative-depth stray ``}`` iff exact depth 0 is restored.
       - Close 1-2 genuinely unclosed ``{`` groups before ``\\end{...}`` (or end of block).
    """
    s = _ROWBREAK_DELIM_RE.sub(r"\1 \2", body) if r"\\" in body else body
    depth = 0
    neg_positions: list[int] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            if depth == 0:
                neg_positions.append(i)
            else:
                depth -= 1
        i += 1
    if 1 <= len(neg_positions) <= 2 and depth == 0:
        drop_set = set(neg_positions)
        return "".join(ch for idx, ch in enumerate(s) if idx not in drop_set)
    if len(neg_positions) == 0 and 1 <= depth <= 2:
        stripped = s.rstrip()
        trailing_ws = s[len(stripped) :]
        m_end = re.search(r"(\\end\{[a-zA-Z*]+\})\s*$", stripped)
        if m_end:
            pos = m_end.start(1)
            return stripped[:pos] + ("}" * depth) + stripped[pos:] + trailing_ws
        return stripped + ("}" * depth) + trailing_ws
    return s


def apply_xelatex_formula_hygiene(md_text: str) -> tuple[str, int]:
    """P8: Strip trailing ``\\\\`` before ``\\end{...}`` and apply general P8b brace/rowbreak hygiene."""
    if "$$" not in md_text:
        return md_text, 0
    changed = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal changed
        body = m.group(1)
        new_body = _TRAILING_BS_ENV_RE.sub("", body) if r"\\" in body else body
        if "{" in new_body or "}" in new_body or r"\\" in new_body:
            new_body = _balance_unclosed_latex_braces(new_body)
        if new_body != body:
            changed += 1
            return f"$${new_body}$$"
        return m.group(0)

    return _DISP_MATH_RE.sub(_repl, md_text), changed


def _upscale_crop_if_small(
    im: Image.Image,
    *,
    min_short_side: int = 600,
    max_pixels: int = 4_500_000,
    max_scale: float = 2.5,
) -> Image.Image:
    """Upscale narrow/small table crops cleanly with Lanczos so dense columns remain legible."""
    short = min(im.width, im.height)
    if short >= min_short_side or short <= 0:
        return im
    scale = min(max_scale, float(min_short_side) / float(short))
    px = max(1, im.width * im.height)
    if px * scale * scale > max_pixels > 0:
        scale = (float(max_pixels) / float(px)) ** 0.5
    if scale <= 1.05:
        return im
    return im.resize(
        (max(28, int(round(im.width * scale))), max(28, int(round(im.height * scale)))),
        Image.Resampling.LANCZOS,
    )


def _norm_table_anchor_text(html: str) -> str:
    return re.sub(r"\s+", "", _STRIP_HTML_RE.sub(" ", html or "")).lower()


def is_duplicate_of_sibling_table(
    cand: str,
    orig: str,
    siblings: Sequence[str],
    *,
    dup_threshold: float = 0.72,
    orig_threshold: float = 0.65,
    min_norm_len: int = 10,
) -> bool:
    """Return True iff ``cand`` newly duplicates another sibling table already on the same page."""
    c_norm = _norm_table_anchor_text(cand)
    if len(c_norm) < min_norm_len:
        return False
    o_norm = _norm_table_anchor_text(orig)
    for sib in siblings:
        s_norm = _norm_table_anchor_text(sib)
        if len(s_norm) < min_norm_len:
            continue
        sim_cs = float(SequenceMatcher(None, c_norm[:1200], s_norm[:1200], autojunk=False).ratio())
        if sim_cs >= dup_threshold:
            sim_os = float(SequenceMatcher(None, o_norm[:1200], s_norm[:1200], autojunk=False).ratio())
            if sim_os < orig_threshold:
                return True
    return False


_CONTINUATION_GAP_RE = re.compile(
    r"^[\s\(\[\-\*•·]*(?:continued|cont\.?|table\s+\d+\s*\(?cont\.?\)?|续表?|表\s*\d*\s*\(?续\)?|\d{1,3})[\s\)\]\.\-\*•·]*$",
    re.IGNORECASE,
)


def _p3a_gaps_swallow_section_heading_or_source(
    gaps: Sequence[str],
    unified_table_html: str,
) -> bool:
    """Return True if merging tables across ``gaps`` would destroy a substantive section heading,
    caption, or source note sitting between distinct tables.
    """
    z_norm_tokens = set(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", _strip_html(unified_table_html).lower()))
    for raw_gap in gaps:
        g = raw_gap.strip()
        if not g or _CONTINUATION_GAP_RE.match(g):
            continue
        is_md_heading = g.startswith("#")
        alpha_tokens = re.findall(r"[A-Za-z\u4e00-\u9fff]{2,}", g)
        if not is_md_heading and (len(g) < 12 or len(alpha_tokens) < 2):
            continue
        g_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", g)]
        if not g_tokens:
            continue
        preserved = sum(1 for t in g_tokens if t in z_norm_tokens) / float(len(g_tokens))
        if preserved < 0.70:
            return True
    return False


def _table_alnum_token_set(tbl_html: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9\.\-%]+|[\u4e00-\u9fff]+", _strip_html(tbl_html).lower()))


def _ordered_row_subseq_ratio(small_tbl: str, big_tbl: str, *, min_row_ov: float = 0.70) -> float:
    """Fraction of non-empty rows in ``small_tbl`` matching an ordered token subsequence in ``big_tbl``."""
    rs = [
        toks
        for r in re.findall(r"<tr\b[^>]*>(.*?)</tr>", small_tbl, re.I | re.S)
        if (toks := re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", _strip_html(r).lower()))
    ]
    rb = [
        toks
        for r in re.findall(r"<tr\b[^>]*>(.*?)</tr>", big_tbl, re.I | re.S)
        if (toks := re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", _strip_html(r).lower()))
    ]
    if not rs or not rb:
        return 0.0
    hits = 0
    for i, s in enumerate(rs):
        best = 0.0
        for j in range(max(0, i - 2), min(len(rb), i + 3)):
            sm = SequenceMatcher(None, s, rb[j], autojunk=False)
            ov = sum(b.size for b in sm.get_matching_blocks()) / float(len(s))
            if ov > best:
                best = ov
        if best >= min_row_ov:
            hits += 1
    return hits / float(len(rs))


def detect_shadow_table_hallucination_loop(
    md_text: str,
    *,
    min_tables: int = 3,
    min_rows: int = 8,
    min_tokens: int = 25,
) -> tuple[int, list[tuple[int, int, float]]]:
    """Detect Stage-1 same-page hallucinated shadow/vertical-slice duplicate tables.

    Catches multi-table loop failures where Stage-1 re-emits right-half column slices or
    ordered row-aligned duplicate sub-tables of earlier tables, while rejecting distinct
    numeric puzzle or crossword grids via ordered row-subsequence alignment.
    """
    tbls = _TABLE_RE.findall(md_text)
    if len(tbls) < min_tables:
        return 0, []
    info: list[tuple[int, int, int, int, set[str]]] = []
    for idx, tbl in enumerate(tbls):
        nrows = len(re.findall(r"<tr\b", tbl, re.I))
        ncells = len(re.findall(r"<t[dh]\b", tbl, re.I))
        toks = _table_alnum_token_set(tbl)
        info.append((idx, nrows, ncells, len(tbl), toks))
    shadows: list[tuple[int, int, float]] = []
    for i, nr_i, nc_i, len_i, tk_i in info:
        if nr_i < min_rows or len(tk_i) < min_tokens:
            continue
        for j, nr_j, nc_j, len_j, tk_j in info:
            if i == j or len_j <= len_i:
                continue
            ov = len(tk_i & tk_j) / float(max(1, len(tk_i)))
            is_subset_dup = ov >= 0.85 and abs(nr_i - nr_j) <= 2
            is_vertical_slice_shadow = (
                nr_i >= 12
                and abs(nr_i - nr_j) <= 1
                and ov >= 0.65
                and nc_i <= int(0.70 * nc_j)
            )
            if (is_subset_dup and _ordered_row_subseq_ratio(tbls[i], tbls[j], min_row_ov=0.70) >= 0.70) or (
                is_vertical_slice_shadow and _ordered_row_subseq_ratio(tbls[i], tbls[j], min_row_ov=0.50) >= 0.65
            ):
                shadows.append((i, j, round(ov, 4)))
                break
    return len(shadows), shadows


def detect_broadsheet_silent_table_omission(
    cur_md: str,
    n_layout_blocks: int,
    n_pp_tbl_65: int,
    *,
    min_layout_blocks: int = 50,
    min_pp_tables: int = 8,
) -> tuple[bool, str]:
    """Detect silent column/table omission on ultra-dense multi-table broadsheets.

    Triggers only when layout confirms an ultra-dense broadsheet (>=50 blocks, >=8 high-conf
    tables) and Stage-1 produced strictly fewer tables than detected (silent table drop or
    multi-table column merge). Downstream D2RO cluster recovery is strictly gated on
    monotonic growth (>=1.10x chars AND >=max(pred+3, pp_tbl_65) tables).
    """
    if n_layout_blocks < min_layout_blocks or n_pp_tbl_65 < min_pp_tables:
        return False, ""
    pred_tables = _TABLE_RE.findall(cur_md)
    if len(pred_tables) >= n_pp_tbl_65:
        return False, ""
    if any(len(re.findall(r"<tr\b", t, re.I)) <= 1 for t in pred_tables):
        return True, "stub_1row_table_with_deficit"
    return True, "broadsheet_table_deficit"


def dedup_near_exact_duplicate_tables(
    md_text: str,
    *,
    min_table_chars: int = 200,
    min_rows: int = 4,
    min_tokens: int = 12,
    min_jaccard: float = 0.88,
    min_char_pres: float = 0.88,
    min_len_ratio: float = 0.85,
    min_pp_tables: int = 0,
) -> tuple[str, int]:
    """Drop ultra-high-overlap row-aligned duplicate or strict subset-shadow HTML tables on the same page."""
    matches = list(_TABLE_RE.finditer(md_text))
    if len(matches) < 2:
        return md_text, 0
    kept_tables: list[str] = []
    drop_indices: set[int] = set()
    for idx, m in enumerate(matches):
        tbl = m.group(0)
        is_dup = False
        if len(tbl) >= min_table_chars and tbl.count("<tr") >= min_rows:
            toks = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", _strip_html(tbl).lower())
            if len(toks) >= min_tokens:
                for prev in kept_tables:
                    if len(prev) < int(min_len_ratio * len(tbl)):
                        continue
                    _, _, _, jacc = _token_f1_and_jaccard(tbl, prev)
                    if jacc >= min_jaccard:
                        cp, _, _ = _char_preservation(tbl, prev)
                        if cp >= min_char_pres and _ordered_row_subseq_ratio(tbl, prev) >= 0.75:
                            is_dup = True
                            break
        if is_dup:
            drop_indices.add(idx)
        else:
            kept_tables.append(tbl)
    # Conservative second pass: when remaining tables exceed detected high-conf layout tables,
    # also drop strict same-height (>=12 rows, >=25 unique tokens, >=90% token containment,
    # >=75% ordered row-subsequence alignment) shadow-subset tables.
    if min_pp_tables > 0 and (len(matches) - len(drop_indices)) > min_pp_tables:
        surviving = [idx for idx in range(len(matches)) if idx not in drop_indices]
        meta = {
            idx: (
                len(re.findall(r"<tr\b", matches[idx].group(0), re.I)),
                len(matches[idx].group(0)),
                _table_alnum_token_set(matches[idx].group(0)),
            )
            for idx in surviving
        }
        for idx in surviving:
            if (len(matches) - len(drop_indices)) <= min_pp_tables:
                break
            nr_i, len_i, tk_i = meta[idx]
            if nr_i < 12 or len(tk_i) < 25:
                continue
            for j in surviving:
                if j == idx or j in drop_indices:
                    continue
                nr_j, len_j, tk_j = meta[j]
                if len_j <= len_i or abs(nr_i - nr_j) > 1:
                    continue
                ov = len(tk_i & tk_j) / float(max(1, len(tk_i)))
                if ov >= 0.90 and _ordered_row_subseq_ratio(matches[idx].group(0), matches[j].group(0)) >= 0.75:
                    drop_indices.add(idx)
                    break
    if not drop_indices:
        return md_text, 0
    pieces: list[str] = []
    cursor = 0
    for idx, m in enumerate(matches):
        pieces.append(md_text[cursor : m.start()])
        if idx not in drop_indices:
            pieces.append(m.group(0))
        cursor = m.end()
    pieces.append(md_text[cursor:])
    cleaned = re.sub(r"\n{3,}", "\n\n", "".join(pieces))
    return cleaned, len(drop_indices)


def evaluate_table_upgrade_gate_v4(
    pass1_html: str,
    tile_html: str,
    p_stats: TableGridStats,
    z_stats: TableGridStats,
    *,
    allow_cosmetic_ragged_fix: bool = True,
) -> tuple[bool, str]:
    """Pure-geometry + token/char/numeric conservation gate (G1/G2/G3) for cropped table upgrades."""
    if (
        not z_stats.valid_html
        or z_stats.is_ragged
        or z_stats.num_rows < 2
        or z_stats.max_cols < 2
        or _has_table_repetition_loop(tile_html)
    ):
        return False, "reject_tile_invalid"
    rec, _, f1, _ = _token_f1_and_jaccard(pass1_html, tile_html)
    char_pres, p_chars, z_chars = _char_preservation(pass1_html, tile_html)
    num_pres, p_nums = _numeric_preservation(pass1_html, tile_html)
    len_ratio = z_chars / float(max(1, p_chars))
    if (
        (p_stats.rowspan_count + p_stats.colspan_count) >= 2
        and (z_stats.rowspan_count + z_stats.colspan_count) == 0
        and len_ratio < 1.15
    ):
        return False, "reject_tile_dropped_spans"

    has_struct_gain = (
        (not p_stats.valid_html)
        or (z_stats.num_rows > p_stats.num_rows)
        or (z_stats.mode_cols > p_stats.mode_cols)
        or (z_stats.nonempty_cells > p_stats.nonempty_cells)
    )
    if (
        (not p_stats.valid_html or (p_stats.is_ragged and p_stats.max_cols >= 3))
        and (allow_cosmetic_ragged_fix or has_struct_gain)
        and f1 >= 0.70
        and char_pres >= 0.85
        and (p_nums < 4 or num_pres >= 0.80)
        and z_stats.num_rows >= p_stats.num_rows
        and z_stats.mode_cols >= p_stats.mode_cols
        and z_stats.nonempty_cells >= int(round(0.85 * p_stats.nonempty_cells))
    ):
        return True, "accept_G1_ragged_anomaly_fixed"

    cell_gain = z_stats.nonempty_cells - p_stats.nonempty_cells
    if (
        rec >= 0.85
        and f1 >= 0.40
        and char_pres >= 0.90
        and (p_nums < 4 or num_pres >= 0.88)
        and 1.08 <= len_ratio <= 4.50
        and z_stats.num_rows >= p_stats.num_rows
        and z_stats.mode_cols >= p_stats.mode_cols
        and cell_gain >= max(4, int(round(0.15 * max(1, p_stats.nonempty_cells))))
    ):
        return True, "accept_G2_truncation_recovered"

    if (
        rec >= 0.82
        and f1 >= 0.65
        and char_pres >= 0.88
        and (p_nums < 4 or num_pres >= 0.85)
        and 0.88 <= len_ratio <= 1.40
        and z_stats.num_rows >= p_stats.num_rows
        and z_stats.mode_cols > p_stats.mode_cols
        and z_stats.nonempty_cells >= int(round(1.15 * max(1, p_stats.nonempty_cells)))
    ):
        return True, "accept_G3_merged_cols_split"

    return False, "reject_no_verified_gain"


def _is_crop_vertically_oriented(crop: Image.Image) -> bool:
    """Detect whether a tall table crop is physically rotated 90 degrees (vertical text/rules)."""
    gray_im = crop.convert("L")
    try:
        gray = np.asarray(gray_im)
    finally:
        gray_im.close()
    h, w = gray.shape[:2]
    if h < 40 or w < 24:
        return False
    inv = (gray < 200).astype(np.float32)
    row_std = float(np.std(inv.mean(axis=1)))
    col_std = float(np.std(inv.mean(axis=0)))
    if col_std > 1.15 * max(1e-5, row_std):
        return True
    if cv2 is not None:
        mask = (gray < 180).astype(np.uint8)
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 12), 1))
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 12)))
        lh = float(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kh).sum())
        lv = float(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kv).sum())
        if lv > max(1500.0, 1.35 * lh):
            return True
    return False


def evaluate_rotated_table_upright_gate(
    pass1_html: str,
    upright_html: str,
    p_stats: TableGridStats,
    z_stats: TableGridStats,
) -> tuple[bool, str]:
    """Strict zero-regression conservation gate (R1/R2/R3) for 90°-rotated landscape table upright re-reads."""
    if (
        not z_stats.valid_html
        or z_stats.num_rows < 2
        or z_stats.max_cols < 2
        or _has_table_repetition_loop(upright_html)
    ):
        return False, "reject_upright_invalid"
    _, _, f1, _ = _token_f1_and_jaccard(pass1_html, upright_html)
    char_pres, p_chars, z_chars = _char_preservation(pass1_html, upright_html)
    num_pres, p_nums = _numeric_preservation(pass1_html, upright_html)
    len_ratio = z_chars / float(max(1, p_chars))
    p_spans = p_stats.rowspan_count + p_stats.colspan_count
    z_spans = z_stats.rowspan_count + z_stats.colspan_count

    if p_spans >= 2 and z_spans == 0 and len_ratio < 1.15:
        return False, "reject_upright_dropped_spans"
    if f1 < 0.72 or char_pres < 0.88 or (p_nums >= 4 and num_pres < 0.85):
        return False, "reject_upright_low_conservation"

    if (
        p_stats.is_ragged
        and not z_stats.is_ragged
        and z_stats.num_rows >= p_stats.num_rows
        and z_stats.mode_cols >= p_stats.mode_cols
        and z_stats.nonempty_cells >= int(round(0.92 * p_stats.nonempty_cells))
    ):
        return True, "accept_R1_rotated_ragged_fixed"

    cell_gain = z_stats.nonempty_cells - p_stats.nonempty_cells
    if (
        char_pres >= 0.94
        and (p_nums < 4 or num_pres >= 0.92)
        and z_stats.num_rows >= p_stats.num_rows
        and z_stats.mode_cols >= p_stats.mode_cols
        and cell_gain >= max(10, int(round(0.10 * max(1, p_stats.nonempty_cells))))
        and 1.06 <= len_ratio <= 2.50
    ):
        return True, "accept_R2_rotated_cells_recovered"

    if (
        not z_stats.is_ragged
        and z_stats.num_rows == p_stats.num_rows
        and z_stats.mode_cols == p_stats.mode_cols
        and z_stats.nonempty_cells >= p_stats.nonempty_cells
        and char_pres >= 0.96
        and (p_nums < 4 or num_pres >= 0.94)
        and ((z_spans >= p_spans + 3) or (1.05 <= len_ratio <= 1.35))
    ):
        return True, "accept_R3_rotated_spans_or_text_recovered"

    return False, "reject_upright_no_gain"


def _norm_math_tokens(tex: str) -> str:
    s = re.sub(r"\\(?:left|right|begin\{[^}]+\}|end\{[^}]+\}|quad|qquad|!|,|;|:|\s)+", "", tex or "")
    s = re.sub(r"\\\{|\\\}", "", s)
    s = re.sub(r"[&\{\}\.,;]", "", s)
    return s.strip()


def _crop_formula_block(
    im: Image.Image,
    blk: PPDocLayoutV4Block,
    *,
    pad: int = 16,
    min_short_side: int = 160,
) -> Image.Image:
    x0, y0, x1, y1 = blk.aabb(im.width, im.height)
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(im.width, x1 + pad), min(im.height, y1 + pad)
    crop = im.crop((x0, y0, max(x0 + 8, x1), max(y0 + 8, y1))).convert("RGB")
    padded = ImageOps.expand(crop, border=24, fill=(255, 255, 255))
    crop.close()
    short = min(padded.width, padded.height)
    if 0 < short < min_short_side:
        scale = min(3.0, float(min_short_side) / float(short))
        resized = padded.resize(
            (max(16, int(round(padded.width * scale))), max(16, int(round(padded.height * scale)))),
            Image.Resampling.LANCZOS,
        )
        padded.close()
        return resized
    return padded


def _clean_literal_backslash_n_outside_math(cell_inner: str) -> tuple[str, int]:
    if r"\n" not in cell_inner:
        return cell_inner, 0
    parts = _INLINE_MATH_SPLIT_RE.split(cell_inner)
    total_sub = 0
    last_idx = len(parts) - 1
    for idx in range(0, len(parts), 2):
        cleaned, n = _LIT_NEWLINE_RE.subn(" ", parts[idx])
        if n > 0:
            cleaned = re.sub(r" {2,}", " ", cleaned)
            if idx == 0:
                cleaned = cleaned.lstrip()
            if idx == last_idx:
                cleaned = cleaned.rstrip()
            parts[idx] = cleaned
            total_sub += n
    return "".join(parts), total_sub


def uncollapse_1col_dotleader_table(table_html: str) -> tuple[str, bool]:
    """Split 1-col `'LABEL.....VALUE'` tables into 2-col HTML with `colspan="2"` section headers."""
    trs = _TR_HTML_RE.findall(table_html)
    if len(trs) < 4:
        return table_html, False
    cpr = [_CELL_HTML_RE.findall(tr) for tr in trs]
    if any(len(c) != 1 for c in cpr):
        return table_html, False
    ms = [_DOT_LEADER_ROW_RE.match(_STRIP_HTML_RE.sub("", c[0][2] or "").strip()) for c in cpr]
    if sum(1 for m in ms if m) < max(3, int(0.50 * len(trs))):
        return table_html, False
    ntrs = []
    for c, m in zip(cpr, ms, strict=True):
        tag = c[0][0].lower()
        if m:
            left = (m.group(1).strip() + m.group(2)).strip()
            right = m.group(3).strip()
            ntrs.append(f"<tr><{tag}>{left}</{tag}><{tag}>{right}</{tag}></tr>")
        else:
            ntrs.append(f'<tr><{tag} colspan="2">{c[0][2].strip()}</{tag}></tr>')
    return "<table>" + "".join(ntrs) + "</table>", True


def repair_jagged_1cell_section_colspan(table_html: str) -> tuple[str, bool]:
    """Promote jagged 1-cell section-divider rows to `colspan=modal_c` (strict 2-valued widths, no rowspan)."""
    trs = _TR_HTML_RE.findall(table_html)
    if len(trs) < 4 or re.search(r"rowspan\s*=", table_html, re.I):
        return table_html, False
    parsed = []
    for tr in trs:
        cells = _CELL_HTML_RE.findall(tr)
        w = 0
        for _, attrs, _ in cells:
            m_cs = _COLSPAN_ATTR_RE.search(attrs)
            w += int(m_cs.group(1)) if m_cs else 1
        parsed.append((tr, cells, w))
    widths = [w for _, _, w in parsed]
    mc = max(widths) if widths else 0
    if mc < 2:
        return table_html, False
    if not all(w == mc or (len(c) == 1 and w == 1) for _, c, w in parsed):
        return table_html, False
    n_single = sum(1 for w in widths if w == 1)
    n_modal = sum(1 for w in widths if w == mc)
    if n_single == 0 or n_modal / float(len(widths)) < 0.45:
        return table_html, False
    ntrs = []
    for tr, cells, w in parsed:
        if len(cells) == 1 and w == 1:
            tag, _, inner = cells[0]
            ntrs.append(f'<tr><{tag} colspan="{mc}">{inner}</{tag}></tr>')
        else:
            ntrs.append(f"<tr>{tr}</tr>")
    return "<table>" + "".join(ntrs) + "</table>", True


def unstack_1row_short_br_table(table_html: str) -> tuple[str, bool]:
    """Unstack a 1-row >=3-col table where every cell has 2-3 short <=20-char `<br>` lines."""
    trs = _TR_HTML_RE.findall(table_html)
    if len(trs) != 1:
        return table_html, False
    cells = _CELL_HTML_RE.findall(trs[0])
    if len(cells) < 3:
        return table_html, False
    parts = [[p.strip() for p in re.split(r"<br\s*/?>", c[2], flags=re.I) if p.strip()] for c in cells]
    if not all(2 <= len(ps) <= 3 for ps in parts):
        return table_html, False
    if max(len(p) for ps in parts for p in ps) > 20:
        return table_html, False
    r0 = "".join(f"<td>{ps[0]}</td>" for ps in parts)
    r1 = "".join(f"<td>{''.join(ps[1:])}</td>" for ps in parts)
    return f"<table><tr>{r0}</tr><tr>{r1}</tr></table>", True


def _normalize_checkbox_in_cell(cell_inner: str) -> tuple[str, bool]:
    if "☐" not in cell_inner and "☑" not in cell_inner:
        return cell_inner, False
    parts = _INLINE_MATH_SPLIT_RE.split(cell_inner)
    changed = False
    for idx, part in enumerate(parts):
        if "☐" not in part and "☑" not in part:
            continue
        if idx % 2 == 0:
            nxt = part.replace("☐", r"$\square$").replace("☑", r"$\surd$")
        else:
            nxt = part.replace("☐", r"\square ").replace("☑", r"\surd ")
        if nxt != part:
            parts[idx] = nxt
            changed = True
    return "".join(parts), changed


def convert_cell_bullet_br_to_ul(table_html: str) -> tuple[str, bool]:
    """Convert `'• item1<br>• item2'` inside `<td>`/`<th>` into semantic `<ul><li>...</li></ul>`."""
    if "•" not in table_html:
        return table_html, False

    def _repl(m: re.Match[str]) -> str:
        items = [x.strip().lstrip("•").strip() for x in re.split(r"<br\s*/?>", m.group(3), flags=re.I) if x.strip()]
        if not items:
            return m.group(0)
        return (
            f"<{m.group(1)}{m.group(2)}><ul>"
            + "".join(f"<li>{it}</li>" for it in items)
            + f"</ul></{m.group(1)}>"
        )

    out = _BULLET_TD_HTML_RE.sub(_repl, table_html)
    return out, (out != table_html)


def repair_ragged_1cell_colspan_underflow(table_html: str) -> tuple[str, bool]:
    """In ragged HTML tables (modal width >= 3), widen 1-cell section-divider rows with colspan < modal_cols."""
    tr_matches = list(re.finditer(r"<tr\b[^>]*>(.*?)</tr>", table_html, re.I | re.S))
    if len(tr_matches) < 3:
        return table_html, False
    parser = _TableHTMLAnalyzer()
    try:
        parser.feed(table_html)
    except Exception:
        return table_html, False
    if len(parser.rows) != len(tr_matches):
        return table_html, False
    active: dict[int, int] = {}
    widths: list[int] = []
    row_active_counts: list[int] = []
    for row in parser.rows:
        row_active_counts.append(sum(1 for v in active.values() if v > 0))
        col = 0
        for rs, cs, _ in row:
            while active.get(col, 0) > 0:
                col += 1
            for offset in range(cs):
                if rs > 1:
                    active[col + offset] = max(active.get(col + offset, 0), rs)
            col += cs
        while active.get(col, 0) > 0:
            col += 1
        widths.append(col)
        for k in list(active):
            active[k] -= 1
            if active[k] <= 0:
                del active[k]
    if len(set(widths)) <= 1:
        return table_html, False
    modal_cols = collections.Counter(widths).most_common(1)[0][0]
    if modal_cols < 3:
        return table_html, False
    pieces: list[str] = []
    cursor = 0
    changed = False
    for m, row, ac in zip(tr_matches, parser.rows, row_active_counts, strict=True):
        pieces.append(table_html[cursor : m.start()])
        tr_s = m.group(0)
        if ac == 0 and len(row) == 1 and row[0][0] == 1 and 1 <= row[0][1] < modal_cols:
            if re.search(r"colspan\s*=", tr_s, re.I):
                tr_s = re.sub(
                    r'colspan\s*=\s*["\']?\d+["\']?',
                    f'colspan="{modal_cols}"',
                    tr_s,
                    count=1,
                    flags=re.I,
                )
            else:
                tr_s = re.sub(
                    r"<(t[dh])\b",
                    rf'<\1 colspan="{modal_cols}"',
                    tr_s,
                    count=1,
                    flags=re.I,
                )
            changed = True
        pieces.append(tr_s)
        cursor = m.end()
    pieces.append(table_html[cursor:])
    return ("".join(pieces), True) if changed else (table_html, False)


def clean_html_table_hygiene(table_html: str) -> tuple[str, list[str]]:
    """Apply strictly general, 100%-idempotent structural HTML table hygiene without altering math spacing."""
    tbl = table_html
    rules: list[str] = []
    if "images/bbox_" in tbl:
        tbl2, n_img = _BBOX_IMG_TAG_RE.subn("", tbl)
        if n_img > 0:
            tbl = tbl2
            rules.append("strip_inline_bbox_img")
    if r"\n" in tbl:
        cell_subs = 0

        def _repl_td(m: re.Match[str]) -> str:
            nonlocal cell_subs
            cleaned, n = _clean_literal_backslash_n_outside_math(m.group(2))
            cell_subs += n
            return f"{m.group(1)}{cleaned}{m.group(3)}"

        tbl = _TD_TAG_RE.sub(_repl_td, tbl)
        if cell_subs > 0:
            rules.append("literal_backslash_n")

    tbl, ok = uncollapse_1col_dotleader_table(tbl)
    if ok:
        rules.append("uncollapse_1col_dotleader")
    tbl, ok = repair_jagged_1cell_section_colspan(tbl)
    if ok:
        rules.append("repair_jagged_1cell_colspan")
    tbl, ok = repair_ragged_1cell_colspan_underflow(tbl)
    if ok:
        rules.append("repair_ragged_1cell_colspan_underflow")
    tbl, ok = unstack_1row_short_br_table(tbl)
    if ok:
        rules.append("unstack_1row_short_br")
    if "☐" in tbl or "☑" in tbl:
        cb_changed = False

        def _repl_cb(m: re.Match[str]) -> str:
            nonlocal cb_changed
            nxt, ch = _normalize_checkbox_in_cell(m.group(2))
            if ch:
                cb_changed = True
            return f"{m.group(1)}{nxt}{m.group(3)}"

        tbl = _TD_TAG_RE.sub(_repl_cb, tbl)
        if cb_changed:
            rules.append("normalize_checkbox")
    tbl, ok = convert_cell_bullet_br_to_ul(tbl)
    if ok:
        rules.append("cell_bullet_to_ul")
    if "–" in tbl or "—" in tbl:
        dash_changed = False

        def _repl_dash(m: re.Match[str]) -> str:
            nonlocal dash_changed
            parts = _INLINE_MATH_SPLIT_RE.split(m.group(2))
            for idx in range(0, len(parts), 2):
                nxt, n_sub = _NUMERIC_ENDASH_RE.subn("-", parts[idx])
                if n_sub > 0:
                    parts[idx] = nxt
                    dash_changed = True
            return f"{m.group(1)}{''.join(parts)}{m.group(3)}"

        tbl = _TD_TAG_RE.sub(_repl_dash, tbl)
        if dash_changed:
            rules.append("numeric_endash_norm")
    if "\u2212" in tbl:
        minus_changed = False

        def _repl_minus(m: re.Match[str]) -> str:
            nonlocal minus_changed
            parts = _INLINE_MATH_SPLIT_RE.split(m.group(2))
            for idx in range(0, len(parts), 2):
                if "\u2212" in parts[idx]:
                    parts[idx] = parts[idx].replace("\u2212", "-")
                    minus_changed = True
            return f"{m.group(1)}{''.join(parts)}{m.group(3)}"

        tbl = _TD_TAG_RE.sub(_repl_minus, tbl)
        if minus_changed:
            rules.append("unicode_minus_norm")

    # General audit-preserving cell text & inline-math hygiene (never mutates digit colons/values)
    cell_norm_changed = False
    _cjk_digit_re = re.compile(r"([\u4e00-\u9fff\u3400-\u4dbf])[ \t]+(?=[0-9])")
    _dbl_space_re = re.compile(r"[ \t]{2,}")
    _dbl_script_brace_re = re.compile(r"([_^])\{\{([A-Za-z0-9+\-,]+)\}\}")
    _nested_font_re = re.compile(
        r"(\\(?:mathrm|mathbf|mathsf|mathtt|mathit|mathnormal|mathcal|mathbb|mathfrak))\{\{+([A-Za-z0-9]+)\}\}+"
    )
    _bare_script_re = re.compile(r"(?<!\\)([_^])([A-Za-z0-9])(?![A-Za-z0-9{])")
    _thousands_brace_re = re.compile(
        r"(?<![_^\\A-Za-z}])\{([0-9]{1,3})\}(?=(?:,\{[0-9]{3}\})+)|(?<=,)\{([0-9]{3})\}"
    )

    def _repl_cell_hygiene(m: re.Match[str]) -> str:
        nonlocal cell_norm_changed
        inner = m.group(2)
        if not inner:
            return m.group(0)
        parts = _INLINE_MATH_SPLIT_RE.split(inner)
        local_changed = False
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                p2 = _dbl_script_brace_re.sub(r"\1{\2}", part)
                p2 = _nested_font_re.sub(r"\1{\2}", p2)
                if r"\text" not in p2 and r"\mathrm" not in p2:
                    p2 = _bare_script_re.sub(r"\1{\2}", p2)
                if "{" in p2 and "," in p2:
                    p2 = _thousands_brace_re.sub(lambda mm: mm.group(1) or mm.group(2) or "", p2)
                if p2 != part:
                    parts[idx] = p2
                    local_changed = True
            else:
                p2 = _cjk_digit_re.sub(r"\1", part)
                p2 = _dbl_space_re.sub(" ", p2)
                if "{" in p2 and "," in p2:
                    p2 = _thousands_brace_re.sub(lambda mm: mm.group(1) or mm.group(2) or "", p2)
                if p2 != part:
                    parts[idx] = p2
                    local_changed = True
        if local_changed:
            cell_norm_changed = True
            return f"{m.group(1)}{''.join(parts)}{m.group(3)}"
        return m.group(0)

    tbl = _TD_TAG_RE.sub(_repl_cell_hygiene, tbl)
    if cell_norm_changed:
        rules.append("cell_text_math_hygiene")
    return tbl, rules


def apply_table_html_hygiene(md_text: str) -> tuple[str, int]:
    """P9: Clean structural HTML table hygiene outside fenced code blocks (0.00% prose/math regression)."""
    if not md_text or "<table" not in md_text.lower():
        return md_text, 0
    fence_spans = [(m.start(), m.end()) for m in _CODE_FENCE_SPAN_RE.finditer(md_text)]
    changed = 0

    def _in_fence(pos: int) -> bool:
        return any(s <= pos < e for s, e in fence_spans)

    def _repl_tbl(m: re.Match[str]) -> str:
        nonlocal changed
        if _in_fence(m.start()):
            return m.group(0)
        cleaned, rules = clean_html_table_hygiene(m.group(0))
        if rules and cleaned != m.group(0):
            changed += 1
            return cleaned
        return m.group(0)

    return _TABLE_RE.sub(_repl_tbl, md_text), changed


def _protected_non_prose_spans(md_text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pat in (_CODE_FENCE_SPAN_RE, _TABLE_RE, _DISP_ANY_RE):
        for m in pat.finditer(md_text):
            spans.append((m.start(), m.end()))
    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for st, ed in spans[1:]:
        prev_st, prev_ed = merged[-1]
        if st <= prev_ed:
            merged[-1] = (prev_st, max(prev_ed, ed))
        else:
            merged.append((st, ed))
    return merged


def _transform_prose_segments(
    md_text: str,
    fn: Callable[[str], tuple[str, int]],
) -> tuple[str, int]:
    spans = _protected_non_prose_spans(md_text)
    if not spans:
        return fn(md_text)
    out: list[str] = []
    total = 0
    cursor = 0
    for st, ed in spans:
        if cursor < st:
            seg, cnt = fn(md_text[cursor:st])
            out.append(seg)
            total += cnt
        out.append(md_text[st:ed])
        cursor = ed
    if cursor < len(md_text):
        seg, cnt = fn(md_text[cursor:])
        out.append(seg)
        total += cnt
    return "".join(out), total


def strip_bbox_img_tags(md_text: str) -> tuple[str, int]:
    """Strip ``<img src="images/bbox_..." />`` figure placeholders outside code fences."""
    if not md_text or "images/bbox_" not in md_text:
        return md_text, 0
    fence_spans = [(m.start(), m.end()) for m in _CODE_FENCE_SPAN_RE.finditer(md_text)]

    def _strip_chunk(chunk: str) -> tuple[str, int]:
        cleaned, n_sub = BBOX_IMG_RE.subn("", chunk)
        if n_sub == 0:
            return chunk, 0
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned, n_sub

    if not fence_spans:
        res, n = _strip_chunk(md_text)
        res_clean = res.strip("\n")
        if not res_clean.strip():
            return md_text.strip("\n"), 0
        return res_clean, n

    out: list[str] = []
    total = 0
    cursor = 0
    for st, ed in sorted(fence_spans):
        if cursor < st:
            seg, cnt = _strip_chunk(md_text[cursor:st])
            out.append(seg)
            total += cnt
        out.append(md_text[st:ed])
        cursor = ed
    if cursor < len(md_text):
        seg, cnt = _strip_chunk(md_text[cursor:])
        out.append(seg)
        total += cnt
    if total == 0:
        return md_text, 0
    res_clean = re.sub(r"\n{3,}", "\n\n", "".join(out)).strip("\n")
    if not res_clean.strip():
        return md_text.strip("\n"), 0
    return res_clean, total


def promote_standalone_plaintext_div_equations(md_text: str) -> tuple[str, int]:
    """Promote standalone blank-line plaintext equations containing ``=`` and ``÷`` to ``$$ ... $$``."""
    if not md_text or "÷" not in md_text or "=" not in md_text:
        return md_text, 0

    def _promote_prose(prose: str) -> tuple[str, int]:
        if "÷" not in prose or "=" not in prose:
            return prose, 0
        parts = re.split(r"(\n\s*\n)", prose)
        promoted = 0
        out_parts: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                out_parts.append(part)
                continue
            s = part.strip()
            if (
                s
                and "\n" not in s
                and 4 <= len(s) <= 120
                and "$" not in s
                and "<table" not in s.lower()
                and not s.startswith(("#", "|", "<", "```"))
                and "=" in s
                and "÷" in s
                and not s.endswith("=")
                and not _PLAIN_EQ_FORBIDDEN_PUNCT_RE.search(s)
                and not _PLAIN_EQ_LIST_PREFIX_RE.match(s)
            ):
                lhs, rhs = s.split("=", 1)
                if len(lhs.strip()) >= 1 and len(rhs.strip()) >= 2:
                    latex = re.sub(r"\s{2,}", " ", s.replace("÷", r" \div ").replace("×", r" \times ")).strip()
                    lead_ws = part[: len(part) - len(part.lstrip())]
                    trail_ws = part[len(part.rstrip()) :]
                    out_parts.append(f"{lead_ws}$$ {latex} $${trail_ws}")
                    promoted += 1
                    continue
            out_parts.append(part)
        return "".join(out_parts), promoted

    return _transform_prose_segments(md_text, _promote_prose)


def apply_inline_math_symbol_hygiene(md_text: str) -> tuple[str, int]:
    """Normalize ``\\Box`` -> ``\\square``, ``^{\\prime}`` -> ``'``, and ``∴/∵`` inside inline ``$...$``."""
    if not md_text or "$" not in md_text:
        return md_text, 0
    if (
        (r"\Box" not in md_text)
        and ("∴" not in md_text)
        and ("∵" not in md_text)
        and (r"\prime" not in md_text)
    ):
        return md_text, 0

    def _clean_prose(prose: str) -> tuple[str, int]:
        if "$" not in prose:
            return prose, 0
        fixed = 0

        def _repl_logic(m: re.Match[str]) -> str:
            nonlocal fixed
            cmd = r"\therefore" if m.group(2) == "∴" else r"\because"
            fixed += 1
            return f"{m.group(1)}${cmd} {m.group(3).strip()}$"

        out = _LEADING_LOGIC_SYM_MATH_RE.sub(_repl_logic, prose)

        def _repl_inline(m: re.Match[str]) -> str:
            nonlocal fixed
            s = m.group(1)
            nxt = _INLINE_BOX_CMD_RE.sub(r"\\square", s)
            if "∴" in nxt or "∵" in nxt:
                nxt = nxt.replace("∴", r"\therefore ").replace("∵", r"\because ")
            if r"\prime" in nxt:
                nxt = re.sub(
                    r"(?<=[A-Za-z0-9)\]}])\s*\^\s*\{\s*((?:\\prime\s*){1,4})\}(?!\s*\^)",
                    lambda pm: "'" * pm.group(1).count(r"\prime"),
                    nxt,
                )
            if nxt != s:
                fixed += 1
                return f"${nxt}$"
            return m.group(0)

        out = _STRICT_INLINE_EQ_RE.sub(_repl_inline, out)
        return out, fixed

    return _transform_prose_segments(md_text, _clean_prose)


def _is_short_plain_block(block: str, max_chars: int = 70) -> bool:
    s = block.strip()
    if not s or len(s) > max_chars or "\n" in s:
        return False
    low = s.lower()
    if s.startswith(("#", "$$", r"\[", "```", "~~~", ">", "|")):
        return False
    return not ("<table" in low or "</table" in low or "<img" in low)


def consolidate_short_line_blocks(
    md_text: str,
    *,
    min_blocks: int = 120,
    min_short_ratio: float = 0.72,
    min_max_run: int = 35,
    max_line_chars: int = 70,
    min_run_len: int = 8,
    chunk_size: int = 16,
    large_page_min_blocks: int = 400,
    large_page_chunk_size: int = 28,
) -> tuple[str, int]:
    """Consolidate dense runs of short single-line ``\\n\\n`` directory/index blocks into ``\\n`` chunks.

    100% general, zero-leakage, idempotent, and strictly preserves headings, tables, display
    formulas, code fences, and normal multi-sentence pages.
    """
    if not md_text or "\n\n" not in md_text:
        return md_text, 0
    blocks = [b for b in md_text.split("\n\n") if b.strip()]
    n_blocks = len(blocks)
    if n_blocks < min_blocks:
        return md_text, 0

    flags = [_is_short_plain_block(b, max_line_chars) for b in blocks]
    short_ratio = sum(flags) / float(n_blocks)
    max_run = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        if cur > max_run:
            max_run = cur
    if short_ratio < min_short_ratio and max_run < min_max_run:
        return md_text, 0

    is_large_page = n_blocks >= large_page_min_blocks
    eff_chunk = max(chunk_size, large_page_chunk_size) if is_large_page else chunk_size
    eff_min_run = 2 if is_large_page else min_run_len

    out_blocks: list[str] = []
    i = 0
    merged_runs = 0
    while i < n_blocks:
        if flags[i]:
            j = i
            while j < n_blocks and flags[j]:
                j += 1
            if (j - i) >= eff_min_run:
                merged_runs += 1
                if is_large_page:
                    cur_chunk: list[str] = []
                    for k in range(i, j):
                        blk_s = blocks[k].strip()
                        if len(cur_chunk) >= 4 and (
                            len(cur_chunk) >= eff_chunk or bool(_SHORT_SUBHEADING_RE.match(blk_s))
                        ):
                            out_blocks.append("\n".join(cur_chunk))
                            cur_chunk = [blk_s]
                        else:
                            cur_chunk.append(blk_s)
                    if cur_chunk:
                        out_blocks.append("\n".join(cur_chunk))
                else:
                    for k in range(i, j, eff_chunk):
                        out_blocks.append("\n".join(b.strip() for b in blocks[k : min(j, k + eff_chunk)]))
            else:
                out_blocks.extend(blocks[i:j])
            i = j
        else:
            out_blocks.append(blocks[i])
            i += 1

    if merged_runs == 0:
        return md_text, 0
    return "\n\n".join(out_blocks), max(0, n_blocks - len(out_blocks))


def is_bad_stage1_output(
    md_text: str,
    finish_reason: str = "",
    *,
    min_chars: int = 2000,
    min_line_repeats: int = 12,
    min_tail_ngram_repeats: int = 15,
) -> tuple[bool, str]:
    """Return ``(is_bad, reason)`` for empty, truncated, looping, or unclosed-table Stage-1 output."""
    if not md_text or not md_text.strip():
        return True, "empty"
    if finish_reason in TRUNCATED_FINISH_REASONS:
        return True, ("loop_aborted" if finish_reason == "loop_abort" else "length_truncated")
    is_loop, _ = detect_severe_repetition_loop(
        md_text,
        min_chars=min_chars,
        min_line_repeats=min_line_repeats,
        min_tail_ngram_repeats=min_tail_ngram_repeats,
    )
    if is_loop:
        return True, "repetition_loop"
    if has_unclosed_table_html(md_text):
        return True, "unclosed_table_html"
    if has_unclosed_display_formula(md_text):
        return True, "unclosed_display_formula"
    return False, "ok"


@dataclass(frozen=True)
class MarkdownBlock:
    """Lightweight structured Markdown segment (text or HTML table)."""

    category: str
    bbox_norm: tuple[float, float, float, float]
    reading_order: int
    content: str


def markdown_to_layout_blocks(md_text: str) -> list[MarkdownBlock]:
    """Split full-page Markdown into structured ``MarkdownBlock`` segments."""
    if not md_text or not md_text.strip():
        return []
    blocks: list[MarkdownBlock] = []
    cursor = 0
    order = 0
    for m in _TABLE_RE.finditer(md_text):
        pre = md_text[cursor : m.start()].strip()
        if pre:
            blocks.append(MarkdownBlock("text", (0.0, 0.0, 1.0, 1.0), order, pre))
            order += 1
        blocks.append(MarkdownBlock("table", (0.0, 0.0, 1.0, 1.0), order, m.group(0).strip()))
        order += 1
        cursor = m.end()
    tail = md_text[cursor:].strip()
    if tail:
        blocks.append(MarkdownBlock("text", (0.0, 0.0, 1.0, 1.0), order, tail))
    return blocks


class _PageBudgetExhaustedError(RuntimeError):
    """Raised internally when a page exhausts its per-page wall-clock or recovery-call budget."""


@dataclass
class _PageBudget:
    """Per-page async-isolated wall-clock and recovery-call budget."""

    deadline: float
    max_calls: int
    used_calls: int = 0
    external_calls: int = 0

    def remaining_sec(self) -> float:
        return self.deadline - time.perf_counter()

    @property
    def total_calls(self) -> int:
        return self.used_calls + self.external_calls

    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.total_calls)

    def try_consume(self) -> float:
        rem = self.remaining_sec()
        if rem <= 0.05 or self.total_calls >= self.max_calls:
            raise _PageBudgetExhaustedError("page_budget_exhausted")
        self.used_calls += 1
        return rem


def _vlm_callable_accepts_sampling(vlm_fn: Any) -> bool:
    try:
        params = inspect.signature(vlm_fn).parameters
        return (
            ("temperature" in params and "top_p" in params)
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        )
    except (TypeError, ValueError):
        return False


_ACTIVE_PAGE_BUDGET: contextvars.ContextVar[_PageBudget | None] = contextvars.ContextVar(
    "_uzhi_luma_active_page_budget", default=None
)


class _BudgetedVlmStr(str):
    """Lightweight ``str`` carrying ``finish_reason`` for safe single-value callers."""

    finish_reason: str

    def __new__(cls, text: str, finish_reason: str = "") -> _BudgetedVlmStr:
        obj = super().__new__(cls, text)
        obj.finish_reason = finish_reason
        return obj


async def _gather_cancel_on_error(*coros: Any) -> list[Any]:
    """Run coroutines concurrently and cancel/drain siblings on first error before PIL cleanup."""
    tasks = [asyncio.create_task(c) for c in coros]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class AdaptiveHybrid1p5Engine:
    """1.5-Stage Adaptive Hybrid Engine (1-Stage-First + Selective PP-DocLayoutV4 Refinement)."""

    def __init__(
        self,
        vlm_fn: VLMCallable,
        *,
        layout_detector: LayoutDetectorProtocol | None = None,
        uvdoc_dewarper: UVDocDewarper | None = None,
        config: AdaptiveHybridConfig | None = None,
        table_visual_scorer: TableVisualScorerFn | None = None,
        formula_renderer: FormulaRendererFn | None = None,
        visual_diff_vlm_fn: VLMCallable | None = None,
        visual_diff_http_client: Any | None = None,
    ) -> None:
        self.vlm_fn = vlm_fn
        self.layout_detector = layout_detector
        self.uvdoc_dewarper = uvdoc_dewarper
        self.config = config or AdaptiveHybridConfig()
        self._table_visual_scorer: TableVisualScorerFn = table_visual_scorer or score_table_candidates_batch
        self._formula_renderer: FormulaRendererFn | None = formula_renderer
        self._visual_diff_vlm_fn: VLMCallable | None = visual_diff_vlm_fn
        self._visual_diff_http_client: Any | None = visual_diff_http_client

    async def _invoke_vlm_with_reason(
        self,
        image: Image.Image,
        prompt: str,
        max_tokens: int,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> tuple[str, str]:
        use_sampling = temperature is not None and _vlm_callable_accepts_sampling(self.vlm_fn)
        budget = _ACTIVE_PAGE_BUDGET.get()
        rem_timeout: float | None = None
        if budget is not None:
            rem_timeout = budget.try_consume()
        if use_sampling and temperature is not None:
            vlm_dyn: Any = self.vlm_fn
            res = vlm_dyn(
                image,
                prompt,
                int(max_tokens),
                temperature=float(temperature),
                top_p=float(1.0 if top_p is None else top_p),
            )
        else:
            res = self.vlm_fn(image, prompt, int(max_tokens))
        if inspect.isawaitable(res):
            res = await (asyncio.wait_for(res, timeout=rem_timeout) if rem_timeout is not None else res)
        finish_reason = str(getattr(res, "finish_reason", "") or "").strip().lower()
        return str(res or ""), finish_reason

    async def _invoke_vlm(self, image: Image.Image, prompt: str, max_tokens: int) -> str:
        text, _ = await self._invoke_vlm_with_reason(image, prompt, max_tokens)
        return text

    async def _invoke_vlm_safe_with_reason(
        self,
        image: Image.Image,
        prompt: str,
        max_tokens: int,
        events: list[dict[str, Any]],
        *,
        pillar: str,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> tuple[str | None, str]:
        try:
            return await self._invoke_vlm_with_reason(
                image, prompt, max_tokens, temperature=temperature, top_p=top_p
            )
        except _PageBudgetExhaustedError:
            events.append({"pillar": pillar, "accepted": False, "skipped": "page_budget_exhausted"})
            return None, ""
        except Exception as exc:  # noqa: BLE001
            events.append({"pillar": pillar, "accepted": False, "error": type(exc).__name__})
            return None, ""

    async def _invoke_broadsheet_segment_with_trunc_guard(
        self,
        crop_img: Image.Image,
        max_tokens: int,
        events: list[dict[str, Any]],
        *,
        pillar: str,
        loop_min_chars: int = 1200,
        remaining_siblings: int = 0,
    ) -> tuple[str | None, int, bool]:
        """Decode one broadsheet cluster/strip while separating runaway aborts from genuine dense ``length`` cuts.

        - Clamps effective ``max_tokens`` to ``cfg.max_tokens`` so smaller deployment ceilings (e.g. 4096) are respected.
        - Hard-fails on ``None``, ``finish_reason="loop_abort"``, empty/whitespace output when ``finish_reason="length"``
          (blank ``stop`` clusters remain valid), or ``length`` caused by a repetition loop / semantic runaway.
        - On clean non-looping dense segments hitting ``finish_reason="length"``, escalates once to ``cfg.max_tokens``
          when higher and both call & wall-clock budget remain for sibling segments; if still ``length`` without looping,
          returns ``(raw, calls, True)`` so the caller can repair unclosed HTML and apply a strict monotonic completeness
          floor instead of discarding the whole multi-cluster broadsheet recovery.
        """
        cfg = self.config
        budget = _ACTIVE_PAGE_BUDGET.get()
        calls_before = budget.total_calls if budget is not None else 0
        eff_max_tokens = min(int(max_tokens), int(cfg.max_tokens))
        raw = await self._invoke_vlm_safe(crop_img, cfg.default_prompt, eff_max_tokens, events, pillar=pillar)
        calls = (
            (budget.total_calls - calls_before)
            if (budget is not None and budget.total_calls > calls_before)
            else (0 if (budget is not None and raw is None) else 1)
        )
        fr_norm = str(getattr(raw, "finish_reason", "") or "").strip().lower()
        if raw is None or fr_norm == "loop_abort":
            return None, calls, False
        if fr_norm == "length":
            if not raw.strip():
                return None, calls, False
            is_seg_loop, _ = detect_severe_repetition_loop(
                raw, min_chars=loop_min_chars, min_line_repeats=10, min_tail_ngram_repeats=12
            )
            if is_seg_loop:
                return None, calls, False
            escalate_toks = int(cfg.max_tokens)
            can_escalate = escalate_toks > eff_max_tokens and (
                budget is None
                or (budget.remaining_calls() > max(0, int(remaining_siblings)) and budget.remaining_sec() > 0.05)
            )
            if can_escalate:
                calls_before_esc = budget.total_calls if budget is not None else 0
                retry_raw = await self._invoke_vlm_safe(
                    crop_img, cfg.default_prompt, escalate_toks, events, pillar=f"{pillar}_escalate"
                )
                calls += (
                    (budget.total_calls - calls_before_esc)
                    if (budget is not None and budget.total_calls > calls_before_esc)
                    else (0 if (budget is not None and retry_raw is None) else 1)
                )
                retry_fr_norm = str(getattr(retry_raw, "finish_reason", "") or "").strip().lower()
                retry_clean = (
                    retry_raw is not None
                    and bool(retry_raw.strip())
                    and retry_fr_norm != "loop_abort"
                    and not detect_severe_repetition_loop(
                        retry_raw, min_chars=loop_min_chars, min_line_repeats=10, min_tail_ngram_repeats=12
                    )[0]
                )
                if retry_clean and retry_raw is not None:
                    if retry_fr_norm == "length":
                        keep_retry = len(retry_raw.strip()) >= len(raw.strip())
                    else:
                        keep_retry = (
                            not has_unclosed_table_html(retry_raw)
                            and not has_unclosed_display_formula(retry_raw)
                            and len(retry_raw.strip()) >= int(len(raw.strip()) * 0.90)
                        )
                    if keep_retry:
                        raw = retry_raw
                        fr_norm = retry_fr_norm
            return raw, calls, (fr_norm == "length")
        return raw, calls, False

    async def _invoke_vlm_safe(
        self,
        image: Image.Image,
        prompt: str,
        max_tokens: int,
        events: list[dict[str, Any]],
        *,
        pillar: str,
    ) -> str | None:
        text, fr = await self._invoke_vlm_safe_with_reason(image, prompt, max_tokens, events, pillar=pillar)
        if text is None:
            return None
        return _BudgetedVlmStr(text, fr) if fr else text

    def _make_budgeted_vlm_fn(self) -> Callable[..., Any]:
        """Return a VLM callable wrapper enforcing ``_PageBudget`` while preserving exact sampling arity & ``_VLMText``."""
        use_sampling = _vlm_callable_accepts_sampling(self.vlm_fn)

        if use_sampling:
            async def _wrapped_sampling(
                image: Image.Image,
                prompt: str,
                max_tokens: int,
                *,
                temperature: float | None = None,
                top_p: float | None = None,
            ) -> Any:
                budget = _ACTIVE_PAGE_BUDGET.get()
                rem_timeout = budget.try_consume() if budget is not None else None
                vlm_dyn: Any = self.vlm_fn
                if temperature is not None:
                    res = vlm_dyn(
                        image, prompt, int(max_tokens),
                        temperature=float(temperature), top_p=float(1.0 if top_p is None else top_p),
                    )
                else:
                    res = self.vlm_fn(image, prompt, int(max_tokens))
                if inspect.isawaitable(res):
                    res = await (asyncio.wait_for(res, timeout=rem_timeout) if rem_timeout is not None else res)
                return res

            return _wrapped_sampling

        async def _wrapped_3arg(image: Image.Image, prompt: str, max_tokens: int) -> Any:
            budget = _ACTIVE_PAGE_BUDGET.get()
            rem_timeout = budget.try_consume() if budget is not None else None
            res = self.vlm_fn(image, prompt, int(max_tokens))
            if inspect.isawaitable(res):
                res = await (asyncio.wait_for(res, timeout=rem_timeout) if rem_timeout is not None else res)
            return res

        return _wrapped_3arg

    async def _invoke_layout(
        self,
        image: Image.Image,
        *,
        conf_threshold: float,
    ) -> tuple[LayoutPageResult, float]:
        assert self.layout_detector is not None
        t0 = time.perf_counter()
        detect_fn = self.layout_detector.detect
        if inspect.iscoroutinefunction(detect_fn):
            res = await detect_fn(image, conf_threshold=conf_threshold)
        else:
            res = await asyncio.to_thread(detect_fn, image, conf_threshold=conf_threshold)
            if inspect.isawaitable(res):
                res = await res
        return res, round((time.perf_counter() - t0) * 1000.0, 2)

    async def _invoke_stage1_vlm(self, image: Image.Image) -> tuple[str, float, str]:
        cfg = self.config
        t0 = time.perf_counter()
        md, finish_reason = await self._invoke_vlm_with_reason(image, cfg.default_prompt, cfg.max_tokens)
        return md, round((time.perf_counter() - t0) * 1000.0, 2), finish_reason

    def _prepare_stage1_image(
        self,
        vlm_img: Image.Image,
        events: list[dict[str, Any]],
        *,
        skip_lowres_pre_upscale: bool = False,
    ) -> tuple[Image.Image, bool]:
        """Prepare Stage-1 input: pre-upscale 72-DPI pages (P6) or cap max pixels."""
        cfg = self.config
        px = vlm_img.width * vlm_img.height
        if (not skip_lowres_pre_upscale) and cfg.enable_p6_lowres_upscale and 0 < px < cfg.lowres_max_pixels:
            scale = min(
                float(cfg.lowres_scale_factor),
                (float(cfg.lowres_target_pixels) / float(max(1, px))) ** 0.5,
            )
            uw = max(28, int(round(vlm_img.width * scale)))
            uh = max(28, int(round(vlm_img.height * scale)))
            im_up = vlm_img.resize((uw, uh), Image.Resampling.LANCZOS)
            events.append(
                {
                    "pillar": "p6_lowres_pre_upscale",
                    "applied": True,
                    "orig_size": [vlm_img.width, vlm_img.height],
                    "upscaled_size": [uw, uh],
                    "scale": round(scale, 3),
                }
            )
            return im_up, True
        return _resize_max_pixels(vlm_img, cfg.max_input_pixels), False

    async def _run_p5_2mp_formula_upscale(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult,
        events: list[dict[str, Any]],
    ) -> tuple[str, int]:
        """Opt-in pure-physics 1.5x LANCZOS upscale on 1.0-2.5MP formula scans (0.00ms no-op on 4K)."""
        cfg = self.config
        if not cfg.enable_p5_2mp_formula_upscale:
            return cur_md, 0
        sized = compute_2mp_formula_upscale_size(image.width, image.height)
        if sized is None:
            return cur_md, 0
        pp_fms = layout.blocks_by_category("display_formula", min_conf=0.45)
        if not pp_fms or len(layout.blocks_by_category("table", min_conf=0.45)) > 1:
            return cur_md, 0
        uw, uh, scale = sized
        im_up = await asyncio.to_thread(image.resize, (uw, uh), Image.Resampling.LANCZOS)
        try:
            cand_md, cand_fr = await self._invoke_vlm_safe_with_reason(
                im_up, cfg.default_prompt, cfg.max_tokens, events, pillar="p5_2mp_formula_upscale"
            )
        finally:
            im_up.close()
        if cand_md is None:
            return cur_md, 1
        cand_lp = bool(cand_md) and (
            cand_fr in TRUNCATED_FINISH_REASONS
            or detect_severe_repetition_loop(
                cand_md,
                min_chars=cfg.loop_min_chars,
                min_line_repeats=cfg.loop_min_line_repeats,
                min_tail_ngram_repeats=cfg.loop_min_tail_ngram_repeats,
            )[0]
        )
        cand_unclosed = bool(cand_md) and (
            has_unclosed_table_html(cand_md) or has_unclosed_display_formula(cand_md)
        )
        cand_tbls = _TABLE_RE.findall(cand_md)
        tbls_ok = all(
            (st := analyze_table_grid(t)).valid_html
            and not st.is_ragged
            and not _has_table_repetition_loop(t)
            for t in cand_tbls
        )
        ok, reason = should_accept_2mp_formula_upscale(
            cur_md,
            cand_md,
            cand_loop=cand_lp,
            cand_unclosed=cand_unclosed,
            cand_tables_valid=tbls_ok,
        )
        events.append(
            {
                "pillar": "p5_2mp_formula_upscale",
                "accepted": ok,
                "reason": reason,
                "scale": round(scale, 3),
                "pp_fms": len(pp_fms),
            }
        )
        return (cand_md if ok else cur_md), 1

    async def _run_p3_nyquist_38mp_table(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult,
        events: list[dict[str, Any]],
        guard_fn: Callable[[str, str, str], str],
    ) -> tuple[str, int]:
        """Opt-in Render-Back verified 4K 3.8MP LANCZOS Nyquist table pass (0.00ms no-op on 2MP)."""
        cfg = self.config
        if not cfg.enable_p3_nyquist_38mp_table or (image.width * image.height) < 5_000_000:
            return cur_md, 0
        matches = list(_TABLE_RE.finditer(cur_md))
        pp_tbls = sorted(layout.blocks_by_category("table", min_conf=0.30), key=lambda bk: bk.reading_order_rank)
        if not (1 <= len(matches) <= 3 and len(pp_tbls) == len(matches)):
            return cur_md, 0
        lp_img = await asyncio.to_thread(_resize_max_pixels, image, 3_800_000)
        try:
            raw_lp = await self._invoke_vlm_safe(
                lp_img, cfg.default_prompt, cfg.max_tokens, events, pillar="p3_nyquist_38mp_table"
            )
        finally:
            if lp_img is not image:
                lp_img.close()
        if raw_lp is None:
            return cur_md, 1
        lp_tbls = _TABLE_RE.findall(raw_lp)
        if len(lp_tbls) != len(matches):
            events.append({"pillar": "p3_nyquist_38mp_table", "accepted": False, "reason": "table_count_mismatch"})
            return cur_md, 1
        repl: dict[int, str] = {}
        for idx, (m_s1, lp_tbl, pp_blk) in enumerate(zip(matches, lp_tbls, pp_tbls, strict=True)):
            s1_tbl = m_s1.group(0)
            if lp_tbl.strip() == s1_tbl.strip():
                continue
            lp_st, lp_loop, s1_loop = analyze_table_grid(lp_tbl), _has_table_repetition_loop(lp_tbl), _has_table_repetition_loop(s1_tbl)
            tok_f1 = _token_f1_and_jaccard(s1_tbl, lp_tbl)[2]
            rb_avail, rb_delta, hyb_delta, cand_cc = False, 0.0, 0.0, False
            geom_ok = lp_st.valid_html and not lp_st.is_ragged and not lp_loop and lp_st.num_rows >= 2 and lp_st.max_cols >= 2 and lp_st.nonempty_cells >= 4
            if geom_ok and tok_f1 >= 0.35 and not s1_loop:
                bx1, by1, bx2, by2 = pp_blk.aabb(image.width, image.height)
                crop = image.crop((max(0, bx1 - 4), max(0, by1 - 4), min(image.width, bx2 + 4), min(image.height, by2 + 4)))
                try:
                    rb_batch = await asyncio.to_thread(self._table_visual_scorer, crop, s1_tbl, [lp_tbl])
                except Exception as exc:  # noqa: BLE001
                    events.append({"pillar": "p3_nyquist_38mp_table", "table_idx": idx, "accepted": False, "reason": f"scorer_error:{type(exc).__name__}"})
                    rb_batch = []
                finally:
                    crop.close()
                rb_res = rb_batch[0] if rb_batch else {}
                rb_avail = bool(rb_res.get("rb_available", False))
                if rb_avail:
                    rb_delta = float(rb_res.get("rb_delta", 0.0))
                    hyb_delta = float(rb_res.get("cand_hyb", 0.0)) - float(rb_res.get("v1_hyb", 0.0))
                    cand_cc = bool(rb_res.get("cand_col_collapse", False))
            ok_nyq, reason = should_accept_nyquist_38mp_table(
                s1_tbl, lp_tbl, lp_valid=lp_st.valid_html, lp_ragged=lp_st.is_ragged, lp_loop=lp_loop,
                lp_rows=lp_st.num_rows, lp_cols=lp_st.max_cols, lp_nonempty=lp_st.nonempty_cells,
                token_f1=tok_f1, rb_avail=rb_avail, rb_delta=rb_delta, hyb_delta=hyb_delta,
                cand_col_collapse=cand_cc, s1_loop=s1_loop,
            )
            events.append({"pillar": "p3_nyquist_38mp_table", "table_idx": idx, "accepted": ok_nyq, "reason": reason, "tok_f1": round(tok_f1, 3), "rb_delta": round(rb_delta, 4), "hyb_delta": round(hyb_delta, 4)})
            if ok_nyq:
                repl[idx] = lp_tbl
        if repl:
            pieces, cursor = [], 0
            for idx, m_s1 in enumerate(matches):
                pieces.extend([cur_md[cursor : m_s1.start()], repl.get(idx, m_s1.group(0))])
                cursor = m_s1.end()
            pieces.append(cur_md[cursor:])
            cur_md = guard_fn(cur_md, "".join(pieces), "p3_nyquist_38mp_table")
        return cur_md, 1

    async def _run_p6_lowres(self, image: Image.Image, cur_md: str, events: list[dict[str, Any]]) -> tuple[str, int]:
        cfg = self.config
        px = image.width * image.height
        if not cfg.enable_p6_lowres_upscale or px <= 0 or px >= cfg.lowres_max_pixels:
            return cur_md, 0
        scale = min(float(cfg.lowres_scale_factor), (float(cfg.lowres_target_pixels) / float(max(1, px))) ** 0.5)
        im_up = image.resize((max(28, int(round(image.width * scale))), max(28, int(round(image.height * scale)))), Image.Resampling.LANCZOS)
        try:
            cand_md = await self._invoke_vlm(im_up, cfg.default_prompt, cfg.max_tokens)
        finally:
            im_up.close()
        is_lp, _ = detect_severe_repetition_loop(cand_md)
        if is_lp or has_unclosed_table_html(cand_md) or has_unclosed_display_formula(cand_md):
            events.append({"pillar": "p6_lowres", "accepted": False, "decision": "reject_loop_or_trunc"})
            return cur_md, 1
        merged, reason, diag = merge_lowres_upscaled_output(
            cur_md, cand_md, min_text_ratio=cfg.lowres_min_text_ratio, formula_splice_min_sim=cfg.lowres_formula_splice_min_sim
        )
        events.append({"pillar": "p6_lowres", "accepted": merged != cur_md, "decision": reason, "diag": diag})
        return merged, 1

    async def _run_p2_deform(self, image: Image.Image, cur_md: str, layout: LayoutPageResult, events: list[dict[str, Any]]) -> tuple[str, int]:
        cfg = self.config
        if not cfg.enable_p2_deform_guard:
            return cur_md, 0
        d = layout.deform
        needs_rot90 = d.needs_90_rotation(prob_thresh=cfg.deform_quad_prob_thresh)
        needs_skew = d.needs_skew_correction(skew_deg_thresh=cfg.deform_skew_deg_thresh, prob_thresh=cfg.deform_quad_prob_thresh)
        if not (needs_rot90 or needs_skew):
            return cur_md, 0
        q90 = d.quadrant_deg
        # Pre-VLM vertical-CJK upright guard under uzhi_layout_v1: skip ±90° rotation VLM call
        # entirely when unrotated Stage-1 already produced fluent upright CJK (n_cjk>=80,
        # cjk_ratio>=0.60, clean/non-looping) AND layout text blocks form tall vertical columns
        # (median h/w >= 2.0 across >= 3 text blocks).
        if is_uzhi_layout_backend(cfg.layout_backend) and needs_rot90 and q90 in (90, 270):
            fluent_pre, cur_cjk_pre, cjk_ratio_pre = is_fluent_upright_cjk_stage1(cur_md)
            vert_cols, n_vert_txt, med_hw = is_vertical_column_text_layout(layout, image.width, image.height)
            if fluent_pre and vert_cols:
                events.append(
                    {
                        "pillar": "p2_deform",
                        "accepted": False,
                        "roll_deg": d.roll_deg,
                        "q90": q90,
                        "decision": "skip_vertical_cjk_upright_rot90",
                        "cur_cjk": cur_cjk_pre,
                        "cjk_ratio": round(cjk_ratio_pre, 4),
                        "n_vert_txt": n_vert_txt,
                        "med_hw": round(med_hw, 2),
                    }
                )
                return cur_md, 0
        if needs_rot90:
            tr = Image.Transpose.ROTATE_270 if q90 == 90 else (Image.Transpose.ROTATE_180 if q90 == 180 else Image.Transpose.ROTATE_90)
            im_fix = image.transpose(tr)
        else:
            im_fix = image.rotate(-d.roll_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
        im_r = _resize_max_pixels(im_fix, cfg.max_input_pixels)
        try:
            cand_md = await self._invoke_vlm(im_r, cfg.default_prompt, cfg.max_tokens)
        finally:
            if im_r is not im_fix:
                im_r.close()
            im_fix.close()
        accepted = (
            bool(cand_md.strip())
            and not has_unclosed_table_html(cand_md)
            and not has_unclosed_display_formula(cand_md)
            and len(cand_md) >= int(0.85 * len(cur_md))
        )
        # Vertical-CJK upright guard under uzhi_layout_v1: protect classical vertical-column CJK
        # pages where Stage-1 on the unrotated image already read fluent CJK (n_cjk>=80, ratio>=0.65)
        # against false ±90° rotation unless rotating yields a strictly richer (+15%) CJK output.
        cjk_rot90_vetoed = False
        if accepted and is_uzhi_layout_backend(cfg.layout_backend) and needs_rot90 and q90 in (90, 270):
            fluent_cjk, cur_cjk, _ = is_fluent_upright_cjk_stage1(cur_md)
            if fluent_cjk:
                cand_cjk = len(_CJK_RE.findall(cand_md))
                if len(cand_md) < int(1.15 * len(cur_md)) or cand_cjk < int(1.15 * cur_cjk):
                    accepted = False
                    cjk_rot90_vetoed = True
        ev: dict[str, Any] = {"pillar": "p2_deform", "accepted": accepted, "roll_deg": d.roll_deg, "q90": q90}
        if cjk_rot90_vetoed:
            ev["decision"] = "veto_fluent_upright_cjk_rot90"
        events.append(ev)
        return (cand_md if accepted else cur_md), 1

    async def _run_p1_universal_retry(
        self,
        work_img: Image.Image,
        geo_img: Image.Image,
        orig_rgb: Image.Image,
        cur_md: str,
        events: list[dict[str, Any]],
        *,
        ff_applied: bool = False,
        stage0a_applied: bool = False,
        finish_reason: str = "",
    ) -> tuple[str, Image.Image, bool, int, str]:
        """Stage-0A/0B monotonicity + Universal P1 resolution-perturbation retry (zero repetition_penalty)."""
        cfg = self.config
        cur_finish_reason = finish_reason
        if not cfg.enable_p1_loop_recovery:
            return cur_md, work_img, False, 0, cur_finish_reason
        bad, bad_reason = is_bad_stage1_output(
            cur_md,
            finish_reason=cur_finish_reason,
            min_chars=cfg.loop_min_chars,
            min_line_repeats=cfg.loop_min_line_repeats,
            min_tail_ngram_repeats=cfg.loop_min_tail_ngram_repeats,
        )
        if not bad:
            return cur_md, work_img, False, 0, cur_finish_reason

        calls = 0
        active_img = work_img
        reverted_to_orig = False

        if bad and ff_applied and geo_img is not work_img:
            im_geo = _resize_max_pixels(geo_img, cfg.max_input_pixels)
            try:
                cand, cand_fr = await self._invoke_vlm_safe_with_reason(
                    im_geo, cfg.default_prompt, cfg.max_tokens, events, pillar="p1_undo_flat_field"
                )
                calls += 1
            finally:
                if im_geo is not geo_img:
                    im_geo.close()
            if cand is not None:
                bad2, _ = is_bad_stage1_output(
                    cand,
                    finish_reason=cand_fr,
                    min_chars=cfg.loop_min_chars,
                    min_line_repeats=cfg.loop_min_line_repeats,
                    min_tail_ngram_repeats=cfg.loop_min_tail_ngram_repeats,
                )
                if (not bad2) or (bool(cand.strip()) and bad_reason == "empty"):
                    events.append({"pillar": "p1_undo_flat_field", "accepted": True, "reason": bad_reason})
                    cur_md, bad, active_img, cur_finish_reason = cand, bad2, geo_img, cand_fr

        if bad and stage0a_applied and orig_rgb is not active_img:
            im_orig = _resize_max_pixels(orig_rgb, cfg.max_input_pixels)
            try:
                cand, cand_fr = await self._invoke_vlm_safe_with_reason(
                    im_orig, cfg.default_prompt, cfg.max_tokens, events, pillar="p1_stage0a_monotonic_orig"
                )
                calls += 1
            finally:
                if im_orig is not orig_rgb:
                    im_orig.close()
            if cand is not None:
                bad2, _ = is_bad_stage1_output(
                    cand,
                    finish_reason=cand_fr,
                    min_chars=cfg.loop_min_chars,
                    min_line_repeats=cfg.loop_min_line_repeats,
                    min_tail_ngram_repeats=cfg.loop_min_tail_ngram_repeats,
                )
                if not bad2:
                    events.append({"pillar": "p1_stage0a_monotonic_orig", "accepted": True, "reason": bad_reason})
                    return cand, orig_rgb, True, calls, cand_fr

        if bad and cfg.enable_p1_universal_retry and active_img.width >= 16 and active_img.height >= 16:
            px = active_img.width * active_img.height
            if px < cfg.p1_upscale_max_pixels_trigger:
                scale = float(cfg.p1_upscale_factor)
                max_px = cfg.max_input_pixels
                tag = "scale140_noRP"
            else:
                scale = float(cfg.p1_downscale_factor)
                max_px = int(round(cfg.max_input_pixels * cfg.p1_downscale_pixel_ratio))
                tag = "scale092_noRP"
            scaled = active_img.resize(
                (max(32, int(round(active_img.width * scale))), max(32, int(round(active_img.height * scale)))),
                Image.Resampling.LANCZOS,
            )
            im_pert = _resize_max_pixels(scaled, max_px)
            try:
                cand, cand_fr = await self._invoke_vlm_safe_with_reason(
                    im_pert, cfg.default_prompt, cfg.max_tokens, events, pillar="p1_universal_retry"
                )
                calls += 1
            finally:
                if im_pert is not scaled:
                    im_pert.close()
                scaled.close()
            if cand is not None:
                bad2, _ = is_bad_stage1_output(
                    cand,
                    finish_reason=cand_fr,
                    min_chars=cfg.loop_min_chars,
                    min_line_repeats=cfg.loop_min_line_repeats,
                    min_tail_ngram_repeats=cfg.loop_min_tail_ngram_repeats,
                )
                if not bad2:
                    events.append(
                        {"pillar": "p1_universal_retry", "accepted": True, "strategy": tag, "reason": bad_reason}
                    )
                    return cand, active_img, reverted_to_orig, calls, cand_fr

        return cur_md, active_img, reverted_to_orig, calls, cur_finish_reason

    async def _run_p2_strips_for_long_page(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult,
        events: list[dict[str, Any]],
        *,
        is_loop: bool,
    ) -> tuple[str | None, int, str, int]:
        """Run P2-Strips v3 strip decomposition as bounded long-page anti-truncation recovery."""
        from uzhi_ocr_luma.broadsheet_strips_p2 import (
            build_broadsheet_strips,
            render_masked_strip_image,
            stitch_strip_markdowns,
        )

        cfg = self.config
        strips = build_broadsheet_strips(layout, image.width, image.height)
        if len(strips) < 2:
            return None, 0, "too_few_strips", len(strips)
        strip_budget = min(max(cfg.crop_max_tokens, 4096), 8192)
        outputs: list[str] = []
        failed = 0
        calls = 0
        for strip in strips:
            im_s = render_masked_strip_image(image, strip, layout.blocks)
            try:
                raw_s, raw_s_fr = await self._invoke_vlm_safe_with_reason(
                    im_s, cfg.default_prompt, strip_budget, events, pillar="long_page_guard_p2_strips"
                )
                calls += 1
            finally:
                im_s.close()
            if raw_s is None or raw_s_fr in TRUNCATED_FINISH_REASONS:
                failed += 1
                outputs.append("")
            else:
                outputs.append(raw_s)
        stitched, ok, why, _ = stitch_strip_markdowns(
            outputs,
            cur_md,
            layout_blocks=layout.blocks,
            failed_strips=failed,
            min_nonws_retention=0.15 if is_loop else 0.85,
            apply_pathb=cfg.enable_pathb_hygiene,
            enable_p7_zero_table_flatten=cfg.enable_p7_zero_table_flatten,
            enable_short_line_consolidation=cfg.enable_short_line_consolidation,
        )
        return (stitched if ok else None), calls, why, len(strips)

    async def _invoke_long_page_escalated_retry(
        self,
        image: Image.Image,
        next_max_tokens: int,
        events: list[dict[str, Any]],
        *,
        is_loop: bool,
    ) -> tuple[str | None, str]:
        cfg = self.config
        im_r = _resize_max_pixels(image, cfg.max_input_pixels)
        try:
            return await self._invoke_vlm_safe_with_reason(
                im_r,
                cfg.default_prompt,
                next_max_tokens,
                events,
                pillar="long_page_guard_escalate",
                temperature=0.15 if is_loop else None,
                top_p=0.90 if is_loop else None,
            )
        finally:
            if im_r is not image:
                im_r.close()

    async def _run_long_page_guard(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult | None,
        events: list[dict[str, Any]],
        *,
        finish_reason: str = "",
        current_max_tokens: int | None = None,
    ) -> tuple[str, int, str]:
        """Bounded long-page anti-truncation escalation (4096 -> 8192 -> 10240 -> P2-Strips v3)."""
        cfg = self.config
        if not cfg.enable_long_page_guard:
            return cur_md, 0, finish_reason
        from uzhi_ocr_luma.broadsheet_strips_p2 import build_broadsheet_strips
        from uzhi_ocr_luma.long_page_guard import (
            detect_output_truncation,
            is_recovery_candidate_better,
            is_tail_truncation_better,
            plan_long_page_recovery,
        )

        budget = int(current_max_tokens if current_max_tokens is not None else cfg.max_tokens)
        cur_fr = finish_reason
        assess = detect_output_truncation(cur_md, finish_reason=cur_fr, max_tokens_used=budget)
        if not assess.is_truncated:
            return cur_md, 0, cur_fr

        strip_ok = bool(layout is not None and len(build_broadsheet_strips(layout, image.width, image.height)) >= 2)
        calls = 0
        for attempt in range(3):
            plan = plan_long_page_recovery(assess, budget, image.width, image.height, strip_ok, attempt=attempt)
            if plan.action == "escalate_max_tokens":
                cand, cand_fr = await self._invoke_long_page_escalated_retry(
                    image, plan.next_max_tokens, events, is_loop=assess.has_tail_repetition_loop
                )
                calls += 1
                budget = plan.next_max_tokens
                cand_assess = detect_output_truncation(cand or "", finish_reason=cand_fr, max_tokens_used=budget)
                better = cand is not None and is_recovery_candidate_better(cur_md, assess, cand, cand_assess)
                events.append(
                    {
                        "pillar": "long_page_guard", "action": plan.action, "accepted": better,
                        "reason": plan.reason, "to_max_tokens": plan.next_max_tokens,
                        "truncation_reasons": list(assess.reasons),
                    }
                )
                if better and cand is not None:
                    cur_md, assess, cur_fr = cand, cand_assess, cand_fr
                    if not assess.is_truncated:
                        return cur_md, calls, cur_fr
            elif plan.action == "p2_strips_v3" and layout is not None:
                stitched, c_st, st_why, n_strips = await self._run_p2_strips_for_long_page(
                    image, cur_md, layout, events, is_loop=assess.has_tail_repetition_loop
                )
                calls += c_st
                accepted = stitched is not None and is_recovery_candidate_better(
                    cur_md, assess, stitched, detect_output_truncation(stitched, finish_reason="stop")
                )
                events.append(
                    {
                        "pillar": "long_page_guard", "action": "p2_strips_v3", "accepted": accepted,
                        "reason": st_why if (accepted or stitched is None) else "reject_not_better",
                        "n_strips": n_strips,
                    }
                )
                return (stitched, calls, "stop") if (accepted and stitched is not None) else (cur_md, calls, cur_fr)
            elif plan.action == "truncate_tail_fallback":
                cand_trunc = truncate_tail_repetition_loop(cur_md)
                tr_assess = detect_output_truncation(cand_trunc, finish_reason="stop", max_tokens_used=budget)
                better = is_tail_truncation_better(cur_md, assess, cand_trunc, tr_assess)
                events.append({"pillar": "long_page_guard", "action": plan.action, "accepted": better, "reason": plan.reason})
                return (cand_trunc if better else cur_md), calls, ("stop" if better else cur_fr)
            else:
                break
        return cur_md, calls, cur_fr

    async def _run_p1_loop(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult | None,
        events: list[dict[str, Any]],
        *,
        finish_reason: str = "",
    ) -> tuple[str, int]:
        cfg = self.config
        if not cfg.enable_p1_loop_recovery:
            return cur_md, 0
        is_loop, _ = detect_severe_repetition_loop(
            cur_md, min_chars=cfg.loop_min_chars, min_line_repeats=cfg.loop_min_line_repeats, min_tail_ngram_repeats=cfg.loop_min_tail_ngram_repeats
        )
        is_unclosed = has_unclosed_table_html(cur_md) or has_unclosed_display_formula(cur_md)
        is_length_trunc = finish_reason in TRUNCATED_FINISH_REASONS
        is_uzhi_backend = is_uzhi_layout_backend(cfg.layout_backend)
        is_zero_alnum = is_uzhi_backend and is_zero_alnum_stage1_output(cur_md)
        is_dot_trunc = is_uzhi_backend and is_dot_leader_truncated_output(cur_md)
        reading_blocks = [b for b in layout.blocks if b.category in _READING_CATS] if layout is not None else []
        nonws_chars = len("".join((cur_md or "").split()))
        n_rb = len(reading_blocks)
        is_short_stub_loop = n_rb >= 12 and _detect_short_stub_loop_v36(cur_md)
        is_layout_under_emit = (
            (n_rb >= 12 and nonws_chars < 300)
            or (n_rb >= 40 and nonws_chars < 4500 and cur_md.count("<table") == 0)
            or is_short_stub_loop
        )
        pp_tbl_65_p1 = (
            layout.blocks_by_category("table", min_conf=cfg.missed_conf_thresh)
            if layout is not None
            else []
        )
        pred_tbl_cnt_p1 = len(_TABLE_RE.findall(cur_md))
        is_broadsheet_omission, omission_why = (
            detect_broadsheet_silent_table_omission(cur_md, len(layout.blocks), len(pp_tbl_65_p1))
            if (is_uzhi_backend and layout is not None)
            else (False, "")
        )
        shadow_cnt, shadow_pairs = detect_shadow_table_hallucination_loop(cur_md) if is_uzhi_backend else (0, [])
        has_tall_slice_shadow = any(ov < 0.85 for _i, _j, ov in shadow_pairs)
        is_shadow_table_loop = bool(
            is_uzhi_backend
            and layout is not None
            and len(reading_blocks) < cfg.loop_dense_min_blocks
            and pred_tbl_cnt_p1 >= len(pp_tbl_65_p1)
            and (shadow_cnt >= 2 or has_tall_slice_shadow)
        )
        strict_standard_bad = is_loop or is_unclosed or is_length_trunc or is_zero_alnum or is_dot_trunc or is_short_stub_loop
        if not (strict_standard_bad or is_broadsheet_omission or is_shadow_table_loop or is_layout_under_emit):
            return cur_md, 0
        under_emit_only = is_layout_under_emit and not (
            strict_standard_bad or is_broadsheet_omission or is_shadow_table_loop
        )
        calls = 0
        p1_tbl_min_conf = 0.45
        if is_shadow_table_loop and not strict_standard_bad and image.width >= 16 and image.height >= 16:
            base_r = _resize_max_pixels(image, cfg.max_input_pixels)
            best_cand: str | None = None
            best_shadows = shadow_cnt
            best_tag = ""
            try:
                for sc_factor, temp_val, tag_name in (
                    (0.90, 0.15, "shadow_retry_s090_t015"),
                    (0.82, 0.20, "shadow_retry_s082_t020"),
                ):
                    rw = max(32, int(round(base_r.width * sc_factor)))
                    rh = max(32, int(round(base_r.height * sc_factor)))
                    im_s = base_r.resize((rw, rh), Image.Resampling.LANCZOS)
                    try:
                        cand_md, cand_fr = await self._invoke_vlm_safe_with_reason(
                            im_s,
                            cfg.default_prompt,
                            cfg.max_tokens,
                            events,
                            pillar="p1_shadow_table_loop_retry",
                            temperature=temp_val,
                            top_p=0.90,
                        )
                        calls += 1
                    finally:
                        im_s.close()
                    if (
                        not cand_md
                        or not cand_md.strip()
                        or cand_fr in TRUNCATED_FINISH_REASONS
                        or has_unclosed_table_html(cand_md)
                        or has_unclosed_display_formula(cand_md)
                        or detect_severe_repetition_loop(cand_md)[0]
                    ):
                        continue
                    cand_shadows, _ = detect_shadow_table_hallucination_loop(cand_md)
                    cand_tbls = _TABLE_RE.findall(cand_md)
                    min_keep_tbls = max(1, len(pp_tbl_65_p1) - 1, pred_tbl_cnt_p1 - shadow_cnt - 1)
                    min_keep_ratio = 0.65 if shadow_cnt == 1 else 0.60
                    if (
                        cand_shadows < best_shadows
                        and len(cand_tbls) >= min_keep_tbls
                        and len(cand_md.strip()) >= int(min_keep_ratio * len(cur_md.strip()))
                    ):
                        best_cand = cand_md
                        best_shadows = cand_shadows
                        best_tag = tag_name
                        if best_shadows == 0:
                            break
            finally:
                if base_r is not image:
                    base_r.close()
            if best_cand is not None:
                events.append(
                    {
                        "pillar": "p1_shadow_table_loop_retry",
                        "accepted": True,
                        "strategy": best_tag,
                        "shadows_before": shadow_cnt,
                        "shadows_after": best_shadows,
                    }
                )
                return best_cand, calls
            events.append(
                {
                    "pillar": "p1_shadow_table_loop_retry",
                    "accepted": False,
                    "shadows_before": shadow_cnt,
                }
            )
            return cur_md, calls
        if (
            layout is not None
            and is_uzhi_backend
            and is_dot_trunc
            and can_run_uzhi_multicol_column_recovery(
                reading_blocks, image.width, image.height, max_blocks=max(2, cfg.loop_dense_min_blocks - 1)
            )
        ):
            ordered_cols = sorted(
                reading_blocks,
                key=lambda b: (int(getattr(b, "reading_order_rank", 9999)), float(b.aabb(image.width, image.height)[0])),
            )
            col_parts: list[str] = []
            col_failed = False
            for cb in ordered_cols:
                bx1, by1, bx2, by2 = cb.aabb(image.width, image.height)
                cx1, cy1 = max(0, int(bx1) - 12), max(0, int(by1) - 12)
                cx2, cy2 = min(image.width, int(bx2) + 12), min(image.height, int(by2) + 12)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                crop_col = image.crop((cx1, cy1, cx2, cy2))
                crop_r = _resize_max_pixels(crop_col, cfg.cluster_max_pixels)
                try:
                    raw_c, _raw_fr = await self._invoke_vlm_safe_with_reason(
                        crop_r,
                        cfg.default_prompt,
                        min(int(cfg.cluster_max_tokens), int(cfg.max_tokens)),
                        events,
                        pillar="p1_uzhi_multicol_dot_recovery",
                        temperature=0.15,
                        top_p=0.90,
                    )
                    calls += 1
                finally:
                    if crop_r is not crop_col:
                        crop_r.close()
                    crop_col.close()
                if raw_c is None or _raw_fr in TRUNCATED_FINISH_REASONS:
                    col_failed = True
                    break
                if detect_severe_repetition_loop(raw_c, min_chars=1500, min_line_repeats=10, min_tail_ngram_repeats=12)[0]:
                    raw_c = truncate_tail_repetition_loop(raw_c)
                raw_c, _ = repair_unclosed_tables_before_next_block(raw_c)
                col_parts.append(raw_c.strip())
            if not col_failed:
                assembled_col, _ = repair_unclosed_tables_before_next_block("\n\n".join(p for p in col_parts if p) + "\n")
                if (
                    len(assembled_col.strip()) >= max(len(cur_md.strip()) * 2, 400)
                    and not detect_severe_repetition_loop(assembled_col, min_chars=2000, min_line_repeats=15, min_tail_ngram_repeats=18)[0]
                ):
                    events.append(
                        {"pillar": "p1_uzhi_multicol_dot_recovery", "accepted": True, "columns": len(ordered_cols)}
                    )
                    return assembled_col, calls

        if layout is not None and len(reading_blocks) >= cfg.loop_dense_min_blocks:
            clusters = build_d2ro_reading_clusters(layout.blocks, image.width, image.height)
            if len(clusters) >= 2:
                has_tbls = any(
                    b.category == "table" and ((not is_uzhi_backend) or b.confidence >= p1_tbl_min_conf)
                    for b in layout.blocks
                )
                parts: list[str] = []
                cluster_failed = False
                any_cluster_length_trunc = False
                n_clusters = len(clusters)
                for cl_idx, (bb, members) in enumerate(clusters):
                    x1, y1 = max(0, bb[0] - 12), max(0, bb[1] - 12)
                    x2, y2 = min(image.width, bb[2] + 12), min(image.height, bb[3] + 12)
                    canvas = Image.new("RGB", (max(1, x2 - x1), max(1, y2 - y1)), (255, 255, 255))
                    for mb in members:
                        mx1, my1, mx2, my2 = max(x1, mb[0] - 4), max(y1, mb[1] - 4), min(x2, mb[2] + 4), min(y2, mb[3] + 4)
                        if mx2 > mx1 and my2 > my1:
                            patch = image.crop((mx1, my1, mx2, my2))
                            canvas.paste(patch, (mx1 - x1, my1 - y1))
                            patch.close()
                    crop_r = _resize_max_pixels(canvas, cfg.cluster_max_pixels)
                    try:
                        raw_c, cl_calls, cl_len_trunc = await self._invoke_broadsheet_segment_with_trunc_guard(
                            crop_r,
                            cfg.cluster_max_tokens,
                            events,
                            pillar="p1_loop_d2ro_clusters",
                            loop_min_chars=1200,
                            remaining_siblings=n_clusters - cl_idx - 1,
                        )
                        calls += cl_calls
                    finally:
                        if crop_r is not canvas:
                            crop_r.close()
                        canvas.close()
                    if raw_c is None:
                        cluster_failed = True
                        break
                    if cl_len_trunc:
                        if has_unclosed_display_formula(raw_c):
                            cluster_failed = True
                            break
                        any_cluster_length_trunc = True
                    if detect_severe_repetition_loop(raw_c, min_chars=1200, min_line_repeats=10, min_tail_ngram_repeats=12)[0]:
                        raw_c = _collapse_inline_repeats_linear(raw_c, min_period=8, max_period=200, min_repeats=4)
                        raw_c = truncate_tail_repetition_loop(raw_c)
                    raw_c, _ = repair_unclosed_tables_before_next_block(raw_c)
                    if not has_tbls:
                        raw_c = _TABLE_RE.sub(lambda tm: flatten_html_table_to_lines(tm.group(0)), raw_c)
                    parts.append(compact_short_list_blocks(raw_c).strip())
                if not cluster_failed:
                    assembled, _ = repair_unclosed_tables_before_next_block("\n\n".join(p for p in parts if p) + "\n")
                    asm_nonws = len("".join(assembled.split()))
                    asm_loop, asm_diag = detect_severe_repetition_loop(
                        assembled, min_chars=2000, min_line_repeats=15, min_tail_ngram_repeats=18
                    )
                    asm_severe_legacy = (
                        int(asm_diag.get("top_line_cnt", 0)) >= 15
                        or int(asm_diag.get("short_run_max", 0)) >= 15
                        or int(asm_diag.get("tail_ng_max", 0)) >= 20
                        or int(asm_diag.get("norm_consec_max", 0)) >= 10
                        or int(asm_diag.get("tail_count_run", 0)) >= 20
                        or bool(asm_diag.get("runaway_reason"))
                    )
                    asm_ok = (not asm_loop) or (asm_nonws >= max(nonws_chars * 2, 6000) and not asm_severe_legacy)
                    if any_cluster_length_trunc:
                        trunc_base_md = truncate_tail_repetition_loop(cur_md) if is_loop else cur_md
                        trunc_base_nonws = len("".join((trunc_base_md or "").split()))
                        trunc_floor = int(round(max(trunc_base_nonws * 1.15, trunc_base_nonws + 200)))
                        asm_ok = (
                            asm_ok
                            and (not asm_severe_legacy)
                            and (not has_unclosed_display_formula(assembled))
                            and (asm_nonws >= trunc_floor)
                        )
                    if assembled.strip() and asm_ok:
                        if is_broadsheet_omission and not strict_standard_bad:
                            assembled_tbls = _TABLE_RE.findall(assembled)
                            assembled_tbl_cnt = len(assembled_tbls)
                            cur_tbl_max_rows = max(
                                (len(re.findall(r"<tr\b", t, re.I)) for t in _TABLE_RE.findall(cur_md)),
                                default=0,
                            )
                            assembled_tbl_max_rows = max(
                                (len(re.findall(r"<tr\b", t, re.I)) for t in assembled_tbls),
                                default=0,
                            )
                            is_monster_unsmash = (
                                cur_tbl_max_rows >= 70
                                and assembled_tbl_max_rows < cur_tbl_max_rows
                                and len(assembled.strip()) >= int(len(cur_md.strip()) * 0.95)
                            )
                            if (
                                (len(assembled.strip()) >= int(len(cur_md.strip()) * 1.10) or is_monster_unsmash)
                                and assembled_tbl_cnt >= max(pred_tbl_cnt_p1 + 3, len(pp_tbl_65_p1))
                            ):
                                events.append(
                                    {
                                        "pillar": "p1_broadsheet_silent_omission_clusters",
                                        "accepted": True,
                                        "reason": omission_why,
                                        "clusters": len(clusters),
                                        "tables_before": pred_tbl_cnt_p1,
                                        "tables_after": assembled_tbl_cnt,
                                    }
                                )
                                return assembled, calls
                            events.append(
                                {
                                    "pillar": "p1_broadsheet_silent_omission_clusters",
                                    "accepted": False,
                                    "reason": omission_why,
                                    "tables_before": pred_tbl_cnt_p1,
                                    "tables_after": assembled_tbl_cnt,
                                }
                            )
                            return cur_md, calls
                        if (not under_emit_only) or asm_nonws >= int(round(max(nonws_chars * 1.60, nonws_chars + 400))):
                            events.append(
                                {
                                    "pillar": "p1_loop_d2ro_clusters",
                                    "accepted": True,
                                    "clusters": len(clusters),
                                    "under_emit_only": under_emit_only,
                                }
                            )
                            return assembled, calls
        if is_broadsheet_omission and not (strict_standard_bad or is_layout_under_emit):
            return cur_md, calls

        if (
            is_uzhi_backend
            and (is_loop or is_length_trunc)
            and len(reading_blocks) < cfg.loop_dense_min_blocks
            and image.width * image.height >= 8_000_000
            and image.width >= int(image.height * 1.15)
        ):
            v_strips = build_visual_broadsheet_gutter_strips(image)
            if len(v_strips) >= 3:
                has_v1_tables = bool(_TABLE_RE.search(cur_md))
                strip_parts: list[str] = []
                strip_failed = False
                any_strip_length_trunc = False
                n_vstrips = len(v_strips)
                for vs_idx, (sx1, sy1, sx2, sy2) in enumerate(v_strips):
                    crop_s = image.crop((sx1, sy1, sx2, sy2))
                    crop_r = _resize_max_pixels(crop_s, cfg.cluster_max_pixels)
                    try:
                        raw_s, vs_calls, vs_len_trunc = await self._invoke_broadsheet_segment_with_trunc_guard(
                            crop_r,
                            cfg.cluster_max_tokens,
                            events,
                            pillar="p1_loop_visual_broadsheet_strips",
                            loop_min_chars=1500,
                            remaining_siblings=n_vstrips - vs_idx - 1,
                        )
                        calls += vs_calls
                    finally:
                        if crop_r is not crop_s:
                            crop_r.close()
                        crop_s.close()
                    if raw_s is None:
                        strip_failed = True
                        break
                    if vs_len_trunc:
                        if has_unclosed_display_formula(raw_s):
                            strip_failed = True
                            break
                        any_strip_length_trunc = True
                    if detect_severe_repetition_loop(raw_s, min_chars=1500, min_line_repeats=10, min_tail_ngram_repeats=12)[0]:
                        raw_s = truncate_tail_repetition_loop(raw_s)
                    raw_s, _ = repair_unclosed_tables_before_next_block(raw_s)
                    if not has_v1_tables:
                        raw_s = _TABLE_RE.sub(lambda tm: flatten_html_table_to_lines(tm.group(0)), raw_s)
                    strip_parts.append(compact_short_list_blocks(raw_s).strip())
                if not strip_failed:
                    assembled_vs, _ = repair_unclosed_tables_before_next_block("\n\n".join(p for p in strip_parts if p) + "\n")
                    trunc_baseline = truncate_tail_repetition_loop(cur_md) if is_loop else cur_md
                    base_vs_nonws = len("".join((trunc_baseline or "").split()))
                    asm_vs_nonws = len("".join(assembled_vs.split()))
                    vs_trunc_ok = (not any_strip_length_trunc) or (
                        not has_unclosed_display_formula(assembled_vs)
                        and asm_vs_nonws >= int(round(max(base_vs_nonws * 1.15, base_vs_nonws + 200)))
                    )
                    if (
                        assembled_vs.strip()
                        and len(assembled_vs.strip()) >= int(len(trunc_baseline.strip()) * 1.15)
                        and vs_trunc_ok
                        and not detect_severe_repetition_loop(assembled_vs, min_chars=2000, min_line_repeats=15, min_tail_ngram_repeats=18)[0]
                    ):
                        events.append(
                            {
                                "pillar": "p1_loop_visual_broadsheet_strips",
                                "accepted": True,
                                "strips": len(v_strips),
                            }
                        )
                        return assembled_vs, calls

        budget_ps = _ACTIVE_PAGE_BUDGET.get()
        max_ps_strips = 3 if budget_ps is None else min(3, budget_ps.remaining_calls())
        if (
            (is_loop or is_length_trunc)
            and len(reading_blocks) < cfg.loop_dense_min_blocks
            and image.height > image.width
            and (layout is not None or is_loop)
            and max_ps_strips >= 2
        ):
            p_strips = build_portrait_recovery_strips(
                image.width,
                image.height,
                layout.blocks if layout is not None else None,
                target_strips=max_ps_strips,
            )
            if len(p_strips) >= 2:
                strip_max_toks = min(int(cfg.cluster_max_tokens), int(cfg.max_tokens), 3072)

                async def _run_portrait_strip(box: tuple[int, int, int, int]) -> tuple[str | None, str]:
                    crop_s: Image.Image | None = None
                    crop_r: Image.Image | None = None
                    try:
                        crop_s = image.crop(box)
                        crop_r = _resize_max_pixels(crop_s, cfg.cluster_max_pixels)
                        return await self._invoke_vlm_safe_with_reason(
                            crop_r, cfg.default_prompt, strip_max_toks, events, pillar="p1_loop_portrait_strips"
                        )
                    finally:
                        if crop_r is not None and crop_r is not crop_s:
                            crop_r.close()
                        if crop_s is not None:
                            crop_s.close()

                strip_results = await _gather_cancel_on_error(*(_run_portrait_strip(b) for b in p_strips))
                calls += len(p_strips)
                clean_parts: list[str] = []
                strip_ok = True
                for raw_s, raw_fr in strip_results:
                    if (
                        raw_s is None
                        or raw_fr in TRUNCATED_FINISH_REASONS
                        or detect_semantic_or_structural_runaway(raw_s)[0]
                        or detect_severe_repetition_loop(
                            raw_s, min_chars=1200, min_line_repeats=10, min_tail_ngram_repeats=12
                        )[0]
                    ):
                        strip_ok = False
                        break
                    raw_s, _ = repair_unclosed_tables_before_next_block(raw_s)
                    clean_parts.append(raw_s.strip())
                if strip_ok:
                    assembled_ps, _ = repair_unclosed_tables_before_next_block("\n\n".join(p for p in clean_parts if p) + "\n")
                    clean_baseline = truncate_tail_repetition_loop(cur_md) if is_loop else cur_md
                    min_retained = int(len(clean_baseline.strip()) * 0.75) if len(clean_baseline.strip()) >= 80 else 1
                    if (
                        assembled_ps.strip()
                        and len(assembled_ps.strip()) >= min_retained
                        and not has_unclosed_table_html(assembled_ps)
                        and not has_unclosed_display_formula(assembled_ps)
                        and not detect_severe_repetition_loop(assembled_ps, min_chars=1500)[0]
                    ):
                        events.append({"pillar": "p1_loop_portrait_strips", "accepted": True, "strips": len(p_strips)})
                        return assembled_ps, calls

        if cfg.enable_p1_universal_retry and image.width >= 16 and image.height >= 16:
            # Stage-1 already tried greedy scale perturbation in _run_p1_universal_retry and failed;
            # use a genuinely diverse resolution + low-temperature sampling fallback to break greedy loops.
            scale = 1.12
            max_px = cfg.max_input_pixels
            tag = "scale112_t015"
            scaled = image.resize(
                (max(32, int(round(image.width * scale))), max(32, int(round(image.height * scale)))),
                Image.Resampling.LANCZOS,
            )
            im_r = _resize_max_pixels(scaled, max_px)
            try:
                retry_md, retry_fr = await self._invoke_vlm_safe_with_reason(
                    im_r,
                    cfg.default_prompt,
                    cfg.max_tokens,
                    events,
                    pillar="p1_loop_nongreedy_retry",
                    temperature=0.15,
                    top_p=0.90,
                )
                calls += 1
            finally:
                if im_r is not scaled:
                    im_r.close()
                scaled.close()
        else:
            im_r = _resize_max_pixels(image, cfg.max_input_pixels)
            try:
                retry_md, retry_fr = await self._invoke_vlm_safe_with_reason(
                    im_r, cfg.default_prompt, cfg.max_tokens, events, pillar="p1_loop_retry"
                )
                calls += 1
            finally:
                if im_r is not image:
                    im_r.close()
            tag = "same_res"
        retry_base = truncate_tail_repetition_loop(cur_md) if is_loop else cur_md
        min_retry_keep = int(len(retry_base.strip()) * (0.50 if is_loop else 0.75)) if len(retry_base.strip()) >= 80 else 1
        if (
            retry_md
            and retry_md.strip()
            and retry_fr not in TRUNCATED_FINISH_REASONS
            and not has_unclosed_table_html(retry_md)
            and not has_unclosed_display_formula(retry_md)
            and not detect_severe_repetition_loop(retry_md)[0]
            and len(retry_md.strip()) >= min_retry_keep
            and not (is_uzhi_backend and is_zero_alnum_stage1_output(retry_md))
            and not (is_uzhi_backend and is_dot_trunc and len(retry_md.strip()) <= len(cur_md.strip()))
            and (
                (not under_emit_only)
                or len("".join(retry_md.split())) >= int(round(max(nonws_chars * 1.60, nonws_chars + 400)))
            )
        ):
            events.append({"pillar": "p1_loop_retry", "accepted": True, "strategy": tag, "under_emit_only": under_emit_only})
            return retry_md, calls
        if is_loop:
            events.append({"pillar": "p1_loop_truncate", "accepted": True})
            trunc_md = truncate_tail_repetition_loop(cur_md)
            trunc_md, _ = repair_unclosed_tables_before_next_block(trunc_md)
            return trunc_md, calls
        if is_length_trunc:
            repaired_md, n_repaired = repair_unclosed_tables_before_next_block(cur_md)
            if n_repaired > 0:
                events.append({"pillar": "p1_length_trunc_repair", "accepted": True, "repaired": n_repaired})
                return repaired_md, calls
            return cur_md, calls
        if is_unclosed:
            repaired_md, n_repaired = repair_unclosed_tables_before_next_block(cur_md)
            if n_repaired > 0:
                events.append({"pillar": "p1_unclosed_table_repair", "accepted": True, "repaired": n_repaired})
                return repaired_md, calls
        return cur_md, calls

    async def _run_p3_tables(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult,
        events: list[dict[str, Any]],
    ) -> tuple[str, int]:
        cfg = self.config
        calls = 0
        prose_lock_active = bool(cfg.enable_prose_byte_lock or self._zero_lora_v14plus_active())
        pp_tbl_55 = layout.blocks_by_category("table", min_conf=cfg.broadsheet_conf_thresh)
        pp_tbl_65 = [b for b in pp_tbl_55 if b.confidence >= cfg.missed_conf_thresh]

        def _guard_inplace_table_rewrite(prev_md: str, next_md: str, subpillar: str) -> str:
            if next_md != prev_md:
                if prose_lock_active and not verify_prose_byte_lock(prev_md, next_md):
                    events.append({"pillar": "prose_byte_lock_guard", "reverted": subpillar})
                    return prev_md
                swallowed, prev_fm, next_fm = check_formula_swallow_violation(prev_md, next_md)
                if swallowed:
                    events.append(
                        {
                            "pillar": "formula_swallow_guard",
                            "reverted": subpillar,
                            "prev_fm": prev_fm,
                            "next_fm": next_fm,
                        }
                    )
                    return prev_md
            return next_md

        cur_md, c_nyq = await self._run_p3_nyquist_38mp_table(
            image, cur_md, layout, events, _guard_inplace_table_rewrite
        )
        calls += c_nyq

        # P3a: Context-padded 2x split-table unification (with table_explicit_prompt fallback)
        matches = list(_TABLE_RE.finditer(cur_md))
        p3a_tbl_65 = pp_tbl_65
        coalesced_multisection = False
        if (
            cfg.enable_p3a_split_unify
            and is_uzhi_layout_backend(cfg.layout_backend)
            and len(pp_tbl_65) >= 2
            and len(matches) >= 2
            and len(matches) <= len(pp_tbl_65)
        ):
            p3a_tbl_65, coalesced_multisection = coalesce_uzhi_multisection_stacked_tables(
                cur_md, pp_tbl_65, layout, image.width, image.height
            )
            if coalesced_multisection:
                events.append(
                    {
                        "pillar": "p3a_uzhi_multisection_coalesce",
                        "accepted": True,
                        "before": len(pp_tbl_65),
                        "after": len(p3a_tbl_65),
                    }
                )
        if (
            cfg.enable_p3a_split_unify
            and 1 <= len(p3a_tbl_65) <= cfg.split_max_pp_tables
            and len(matches) > len(p3a_tbl_65)
            and len(matches) >= 2
        ):
            for blk in p3a_tbl_65:
                matches = list(_TABLE_RE.finditer(cur_md))
                if len(matches) <= len(p3a_tbl_65) or len(matches) < 2:
                    break
                crop = _crop_context_upscaled(
                    image,
                    blk.aabb(image.width, image.height),
                    pad_x=cfg.split_pad_x_px,
                    pad_y=cfg.split_pad_y_px,
                    scale_factor=cfg.split_upscale_factor,
                    max_pixels=cfg.split_max_pixels,
                )
                try:
                    raw_z = await self._invoke_vlm(crop, cfg.default_prompt, cfg.crop_max_tokens)
                    calls += 1
                    z_tbls = _TABLE_RE.findall(raw_z)
                    if len(z_tbls) != 1:
                        raw_z = await self._invoke_vlm(crop, cfg.table_explicit_prompt, cfg.crop_max_tokens)
                        calls += 1
                        z_tbls = _TABLE_RE.findall(raw_z)
                finally:
                    crop.close()
                if len(z_tbls) != 1:
                    events.append({"pillar": "p3a_split_unify", "accepted": False, "decision": "not_single_table"})
                    continue
                z_tbl = z_tbls[0]
                z_st = analyze_table_grid(z_tbl)
                done = False
                for i in range(len(matches)):
                    for j in range(i + 2, min(len(matches) + 1, i + 6)):
                        if any(len(cur_md[matches[k].end() : matches[k + 1].start()].strip()) > cfg.split_max_gap_chars for k in range(i, j - 1)):
                            continue
                        if _p3a_gaps_swallow_section_heading_or_source(
                            [cur_md[matches[k].end() : matches[k + 1].start()] for k in range(i, j - 1)],
                            z_tbl,
                        ):
                            events.append(
                                {
                                    "pillar": "p3a_split_unify",
                                    "accepted": False,
                                    "decision": "reject_p3a_inter_table_title_swallow",
                                }
                            )
                            continue
                        ok, reason = evaluate_split_table_unify_gate([matches[k].group(0) for k in range(i, j)], z_tbl, z_st)
                        events.append({"pillar": "p3a_split_unify", "accepted": ok, "decision": reason})
                        if ok:
                            cand_p3a = cur_md[: matches[i].start()] + z_tbl + cur_md[matches[j - 1].end() :]
                            swallowed, prev_fm, next_fm = check_formula_swallow_violation(cur_md, cand_p3a)
                            if swallowed:
                                events.append(
                                    {
                                        "pillar": "formula_swallow_guard",
                                        "reverted": "p3a_split_unify",
                                        "prev_fm": prev_fm,
                                        "next_fm": next_fm,
                                    }
                                )
                                continue
                            cur_md = cand_p3a
                            done = True
                            break
                    if done:
                        break

        # P3b: Missed-table-only splicing (NEVER overwrites healthy 1-Pass tables!)
        pred_tables = _TABLE_RE.findall(cur_md)
        p3b_crop_cache: dict[int, list[str]] = {}
        if cfg.enable_p3b_missed_table_only and len(pp_tbl_65) > len(pred_tables) >= 1 and len(pp_tbl_65) <= cfg.missed_max_pp_tables:
            for blk_idx, blk in enumerate(pp_tbl_65):
                crop = prepare_table_polygon_crop(image, blk, pad_px=cfg.missed_table_pad_px)
                try:
                    raw_z = await self._invoke_vlm(crop, cfg.default_prompt, cfg.crop_max_tokens)
                    calls += 1
                    z_tbls = _TABLE_RE.findall(raw_z)
                    if not z_tbls:
                        raw_z = await self._invoke_vlm(crop, cfg.table_explicit_prompt, cfg.crop_max_tokens)
                        calls += 1
                        z_tbls = _TABLE_RE.findall(raw_z)
                finally:
                    crop.close()
                p3b_crop_cache[blk_idx] = list(z_tbls)
                for z_tbl in z_tbls:
                    z_st = analyze_table_grid(z_tbl)
                    if not z_st.valid_html or z_st.is_ragged or z_st.max_cols < 3 or z_st.nonempty_cells < 4 or _has_table_repetition_loop(z_tbl):
                        continue
                    if max((_token_f1_and_jaccard(p, z_tbl)[3] for p in pred_tables), default=0.0) >= 0.22:
                        continue
                    span = find_inplace_splice_span(cur_md, z_tbl, min_jaccard=0.38)
                    if span is not None:
                        bi, bj, jacc = span
                        blks = cur_md.split("\n\n")
                        violates_fm_lock, n_fm_spans = _p3b_slice_violates_formula_lock(blks[bi:bj])
                        if violates_fm_lock:
                            events.append(
                                {
                                    "pillar": "p3b_missed_splice",
                                    "accepted": False,
                                    "decision": "reject_p3b_formula_lock",
                                    "replaced_formulas": n_fm_spans,
                                }
                            )
                            continue
                        violates_pc_lock, pc_reason = _p3b_slice_violates_prose_or_code_lock(blks[bi:bj])
                        if violates_pc_lock:
                            events.append(
                                {
                                    "pillar": "p3b_missed_splice",
                                    "accepted": False,
                                    "decision": pc_reason,
                                }
                            )
                            continue
                        blks[bi:bj] = [z_tbl]
                        cur_md = "\n\n".join(blks)
                        pred_tables = _TABLE_RE.findall(cur_md)
                        events.append({"pillar": "p3b_missed_splice", "accepted": True, "jacc": round(jacc, 4)})
        elif (
            cfg.enable_p3b_missed_table_only
            and is_uzhi_layout_backend(cfg.layout_backend)
            and len(pred_tables) == 0
            and pp_tbl_65
            and "images/bbox_" in cur_md
        ):
            img_tbl_groups = find_img_overlapping_tables(
                cur_md, pp_tbl_65[: cfg.missed_max_pp_tables], image.width, image.height
            )
            if img_tbl_groups:
                pieces: list[str] = []
                cursor = 0
                total_rescued = 0
                for m_img, img_box, matched_blks in img_tbl_groups:
                    rescued_for_img: list[str] = []
                    rescued_boxes: list[tuple[float, float, float, float]] = []
                    for blk in matched_blks[: cfg.missed_max_pp_tables]:
                        crop = prepare_table_polygon_crop(image, blk, pad_px=cfg.missed_table_pad_px)
                        try:
                            raw_z = await self._invoke_vlm(crop, cfg.default_prompt, cfg.crop_max_tokens)
                            calls += 1
                            z_tbls = _TABLE_RE.findall(raw_z)
                            if not z_tbls:
                                raw_z = await self._invoke_vlm(crop, cfg.table_explicit_prompt, cfg.crop_max_tokens)
                                calls += 1
                                z_tbls = _TABLE_RE.findall(raw_z)
                        finally:
                            crop.close()
                        for z_tbl in z_tbls:
                            z_st = analyze_table_grid(z_tbl)
                            if (
                                not z_st.valid_html
                                or z_st.is_ragged
                                or z_st.max_cols < 2
                                or z_st.num_rows < 2
                                or z_st.nonempty_cells < 4
                                or _has_table_repetition_loop(z_tbl)
                                or _is_spurious_mcq_cloze_table(z_tbl)
                            ):
                                continue
                            if max((_token_f1_and_jaccard(p, z_tbl)[3] for p in rescued_for_img), default=0.0) >= 0.50:
                                continue
                            rescued_for_img.append(z_tbl)
                            rescued_boxes.append(blk.aabb(image.width, image.height))
                    pieces.append(cur_md[cursor : m_img.start()])
                    if rescued_for_img:
                        img_area = max(1.0, (img_box[2] - img_box[0]) * (img_box[3] - img_box[1]))
                        cov_area = sum(
                            max(0.0, (min(img_box[2], tb[2]) - max(img_box[0], tb[0])))
                            * max(0.0, (min(img_box[3], tb[3]) - max(img_box[1], tb[1])))
                            for tb in rescued_boxes
                        )
                        joined_tbls = "\n\n".join(rescued_for_img)
                        if cov_area >= 0.70 * img_area:
                            pieces.append(joined_tbls)
                        else:
                            pieces.append(m_img.group(0) + "\n\n" + joined_tbls)
                        total_rescued += len(rescued_for_img)
                    else:
                        pieces.append(m_img.group(0))
                    cursor = m_img.end()
                if total_rescued > 0:
                    pieces.append(cur_md[cursor:])
                    cur_md = "".join(pieces)
                    pred_tables = _TABLE_RE.findall(cur_md)
                    events.append(
                        {"pillar": "p3b_zero_table_img_rescue", "accepted": True, "tables": total_rescued}
                    )

        # P3b_merged_table_split: 2 cleanly separated PP table boxes falsely merged into 1 HTML table
        matches = list(_TABLE_RE.finditer(cur_md))
        if cfg.enable_p3b_merged_table_split and not coalesced_multisection and len(pp_tbl_65) == 2 and len(matches) == 1:
            box_0 = pp_tbl_65[0].aabb(image.width, image.height)
            box_1 = pp_tbl_65[1].aabb(image.width, image.height)
            multisection_veto = is_uzhi_layout_backend(cfg.layout_backend) and is_multisection_single_table_pair(
                box_0, box_1, matches[0].group(0), layout, image.width, image.height
            )
            if multisection_veto:
                events.append(
                    {
                        "pillar": "p3b_merged_table_split",
                        "accepted": False,
                        "decision": "veto_multisection_single_table",
                    }
                )
            sep_ok, sep_iou, sep_gap = (
                (False, 0.0, 0)
                if multisection_veto
                else are_table_boxes_cleanly_separated(
                    box_0,
                    box_1,
                    max_iou=cfg.merged_split_max_iou,
                    min_gap_px=cfg.merged_split_min_gap_px,
                )
            )
            if sep_ok:
                v_gap = max(box_1[1] - box_0[3], box_0[1] - box_1[3])
                h_gap = max(box_1[0] - box_0[2], box_0[0] - box_1[2])
                ordered_blks = sorted(
                    [(0, pp_tbl_65[0], box_0), (1, pp_tbl_65[1], box_1)],
                    key=lambda item: (item[2][1], item[2][0]) if v_gap >= h_gap else (item[2][0], item[2][1]),
                )
                split_cands: list[str] = []
                for orig_idx, blk, _bb in ordered_blks:
                    cached = p3b_crop_cache.get(orig_idx)
                    if cached is not None and len(cached) == 1:
                        z_tbls = cached
                    else:
                        crop = prepare_table_polygon_crop(image, blk, pad_px=cfg.missed_table_pad_px)
                        try:
                            raw_z = await self._invoke_vlm(crop, cfg.default_prompt, cfg.crop_max_tokens)
                            calls += 1
                            z_tbls = _TABLE_RE.findall(raw_z)
                            if len(z_tbls) != 1:
                                raw_z = await self._invoke_vlm(crop, cfg.table_explicit_prompt, cfg.crop_max_tokens)
                                calls += 1
                                z_tbls = _TABLE_RE.findall(raw_z)
                        finally:
                            crop.close()
                    if len(z_tbls) != 1:
                        split_cands = []
                        break
                    split_cands.append(z_tbls[0])
                if len(split_cands) == 2:
                    merged_html = matches[0].group(0)
                    ok, reason = evaluate_merged_table_split_gate(merged_html, split_cands[0], split_cands[1])
                    events.append(
                        {
                            "pillar": "p3b_merged_table_split",
                            "accepted": ok,
                            "decision": reason,
                            "iou": round(sep_iou, 4),
                            "gap_px": int(sep_gap),
                        }
                    )
                    if ok:
                        cur_md = (
                            cur_md[: matches[0].start()]
                            + split_cands[0]
                            + "\n\n"
                            + split_cands[1]
                            + cur_md[matches[0].end() :]
                        )
                else:
                    events.append(
                        {
                            "pillar": "p3b_merged_table_split",
                            "accepted": False,
                            "decision": "not_two_single_tables",
                        }
                    )

        # P3c-v2 (+ v3.61 ultra-dense multi-table broadsheet 4-band rescue): Full-width table-safe vertical bands
        ran_vertical_bands = False
        matches = list(_TABLE_RE.finditer(cur_md))
        px = image.width * image.height
        ar = image.height / float(max(1, image.width))
        is_downscaled = px > cfg.max_input_pixels > 0
        is_tall_multi = ar >= cfg.vertband_tall_aspect_thresh and px >= cfg.vertband_tall_min_pixels and len(pp_tbl_55) >= 2
        is_ultradense_table_page = len(pp_tbl_55) > cfg.p3c_crop_max_tables and px >= cfg.broadsheet_min_pixels
        if (
            cfg.enable_p3c_vertical_bands
            and pp_tbl_55
            and (matches or is_ultradense_table_page)
            and (is_downscaled or is_tall_multi or is_ultradense_table_page)
        ):
            ran_vertical_bands = True
            pred_tables = [m.group(0) for m in matches]
            if is_ultradense_table_page and len(pp_tbl_55) >= 50:
                n_bands = 4
            elif ar >= 1.95 or px >= 20_000_000 or is_ultradense_table_page:
                n_bands = 3
            else:
                n_bands = 2
            cands_vb: list[tuple[str, TableGridStats]] = []
            bands = build_table_safe_vertical_bands(
                image.width,
                image.height,
                pp_tbl_55,
                n_bands=n_bands,
                overlap_frac=0.02 if is_ultradense_table_page else 0.04,
                table_pad_px=36 if is_ultradense_table_page else 64,
            )

            async def _read_vert_band(y1: int, y2: int) -> str:
                band = image.crop((0, y1, image.width, y2))
                bw, bh = band.size
                work = band
                if (is_tall_multi or is_ultradense_table_page) and bw * bh < 4_500_000:
                    max_sc = 1.8 if is_ultradense_table_page else 1.5
                    sc = min(max_sc, (5_500_000.0 / float(max(1, bw * bh))) ** 0.5)
                    if sc > 1.05:
                        work = band.resize(
                            (max(28, int(round(bw * sc))), max(28, int(round(bh * sc)))),
                            Image.Resampling.LANCZOS,
                        )
                work_r = _resize_max_pixels(work, cfg.vertband_max_pixels)
                try:
                    return await self._invoke_vlm(work_r, cfg.default_prompt, cfg.vertband_band_max_tokens)
                finally:
                    if work_r is not work:
                        work_r.close()
                    if work is not band:
                        work.close()
                    band.close()

            seal_boxes_vb = (
                [b.aabb(image.width, image.height) for b in layout.blocks_by_category("seal", min_conf=0.30)]
                if cfg.enable_seal_table_guard
                else []
            )
            page_has_seal_table_vb = False
            if cfg.enable_seal_table_guard:
                from uzhi_ocr_luma.seal_table_guard import assess_table_red_seal_risk

                for tb_vb in pp_tbl_55:
                    bx1_v, by1_v, bx2_v, by2_v = tb_vb.aabb(image.width, image.height)
                    sov_v = any(
                        min(bx2_v, sx2) > max(bx1_v, sx1) and min(by2_v, sy2) > max(by1_v, sy1)
                        for sx1, sy1, sx2, sy2 in seal_boxes_vb
                    )
                    rc_v = image.crop((max(0, bx1_v), max(0, by1_v), min(image.width, bx2_v), min(image.height, by2_v)))
                    try:
                        if assess_table_red_seal_risk(rc_v, seal_overlap=sov_v).block_substrip_recrop:
                            page_has_seal_table_vb = True
                            break
                    finally:
                        rc_v.close()
            if page_has_seal_table_vb:
                ran_vertical_bands = False
                events.append(
                    {
                        "pillar": "seal_table_guard",
                        "action": "skip_vertical_bands_substrip",
                        "accepted": True,
                        "reason": "dense_interior_red_seal",
                    }
                )
            else:
                band_outputs = await asyncio.gather(*(_read_vert_band(y1, y2) for y1, y2 in bands))
                calls += len(band_outputs)
                ultradense_assembled = False
                if is_ultradense_table_page:
                    clean_bands: list[str] = []
                    seen_tables: list[str] = []
                    all_bands_ok = True
                    for raw_b in band_outputs:
                        cb = _collapse_inline_repeats_linear(raw_b.strip())
                        n_open = len(re.findall(r"<table\b", cb, re.I))
                        n_close = len(re.findall(r"</table>", cb, re.I))
                        if n_open > n_close and (n_open - n_close) <= 2 and n_close >= 4:
                            last_end = cb.lower().rfind("</table>")
                            if last_end > 0:
                                cb = cb[: last_end + len("</table>")].strip()
                                n_open = len(re.findall(r"<table\b", cb, re.I))
                                n_close = len(re.findall(r"</table>", cb, re.I))
                        if not cb or detect_severe_repetition_loop(cb)[0] or n_open != n_close:
                            all_bands_ok = False
                            break
                        out_pieces: list[str] = []
                        cursor_b = 0
                        for tm in _TABLE_RE.finditer(cb):
                            out_pieces.append(cb[cursor_b : tm.start()])
                            t_html = tm.group(0)
                            is_dup = any(_token_f1_and_jaccard(prev_t, t_html)[3] >= 0.55 for prev_t in seen_tables[-12:])
                            if not is_dup:
                                out_pieces.append(t_html)
                                seen_tables.append(t_html)
                            cursor_b = tm.end()
                        out_pieces.append(cb[cursor_b:])
                        clean_bands.append("".join(out_pieces).strip())
                    if all_bands_ok and clean_bands:
                        assembled_md = "\n\n".join(b for b in clean_bands if b)
                        asm_tbls = _TABLE_RE.findall(assembled_md)
                        asm_valid = sum(1 for t in asm_tbls if analyze_table_grid(t).valid_html)
                        cur_open = len(re.findall(r"<table\b", cur_md, re.I))
                        cur_close = len(re.findall(r"</table>", cur_md, re.I))
                        cur_broken = (cur_open != cur_close) or detect_severe_repetition_loop(cur_md)[0]
                        cur_nonws = len(re.sub(r"\s+", "", cur_md))
                        asm_nonws = len(re.sub(r"\s+", "", assembled_md))
                        cur_valid = sum(1 for t in pred_tables if analyze_table_grid(t).valid_html)
                        should_use_asm = (
                            asm_valid >= 10
                            and asm_nonws >= int(0.80 * max(1, cur_nonws))
                            and (
                                cur_broken
                                or asm_valid >= cur_valid + 3
                                or (asm_valid >= cur_valid and asm_nonws >= int(1.05 * max(1, cur_nonws)))
                            )
                        )
                        events.append(
                            {
                                "pillar": "p3c_ultradense_4band_assembly",
                                "accepted": should_use_asm,
                                "n_bands": len(bands),
                                "pp_tables": len(pp_tbl_55),
                                "cur_valid_tables": cur_valid,
                                "asm_valid_tables": asm_valid,
                                "cur_broken": cur_broken,
                                "cur_nonws": cur_nonws,
                                "asm_nonws": asm_nonws,
                            }
                        )
                        if should_use_asm:
                            cur_md = assembled_md
                            ultradense_assembled = True
                if not ultradense_assembled:
                    for raw_b in band_outputs:
                        for tbl_h in _TABLE_RE.findall(raw_b):
                            cands_vb.append((tbl_h, analyze_table_grid(tbl_h)))
                    repl_vb: dict[int, str] = {}
                    outside_vb_md = _TABLE_RE.sub("\n\n", cur_md)
                    for idx, p_tbl in enumerate(pred_tables):
                        best_z = max(
                            ((_token_f1_and_jaccard(p_tbl, zt)[3], zt, zs) for zt, zs in cands_vb),
                            key=lambda x: x[0],
                            default=None,
                        )
                        if best_z is not None and best_z[0] >= 0.35:
                            ok, reason = evaluate_structural_recovery_gate(
                                p_tbl, best_z[1], analyze_table_grid(p_tbl), best_z[2]
                            )
                            if ok:
                                sibs_vb = [pred_tables[j] for j in range(len(pred_tables)) if j != idx]
                                ok, bleed_why = check_stage4b_bbox_bleed_and_col0_clip(
                                    p_tbl, best_z[1], outside_vb_md, sibling_tables_md=sibs_vb
                                )
                                if not ok:
                                    reason = bleed_why
                            events.append(
                                {"pillar": "p3c_vertical_bands", "table_idx": idx, "accepted": ok, "decision": reason}
                            )
                            if ok:
                                repl_vb[idx] = best_z[1]
                    if repl_vb:
                        pre_vb = cur_md
                        pieces, cursor = [], 0
                        for idx, m in enumerate(matches):
                            pieces.extend([cur_md[cursor : m.start()], repl_vb.get(idx, m.group(0))])
                            cursor = m.end()
                        pieces.append(cur_md[cursor:])
                        cur_md = _guard_inplace_table_rewrite(pre_vb, "".join(pieces), "p3c_vertical_bands")

        # P3d: In-domain full-page high-res structural recovery for ragged Stage-1 tables
        matches = list(_TABLE_RE.finditer(cur_md))
        if cfg.enable_p3d_ragged_fullpage and matches and 0 < px <= cfg.ragged_fullpage_max_orig_pixels:
            p_stats_list = [analyze_table_grid(m.group(0)) for m in matches]
            if any(st.is_ragged for st in p_stats_list):
                scale = min(
                    float(cfg.ragged_fullpage_scale_factor),
                    (float(cfg.ragged_fullpage_target_pixels) / float(max(1, px))) ** 0.5,
                )
                if scale > 1.05:
                    im_hi = image.resize(
                        (max(28, int(round(image.width * scale))), max(28, int(round(image.height * scale)))),
                        Image.Resampling.LANCZOS,
                    )
                    try:
                        cand_md = await self._invoke_vlm(im_hi, cfg.default_prompt, cfg.max_tokens)
                        calls += 1
                    finally:
                        im_hi.close()
                    c_tbls = [(t, analyze_table_grid(t)) for t in _TABLE_RE.findall(cand_md)]
                    repl_rg: dict[int, str] = {}
                    for idx, (m, p_st) in enumerate(zip(matches, p_stats_list, strict=True)):
                        if not p_st.is_ragged:
                            continue
                        p_tbl = m.group(0)
                        best_z = max(
                            ((_token_f1_and_jaccard(p_tbl, zt)[3], zt, zs) for zt, zs in c_tbls),
                            key=lambda x: x[0],
                            default=None,
                        )
                        if best_z is not None and best_z[0] >= 0.40:
                            ok, reason = evaluate_structural_recovery_gate(p_tbl, best_z[1], p_st, best_z[2], min_f1=0.85)
                            if ok:
                                outside_prose_rg = _TABLE_RE.sub("\n\n", cur_md)
                                sib_rg = [m2.group(0) for j2, m2 in enumerate(matches) if j2 != idx]
                                b_ok, b_why = check_stage4b_bbox_bleed_and_col0_clip(
                                    p_tbl, best_z[1], outside_prose_rg, sibling_tables_md=sib_rg
                                )
                                if not b_ok:
                                    ok, reason = False, b_why
                            events.append({"pillar": "p3d_ragged_fullpage", "table_idx": idx, "accepted": ok, "decision": reason})
                            if ok:
                                repl_rg[idx] = best_z[1]
                    if repl_rg:
                        pre_rg = cur_md
                        pieces, cursor = [], 0
                        for idx, m in enumerate(matches):
                            pieces.extend([cur_md[cursor : m.start()], repl_rg.get(idx, m.group(0))])
                            cursor = m.end()
                        pieces.append(cur_md[cursor:])
                        cur_md = _guard_inplace_table_rewrite(pre_rg, "".join(pieces), "p3d_ragged_fullpage")

        # P3c-v3: Universal broadsheet & ragged-table polygon crop upgrade (G1/G2/G3/G4)
        if cfg.enable_p3c_crop_upgrade and pp_tbl_55 and len(pp_tbl_55) <= cfg.p3c_crop_max_tables:
            pre_crop = cur_md
            next_crop, c_crop = await self._run_p3c_crop_upgrade(image, cur_md, layout, pp_tbl_55, events)
            cur_md = _guard_inplace_table_rewrite(pre_crop, next_crop, "p3c_crop_upgrade")
            calls += c_crop
        elif not ran_vertical_bands and cfg.enable_p3c_broadsheet_clusters:
            matches = list(_TABLE_RE.finditer(cur_md))
            is_dense = (image.width * image.height >= cfg.broadsheet_min_pixels) or (len(layout.blocks) >= cfg.broadsheet_min_blocks)
            if matches and cfg.broadsheet_min_tables <= len(pp_tbl_55) <= cfg.broadsheet_max_tables and is_dense:
                pred_tables = [m.group(0) for m in matches]
                replacements: dict[int, str] = {}
                for bb in build_d2ro_table_clusters(pp_tbl_55, image.width, image.height, max_clusters=cfg.broadsheet_max_clusters):
                    crop = image.crop(bb)
                    try:
                        raw_t = await self._invoke_vlm(crop, cfg.default_prompt, cfg.crop_max_tokens)
                        calls += 1
                    finally:
                        crop.close()
                    for z_tbl in _TABLE_RE.findall(raw_t):
                        best_idx, best_jacc = max(
                            ((i, _token_f1_and_jaccard(pt, z_tbl)[3]) for i, pt in enumerate(pred_tables)),
                            key=lambda x: x[1],
                            default=(-1, 0.0),
                        )
                        if best_idx >= 0 and best_jacc >= 0.38:
                            ok, reason = evaluate_broadsheet_upgrade_gate(
                                pred_tables[best_idx], z_tbl, analyze_table_grid(pred_tables[best_idx]), analyze_table_grid(z_tbl)
                            )
                            if ok:
                                outside_bs_md = _TABLE_RE.sub("\n\n", cur_md)
                                sibs_bs = [pred_tables[j] for j in range(len(pred_tables)) if j != best_idx]
                                ok, bleed_why = check_stage4b_bbox_bleed_and_col0_clip(
                                    pred_tables[best_idx], z_tbl, outside_bs_md, sibling_tables_md=sibs_bs
                                )
                                if not ok:
                                    reason = bleed_why
                            events.append({"pillar": "p3c_broadsheet_upgrade", "table_idx": best_idx, "accepted": ok, "decision": reason})
                            if ok:
                                replacements[best_idx] = z_tbl
                if replacements:
                    pre_bs = cur_md
                    pieces, cursor = [], 0
                    for idx, m in enumerate(matches):
                        pieces.extend([cur_md[cursor : m.start()], replacements.get(idx, m.group(0))])
                        cursor = m.end()
                    pieces.append(cur_md[cursor:])
                    cur_md = _guard_inplace_table_rewrite(pre_bs, "".join(pieces), "p3c_broadsheet_clusters")

        # P3e: Universal 90-deg rotated landscape table upright crop re-read
        if cfg.enable_p3e_rotated_table_upright and 1 <= len(pp_tbl_65) <= 2:
            pre_rot = cur_md
            next_rot, c_rot = await self._run_p3e_rotated_table_upright(image, cur_md, pp_tbl_65, events)
            cur_md = _guard_inplace_table_rewrite(pre_rot, next_rot, "p3e_rotated_table_upright")
            calls += c_rot

        # P3f: Ultra-conservative near-exact & subset-shadow duplicate HTML table suppressor
        cur_md, n_dup_tbls = dedup_near_exact_duplicate_tables(cur_md, min_pp_tables=len(pp_tbl_65))
        if n_dup_tbls > 0:
            events.append({"pillar": "p3f_dup_table_dedup", "accepted": True, "dropped": n_dup_tbls})

        return cur_md, calls

    async def _run_p3c_crop_upgrade(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult,
        pp_tbl_55: list[PPDocLayoutV4Block],
        events: list[dict[str, Any]],
    ) -> tuple[str, int]:
        """P3c-v3: Universal broadsheet & ragged-table polygon crop upgrade (G1/G2/G3/G4)."""
        cfg = self.config
        matches = list(_TABLE_RE.finditer(cur_md))
        if not matches:
            return cur_md, 0
        pred_tables = [m.group(0) for m in matches]
        pred_stats = [analyze_table_grid(t) for t in pred_tables]

        px = image.width * image.height
        is_broadsheet = (
            len(pp_tbl_55) >= 3
            and (len(layout.blocks) >= cfg.p3c_crop_broadsheet_min_blocks or px >= cfg.p3c_crop_broadsheet_min_pixels)
        ) or (len(pp_tbl_55) >= 2 and len(layout.blocks) >= cfg.p3c_crop_broadsheet_min_blocks)
        has_ragged = any((not st.valid_html) or (st.is_ragged and st.max_cols >= 3) for st in pred_stats)
        if not (is_broadsheet or has_ragged):
            return cur_md, 0

        sorted_blks = sorted(
            pp_tbl_55,
            key=lambda b: (
                int(getattr(b, "reading_order_rank", 9999)),
                float(min(pt[1] for pt in b.polygon)) if b.polygon else 0.0,
            ),
        )
        calls = 0
        seal_boxes = [b.aabb(image.width, image.height) for b in layout.blocks_by_category("seal", min_conf=0.30)]
        cand_tables: list[tuple[PPDocLayoutV4Block, str, TableGridStats, bool]] = []
        for blk in sorted_blks:
            raw_crop = prepare_table_polygon_crop(image, blk, pad_px=cfg.missed_table_pad_px)
            bx1, by1, bx2, by2 = blk.aabb(image.width, image.height)
            seal_overlap = any(
                min(bx2, sx2) > max(bx1, sx1) and min(by2, sy2) > max(by1, sy1)
                for sx1, sy1, sx2, sy2 in seal_boxes
            )
            if cfg.enable_seal_table_guard:
                from uzhi_ocr_luma.seal_table_guard import protect_seal_occluded_table_crop

                protected = protect_seal_occluded_table_crop(raw_crop, seal_overlap=seal_overlap, pad_px=0)
                has_red_seal = protected.suppressed
                work_raw = protected.image
            else:
                has_red_seal, _red_ratio, _ = detect_red_seal_in_crop(raw_crop, seal_overlap=seal_overlap)
                if has_red_seal:
                    work_raw, _ = suppress_red_seal_rgb(raw_crop)
                else:
                    work_raw = raw_crop
            blur_v = compute_ink_laplacian_blur_var(work_raw)
            is_blurry = (blur_v > 1e-3) and (blur_v < INK_BLUR_VAR_THRESH)
            crop = _upscale_crop_if_small(
                work_raw,
                min_short_side=cfg.p3c_crop_min_short_side,
                max_pixels=cfg.p3c_crop_max_pixels,
            )
            if is_blurry or has_red_seal:
                sharp_crop, _ = sharpen_blurry_crop(
                    crop,
                    blur_var_thresh=1e9 if has_red_seal else INK_BLUR_VAR_THRESH,
                    use_ink_metric=True,
                )
                if crop is not work_raw and crop is not raw_crop:
                    crop.close()
                crop = sharp_crop
            try:
                raw1 = await self._invoke_vlm(crop, cfg.default_prompt, cfg.crop_max_tokens)
                calls += 1
                t1 = _TABLE_RE.findall(raw1)
                best_tbls = t1
                need_tbl_prompt = (not t1) or (
                    is_broadsheet
                    and len(t1) == 1
                    and (
                        analyze_table_grid(t1[0]).is_ragged
                        or (len(layout.blocks) >= cfg.p3c_crop_broadsheet_min_blocks and analyze_table_grid(t1[0]).mode_cols <= 5)
                    )
                )
                if need_tbl_prompt:
                    raw2 = await self._invoke_vlm(crop, cfg.table_explicit_prompt, cfg.crop_max_tokens)
                    calls += 1
                    t2 = _TABLE_RE.findall(raw2)
                    if t2 and not t1:
                        best_tbls = t2
                    elif len(t1) == 1 and len(t2) == 1:
                        s1, s2 = analyze_table_grid(t1[0]), analyze_table_grid(t2[0])
                        cp12, _, _ = _char_preservation(t1[0], t2[0])
                        if s2.valid_html and not s2.is_ragged and cp12 >= 0.85:
                            if (s1.is_ragged or not s1.valid_html) or (
                                s2.mode_cols > s1.mode_cols
                                and s2.nonempty_cells >= int(1.15 * max(1, s1.nonempty_cells))
                            ):
                                best_tbls = t2
            finally:
                if crop is not work_raw and crop is not raw_crop:
                    crop.close()
                if work_raw is not raw_crop:
                    work_raw.close()
                raw_crop.close()

            for zt in best_tbls:
                zst = analyze_table_grid(zt)
                if (
                    zst.valid_html
                    and not zst.is_ragged
                    and zst.num_rows >= 2
                    and zst.max_cols >= 2
                    and not _has_table_repetition_loop(zt)
                ):
                    cand_tables.append((blk, zt, zst, has_red_seal))

        if not cand_tables:
            return cur_md, calls

        replacements: dict[int, str] = {}
        used_cands: set[int] = set()

        if is_broadsheet:
            for pi, (pt, pst) in enumerate(zip(pred_tables, pred_stats, strict=True)):
                if pst.mode_cols < 8:
                    continue
                other_preds = [pred_tables[j] for j in range(len(pred_tables)) if j != pi]
                sub_idxs: list[int] = []
                for ci, (_, zt, zst, _) in enumerate(cand_tables):
                    if zst.mode_cols > 6:
                        continue
                    if other_preds and is_duplicate_of_sibling_table(zt, pt, other_preds):
                        continue
                    rec_p, prec_z, _, _ = _token_f1_and_jaccard(pt, zt)
                    if prec_z >= 0.65 and rec_p >= 0.12:
                        sub_idxs.append(ci)
                if len(sub_idxs) >= 2:
                    chosen: list[int] = []
                    for ci in sub_idxs:
                        if all(_token_f1_and_jaccard(cand_tables[ci][1], cand_tables[cj][1])[3] < 0.18 for cj in chosen):
                            chosen.append(ci)
                    if len(chosen) >= 2:
                        union_html = "\n\n".join(cand_tables[ci][1] for ci in chosen)
                        u_rec, _, _, _ = _token_f1_and_jaccard(pt, union_html)
                        u_cp, _, _ = _char_preservation(pt, union_html)
                        if u_rec >= 0.65 and u_cp >= 0.80:
                            replacements[pi] = union_html
                            used_cands.update(chosen)
                            events.append(
                                {"pillar": "p3c_G4_unmerge_giant", "table_idx": pi, "accepted": True, "parts": len(chosen)}
                            )

        outside_prose_md = _TABLE_RE.sub("\n\n", cur_md)
        for ci, (_, zt, zst, cand_has_seal) in enumerate(cand_tables):
            if ci in used_cands:
                continue
            best_idx, best_score = -1, 0.0
            for pi, pt in enumerate(pred_tables):
                if pi in replacements:
                    continue
                rec_p, _, f1, jacc = _token_f1_and_jaccard(pt, zt)
                sc_val = f1 if f1 >= 0.35 else jacc
                if f1 >= 0.40 and len(zt) > len(pt) * 1.15:
                    sc_val = max(sc_val, 0.5 * (f1 + rec_p))
                if sc_val > best_score:
                    best_score = sc_val
                    best_idx = pi
            if best_idx >= 0 and best_score >= 0.38:
                siblings = [pred_tables[j] for j in range(len(pred_tables)) if j != best_idx]
                if siblings and is_duplicate_of_sibling_table(zt, pred_tables[best_idx], siblings):
                    events.append(
                        {
                            "pillar": "p3c_crop_upgrade",
                            "table_idx": best_idx,
                            "accepted": False,
                            "decision": "reject_duplicate_of_sibling",
                        }
                    )
                    continue
                ok, reason = evaluate_table_upgrade_gate_v4(
                    pred_tables[best_idx],
                    zt,
                    pred_stats[best_idx],
                    zst,
                    allow_cosmetic_ragged_fix=(
                        is_broadsheet and len(layout.blocks) >= cfg.p3c_crop_broadsheet_min_blocks
                    ),
                )
                if ok:
                    bleed_ok, bleed_why = check_stage4b_bbox_bleed_and_col0_clip(
                        pred_tables[best_idx],
                        zt,
                        outside_prose_md,
                        sibling_tables_md=siblings,
                    )
                    if not bleed_ok:
                        events.append(
                            {
                                "pillar": "p3c_broadsheet_upgrade" if is_broadsheet else "p3c_crop_upgrade",
                                "table_idx": best_idx,
                                "accepted": False,
                                "decision": bleed_why,
                            }
                        )
                        continue
                    if cfg.enable_seal_table_guard and cand_has_seal:
                        from uzhi_ocr_luma.seal_table_guard import evaluate_seal_table_numeric_integrity

                        num_dec = evaluate_seal_table_numeric_integrity(pred_tables[best_idx], zt)
                        if not num_dec.accepted:
                            events.append(
                                {
                                    "pillar": "seal_table_guard",
                                    "table_idx": best_idx,
                                    "accepted": False,
                                    "decision": num_dec.reason,
                                    "numeric_retention": num_dec.numeric_retention,
                                }
                            )
                            continue
                    events.append(
                        {
                            "pillar": "p3c_broadsheet_upgrade" if is_broadsheet else "p3c_crop_upgrade",
                            "table_idx": best_idx,
                            "accepted": True,
                            "decision": reason,
                        }
                    )
                    replacements[best_idx] = zt
                    used_cands.add(ci)

        if not replacements:
            return cur_md, calls
        pieces, cursor = [], 0
        for idx, m in enumerate(matches):
            pieces.extend([cur_md[cursor : m.start()], replacements.get(idx, m.group(0))])
            cursor = m.end()
        pieces.append(cur_md[cursor:])
        return "".join(pieces), calls

    async def _run_p3e_rotated_table_upright(
        self,
        image: Image.Image,
        cur_md: str,
        pp_tbl_65: list[PPDocLayoutV4Block],
        events: list[dict[str, Any]],
    ) -> tuple[str, int]:
        """P3e: Universal 90-deg rotated landscape table upright crop re-read."""
        cfg = self.config
        matches = list(_TABLE_RE.finditer(cur_md))
        if len(matches) != len(pp_tbl_65):
            return cur_md, 0
        pred_tables = [m.group(0) for m in matches]
        pred_stats = [analyze_table_grid(t) for t in pred_tables]

        sorted_blks = sorted(
            pp_tbl_65,
            key=lambda b: (
                int(getattr(b, "reading_order_rank", 9999)),
                float(min(pt[1] for pt in b.polygon)) if b.polygon else 0.0,
            ),
        )
        calls = 0
        replacements: dict[int, str] = {}
        for idx, (blk, p_tbl, p_st) in enumerate(zip(sorted_blks, pred_tables, pred_stats, strict=True)):
            x0, y0, x1, y1 = blk.aabb(image.width, image.height)
            bw, bh = x1 - x0, y1 - y0
            if bw < 40 or bh / float(max(1, bw)) < cfg.p3e_min_aspect_ratio:
                continue
            is_wide_table = p_st.mode_cols >= cfg.p3e_min_cols and (
                p_st.mode_cols >= 0.55 * p_st.num_rows or (p_st.is_ragged and p_st.max_cols >= 10)
            )
            if not is_wide_table:
                continue
            pad = cfg.missed_table_pad_px
            raw_crop = image.crop(
                (max(0, x0 - pad), max(0, y0 - pad), min(image.width, x1 + pad), min(image.height, y1 + pad))
            ).convert("RGB")
            try:
                if not _is_crop_vertically_oriented(raw_crop):
                    continue
                rot_cw = raw_crop.transpose(Image.Transpose.ROTATE_270)
                work = _upscale_crop_if_small(
                    rot_cw, min_short_side=cfg.p3e_min_short_side, max_pixels=cfg.p3e_max_pixels, max_scale=2.2
                )
                try:
                    raw_out = await self._invoke_vlm(work, cfg.default_prompt, max(cfg.crop_max_tokens, 8192))
                    calls += 1
                finally:
                    if work is not rot_cw:
                        work.close()
                    rot_cw.close()
            finally:
                raw_crop.close()

            z_tbls = _TABLE_RE.findall(raw_out)
            if not z_tbls:
                events.append(
                    {"pillar": "p3e_rotated_table_upright", "table_idx": idx, "accepted": False, "decision": "no_table"}
                )
                continue
            z_tbl = max(z_tbls, key=len)
            z_st = analyze_table_grid(z_tbl)
            ok, reason = evaluate_rotated_table_upright_gate(p_tbl, z_tbl, p_st, z_st)
            events.append(
                {
                    "pillar": "p3e_rotated_table_upright",
                    "table_idx": idx,
                    "accepted": ok,
                    "decision": reason,
                    "orig_rc": f"{p_st.num_rows}x{p_st.mode_cols}",
                    "cand_rc": f"{z_st.num_rows}x{z_st.mode_cols}",
                }
            )
            if ok:
                replacements[idx] = z_tbl

        if not replacements:
            return cur_md, calls
        pieces, cursor = [], 0
        for idx, m in enumerate(matches):
            pieces.extend([cur_md[cursor : m.start()], replacements.get(idx, m.group(0))])
            cursor = m.end()
        pieces.append(cur_md[cursor:])
        return "".join(pieces), calls

    async def _run_p5b_formula_refinement(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult,
        events: list[dict[str, Any]],
    ) -> tuple[str, int]:
        """Strict P5b-2: Visually-confirmed multi-line display-formula un-merge (zero P5b-1 heuristics)."""
        cfg = self.config
        if not cfg.enable_p5b_formula_refinement:
            return cur_md, 0
        pp_fm_40 = sorted(
            layout.blocks_by_category("display_formula", min_conf=cfg.p5b_pp_conf_thresh),
            key=lambda b: int(getattr(b, "reading_order_rank", 9999)),
        )
        pred_fms = list(_DISP_ANY_RE.finditer(cur_md))
        if len(pp_fm_40) <= len(pred_fms):
            return cur_md, 0
        unmerge_thresh = (
            min(cfg.p5b_unmerge_conf_thresh, 0.70)
            if is_uzhi_layout_backend(cfg.layout_backend)
            else cfg.p5b_unmerge_conf_thresh
        )
        pp_fm_90 = [b for b in pp_fm_40 if b.confidence >= unmerge_thresh]
        if not (len(pp_fm_90) > len(pred_fms) and len(pp_fm_90) <= cfg.p5b_max_pp_formulas):
            return cur_md, 0
        multiline_preds = [
            (idx, m, (m.group(1) or m.group(2) or ""))
            for idx, m in enumerate(pred_fms)
            if r"\\" in (m.group(1) or m.group(2) or "")
        ]
        if not multiline_preds:
            return cur_md, 0

        async def _read_p5b_crop(blk: PPDocLayoutV4Block) -> tuple[PPDocLayoutV4Block, str]:
            crop = _crop_formula_block(image, blk, pad=16, min_short_side=cfg.p5b_crop_min_short_side)
            try:
                raw = await self._invoke_vlm(crop, cfg.default_prompt, 512)
            finally:
                crop.close()
            return blk, raw

        raw_fm_results = await asyncio.gather(*(_read_p5b_crop(blk) for blk in pp_fm_90))
        calls = len(raw_fm_results)
        fm_crops: list[tuple[PPDocLayoutV4Block, str]] = []
        for blk, raw in raw_fm_results:
            ms = _DISP_ANY_RE.findall(raw.strip())
            if ms:
                body = (ms[0][0] or ms[0][1]).strip()
                if body and r"\\" not in body:
                    fm_crops.append((blk, body))

        if len(fm_crops) < 2:
            return cur_md, calls

        repl: dict[int, str] = {}
        for idx, _, pbody in multiline_preds:
            pnorm = _norm_math_tokens(pbody)
            if len(pnorm) < 10:
                continue
            parts: list[tuple[PPDocLayoutV4Block, str]] = []
            for blk, cbody in fm_crops:
                cnorm = _norm_math_tokens(cbody)
                if len(cnorm) >= 6 and cnorm in pnorm:
                    if all(cnorm != _norm_math_tokens(pb) for _, pb in parts):
                        parts.append((blk, cbody))
            if len(parts) >= 2:
                parts_sorted = sorted(parts, key=lambda x: int(getattr(x[0], "reading_order_rank", 9999)))
                covered = sum(len(_norm_math_tokens(cb)) for _, cb in parts_sorted)
                if covered >= int(cfg.p5b_min_token_coverage * len(pnorm)):
                    repl[idx] = "\n\n".join(f"$$ {cb} $$" for _, cb in parts_sorted)
                    events.append(
                        {"pillar": "p5b_unmerge_display_formula", "accepted": True, "parts": len(parts_sorted)}
                    )

        if not repl:
            return cur_md, calls
        pieces, cursor = [], 0
        for idx, m in enumerate(pred_fms):
            pieces.extend([cur_md[cursor : m.start()], repl.get(idx, m.group(0))])
            cursor = m.end()
        pieces.append(cur_md[cursor:])
        return "".join(pieces), calls

    def _apply_zero_latency_pillars(
        self,
        cur_md: str,
        layout: LayoutPageResult | None,
        events: list[dict[str, Any]],
        *,
        pre_uvdoc_max_tbl_conf: float = 0.0,
    ) -> str:
        cfg = self.config
        if cfg.strip_bbox_imgs:
            cur_md, n_imgs = strip_bbox_img_tags(cur_md)
            if n_imgs > 0:
                events.append({"pillar": "strip_bbox_img_tags", "accepted": True, "tags": n_imgs})
        blocks = layout.blocks if layout is not None else []
        is_uzhi_backend = is_uzhi_layout_backend(cfg.layout_backend)
        p7_safe = cfg.enable_p7_zero_table_flatten and (
            (not is_uzhi_backend) or cfg.p7_allow_under_uzhi_layout
        )
        if p7_safe and blocks:
            p7_min_conf = cfg.p7_uzhi_min_table_conf if is_uzhi_backend else 0.0
            p7_max_rows = cfg.zero_table_max_rows
            cur_md, n_flat = flatten_zero_table_page_spurious_tables(
                cur_md,
                blocks,
                max_rows=p7_max_rows,
                min_table_conf=p7_min_conf,
                extra_max_table_conf=pre_uvdoc_max_tbl_conf if is_uzhi_backend else 0.0,
                require_spurious_structure=(is_uzhi_backend and cfg.p7_uzhi_callout_only_mode),
                allow_unconditional_structural_callout=(is_uzhi_backend and cfg.p7_uzhi_callout_only_mode),
            )
            if n_flat > 0:
                events.append({"pillar": "p7_zero_table_flatten", "accepted": True, "tables": n_flat})
        pp_fm = [b for b in blocks if b.category == "display_formula" and b.confidence >= 0.45]
        if cfg.enable_p4_prose_math_unwrap and layout is not None:
            cur_md, n_unw = unwrap_prose_trapped_display_math(
                cur_md,
                len(pp_fm),
                min_len=cfg.prose_math_min_len,
                min_cjk=cfg.prose_math_min_cjk,
                min_prose_words=cfg.prose_math_min_words,
            )
            if n_unw > 0:
                events.append({"pillar": "p4_prose_math_unwrap", "accepted": True, "blocks": n_unw})
        if cfg.enable_p5_formula_restore and layout is not None:
            cur_md, n_fm, reason = restore_display_formula_delimiters(
                cur_md,
                pp_fm,
                min_standalone_lines=cfg.formula_min_standalone_lines,
                pp_max_conf_thresh=cfg.formula_pp_max_conf_thresh,
                math_list_min_pp_blocks=cfg.formula_math_list_min_pp_blocks,
                math_list_min_lines=cfg.formula_math_list_min_lines,
                allow_mixed_standalone_fallback=is_uzhi_backend,
            )
            if n_fm > 0:
                events.append({"pillar": "p5_formula_restore", "accepted": True, "reason": reason, "lines": n_fm})
        if cfg.enable_p8_xelatex_hygiene:
            cur_md, n_div = promote_standalone_plaintext_div_equations(cur_md)
            if n_div > 0:
                events.append({"pillar": "p8_plaintext_div_eq_promote", "accepted": True, "equations": n_div})
            cur_md, n_inl = apply_inline_math_symbol_hygiene(cur_md)
            if n_inl > 0:
                events.append({"pillar": "p8_inline_math_symbol_hygiene", "accepted": True, "spans": n_inl})
            cur_md, n_hyg = apply_xelatex_formula_hygiene(cur_md)
            if n_hyg > 0:
                events.append({"pillar": "p8_xelatex_hygiene", "accepted": True, "blocks": n_hyg})
        if cfg.enable_p9_table_html_hygiene:
            cur_md, n_tbl_hyg = apply_table_html_hygiene(cur_md)
            if n_tbl_hyg > 0:
                events.append({"pillar": "p9_table_html_hygiene", "accepted": True, "tables": n_tbl_hyg})
        if is_uzhi_backend:
            cur_md, n_cjk_scrub = scrub_isolated_cjk_on_latin_page(cur_md)
            if n_cjk_scrub > 0:
                events.append({"pillar": "uzhi_script_consistency_cjk_scrub", "accepted": True, "runs": n_cjk_scrub})
        if cfg.enable_p9c_table_html_normalizer or self._zero_lora_v14plus_active():
            p9c_rules: collections.Counter[str] = collections.Counter()
            fm_rules: collections.Counter[str] = collections.Counter()

            def _p9c_tbl(_idx: int, tbl_html: str) -> str:
                fixed, rls = normalize_table_html_p9c(tbl_html)
                if rls and fixed != tbl_html:
                    for r in rls:
                        p9c_rules[r] += 1
                    return fixed
                return tbl_html

            def _p9c_fm(_idx: int, fm_span: str) -> str:
                fixed, rls = normalize_display_formula_p9c(fm_span)
                if rls and fixed != fm_span:
                    for r in rls:
                        fm_rules[r] += 1
                    return fixed
                return fm_span

            cur_md = apply_span_locked_refinement(
                cur_md,
                table_transform=_p9c_tbl,
                formula_transform=_p9c_fm,
                strict_verify=True,
            )
            if p9c_rules:
                events.append(
                    {
                        "pillar": "p9c_table_html_normalizer",
                        "accepted": True,
                        "rules": dict(p9c_rules),
                    }
                )
            if fm_rules:
                events.append(
                    {
                        "pillar": "p9c_formula_compile_hygiene",
                        "accepted": True,
                        "rules": dict(fm_rules),
                    }
                )
        return cur_md

    def _has_any_lora(self) -> bool:
        """Return True if any specialist LoRA adapter is configured."""
        cfg = self.config
        return bool(
            (cfg.table_crop_lora_name or "").strip()
            or (cfg.table_crop_fallback_lora_name or "").strip()
            or (cfg.vjudge_lora_name or "").strip()
        )

    def _zero_lora_v150_active(self) -> bool:
        """Return True when the unified Zero-LoRA general visual self-verification pipeline is active."""
        cfg = self.config
        if cfg.enable_zero_lora_v150_weapons is not None:
            return bool(cfg.enable_zero_lora_v150_weapons)
        return bool(cfg.enable_layout_sidecar and not self._has_any_lora())

    def _zero_lora_v14plus_active(self) -> bool:
        """Return True when Zero-LoRA HTML/LaTeX hardening is explicitly enabled or auto-engaged."""
        cfg = self.config
        if self._has_any_lora() and not cfg.enable_zero_lora_v14plus_hardening:
            return False
        return bool(
            cfg.enable_zero_lora_v14plus_hardening
            or self._zero_lora_v150_active()
            or (cfg.enable_multiview_table_mbr and not (cfg.table_crop_lora_name or "").strip())
        )

    def _prose_rejoin_v2_active(self) -> bool:
        """Return True when Stage-5 ProseRejoin v2 is enabled (default True in unified Zero-LoRA mode)."""
        if self.config.enable_prose_rejoin_v2 is not None:
            return bool(self.config.enable_prose_rejoin_v2)
        return self._zero_lora_v150_active()

    async def _run_zero_lora_v150_stages(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult | None,
        events: list[dict[str, Any]],
    ) -> tuple[str, int]:
        """Run unified fixed-order Stage 3 (multi-view consensus) & Stage 4 (visual self-verification)."""
        cfg = self.config
        v150_active = self._zero_lora_v150_active()
        has_lora = self._has_any_lora()
        calls = 0

        # Stage 3: Live Multi-Scale Zero-LoRA Table Consensus + optional 4-View Display Formula MBR
        s3_tbl_opt = (
            cfg.enable_v150_multiview_consensus
            if cfg.enable_v150_table_consensus is None
            else bool(cfg.enable_v150_table_consensus)
        )
        s3_fm_opt = (
            cfg.enable_v150_multiview_consensus
            if cfg.enable_v150_formula_consensus is None
            else bool(cfg.enable_v150_formula_consensus)
        )
        run_s3_tbl = (not has_lora) and (bool(cfg.enable_multiview_table_mbr) or (v150_active and s3_tbl_opt))
        # Stage 2.5 (0 VLM calls): Split falsely merged stacked tables, uncollapse parallel-KV 2-row tables,
        # and convert pure-math array tables.
        if v150_active:
            if layout is not None:
                cur_md = split_stacked_tables_on_empty_separator(cur_md, layout, events)
            cur_md = uncollapse_parallel_kv_two_row_tables(cur_md, events)
            cur_md = collapse_bullet_split_prose_3row_tables(cur_md, events)
            cur_md = convert_pure_math_matrix_tables_to_array(cur_md, events)

        run_s3_fm = (not has_lora) and (bool(cfg.enable_multiview_formula_mbr) or (v150_active and s3_fm_opt))
        vlm_budgeted = self._make_budgeted_vlm_fn()
        if run_s3_tbl or run_s3_fm:
            try:
                cur_md, c_s3 = await run_v14plus_multiview_consensus(
                    image,
                    cur_md,
                    layout,
                    vlm_budgeted,
                    events,
                    default_prompt=cfg.default_prompt,
                    max_tokens=cfg.max_tokens,
                    crop_max_tokens=cfg.crop_max_tokens,
                    enable_table_consensus=run_s3_tbl,
                    enable_formula_mbr=run_s3_fm,
                    force_table_mbr=bool(cfg.enable_multiview_table_mbr),
                    force_formula_mbr=bool(cfg.enable_multiview_formula_mbr),
                    formula_mbr_syntactic_only=bool(cfg.v150_formula_consensus_syntactic_only),
                    skip_downscaled_fullpage_views=bool(cfg.enable_v150_highres_ondemand_recovery),
                    max_input_pixels=int(cfg.max_input_pixels),
                    enable_financial_table_fastpath=bool(cfg.enable_financial_table_fastpath),
                    defer_intact_tables_to_stage4b=bool(
                        cfg.enable_financial_table_fastpath
                        and cfg.enable_v150_renderback_table_rescue
                        and cfg.v150_renderback_require_low_rb_or_dom
                    ),
                    table_visual_scorer=self._table_visual_scorer,
                )
                calls += c_s3
            except Exception as exc:  # noqa: BLE001
                events.append({"pillar": "v14plus_multiview_consensus", "accepted": False, "error": type(exc).__name__})

        if not v150_active or layout is None:
            if layout is not None and (cfg.enable_broadsheet_strips_p2 or cfg.enable_visual_diff_table_refiner):
                cur_md, c_opt = await self._run_optin_p2_and_vdiff_stages(image, cur_md, layout, events)
                calls += c_opt
            return cur_md, calls

        # Stage 4A: P4_ROT90 90°/270° Rotated Table Upright Breakthrough
        p4_rescued: set[int] = set()
        if cfg.enable_v150_p4_rot90_rescue:
            try:
                cur_md, c_p4, p4_rescued = await run_v150_p4_rot90_table_rescue(
                    image,
                    cur_md,
                    layout,
                    vlm_budgeted,
                    events,
                    crop_max_tokens=cfg.crop_max_tokens,
                    default_prompt=cfg.default_prompt,
                    table_visual_scorer=self._table_visual_scorer,
                    enable_visual_uncollapse=cfg.enable_table_visual_uncollapse,
                    enable_header_row_recovery=cfg.enable_table_header_row_recovery,
                )
                calls += c_p4
            except Exception as exc:  # noqa: BLE001
                events.append({"pillar": "v150_p4_rot90_upright", "accepted": False, "error": type(exc).__name__})

        # Stage 4B: Uncapped W1 Direct Unlock + Render-Back Best-of-N + Physical Table Weapons
        if cfg.enable_v150_renderback_table_rescue:
            try:
                cur_md, c_rb = await run_v150_renderback_table_rescue(
                    image,
                    cur_md,
                    layout,
                    vlm_budgeted,
                    events,
                    skip_table_idxs=p4_rescued,
                    crop_max_tokens=cfg.crop_max_tokens,
                    default_prompt=cfg.default_prompt,
                    table_visual_scorer=self._table_visual_scorer,
                    enable_visual_uncollapse=cfg.enable_table_visual_uncollapse,
                    enable_header_row_recovery=cfg.enable_table_header_row_recovery,
                    enable_compact_grid_recovery=cfg.enable_table_compact_grid_recovery,
                    enable_multitable_bipartite_pairing=cfg.enable_multitable_bipartite_pairing,
                    enable_broadsheet_highres_trigger=cfg.v150_renderback_broadsheet_trigger,
                    require_low_rb_or_dom_trigger=cfg.v150_renderback_require_low_rb_or_dom,
                    max_views=cfg.v150_renderback_max_views,
                    enable_highres_ondemand_recovery=cfg.enable_v150_highres_ondemand_recovery,
                    max_input_pixels=int(cfg.max_input_pixels),
                    enable_seal_table_guard=cfg.enable_seal_table_guard,
                    enable_financial_table_fastpath=bool(cfg.enable_financial_table_fastpath),
                    max_table_rescue_calls_per_page=int(cfg.v150_max_table_rescue_calls_per_page),
                )
                calls += c_rb
            except Exception as exc:  # noqa: BLE001
                events.append({"pillar": "v150_renderback_bestof4_table", "accepted": False, "error": type(exc).__name__})
        elif cfg.enable_table_compact_grid_recovery:
            # Lean fast-path: keep standalone de-tabulated compact-grid recovery (~1% of pages) without multi-view MBR.
            try:
                cur_md, c_grid, _ = await run_v150_detabulated_compact_grid_recovery(
                    image,
                    cur_md,
                    layout,
                    vlm_budgeted,
                    events,
                    min_conf=0.60,
                    crop_max_tokens=cfg.crop_max_tokens,
                )
                calls += c_grid
            except Exception as exc:  # noqa: BLE001
                events.append(
                    {"pillar": "v150_detabulated_compact_grid_recovery", "accepted": False, "error": type(exc).__name__}
                )

        # Stage 4C: pdflatex Compile Repair + Render-Back Adaptive-Pad Best-of-3 Display Formula Rescue
        if cfg.enable_v150_formula_visual_rescue:
            try:
                cur_md, c_fm = await run_v150_formula_visual_rescue(
                    image,
                    cur_md,
                    layout,
                    vlm_budgeted,
                    events,
                    default_prompt=cfg.default_prompt,
                    formula_renderer=self._formula_renderer,
                    max_per_page=cfg.v150_max_formulas_per_page,
                )
                calls += c_fm
            except Exception as exc:  # noqa: BLE001
                events.append({"pillar": "v150_formula_visual_rescue", "accepted": False, "error": type(exc).__name__})

        if cfg.enable_broadsheet_strips_p2 or cfg.enable_visual_diff_table_refiner:
            cur_md, c_opt = await self._run_optin_p2_and_vdiff_stages(image, cur_md, layout, events)
            calls += c_opt
        else:
            # Re-run lossless bullet-split prose table collapse after Stage 3/4 table replacements.
            cur_md = collapse_bullet_split_prose_3row_tables(cur_md, events)

        return cur_md, calls

    async def _run_optin_p2_and_vdiff_stages(
        self,
        image: Image.Image,
        cur_md: str,
        layout: LayoutPageResult,
        events: list[dict[str, Any]],
    ) -> tuple[str, int]:
        """Run opt-in P2-Strips v3 and Exp-2B v2 Visual-Diff Table Refiner when explicitly enabled."""
        cfg = self.config
        calls = 0
        if cfg.enable_broadsheet_strips_p2:
            try:
                cur_md, c_p2 = await run_v150_broadsheet_strips_p2(
                    image,
                    cur_md,
                    layout,
                    self._make_budgeted_vlm_fn(),
                    events,
                    enable=True,
                    default_prompt=cfg.default_prompt,
                    min_chars=cfg.p2_min_chars,
                    min_body_blocks=cfg.p2_min_body_blocks,
                    min_strips=cfg.p2_min_strips,
                    apply_pathb=cfg.enable_pathb_hygiene,
                    enable_p7_zero_table_flatten=cfg.enable_p7_zero_table_flatten,
                    enable_short_line_consolidation=cfg.enable_short_line_consolidation,
                )
                calls += c_p2
            except Exception as exc:  # noqa: BLE001
                events.append({"pillar": "p2_broadsheet_strips", "accepted": False, "error": type(exc).__name__})

        if cfg.enable_visual_diff_table_refiner:
            b_vd = _ACTIVE_PAGE_BUDGET.get()
            if b_vd is not None and (b_vd.remaining_calls() <= 0 or b_vd.remaining_sec() <= 0.05):
                events.append({"pillar": "visual_diff_table_refiner", "accepted": False, "skipped": "page_budget_exhausted"})
            else:
                try:
                    cur_md, c_vd = await run_v150_visual_diff_table_refiner(
                        image,
                        cur_md,
                        layout,
                        events,
                        enable=True,
                        visual_diff_url=cfg.visual_diff_url,
                        visual_diff_model=cfg.visual_diff_model,
                        primary_vllm_url=cfg.visual_diff_primary_vllm_url,
                        api_key=cfg.visual_diff_api_key,
                        trigger_mode=cfg.visual_diff_trigger_mode,
                        timeout_sec=cfg.visual_diff_timeout_sec,
                        vdiff_vlm_fn=self._visual_diff_vlm_fn,
                        http_client=self._visual_diff_http_client,
                    )
                    calls += c_vd
                    if c_vd > 0 and b_vd is not None:
                        b_vd.external_calls += int(c_vd)
                except Exception as exc:  # noqa: BLE001
                    events.append({"pillar": "visual_diff_table_refiner", "accepted": False, "error": type(exc).__name__})
        # Re-run lossless bullet-split prose table collapse after Stage 3/4 table replacements.
        cur_md = collapse_bullet_split_prose_3row_tables(cur_md, events)
        return cur_md, calls

    def _should_accept_stage0_flat_field(
        self,
        ff_diag: dict[str, Any],
        *,
        is_digital_clean_flag: bool,
        events: list[dict[str, Any]],
    ) -> bool:
        """Apply Stage-0 colored-slide guard (`med_sat < 15.0`) when Zero-LoRA hardening is active."""
        if not self._zero_lora_v14plus_active():
            return True
        ok, why = should_allow_stage0_geometry_mutation(
            is_digital_clean_flag=is_digital_clean_flag,
            med_sat=float(ff_diag.get("med_sat", 0.0)),
            rgb_p50=float(ff_diag.get("rgb_p50", 255.0)),
            bg_range=float(ff_diag.get("bg_range", 0.0)),
            max_slide_sat=float(self.config.stage0_max_slide_sat),
        )
        if not ok:
            events.append({"pillar": "stage0b_flat_field_shadow", "applied": False, "reason": why, **ff_diag})
        return ok

    def refine_multiview_tables_and_formulas_v14plus(
        self,
        v1_markdown: str,
        *,
        table_records: Sequence[ZeroLoraTableRecord | TableMbrRecord] = (),
        v2f_formulas: Sequence[str] = (),
        v2h_formulas: Sequence[str] = (),
        v3_formulas: Sequence[str] = (),
        events: list[dict[str, Any]] | None = None,
    ) -> str:
        """Apply multi-view Table MBR + Formula MBR strictly under Prose/RO Byte-Lock.

        - When ``table_crop_lora_name == ""`` (Zero-LoRA single-weight mode): runs
          ``evaluate_zero_lora_v14plus_table_consensus`` (strictly banning blind single-crop
          ``PA_v3`` and same-scale ``v2c+v3`` echo, enforcing H3/H4/H5/H6 + P9c).
        - When ``table_crop_lora_name != ""`` (LoRA specialist mode): preserves the specialist
          ``evaluate_mbr_cascade`` behavior unchanged.
        - Always commits table & display-formula updates strictly inside matched spans via
          ``apply_span_locked_refinement`` (0 byte diff on prose/headings/reading order).
        """
        cfg = self.config
        ev_list = events if events is not None else []
        is_zero_lora = not bool((cfg.table_crop_lora_name or "").strip())
        table_repl: dict[int, str] = {}

        if cfg.enable_multiview_table_mbr and table_records:
            if is_zero_lora:
                for raw_rec in table_records:
                    if isinstance(raw_rec, ZeroLoraTableRecord):
                        zl_rec = raw_rec
                    else:
                        zl_rec = ZeroLoraTableRecord(
                            v1_html=raw_rec.v1_html,
                            views={vk: cv.html for vk, cv in raw_rec.views.items() if cv.html},
                            pair_sim=dict(raw_rec.canon_T or raw_rec.pair_T),
                            table_idx=raw_rec.table_idx,
                            n_pp_tables=raw_rec.n_pp_tbls,
                            n_md_tables=raw_rec.n_md_tbls,
                        )
                    dec = evaluate_zero_lora_v14plus_table_consensus(
                        zl_rec,
                        table_crop_lora_name="",
                        enable_clean_guard=True,
                        enable_p9c=True,
                    )
                    if dec.upgraded and dec.winner_html != zl_rec.v1_html:
                        table_repl[zl_rec.table_idx] = dec.winner_html
                        ev_list.append(
                            {
                                "pillar": "table_mbr_v14plus_zero_lora",
                                "table_idx": zl_rec.table_idx,
                                "winner_view": dec.winner_view,
                                "reason": dec.reason,
                                "p9c_rules": list(dec.p9c_rules_applied),
                            }
                        )
            else:
                # Preserve specialist LoRA cascade path verbatim
                mbr_recs = [r for r in table_records if isinstance(r, TableMbrRecord)]
                if mbr_recs:
                    stages = build_v134_stages(
                        dense_min_tables=cfg.mbr_dense_min_tables,
                        enable_stage7_vjudge=bool((cfg.vjudge_lora_name or "").strip()),
                    )
                    for d in evaluate_mbr_cascade(
                        mbr_recs,
                        stages=stages,
                        use_crop_fallback=bool((cfg.table_crop_fallback_lora_name or "").strip()),
                    ):
                        table_repl[d.record.table_idx] = d.winner_html
                        ev_list.append(
                            {
                                "pillar": "table_mbr_v134_lora",
                                "table_idx": d.record.table_idx,
                                "winner_view": d.winner_view,
                                "reason": d.reason,
                            }
                        )

        out_md = apply_span_locked_refinement(
            v1_markdown,
            table_replacements=table_repl,
            table_transform=(lambda _i, h: normalize_table_html_p9c(h)[0]) if is_zero_lora else None,
            strict_verify=True,
        )

        if cfg.enable_multiview_formula_mbr and (v2f_formulas or v2h_formulas or v3_formulas):
            fm_md, fm_events = apply_multiview_formula_mbr_to_markdown(
                out_md,
                v2f_formulas=v2f_formulas,
                v2h_formulas=v2h_formulas,
                v3_formulas=v3_formulas,
                config=DEFAULT_FORMULA_MBR_CONFIG,
            )
            if fm_events and verify_prose_byte_lock(v1_markdown, fm_md):
                out_md = fm_md
                for ev in fm_events:
                    ev_list.append(
                        {
                            "pillar": "formula_mbr_v135",
                            "eq_idx": ev.eq_idx,
                            "tier": ev.tier,
                            "pair_sim": round(ev.pair_sim, 5),
                        }
                    )

        if is_zero_lora or cfg.enable_prose_byte_lock:
            out_md = apply_span_locked_refinement(
                out_md,
                formula_transform=lambda _i, f: normalize_display_formula_p9c(f)[0],
                strict_verify=True,
            )
            if not verify_prose_byte_lock(v1_markdown, out_md):
                return v1_markdown
        return out_md

    async def process_page(
        self,
        image: Image.Image,
        *,
        base_markdown: str | None = None,
        layout_result: LayoutPageResult | None = None,
    ) -> AdaptiveHybridPageResult:
        """Execute 1.5-Stage Adaptive Hybrid parsing (or Pure 1-Stage when sidecar is disabled)."""
        t0 = time.perf_counter()
        cfg = self.config
        rgb = _ensure_rgb_pil(image)
        owned: list[Image.Image] = [rgb] if rgb is not image else []
        events: list[dict[str, Any]] = []
        vlm_calls = 0

        try:
            if rgb.width < 16 or rgb.height < 16:
                cur_md = base_markdown if base_markdown is not None else ""
                init_md = cur_md
                cur_md = self._apply_zero_latency_pillars(cur_md, None, events)
                events.append({"pillar": "tiny_image_guard", "applied": True, "size": [rgb.width, rgb.height]})
                return AdaptiveHybridPageResult(
                    markdown=cur_md,
                    mode="pure_1stage" if not cfg.enable_layout_sidecar else "adaptive_1p5_fast_path",
                    refined=(cur_md != init_md),
                    vlm_calls=0,
                    events=events,
                    layout_result=None,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    layout_ms=0.0,
                    stage1_vlm_ms=0.0,
                    refine_vlm_ms=0.0,
                    parallel_overlapped=False,
                )

            v150_active = self._zero_lora_v150_active()
            use_flat_field = (
                bool(cfg.enable_flat_field_shadow_restore)
                if cfg.enable_flat_field_shadow_restore is not None
                else bool(cfg.enable_uvdoc_dewarp or v150_active)
            )
            use_optical_deskew = (
                bool(cfg.enable_optical_deskew)
                if cfg.enable_optical_deskew is not None
                else bool(cfg.enable_uvdoc_dewarp or v150_active)
            )

            if not cfg.enable_layout_sidecar:
                stage1_vlm_ms = 0.0
                geo_img = rgb
                vlm_img = rgb
                ff_applied = False
                if base_markdown is None:
                    if use_flat_field:
                        ff_im, ff_ok, ff_diag = gated_flat_field_illumination(
                            geo_img,
                            is_formula_dense=False,
                            rgb_p50_thresh=cfg.flat_field_rgb_p50_thresh,
                            bg_range_thresh=cfg.flat_field_bg_range_thresh,
                        )
                        if ff_ok and ff_im is not geo_img:
                            if self._should_accept_stage0_flat_field(
                                ff_diag, is_digital_clean_flag=False, events=events
                            ):
                                owned.append(ff_im)
                                vlm_img = ff_im
                                ff_applied = True
                                events.append({"pillar": "stage0b_flat_field_shadow", "applied": True, **ff_diag})
                            else:
                                ff_im.close()
                    page_budget_1s = _PageBudget(
                        deadline=t0 + max(0.2, float(cfg.max_page_wall_sec)),
                        max_calls=max(1, int(cfg.max_recovery_calls_per_page)),
                    )
                    im_s1 = _resize_max_pixels(vlm_img, cfg.max_input_pixels)
                    stage1_finish_reason = ""
                    try:
                        cur_md, stage1_vlm_ms, stage1_finish_reason = await asyncio.wait_for(
                            self._invoke_stage1_vlm(im_s1),
                            timeout=max(0.2, page_budget_1s.remaining_sec()),
                        )
                        vlm_calls += 1
                    finally:
                        if im_s1 is not vlm_img:
                            im_s1.close()
                    b_tok_1s = _ACTIVE_PAGE_BUDGET.set(page_budget_1s)
                    try:
                        if cfg.enable_long_page_guard:
                            rem_lp = page_budget_1s.remaining_sec()
                            if rem_lp > 0.05 and page_budget_1s.remaining_calls() > 0:
                                try:
                                    cur_md, lp_calls, stage1_finish_reason = await asyncio.wait_for(
                                        self._run_long_page_guard(
                                            vlm_img, cur_md, None, events,
                                            finish_reason=stage1_finish_reason,
                                            current_max_tokens=cfg.max_tokens,
                                        ),
                                        timeout=rem_lp,
                                    )
                                    vlm_calls += lp_calls
                                except _PageBudgetExhaustedError:
                                    events.append({"pillar": "long_page_guard", "accepted": False, "skipped": "page_budget_exhausted"})
                                except Exception as exc:  # noqa: BLE001
                                    events.append({"pillar": "long_page_guard", "accepted": False, "error": type(exc).__name__})
                            else:
                                events.append({"pillar": "long_page_guard", "accepted": False, "skipped": "page_budget_exhausted"})
                        if cfg.enable_p1_loop_recovery and cfg.enable_p1_universal_retry:
                            rem_u = page_budget_1s.remaining_sec()
                            if rem_u > 0.05 and page_budget_1s.remaining_calls() > 0:
                                try:
                                    cur_md, vlm_img, _, p1_calls, stage1_finish_reason = await asyncio.wait_for(
                                        self._run_p1_universal_retry(
                                            vlm_img, geo_img, rgb, cur_md, events,
                                            ff_applied=ff_applied, stage0a_applied=False,
                                            finish_reason=stage1_finish_reason,
                                        ),
                                        timeout=rem_u,
                                    )
                                    vlm_calls += p1_calls
                                except _PageBudgetExhaustedError:
                                    events.append({"pillar": "p1_universal_retry", "accepted": False, "skipped": "page_budget_exhausted"})
                                except Exception as exc:  # noqa: BLE001
                                    events.append({"pillar": "p1_universal_retry", "accepted": False, "error": type(exc).__name__})
                            else:
                                events.append({"pillar": "p1_universal_retry", "accepted": False, "skipped": "page_budget_exhausted"})
                    finally:
                        _ACTIVE_PAGE_BUDGET.reset(b_tok_1s)
                        vlm_calls = 1 + page_budget_1s.total_calls
                    if detect_severe_repetition_loop(cur_md)[0]:
                        cur_md = truncate_tail_repetition_loop(cur_md)
                    if has_unclosed_table_html(cur_md):
                        cur_md, _ = repair_unclosed_tables_before_next_block(cur_md)
                else:
                    cur_md = base_markdown
                init_md = cur_md
                cur_md = self._apply_zero_latency_pillars(cur_md, None, events)
                if self._prose_rejoin_v2_active():
                    cur_md = deinterleave_parallel_kv_prose_blocks(cur_md, events)
                    rejoined_md, rejoin_info = rejoin_prose_markdown(cur_md, pp_blocks=None)
                    if rejoin_info.get("changed"):
                        lock_ok, _ = verify_v150_markdown_locks(
                            cur_md, rejoined_md, lock_tables=True, lock_formulas=True, lock_prose=False
                        )
                        if lock_ok:
                            cur_md = rejoined_md
                            events.append(
                                {
                                    "pillar": "v150_prose_rejoin_v2",
                                    "accepted": True,
                                    "rules": list(rejoin_info.get("rules", [])),
                                    "n_joins": int(rejoin_info.get("n_joins", 0)),
                                }
                            )
                if cfg.enable_short_line_consolidation:
                    comp_md, n_removed = consolidate_short_line_blocks(cur_md)
                    if n_removed > 0:
                        lock_ok, _ = verify_v150_markdown_locks(
                            cur_md, comp_md, lock_tables=True, lock_formulas=True, lock_prose=False
                        )
                        if lock_ok:
                            cur_md = comp_md
                            events.append(
                                {
                                    "pillar": "short_line_block_consolidation",
                                    "accepted": True,
                                    "blocks_removed": n_removed,
                                }
                            )
                if cfg.enable_chrome_denoise:
                    from uzhi_ocr_luma.webpage_chrome_filter import denoise_webpage_chrome

                    dn_md, dn_diag = denoise_webpage_chrome(cur_md)
                    if dn_diag.get("changed"):
                        cur_md = dn_md
                        events.append(
                            {
                                "pillar": "webpage_chrome_denoise",
                                "accepted": True,
                                "removed_count": dn_diag["removed_count"],
                                "removed_chars": dn_diag["removed_chars"],
                            }
                        )
                if cfg.enable_document_postproc_v46:
                    from uzhi_ocr_luma.document_postproc_v46 import apply_document_postproc_v46

                    v46_md, v46_stats = apply_document_postproc_v46(cur_md)
                    if v46_stats.get("changed"):
                        cur_md = v46_md
                        events.append(
                            {
                                "pillar": "document_postproc_v46",
                                "accepted": True,
                                **v46_stats,
                            }
                        )
                cur_md = self._apply_optin_table_paradigm_prover(cur_md, events)
                return AdaptiveHybridPageResult(
                    markdown=cur_md,
                    mode="pure_1stage",
                    refined=(cur_md != init_md),
                    vlm_calls=vlm_calls,
                    events=events,
                    layout_result=None,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    layout_ms=0.0,
                    stage1_vlm_ms=stage1_vlm_ms,
                    refine_vlm_ms=0.0,
                    parallel_overlapped=False,
                )

            layout = layout_result
            layout_ms = 0.0
            stage1_vlm_ms = 0.0
            refine_vlm_ms = 0.0
            parallel_overlapped = False
            p6_pre_upscaled = False
            stage0a_applied = False
            ff_applied = False
            pre_uvdoc_max_tbl_conf = 0.0

            geo_img = rgb
            geo_digital_clean: bool | None = None
            if base_markdown is None and (cfg.enable_uvdoc_dewarp or use_optical_deskew or use_flat_field):
                geo_digital_clean = is_digital_clean(np.asarray(geo_img, dtype=np.uint8))

            if (
                cfg.enable_uvdoc_dewarp
                and self.uvdoc_dewarper is not None
                and self.uvdoc_dewarper.available
                and not geo_digital_clean
            ):
                # When layout_detector is configured, run CPU layout detection BEFORE UVDoc so
                # UVDoc's 3D-geometry / rigid-skew / formula-dense physics gates receive real layout
                # geometry instead of layout_result=None. If UVDoc skips, reuse pre_layout directly!
                uv_layout = layout
                if uv_layout is None and self.layout_detector is not None:
                    try:
                        uv_layout, pre_lms = await self._invoke_layout(
                            rgb, conf_threshold=cfg.layout_conf_threshold
                        )
                        layout_ms = round(layout_ms + pre_lms, 2)
                    except Exception as exc:  # noqa: BLE001
                        uv_layout = None
                        events.append({"pillar": "layout_sidecar_error", "error": type(exc).__name__})
                dw_im, dw_rep = self.uvdoc_dewarper.dewarp(rgb, layout_result=uv_layout)
                if dw_rep.applied and dw_im is not rgb:
                    if uv_layout is not None:
                        pre_uvdoc_max_tbl_conf = max(
                            pre_uvdoc_max_tbl_conf,
                            max((b.confidence for b in uv_layout.blocks if b.category == "table"), default=0.0),
                        )
                    owned.append(dw_im)
                    geo_img = dw_im
                    stage0a_applied = True
                    geo_digital_clean = False
                    # Geometry changed -> clear pre_layout so layout runs fresh on dewarped geo_img
                    if layout is None:
                        uv_layout = None
                    events.append(
                        {
                            "pillar": "stage0a_uvdoc_dewarp",
                            "applied": True,
                            "backend": dw_rep.backend,
                            "uvdoc_applied": dw_rep.uvdoc_applied,
                        }
                    )
                elif layout is None and uv_layout is not None:
                    layout = uv_layout

            # Stage 0A Optical-Gated Pure-Geometry Deskew (when UVDoc skipped & image is NOT digital_clean)
            if base_markdown is None and use_optical_deskew and (not stage0a_applied) and (not geo_digital_clean):
                try:
                    deskewed_img, deskew_ok, angle_deg = optical_deskew_image(geo_img)
                    if deskew_ok and deskewed_img is not geo_img:
                        owned.append(deskewed_img)
                        geo_img = deskewed_img
                        stage0a_applied = True
                        geo_digital_clean = False
                        # Geometry changed -> invalidate pre-deskew layout so layout matches rotated geo_img
                        if layout_result is None:
                            layout = None
                        events.append(
                            {
                                "pillar": "stage0a_optical_deskew",
                                "applied": True,
                                "angle_deg": round(float(angle_deg), 2),
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    events.append({"pillar": "stage0a_optical_deskew", "applied": False, "error": type(exc).__name__})

            vlm_img = geo_img
            need_layout = layout is None and self.layout_detector is not None
            is_lowres_candidate = (
                cfg.enable_p6_lowres_upscale
                and cfg.disable_p6_pre_upscale_on_tables
                and 0 < (vlm_img.width * vlm_img.height) < cfg.lowres_max_pixels
            )
            want_chrome_mask = bool(
                cfg.strip_running_headers_footers
                or (is_uzhi_layout_backend(cfg.layout_backend) and cfg.uzhi_strip_chrome_bands)
            )
            can_parallel_overlap = (
                cfg.parallel_stage1_layout
                and need_layout
                and (base_markdown is None)
                and (not want_chrome_mask)
                and (not is_lowres_candidate)
            )

            if can_parallel_overlap:
                if use_flat_field and (not geo_digital_clean):
                    ff_im, ff_ok, ff_diag = gated_flat_field_illumination(
                        vlm_img,
                        is_formula_dense=False,
                        rgb_p50_thresh=cfg.flat_field_rgb_p50_thresh,
                        bg_range_thresh=cfg.flat_field_bg_range_thresh,
                    )
                    if ff_ok and ff_im is not vlm_img:
                        if self._should_accept_stage0_flat_field(
                            ff_diag, is_digital_clean_flag=bool(geo_digital_clean), events=events
                        ):
                            owned.append(ff_im)
                            vlm_img = ff_im
                            ff_applied = True
                            events.append({"pillar": "stage0b_flat_field_shadow", "applied": True, **ff_diag})
                        else:
                            ff_im.close()
                if cfg.enable_yellowed_paper_enhance:
                    enh, applied = enhance_yellowed_paper_cielab(vlm_img)
                    if applied and enh is not vlm_img:
                        owned.append(enh)
                        vlm_img = enh
                        events.append({"pillar": "cielab_yellowed_enhance", "applied": True})
                im_s1, p6_pre_upscaled = self._prepare_stage1_image(vlm_img, events)
                if im_s1 is not vlm_img:
                    owned.append(im_s1)
                page_budget = _PageBudget(
                    deadline=t0 + max(0.2, float(cfg.max_page_wall_sec)),
                    max_calls=max(1, int(cfg.max_recovery_calls_per_page)),
                )
                lay_res, s1_res = await asyncio.gather(
                    self._invoke_layout(geo_img, conf_threshold=cfg.layout_conf_threshold),
                    asyncio.wait_for(
                        self._invoke_stage1_vlm(im_s1),
                        timeout=max(0.2, page_budget.remaining_sec()),
                    ),
                    return_exceptions=True,
                )
                if isinstance(s1_res, BaseException):
                    raise s1_res
                cur_md, stage1_vlm_ms, stage1_finish_reason = s1_res
                if isinstance(lay_res, BaseException):
                    layout = None
                    layout_ms = 0.0
                    events.append({"pillar": "layout_sidecar_error", "error": type(lay_res).__name__})
                else:
                    layout, layout_ms = lay_res
                parallel_overlapped = True
                vlm_calls += 1
            else:
                if need_layout:
                    try:
                        layout, layout_ms = await self._invoke_layout(geo_img, conf_threshold=cfg.layout_conf_threshold)
                    except Exception as exc:  # noqa: BLE001
                        layout = None
                        layout_ms = 0.0
                        events.append({"pillar": "layout_sidecar_error", "error": type(exc).__name__})

                if want_chrome_mask and layout is not None:
                    if is_uzhi_layout_backend(cfg.layout_backend):
                        masked, rep = mask_running_chrome_image(
                            vlm_img,
                            layout,
                            chrome_classes=RUNNING_CHROME_CLASSES | {"aside_text"},
                            protected_classes=PROTECTED_BODY_CLASSES - {"aside_text"},
                            min_confidence=0.40,
                            margin_px=6,
                        )
                    else:
                        masked, rep = mask_running_chrome_image(vlm_img, layout)
                    if masked is not vlm_img:
                        owned.append(masked)
                        vlm_img = masked
                        events.append(
                            {
                                "pillar": "chrome_mask",
                                "masked": rep.masked_count,
                                "categories": list(rep.masked_categories),
                            }
                        )
                if use_flat_field and base_markdown is None and (not geo_digital_clean):
                    is_fm_dense = False
                    if layout is not None:
                        n_tbl_l = sum(1 for b in layout.blocks if b.category == "table")
                        n_fm_l = sum(1 for b in layout.blocks if b.category == "display_formula")
                        is_fm_dense = n_tbl_l == 0 and n_fm_l >= 2
                    ff_im, ff_ok, ff_diag = gated_flat_field_illumination(
                        vlm_img,
                        is_formula_dense=is_fm_dense,
                        rgb_p50_thresh=cfg.flat_field_rgb_p50_thresh,
                        bg_range_thresh=cfg.flat_field_bg_range_thresh,
                    )
                    if ff_ok and ff_im is not vlm_img:
                        if self._should_accept_stage0_flat_field(
                            ff_diag, is_digital_clean_flag=bool(geo_digital_clean), events=events
                        ):
                            owned.append(ff_im)
                            vlm_img = ff_im
                            ff_applied = True
                            events.append({"pillar": "stage0b_flat_field_shadow", "applied": True, **ff_diag})
                        else:
                            ff_im.close()
                if cfg.enable_yellowed_paper_enhance:
                    enh, applied = enhance_yellowed_paper_cielab(vlm_img)
                    if applied and enh is not vlm_img:
                        owned.append(enh)
                        vlm_img = enh
                        events.append({"pillar": "cielab_yellowed_enhance", "applied": True})

                page_budget = _PageBudget(
                    deadline=t0 + max(0.2, float(cfg.max_page_wall_sec)),
                    max_calls=max(1, int(cfg.max_recovery_calls_per_page)),
                )
                if base_markdown is None:
                    has_layout_tables = bool(
                        cfg.disable_p6_pre_upscale_on_tables
                        and layout is not None
                        and layout.blocks_by_category("table", min_conf=0.45)
                    )
                    im_s1, p6_pre_upscaled = self._prepare_stage1_image(
                        vlm_img,
                        events,
                        skip_lowres_pre_upscale=has_layout_tables,
                    )
                    if im_s1 is not vlm_img:
                        owned.append(im_s1)
                    cur_md, stage1_vlm_ms, stage1_finish_reason = await asyncio.wait_for(
                        self._invoke_stage1_vlm(im_s1),
                        timeout=max(0.2, page_budget.remaining_sec()),
                    )
                    vlm_calls += 1
                else:
                    cur_md = base_markdown
                    stage1_finish_reason = ""
            init_md = cur_md

            t_ref0 = time.perf_counter()
            refine_calls = 0

            def _repair_skipped_p1(md_s: str) -> str:
                if detect_severe_repetition_loop(md_s)[0]:
                    md_s = truncate_tail_repetition_loop(md_s)
                if has_unclosed_table_html(md_s):
                    md_s, _ = repair_unclosed_tables_before_next_block(md_s)
                return md_s

            async def _safe_stage(name: str, coro: Awaitable[tuple[str, int]]) -> tuple[str, int]:
                rem_sec = page_budget.remaining_sec()
                if rem_sec <= 0.05 or page_budget.remaining_calls() <= 0:
                    close_fn = getattr(coro, "close", None)
                    if callable(close_fn):
                        close_fn()
                    events.append({"pillar": name, "accepted": False, "skipped": "page_budget_exhausted"})
                    return (_repair_skipped_p1(cur_md) if name == "p1_loop" else cur_md), 0
                try:
                    return await asyncio.wait_for(coro, timeout=rem_sec)
                except _PageBudgetExhaustedError:
                    events.append({"pillar": name, "accepted": False, "skipped": "page_budget_exhausted"})
                    return (_repair_skipped_p1(cur_md) if name == "p1_loop" else cur_md), 0
                except Exception as exc:  # noqa: BLE001
                    events.append({"pillar": name, "accepted": False, "error": type(exc).__name__})
                    return (_repair_skipped_p1(cur_md) if name == "p1_loop" else cur_md), 0

            _budgeted_tpr_vlm = self._make_budgeted_vlm_fn()

            b_tok = _ACTIVE_PAGE_BUDGET.set(page_budget)
            try:
                if cfg.enable_long_page_guard:
                    rem_lp = page_budget.remaining_sec()
                    if rem_lp > 0.05 and page_budget.remaining_calls() > 0:
                        try:
                            cur_md, c_lp, stage1_finish_reason = await asyncio.wait_for(
                                self._run_long_page_guard(
                                    vlm_img, cur_md, layout, events,
                                    finish_reason=stage1_finish_reason,
                                    current_max_tokens=cfg.max_tokens,
                                ),
                                timeout=rem_lp,
                            )
                            refine_calls += c_lp
                        except _PageBudgetExhaustedError:
                            events.append({"pillar": "long_page_guard", "accepted": False, "skipped": "page_budget_exhausted"})
                        except Exception as exc:  # noqa: BLE001
                            events.append({"pillar": "long_page_guard", "accepted": False, "error": type(exc).__name__})
                    else:
                        events.append({"pillar": "long_page_guard", "accepted": False, "skipped": "page_budget_exhausted"})

                if base_markdown is None and (ff_applied or stage0a_applied or layout is None):
                    rem_u = page_budget.remaining_sec()
                    if rem_u > 0.05 and page_budget.remaining_calls() > 0:
                        try:
                            cur_md, vlm_img, reverted_orig, c_u, stage1_finish_reason = await asyncio.wait_for(
                                self._run_p1_universal_retry(
                                    vlm_img, geo_img, rgb, cur_md, events,
                                    ff_applied=ff_applied, stage0a_applied=stage0a_applied,
                                    finish_reason=stage1_finish_reason,
                                ),
                                timeout=rem_u,
                            )
                            refine_calls += c_u
                        except _PageBudgetExhaustedError:
                            reverted_orig = False
                            events.append({"pillar": "p1_universal_retry", "accepted": False, "skipped": "page_budget_exhausted"})
                        except Exception as exc:  # noqa: BLE001
                            reverted_orig = False
                            events.append({"pillar": "p1_universal_retry", "accepted": False, "error": type(exc).__name__})
                    else:
                        reverted_orig = False
                        events.append({"pillar": "p1_universal_retry", "accepted": False, "skipped": "page_budget_exhausted"})
                    if reverted_orig and self.layout_detector is not None and page_budget.remaining_sec() > 0.05:
                        try:
                            layout, extra_lms = await asyncio.wait_for(
                                self._invoke_layout(rgb, conf_threshold=cfg.layout_conf_threshold),
                                timeout=page_budget.remaining_sec(),
                            )
                            layout_ms = round(layout_ms + extra_lms, 2)
                        except Exception as exc:  # noqa: BLE001
                            events.append({"pillar": "layout_sidecar_error", "error": type(exc).__name__})

                if not p6_pre_upscaled:
                    cur_md, c = await _safe_stage("p6_lowres", self._run_p6_lowres(vlm_img, cur_md, events))
                    refine_calls += c
                if layout is not None:
                    cur_md, c = await _safe_stage("p2_deform", self._run_p2_deform(vlm_img, cur_md, layout, events))
                    refine_calls += c
                    cur_md, c = await _safe_stage(
                        "p1_loop", self._run_p1_loop(vlm_img, cur_md, layout, events, finish_reason=stage1_finish_reason)
                    )
                    refine_calls += c
                    cur_md, c = await _safe_stage(
                        "p5_2mp_formula_upscale", self._run_p5_2mp_formula_upscale(vlm_img, cur_md, layout, events)
                    )
                    refine_calls += c
                    cur_md, c = await _safe_stage("p3_tables", self._run_p3_tables(vlm_img, cur_md, layout, events))
                    refine_calls += c
                else:
                    cur_md, c = await _safe_stage(
                        "p1_loop", self._run_p1_loop(vlm_img, cur_md, None, events, finish_reason=stage1_finish_reason)
                    )
                    refine_calls += c
                cur_md = self._apply_zero_latency_pillars(
                    cur_md, layout, events, pre_uvdoc_max_tbl_conf=pre_uvdoc_max_tbl_conf
                )
                if layout is not None:
                    prose_lock_active = bool(cfg.enable_prose_byte_lock or self._zero_lora_v14plus_active())
                    pre_fm_md = cur_md
                    cur_md, c = await _safe_stage(
                        "p5b_formula_refinement", self._run_p5b_formula_refinement(vlm_img, cur_md, layout, events)
                    )
                    if prose_lock_active and cur_md != pre_fm_md:
                        prose_ok = verify_prose_byte_lock(pre_fm_md, cur_md)
                        if not prose_ok:
                            from uzhi_ocr_luma.zero_lora_v14plus_refiner import strip_tables_and_display_formulas

                            prose_ok = (
                                strip_tables_and_display_formulas(pre_fm_md).split()
                                == strip_tables_and_display_formulas(cur_md).split()
                            )
                        if not prose_ok:
                            cur_md = pre_fm_md
                            events.append({"pillar": "prose_byte_lock_guard", "reverted": "p5b_formula_refinement"})
                    refine_calls += c
                    if c > 0 and cfg.enable_p8_xelatex_hygiene:
                        cur_md, n_hyg2 = apply_xelatex_formula_hygiene(cur_md)
                        if n_hyg2 > 0:
                            events.append({"pillar": "p8_xelatex_hygiene_post_p5b", "accepted": True, "blocks": n_hyg2})
                # Stages 3 & 4: Unified Multi-View Consensus & General Visual Self-Verification
                cur_md, c_v150 = await _safe_stage(
                    "v150_visual_pipeline", self._run_zero_lora_v150_stages(vlm_img, cur_md, layout, events)
                )
                refine_calls += c_v150
                if c_v150 > 0:
                    if cfg.enable_p9_table_html_hygiene:
                        cur_md, _ = apply_table_html_hygiene(cur_md)
                    if cfg.enable_p9c_table_html_normalizer or self._zero_lora_v14plus_active():
                        cur_md = apply_span_locked_refinement(
                            cur_md,
                            table_transform=lambda _i, h: normalize_table_html_p9c(h)[0],
                            formula_transform=lambda _i, f: normalize_display_formula_p9c(f)[0],
                            strict_verify=True,
                        )
                # Stage 4D: Guarded Text Precision Rescue
                if cfg.enable_text_precision_rescue and layout is not None:
                    cur_md, c_tpr = await _safe_stage(
                        "text_precision_rescue",
                        run_text_precision_rescue(
                            vlm_img, cur_md, layout, _budgeted_tpr_vlm, events,
                            default_prompt=cfg.default_prompt, max_tokens=cfg.max_tokens,
                        ),
                    )
                    refine_calls += c_tpr
            finally:
                _ACTIVE_PAGE_BUDGET.reset(b_tok)
                refine_calls = page_budget.total_calls
            # Stage 5: Parallel-KV Prose De-Interleaving + ProseRejoin v2 (byte-exact TableLock + FormulaLock)
            if self._prose_rejoin_v2_active():
                cur_md = deinterleave_parallel_kv_prose_blocks(cur_md, events)
                pp_blocks = layout.blocks if layout is not None else None
                rejoined_md, rejoin_info = rejoin_prose_markdown(cur_md, pp_blocks=pp_blocks)
                if rejoin_info.get("changed"):
                    lock_ok, _ = verify_v150_markdown_locks(
                        cur_md, rejoined_md, lock_tables=True, lock_formulas=True, lock_prose=False
                    )
                    if lock_ok:
                        cur_md = rejoined_md
                        events.append(
                            {
                                "pillar": "v150_prose_rejoin_v2",
                                "accepted": True,
                                "rules": list(rejoin_info.get("rules", [])),
                                "n_joins": int(rejoin_info.get("n_joins", 0)),
                            }
                        )
            if cfg.enable_short_line_consolidation:
                comp_md, n_removed = consolidate_short_line_blocks(cur_md)
                if n_removed > 0:
                    lock_ok, _ = verify_v150_markdown_locks(
                        cur_md, comp_md, lock_tables=True, lock_formulas=True, lock_prose=False
                    )
                    if lock_ok:
                        cur_md = comp_md
                        events.append(
                            {
                                "pillar": "short_line_block_consolidation",
                                "accepted": True,
                                "blocks_removed": n_removed,
                            }
                        )
            from uzhi_ocr_luma.client import (
                _has_leading_duplicate_title_candidate,
                _layout_has_top_seal,
                dedup_top_red_seal_echo_title,
            )

            if _has_leading_duplicate_title_candidate(cur_md):
                top_seal_hit = _layout_has_top_seal(layout, page_w=vlm_img.width, page_h=vlm_img.height)
                if (not top_seal_hit) and vlm_img.height >= 16:
                    top_band = vlm_img.crop((0, 0, vlm_img.width, max(1, int(round(vlm_img.height * 0.38)))))
                    try:
                        top_seal_hit, _, _ = detect_red_seal_in_crop(top_band, seal_overlap=False)
                    finally:
                        top_band.close()
                if top_seal_hit:
                    dedup_md, dedup_changed = dedup_top_red_seal_echo_title(
                        cur_md,
                        layout,
                        page_w=vlm_img.width,
                        page_h=vlm_img.height,
                        top_red_seal_detected=top_seal_hit,
                    )
                    if dedup_changed:
                        lock_ok, _ = verify_v150_markdown_locks(
                            cur_md, dedup_md, lock_tables=True, lock_formulas=True, lock_prose=False
                        )
                        if lock_ok:
                            cur_md = dedup_md
                            events.append(
                                {
                                    "pillar": "v150_top_red_seal_title_dedup",
                                    "accepted": True,
                                }
                            )
            if cfg.enable_pathb_hygiene:
                pb_md, pb_rules = apply_pathb_hygiene(cur_md)
                if pb_md != cur_md:
                    cur_md = pb_md
                    events.append(
                        {
                            "pillar": "pathb_hygiene",
                            "accepted": True,
                            "rules": pb_rules,
                        }
                    )
            if cfg.enable_chrome_denoise:
                from uzhi_ocr_luma.webpage_chrome_filter import denoise_webpage_chrome

                dn_md, dn_diag = denoise_webpage_chrome(cur_md)
                if dn_diag.get("changed"):
                    cur_md = dn_md
                    events.append(
                        {
                            "pillar": "webpage_chrome_denoise",
                            "accepted": True,
                            "removed_count": dn_diag["removed_count"],
                            "removed_chars": dn_diag["removed_chars"],
                        }
                    )
            if cfg.enable_document_postproc_v46:
                from uzhi_ocr_luma.document_postproc_v46 import apply_document_postproc_v46

                v46_md, v46_stats = apply_document_postproc_v46(cur_md)
                if v46_stats.get("changed"):
                    cur_md = v46_md
                    events.append(
                        {
                            "pillar": "document_postproc_v46",
                            "accepted": True,
                            **v46_stats,
                        }
                    )
            cur_md = self._apply_optin_table_paradigm_prover(cur_md, events)
            if cfg.enable_export_canonicalization:
                ec_md, ec_counts = apply_export_canonicalization(cur_md)
                if ec_md != cur_md:
                    cur_md = ec_md
                    events.append(
                        {
                            "pillar": "export_canonicalization",
                            "accepted": True,
                            "rules": ec_counts,
                        }
                    )
            vlm_calls += refine_calls
            if refine_calls > 0:
                refine_vlm_ms = round((time.perf_counter() - t_ref0) * 1000.0, 2)

            refined = (cur_md != init_md) or any(e.get("accepted") or e.get("applied") or e.get("masked") for e in events)
            return AdaptiveHybridPageResult(
                markdown=cur_md,
                mode="adaptive_1p5_refined" if refined else "adaptive_1p5_fast_path",
                refined=refined,
                vlm_calls=vlm_calls,
                events=events,
                layout_result=layout,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                layout_ms=layout_ms,
                stage1_vlm_ms=stage1_vlm_ms,
                refine_vlm_ms=refine_vlm_ms,
                parallel_overlapped=parallel_overlapped,
            )
        finally:
            for tmp in owned:
                tmp.close()

    def _apply_optin_table_paradigm_prover(self, cur_md: str, events: list[dict[str, Any]]) -> str:
        """Run the opt-in Neuro-Symbolic Table Paradigm Prover pass when enabled in config."""
        if not self.config.enable_table_paradigm_prover:
            return cur_md
        from uzhi_ocr_luma.table_paradigm_prover import apply_table_paradigm_prover

        tp_md, tp_stats = apply_table_paradigm_prover(cur_md)
        if tp_stats.get("changed") or tp_stats.get("tables_flagged", 0) > 0:
            if tp_stats.get("changed"):
                cur_md = tp_md
            events.append(
                {
                    "pillar": "table_paradigm_prover",
                    "accepted": bool(tp_stats.get("changed")),
                    "tables_audited": tp_stats["tables_audited"],
                    "tables_flagged": tp_stats["tables_flagged"],
                    "accounting_checked": tp_stats["accounting_checked"],
                    "accounting_failed": tp_stats["accounting_failed"],
                }
            )
        return cur_md

    def process_page_sync(
        self,
        image: Image.Image,
        *,
        base_markdown: str | None = None,
        layout_result: LayoutPageResult | None = None,
    ) -> AdaptiveHybridPageResult:
        return asyncio.run(self.process_page(image, base_markdown=base_markdown, layout_result=layout_result))
