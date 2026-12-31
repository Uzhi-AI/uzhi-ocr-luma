"""Environment-driven configuration for Uzhi-OCR Luma 3.1."""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field

# Process-wide lock guarding all pypdfium2 / PDFium C calls (PDFium is not thread-safe).
PDFIUM_RENDER_LOCK = threading.Lock()

DEFAULT_MODEL_NAME = "uzhi-ocr-luma-3.1"
DEFAULT_VLLM_PORT = 8096
DEFAULT_SERVE_PORT = 18091
DEFAULT_VLLM_URL = f"http://127.0.0.1:{DEFAULT_VLLM_PORT}/v1"
DEFAULT_MAX_RENDER_EDGE = 2400

UZHI_LAYOUT_V31_ALIASES: frozenset[str] = frozenset(
    {
        "uzhi_layout_v31",
        "uzhi-layout-v3.1",
        "uzhi_layout_v3.1",
        "uzhi_v31",
        "uzhi-v3.1",
        "uzhi_layout_v31_perclass_int8",
        "uzhi_layout_v31_pcsafe_v2_int8",
        "uzhi-layout-v3.1-perclass-int8",
        "uzhi-layout-v3.1-pcsafe-v2-int8",
    }
)
UZHI_LAYOUT_V1_ALIASES: frozenset[str] = frozenset(
    {
        "uzhi_layout_v1",
        "uzhi_layout",
        "uzhi-layout",
        "uzhi-layout-v1",
        "uzhi",
        "uzhi_v1",
        "uzhi_v04",
        "self",
    }
)
PP_DOCLAYOUT_V4_ALIASES: frozenset[str] = frozenset(
    {
        "pp_doclayout_v4",
        "pp-doclayout-v4",
        "ppdocv4",
        "pp_v4",
    }
)


def normalize_layout_backend(backend: str | None) -> str:
    """Normalize layout backend aliases to canonical IDs (``uzhi_layout_v31``, ``uzhi_layout_v1``, ``pp_doclayout_v4``)."""
    raw = (backend or "").strip().lower()
    if not raw:
        return "uzhi_layout_v1"
    if raw in UZHI_LAYOUT_V31_ALIASES:
        return "uzhi_layout_v31"
    if raw in UZHI_LAYOUT_V1_ALIASES:
        return "uzhi_layout_v1"
    if raw in PP_DOCLAYOUT_V4_ALIASES:
        return "pp_doclayout_v4"
    return raw


def is_uzhi_layout_backend(backend: str | None) -> bool:
    """Return True when ``backend`` resolves to any self-developed Uzhi-Layout backend (v1 or v3.1)."""
    return normalize_layout_backend(backend) in ("uzhi_layout_v1", "uzhi_layout_v31")


def _env_str(suffix: str, default: str) -> str:
    raw = os.getenv(f"UZHI_OCR_LUMA_{suffix}")
    return default if raw is None or not raw.strip() else raw.strip()


def _env_bool(suffix: str, default: bool) -> bool:
    raw = os.getenv(f"UZHI_OCR_LUMA_{suffix}")
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_opt_bool(suffix: str) -> bool | None:
    raw = os.getenv(f"UZHI_OCR_LUMA_{suffix}")
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(suffix: str, default: int) -> int:
    raw = os.getenv(f"UZHI_OCR_LUMA_{suffix}")
    return default if raw is None or not raw.strip() else int(raw.strip())


def _env_float(suffix: str, default: float) -> float:
    raw = os.getenv(f"UZHI_OCR_LUMA_{suffix}")
    return default if raw is None or not raw.strip() else float(raw.strip())


@dataclass
class UzhiOCRLumaConfig:
    """Runtime configuration for Uzhi-OCR Luma 3.1 (unified 1.5-Stage Adaptive Hybrid default)."""

    vllm_url: str = field(default_factory=lambda: _env_str("VLLM_URL", DEFAULT_VLLM_URL))
    model_name: str = field(default_factory=lambda: _env_str("MODEL_NAME", DEFAULT_MODEL_NAME))
    api_key: str = field(default_factory=lambda: _env_str("API_KEY", "EMPTY"))
    task_prompt: str = field(default_factory=lambda: _env_str("TASK_PROMPT", "document_markdown"))
    default_dpi: int = field(default_factory=lambda: _env_int("DEFAULT_DPI", 200))
    max_render_edge: int = field(default_factory=lambda: max(0, _env_int("MAX_RENDER_EDGE", DEFAULT_MAX_RENDER_EDGE)))
    max_image_edge: int = field(default_factory=lambda: _env_int("MAX_IMAGE_EDGE", 2048))
    max_tokens: int = field(default_factory=lambda: _env_int("MAX_TOKENS", 8192))
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.0))
    concurrency: int = field(default_factory=lambda: _env_int("CONCURRENCY", 24))
    timeout_sec: float = field(default_factory=lambda: _env_float("TIMEOUT_SEC", 300.0))
    # Internal client -> vLLM IPC image encoding ("png" lossless compress_level=1 default;
    # opt-in "jpeg" + quality=92 for WAN bandwidth savings; JPEG-92 loses ~0.15 pp on PNG-heavy ODB-1651)
    ipc_image_format: str = field(default_factory=lambda: _env_str("IPC_IMAGE_FORMAT", "png").lower())
    ipc_jpeg_quality: int = field(default_factory=lambda: _env_int("IPC_JPEG_QUALITY", 92))

    # Unified 1.5-Stage Adaptive Hybrid mode ("adaptive_1p5" default; "pure_1pass"/"1pass" internal fallback)
    serve_profile: str = field(
        default_factory=lambda: _env_str("PROFILE", _env_str("SERVE_PROFILE", "standard")).lower()
    )
    pipeline_mode: str = field(default_factory=lambda: _env_str("PIPELINE_MODE", "adaptive_1p5").lower())
    enable_layout_sidecar: bool = field(default_factory=lambda: _env_bool("ENABLE_LAYOUT_SIDECAR", True))
    layout_backend: str = field(default_factory=lambda: _env_str("LAYOUT_BACKEND", "uzhi_layout_v1").lower())
    uzhi_layout_v31_onnx_path: str = field(default_factory=lambda: _env_str("UZHI_LAYOUT_V31_ONNX_PATH", ""))
    uzhi_layout_v31_url: str = field(default_factory=lambda: _env_str("UZHI_LAYOUT_V31_URL", ""))
    uzhi_layout_v31_variant: str = field(default_factory=lambda: _env_str("UZHI_LAYOUT_V31_VARIANT", "").lower())
    uzhi_layout_v1_onnx_path: str = field(default_factory=lambda: _env_str("UZHI_LAYOUT_V1_ONNX_PATH", ""))
    uzhi_layout_v1_url: str = field(default_factory=lambda: _env_str("UZHI_LAYOUT_V1_URL", ""))
    ppdoclayout_v4_onnx_path: str = field(default_factory=lambda: _env_str("PPDOCLAYOUT_V4_ONNX_PATH", ""))
    ppdoclayout_v4_url: str = field(default_factory=lambda: _env_str("PPDOCLAYOUT_V4_URL", ""))
    uvdoc_onnx_path: str = field(default_factory=lambda: _env_str("UVDOC_ONNX_PATH", ""))
    enable_uvdoc_dewarp: bool = field(default_factory=lambda: _env_bool("ENABLE_UVDOC_DEWARP", False))
    enable_uzhi_physrect: bool = field(default_factory=lambda: _env_bool("ENABLE_UZHI_PHYSRECT", True))
    uzhi_physrect_profile: str = field(
        default_factory=lambda: _env_str("UZHI_PHYSRECT_PROFILE", "luma_rigid").lower()
    )
    enable_optical_deskew: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_OPTICAL_DESKEW")
    )
    enable_flat_field_shadow_restore: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_FLAT_FIELD_SHADOW_RESTORE")
    )
    strip_running_headers_footers: bool = field(
        default_factory=lambda: _env_bool("STRIP_RUNNING_HEADERS_FOOTERS", False)
    )
    uzhi_strip_chrome_bands: bool = field(
        default_factory=lambda: _env_bool("UZHI_STRIP_CHROME_BANDS", False)
    )
    strip_bbox_imgs: bool = field(default_factory=lambda: _env_bool("STRIP_BBOX_IMGS", False))

    # Optional specialist LoRA multi-view Table MBR & 4-View Display Formula MBR
    enable_multiview_table_mbr: bool = field(default_factory=lambda: _env_bool("ENABLE_MULTIVIEW_TABLE_MBR", False))
    table_crop_lora_name: str = field(default_factory=lambda: _env_str("TABLE_CROP_LORA_NAME", ""))
    table_crop_fallback_lora_name: str = field(default_factory=lambda: _env_str("TABLE_CROP_FALLBACK_LORA_NAME", ""))
    vjudge_lora_name: str = field(default_factory=lambda: _env_str("VJUDGE_LORA_NAME", ""))
    mbr_dense_min_tables: int = field(default_factory=lambda: max(1, _env_int("MBR_DENSE_MIN_TABLES", 4)))
    enable_multiview_formula_mbr: bool = field(
        default_factory=lambda: _env_bool("ENABLE_MULTIVIEW_FORMULA_MBR", False)
    )
    # Zero-LoRA HTML/LaTeX hardening (P9c HTML DOM normalizer, Prose/RO Byte-Lock, Stage-0 slide guard)
    enable_p9c_table_html_normalizer: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P9C_TABLE_HTML_NORMALIZER", False)
    )
    enable_zero_lora_v14plus_hardening: bool = field(
        default_factory=lambda: _env_bool("ENABLE_ZERO_LORA_V14PLUS_HARDENING", False)
    )
    enable_prose_byte_lock: bool = field(default_factory=lambda: _env_bool("ENABLE_PROSE_BYTE_LOCK", False))
    enable_prose_rejoin_v2: bool | None = field(default_factory=lambda: _env_opt_bool("ENABLE_PROSE_REJOIN_V2"))
    stage0_max_slide_sat: float = field(default_factory=lambda: _env_float("STAGE0_MAX_SLIDE_SAT", 15.0))
    # Unified Zero-LoRA general visual self-verification preset:
    # None (default) auto-activates when pipeline_mode == "adaptive_1p5" and zero LoRA adapters are configured;
    # Pure 1-Pass ("pure_1pass" / "1pass") remains 100% untouched with zero extra dependencies.
    enable_zero_lora_v150: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_ZERO_LORA_V150")
    )
    enable_zero_lora_v150_weapons: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_ZERO_LORA_V150_WEAPONS")
    )
    enable_v150_multiview_consensus: bool = field(
        default_factory=lambda: _env_bool("ENABLE_V150_MULTIVIEW_CONSENSUS", True)
    )
    enable_v150_table_consensus: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_V150_TABLE_CONSENSUS")
    )
    enable_v150_formula_consensus: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_V150_FORMULA_CONSENSUS")
    )
    v150_formula_consensus_syntactic_only: bool = field(
        default_factory=lambda: _env_bool("V150_FORMULA_CONSENSUS_SYNTACTIC_ONLY", False)
    )
    enable_v150_renderback_table_rescue: bool = field(
        default_factory=lambda: _env_bool("ENABLE_V150_RENDERBACK_TABLE_RESCUE", True)
    )
    v150_renderback_broadsheet_trigger: bool = field(
        default_factory=lambda: _env_bool("V150_RENDERBACK_BROADSHEET_TRIGGER", True)
    )
    v150_renderback_require_low_rb_or_dom: bool = field(
        default_factory=lambda: _env_bool("V150_RENDERBACK_REQUIRE_LOW_RB_OR_DOM", False)
    )
    v150_renderback_max_views: int = field(
        default_factory=lambda: max(0, _env_int("V150_RENDERBACK_MAX_VIEWS", 0))
    )
    enable_financial_table_fastpath: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_FINANCIAL_TABLE_FASTPATH")
    )
    v150_max_table_rescue_calls_per_page: int = field(
        default_factory=lambda: max(0, _env_int("V150_MAX_TABLE_RESCUE_CALLS_PER_PAGE", 0))
    )
    enable_v150_highres_ondemand_recovery: bool = field(
        default_factory=lambda: _env_bool("ENABLE_V150_HIGHRES_ONDEMAND_RECOVERY", False)
    )
    enable_v150_p4_rot90_rescue: bool = field(default_factory=lambda: _env_bool("ENABLE_V150_P4_ROT90_RESCUE", True))
    enable_v150_formula_visual_rescue: bool = field(
        default_factory=lambda: _env_bool("ENABLE_V150_FORMULA_VISUAL_RESCUE", True)
    )
    enable_pathb_hygiene: bool = field(
        default_factory=lambda: _env_bool("ENABLE_PATHB_HYGIENE", False)
    )
    enable_export_canonicalization: bool = field(
        default_factory=lambda: _env_bool("ENABLE_EXPORT_CANONICALIZATION", True)
    )
    # Optional low-ROI P3/P5b gate overrides (defaults match standard full adaptive_1p5)
    split_max_pp_tables: int = field(default_factory=lambda: max(1, _env_int("SPLIT_MAX_PP_TABLES", 6)))
    enable_p3b_merged_table_split: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P3B_MERGED_TABLE_SPLIT", True)
    )
    enable_p3c_broadsheet_clusters: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P3C_BROADSHEET_CLUSTERS", True)
    )
    enable_p3c_crop_upgrade: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P3C_CROP_UPGRADE", True)
    )
    enable_p3d_ragged_fullpage: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P3D_RAGGED_FULLPAGE", True)
    )
    enable_p5b_formula_refinement: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P5B_FORMULA_REFINEMENT", True)
    )
    # Opt-in pure-physics resolution guards (Real5-OmniDocBench v3.6.0-Unified; default OFF)
    enable_p5_2mp_formula_upscale: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P5_2MP_FORMULA_UPSCALE", False)
    )
    enable_p3_nyquist_38mp_table: bool = field(
        default_factory=lambda: _env_bool("ENABLE_P3_NYQUIST_38MP_TABLE", False)
    )
    # General physical table gates & guarded text precision rescue (enabled by default in adaptive_1p5)
    enable_table_visual_uncollapse: bool = field(
        default_factory=lambda: _env_bool("ENABLE_TABLE_VISUAL_UNCOLLAPSE", True)
    )
    enable_table_header_row_recovery: bool = field(
        default_factory=lambda: _env_bool("ENABLE_TABLE_HEADER_ROW_RECOVERY", True)
    )
    enable_table_compact_grid_recovery: bool = field(
        default_factory=lambda: _env_bool("ENABLE_TABLE_COMPACT_GRID_RECOVERY", True)
    )
    enable_multitable_bipartite_pairing: bool = field(
        default_factory=lambda: _env_bool("ENABLE_MULTITABLE_BIPARTITE_PAIRING", True)
    )
    enable_text_precision_rescue: bool = field(
        default_factory=lambda: _env_bool("ENABLE_TEXT_PRECISION_RESCUE", True)
    )
    enable_pure_1pass_red_seal_preprocess: bool = field(
        default_factory=lambda: _env_bool(
            "ENABLE_PURE_1PASS_RED_SEAL_PREPROCESS",
            _env_bool("PURE_1PASS_RED_SEAL_PREPROCESS", False),
        )
    )
    enable_pure_1pass_layout_bboxes: bool = field(
        default_factory=lambda: _env_bool("ENABLE_PURE_1PASS_LAYOUT_BBOXES", True)
    )
    priority_aging_sec: float = field(
        default_factory=lambda: max(0.05, _env_float("PRIORITY_AGING_SEC", 0.5))
    )
    enable_stream_loop_abort: bool = field(
        default_factory=lambda: _env_bool(
            "ENABLE_STREAM_LOOP_ABORT",
            _env_bool("STREAM_LOOP_ABORT", False),
        )
    )
    enable_stream_loop_penalty_retry: bool = field(
        default_factory=lambda: _env_bool("ENABLE_STREAM_LOOP_PENALTY_RETRY", False)
    )
    max_page_wall_sec: float = field(
        default_factory=lambda: _env_float("MAX_PAGE_WALL_SEC", 90.0)
    )
    max_recovery_calls_per_page: int = field(
        default_factory=lambda: max(1, _env_int("MAX_RECOVERY_CALLS_PER_PAGE", 32))
    )
    enable_startup_warmup: bool = field(
        default_factory=lambda: _env_bool("ENABLE_STARTUP_WARMUP", False)
    )
    # Opt-in P2-Strips v3 Broadsheet Divide-and-Conquer (strictly default OFF in all profiles)
    enable_broadsheet_strips_p2: bool = field(
        default_factory=lambda: _env_bool("ENABLE_BROADSHEET_STRIPS_P2", False)
    )
    p2_min_chars: int = field(default_factory=lambda: max(1, _env_int("P2_MIN_CHARS", 9500)))
    p2_min_body_blocks: int = field(default_factory=lambda: max(1, _env_int("P2_MIN_BODY_BLOCKS", 35)))
    p2_min_strips: int = field(default_factory=lambda: max(1, _env_int("P2_MIN_STRIPS", 3)))
    # Opt-in Exp-2B v2 Visual Render-and-Diff Table Refiner (strictly default OFF in all profiles)
    enable_visual_diff_table_refiner: bool = field(
        default_factory=lambda: _env_bool("ENABLE_VISUAL_DIFF_TABLE_REFINER", False)
    )
    visual_diff_url: str = field(default_factory=lambda: _env_str("VISUAL_DIFF_URL", ""))
    visual_diff_model: str = field(default_factory=lambda: _env_str("VISUAL_DIFF_MODEL", ""))
    visual_diff_trigger_mode: str = field(
        default_factory=lambda: _env_str("VISUAL_DIFF_TRIGGER_MODE", "strict_structural").lower()
    )
    # Long & hard document guards:
    #   - Seal-occluded table recrop protection (default ON; suppresses blind sub-strips & numeric loss)
    #   - Webpage/portal chrome denoiser (strictly opt-in default OFF across all profiles)
    #   - Long-page anti-truncation escalation controller (strictly opt-in default OFF)
    enable_seal_table_guard: bool = field(
        default_factory=lambda: _env_bool("ENABLE_SEAL_TABLE_GUARD", True)
    )
    enable_chrome_denoise: bool = field(
        default_factory=lambda: _env_bool("ENABLE_CHROME_DENOISE", False)
    )
    enable_long_page_guard: bool = field(
        default_factory=lambda: _env_bool("ENABLE_LONG_PAGE_GUARD", False)
    )
    # Opt-in General Document Post-Processing v4.6 (W3C <thead>/<th> + KaTeX-safe sanitizer
    # + repetition-tail/stray-CJK/bare-pagenum hygiene; strictly default OFF across all profiles)
    enable_document_postproc_v46: bool = field(
        default_factory=lambda: _env_bool("ENABLE_DOCUMENT_POSTPROC_V46", False)
    )
    # Opt-in Neuro-Symbolic Table Paradigm Prover (OTSL Grid-FSM + Decimal Accounting Conservation
    # + zero-regression balanced-math canonicalizer; strictly default OFF across all profiles)
    enable_table_paradigm_prover: bool = field(
        default_factory=lambda: _env_bool("ENABLE_TABLE_PARADIGM_PROVER", False)
    )
    table_grid_field_onnx_path: str = field(
        default_factory=lambda: _env_str("TABLE_GRID_FIELD_ONNX_PATH", "")
    )
    strict_runtime_deps: bool = field(
        default_factory=lambda: _env_bool("STRICT_RUNTIME_DEPS", True)
    )

    def __post_init__(self) -> None:
        self.vllm_url = (self.vllm_url or "").strip() or DEFAULT_VLLM_URL
        self.model_name = (self.model_name or DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
        raw_ipc_fmt = (self.ipc_image_format or "png").strip().lower()
        self.ipc_image_format = "jpeg" if raw_ipc_fmt in {"jpeg", "jpg"} else "png"
        self.ipc_jpeg_quality = max(70, min(98, int(self.ipc_jpeg_quality)))
        raw_profile = (self.serve_profile or "standard").strip().lower()
        self.serve_profile = (
            raw_profile
            if raw_profile in {"standard", "production_1p5", "lean_fast", "high_precision_table"}
            else "standard"
        )
        raw_mode = (self.pipeline_mode or "adaptive_1p5").strip().lower()
        if raw_mode == "1pass":
            raw_mode = "pure_1pass"
        self.pipeline_mode = raw_mode if raw_mode in {"pure_1pass", "adaptive_1p5"} else "adaptive_1p5"
        raw_backend = (self.layout_backend or "uzhi_layout_v1").strip().lower()
        self.uzhi_layout_v31_variant = (self.uzhi_layout_v31_variant or "").strip().lower()
        if not self.uzhi_layout_v31_variant:
            if "pcsafe" in raw_backend:
                self.uzhi_layout_v31_variant = "pcsafe_v2_int8"
            elif "perclass" in raw_backend:
                self.uzhi_layout_v31_variant = "perclass_int8"
        self.layout_backend = normalize_layout_backend(raw_backend)
        self.uzhi_layout_v31_onnx_path = (self.uzhi_layout_v31_onnx_path or "").strip()
        self.uzhi_layout_v31_url = (self.uzhi_layout_v31_url or "").strip()
        self.uzhi_layout_v1_onnx_path = (self.uzhi_layout_v1_onnx_path or "").strip()
        self.uzhi_layout_v1_url = (self.uzhi_layout_v1_url or "").strip()
        self.ppdoclayout_v4_onnx_path = (self.ppdoclayout_v4_onnx_path or "").strip()
        self.ppdoclayout_v4_url = (self.ppdoclayout_v4_url or "").strip()
        self.uvdoc_onnx_path = (self.uvdoc_onnx_path or "").strip()
        raw_pr_profile = (self.uzhi_physrect_profile or "luma_rigid").strip().lower()
        self.uzhi_physrect_profile = (
            raw_pr_profile if raw_pr_profile in {"luma_rigid", "luma_safe", "luma_geom", "zero_cpu"} else "luma_rigid"
        )
        self.table_grid_field_onnx_path = (self.table_grid_field_onnx_path or "").strip()
        self.table_crop_lora_name = (self.table_crop_lora_name or "").strip()
        self.table_crop_fallback_lora_name = (self.table_crop_fallback_lora_name or "").strip()
        self.vjudge_lora_name = (self.vjudge_lora_name or "").strip()
        self.mbr_dense_min_tables = max(1, int(self.mbr_dense_min_tables))
        self.split_max_pp_tables = max(1, int(self.split_max_pp_tables))
        self.v150_renderback_max_views = max(0, int(self.v150_renderback_max_views))
        self.v150_max_table_rescue_calls_per_page = max(0, int(self.v150_max_table_rescue_calls_per_page))
        self.max_render_edge = max(0, int(self.max_render_edge))
        self.p2_min_chars = max(1, int(self.p2_min_chars))
        self.p2_min_body_blocks = max(1, int(self.p2_min_body_blocks))
        self.p2_min_strips = max(1, int(self.p2_min_strips))
        self.visual_diff_url = (self.visual_diff_url or "").strip()
        self.visual_diff_model = (self.visual_diff_model or "").strip()
        raw_vd_mode = (self.visual_diff_trigger_mode or "strict_structural").strip().lower()
        self.visual_diff_trigger_mode = "all" if raw_vd_mode == "all" else "strict_structural"
        if self.enable_zero_lora_v150 is not None and self.enable_zero_lora_v150_weapons is None:
            self.enable_zero_lora_v150_weapons = bool(self.enable_zero_lora_v150)
        elif self.enable_zero_lora_v150_weapons is not None and self.enable_zero_lora_v150 is None:
            self.enable_zero_lora_v150 = bool(self.enable_zero_lora_v150_weapons)
        if self.serve_profile == "production_1p5":
            if os.getenv("UZHI_OCR_LUMA_PIPELINE_MODE") is None and self.pipeline_mode != "pure_1pass":
                self.pipeline_mode = "adaptive_1p5"
            if _env_opt_bool("ENABLE_P9C_TABLE_HTML_NORMALIZER") is None:
                self.enable_p9c_table_html_normalizer = True
            if _env_opt_bool("ENABLE_ZERO_LORA_V14PLUS_HARDENING") is None:
                self.enable_zero_lora_v14plus_hardening = True
            if self.default_dpi == 200 and os.getenv("UZHI_OCR_LUMA_DEFAULT_DPI") is None:
                self.default_dpi = 240
            if self.max_image_edge == 2048 and os.getenv("UZHI_OCR_LUMA_MAX_IMAGE_EDGE") is None:
                self.max_image_edge = 2800
            if self.max_render_edge == DEFAULT_MAX_RENDER_EDGE and os.getenv("UZHI_OCR_LUMA_MAX_RENDER_EDGE") is None:
                # Preserve full A4 @ 240 DPI (~1983x2807) in production_1p5 while still capping 78 MP giant scans.
                self.max_render_edge = max(self.max_render_edge, int(self.max_image_edge), 2808)
            if self.enable_zero_lora_v150 is None and self.enable_zero_lora_v150_weapons is None and not self.has_lora_adapters():
                self.enable_zero_lora_v150 = True
                self.enable_zero_lora_v150_weapons = True
        elif self.serve_profile in {"lean_fast", "high_precision_table"}:
            # Zero-TeX, deterministic production sweet-spot presets:
            #   - lean_fast (~1.18 calls/page, 2.2x faster): zero MBR, keeps vertical bands + compact grid + text rescue + Path B.
            #   - high_precision_table (~2.23 calls/page, -38.5% calls, ODB #1): adds Stage-3 table-only consensus + tightened det-3 Stage-4B.
            is_hp = self.serve_profile == "high_precision_table"
            if os.getenv("UZHI_OCR_LUMA_PIPELINE_MODE") is None and self.pipeline_mode != "pure_1pass":
                self.pipeline_mode = "adaptive_1p5"
            if _env_opt_bool("ENABLE_P9C_TABLE_HTML_NORMALIZER") is None:
                self.enable_p9c_table_html_normalizer = True
            if _env_opt_bool("ENABLE_ZERO_LORA_V14PLUS_HARDENING") is None:
                self.enable_zero_lora_v14plus_hardening = True
            if _env_opt_bool("ENABLE_PROSE_BYTE_LOCK") is None:
                self.enable_prose_byte_lock = True
            if _env_opt_bool("ENABLE_PATHB_HYGIENE") is None:
                self.enable_pathb_hygiene = True
            if self.enable_zero_lora_v150 is None and self.enable_zero_lora_v150_weapons is None and not self.has_lora_adapters():
                self.enable_zero_lora_v150 = True
                self.enable_zero_lora_v150_weapons = True
            if _env_opt_bool("ENABLE_V150_FORMULA_VISUAL_RESCUE") is None:
                self.enable_v150_formula_visual_rescue = False
            if _env_opt_bool("ENABLE_V150_FORMULA_CONSENSUS") is None and self.enable_v150_formula_consensus is None:
                self.enable_v150_formula_consensus = is_hp
            if _env_opt_bool("V150_FORMULA_CONSENSUS_SYNTACTIC_ONLY") is None:
                self.v150_formula_consensus_syntactic_only = is_hp
            if _env_opt_bool("ENABLE_V150_TABLE_CONSENSUS") is None and self.enable_v150_table_consensus is None:
                self.enable_v150_table_consensus = is_hp
            if _env_opt_bool("ENABLE_V150_MULTIVIEW_CONSENSUS") is None:
                self.enable_v150_multiview_consensus = False
            if _env_opt_bool("ENABLE_V150_RENDERBACK_TABLE_RESCUE") is None:
                self.enable_v150_renderback_table_rescue = is_hp
            if _env_opt_bool("V150_RENDERBACK_BROADSHEET_TRIGGER") is None:
                self.v150_renderback_broadsheet_trigger = False
            if _env_opt_bool("V150_RENDERBACK_REQUIRE_LOW_RB_OR_DOM") is None:
                self.v150_renderback_require_low_rb_or_dom = is_hp
            if os.getenv("UZHI_OCR_LUMA_V150_RENDERBACK_MAX_VIEWS") is None and self.v150_renderback_max_views == 0:
                self.v150_renderback_max_views = 3 if is_hp else 0
            # Keep v150_max_table_rescue_calls_per_page uncapped (0) by default in high_precision_table:
            # controlled 1,651-page ODB-1651 A/B on v3.2.2+ proved capping at 4 + financial fastpath regressed
            # NB by -0.1351 pp (-0.7010 pp table.all.TEDS). Callers can still cap explicitly via constructor or env.
            if _env_opt_bool("ENABLE_V150_HIGHRES_ONDEMAND_RECOVERY") is None:
                self.enable_v150_highres_ondemand_recovery = is_hp
            if os.getenv("UZHI_OCR_LUMA_SPLIT_MAX_PP_TABLES") is None and self.split_max_pp_tables == 6:
                self.split_max_pp_tables = 4
            if _env_opt_bool("ENABLE_P3B_MERGED_TABLE_SPLIT") is None:
                self.enable_p3b_merged_table_split = False
            if _env_opt_bool("ENABLE_P3C_BROADSHEET_CLUSTERS") is None:
                self.enable_p3c_broadsheet_clusters = False
            if _env_opt_bool("ENABLE_P3C_CROP_UPGRADE") is None:
                self.enable_p3c_crop_upgrade = False
            if _env_opt_bool("ENABLE_P3D_RAGGED_FULLPAGE") is None:
                self.enable_p3d_ragged_fullpage = False
            if _env_opt_bool("ENABLE_P5B_FORMULA_REFINEMENT") is None:
                self.enable_p5b_formula_refinement = is_hp
        # Resolve tri-state enable_financial_table_fastpath:
        # Default OFF in high_precision_table so empty-padded financial section rows and intact paired
        # tables receive full Stage-3/Stage-4B verification (+0.1351 pp NB / +0.7010 pp table.all.TEDS on ODB-1651);
        # stays ON by default in standard / production_1p5 / lean_fast and remains explicitly overridable.
        if self.enable_financial_table_fastpath is None:
            self.enable_financial_table_fastpath = self.serve_profile != "high_precision_table"
        else:
            self.enable_financial_table_fastpath = bool(self.enable_financial_table_fastpath)
        timeout_val = float(self.timeout_sec)
        if not math.isfinite(timeout_val) or timeout_val <= 0.0:
            raise ValueError(f"timeout_sec must be a positive finite number, got {self.timeout_sec!r}")
        self.timeout_sec = timeout_val
        wall_val = float(self.max_page_wall_sec)
        if not math.isfinite(wall_val):
            raise ValueError(f"max_page_wall_sec must be a finite number, got {self.max_page_wall_sec!r}")
        self.max_page_wall_sec = max(0.2, wall_val)
        self.max_recovery_calls_per_page = max(1, int(self.max_recovery_calls_per_page))

    def has_lora_adapters(self) -> bool:
        """Return True if any optional specialist LoRA adapter is configured."""
        return bool(self.table_crop_lora_name or self.table_crop_fallback_lora_name or self.vjudge_lora_name)

    def effective_zero_lora_v150_weapons(self, *, pipeline_mode: str | None = None) -> bool:
        """Resolve whether the unified Zero-LoRA visual self-verification pipeline is active."""
        mode = (pipeline_mode or self.pipeline_mode or "adaptive_1p5").strip().lower()
        if mode == "1pass":
            mode = "pure_1pass"
        if mode != "adaptive_1p5":
            return False
        if self.enable_zero_lora_v150_weapons is not None:
            return bool(self.enable_zero_lora_v150_weapons)
        return not self.has_lora_adapters()

    def effective_prose_rejoin_v2(self, *, pipeline_mode: str | None = None) -> bool:
        """Resolve whether Stage-5 ProseRejoin v2 is active (default True in unified adaptive_1p5)."""
        if self.enable_prose_rejoin_v2 is not None:
            return bool(self.enable_prose_rejoin_v2)
        return self.effective_zero_lora_v150_weapons(pipeline_mode=pipeline_mode)

    def effective_optical_deskew(self, *, pipeline_mode: str | None = None) -> bool:
        """Resolve whether Stage-0A optical deskew is active in adaptive_1p5."""
        mode = (pipeline_mode or self.pipeline_mode or "adaptive_1p5").strip().lower()
        if mode == "1pass":
            mode = "pure_1pass"
        if mode != "adaptive_1p5" or not self.enable_layout_sidecar:
            return False
        if self.enable_optical_deskew is not None:
            return bool(self.enable_optical_deskew)
        v150_on = (
            bool(self.enable_zero_lora_v150_weapons)
            if self.enable_zero_lora_v150_weapons is not None
            else bool(self.enable_layout_sidecar and not self.has_lora_adapters())
        )
        return bool(self.enable_uvdoc_dewarp or v150_on)

    def effective_flat_field_shadow_restore(self, *, pipeline_mode: str | None = None) -> bool:
        """Resolve whether Stage-0B flat-field shadow restoration is active in adaptive_1p5."""
        mode = (pipeline_mode or self.pipeline_mode or "adaptive_1p5").strip().lower()
        if mode == "1pass":
            mode = "pure_1pass"
        if mode != "adaptive_1p5":
            return False
        if self.enable_flat_field_shadow_restore is not None:
            return bool(self.enable_flat_field_shadow_restore)
        v150_on = (
            bool(self.enable_zero_lora_v150_weapons)
            if self.enable_zero_lora_v150_weapons is not None
            else bool(self.enable_layout_sidecar and not self.has_lora_adapters())
        )
        return bool(self.enable_uvdoc_dewarp or v150_on)


def resolve_eval_timeout_and_wall_sec(
    cfg: UzhiOCRLumaConfig,
    *,
    timeout_sec: float | None = None,
    max_page_wall_sec: float | None = None,
    default_timeout_sec: float = 600.0,
) -> None:
    """Resolve offline eval ``timeout_sec`` and align ``max_page_wall_sec >= timeout_sec`` unless overridden."""
    resolved_timeout = (
        float(timeout_sec) if timeout_sec is not None else _env_float("TIMEOUT_SEC", default_timeout_sec)
    )
    if not math.isfinite(resolved_timeout) or resolved_timeout <= 0.0:
        raise ValueError(f"timeout_sec must be a positive finite number, got {resolved_timeout!r}")
    cfg.timeout_sec = resolved_timeout

    raw_wall_env = os.getenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC")
    if max_page_wall_sec is not None:
        resolved_wall = float(max_page_wall_sec)
        if not math.isfinite(resolved_wall):
            raise ValueError(f"max_page_wall_sec must be a finite number, got {max_page_wall_sec!r}")
        cfg.max_page_wall_sec = max(0.2, resolved_wall)
    elif raw_wall_env is None or not raw_wall_env.strip():
        cfg.max_page_wall_sec = max(float(cfg.max_page_wall_sec), cfg.timeout_sec)
