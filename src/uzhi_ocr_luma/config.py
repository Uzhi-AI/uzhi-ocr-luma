"""Environment-driven configuration for Uzhi-OCR Luma 3.1."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

# Process-wide lock guarding all pypdfium2 / PDFium C calls (PDFium is not thread-safe).
PDFIUM_RENDER_LOCK = threading.Lock()

DEFAULT_MODEL_NAME = "uzhi-ocr-luma-3.1"
DEFAULT_VLLM_PORT = 8096
DEFAULT_SERVE_PORT = 18091
DEFAULT_VLLM_URL = f"http://127.0.0.1:{DEFAULT_VLLM_PORT}/v1"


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
    max_image_edge: int = field(default_factory=lambda: _env_int("MAX_IMAGE_EDGE", 2048))
    max_tokens: int = field(default_factory=lambda: _env_int("MAX_TOKENS", 8192))
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.0))
    concurrency: int = field(default_factory=lambda: _env_int("CONCURRENCY", 16))
    timeout_sec: float = field(default_factory=lambda: _env_float("TIMEOUT_SEC", 300.0))

    # Unified 1.5-Stage Adaptive Hybrid mode ("adaptive_1p5" default; "pure_1pass"/"1pass" internal fallback)
    pipeline_mode: str = field(default_factory=lambda: _env_str("PIPELINE_MODE", "adaptive_1p5").lower())
    enable_layout_sidecar: bool = field(default_factory=lambda: _env_bool("ENABLE_LAYOUT_SIDECAR", True))
    layout_backend: str = field(default_factory=lambda: _env_str("LAYOUT_BACKEND", "uzhi_layout_v1").lower())
    uzhi_layout_v1_onnx_path: str = field(default_factory=lambda: _env_str("UZHI_LAYOUT_V1_ONNX_PATH", ""))
    uzhi_layout_v1_url: str = field(default_factory=lambda: _env_str("UZHI_LAYOUT_V1_URL", ""))
    ppdoclayout_v4_onnx_path: str = field(default_factory=lambda: _env_str("PPDOCLAYOUT_V4_ONNX_PATH", ""))
    ppdoclayout_v4_url: str = field(default_factory=lambda: _env_str("PPDOCLAYOUT_V4_URL", ""))
    uvdoc_onnx_path: str = field(default_factory=lambda: _env_str("UVDOC_ONNX_PATH", ""))
    enable_uvdoc_dewarp: bool = field(default_factory=lambda: _env_bool("ENABLE_UVDOC_DEWARP", False))
    strip_running_headers_footers: bool = field(
        default_factory=lambda: _env_bool("STRIP_RUNNING_HEADERS_FOOTERS", False)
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
    enable_zero_lora_v150_weapons: bool | None = field(
        default_factory=lambda: _env_opt_bool("ENABLE_ZERO_LORA_V150_WEAPONS")
    )
    enable_v150_multiview_consensus: bool = field(
        default_factory=lambda: _env_bool("ENABLE_V150_MULTIVIEW_CONSENSUS", True)
    )
    enable_v150_renderback_table_rescue: bool = field(
        default_factory=lambda: _env_bool("ENABLE_V150_RENDERBACK_TABLE_RESCUE", True)
    )
    enable_v150_p4_rot90_rescue: bool = field(default_factory=lambda: _env_bool("ENABLE_V150_P4_ROT90_RESCUE", True))
    enable_v150_formula_visual_rescue: bool = field(
        default_factory=lambda: _env_bool("ENABLE_V150_FORMULA_VISUAL_RESCUE", True)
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
    enable_text_precision_rescue: bool = field(
        default_factory=lambda: _env_bool("ENABLE_TEXT_PRECISION_RESCUE", True)
    )
    enable_export_canonicalization: bool = field(
        default_factory=lambda: _env_bool("ENABLE_EXPORT_CANONICALIZATION", True)
    )
    enable_stream_loop_abort: bool = field(
        default_factory=lambda: _env_bool(
            "ENABLE_STREAM_LOOP_ABORT",
            _env_bool("STREAM_LOOP_ABORT", False),
        )
    )
    strict_runtime_deps: bool = field(
        default_factory=lambda: _env_bool("STRICT_RUNTIME_DEPS", True)
    )

    def __post_init__(self) -> None:
        self.vllm_url = (self.vllm_url or "").strip() or DEFAULT_VLLM_URL
        self.model_name = (self.model_name or DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
        raw_mode = (self.pipeline_mode or "adaptive_1p5").strip().lower()
        if raw_mode == "1pass":
            raw_mode = "pure_1pass"
        self.pipeline_mode = raw_mode if raw_mode in {"pure_1pass", "adaptive_1p5"} else "adaptive_1p5"
        self.layout_backend = (self.layout_backend or "uzhi_layout_v1").strip().lower()
        self.uzhi_layout_v1_onnx_path = (self.uzhi_layout_v1_onnx_path or "").strip()
        self.uzhi_layout_v1_url = (self.uzhi_layout_v1_url or "").strip()
        self.ppdoclayout_v4_onnx_path = (self.ppdoclayout_v4_onnx_path or "").strip()
        self.ppdoclayout_v4_url = (self.ppdoclayout_v4_url or "").strip()
        self.uvdoc_onnx_path = (self.uvdoc_onnx_path or "").strip()
        self.table_crop_lora_name = (self.table_crop_lora_name or "").strip()
        self.table_crop_fallback_lora_name = (self.table_crop_fallback_lora_name or "").strip()
        self.vjudge_lora_name = (self.vjudge_lora_name or "").strip()
        self.mbr_dense_min_tables = max(1, int(self.mbr_dense_min_tables))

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
