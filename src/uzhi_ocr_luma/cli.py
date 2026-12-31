"""CLI entrypoint for Uzhi-OCR-Luma-3.1: `uzhi-ocr-luma parse` (file or directory) and `uzhi-ocr-luma serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from uzhi_ocr_luma import __version__
from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import DEFAULT_SERVE_PORT, UzhiOCRLumaConfig, normalize_layout_backend


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uzhi-ocr-luma",
        description="Uzhi-OCR-Luma-3.1 1.5-Stage Zero-LoRA Document Parsing CLI (by KingdomAI / 优智科技)",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_parse = sub.add_parser(
        "parse",
        help="Parse a PDF, image, or directory of images/PDFs via the unified 1.5-Stage Zero-LoRA pipeline",
    )
    p_parse.add_argument("input", type=Path, help="Input PDF file, image file, or directory of images/PDFs")
    p_parse.add_argument("-o", "--output", type=Path, default=Path("./output"), help="Output directory")
    p_parse.add_argument("--vllm-url", type=str, default=None, help="vLLM OpenAI-compatible base URL (comma-separated supported)")
    p_parse.add_argument("--model", type=str, default=None, help="Served model name (default: uzhi-ocr-luma-3.1)")
    p_parse.add_argument("--dpi", type=int, default=None, help="PDF rendering DPI (default: 200)")
    p_parse.add_argument("--task", type=str, default=None, help="Prompt preset (default: document_markdown)")
    p_parse.add_argument("--concurrency", type=int, default=None, help="Max concurrent VLM/file requests (default: 16)")
    p_parse.add_argument("--max-tokens", type=int, default=None, help="Max output tokens per VLM call (default: 8192)")
    p_parse.add_argument("--timeout-sec", type=float, default=None, help="Per-request HTTP timeout seconds (default: 300)")
    p_parse.add_argument(
        "--profile",
        type=str,
        choices=["standard", "production_1p5", "lean_fast", "high_precision_table"],
        default=None,
        help=(
            "Serve/parse preset profile: 'standard' (default), 'production_1p5', "
            "'lean_fast' (zero-TeX, zero-MBR ~2.2x faster), or "
            "'high_precision_table' (zero-TeX, zero formula MBR, tightened deterministic table consensus)"
        ),
    )
    p_parse.add_argument(
        "--pipeline-mode",
        type=str,
        choices=["adaptive_1p5", "pure_1pass", "1pass"],
        default=None,
        help="Pipeline mode: 'adaptive_1p5' (default unified 1.5-Stage Zero-LoRA pipeline) or internal 'pure_1pass'/'1pass' fallback",
    )
    p_parse.add_argument(
        "--layout-backend",
        type=str,
        default=None,
        help="Layout sidecar backend: 'uzhi_layout_v31' ('uzhi-layout-v3.1'), 'uzhi_layout_v1', or 'pp_doclayout_v4'",
    )
    p_parse.add_argument(
        "--uzhi-layout-v31-onnx",
        type=str,
        default=None,
        help="Local Uzhi-Layout-v3.1 ONNX path (e.g. perclass_int8 or pcsafe_v2_int8)",
    )
    p_parse.add_argument("--uzhi-layout-v31-url", type=str, default=None, help="HTTP Uzhi-Layout-v3.1 sidecar URL")
    p_parse.add_argument(
        "--uzhi-layout-v31-variant",
        type=str,
        choices=["perclass_int8", "pcsafe_v2_int8"],
        default=None,
        help="Preferred Uzhi-Layout-v3.1 quantized ONNX variant for default model lookup",
    )
    p_parse.add_argument("--uzhi-layout-v1-onnx", type=str, default=None, help="Local Uzhi-Layout-v1 ONNX path")
    p_parse.add_argument("--uzhi-layout-v1-url", type=str, default=None, help="HTTP Uzhi-Layout-v1 sidecar URL")
    p_parse.add_argument("--ppdoclayout-v4-onnx", type=str, default=None, help="Local PP-DocLayoutV4 ONNX path")
    p_parse.add_argument("--ppdoclayout-v4-url", type=str, default=None, help="HTTP PP-DocLayoutV4 sidecar URL")
    p_parse.add_argument(
        "--disable-layout-sidecar",
        action="store_true",
        help="Disable layout sidecar inside adaptive_1p5 mode",
    )
    p_parse.add_argument(
        "--enable-uvdoc-dewarp",
        action="store_true",
        help="Enable physics-gated UVDoc 3D dewarp + Stage 0A/0B restoration in adaptive_1p5 mode",
    )
    p_parse.add_argument("--uvdoc-onnx", type=str, default=None, help="Local UVDoc ONNX path")
    p_parse.add_argument(
        "--disable-uzhi-physrect",
        action="store_true",
        help="Disable pure-CPU Zero-UVDoc Stage-0 physical rectification in adaptive_1p5 mode",
    )
    p_parse.add_argument(
        "--disable-optical-deskew",
        action="store_true",
        help="Disable Stage-0A optical deskewing before layout & VLM",
    )
    p_parse.add_argument(
        "--disable-flat-field",
        action="store_true",
        help="Disable Stage-0B flat-field illumination/shadow restoration before VLM",
    )
    p_parse.add_argument(
        "--disable-stage0-preproc",
        action="store_true",
        help="Strictly disable ALL Stage-0 pixel transforms (uvdoc, uzhi_physrect, optical_deskew, flat_field)",
    )
    p_parse.add_argument(
        "--strip-running-headers-footers",
        action="store_true",
        help="Safely mask running headers/footers/page numbers before VLM in adaptive_1p5 mode",
    )
    p_parse.add_argument(
        "--strip-chrome-bands",
        action="store_true",
        help="Opt-in Uzhi-Layout visual masking of header/footer/page_number/aside_text chrome bands before Stage-1",
    )
    p_parse.add_argument(
        "--enable-multiview-table-mbr",
        action="store_true",
        help="Enable opt-in canonical-HTML multi-view table MBR consensus on all tables",
    )
    p_parse.add_argument(
        "--table-crop-lora-name",
        type=str,
        default=None,
        help="Hot-swap single-table crop specialist LoRA name on vLLM (--enable-lora)",
    )
    p_parse.add_argument(
        "--table-crop-fallback-lora-name",
        type=str,
        default=None,
        help="Optional missing-crop fallback LoRA name when primary table crop is empty",
    )
    p_parse.add_argument(
        "--vjudge-lora-name",
        type=str,
        default=None,
        help="Optional pairwise visual judge LoRA name for Stage 7 True-MBR tie-breaking",
    )
    p_parse.add_argument(
        "--mbr-dense-min-tables",
        type=int,
        default=None,
        help="Minimum tables/page threshold for dense Pillar-A crop replacement (default: 4)",
    )
    p_parse.add_argument(
        "--enable-multiview-formula-mbr",
        action="store_true",
        help="Enable opt-in 4-view cross-modal display formula MBR consensus on all formula pages",
    )
    p_parse.add_argument(
        "--enable-p9c-table-html-normalizer",
        action="store_true",
        help="Enable opt-in P9c universal pure-stdlib HTML5 table DOM normalizer",
    )
    p_parse.add_argument(
        "--enable-zero-lora-v14plus-hardening",
        action="store_true",
        help="Enable opt-in Zero-LoRA hardening (Prose/RO Byte-Lock, P9c, Stage-0 slide guard, H4/H5/H6)",
    )

    g_v150 = p_parse.add_mutually_exclusive_group()
    g_v150.add_argument(
        "--enable-zero-lora-v150-weapons",
        dest="zero_lora_v150_weapons",
        action="store_true",
        default=None,
        help="Explicitly enable unified Zero-LoRA general visual pipeline (auto-enabled in adaptive_1p5 when no LoRA is set)",
    )
    g_v150.add_argument(
        "--disable-zero-lora-v150-weapons",
        dest="zero_lora_v150_weapons",
        action="store_false",
        help="Disable unified Zero-LoRA visual self-verification stages",
    )
    p_parse.add_argument(
        "--disable-v150-multiview-consensus",
        action="store_true",
        help="Opt out of Stage 3 live multi-scale table consensus & 4-view formula MBR",
    )
    p_parse.add_argument(
        "--disable-v150-renderback-table-rescue",
        action="store_true",
        help="Opt out of Stage 4B W1 Render-Back direct unlock & Best-of-4 table rescue",
    )
    p_parse.add_argument(
        "--disable-v150-p4-rot90-rescue",
        action="store_true",
        help="Opt out of Stage 4A P4_ROT90 upright 90-degree rotated table rescue",
    )
    p_parse.add_argument(
        "--disable-v150-formula-visual-rescue",
        action="store_true",
        help="Opt out of Stage 4C pdflatex compile repair & Render-Back display-formula visual rescue",
    )
    p_parse.add_argument(
        "--disable-table-visual-uncollapse",
        action="store_true",
        help="Opt out of row-locked horizontal table column un-collapse",
    )
    p_parse.add_argument(
        "--disable-table-header-row-recovery",
        action="store_true",
        help="Opt out of 3-view consensus missing table header-row recovery",
    )
    p_parse.add_argument(
        "--disable-table-compact-grid-recovery",
        action="store_true",
        help="Opt out of de-tabulated compact grid missing-table in-place recovery",
    )
    p_parse.add_argument(
        "--disable-multitable-bipartite-pairing",
        action="store_true",
        help="Opt out of content-verified multi-table bipartite pairing and omitted-table recovery",
    )
    p_parse.add_argument(
        "--disable-text-precision-rescue",
        action="store_true",
        help="Opt out of Stage 4D guarded blurry-scan (Q1a/Q1b) & 2-3 column XY-Cut (Q2) rescue",
    )
    p_parse.add_argument(
        "--enable-broadsheet-strips-p2",
        action="store_true",
        help="Enable opt-in P2-Strips v3 broadsheet divide-and-conquer (default OFF)",
    )
    p_parse.add_argument(
        "--enable-visual-diff-table-refiner",
        action="store_true",
        help="Enable opt-in Exp-2B v2 Visual Render-and-Diff Table Refiner (default OFF)",
    )
    p_parse.add_argument(
        "--visual-diff-url",
        type=str,
        default=None,
        help="Optional vLLM base URL for Visual-Diff Table Refiner (defaults to primary --vllm-url)",
    )
    p_parse.add_argument(
        "--visual-diff-model",
        type=str,
        default=None,
        help="Optional served model name for Visual-Diff Table Refiner (e.g. exp2b_v2_a075)",
    )
    p_parse.add_argument(
        "--visual-diff-trigger-mode",
        type=str,
        choices=["strict_structural", "all"],
        default=None,
        help="Trigger mode for Visual-Diff Table Refiner ('strict_structural' default or 'all')",
    )

    g_rejoin = p_parse.add_mutually_exclusive_group()
    g_rejoin.add_argument(
        "--enable-prose-rejoin-v2",
        dest="prose_rejoin_v2",
        action="store_true",
        default=None,
        help="Explicitly enable Stage-5 ProseRejoin v2 with 100%% TableLock + FormulaLock (default True in unified adaptive_1p5)",
    )
    g_rejoin.add_argument(
        "--no-prose-rejoin-v2",
        dest="prose_rejoin_v2",
        action="store_false",
        help="Disable Stage-5 ProseRejoin v2 (preserve raw line breaks when needed by downstream consumers)",
    )

    p_parse.add_argument("--recursive", action="store_true", help="Recursively discover files when input is a directory")
    p_parse.add_argument("--skip-existing", action="store_true", help="Skip already generated non-empty .md files in batch directory mode")
    p_parse.add_argument("--md-only", action="store_true", help="Write only .md files (omit per-file *_pages.json)")
    p_parse.add_argument(
        "--allow-degraded-env",
        action="store_true",
        help=(
            "Explicitly allow running adaptive_1p5 without required runtime dependencies "
            "(pdflatex, layout sidecar, onnxruntime, cv2). By default CLI aborts with exit code 2."
        ),
    )

    p_serve = sub.add_parser("serve", help="Start the Uzhi-OCR-Luma-3.1 HTTP API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=DEFAULT_SERVE_PORT)
    p_serve.add_argument(
        "--profile",
        type=str,
        choices=["standard", "production_1p5", "lean_fast", "high_precision_table"],
        default=None,
        help="Optional UzhiOCRLumaConfig serve_profile preset for the HTTP server (sets UZHI_OCR_LUMA_PROFILE)",
    )
    p_serve.add_argument(
        "--allow-degraded-env",
        action="store_true",
        help="Explicitly allow starting the HTTP server in adaptive_1p5 mode without pdflatex/sidecar.",
    )
    return parser


def build_config_from_args(args: argparse.Namespace) -> UzhiOCRLumaConfig:
    """Resolve ``UzhiOCRLumaConfig`` deterministically from parsed CLI arguments."""
    profile_arg = getattr(args, "profile", None)
    cfg = UzhiOCRLumaConfig(serve_profile=profile_arg) if profile_arg else UzhiOCRLumaConfig()
    if args.vllm_url:
        cfg.vllm_url = args.vllm_url
    if args.model:
        cfg.model_name = args.model
    if args.concurrency is not None:
        cfg.concurrency = max(1, int(args.concurrency))
    if args.max_tokens is not None:
        cfg.max_tokens = max(256, int(args.max_tokens))
    if args.timeout_sec is not None:
        cfg.timeout_sec = float(args.timeout_sec)
    if args.pipeline_mode:
        cfg.pipeline_mode = "pure_1pass" if args.pipeline_mode == "1pass" else args.pipeline_mode
    if getattr(args, "layout_backend", None):
        raw_lb = str(args.layout_backend).strip().lower()
        if "pcsafe" in raw_lb:
            cfg.uzhi_layout_v31_variant = "pcsafe_v2_int8"
        elif "perclass" in raw_lb:
            cfg.uzhi_layout_v31_variant = "perclass_int8"
        cfg.layout_backend = normalize_layout_backend(raw_lb)
    if getattr(args, "uzhi_layout_v31_onnx", None):
        cfg.uzhi_layout_v31_onnx_path = args.uzhi_layout_v31_onnx
    if getattr(args, "uzhi_layout_v31_url", None):
        cfg.uzhi_layout_v31_url = args.uzhi_layout_v31_url
    if getattr(args, "uzhi_layout_v31_variant", None):
        cfg.uzhi_layout_v31_variant = str(args.uzhi_layout_v31_variant).strip().lower()
    if args.uzhi_layout_v1_onnx:
        cfg.uzhi_layout_v1_onnx_path = args.uzhi_layout_v1_onnx
    if args.uzhi_layout_v1_url:
        cfg.uzhi_layout_v1_url = args.uzhi_layout_v1_url
    if args.ppdoclayout_v4_onnx:
        cfg.ppdoclayout_v4_onnx_path = args.ppdoclayout_v4_onnx
    if args.ppdoclayout_v4_url:
        cfg.ppdoclayout_v4_url = args.ppdoclayout_v4_url
    if args.disable_layout_sidecar:
        cfg.enable_layout_sidecar = False
    if args.enable_uvdoc_dewarp:
        cfg.enable_uvdoc_dewarp = True
    if args.uvdoc_onnx:
        cfg.uvdoc_onnx_path = args.uvdoc_onnx
    if getattr(args, "disable_uzhi_physrect", False):
        cfg.enable_uzhi_physrect = False
    if getattr(args, "disable_optical_deskew", False):
        cfg.enable_optical_deskew = False
    if getattr(args, "disable_flat_field", False):
        cfg.enable_flat_field_shadow_restore = False
    if getattr(args, "disable_stage0_preproc", False):
        cfg.enable_uvdoc_dewarp = False
        cfg.uvdoc_onnx_path = ""
        cfg.enable_uzhi_physrect = False
        cfg.enable_optical_deskew = False
        cfg.enable_flat_field_shadow_restore = False
        cfg.enable_pure_1pass_red_seal_preprocess = False
    if args.strip_running_headers_footers:
        cfg.strip_running_headers_footers = True
    if args.strip_chrome_bands:
        cfg.uzhi_strip_chrome_bands = True
    if args.enable_multiview_table_mbr:
        cfg.enable_multiview_table_mbr = True
    if args.table_crop_lora_name:
        cfg.table_crop_lora_name = args.table_crop_lora_name
    if args.table_crop_fallback_lora_name:
        cfg.table_crop_fallback_lora_name = args.table_crop_fallback_lora_name
    if args.vjudge_lora_name:
        cfg.vjudge_lora_name = args.vjudge_lora_name
    if args.mbr_dense_min_tables is not None:
        cfg.mbr_dense_min_tables = max(1, int(args.mbr_dense_min_tables))
    if args.enable_multiview_formula_mbr:
        cfg.enable_multiview_formula_mbr = True
    if args.enable_p9c_table_html_normalizer:
        cfg.enable_p9c_table_html_normalizer = True
    if args.enable_zero_lora_v14plus_hardening:
        cfg.enable_zero_lora_v14plus_hardening = True
    if args.zero_lora_v150_weapons is not None:
        cfg.enable_zero_lora_v150_weapons = bool(args.zero_lora_v150_weapons)
    if args.disable_v150_multiview_consensus:
        cfg.enable_v150_multiview_consensus = False
    if args.disable_v150_renderback_table_rescue:
        cfg.enable_v150_renderback_table_rescue = False
    if args.disable_v150_p4_rot90_rescue:
        cfg.enable_v150_p4_rot90_rescue = False
    if args.disable_v150_formula_visual_rescue:
        cfg.enable_v150_formula_visual_rescue = False
    if args.disable_table_visual_uncollapse:
        cfg.enable_table_visual_uncollapse = False
    if args.disable_table_header_row_recovery:
        cfg.enable_table_header_row_recovery = False
    if args.disable_table_compact_grid_recovery:
        cfg.enable_table_compact_grid_recovery = False
    if args.disable_multitable_bipartite_pairing:
        cfg.enable_multitable_bipartite_pairing = False
    if args.disable_text_precision_rescue:
        cfg.enable_text_precision_rescue = False
    if getattr(args, "enable_broadsheet_strips_p2", False):
        cfg.enable_broadsheet_strips_p2 = True
    if getattr(args, "enable_visual_diff_table_refiner", False):
        cfg.enable_visual_diff_table_refiner = True
    if getattr(args, "visual_diff_url", None):
        cfg.visual_diff_url = str(args.visual_diff_url).strip()
    if getattr(args, "visual_diff_model", None):
        cfg.visual_diff_model = str(args.visual_diff_model).strip()
    if getattr(args, "visual_diff_trigger_mode", None):
        cfg.visual_diff_trigger_mode = str(args.visual_diff_trigger_mode).strip().lower()
    if args.prose_rejoin_v2 is not None:
        cfg.enable_prose_rejoin_v2 = bool(args.prose_rejoin_v2)
    if bool(getattr(args, "allow_degraded_env", False)):
        cfg.strict_runtime_deps = False
    return cfg


def _preflight_or_exit(client: UzhiOCRLumaClient, *, allow_degraded: bool) -> None:
    if client.config.pipeline_mode != "adaptive_1p5" or allow_degraded:
        return
    try:
        client.assert_runtime_readiness(allow_degraded=False)
    except RuntimeError as exc:
        print(f"[uzhi-ocr-luma ERROR] {exc}", file=sys.stderr, flush=True)
        print(
            "[uzhi-ocr-luma ERROR] Aborting instead of silently producing degraded OCR output. "
            "Install the missing dependency above, pass --allow-degraded-env, or use --pipeline-mode pure_1pass.",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2) from exc


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    allow_degraded = bool(getattr(args, "allow_degraded_env", False))
    if args.command == "serve":
        import os

        import uvicorn

        if getattr(args, "profile", None):
            os.environ["UZHI_OCR_LUMA_PROFILE"] = str(args.profile)
        if allow_degraded:
            os.environ["UZHI_OCR_LUMA_STRICT_RUNTIME_DEPS"] = "false"
        else:
            with UzhiOCRLumaClient(UzhiOCRLumaConfig()) as preflight_client:
                _preflight_or_exit(preflight_client, allow_degraded=False)
        uvicorn.run("uzhi_ocr_luma.serve:create_app", factory=True, host=args.host, port=args.port)
        return

    if not args.input.exists():
        parser.error(f"Input path not found: {args.input}")

    cfg = build_config_from_args(args)

    if args.input.is_dir():
        with UzhiOCRLumaClient(cfg) as client:
            _preflight_or_exit(client, allow_degraded=allow_degraded)
            summary = client.parse_directory(
                args.input,
                args.output,
                dpi=args.dpi,
                prompt=args.task,
                pipeline_mode=cfg.pipeline_mode,
                recursive=bool(args.recursive),
                skip_existing=bool(args.skip_existing),
                write_pages_json=not bool(args.md_only),
            )
        print(
            f"[uzhi-ocr-luma] Parsed directory {args.input} -> {args.output} "
            f"({summary['succeeded']}/{summary['total_files']} succeeded, {summary['skipped']} skipped, "
            f"{summary['failed']} failed, mode={summary['pipeline_mode']}, "
            f"v150={summary['zero_lora_v150_weapons']}, prose_rejoin_v2={summary['prose_rejoin_v2']})"
        )
        return

    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")

    with UzhiOCRLumaClient(cfg) as client:
        _preflight_or_exit(client, allow_degraded=allow_degraded)
        res = client.parse_file(args.input, dpi=args.dpi, prompt=args.task, pipeline_mode=cfg.pipeline_mode)

    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    (args.output / f"{stem}.md").write_text(res["md_content"], encoding="utf-8")
    if not args.md_only:
        (args.output / f"{stem}_pages.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[uzhi-ocr-luma] Saved {args.output / f'{stem}.md'} ({res['num_pages']} pages)")


if __name__ == "__main__":
    main()
