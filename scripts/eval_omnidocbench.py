#!/usr/bin/env python3
"""Reproducible OmniDocBench & directory evaluation script for Uzhi-OCR Luma 3.1 via vLLM.

Routes every page through ``UzhiOCRLumaClient``'s unified 1.5-Stage Zero-LoRA entrypoint
(``pipeline_mode="adaptive_1p5"`` by default). Pass ``--no-prose-rejoin-v2`` to preserve raw
paragraph line breaks when required by downstream metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import httpx
from PIL import Image

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from uzhi_ocr_luma.client import UzhiOCRLumaClient  # noqa: E402
from uzhi_ocr_luma.config import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DEFAULT_VLLM_URL,
    UzhiOCRLumaConfig,
    _env_str,
    resolve_eval_timeout_and_wall_sec,
)

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


def _load_image_names(gt_json: Path | None, names_txt: Path | None, images_dir: Path) -> list[str]:
    if names_txt is not None:
        return [line.strip() for line in names_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    if gt_json is not None:
        rows = json.loads(gt_json.read_text(encoding="utf-8"))
        return [Path(r["page_info"]["image_path"]).name for r in rows]
    return sorted(p.name for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-url",
        default=_env_str("VLLM_URL", DEFAULT_VLLM_URL),
        type=str,
        help=f"OpenAI-compatible vLLM base URL, comma-separated supported (default: {DEFAULT_VLLM_URL})",
    )
    parser.add_argument(
        "--vllm-model",
        default=_env_str("MODEL_NAME", DEFAULT_MODEL_NAME),
        type=str,
        help=f"Served model name in vLLM (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument("--api-key", default=None, type=str, help="Optional vLLM Bearer API key")
    parser.add_argument("--images", required=True, type=Path, help="Directory of input page images")
    parser.add_argument("--output", required=True, type=Path, help="Output directory (writes predictions/*.md)")
    parser.add_argument("--gt-json", type=Path, default=None, help="Optional OmniDocBench JSON for page list")
    parser.add_argument("--names-txt", type=Path, default=None, help="Optional newline-separated image filename list")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent page workers per process (default: 16)")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of parallel OS worker processes for deterministic sharded evaluation (default: 1). "
            "Use e.g. --workers 2 --concurrency 16 to avoid single-process CPU/GIL/ONNX bottlenecks "
            "or to pin workers across comma-separated --vllm-url endpoints."
        ),
    )
    parser.add_argument("--summary-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--retry-tracebacks-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum per-page parse attempts with exponential backoff on transient errors (default: 3; 1 disables retries)",
    )
    parser.add_argument("--max-tokens", type=int, default=None, help="Max output tokens per VLM call (default: 8192)")
    parser.add_argument("--timeout-sec", type=float, default=None, help="Per-request HTTP timeout seconds")
    parser.add_argument(
        "--max-page-wall-sec",
        type=float,
        default=None,
        help=(
            "Per-page wall-clock budget seconds (defaults to >= timeout_sec unless "
            "UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC or --max-page-wall-sec is explicitly set)"
        ),
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=["standard", "production_1p5", "lean_fast", "high_precision_table"],
        default=None,
        help="Optional UzhiOCRLumaConfig serve_profile preset (e.g., 'lean_fast' or 'high_precision_table')",
    )
    parser.add_argument(
        "--pipeline-mode",
        type=str,
        choices=["adaptive_1p5", "pure_1pass", "1pass"],
        default="adaptive_1p5",
        help="Pipeline mode (default: 'adaptive_1p5' unified 1.5-Stage Zero-LoRA pipeline)",
    )
    parser.add_argument(
        "--layout-backend",
        type=str,
        choices=["uzhi_layout_v1", "pp_doclayout_v4"],
        default="pp_doclayout_v4",
        help="Layout sidecar backend in adaptive_1p5 mode (default: pp_doclayout_v4)",
    )
    parser.add_argument("--uzhi-layout-v1-onnx", type=str, default=None, help="Local Uzhi-Layout-v1 ONNX path")
    parser.add_argument("--uzhi-layout-v1-url", type=str, default=None, help="HTTP Uzhi-Layout-v1 sidecar URL")
    parser.add_argument("--ppdoclayout-v4-onnx", type=str, default=None, help="Local PP-DocLayoutV4 ONNX path")
    parser.add_argument("--ppdoclayout-v4-url", type=str, default=None, help="HTTP PP-DocLayoutV4 sidecar URL")
    parser.add_argument("--disable-layout-sidecar", action="store_true", help="Disable layout sidecar in adaptive_1p5")
    parser.add_argument("--enable-uvdoc-dewarp", action="store_true", help="Enable physics-gated UVDoc 3D dewarp")
    parser.add_argument("--uvdoc-onnx", type=str, default=None, help="Local UVDoc ONNX path")
    g_pr = parser.add_mutually_exclusive_group()
    g_pr.add_argument(
        "--enable-uzhi-physrect",
        dest="enable_uzhi_physrect",
        action="store_true",
        default=None,
        help="Enable pure-CPU Zero-UVDoc Stage-0 physical rectification (default: on)",
    )
    g_pr.add_argument(
        "--disable-uzhi-physrect",
        dest="enable_uzhi_physrect",
        action="store_false",
        help="Disable pure-CPU Zero-UVDoc Stage-0 physical rectification",
    )
    parser.add_argument(
        "--uzhi-physrect-profile",
        type=str,
        choices=["luma_rigid", "luma_safe", "luma_geom", "zero_cpu"],
        default="luma_rigid",
        help="Stage-0 uzhi_physrect profile (default: luma_rigid)",
    )
    parser.add_argument(
        "--disable-optical-deskew",
        action="store_true",
        help="Disable Stage-0A optical deskewing before layout & VLM",
    )
    parser.add_argument(
        "--disable-flat-field",
        action="store_true",
        help="Disable Stage-0B flat-field illumination/shadow restoration before VLM",
    )
    parser.add_argument(
        "--disable-stage0-preproc",
        action="store_true",
        help=(
            "Strictly disable ALL Stage-0 image pre-processing (uvdoc, uzhi_physrect, "
            "optical_deskew, flat_field_shadow_restore) so unmodified raw input images "
            "pass directly to layout analysis and Stage-1 VLM."
        ),
    )
    parser.add_argument(
        "--strip-running-headers-footers",
        action="store_true",
        help="Safely mask running headers/footers before Stage-1 VLM",
    )

    g_bbox = parser.add_mutually_exclusive_group()
    g_bbox.add_argument(
        "--strip-bbox-imgs",
        dest="strip_bbox_imgs",
        action="store_true",
        default=True,
        help="Strip <img src=\"images/bbox_...\" /> figure placeholders for clean Markdown scoring (default: on)",
    )
    g_bbox.add_argument(
        "--keep-bbox-imgs",
        dest="strip_bbox_imgs",
        action="store_false",
        help="Keep raw <img src=\"images/bbox_...\" /> figure placeholder tags in output Markdown",
    )

    g_v150 = parser.add_mutually_exclusive_group()
    g_v150.add_argument(
        "--enable-zero-lora-v150",
        dest="enable_zero_lora_v150",
        action="store_true",
        default=None,
        help="Explicitly enable unified Zero-LoRA visual self-verification (default on in adaptive_1p5)",
    )
    g_v150.add_argument(
        "--disable-zero-lora-v150",
        dest="enable_zero_lora_v150",
        action="store_false",
        help="Disable visual self-verification stages",
    )
    parser.add_argument(
        "--disable-text-precision-rescue",
        action="store_true",
        help="Disable Stage-4D deterministic 2-col de-interleave, blurry-scan (Q1a/Q1b) & XY-Cut (Q2) rescue",
    )
    parser.add_argument(
        "--disable-export-canon",
        action="store_true",
        help=(
            "Disable final pure-CPU export canonicalization (ruled label grids to HTML, repeated CJK "
            "table checkmarks to √/×, top-level aligned derivations to standalone $$, and operator-bearing "
            "pure-ASCII arithmetic unwrap). Enabled by default."
        ),
    )
    parser.add_argument(
        "--enable-p5-2mp-formula-upscale",
        action="store_true",
        help="Opt-in pure-physics 1.5x LANCZOS upscale on 1.0-2.5MP formula scans (0ms no-op on 4K)",
    )
    parser.add_argument(
        "--enable-p3-nyquist-38mp-table",
        action="store_true",
        help="Opt-in Render-Back verified 3.8MP LANCZOS Nyquist table pass on >=5MP 4K photos",
    )

    g_rejoin = parser.add_mutually_exclusive_group()
    g_rejoin.add_argument(
        "--enable-prose-rejoin-v2",
        dest="prose_rejoin_v2",
        action="store_true",
        default=None,
        help="Enable Stage-5 ProseRejoin v2 with 100%% TableLock + FormulaLock (default on in adaptive_1p5)",
    )
    g_rejoin.add_argument(
        "--no-prose-rejoin-v2",
        dest="prose_rejoin_v2",
        action="store_false",
        help="Disable Stage-5 ProseRejoin v2 (preserve raw paragraph line breaks)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip already-generated non-empty .md files (enabled by default; pass --overwrite to regenerate)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate predictions even if non-empty .md files already exist",
    )
    parser.add_argument(
        "--allow-degraded-env",
        action="store_true",
        help=(
            "Explicitly allow running adaptive_1p5 without required runtime dependencies "
            "(pdflatex, layout sidecar, onnxruntime, cv2). By default the script aborts with "
            "exit code 2 instead of silently emitting degraded/inaccurate results."
        ),
    )
    return parser


def resolve_eval_config(args: argparse.Namespace) -> UzhiOCRLumaConfig:
    mode = "pure_1pass" if args.pipeline_mode == "1pass" else args.pipeline_mode
    profile_arg = getattr(args, "profile", None)
    cfg_kwargs: dict[str, object] = dict(
        vllm_url=args.vllm_url,
        model_name=args.vllm_model,
        concurrency=max(1, int(args.concurrency)),
        pipeline_mode=mode,
        layout_backend=args.layout_backend,
        enable_layout_sidecar=not bool(args.disable_layout_sidecar),
        enable_uvdoc_dewarp=bool(args.enable_uvdoc_dewarp),
        uzhi_physrect_profile=str(getattr(args, "uzhi_physrect_profile", "luma_rigid")),
        strip_running_headers_footers=bool(args.strip_running_headers_footers),
        strip_bbox_imgs=bool(getattr(args, "strip_bbox_imgs", True)),
        strict_runtime_deps=not bool(getattr(args, "allow_degraded_env", False)),
    )
    if profile_arg:
        cfg_kwargs["serve_profile"] = profile_arg
    cfg = UzhiOCRLumaConfig(**cfg_kwargs)  # type: ignore[arg-type]
    if args.api_key is not None:
        cfg.api_key = args.api_key
    if args.max_tokens is not None:
        cfg.max_tokens = max(256, int(args.max_tokens))
    resolve_eval_timeout_and_wall_sec(
        cfg,
        timeout_sec=args.timeout_sec,
        max_page_wall_sec=getattr(args, "max_page_wall_sec", None),
        default_timeout_sec=600.0,
    )
    if args.uzhi_layout_v1_onnx:
        cfg.uzhi_layout_v1_onnx_path = args.uzhi_layout_v1_onnx
    if args.uzhi_layout_v1_url:
        cfg.uzhi_layout_v1_url = args.uzhi_layout_v1_url
    if args.ppdoclayout_v4_onnx:
        cfg.ppdoclayout_v4_onnx_path = args.ppdoclayout_v4_onnx
    if args.ppdoclayout_v4_url:
        cfg.ppdoclayout_v4_url = args.ppdoclayout_v4_url
    if args.uvdoc_onnx:
        cfg.uvdoc_onnx_path = args.uvdoc_onnx
    if getattr(args, "enable_uzhi_physrect", None) is not None:
        cfg.enable_uzhi_physrect = bool(args.enable_uzhi_physrect)
    if bool(getattr(args, "disable_optical_deskew", False)):
        cfg.enable_optical_deskew = False
    if bool(getattr(args, "disable_flat_field", False)):
        cfg.enable_flat_field_shadow_restore = False
    if bool(getattr(args, "disable_stage0_preproc", False)):
        cfg.enable_uvdoc_dewarp = False
        cfg.uvdoc_onnx_path = ""
        cfg.enable_uzhi_physrect = False
        cfg.enable_optical_deskew = False
        cfg.enable_flat_field_shadow_restore = False
        cfg.enable_pure_1pass_red_seal_preprocess = False
    if args.enable_zero_lora_v150 is not None:
        cfg.enable_zero_lora_v150_weapons = bool(args.enable_zero_lora_v150)
    if args.disable_text_precision_rescue:
        cfg.enable_text_precision_rescue = False
    if bool(getattr(args, "disable_export_canon", False)):
        cfg.enable_export_canonicalization = False
    if bool(getattr(args, "enable_p5_2mp_formula_upscale", False)):
        cfg.enable_p5_2mp_formula_upscale = True
    if bool(getattr(args, "enable_p3_nyquist_38mp_table", False)):
        cfg.enable_p3_nyquist_38mp_table = True
    if args.prose_rejoin_v2 is not None:
        cfg.enable_prose_rejoin_v2 = bool(args.prose_rejoin_v2)
    return cfg


def _stage0_summary_flags(cfg: UzhiOCRLumaConfig, readiness: dict[str, object]) -> dict[str, object]:
    is_adaptive = (cfg.pipeline_mode or "adaptive_1p5").strip().lower() == "adaptive_1p5"
    uvdoc_cfg = bool(is_adaptive and cfg.enable_layout_sidecar and cfg.enable_uvdoc_dewarp and cfg.uvdoc_onnx_path)
    physrect_cfg = bool(is_adaptive and cfg.enable_uzhi_physrect and not uvdoc_cfg)
    deskew_cfg = cfg.effective_optical_deskew()
    flat_field_cfg = cfg.effective_flat_field_shadow_restore()
    if "uzhi_physrect_active" in readiness:
        physrect_val = bool(readiness["uzhi_physrect_active"])
    else:
        physrect_val = physrect_cfg
    if "stage0_preproc_active" in readiness:
        stage0_val = bool(readiness["stage0_preproc_active"])
    else:
        stage0_val = bool(physrect_cfg or uvdoc_cfg or deskew_cfg or flat_field_cfg)
    return {
        "uzhi_physrect": physrect_val,
        "uzhi_physrect_profile": cfg.uzhi_physrect_profile,
        "optical_deskew": bool(readiness.get("optical_deskew_active", deskew_cfg)),
        "flat_field_shadow_restore": bool(readiness.get("flat_field_active", flat_field_cfg)),
        "stage0_preproc": stage0_val,
    }


async def _run_eval(args: argparse.Namespace) -> int:
    cfg = resolve_eval_config(args)
    names = _load_image_names(args.gt_json, args.names_txt, args.images)
    missing = [n for n in names if not (args.images / n).is_file()]
    if missing:
        sample = ", ".join(missing[:5])
        print(
            f"[Uzhi-OCR Luma Eval ERROR] Missing {len(missing)}/{len(names)} image(s) under {args.images}: {sample}",
            file=sys.stderr,
            flush=True,
        )
        return 2

    preds_dir = args.output / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pending = (
        list(names)
        if bool(getattr(args, "overwrite", False))
        else [
            n
            for n in names
            if not (
                (preds_dir / f"{Path(n).stem}.md").is_file()
                and (preds_dir / f"{Path(n).stem}.md").stat().st_size > 0
            )
        ]
    )
    done_count = len(names) - len(pending)
    v150_on = cfg.effective_zero_lora_v150_weapons()
    rejoin_on = cfg.effective_prose_rejoin_v2()

    t0 = time.monotonic()
    written = 0
    errors: dict[str, str] = {}
    retry_tracebacks: dict[str, list[dict[str, object]]] = {}
    max_attempts = max(1, int(getattr(args, "max_retries", 3)))
    sem = asyncio.Semaphore(max(1, int(args.concurrency)))

    with UzhiOCRLumaClient(cfg) as client:
        readiness = client.runtime_readiness()
        print(
            f"[Uzhi-OCR Luma Eval] mode={cfg.pipeline_mode} v150={v150_on} prose_rejoin_v2={rejoin_on} "
            f"strip_bbox_imgs={cfg.strip_bbox_imgs} "
            f"{readiness['status_line']} vllm={cfg.vllm_url} model={cfg.model_name} "
            f"total={len(names)} done={done_count} pending={len(pending)}",
            flush=True,
        )
        if (
            cfg.pipeline_mode == "adaptive_1p5"
            and readiness["missing_required"]
            and not bool(getattr(args, "allow_degraded_env", False))
        ):
            missing_str = ", ".join(readiness["missing_required"])
            print(
                f"[Uzhi-OCR Luma Eval ERROR] Missing required 1.5-Stage runtime dependency/dependencies: {missing_str}",
                file=sys.stderr,
                flush=True,
            )
            for warn_msg in readiness["warnings"]:
                print(f"  - {warn_msg}", file=sys.stderr, flush=True)
            print(
                "[Uzhi-OCR Luma Eval ERROR] Aborting before inference so degraded/wrong benchmark scores "
                "are NOT silently produced. Fix the missing dependency above, or pass --allow-degraded-env "
                "if you intentionally want a degraded run.",
                file=sys.stderr,
                flush=True,
            )
            return 2
        for warn_msg in readiness["warnings"]:
            print(f"[WARN] {warn_msg}", file=sys.stderr, flush=True)
        if not pending:
            return 0

        page_concurrency = max(1, int(args.concurrency))
        vlm_sem = asyncio.Semaphore(max(32, page_concurrency * 2))
        http_timeout = httpx.Timeout(connect=30.0, read=cfg.timeout_sec, write=60.0, pool=60.0)
        http_limits = httpx.Limits(
            max_connections=max(64, page_concurrency * 4),
            max_keepalive_connections=max(32, page_concurrency * 2),
        )

        async with httpx.AsyncClient(timeout=http_timeout, limits=http_limits) as shared_http:

            async def _one(name: str) -> None:
                nonlocal written
                img_path = args.images / name
                out_md = preds_dir / f"{Path(name).stem}.md"
                async with sem:
                    final_error: Exception | None = None
                    for attempt in range(1, max_attempts + 1):
                        rgb = None
                        try:
                            with Image.open(img_path) as opened:
                                rgb = opened.convert("RGB")
                            try:
                                res = await client.parse_images_async(
                                    [rgb],
                                    pipeline_mode=cfg.pipeline_mode,
                                    http_client=shared_http,
                                    vlm_semaphore=vlm_sem,
                                )
                            finally:
                                if rgb is not None:
                                    rgb.close()
                            tmp = out_md.with_suffix(".tmp")
                            md_out = res["md_content"]
                            tmp.write_text(md_out if md_out else "\n", encoding="utf-8")
                            tmp.replace(out_md)
                            written += 1
                            if attempt > 1:
                                retry_tracebacks.setdefault(name, []).append(
                                    {
                                        "attempt": attempt,
                                        "status": "success",
                                    }
                                )
                            final_error = None
                            break
                        except Exception as exc:  # noqa: BLE001
                            final_error = exc
                            retry_tracebacks.setdefault(name, []).append(
                                {
                                    "attempt": attempt,
                                    "status": "exception",
                                    "exception_repr": repr(exc),
                                    "traceback": traceback.format_exc(),
                                }
                            )
                            print(
                                f"[Uzhi-OCR Luma RETRY] {name} attempt={attempt}/{max_attempts} "
                                f"{type(exc).__name__}: {exc}",
                                flush=True,
                            )
                            if attempt < max_attempts:
                                await asyncio.sleep(float(2 ** (attempt - 1)))
                    if final_error is not None:
                        attempt_word = "attempt" if max_attempts == 1 else "attempts"
                        errors[name] = (
                            f"{type(final_error).__name__}: {final_error} "
                            f"(after {max_attempts} {attempt_word})"
                        )
                        # Preserve the stock evaluator contract: emit a whitespace-only
                        # prediction file on exhausted failure so downstream scorers treat it as zero.
                        out_md.write_text("\n", encoding="utf-8")
                        print(f"[Uzhi-OCR Luma ERR] {name}: {errors[name]}", flush=True)
                    if (written + len(errors)) % 25 == 0 or (written + len(errors)) == len(pending):
                        el = max(1.0, time.monotonic() - t0)
                        print(
                            f"[Uzhi-OCR Luma Eval] {written + len(errors)}/{len(pending)} "
                            f"written={written} errors={len(errors)} ({(written + len(errors)) / el * 60:.1f} pages/min)",
                            flush=True,
                        )

            await asyncio.gather(*(_one(n) for n in pending))

    summary = {
        "pipeline_mode": cfg.pipeline_mode,
        "zero_lora_v150_weapons": v150_on,
        "prose_rejoin_v2": rejoin_on,
        "strip_bbox_imgs": bool(cfg.strip_bbox_imgs),
        "export_canonicalization": bool(cfg.enable_export_canonicalization),
        **_stage0_summary_flags(cfg, readiness),
        "p5_2mp_formula_upscale": bool(cfg.enable_p5_2mp_formula_upscale),
        "p3_nyquist_38mp_table": bool(cfg.enable_p3_nyquist_38mp_table),
        "layout_backend": cfg.layout_backend,
        "timeout_sec": float(cfg.timeout_sec),
        "max_page_wall_sec": float(cfg.max_page_wall_sec),
        "runtime_readiness": readiness,
        "model_name": cfg.model_name,
        "total": len(names),
        "skipped_existing": done_count,
        "written": written,
        "errors": errors,
        "max_retries": max_attempts,
        "retry_traceback_count": sum(len(v) for v in retry_tracebacks.values()),
        "retry_traceback_pages": sorted(retry_tracebacks),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    summary_path = args.summary_out if getattr(args, "summary_out", None) is not None else (args.output / "eval_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    retry_tb_path = (
        args.retry_tracebacks_out
        if getattr(args, "retry_tracebacks_out", None) is not None
        else (args.output / "retry_tracebacks.json")
    )
    retry_tb_path.write_text(json.dumps(retry_tracebacks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors else 0


def _build_worker_cmd(
    args: argparse.Namespace,
    *,
    names_txt: Path,
    summary_out: Path,
    vllm_url: str,
    retry_tracebacks_out: Path | None = None,
) -> list[str]:
    cmd: list[str] = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--vllm-url",
        vllm_url,
        "--vllm-model",
        args.vllm_model,
        "--images",
        str(args.images),
        "--output",
        str(args.output),
        "--names-txt",
        str(names_txt),
        "--concurrency",
        str(max(1, int(args.concurrency))),
        "--workers",
        "1",
        "--summary-out",
        str(summary_out),
        "--max-retries",
        str(max(1, int(getattr(args, "max_retries", 3)))),
        "--pipeline-mode",
        args.pipeline_mode,
        "--layout-backend",
        args.layout_backend,
    ]
    if getattr(args, "profile", None):
        cmd.extend(["--profile", str(args.profile)])
    if retry_tracebacks_out is not None:
        cmd.extend(["--retry-tracebacks-out", str(retry_tracebacks_out)])
    if args.api_key is not None:
        cmd.extend(["--api-key", args.api_key])
    if args.max_tokens is not None:
        cmd.extend(["--max-tokens", str(int(args.max_tokens))])
    if args.timeout_sec is not None:
        cmd.extend(["--timeout-sec", str(float(args.timeout_sec))])
    if getattr(args, "max_page_wall_sec", None) is not None:
        cmd.extend(["--max-page-wall-sec", str(float(args.max_page_wall_sec))])
    if args.uzhi_layout_v1_onnx:
        cmd.extend(["--uzhi-layout-v1-onnx", args.uzhi_layout_v1_onnx])
    if args.uzhi_layout_v1_url:
        cmd.extend(["--uzhi-layout-v1-url", args.uzhi_layout_v1_url])
    if args.ppdoclayout_v4_onnx:
        cmd.extend(["--ppdoclayout-v4-onnx", args.ppdoclayout_v4_onnx])
    if args.ppdoclayout_v4_url:
        cmd.extend(["--ppdoclayout-v4-url", args.ppdoclayout_v4_url])
    if args.disable_layout_sidecar:
        cmd.append("--disable-layout-sidecar")
    stage0_off = bool(getattr(args, "disable_stage0_preproc", False))
    if args.enable_uvdoc_dewarp and not stage0_off:
        cmd.append("--enable-uvdoc-dewarp")
    if args.uvdoc_onnx and not stage0_off:
        cmd.extend(["--uvdoc-onnx", args.uvdoc_onnx])
    if stage0_off:
        cmd.append("--disable-stage0-preproc")
    else:
        if getattr(args, "enable_uzhi_physrect", None) is True:
            cmd.append("--enable-uzhi-physrect")
        elif getattr(args, "enable_uzhi_physrect", None) is False:
            cmd.append("--disable-uzhi-physrect")
        if getattr(args, "uzhi_physrect_profile", None):
            cmd.extend(["--uzhi-physrect-profile", str(args.uzhi_physrect_profile)])
    if bool(getattr(args, "disable_optical_deskew", False)):
        cmd.append("--disable-optical-deskew")
    if bool(getattr(args, "disable_flat_field", False)):
        cmd.append("--disable-flat-field")
    if args.strip_running_headers_footers:
        cmd.append("--strip-running-headers-footers")
    cmd.append("--strip-bbox-imgs" if bool(getattr(args, "strip_bbox_imgs", True)) else "--keep-bbox-imgs")
    if args.enable_zero_lora_v150 is True:
        cmd.append("--enable-zero-lora-v150")
    elif args.enable_zero_lora_v150 is False:
        cmd.append("--disable-zero-lora-v150")
    if args.disable_text_precision_rescue:
        cmd.append("--disable-text-precision-rescue")
    if bool(getattr(args, "disable_export_canon", False)):
        cmd.append("--disable-export-canon")
    if bool(getattr(args, "enable_p5_2mp_formula_upscale", False)):
        cmd.append("--enable-p5-2mp-formula-upscale")
    if bool(getattr(args, "enable_p3_nyquist_38mp_table", False)):
        cmd.append("--enable-p3-nyquist-38mp-table")
    if args.prose_rejoin_v2 is True:
        cmd.append("--enable-prose-rejoin-v2")
    elif args.prose_rejoin_v2 is False:
        cmd.append("--no-prose-rejoin-v2")
    if bool(getattr(args, "overwrite", False)):
        cmd.append("--overwrite")
    elif bool(getattr(args, "skip_existing", False)):
        cmd.append("--skip-existing")
    if bool(getattr(args, "allow_degraded_env", False)):
        cmd.append("--allow-degraded-env")
    return cmd


def _run_multiprocess_eval(args: argparse.Namespace) -> int:
    cfg = resolve_eval_config(args)
    names = _load_image_names(args.gt_json, args.names_txt, args.images)
    missing = [n for n in names if not (args.images / n).is_file()]
    if missing:
        sample = ", ".join(missing[:5])
        print(
            f"[Uzhi-OCR Luma Eval ERROR] Missing {len(missing)}/{len(names)} image(s) under {args.images}: {sample}",
            file=sys.stderr,
            flush=True,
        )
        return 2

    preds_dir = args.output / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pending = (
        list(names)
        if bool(getattr(args, "overwrite", False))
        else [
            n
            for n in names
            if not (
                (preds_dir / f"{Path(n).stem}.md").is_file()
                and (preds_dir / f"{Path(n).stem}.md").stat().st_size > 0
            )
        ]
    )
    done_count = len(names) - len(pending)
    num_workers = min(max(1, int(args.workers)), len(pending)) if pending else 1
    if num_workers <= 1:
        return asyncio.run(_run_eval(args))

    endpoints = [u.strip() for u in str(args.vllm_url).split(",") if u.strip()] or [DEFAULT_VLLM_URL]
    t0 = time.monotonic()
    print(
        f"[Uzhi-OCR Luma Eval] Launching {num_workers} worker processes "
        f"(per_worker_concurrency={max(1, int(args.concurrency))}, total={len(names)}, "
        f"done={done_count}, pending={len(pending)}, endpoints={len(endpoints)})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="luma_eval_shards_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        procs: list[tuple[int, subprocess.Popen[bytes], Path, Path]] = []
        for w in range(num_workers):
            shard_names = [n for idx, n in enumerate(pending) if idx % num_workers == w]
            shard_txt = tmp_path / f"shard_{w}.txt"
            shard_summary = tmp_path / f"summary_{w}.json"
            shard_retry_tb = tmp_path / f"retry_tracebacks_{w}.json"
            shard_txt.write_text("\n".join(shard_names) + "\n", encoding="utf-8")
            worker_url = endpoints[w % len(endpoints)]
            cmd = _build_worker_cmd(
                args,
                names_txt=shard_txt,
                summary_out=shard_summary,
                vllm_url=worker_url,
                retry_tracebacks_out=shard_retry_tb,
            )
            procs.append((w, subprocess.Popen(cmd), shard_summary, shard_retry_tb))

        rc_max = 0
        total_written = 0
        merged_errors: dict[str, str] = {}
        merged_retry_tracebacks: dict[str, list[dict[str, object]]] = {}
        merged_retry_count = 0
        merged_retry_pages: set[str] = set()
        readiness: dict[str, object] = {}
        for w, proc, shard_summary, shard_retry_tb in procs:
            rc = proc.wait()
            if rc > rc_max:
                rc_max = rc
            if shard_summary.is_file():
                part = json.loads(shard_summary.read_text(encoding="utf-8"))
                total_written += int(part.get("written", 0))
                merged_errors.update(part.get("errors", {}) or {})
                merged_retry_count += int(part.get("retry_traceback_count", 0) or 0)
                for p_name in part.get("retry_traceback_pages", []) or []:
                    merged_retry_pages.add(str(p_name))
                if not readiness and isinstance(part.get("runtime_readiness"), dict):
                    readiness = part["runtime_readiness"]
            elif rc != 0:
                merged_errors[f"worker_{w}"] = f"worker exited with code {rc} without summary"
            if shard_retry_tb.is_file():
                tb_part = json.loads(shard_retry_tb.read_text(encoding="utf-8"))
                if isinstance(tb_part, dict):
                    for k, v in tb_part.items():
                        if isinstance(v, list):
                            merged_retry_tracebacks.setdefault(str(k), []).extend(v)

    if rc_max == 2 and not total_written:
        return 2

    if merged_retry_tracebacks:
        merged_retry_count = sum(len(v) for v in merged_retry_tracebacks.values())
        merged_retry_pages = set(merged_retry_tracebacks)

    summary = {
        "pipeline_mode": cfg.pipeline_mode,
        "zero_lora_v150_weapons": cfg.effective_zero_lora_v150_weapons(),
        "prose_rejoin_v2": cfg.effective_prose_rejoin_v2(),
        "strip_bbox_imgs": bool(cfg.strip_bbox_imgs),
        "export_canonicalization": bool(cfg.enable_export_canonicalization),
        **_stage0_summary_flags(cfg, readiness),
        "p5_2mp_formula_upscale": bool(cfg.enable_p5_2mp_formula_upscale),
        "p3_nyquist_38mp_table": bool(cfg.enable_p3_nyquist_38mp_table),
        "layout_backend": cfg.layout_backend,
        "timeout_sec": float(cfg.timeout_sec),
        "max_page_wall_sec": float(cfg.max_page_wall_sec),
        "runtime_readiness": readiness,
        "model_name": cfg.model_name,
        "workers": num_workers,
        "total": len(names),
        "skipped_existing": done_count,
        "written": total_written,
        "errors": merged_errors,
        "max_retries": max(1, int(getattr(args, "max_retries", 3))),
        "retry_traceback_count": merged_retry_count,
        "retry_traceback_pages": sorted(merged_retry_pages),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    summary_path = args.summary_out if getattr(args, "summary_out", None) is not None else (args.output / "eval_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "retry_tracebacks.json").write_text(
        json.dumps(merged_retry_tracebacks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if (merged_errors or rc_max != 0) else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if max(1, int(getattr(args, "workers", 1))) > 1:
        return _run_multiprocess_eval(args)
    return asyncio.run(_run_eval(args))


if __name__ == "__main__":
    raise SystemExit(main())
