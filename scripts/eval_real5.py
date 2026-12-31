#!/usr/bin/env python3
"""Reproducible 5-scenario Real5-OmniDocBench evaluation script for Uzhi-OCR Luma 3.1 via vLLM.

Sequentially evaluates all five Real5 physical degradation scenarios (``Scanning``, ``Skew``,
``Illumination``, ``Warping``, ``Screen-Photography``) through ``scripts/eval_omnidocbench.py``
(which routes every page through ``UzhiOCRLumaClient``'s unified 1.5-Stage Zero-LoRA pipeline)
and writes a unified ``real5_eval_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from uzhi_ocr_luma.config import UzhiOCRLumaConfig  # noqa: E402

DEFAULT_SCENARIOS: tuple[str, ...] = (
    "Scanning",
    "Skew",
    "Illumination",
    "Warping",
    "Screen-Photography",
)


def resolve_scenario_images_dir(dataset_root: Path, scenario: str) -> Path | None:
    """Locate the image directory for a Real5 scenario under common HF/local folder layouts."""
    candidates = (
        dataset_root / scenario / "images",
        dataset_root / scenario,
        dataset_root / f"Real5-OmniDocBench-{scenario}" / "images",
        dataset_root / f"Real5-OmniDocBench-{scenario}",
    )
    for cand in candidates:
        if cand.is_dir() and any(p.is_file() for p in cand.iterdir()):
            return cand
    return None


def resolve_scenario_gt_json(dataset_root: Path, scenario: str) -> Path | None:
    """Locate an optional scenario GT JSON file if present alongside the dataset."""
    candidates = (
        dataset_root / f"Real5-OmniDocBench-{scenario}_gt_ready.json",
        dataset_root / f"Real5-OmniDocBench-{scenario}_gt.json",
        dataset_root / scenario / f"{scenario}.json",
        dataset_root / f"{scenario}_gt.json",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path, help="Root folder of Real5-OmniDocBench scenarios")
    parser.add_argument("--output", required=True, type=Path, help="Output directory (creates <scenario>/predictions/*.md)")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8096/v1", type=str)
    parser.add_argument("--vllm-model", default="uzhi-ocr-luma-3.1", type=str)
    parser.add_argument("--api-key", default=None, type=str)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_SCENARIOS),
        help="Scenarios to run (default: all 5 Real5 scenarios)",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel OS worker processes forwarded to scripts/eval_omnidocbench.py (default: 1)",
    )
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--timeout-sec", type=float, default=None)
    parser.add_argument(
        "--max-page-wall-sec",
        type=float,
        default=None,
        help="Optional per-page wall-clock budget seconds forwarded to scripts/eval_omnidocbench.py",
    )
    parser.add_argument(
        "--pipeline-mode",
        type=str,
        choices=["adaptive_1p5", "pure_1pass", "1pass"],
        default="adaptive_1p5",
    )
    parser.add_argument(
        "--layout-backend",
        type=str,
        choices=["uzhi_layout_v1", "pp_doclayout_v4"],
        default="pp_doclayout_v4",
    )
    parser.add_argument("--uzhi-layout-v1-onnx", type=str, default=None)
    parser.add_argument("--uzhi-layout-v1-url", type=str, default=None)
    parser.add_argument("--ppdoclayout-v4-onnx", type=str, default=None)
    parser.add_argument("--ppdoclayout-v4-url", type=str, default=None)
    parser.add_argument("--uvdoc-onnx", type=str, default=None, help="Local UVDoc ONNX path (auto-enables physics-gated UVDoc)")
    parser.add_argument("--disable-uvdoc-dewarp", action="store_true", help="Disable UVDoc even if --uvdoc-onnx is provided")
    parser.add_argument(
        "--disable-uzhi-physrect",
        action="store_true",
        help="Disable pure-CPU Zero-UVDoc Stage-0 physical rectification (enabled by default)",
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
            "optical_deskew, flat_field_shadow_restore) so raw degraded images pass "
            "directly to layout analysis and Stage-1 VLM."
        ),
    )
    parser.add_argument("--no-prose-rejoin-v2", action="store_true")
    parser.add_argument(
        "--disable-export-canon",
        action="store_true",
        help="Disable final pure-CPU export canonicalization (enabled by default)",
    )
    parser.add_argument(
        "--enable-p5-2mp-formula-upscale",
        action="store_true",
        help="Enable opt-in pure-physics 1.5x LANCZOS upscale on 1.0-2.5MP formula scans",
    )
    parser.add_argument(
        "--enable-p3-nyquist-38mp-table",
        action="store_true",
        help="Enable opt-in Render-Back verified 4K 3.8MP Nyquist table pass",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-bbox-imgs", action="store_true")
    parser.add_argument(
        "--allow-degraded-env",
        action="store_true",
        help="Explicitly allow running adaptive_1p5 without required runtime dependencies (pdflatex, sidecar, onnxruntime, cv2)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_script = Path(__file__).resolve().parent / "eval_omnidocbench.py"
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    stage0_off = bool(getattr(args, "disable_stage0_preproc", False))
    norm_mode = "pure_1pass" if args.pipeline_mode == "1pass" else args.pipeline_mode
    eff_cfg = UzhiOCRLumaConfig(
        pipeline_mode=norm_mode,
        layout_backend=args.layout_backend,
        enable_layout_sidecar=True,
        enable_uvdoc_dewarp=(not stage0_off) and bool(args.uvdoc_onnx and not args.disable_uvdoc_dewarp),
        uzhi_physrect_profile=str(getattr(args, "uzhi_physrect_profile", "luma_rigid")),
    )
    if args.uvdoc_onnx and not args.disable_uvdoc_dewarp and not stage0_off:
        eff_cfg.uvdoc_onnx_path = args.uvdoc_onnx
    if bool(getattr(args, "disable_uzhi_physrect", False)):
        eff_cfg.enable_uzhi_physrect = False
    if bool(getattr(args, "disable_optical_deskew", False)):
        eff_cfg.enable_optical_deskew = False
    if bool(getattr(args, "disable_flat_field", False)):
        eff_cfg.enable_flat_field_shadow_restore = False
    if stage0_off:
        eff_cfg.enable_uvdoc_dewarp = False
        eff_cfg.uvdoc_onnx_path = ""
        eff_cfg.enable_uzhi_physrect = False
        eff_cfg.enable_optical_deskew = False
        eff_cfg.enable_flat_field_shadow_restore = False
        eff_cfg.enable_pure_1pass_red_seal_preprocess = False
    if bool(getattr(args, "disable_export_canon", False)):
        eff_cfg.enable_export_canonicalization = False

    is_adaptive = norm_mode == "adaptive_1p5"
    uvdoc_on = bool(is_adaptive and eff_cfg.enable_layout_sidecar and eff_cfg.enable_uvdoc_dewarp and eff_cfg.uvdoc_onnx_path)
    physrect_on = bool(is_adaptive and eff_cfg.enable_uzhi_physrect and not uvdoc_on)
    physrect_profile = eff_cfg.uzhi_physrect_profile
    deskew_on = eff_cfg.effective_optical_deskew()
    flat_field_on = eff_cfg.effective_flat_field_shadow_restore()
    export_canon_on = bool(eff_cfg.enable_export_canonicalization)
    print(
        f"[Real5 Eval] pipeline_mode={args.pipeline_mode} layout_backend={args.layout_backend} "
        f"physrect={'ON(' + physrect_profile + ')' if physrect_on else 'OFF'} "
        f"uvdoc={'ACTIVE' if uvdoc_on else 'OFF'} "
        f"deskew={'ON' if deskew_on else 'OFF'} "
        f"flat_field={'ON' if flat_field_on else 'OFF'} "
        f"export_canon={'ON' if export_canon_on else 'OFF'} "
        f"workers={max(1, int(args.workers))} concurrency={max(1, int(args.concurrency))}",
        flush=True,
    )
    per_scenario: dict[str, Any] = {}
    any_error = False

    for scenario in args.scenarios:
        img_dir = resolve_scenario_images_dir(args.dataset_root, scenario)
        if img_dir is None:
            per_scenario[scenario] = {"error": f"Scenario image directory not found under {args.dataset_root}"}
            any_error = True
            continue
        sc_out = args.output / scenario
        cmd: list[str] = [
            sys.executable,
            str(eval_script),
            "--vllm-url",
            args.vllm_url,
            "--vllm-model",
            args.vllm_model,
            "--images",
            str(img_dir),
            "--output",
            str(sc_out),
            "--pipeline-mode",
            args.pipeline_mode,
            "--layout-backend",
            args.layout_backend,
            "--concurrency",
            str(max(1, int(args.concurrency))),
            "--workers",
            str(max(1, int(args.workers))),
        ]
        gt_json = resolve_scenario_gt_json(args.dataset_root, scenario)
        if gt_json is not None:
            cmd.extend(["--gt-json", str(gt_json)])
        if args.api_key is not None:
            cmd.extend(["--api-key", args.api_key])
        if args.max_tokens is not None:
            cmd.extend(["--max-tokens", str(args.max_tokens)])
        if args.timeout_sec is not None:
            cmd.extend(["--timeout-sec", str(args.timeout_sec)])
        if getattr(args, "max_page_wall_sec", None) is not None:
            cmd.extend(["--max-page-wall-sec", str(args.max_page_wall_sec)])
        if args.uzhi_layout_v1_onnx:
            cmd.extend(["--uzhi-layout-v1-onnx", args.uzhi_layout_v1_onnx])
        if args.uzhi_layout_v1_url:
            cmd.extend(["--uzhi-layout-v1-url", args.uzhi_layout_v1_url])
        if args.ppdoclayout_v4_onnx:
            cmd.extend(["--ppdoclayout-v4-onnx", args.ppdoclayout_v4_onnx])
        if args.ppdoclayout_v4_url:
            cmd.extend(["--ppdoclayout-v4-url", args.ppdoclayout_v4_url])
        if stage0_off:
            cmd.append("--disable-stage0-preproc")
        else:
            if args.uvdoc_onnx and not args.disable_uvdoc_dewarp:
                cmd.extend(["--enable-uvdoc-dewarp", "--uvdoc-onnx", args.uvdoc_onnx])
            if bool(getattr(args, "disable_uzhi_physrect", False)):
                cmd.append("--disable-uzhi-physrect")
            else:
                cmd.extend(["--uzhi-physrect-profile", physrect_profile])
        if bool(getattr(args, "disable_optical_deskew", False)):
            cmd.append("--disable-optical-deskew")
        if bool(getattr(args, "disable_flat_field", False)):
            cmd.append("--disable-flat-field")
        if args.no_prose_rejoin_v2:
            cmd.append("--no-prose-rejoin-v2")
        if not export_canon_on:
            cmd.append("--disable-export-canon")
        if getattr(args, "enable_p5_2mp_formula_upscale", False):
            cmd.append("--enable-p5-2mp-formula-upscale")
        if getattr(args, "enable_p3_nyquist_38mp_table", False):
            cmd.append("--enable-p3-nyquist-38mp-table")
        if args.overwrite:
            cmd.append("--overwrite")
        if getattr(args, "keep_bbox_imgs", False):
            cmd.append("--keep-bbox-imgs")
        if getattr(args, "allow_degraded_env", False):
            cmd.append("--allow-degraded-env")

        print(f"[Real5 Eval] Running scenario={scenario} images={img_dir}", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 2:
            return 2
        sum_file = sc_out / "eval_summary.json"
        if sum_file.is_file():
            per_scenario[scenario] = json.loads(sum_file.read_text(encoding="utf-8"))
        else:
            per_scenario[scenario] = {"returncode": proc.returncode}
        if proc.returncode != 0:
            any_error = True

    overall = {
        "benchmark": "Real5-OmniDocBench",
        "model_name": args.vllm_model,
        "pipeline_mode": args.pipeline_mode,
        "layout_backend": args.layout_backend,
        "workers": max(1, int(args.workers)),
        "concurrency": max(1, int(args.concurrency)),
        "uvdoc_enabled": uvdoc_on,
        "uzhi_physrect": physrect_on,
        "uzhi_physrect_profile": physrect_profile,
        "optical_deskew": deskew_on,
        "flat_field_shadow_restore": flat_field_on,
        "stage0_preproc": bool(uvdoc_on or physrect_on or deskew_on or flat_field_on),
        "export_canonicalization": export_canon_on,
        "p5_2mp_formula_upscale": bool(getattr(args, "enable_p5_2mp_formula_upscale", False)),
        "p3_nyquist_38mp_table": bool(getattr(args, "enable_p3_nyquist_38mp_table", False)),
        "scenarios": per_scenario,
        "total_elapsed_sec": round(time.monotonic() - t0, 2),
    }
    (args.output / "real5_eval_summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    return 1 if any_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
