#!/usr/bin/env python3
"""Reproducible Upstage DP-Bench (200 PDFs) evaluation script for Uzhi-OCR Luma 3.1 via vLLM.

Routes every PDF page through ``UzhiOCRLumaClient``'s unified 1.5-Stage Zero-LoRA entrypoint
and exports both per-page Markdown files and a DP-Bench ``evaluate.py``-compatible JSON file
(``predictions_dpbench.json``). Optionally runs the official ``upstage/dp-bench`` ``evaluate.py``
scorer directly when ``--evaluate-py`` and ``--ref-json`` are provided.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from uzhi_ocr_luma.client import UzhiOCRLumaClient  # noqa: E402
from uzhi_ocr_luma.config import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DEFAULT_VLLM_URL,
    PDFIUM_RENDER_LOCK,
    UzhiOCRLumaConfig,
    _env_str,
    resolve_eval_timeout_and_wall_sec,
)

TABLE_OR_IMG_RE = re.compile(r"(<table\b[^>]*>[\s\S]*?</table>|<img\b[^>]*/>)", re.IGNORECASE)
BBOX_IMG_RE = re.compile(r"bbox_(\d+)_(\d+)_(\d+)_(\d+)")


def _zero_coords() -> list[dict[str, float]]:
    return [{"x": 0.0, "y": 0.0}, {"x": 0.0, "y": 0.0}, {"x": 0.0, "y": 0.0}, {"x": 0.0, "y": 0.0}]


def _img_tag_to_coords(tag: str, w_200: float, h_200: float) -> list[dict[str, float]]:
    m = BBOX_IMG_RE.search(tag)
    if not m:
        return _zero_coords()
    left, top, right, bottom = (int(m.group(i)) for i in range(1, 5))
    x0 = round(left * w_200 / 1000.0, 4)
    y0 = round(top * h_200 / 1000.0, 4)
    x1 = round(right * w_200 / 1000.0, 4)
    y1 = round(bottom * h_200 / 1000.0, 4)
    return [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}]


def strip_markdown_to_plain_text(md_chunk: str) -> str:
    """Serialize Markdown text chunks into plain text for the DP-Bench ``content.text`` schema."""
    lines_out: list[str] = []
    for raw_ln in md_chunk.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        ln = re.sub(r"^#{1,6}\s+", "", ln)
        ln = re.sub(r"^>\s*", "", ln)
        ln = re.sub(r"^\$\$(.*)\$\$$", r"\1", ln)
        ln = ln.replace("$$", "")
        ln = re.sub(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)(?<!\\)\$", r"\1", ln)
        ln = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", ln)
        ln = re.sub(r"\*\*([^*]+)\*\*", r"\1", ln)
        ln = re.sub(r"__([^_]+)__", r"\1", ln)
        ln = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", ln)
        ln = re.sub(r"`([^`]+)`", r"\1", ln)
        ln = ln.strip()
        if ln:
            lines_out.append(ln)
    return "\n".join(lines_out)


def markdown_to_dpbench_elements(
    md_text: str,
    w_200: float,
    h_200: float,
    *,
    strip_md_syntax: bool = True,
) -> list[dict[str, Any]]:
    """Convert page Markdown into official ``upstage/dp-bench`` ``elements`` list schema.

    Preserves verbatim ``<table>...</table>`` blocks as ``Table`` elements and ``<img .../>`` tags
    as ``Figure`` elements while keeping all surrounding text in model reading order.
    """
    elements: list[dict[str, Any]] = []
    elem_id = 0
    pos = 0
    for m in TABLE_OR_IMG_RE.finditer(md_text):
        before = md_text[pos : m.start()].strip()
        if before:
            txt = strip_markdown_to_plain_text(before) if strip_md_syntax else before
            if txt.strip():
                elements.append(
                    {
                        "coordinates": _zero_coords(),
                        "category": "Paragraph",
                        "id": elem_id,
                        "page": 1,
                        "content": {"text": txt, "html": "", "markdown": before},
                    }
                )
                elem_id += 1

        token = m.group(1)
        if token.lower().startswith("<table"):
            elements.append(
                {
                    "coordinates": _zero_coords(),
                    "category": "Table",
                    "id": elem_id,
                    "page": 1,
                    "content": {"text": "", "html": token, "markdown": token},
                }
            )
            elem_id += 1
        else:
            elements.append(
                {
                    "coordinates": _img_tag_to_coords(token, w_200, h_200),
                    "category": "Figure",
                    "id": elem_id,
                    "page": 1,
                    "content": {"text": "", "html": "", "markdown": ""},
                }
            )
            elem_id += 1
        pos = m.end()

    tail = md_text[pos:].strip()
    if tail:
        txt = strip_markdown_to_plain_text(tail) if strip_md_syntax else tail
        if txt.strip():
            elements.append(
                {
                    "coordinates": _zero_coords(),
                    "category": "Paragraph",
                    "id": elem_id,
                    "page": 1,
                    "content": {"text": txt, "html": "", "markdown": tail},
                }
            )
    return elements


def _render_first_page_with_200dpi_size(pdf_path: Path, dpi: int) -> tuple[Any, tuple[float, float]]:
    with PDFIUM_RENDER_LOCK:
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page = doc[0]
            try:
                w_pt, h_pt = page.get_size()
                size_200 = (round(float(w_pt) * 200.0 / 72.0, 2), round(float(h_pt) * 200.0 / 72.0, 2))
                bitmap = page.render(scale=float(dpi) / 72.0)
                try:
                    pil_im = bitmap.to_pil().convert("RGB").copy()
                finally:
                    bitmap.close()
                return pil_im, size_200
            finally:
                page.close()
        finally:
            doc.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-url", default=_env_str("VLLM_URL", DEFAULT_VLLM_URL), type=str)
    parser.add_argument("--vllm-model", default=_env_str("MODEL_NAME", DEFAULT_MODEL_NAME), type=str)
    parser.add_argument("--api-key", default=None, type=str)
    parser.add_argument("--pdfs", required=True, type=Path, help="Directory of DP-Bench PDF files")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--ref-json", type=Path, default=None, help="Optional DP-Bench reference.json for PDF key order")
    parser.add_argument("--evaluate-py", type=Path, default=None, help="Optional path to official upstage/dp-bench evaluate.py")
    parser.add_argument("--dpi", type=int, default=200, help="PDF rasterization DPI (default: 200)")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent page workers (default: 8)")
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
    parser.add_argument("--disable-layout-sidecar", action="store_true")
    parser.add_argument("--enable-prose-rejoin-v2", action="store_true", help="Enable ProseRejoin v2 (off by default on DP-Bench)")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing non-empty .md files")
    parser.add_argument(
        "--allow-degraded-env",
        action="store_true",
        help="Explicitly allow running adaptive_1p5 without required runtime dependencies (pdflatex, sidecar, onnxruntime, cv2)",
    )
    return parser


def resolve_dpbench_config(args: argparse.Namespace) -> UzhiOCRLumaConfig:
    mode = "pure_1pass" if args.pipeline_mode == "1pass" else args.pipeline_mode
    cfg = UzhiOCRLumaConfig(
        vllm_url=args.vllm_url,
        model_name=args.vllm_model,
        concurrency=max(1, int(args.concurrency)),
        pipeline_mode=mode,
        layout_backend=args.layout_backend,
        enable_layout_sidecar=not bool(args.disable_layout_sidecar),
        enable_uvdoc_dewarp=False,
        enable_prose_rejoin_v2=bool(args.enable_prose_rejoin_v2),
        strict_runtime_deps=not bool(getattr(args, "allow_degraded_env", False)),
    )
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
    return cfg


async def _run_dpbench(args: argparse.Namespace) -> int:
    cfg = resolve_dpbench_config(args)
    if args.ref_json is not None:
        pdf_keys = sorted(json.loads(args.ref_json.read_text(encoding="utf-8")).keys())
    else:
        pdf_keys = sorted(p.name for p in args.pdfs.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")

    missing = [k for k in pdf_keys if not (args.pdfs / k).is_file()]
    if missing:
        print(f"[DP-Bench ERROR] Missing {len(missing)}/{len(pdf_keys)} PDF(s): {', '.join(missing[:5])}", file=sys.stderr)
        return 2

    md_dir = args.output / "predictions_md"
    md_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.output / "page_sizes_200dpi.json"
    size_map: dict[str, list[float]] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    t0 = time.monotonic()
    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    errors: dict[str, str] = {}
    written = 0
    skipped = 0

    with UzhiOCRLumaClient(cfg) as client:
        readiness = client.runtime_readiness()
        print(
            f"[DP-Bench Eval] mode={cfg.pipeline_mode} {readiness['status_line']} "
            f"vllm={cfg.vllm_url} model={cfg.model_name} total={len(pdf_keys)}",
            flush=True,
        )
        if (
            cfg.pipeline_mode == "adaptive_1p5"
            and readiness["missing_required"]
            and not bool(getattr(args, "allow_degraded_env", False))
        ):
            missing_str = ", ".join(readiness["missing_required"])
            print(
                f"[DP-Bench Eval ERROR] Missing required 1.5-Stage runtime dependency/dependencies: {missing_str}",
                file=sys.stderr,
                flush=True,
            )
            for warn_msg in readiness["warnings"]:
                print(f"  - {warn_msg}", file=sys.stderr, flush=True)
            print(
                "[DP-Bench Eval ERROR] Aborting before inference so degraded/wrong benchmark scores "
                "are NOT silently produced. Fix the missing dependency above, or pass --allow-degraded-env.",
                file=sys.stderr,
                flush=True,
            )
            return 2
        for warn_msg in readiness["warnings"]:
            print(f"[WARN] {warn_msg}", file=sys.stderr, flush=True)

        async def _one(pdf_key: str) -> None:
            nonlocal written, skipped
            out_md = md_dir / f"{Path(pdf_key).stem}.md"
            pdf_path = args.pdfs / pdf_key
            if (not args.overwrite) and out_md.is_file() and out_md.stat().st_size > 0 and pdf_key in size_map:
                skipped += 1
                return
            async with sem:
                try:
                    img, sz200 = await asyncio.to_thread(_render_first_page_with_200dpi_size, pdf_path, int(args.dpi))
                    size_map[pdf_key] = [sz200[0], sz200[1]]
                    try:
                        res = await client.parse_images_async([img], pipeline_mode=cfg.pipeline_mode)
                    finally:
                        img.close()
                    tmp = out_md.with_suffix(".tmp")
                    tmp.write_text(res["md_content"], encoding="utf-8")
                    tmp.replace(out_md)
                    written += 1
                except Exception as exc:  # noqa: BLE001
                    errors[pdf_key] = f"{type(exc).__name__}: {exc}"
                    print(f"[DP-Bench ERR] {pdf_key}: {exc}", flush=True)

        await asyncio.gather(*(_one(k) for k in pdf_keys))

    meta_path.write_text(json.dumps(size_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    preds_json: dict[str, Any] = {}
    for pdf_key in pdf_keys:
        out_md = md_dir / f"{Path(pdf_key).stem}.md"
        if not out_md.is_file() or pdf_key in errors:
            preds_json[pdf_key] = {"error": errors.get(pdf_key, "missing_prediction")}
            continue
        w200, h200 = size_map.get(pdf_key, [1654.0, 2339.0])
        md_text = out_md.read_text(encoding="utf-8")
        preds_json[pdf_key] = {
            "elements": markdown_to_dpbench_elements(md_text, float(w200), float(h200), strip_md_syntax=True)
        }

    pred_json_path = args.output / "predictions_dpbench.json"
    pred_json_path.write_text(json.dumps(preds_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "benchmark": "upstage/dp-bench",
        "model_name": cfg.model_name,
        "pipeline_mode": cfg.pipeline_mode,
        "layout_backend": cfg.layout_backend,
        "timeout_sec": float(cfg.timeout_sec),
        "max_page_wall_sec": float(cfg.max_page_wall_sec),
        "prose_rejoin_v2": cfg.effective_prose_rejoin_v2(),
        "total_pdfs": len(pdf_keys),
        "written": written,
        "skipped": skipped,
        "errors": errors,
        "predictions_json": str(pred_json_path),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    if args.evaluate_py is not None and args.ref_json is not None and not errors:
        cmd = [
            sys.executable,
            str(args.evaluate_py),
            "--ref-path",
            str(args.ref_json),
            "--pred-path",
            str(pred_json_path),
            "--mode",
            "all",
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        summary["official_eval_rc"] = proc.returncode
        summary["official_eval_stdout"] = proc.stdout.strip()
        if proc.stderr.strip():
            summary["official_eval_stderr"] = proc.stderr.strip()

    (args.output / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_run_dpbench(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
