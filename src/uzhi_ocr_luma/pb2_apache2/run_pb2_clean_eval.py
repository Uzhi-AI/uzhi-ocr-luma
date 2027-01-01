#!/usr/bin/env python3
"""Clean, cold-start ParseBench-2 runner for `clean_apache2_parser` (100% Apache-2.0).

Strictly passes ONLY `(pdf_path, page_index=0)` into the parser — never passes subset names,
dataset names, or ground truth. Supports concurrent execution, atomic JSONL resume, and
emits both raw single-weight outputs (`raw_pages.jsonl`) and ParseBench-2 canonical JSONL files.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .pdf_page_ir import get_pdf_page_count
from .single_weight_client import (
    DEFAULT_CHART_CROP_DPI,
    DEFAULT_CROP_DPI,
    DEFAULT_FULL_PAGE_DPI,
    DEFAULT_FULL_PAGE_MAX_SIDE,
    CleanPageParseResult,
    SingleWeightVllmParser,
    build_parsebench2_multipage_record,
)

_DOC_EXTS = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"})


def discover_dataset_pdfs(
    dataset_dir: Path,
    max_per_subset: int = 0,
    dir_filter: set[str] | None = None,
) -> list[tuple[str, str, Path]]:
    """Discover `(subset_dir_name, stem, doc_path)` across PDFs and raster images deterministically.

    Note: `subset_dir_name` is used ONLY to place output records into the directory structure
    expected by `parse-bench evaluation run`; it is NEVER passed to the parser!
    """
    items: list[tuple[str, str, Path]] = []
    for sub_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if dir_filter and sub_dir.name not in dir_filter:
            continue
        docs = sorted(p for p in sub_dir.iterdir() if p.is_file() and p.suffix.lower() in _DOC_EXTS)
        if max_per_subset > 0:
            docs = docs[:max_per_subset]
        for doc in docs:
            items.append((sub_dir.name, doc.stem, doc))
    # Round-robin interleave across directories so workers never burst 20 dense tables simultaneously
    by_sub: dict[str, list[tuple[str, str, Path]]] = {}
    for it in items:
        by_sub.setdefault(it[0], []).append(it)
    interleaved: list[tuple[str, str, Path]] = []
    sub_lists = [by_sub[k] for k in sorted(by_sub)]
    idx = 0
    while True:
        added = False
        for lst in sub_lists:
            if idx < len(lst):
                interleaved.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean cold-start ParseBench-2 single-weight runner")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--endpoint-url", type=str, default="http://127.0.0.1:19555/v1")
    ap.add_argument("--model-name", type=str, default="uzhi-ocr-luma-clean")
    ap.add_argument("--pipeline-name", type=str, default="uzhi_ocr_luma_clean_ow")
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--max-per-subset", type=int, default=0, help="0 = full dataset (4,317)")
    ap.add_argument("--full-page-dpi", type=float, default=DEFAULT_FULL_PAGE_DPI)
    ap.add_argument("--full-page-max-side", type=int, default=DEFAULT_FULL_PAGE_MAX_SIDE)
    ap.add_argument("--crop-dpi", type=float, default=DEFAULT_CROP_DPI)
    ap.add_argument("--chart-crop-dpi", type=float, default=DEFAULT_CHART_CROP_DPI)
    ap.add_argument("--max-pages", type=int, default=20, help="Max pages per PDF document")
    ap.add_argument("--dir-filter", type=str, default="", help="Optional comma-separated top-level directory filter")
    ap.add_argument("--timeout-sec", type=float, default=480.0)
    ap.add_argument(
        "--enable-dualmode-pdf-grounding",
        dest="enable_dualmode_pdf_grounding",
        action="store_true",
        default=True,
        help="Enable ISO-32000 PDF-grounded chart & table prompts (default ON; auto-disabled under --pure-vision-only)",
    )
    ap.add_argument(
        "--no-dualmode-pdf-grounding",
        dest="enable_dualmode_pdf_grounding",
        action="store_false",
        help="Disable ISO-32000 PDF-grounded chart & table prompts",
    )
    ap.add_argument(
        "--multiview-raster-charts",
        dest="multiview_raster_charts",
        action="store_true",
        default=True,
        help="Enable pure-vision multi-view raster chart consensus for Track 1 (default ON)",
    )
    ap.add_argument(
        "--no-multiview-raster-charts",
        dest="multiview_raster_charts",
        action="store_false",
        help="Disable pure-vision multi-view raster chart consensus",
    )
    ap.add_argument(
        "--enable-stage3-cascades",
        dest="enable_stage3_cascades",
        action="store_true",
        default=False,
        help="Enable unified Stage 3 pure-physics cascades for Charts, Tables, and Text/Formatting (opt-in; default OFF)",
    )
    ap.add_argument(
        "--no-stage3-cascades",
        dest="enable_stage3_cascades",
        action="store_false",
        help="Disable all Stage 3 pure-physics cascades",
    )
    ap.add_argument("--no-stage3-charts", action="store_true")
    ap.add_argument("--no-stage3-tables", action="store_true")
    ap.add_argument("--no-stage3-text-fmt", action="store_true")
    ap.add_argument(
        "--enable-pure-vision-chart-consensus",
        action="store_true",
        help="Run pure-vision 4-view chart crops (no PDF ruler) for pure-vision consensus denoising",
    )
    ap.add_argument(
        "--enable-pure-vision-self-ruler",
        action="store_true",
        help="Run 100% pure-vision Self-Ruler TTC (VLM reads left-strip Y-ticks -> PIL ruler -> VLM re-read)",
    )
    ap.add_argument(
        "--enable-pure-vision-deco-zoom",
        action="store_true",
        help="Run pure-vision 400-DPI zoomed re-read on text regions containing interior thin horizontal strokes",
    )
    ap.add_argument(
        "--pure-vision-only",
        action="store_true",
        help="Track 1 pure-vision mode: disable all PDF text/vector IR inspection beyond raster image rendering",
    )
    ap.add_argument("--no-chart-refine", action="store_true")
    ap.add_argument("--no-table-refine", action="store_true")
    ap.add_argument("--shard-index", "--shard-idx", dest="shard_index", type=int, default=0, help="0-indexed deterministic shard id")
    ap.add_argument("--only-keys-file", type=Path, default=None, help="Optional newline-delimited subset/stem keys filter")
    ap.add_argument("--num-shards", type=int, default=1, help="Total deterministic shards (>= 1)")
    args = ap.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_path = out_dir / "raw_pages.jsonl"

    # Load already-completed records for atomic resume
    done_keys: set[str] = set()
    if raw_cache_path.is_file():
        with raw_cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k = rec.get("key")
                    if k:
                        done_keys.add(str(k))
                except Exception:
                    continue

    dir_filter = {s.strip() for s in args.dir_filter.split(",") if s.strip()} if args.dir_filter else None
    all_items = discover_dataset_pdfs(args.dataset_dir, max_per_subset=args.max_per_subset, dir_filter=dir_filter)
    if args.only_keys_file is not None and args.only_keys_file.is_file():
        want_keys = {ln.strip() for ln in args.only_keys_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
        all_items = [(sub, stem, pdf) for sub, stem, pdf in all_items if f"{sub}/{stem}" in want_keys]
    if args.num_shards > 1:
        if not (0 <= args.shard_index < args.num_shards):
            raise ValueError(f"Invalid shard {args.shard_index}/{args.num_shards}")
        all_items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_index]
    pending = [(sub, stem, pdf) for sub, stem, pdf in all_items if f"{sub}/{stem}" not in done_keys]
    print(
        f"[clean_runner] total={len(all_items)} already_done={len(done_keys)} pending={len(pending)} "
        f"concurrency={args.concurrency} endpoint={args.endpoint_url}",
        flush=True,
    )

    parser = SingleWeightVllmParser(
        endpoint_url=args.endpoint_url,
        model_name=args.model_name,
        full_page_dpi=args.full_page_dpi,
        full_page_max_side=args.full_page_max_side,
        crop_dpi=args.crop_dpi,
        chart_crop_dpi=args.chart_crop_dpi,
        timeout_sec=args.timeout_sec,
        enable_chart_crop_refine=not args.no_chart_refine,
        enable_dense_table_crop_refine=not args.no_table_refine,
        enable_dualmode_pdf_grounding=bool(args.enable_dualmode_pdf_grounding and not args.pure_vision_only),
        multiview_raster_charts=args.multiview_raster_charts,
        enable_pdf_ir_inspection=not args.pure_vision_only,
        enable_selective_vecview_charts=not args.pure_vision_only,
        enable_pure_vision_chart_consensus=args.enable_pure_vision_chart_consensus,
        enable_pure_vision_self_ruler=args.enable_pure_vision_self_ruler,
        enable_pure_vision_deco_zoom=args.enable_pure_vision_deco_zoom,
        enable_stage3_physics_cascades=args.enable_stage3_cascades,
        enable_stage3_charts=not args.no_stage3_charts,
        enable_stage3_tables=not args.no_stage3_tables,
        enable_stage3_text_fmt=not args.no_stage3_text_fmt,
    )

    lock = threading.Lock()
    t0 = time.perf_counter()
    completed = 0
    errors = 0

    def work(item: tuple[str, str, Path]) -> tuple[str, str, Path, list[CleanPageParseResult] | None, str | None]:
        sub, stem, pdf_path = item
        try:
            # STRICT ISOLATION: parser ONLY receives `(pdf_path, page_index)`!
            n_pages = min(max(1, int(args.max_pages)), get_pdf_page_count(pdf_path))
            page_results = [parser.parse_pdf_page(pdf_path, page_index=p_idx) for p_idx in range(n_pages)]
            return sub, stem, pdf_path, page_results, None
        except Exception as exc:
            return sub, stem, pdf_path, None, f"{type(exc).__name__}: {exc}"

    if pending:
        with raw_cache_path.open("a", encoding="utf-8") as cache_fp:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                futs = [ex.submit(work, it) for it in pending]
                for fut in as_completed(futs):
                    sub, stem, pdf_path, page_results, err = fut.result()
                    key = f"{sub}/{stem}"
                    with lock:
                        completed += 1
                        if not page_results:
                            errors += 1
                            print(f"[ERROR] {key}: {err}", file=sys.stderr, flush=True)
                        else:
                            res0 = page_results[0]
                            full_md = "\n\n".join(pr.markdown.strip() for pr in page_results if pr.markdown.strip()).strip()
                            rec = {
                                "key": key,
                                "subset": sub,
                                "stem": stem,
                                "pdf_path": str(pdf_path),
                                "page_width_px": res0.page_width_px,
                                "page_height_px": res0.page_height_px,
                                "latency_ms": round(sum(pr.latency_ms for pr in page_results), 2),
                                "auto_derotate_cw": int(res0.auto_derotate_cw),
                                "used_split_rescue": any(pr.used_split_rescue for pr in page_results),
                                "used_markdown_fallback": any(pr.used_markdown_fallback for pr in page_results),
                                "refined_charts": sum(pr.refined_charts for pr in page_results),
                                "refined_tables": sum(pr.refined_tables for pr in page_results),
                                "diagnostics": {
                                    k: sum(int((pr.diagnostics or {}).get(k, 0)) for pr in page_results)
                                    for k in {kk for pr in page_results for kk in (pr.diagnostics or {})}
                                },
                                "regions": res0.regions,
                                "markdown": full_md,
                                "pages_raw": [
                                    {
                                        "page_index": p_idx,
                                        "regions": pr.regions,
                                        "markdown": pr.markdown,
                                        "page_width_px": pr.page_width_px,
                                        "page_height_px": pr.page_height_px,
                                        "latency_ms": round(pr.latency_ms, 2),
                                        "auto_derotate_cw": int(pr.auto_derotate_cw),
                                    }
                                    for p_idx, pr in enumerate(page_results)
                                ],
                            }
                            cache_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cache_fp.flush()
                        if completed % 100 == 0 or completed == len(pending):
                            dt = max(0.001, time.perf_counter() - t0)
                            rate = completed / dt
                            eta_s = (len(pending) - completed) / max(0.01, rate)
                            print(
                                f"[progress] {completed}/{len(pending)} ({rate:.2f} doc/s, ETA {eta_s/60:.1f}m, err={errors})",
                                flush=True,
                            )

    # Emit canonical per-subset JSONL files for `parse-bench evaluation run --next`
    results_dir = out_dir / "pb2_pure_vision" / args.pipeline_name
    results_dir.mkdir(parents=True, exist_ok=True)
    by_subset: dict[str, list[dict[str, Any]]] = {}
    with raw_cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sub = r["subset"]
            pages_raw = r.get("pages_raw")
            if isinstance(pages_raw, list) and len(pages_raw) >= 1:
                pr_objs = [
                    CleanPageParseResult(
                        regions=pr["regions"],
                        markdown=pr.get("markdown") or "",
                        page_width_px=int(pr["page_width_px"]),
                        page_height_px=int(pr["page_height_px"]),
                        latency_ms=float(pr.get("latency_ms", 0.0)),
                        auto_derotate_cw=int(pr.get("auto_derotate_cw", 0)),
                    )
                    for pr in pages_raw
                ]
            else:
                pr_objs = [
                    CleanPageParseResult(
                        regions=r["regions"],
                        markdown=r["markdown"],
                        page_width_px=r["page_width_px"],
                        page_height_px=r["page_height_px"],
                        latency_ms=r["latency_ms"],
                        used_split_rescue=r.get("used_split_rescue", False),
                        used_markdown_fallback=r.get("used_markdown_fallback", False),
                        refined_charts=r.get("refined_charts", 0),
                        refined_tables=r.get("refined_tables", 0),
                        auto_derotate_cw=int(r.get("auto_derotate_cw", 0)),
                    )
                ]
            by_subset.setdefault(sub, []).append(
                build_parsebench2_multipage_record(
                    example_id=r["stem"],
                    pipeline_name=args.pipeline_name,
                    page_results=pr_objs,
                )
            )

    for sub, recs in sorted(by_subset.items()):
        recs.sort(key=lambda x: x["request"]["example_id"])
        sub_file = results_dir / f"{sub}.jsonl"
        with sub_file.open("w", encoding="utf-8") as wf:
            for rec in recs:
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    diag_totals: dict[str, int] = {}
    total_docs_emitted = sum(len(v) for v in by_subset.values())
    with raw_cache_path.open("r", encoding="utf-8") as df:
        for line in df:
            if not line.strip():
                continue
            dd = json.loads(line).get("diagnostics") or {}
            for dk, dv in dd.items():
                if isinstance(dv, (int, float)) and dv:
                    diag_totals[dk] = diag_totals.get(dk, 0) + int(dv)
    wall_s = max(0.001, time.perf_counter() - t0)
    print(
        f"[clean_runner] DONE: emitted {total_docs_emitted} docs across "
        f"{len(by_subset)} subsets -> {results_dir} (errors={errors}, "
        f"wall={wall_s:.1f}s, rate={completed / wall_s * 60.0:.1f} docs/min, "
        f"stage3_diag={dict(sorted(diag_totals.items()))})",
        flush=True,
    )
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
