#!/usr/bin/env python3
"""Apply Apache-2.0 ISO-32000 grounding (`open_weight_grounding` or `document_parser_full`)
to cached `raw_pages.jsonl` in parallel CPU processes and emit canonical ParseBench-2 JSONLs.

Strict isolation: each worker receives ONLY `(pdf_path, regions, mode)` — NEVER subset names!
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .apache2_grounding import apply_apache2_grounding
from .single_weight_client import CleanPageParseResult, build_parsebench2_record


def _worker(task: tuple[str, str, str, str, list[dict[str, Any]], int, int, float, str, str]) -> tuple[str, dict[str, Any], dict[str, int]]:
    sub, stem, pdf_path_s, pipeline_name, regions, pw, ph, lat_ms, mode, _ = task
    regs, md, stats = apply_apache2_grounding(regions, Path(pdf_path_s), page_index=0, mode=mode)
    res_obj = CleanPageParseResult(
        regions=regs,
        markdown=md,
        page_width_px=pw,
        page_height_px=ph,
        latency_ms=lat_ms,
    )
    rec = build_parsebench2_record(example_id=stem, pipeline_name=pipeline_name, result=res_obj)
    st_dict = {
        "digital": int(stats.is_digital_pdf),
        "bboxes_snapped": stats.bboxes_snapped,
        "strikeouts": stats.strikeouts_applied,
        "underlines": stats.underlines_applied,
        "inline_styles": stats.inline_styles_applied,
        "headings": stats.headings_promoted,
        "prose_repaired": stats.prose_tokens_repaired,
        "checkboxes": stats.checkboxes_reconciled,
        "acroform_tx": stats.acroform_texts_repaired,
        "table_cells": stats.table_cells_verified,
        "chart_vals": stats.chart_values_calibrated,
    }
    return sub, rec, st_dict


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply Apache-2.0 grounding to cached raw_pages.jsonl")
    ap.add_argument("--raw-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("pure_vision", "open_weight_grounding", "document_parser_full"), required=True)
    ap.add_argument("--pipeline-name", type=str, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks: list[tuple[str, str, str, str, list[dict[str, Any]], int, int, float, str, str]] = []
    with args.raw_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tasks.append(
                (
                    r["subset"],
                    r["stem"],
                    r["pdf_path"],
                    args.pipeline_name,
                    r["regions"],
                    int(r["page_width_px"]),
                    int(r["page_height_px"]),
                    float(r["latency_ms"]),
                    args.mode,
                    "",
                )
            )

    by_subset: dict[str, list[dict[str, Any]]] = {}
    totals: Counter[str] = Counter()
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            sub, rec, st = fut.result()
            by_subset.setdefault(sub, []).append(rec)
            totals.update(st)
            done += 1
            if done % 500 == 0 or done == len(tasks):
                print(f"[grounding:{args.mode}] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s) stats={dict(totals)}", flush=True)

    out_pipe = args.output_dir / args.pipeline_name
    out_pipe.mkdir(parents=True, exist_ok=True)
    for sub, recs in sorted(by_subset.items()):
        recs.sort(key=lambda x: x["request"]["example_id"])
        with (out_pipe / f"{sub}.jsonl").open("w", encoding="utf-8") as wf:
            for rec in recs:
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "mode": args.mode,
        "pipeline_name": args.pipeline_name,
        "documents": done,
        "subsets": len(by_subset),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stats": dict(totals),
    }
    (args.output_dir / f"grounding_summary_{args.mode}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[grounding:{args.mode}] DONE -> {out_pipe}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
