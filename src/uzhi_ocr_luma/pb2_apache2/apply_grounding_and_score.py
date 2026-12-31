#!/usr/bin/env python3
"""Apply Apache-2.0 ISO-32000 grounding (`pure_vision`, `open_weight_layout_only`,
`open_weight_grounding`, or `document_parser_full`) to cached `raw_pages.jsonl` in
parallel CPU processes and emit canonical ParseBench-2 JSONLs.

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
from .single_weight_client import CleanPageParseResult, build_parsebench2_multipage_record


def _worker(
    task: tuple[str, str, str, str, list[dict[str, Any]], str],
) -> tuple[str, dict[str, Any], dict[str, int]]:
    sub, stem, pdf_path_s, pipeline_name, pages_in, mode = task
    pdf_p = Path(pdf_path_s)
    grounded_pages: list[CleanPageParseResult] = []
    st_acc: Counter[str] = Counter()
    for pr in pages_in:
        p_idx = int(pr.get("page_index", 0))
        derot_cw = int(pr.get("auto_derotate_cw", 0))
        regs, md, stats = apply_apache2_grounding(
            pr["regions"],
            pdf_p,
            page_index=p_idx,
            mode=mode,
            auto_derotate_cw=derot_cw,
        )
        grounded_pages.append(
            CleanPageParseResult(
                regions=regs,
                markdown=md,
                page_width_px=int(pr["page_width_px"]),
                page_height_px=int(pr["page_height_px"]),
                latency_ms=float(pr.get("latency_ms", 0.0)),
                auto_derotate_cw=derot_cw,
            )
        )
        st_acc.update(
            {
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
        )
    rec = build_parsebench2_multipage_record(
        example_id=stem, pipeline_name=pipeline_name, page_results=grounded_pages
    )
    return sub, rec, dict(st_acc)


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply Apache-2.0 grounding to cached raw_pages.jsonl")
    ap.add_argument("--raw-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--mode",
        choices=("pure_vision", "open_weight_layout_only", "open_weight_grounding", "document_parser_full"),
        required=True,
    )
    ap.add_argument("--pipeline-name", type=str, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks: list[tuple[str, str, str, str, list[dict[str, Any]], str]] = []
    with args.raw_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            pages_raw = r.get("pages_raw")
            if isinstance(pages_raw, list) and len(pages_raw) >= 1:
                pages_in = pages_raw
            else:
                pages_in = [
                    {
                        "page_index": 0,
                        "regions": r["regions"],
                        "page_width_px": int(r["page_width_px"]),
                        "page_height_px": int(r["page_height_px"]),
                        "latency_ms": float(r.get("latency_ms", 0.0)),
                        "auto_derotate_cw": int(r.get("auto_derotate_cw", 0)),
                    }
                ]
            tasks.append(
                (
                    r["subset"],
                    r["stem"],
                    r["pdf_path"],
                    args.pipeline_name,
                    pages_in,
                    args.mode,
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
