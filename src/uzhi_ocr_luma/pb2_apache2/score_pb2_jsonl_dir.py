#!/usr/bin/env python3
"""Score a directory of canonical `<pipeline>/<subset>.jsonl` files with official ParseBench-2 `EvaluationCLI`.

100% Apache-2.0, zero PyMuPDF, zero subset routing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _install_llama_cloud_stub_if_missing() -> None:
    """Install minimal type stub only when optional `llama_cloud` SDK is absent in offline env."""
    try:
        import llama_cloud  # noqa: F401
        return
    except Exception:
        pass
    import types

    from pydantic import BaseModel

    def _make_stub_mod(full_name: str, *, is_pkg: bool = False) -> types.ModuleType:
        m = types.ModuleType(full_name)
        if is_pkg:
            m.__path__ = []  # type: ignore[attr-defined]

        def _ga(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return type(attr, (BaseModel,), {})

        m.__getattr__ = _ga  # type: ignore[method-assign]
        sys.modules[full_name] = m
        return m

    mod = _make_stub_mod("llama_cloud", is_pkg=True)
    tmod = _make_stub_mod("llama_cloud.types", is_pkg=True)
    pgr = _make_stub_mod("llama_cloud.types.parsing_get_response", is_pkg=False)
    mod.types = tmod  # type: ignore[attr-defined]
    tmod.parsing_get_response = pgr  # type: ignore[attr-defined]


def main() -> int:
    ap = argparse.ArgumentParser(description="Score canonical ParseBench-2 JSONL outputs with official EvaluationCLI")
    ap.add_argument("--jsonl-dir", type=Path, required=True, help="Directory containing <subset>.jsonl files")
    ap.add_argument("--gt-dir", type=Path, required=True, help="Pinned ParseBench-2 GT directory (e.g. 03aebcbb)")
    ap.add_argument("--work-dir", type=Path, required=True, help="Scoring staging and report output directory")
    ap.add_argument("--pipeline-name", type=str, required=True)
    args = ap.parse_args()

    _install_llama_cloud_stub_if_missing()
    from parse_bench.evaluation.cli import EvaluationCLI  # type: ignore[import-not-found]

    work = args.work_dir
    run_base = work / "parsebench-2"
    sources: dict[str, dict[str, str]] = {}

    for jsonl_path in sorted(args.jsonl_dir.glob("*.jsonl")):
        sub = jsonl_path.stem
        gt_sub = args.gt_dir / sub
        if not gt_sub.is_dir():
            continue
        out_res_dir = run_base / sub / args.pipeline_name
        dst_sub = out_res_dir / sub
        dst_sub.mkdir(parents=True, exist_ok=True)
        count = 0
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ex_id = rec["request"]["example_id"]
                stem = ex_id.split("/")[-1]
                # Ensure required InferenceRequest fields for official ParseBench-2 EvaluationCLI
                rec["request"]["example_id"] = f"{sub}/{stem}"
                rec["latency_in_ms"] = int(round(float(rec.get("latency_in_ms") or 0)))
                src_guess = gt_sub / f"{stem}.pdf"
                for ext in (".pdf", ".jpg", ".jpeg", ".png", ".webp"):
                    cand = gt_sub / f"{stem}{ext}"
                    if cand.is_file():
                        src_guess = cand
                        break
                rec["request"].setdefault("source_file_path", str(src_guess.resolve()))
                rec["request"].setdefault("product_type", "parse")
                if isinstance(rec.get("output"), dict):
                    rec["output"]["example_id"] = f"{sub}/{stem}"
                    for idx, pg in enumerate(rec["output"].get("pages") or []):
                        if isinstance(pg, dict) and "page_index" not in pg:
                            pg["page_index"] = idx
                out_file = dst_sub / f"{stem}.result.json"
                out_file.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                count += 1
        if count > 0:
            sources[sub] = {
                "output_dir": str(out_res_dir.resolve()),
                "test_cases_dir": str(gt_sub.resolve()),
            }

    score_dir = run_base / "_score" / args.pipeline_name
    score_dir.mkdir(parents=True, exist_ok=True)
    rc = EvaluationCLI().run(
        output_dir=run_base,
        report_dir=str(score_dir),
        force=True,
        next=sources,
        next_only=True,
    )
    score_file = score_dir / "_next_score.json"
    if score_file.is_file():
        data: dict[str, Any] = json.loads(score_file.read_text(encoding="utf-8"))
        ov = data.get("next_score")
        dims = data.get("dimensions", {})
        dim_pct = {
            k: round((v["score"] if isinstance(v, dict) else v) * 100.0, 2)
            for k, v in dims.items()
            if isinstance(v, (int, float)) or (isinstance(v, dict) and isinstance(v.get("score"), (int, float)))
        }
        ov_pct = round(ov * 100.0, 4) if isinstance(ov, (int, float)) else None
        print(f"=== SCORE [{args.pipeline_name}] overall={ov_pct}% dims={dim_pct} ===", flush=True)
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
