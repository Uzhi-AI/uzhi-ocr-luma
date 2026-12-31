# Uzhi Clean Apache-2.0 Document Parser & Open-Weight ParseBench-2 Engine

100% Apache-2.0 / BSD / MIT (`pypdfium2`, `Pillow`, `numpy`), cold-start reproducible end-to-end ParseBench-2 implementation.

## Hard Compliance Invariants (Enforced by `compliance_gate.py`)

1. **Zero GPL/AGPL Dependencies**: Uses `pypdfium2` (Apache-2.0 / BSD-3-Clause) exclusively for rendering, embedded text/font metrics, vector path extraction, and ISO-32000 AcroForm widgets. Zero `fitz` / PyMuPDF imports anywhere.
2. **Zero Subset Routing**: Every document is parsed identically via `(source_path, page_index=0)` with zero knowledge of ParseBench subset names or filenames.
3. **Zero Sample Hardcoding**: All physical grounding modules operate purely on universal ISO-32000 PDF geometry (font sizes, horizontal vector rules, AcroForm widgets, stroked squares, bordered/borderless cell clusters, and uniformly spaced numeric chart axes).
4. **Single Open-Weight Reproducibility**: One standalone BF16 `model.safetensors` served via `vllm` (`--dtype bfloat16`), zero LoRA adapters, zero external layout detector server.

## Explicit Evaluation Modes & Track Boundaries

| Mode | Intended ParseBench-2 Track | What Runs |
| --- | --- | --- |
| `pure_vision` | `Open Weight` (Vision-Only, zero PDF peek) | Single 0.85B vLLM pass + content-driven high-res chart/table crop with the exact same single weight; `enable_pdf_ir_inspection=False` guarantees zero PDF inspection beyond `pypdfium2` raster rendering. |
| `open_weight_grounding` | Hybrid Open-Weight + PDFium Layout/Style (explicit disclosure) | Adds Apache-2.0 `pypdfium2` physical ink bbox snapping + digital-PDF vector strikeout/underline/heading alignment (`enable_selective_vecview_charts=False`). |
| `document_parser_full` | `Document Parsers` | Adds universal ISO-32000 digital prose numeric verification, AcroForm & drawn-checkbox state reconciliation, vector table sign/cell/colspan verification, borderless prose-table unboxing, and selective multi-view / unlabeled-series vector chart calibration. |

## Verification Commands

```bash
python3 scripts/luma32_pb2/clean_apache2_parser/compliance_gate.py
PYTHONPATH=. pytest tests/test_clean_apache2_parser.py -v
```
