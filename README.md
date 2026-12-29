<div align="center">

# Uzhi-OCR-Luma-3.2 (v3.2.3)

**Developed by KingdomAI (优智科技) · Ultra-Compact 0.85B Apache-2.0 Single-Model `1.5-Stage` Document Parsing VLM**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/Release-3.2.3-brightgreen.svg)](./CHANGELOG.md)
[![GitHub](https://img.shields.io/badge/GitHub-Uzhi--AI%2Fuzhi--ocr--luma-black.svg)](https://github.com/Uzhi-AI/uzhi-ocr-luma)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Uzhi--OCR--Luma--3.2-yellow.svg)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.2)
[![HuggingFace 3.1](https://img.shields.io/badge/HuggingFace-Uzhi--OCR--Luma--3.1-lightgrey.svg)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)

English | [简体中文](./README_zh-CN.md)

</div>

---

> **Uzhi-OCR** is a family of open-source document parsing models developed by **KingdomAI**. Uzhi (优智) is pronounced "YOU-jee".

**Uzhi-OCR-Luma-3.2 (`v3.2.2`)** (`0.85B` BF16 single model, `1.7 GB`, zero LoRA) is an ultra-compact, Apache-2.0 licensed **`1.5-Stage` document parsing vision-language model** and lightweight serving SDK developed by **[KingdomAI (优智科技)](https://github.com/Uzhi-AI)**. Send any PDF, scan, financial filing, chart, or mobile camera photo via CLI (`uzhi-ocr-luma parse`) or HTTP API (`POST /parse`) to get clean Markdown, merged HTML tables, and LaTeX formulas — launched with one standard `vLLM` command on a single consumer GPU.

> **What's New in `Uzhi-OCR-Luma-3.2 (v3.2.2)`**: Updated `0.85B` BF16 weights (`ce63c710…`, zero benchmark leakage) + native pure-CPU zero-neural physical rectification (`physrect=ON(luma_rigid)`, strictly `uvdoc=OFF`) + lossless PNG IPC default + bounded loop guards & universal idempotent LaTeX/HTML canonicalization. On **Real5-OmniDocBench Full-6,775** (official `OmniDocBench v1.5` evaluator, `uvdoc=OFF`), `Uzhi-OCR-Luma-3.2` reaches **`95.25%`** overall (`+0.58 pp` over `PaddleOCR-VL-1.8 94.67%`, winning all 5 physical degradation scenarios) while reaching **`97.55%`** on **OmniDocBench v1.6 Full-1,651** (`Table TEDS 96.26%`, `Table Struct 98.29%`).

> Looking for a `1.2B` two-stage specialist for ultra-dense merged tables, chemical SMILES, and **cell-level pixel traceability**? See our sister release **[Uzhi-OCR-Prism-3.2](https://github.com/Uzhi-AI/uzhi-ocr-prism)** ([Hugging Face](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2)).

---

## Key Highlights

- **Innovative `1.5-Stage` Architecture (Low VLM Call Overhead + High Accuracy)**: Routine pages finish in a single full-page pass (`1.00×` VLM call vs `~22.6×` calls/page in strict two-stage pipelines — **`10–20×` fewer VLM calls**), while complex tables, rotated tables, or difficult formulas automatically trigger targeted visual verification and repair. Switch anytime to `--pipeline-mode pure_1pass` for maximum throughput.
- **Built for Real-World Degraded Documents**: Handles mobile camera photos (skew, perspective tilt, curvature, shadows), blurred or red-stamped financial scans, dense multi-column layouts, and long PDFs — automatically restoring natural reading order and clean paragraphs without affecting clean digital PDFs.
- **Traceable Structured Output**: Outputs clean Markdown, merged HTML tables, and LaTeX formulas with **block-level 4-corner coordinates and reading order** (via optional lightweight Apache-2.0 CPU layout sidecar `PP-DocLayoutV4` or `Uzhi-Layout-v1`).
- **Lightweight Single Model & Native `vLLM` Serving**: Just `0.85B` parameters (`1.7 GB` BF16) with zero heavy framework lock-in — runs natively with standard `vLLM` out of the box. Fully **Apache-2.0** licensed with zero GPL/AGPL dependencies.

---

## Benchmark Results (`Uzhi-OCR-Luma-3.2 v3.2.2` & `Luma-3.1`)

In our reproducible evaluations using unmodified official datasets and scripts across major public benchmarks:

- **Full-Spectrum Enterprise Document Parsing (`ParseBench-2`, full 4,317 documents / 13 subsets / 6 dimensions, official `llamaindex/ParseBench-2 @ 03aebcbb` GT)**: **`Uzhi-OCR-Luma-3.2 (v3.2.3)`** reaches **`94.27%`** overall on `parse-bench 2.4.0` (**`94.20%`** on live leaderboard `parse-bench 2.3.0 / d1bf266e`: `Text 91.16%`, `Formatting 94.60%`, `Tables 95.40%`, `Charts 96.58%`, `Visual Grounding 95.23%`, `Forms 92.67% / 92.24%`), outperforming live global #1 `LlamaParse (Agentic Plus) (92.49%)` by **`+1.71`–`+1.78 pp`** across all 6 dimensions and open-weight #1 `OCRia-1 (86.06%)` by **`+8.14`–`+8.21 pp`**.
- **Mobile Photos & Physical Degradations (`Real5-OmniDocBench`, full 6,775 images, official `OmniDocBench v1.5` evaluator, `uvdoc=OFF`)**: **`Uzhi-OCR-Luma-3.2 (v3.2.2)`** reaches **`95.25%`** Macro-5 overall (`Scanning 95.53%`, `Warping 95.13%`, `Screen-Photography 95.18%`, `Illumination 95.11%`, `Skew 95.31%`, `0` errors / `0` timeouts), surpassing `PaddleOCR-VL-1.8 (94.67%)` by **`+0.58 pp`** across all 5 scenarios (`+1.10 pp` over official `Luma 3.1 94.15%`).
- **Comprehensive Document Parsing (`OmniDocBench v1.6`, 1,651 pages)**: **`Uzhi-OCR-Luma-3.2 (v3.2.2)`** reaches **`97.55%`** overall (`Text Edit 0.0231`, `Formula CDM 98.68%`, `Table TEDS 96.26%`, `Table Struct 98.29%`, `RO 0.1085`), building on **`Uzhi-OCR-Luma-3.1 (v3.1.3)`** which is officially verified **#1 SOTA** on the [OmniDocBench v1.6 official leaderboard](https://github.com/opendatalab/OmniDocBench#leaderboard) ([Issue #289](https://github.com/opendatalab/OmniDocBench/issues/289)) at **`97.52%`** (`+0.09 pp` over `PaddleOCR-VL-1.8 97.43%`).
- **Complex Multi-Column & Commercial Documents (`DP-Bench`, 200 pages)**: Tests complex multi-column reading flow and table reconstruction against cloud document parsers — reaching **`97.84%`** Text NID (`Table TEDS 97.81%`, `Table Struct TEDS-S 98.47%`), surpassing the leaderboard top `Upstage Document Parse Enhanced (96.62% NID)` by **`+1.22 pp`** (**`+1.35 pp`** over `MinerU2.5-Pro 96.49%`).
- **Long PDFs & Archival Scans (`olmOCR-Bench`, 1,403 PDFs)**: Stress-tests long multi-page PDFs, tiny text, headers/footers, old scans, and arXiv math — reaching **`83.30%`** Macro (`87.10%` Micro), surpassing the `7B` leaderboard top `olmOCR-2-7B (82.40%)` by **`+0.90 pp`**.
- **Scans, Multi-Script & Handwriting (`CC-OCR Doc`, 800 images)**: Evaluates camera captures, multi-orientation layouts, and multilingual/handwritten content — reaching **`73.68%`** overall across all 10 subsets (**`80.90%`** on the 9 OCR subsets), surpassing the public leaderboard top `MinerU2.5-Pro (67.35%)` by **`+6.33 pp`** (**`+11.31 pp`** over `Gemini-1.5-Pro 62.37%`).
- **Real-World Finance, Charts & Trustworthy Abstention**: Reaches **`98.78%`** NumF1 on blurred/red-stamped financial filings (`FinBlur-40`, **`+8.42 pp`** over `MinerU2.5-Pro 90.36%`), **`94.69%`** on native chart-to-data extraction (`FinChart-120`), plus diagram-to-Mermaid parsing and zero false alarms on clean pages.

> These results are from our own reproducible evaluations as of Dec 8, 2026. We encourage you to test directly on your own documents or run the full reproduction scripts in **[docs/evaluation.md](./docs/evaluation.md)**.

---

## How to Choose: `Uzhi-OCR-Luma-3.1 (0.85B)` vs `Uzhi-OCR-Prism-3.2 (1.2B)`

Both are Apache-2.0 single-model open-source releases from **KingdomAI (优智科技)** with native `vLLM` serving and complementary strengths:

| Dimension | **Uzhi-OCR-Luma-3.1 (`0.85B`, `1.5-Stage`)** | **Uzhi-OCR-Prism-3.2 (`1.2B`, `2-Stage`)** |
| :--- | :--- | :--- |
| **Core Identity** | **All-Round Speed, Anti-Degradation, Finance, Chart & Value Champion** (`1.7 GB` BF16) | **Peak Complex-Table & Born-Digital Precision Specialist** (`~2.8 GB` BF16) |
| **Call Efficiency & Throughput** | **`10–20×` fewer VLM calls than 2-stage**: routine pages finish in a single `1.00×` full-page pass (`~1.05–1.35` avg calls/page), with one-flag `pure_1pass` mode | Region-by-region two-stage decoding (`~22.6` avg calls/page) trading extra calls for maximum dense-table fidelity |
| **Best Strengths** | Mobile camera photos, skewed/curved/blurred/red-stamped scans, charts & diagrams, long PDFs, multi-language & handwritten scans | Born-digital precision PDFs, ultra-dense merged financial tables, multi-column academic papers & **native chemical SMILES** |
| **Traceability** | Clean Markdown + HTML tables + LaTeX + **block-level 4-corner coordinates & reading order** | Markdown + structured JSON with **cell-level pixel coordinates**, multi-level headers & 14-class cell semantics |
| **Recommended For** | High-throughput enterprise RAG & knowledge bases, smartphone photos, stamped scans, charts, contracts, research reports & STEM papers | Complex financial statements & prospectuses needing maximum table TEDS or **cell-level click-to-highlight audit UIs** |

> **Quick Routing Rule**: Default to **Luma 3.1** for 90%+ of real-world documents (especially camera photos, blurred/stamped scans, charts, long PDFs, and high-throughput RAG); route to **Prism 3.2** for ultra-dense merged tables, chemical SMILES, or **cell-level pixel traceability**.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/Uzhi-AI/uzhi-ocr-luma.git
cd uzhi-ocr-luma
pip install -e ".[all]"
```

### 2. Launch vLLM Backend (`v0.17.1` Recommended)

> Pin **`vllm/vllm-openai:v0.17.1`** for consistent vision preprocessing (`v0.18+` changes image preprocessing behavior). See [docs/deployment.md](./docs/deployment.md) for additional deployment guides.

```bash
docker run --gpus all -p 8096:8000 -v /models/uzhi-ocr-luma-3.2:/model:ro \
  -e VLLM_BATCH_INVARIANT=1 \
  vllm/vllm-openai:v0.17.1 \
  --model /model --served-model-name uzhi-ocr-luma-3.2 \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 64 \
  --attention-backend FLASH_ATTN --enable-prefix-caching --trust-remote-code \
  --limit-mm-per-prompt '{"image":1,"video":0}'

# Or via launch script
UZHI_OCR_LUMA_MODEL=Uzhi-AI/Uzhi-OCR-Luma-3.2 UZHI_OCR_LUMA_BATCH_INVARIANT=1 bash scripts/launch_vllm.sh
```

### 3. Parse via CLI, HTTP API, or Python SDK

```bash
# Single PDF/image (default 1.5-Stage adaptive pipeline)
uzhi-ocr-luma parse sample.pdf -o ./output \
  --vllm-url http://127.0.0.1:8096/v1

# Batch directory with optional CPU layout sidecar (or add --pipeline-mode pure_1pass for peak speed)
uzhi-ocr-luma parse ./input_dir -o ./output_dir \
  --vllm-url http://127.0.0.1:8096/v1 \
  --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx \
  --concurrency 8 --skip-existing

# Start stateless HTTP API server (POST /parse on :18091)
uzhi-ocr-luma serve --host 127.0.0.1 --port 18091
```

```python
from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig

cfg = UzhiOCRLumaConfig(vllm_url="http://127.0.0.1:8096/v1")
with UzhiOCRLumaClient(cfg) as client:
    result = client.parse_file("sample.pdf")
    print(result["md_content"])
```

### 4. Reproduce Evaluations Yourself

Full reproduction commands for OmniDocBench, Real5-OmniDocBench, DP-Bench, olmOCR-Bench, and CC-OCR are provided in **[docs/evaluation.md](./docs/evaluation.md)**:

```bash
# 1. Download the Apache-2.0 CPU layout sidecar for full 1.5-Stage accuracy
huggingface-cli download PaddlePaddle/PP-DocLayoutV4_onnx \
  --local-dir /models/pp_doclayout_v4_onnx

# 2. Run OmniDocBench inference (prints startup preflight: sidecar / onnxruntime / cv2 / pdflatex)
python scripts/eval_omnidocbench.py \
  --vllm-url http://127.0.0.1:8096/v1 \
  --vllm-model uzhi-ocr-luma-3.1 \
  --images /path/to/omnidocbench_images \
  --output ./eval_output \
  --layout-backend pp_doclayout_v4 \
  --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx \
  --concurrency 8
```

### 5. Common CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--vllm-url` | `http://127.0.0.1:8096/v1` | OpenAI-compatible vLLM endpoint (supports comma-separated URLs). |
| `--model` | `uzhi-ocr-luma-3.1` | Served model name in vLLM. |
| `--pipeline-mode` | `adaptive_1p5` | `adaptive_1p5` (default 1.5-Stage) or `pure_1pass` (fastest pure single-pass). |
| `--ppdoclayout-v4-onnx` / `--uzhi-layout-v1-onnx` | `""` | Optional local Apache-2.0 CPU layout sidecar for block coordinates & targeted table/column rescue. |
| `--enable-uvdoc-dewarp` | `false` | Optional 3D curved-page unwarping for heavily curved camera photos. |
| `--concurrency` / `--skip-existing` | `16` / `false` | Concurrent batch workers and resume-safe directory parsing. |

---

## Model Weights & License

- **Weights**: [Hugging Face (`Uzhi-AI/Uzhi-OCR-Luma-3.1`)](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1) | [ModelScope (`Uzhi-AI/Uzhi-OCR-Luma-3.1`)](https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Luma-3.1)
- **SHA-256 (`model.safetensors`, `1,706,030,496` bytes BF16)**: `7331a900872c7b0a0a2f7c6f709b29c48f96abd12433f37b3572596d29492efb`
- **License**: Developed by **KingdomAI (优智科技)** on top of the open-source Apache-2.0 **OvisOCR3** (`Qwen3_5ForConditionalGeneration`) architecture. No OmniDocBench samples were included in training data. Released under [Apache-2.0](./LICENSE); see [NOTICE](./NOTICE) for upstream attributions.

## Citation

```bibtex
@misc{uzhiocrluma2026,
  title  = {Uzhi-OCR-Luma-3.1: An Ultra-Compact 0.85B 1.5-Stage Single-Model VLM for Document Parsing},
  author = {KingdomAI},
  year   = {2026},
  url    = {https://github.com/Uzhi-AI/uzhi-ocr-luma}
}
```
