---
license: apache-2.0
language:
  - en
  - zh
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - uzhi-ocr
  - uzhi-ocr-luma
  - ocr
  - document-parsing
  - pdf-to-markdown
  - table-structure
  - adaptive-hybrid
  - vision-language-model
  - omnidocbench
  - vllm
  - apache-2.0
---

# Uzhi-OCR-Luma-3.1 (v3.1.3)

**Uzhi-OCR-Luma-3.1** (`0.85B` BF16 single model, `1.7 GB`, `Qwen3_5ForConditionalGeneration`) is an ultra-compact, Apache-2.0 licensed **`1.5-Stage` document parsing vision-language model** developed by **[KingdomAI (优智科技)](https://github.com/Uzhi-AI)**.

- **GitHub Repository**: [https://github.com/Uzhi-AI/uzhi-ocr-luma](https://github.com/Uzhi-AI/uzhi-ocr-luma)
- **Hugging Face**: [https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1)
- **ModelScope**: [https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Luma-3.1](https://modelscope.cn/models/Uzhi-AI/Uzhi-OCR-Luma-3.1)
- **Sister `1.2B` Two-Stage Specialist**: **[Uzhi-OCR-Prism-3.2](https://github.com/Uzhi-AI/uzhi-ocr-prism)** ([Hugging Face](https://huggingface.co/Uzhi-AI/Uzhi-OCR-Prism-3.2))

Running from a single `0.85B` BF16 checkpoint with standard one-line `vLLM` serving, **Uzhi-OCR-Luma-3.1** introduces an adaptive **`1.5-Stage`** parsing architecture: routine pages finish in a single full-page pass (**`10–20×` fewer VLM calls** than strict two-stage pipelines, with an optional `--pipeline-mode pure_1pass` mode), while complex tables, rotated tables, skewed/blurred camera photos, or difficult formulas automatically trigger targeted visual verification and repair.

---

## Self-Evaluated Benchmark Coverage (vs. Public Leaderboard Top as of Dec 8, 2026)

In our reproducible self-evaluations using unmodified official datasets and scripts, **Uzhi-OCR-Luma-3.1 (`0.85B` single model)** leads across diverse document types:

- **Comprehensive Document Parsing (`OmniDocBench v1.6`, 1,651 pages)**: Covers papers, financial reports, textbooks, newspapers, exams, and notes across text, tables, formulas, and reading order — officially verified and listed **#1 SOTA** on the [OmniDocBench v1.6 official leaderboard](https://github.com/opendatalab/OmniDocBench#leaderboard) ([Issue #289](https://github.com/opendatalab/OmniDocBench/issues/289)) at **`97.52%`** overall (`97.5213%`; `Text Edit 0.0231`, `Formula CDM 98.81%`, `Table TEDS 96.07%`, `Table Struct 98.15%`, `RO 0.1074`, **`+0.09 pp`** over `PaddleOCR-VL-1.8 97.43%`).
- **Mobile Photos & Physical Degradations (`Real5-OmniDocBench`, full 6,775 images)**: Evaluates scanning, uneven lighting, screen photos, page warping, and skew — reaching **`95.57%`** in cold-start self-evaluation (`0` timeouts, **`+0.90 pp`** over `PaddleOCR-VL-1.8 94.67%`, **`+5.25 pp`** over `MinerU2.5-Pro 90.32%`).
- **Complex Multi-Column Documents (`DP-Bench`, 200 pages)**: Tests complex multi-column reading order and table structure — reaching **`97.84%`** Text NID (`Table TEDS 97.81%`, `Table Struct TEDS-S 98.47%`, **`+1.22 pp`** over leaderboard top `Upstage Document Parse Enhanced 96.62%`).
- **Long PDFs & Archival Scans (`olmOCR-Bench`, 1,403 PDFs)**: Covers multi-page PDFs, tiny text, old scans, and arXiv math — reaching **`83.30%`** Macro (`87.10%` Micro, **`+0.90 pp`** over `olmOCR-2-7B 82.40%`).
- **Scans, Multi-Script & Handwriting (`CC-OCR Doc`, 800 images)**: Covers camera photos, rotated layouts, and multilingual/handwritten text — reaching **`73.68%`** overall across 10 subsets (**`80.90%`** on 9 OCR subsets, **`+6.33 pp`** over `MinerU2.5-Pro 67.35%`).
- **Finance, Charts & Trustworthy Abstention**: Reaches **`98.78%`** NumF1 on blurred/red-stamped financial filings (`FinBlur-40`, **`+8.42 pp`** over `MinerU2.5-Pro 90.36%`) and **`94.69%`** on chart-to-data extraction (`FinChart-120`), with clean-page abstention protection.

> We encourage you to evaluate directly on your own documents or run the public reproduction scripts in [docs/evaluation.md](https://github.com/Uzhi-AI/uzhi-ocr-luma/blob/main/docs/evaluation.md).

---

## Twin-Star Selection Guide: `Uzhi-OCR-Luma-3.1 (0.85B)` vs `Uzhi-OCR-Prism-3.2 (1.2B)`

| Dimension | **Uzhi-OCR-Luma-3.1 (`0.85B`, `1.5-Stage`)** | **Uzhi-OCR-Prism-3.2 (`1.2B`, `2-Stage`)** |
| :--- | :--- | :--- |
| **Core Positioning** | **Speed, Anti-Degradation, Finance, Chart & Value Champion** (`1.7 GB` BF16) | **Peak Complex-Table & Born-Digital Precision Specialist** (`~2.8 GB` BF16) |
| **Call Efficiency & Throughput** | **`10–20×` fewer VLM calls than 2-stage**: single-pass fast path on routine pages, switchable `pure_1pass` | Region-by-region two-stage decoding maximizing dense-table fidelity |
| **Best Strengths** | Mobile photos, skewed/curved/blurred/red-stamped scans, charts & diagrams, long PDFs, multi-script & handwriting | Born-digital precision PDFs, ultra-dense merged tables, multi-column academic papers & **native chemical SMILES** |
| **Traceability** | Clean Markdown + HTML tables + LaTeX + **block-level 4-corner coordinates & reading order** | Markdown + structured JSON with **cell-level pixel coordinates**, multi-level headers & 14-class cell semantics |
| **Recommended For** | High-throughput enterprise RAG, smartphone photos, blurred/stamped financial scans, charts, contracts & research reports | Complex financial statements & prospectuses needing maximum table TEDS or **cell-level click-to-highlight audit traceability** |

---

## Quickstart

```bash
git clone https://github.com/Uzhi-AI/uzhi-ocr-luma.git
cd uzhi-ocr-luma
pip install -e ".[all]"

# Pinned v0.17.1 vLLM container with deterministic batch-invariant attention
docker run --gpus all -p 8096:8000 -v /models/uzhi-ocr-luma-3.1:/model:ro \
  -e VLLM_BATCH_INVARIANT=1 \
  vllm/vllm-openai:v0.17.1 \
  --model /model --served-model-name uzhi-ocr-luma-3.1 \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 64 \
  --attention-backend FLASH_ATTN --enable-prefix-caching --trust-remote-code \
  --limit-mm-per-prompt '{"image":1,"video":0}'

# Parse PDFs or images via the unified 1.5-Stage pipeline (add --pipeline-mode pure_1pass for peak speed)
uzhi-ocr-luma parse ./input_dir -o ./output_dir \
  --vllm-url http://127.0.0.1:8096/v1 \
  --model uzhi-ocr-luma-3.1
```

### Weight Integrity & License
- **SHA-256 (`model.safetensors`, `1,706,030,496` bytes BF16)**: `7331a900872c7b0a0a2f7c6f709b29c48f96abd12433f37b3572596d29492efb`
- **Recommended Serving**: `vllm/vllm-openai:v0.17.1`, `temperature=0.0`, `max_tokens=12288`.
- **License**: Apache-2.0. Developed by **KingdomAI (优智科技)** on top of the open-source Apache-2.0 **OvisOCR3** (`Qwen3_5ForConditionalGeneration`) architecture. No OmniDocBench samples were included in training data.
