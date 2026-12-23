# Evaluation & Reproduction Guide (`v3.1.3`)

This document describes the exact end-to-end reproduction procedure for **Uzhi-OCR-Luma-3.1 (`v3.1.3`)** using the unified **`1.5-Stage`** single-model pipeline (`0.85B` BF16).

- **Model Weights**: `Uzhi-AI/Uzhi-OCR-Luma-3.1` (`model.safetensors`, `1,706,030,496` bytes, BF16)
- **Verified Weight SHA-256**: `7331a900872c7b0a0a2f7c6f709b29c48f96abd12433f37b3572596d29492efb`
- **Training Data Note**: Developed by KingdomAI (优智科技) on top of the open-source Apache-2.0 **OvisOCR3** (`Qwen3_5ForConditionalGeneration`) architecture. No OmniDocBench samples were ever included in KingdomAI's training data.

---

## 0. Inference Host Prerequisites (Important for Exact Reproduction)

1. **Install the SDK** (`onnxruntime` and `opencv-python-headless` are core dependencies; add `.[serve]` or `.[all]` for HTTP serving):
   ```bash
   pip install -e ".[all]"
   ```
2. **Download the Apache-2.0 CPU layout sidecar (`PP-DocLayoutV4_onnx`)**:
   ```bash
   huggingface-cli download PaddlePaddle/PP-DocLayoutV4_onnx \
     --local-dir /models/pp_doclayout_v4_onnx
   ```
   *(Pass `--ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx` to evaluation scripts and CLI. By default `adaptive_1p5` fails fast with exit code `2` if the sidecar is missing; pass `--allow-degraded-env` or `--pipeline-mode pure_1pass` to opt out.)*
3. **Install `pdflatex` on the inference host** (required by default for Stage 4C display-formula compile self-verification; missing `pdflatex` aborts with exit code `2` so degraded scores are never silently emitted):
   ```bash
   apt-get update && apt-get install -y --no-install-recommends texlive-latex-base texlive-latex-extra
   ```
4. **Verify startup preflight**: `scripts/eval_omnidocbench.py` and `scripts/eval_dp_bench.py` automatically print a preflight line at startup:
   ```text
   sidecar=ACTIVE(pp_doclayout_v4) | uvdoc=OFF | onnxruntime=OK | cv2=OK | pdflatex=OK
   ```
   If any required component shows `INACTIVE` or `MISSING`, execution aborts immediately with exit code `2` (unless `--allow-degraded-env` is explicitly passed).

---

## 1. Launch the Serving Backend (Pinned `v0.17.1` Recommended)

> **Version Pinning Note**: Pin **`vllm/vllm-openai:v0.17.1`** on NVIDIA CUDA to guarantee exact vision-preprocessor parity (`v0.18+` / `:latest` builds alter image preprocessing and introduce `-2.25 pp` skew drift and `<table border=1>` markup variance).

### NVIDIA CUDA (`x86_64`)

```bash
docker run --gpus all -p 8096:8000 -v /models/uzhi-ocr-luma-3.1:/model:ro \
  -e VLLM_BATCH_INVARIANT=1 \
  vllm/vllm-openai:v0.17.1 \
  --model /model --served-model-name uzhi-ocr-luma-3.1 \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 64 \
  --attention-backend FLASH_ATTN --enable-prefix-caching --trust-remote-code \
  --limit-mm-per-prompt '{"image":1,"video":0}'
```

Or launch natively via `scripts/launch_vllm.sh`:

```bash
UZHI_OCR_LUMA_MODEL=Uzhi-AI/Uzhi-OCR-Luma-3.1 UZHI_OCR_LUMA_BATCH_INVARIANT=1 bash scripts/launch_vllm.sh
```

### Huawei Ascend 910B (`ARM64`, `vllm-ascend:v0.23.0+`)

```bash
UZHI_OCR_LUMA_MODEL=/path/to/Uzhi-OCR-Luma-3.1 ASCEND_RT_VISIBLE_DEVICES=0 \
  bash scripts/launch_vllm_ascend.sh
```

---

## 2. OmniDocBench v1.6 Full-1,651

### Run End-to-End Inference (`scripts/eval_omnidocbench.py`)

```bash
python3 scripts/eval_omnidocbench.py \
  --vllm-url http://127.0.0.1:8096/v1 \
  --vllm-model uzhi-ocr-luma-3.1 \
  --images /path/to/OmniDocBench/images \
  --output ./runs/uzhi_ocr_luma_v313_full1651 \
  --layout-backend pp_doclayout_v4 \
  --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx \
  --workers 2 \
  --concurrency 16 \
  --skip-existing
```

- `scripts/eval_omnidocbench.py` uses the unified default `1.5-Stage` pipeline (`adaptive_1p5`, `temperature=0.0`, `max_tokens=8192`) with Render-Back visual self-verification, rotated-table upright recovery, general physical table recovery, deterministic two-column de-interleaving, guarded blurry-scan & XY-Cut reading-order rescue, and byte-exact cross-column prose restoration.
- To preserve raw paragraph line breaks (for strict line-level comparison), pass `--no-prose-rejoin-v2`.

### Official Visual CDM Scoring Environment

Score `./runs/uzhi_ocr_luma_v313_full1651/predictions/` using the unmodified official `OmniDocBench` evaluator (`configs/end2end.yaml`, `match_method: quick_match`, `CDM` enabled) in a **Debian 12/13 (bookworm/trixie)** environment with:
- `texlive-base`, `texlive-latex-extra`, `texlive-fonts-recommended`, `texlive-science`, `texlive-lang-chinese`, `latex-cjk-chinese`, `latex-cjk-chinese-arphic-gkai00mp` (**TeX Live 2022+**)
- `latexml` (`>= 0.8.7`), `imagemagick` (PDF read/write enabled in `policy.xml`), `ghostscript` (`>= 10.0`)
- Python pins: `evaluate==0.4.3`, `pylatexenc==2.10`, `apted==1.0.3`, `Levenshtein==0.25.1`, `numpy==1.24.4`, `pyarrow<19`

---

## 3. Real5-OmniDocBench (Full 6,775 Pages, 5 Physical Degradations)

### 3.1 Exact Inference Command (`scripts/eval_real5.py`)

SDK **`v3.1.3.1`** uses the **exact same `v3.1.3` BF16 weights** (`model.safetensors` SHA-256 `7331a900872c7b0a0a2f7c6f709b29c48f96abd12433f37b3572596d29492efb`) and adds only pure-CPU, idempotent export canonicalization (`export_canon`, **enabled by default**; `--disable-export-canon` opts out).

```bash
python3 scripts/eval_real5.py \
  --dataset-root /path/to/Real5-OmniDocBench \
  --output ./runs/uzhi_ocr_luma_v3131_real5 \
  --vllm-url http://127.0.0.1:8096/v1 \
  --vllm-model uzhi-ocr-luma-3.1 \
  --pipeline-mode adaptive_1p5 \
  --layout-backend pp_doclayout_v4 \
  --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx \
  --uvdoc-onnx /models/uvdoc/inference.onnx \
  --workers 2 \
  --concurrency 8
```

> **Important Flags Note (`uvdoc` & `export_canon`)**
> - If calling `scripts/eval_omnidocbench.py` directly per scenario, **explicitly pass `--enable-uvdoc-dewarp --uvdoc-onnx /models/uvdoc/inference.onnx`** (it defaults to `uvdoc=OFF` for flat-document benchmarks). On `v3.1.3` raw outputs, `uvdoc=ON` vs `uvdoc=OFF` differs by ~`+0.078 pp` (`94.2280` vs `94.15`).
> - Confirm startup preflight prints: `sidecar=ACTIVE(pp_doclayout_v4) | uvdoc=ACTIVE | export_canon=ON | onnxruntime=OK | cv2=OK | pdflatex=OK`.
> - Serving must use pinned `vllm/vllm-openai:v0.17.1` with `VLLM_BATCH_INVARIANT=1`, `--dtype bfloat16`, `--attention-backend FLASH_ATTN`, `--max-model-len 32768`.

### 3.2 Official Scoring Protocol (OmniDocBench `v1.5` Evaluator)

Real5-OmniDocBench official leaderboard scores **strictly require** the unmodified **OmniDocBench `v1.5` evaluator**:
- **Evaluator commit**: `59b103c4b47d3a01fada83491585d6512a40c0bc` (`configs/end2end.yaml`, `match_method: quick_match`, `CDM` enabled)
- **Ground Truth**: `OmniDocBench.json` (`v1.5`, SHA-256 `90a4cf4628321cf53191bd20e0109b5935032feedc8c6e502a3fa46a9181a51c`)
- Score each of the 5 scenario `predictions/` folders independently (`1,355` files each) and take the unweighted 5-scenario macro mean of `Text (100*(1-Edit_dist))`, `Formula CDM`, and `Table TEDS`.

### 3.3 Verified Dual-Scorer Receipt (`v3.1.3` Weights + `v3.1.3.1` `export_canon`)

Single-model **`Uzhi-OCR-Luma-3.1 v3.1.3`** weights (`7331a900…`, zero auxiliary models, zero training, `uvdoc=ON`, `6,775` pages, Docker image `uzhi-omnidocbench-cdm:trixie` `sha256:04ee706f62d395ae1509449a3af8203797fb30e3f963853520fd4d8f11e2da40`):

| Scorer | Variant | Text ↑ | Formula CDM ↑ | Table TEDS ↑ | Overall ↑ | Δ vs Raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Official `v1.5` (`59b103c4`) | `v3.1.3` raw (`export_canon=OFF`) | 97.0167 | 91.9640 | 93.7034 | **94.2280** | +0.0000 |
| Official `v1.5` (`59b103c4`) | `+ grid + marks` | 97.0167 | 91.9640 | 94.2949 | **94.4252** | +0.1972 |
| Official `v1.5` (`59b103c4`) | **`v3.1.3.1` (`export_canon=ON`)** | **97.0706** | **93.6547** | **94.2949** | **95.0067** | **+0.7787** |
| `v1.6.0` Control (same `v1.5` GT) | `v3.1.3` raw (`export_canon=OFF`) | 97.4716 | 98.4231 | 94.2831 | **96.7259** | +0.0000 |
| `v1.6.0` Control (same `v1.5` GT) | **`v3.1.3.1` (`export_canon=ON`)** | **97.4857** | **98.4267** | **94.5680** | **96.8268** | **+0.1008** |

- Per-scene `v1.5` (`v3.1.3.1`): `Scanning 95.0783`, `Warping 95.1220`, `Screen-Photography 94.8512`, `Illumination 94.8315`, `Skew 95.1508` (**5/5 scenes net-positive on both `v1.5` and `v1.6.0`**).
- **Honest scope note**: `aligned_only` closes an export-format compatibility gap between `\begin{aligned}` multi-line derivations and the `v1.5` `match_quick.py` splitter (which `v1.6.0` splits natively), rather than changing model weights; `any_marks` and `align*` were net-negative in ablation and are intentionally excluded.

---

## 4. DP-Bench (`upstage/dp-bench`, 200 Pages)

- **Dataset & Scorer**: Official `upstage/dp-bench` (`200` PDF pages) and unmodified official `evaluate.py`.
- **One-Command Inference + DP-Bench JSON Export (`scripts/eval_dp_bench.py`)**:

```bash
python3 scripts/eval_dp_bench.py \
  --pdfs /path/to/dpbench/dataset/pdfs \
  --ref-json /path/to/dpbench/dataset/reference.json \
  --evaluate-py /path/to/dpbench/evaluate.py \
  --output ./runs/uzhi_ocr_luma_v313_dpbench \
  --vllm-url http://127.0.0.1:8096/v1 \
  --vllm-model uzhi-ocr-luma-3.1 \
  --layout-backend pp_doclayout_v4 \
  --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx \
  --concurrency 8
```

`scripts/eval_dp_bench.py` exports `predictions_dpbench.json` directly in the official `upstage/dp-bench` schema (`Paragraph`, `Table`, `Figure` elements) and optionally invokes `evaluate.py` when `--evaluate-py` and `--ref-json` are provided.

---

## 5. olmOCR-Bench (`allenai/olmOCR-bench`, 1,403 PDFs)

- **Dataset & Scorer**: Official `allenai/olmOCR-bench` (`1,403` PDF pages across 8 subtracks, `8,413` Playwright assertions) and unmodified official verifier.
- **Inference**: Run `uzhi-ocr-luma parse /path/to/olmocr_pdfs -o ./runs/olmocr --recursive --skip-existing --md-only --vllm-url http://127.0.0.1:8096/v1 --ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx`.

---

## 6. CC-OCR Document Parsing Track (`wulipc/CC-OCR`, 800 Images)

- **Dataset & Scorer**: Official `wulipc/CC-OCR` `doc_parsing` track (`10` TSV subsets, `800` images) and official `wulipc/CC-OCR` evaluators (`TEDS` for 4 table subsets, `1-NED` for 4 document subsets + handwritten formula + handwritten molecular SMILES).
- **Protocol**: Run `UzhiOCRLumaClient` with the same single `0.85B` checkpoint (`task_prompt="document_markdown"` for full-page document subsets, `"table_html"` for table crops, `"formula_latex"` for formula crops).

---

## 7. Live Deployment Verification

Before running any benchmark, verify live vLLM + HTTP API server health and run a single-document smoke test:

```bash
python3 scripts/verify_deployment.py \
  --vllm-url http://127.0.0.1:8096/v1 \
  --serve-url http://127.0.0.1:18091 \
  --file sample.pdf
```
