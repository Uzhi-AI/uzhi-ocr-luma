# Deployment Guide (`v3.1.3`)

This guide covers deploying **Uzhi-OCR-Luma-3.1 (`v3.1.3`)** — a single-weight **`0.85B` BF16 (`1.7 GB`)** Zero-LoRA `1.5-Stage` document parsing service — on **NVIDIA CUDA (`x86_64`)** and **Huawei Ascend 910B (`ARM64`)**.

---

## 1. Requirements & Installation

- Python `3.10+`
- Single `>= 8 GB` GPU (NVIDIA CUDA) or Huawei Ascend 910B NPU (`1.7 GB` BF16 weights + KV cache)
- Optional CPU sidecar weights: Apache-2.0 `PP-DocLayoutV4` or `Uzhi-Layout-v1` ONNX (`~33M` params, runs on CPU overlapped with Stage-1 VLM decoding)
- Optional: `pdflatex` (TeX Live) on host for display-formula compile self-repair (gracefully skipped when absent)

```bash
git clone https://github.com/Uzhi-AI/uzhi-ocr-luma.git
cd uzhi-ocr-luma
pip install -e ".[all]"
```

---

## 2. Launch vLLM Inference Engine

### NVIDIA CUDA (`x86_64` — Pin `vllm/vllm-openai:v0.17.1`)

```bash
docker run -d --name uzhi-ocr-luma-vllm \
  --gpus '"device=0"' \
  -p 8096:8000 \
  -v /models/uzhi-ocr-luma-3.1:/model:ro \
  -e VLLM_BATCH_INVARIANT=1 \
  vllm/vllm-openai:v0.17.1 \
  --model /model \
  --served-model-name uzhi-ocr-luma-3.1 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.85 \
  --attention-backend FLASH_ATTN \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --enable-prefix-caching
```

Or natively via `scripts/launch_vllm.sh`:

```bash
UZHI_OCR_LUMA_MODEL=/models/uzhi-ocr-luma-3.1 \
UZHI_OCR_LUMA_VLLM_PORT=8096 \
UZHI_OCR_LUMA_BATCH_INVARIANT=1 \
  bash scripts/launch_vllm.sh
```

### Huawei Ascend 910B (`ARM64` — `vllm-ascend:v0.23.0+`)

The exact same BF16 `model.safetensors` weights run on Ascend 910B with zero conversion:

```bash
UZHI_OCR_LUMA_MODEL=/models/uzhi-ocr-luma-3.1 \
ASCEND_RT_VISIBLE_DEVICES=0 \
  bash scripts/launch_vllm_ascend.sh
```

---

## 3. Launch the Stateless HTTP API (`POST /parse`)

```bash
export UZHI_OCR_LUMA_VLLM_URL=http://127.0.0.1:8096/v1
export UZHI_OCR_LUMA_MODEL_NAME=uzhi-ocr-luma-3.1
export UZHI_OCR_LUMA_PPDOCLAYOUT_V4_ONNX_PATH=/models/pp_doclayout_v4_onnx/inference.onnx

uzhi-ocr-luma serve --host 0.0.0.0 --port 18091
```

Parse a PDF or image via `curl`:

```bash
curl -X POST http://127.0.0.1:18091/parse \
  -F "file=@sample.pdf"
```

---

## 4. Environment Variables Reference

| Variable | Default | Description |
| :--- | :---: | :--- |
| `UZHI_OCR_LUMA_VLLM_URL` | `http://127.0.0.1:8096/v1` | Comma-separated OpenAI-compatible vLLM endpoint(s). |
| `UZHI_OCR_LUMA_MODEL_NAME` | `uzhi-ocr-luma-3.1` | Served model name in vLLM. |
| `UZHI_OCR_LUMA_PPDOCLAYOUT_V4_ONNX_PATH` | `""` | Path to local `PP-DocLayoutV4` ONNX model (recommended CPU sidecar). |
| `UZHI_OCR_LUMA_UZHI_LAYOUT_V1_ONNX_PATH` | `""` | Path to optional `Uzhi-Layout-v1` ONNX sidecar. |
| `UZHI_OCR_LUMA_ENABLE_PROSE_REJOIN_V2` | `true` | Cross-column & float paragraph restoration (`false` preserves raw line breaks). |
| `UZHI_OCR_LUMA_ENABLE_TEXT_PRECISION_RESCUE` | `true` | Deterministic 2-column de-interleaving, blurry-scan optical rescue & XY-Cut RO rescue. |
| `UZHI_OCR_LUMA_ENABLE_UVDOC_DEWARP` | `false` | Optional physics-gated 3D curved-surface unwarping (requires `UVDOC_ONNX_PATH`). |
| `UZHI_OCR_LUMA_ENABLE_STREAM_LOOP_ABORT` | `false` | Enable early SSE repetition-loop abort (`_StreamLoopGuard`) & clean prefix trimming in `pure_1pass` mode (recommended `true` for noisy screen captures or video keyframes). |
| `UZHI_OCR_LUMA_CONCURRENCY` | `16` | Maximum concurrent VLM / file workers. |

---

## 5. Health Check & Smoke Verification

```bash
python3 scripts/verify_deployment.py \
  --vllm-url http://127.0.0.1:8096/v1 \
  --serve-url http://127.0.0.1:18091 \
  --file sample.pdf
```
