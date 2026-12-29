#!/usr/bin/env bash
set -euo pipefail

# Launch Uzhi-OCR-Luma-3.1 (v3.1.3, 0.85B Single Model, Apache-2.0) on NVIDIA CUDA via native vLLM.
#
# RECOMMENDED DOCKER IMAGE PINNING:
#   Pin `vllm/vllm-openai:v0.17.1` to guarantee exact vision-preprocessor parity
#   (`v0.18+` / `:latest` builds alter image preprocessing and introduce `-2.25 pp`
#   Real5-Skew drift and `<table border=1>` formatting variance).
#
# Example deterministic batch-invariant launch (enabled by default for reproducible high-concurrency evals):
#   UZHI_OCR_LUMA_MAX_NUM_SEQS=64 ./scripts/launch_vllm.sh
#   # Opt out explicitly if needed: UZHI_OCR_LUMA_BATCH_INVARIANT=0 ./scripts/launch_vllm.sh
#
# Example Docker launch (pinned v0.17.1):
#   docker run --gpus all -p 8096:8000 -v /models/uzhi-ocr-luma-3.1:/model:ro \
#     -e VLLM_BATCH_INVARIANT=1 \
#     vllm/vllm-openai:v0.17.1 \
#     --model /model --served-model-name uzhi-ocr-luma-3.1 \
#     --dtype bfloat16 --max-model-len 32768 --max-num-seqs 64 \
#     --attention-backend FLASH_ATTN --enable-prefix-caching --trust-remote-code \
#     --limit-mm-per-prompt '{"image":1,"video":0}'

EXPECTED_VLLM_VERSION="0.17.1"
DETECTED_VLLM_VERSION="$(python3 -c 'import vllm; print(getattr(vllm, "__version__", "unknown"))' 2>/dev/null || echo "unknown")"
if [[ "${DETECTED_VLLM_VERSION}" != "${EXPECTED_VLLM_VERSION}" ]]; then
  echo "[WARN] Detected vLLM version '${DETECTED_VLLM_VERSION}' (recommended pinned version: '${EXPECTED_VLLM_VERSION}')." >&2
  echo "[WARN] vLLM >= 0.18 / :latest alters Qwen3.5 vision preprocessing and can cause benchmark score drift." >&2
  echo "[WARN] For exact reproduction, use Docker image: vllm/vllm-openai:v0.17.1" >&2
  if [[ "${UZHI_OCR_LUMA_STRICT_VLLM_VERSION:-0}" == "1" ]]; then
    echo "[ERROR] Aborting because UZHI_OCR_LUMA_STRICT_VLLM_VERSION=1." >&2
    exit 1
  fi
fi

MODEL="${UZHI_OCR_LUMA_MODEL:-Uzhi-AI/Uzhi-OCR-Luma-3.1}"
SERVED_NAME="${UZHI_OCR_LUMA_MODEL_NAME:-uzhi-ocr-luma-3.1}"
PORT="${UZHI_OCR_LUMA_VLLM_PORT:-8096}"
GPU_UTIL="${UZHI_OCR_LUMA_GPU_UTIL:-0.85}"
MAX_MODEL_LEN="${UZHI_OCR_LUMA_MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${UZHI_OCR_LUMA_MAX_NUM_SEQS:-32}"
PREFIX_CACHING="${UZHI_OCR_LUMA_PREFIX_CACHING:-1}"
BATCH_INVARIANT="${UZHI_OCR_LUMA_BATCH_INVARIANT:-1}"
ATTENTION_BACKEND="${UZHI_OCR_LUMA_ATTENTION_BACKEND:-}"
LORA_MODULES="${UZHI_OCR_LUMA_LORA_MODULES:-}"

EXTRA_ARGS=()
if [[ "${PREFIX_CACHING}" == "1" ]]; then
  EXTRA_ARGS+=(--enable-prefix-caching)
else
  EXTRA_ARGS+=(--no-enable-prefix-caching)
fi
if [[ "${BATCH_INVARIANT}" == "1" ]]; then
  export VLLM_BATCH_INVARIANT=1
  if [[ -z "${ATTENTION_BACKEND}" ]]; then
    ATTENTION_BACKEND="FLASH_ATTN"
  fi
fi
if [[ -n "${ATTENTION_BACKEND}" ]]; then
  EXTRA_ARGS+=(--attention-backend "${ATTENTION_BACKEND}")
fi
if [[ -n "${LORA_MODULES}" ]]; then
  EXTRA_ARGS+=(--enable-lora --max-lora-rank 64 --lora-modules "${LORA_MODULES}")
fi

exec vllm serve "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  "${EXTRA_ARGS[@]}"
