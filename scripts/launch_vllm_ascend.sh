#!/usr/bin/env bash
set -euo pipefail

# Launch Uzhi-OCR Luma 3.1 (v3.1.2, 0.85B, Zero-LoRA, Apache-2.0) on Huawei Ascend 910B via official vllm-ascend (zero conversion).
MODEL="${UZHI_OCR_LUMA_MODEL:-Uzhi-AI/Uzhi-OCR-Luma-3.1}"
SERVED_NAME="${UZHI_OCR_LUMA_MODEL_NAME:-uzhi-ocr-luma-3.1}"
PORT="${UZHI_OCR_LUMA_VLLM_PORT:-8096}"
NPU_UTIL="${UZHI_OCR_LUMA_NPU_UTIL:-0.85}"
MAX_MODEL_LEN="${UZHI_OCR_LUMA_MAX_MODEL_LEN:-28672}"
MAX_NUM_SEQS="${UZHI_OCR_LUMA_MAX_NUM_SEQS:-32}"

exec vllm serve "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${NPU_UTIL}" \
  --limit-mm-per-prompt '{"image":2}' \
  --enable-prefix-caching
