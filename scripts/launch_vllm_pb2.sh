#!/usr/bin/env bash
# Launch Uzhi-OCR-Luma 3.2 (0.85B, Apache-2.0) with optional on-demand LoRA adapters
# and companion grounding service for ParseBench-2 evaluation.
set -euo pipefail

MODEL_ID="${UZHI_LUMA_MODEL:-Uzhi-AI/Uzhi-OCR-Luma-3.2}"
SERVED_NAME="${UZHI_LUMA_SERVED_NAME:-uzhi-ocr-luma-3.2}"
VLLM_PORT="${VLLM_PORT:-8000}"
GROUNDING_PORT="${GROUNDING_PORT:-8100}"
ADAPTERS_DIR="${UZHI_LUMA_ADAPTERS_DIR:-}"

LORA_ARGS=()
if [[ -n "${ADAPTERS_DIR}" && -d "${ADAPTERS_DIR}/chart_lora" ]]; then
  LORA_ARGS=(
    --enable-lora
    --max-lora-rank 64
    --lora-modules
    "chart_lora=${ADAPTERS_DIR}/chart_lora"
    "table_lora=${ADAPTERS_DIR}/table_lora"
    "form_lora=${ADAPTERS_DIR}/form_lora"
  )
fi

echo "Starting vLLM server for ${MODEL_ID} on port ${VLLM_PORT} ..."
echo "Command:"
echo "  vllm serve ${MODEL_ID} --served-model-name ${SERVED_NAME} --dtype bfloat16 --max-model-len 28672 --port ${VLLM_PORT} ${LORA_ARGS[*]}"
echo ""
echo "Optional companion grounding server:"
echo "  python3 -m uzhi_ocr_luma.pb2_unified --port ${GROUNDING_PORT}"
echo ""
echo "Then evaluate on ParseBench-2:"
echo "  UZHI_LUMA_ENDPOINT_URL=http://localhost:${VLLM_PORT}/v1 \\"
echo "  UZHI_LUMA_GROUNDING_URL=http://localhost:${GROUNDING_PORT} \\"
echo "  uv run parse-bench run uzhi_ocr_luma_3_2 --dataset parsebench-2"
