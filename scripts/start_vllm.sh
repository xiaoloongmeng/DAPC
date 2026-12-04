#!/usr/bin/env bash
set -euo pipefail

# Start a vLLM OpenAI-compatible server for the DAPC paper lightweight pipeline.
#
# Common parameters:
#   INFER_MODEL: HF model id or local model path to serve; can also be passed as $1.
#   SERVED_MODEL: model name exposed by vLLM; default basename(INFER_MODEL).
#   HOST: bind host; default 127.0.0.1.
#   PORT: server port; default 8000.
#   OUT_DIR: directory for vLLM log; default runs/vllm.
#   VLLM_ARGS: extra raw args appended to `vllm serve`, e.g.
#              "--tensor-parallel-size 2 --gpu-memory-utilization 0.9".

INFER_MODEL="${INFER_MODEL:-${1:-Qwen/Qwen2.5-0.5B-Instruct}}"
SERVED_MODEL="${SERVED_MODEL:-$(basename "$INFER_MODEL")}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
OUT_DIR="${OUT_DIR:-runs/vllm}"

mkdir -p "$OUT_DIR"

echo "Starting vLLM"
echo "  model:        $INFER_MODEL"
echo "  served name:  $SERVED_MODEL"
echo "  endpoint:     http://${HOST}:${PORT}/v1"
echo "  log:          $OUT_DIR/vllm.log"

exec vllm serve "$INFER_MODEL" \
  --served-model-name "$SERVED_MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  ${VLLM_ARGS:-} 2>&1 | tee "$OUT_DIR/vllm.log"
