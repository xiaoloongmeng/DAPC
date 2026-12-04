#!/usr/bin/env bash
set -euo pipefail

# DAPC paper lightweight full pipeline:
#   1) DAPC compression
#   2) vLLM OpenAI-compatible inference
#   3) LongBench metric evaluation
#
# Common parameters:
#   COMPRESS_MODEL: HF model id or local path used to extract DAPC attention scores.
#   INFER_MODEL: HF model id or local path served by vLLM; default is COMPRESS_MODEL.
#   SERVED_MODEL: model name exposed by vLLM; default basename(INFER_MODEL).
#   DATA_ROOT: local LongBench/cache root; default data.
#   DATASET: LongBench dataset id; default narrativeqa. All LongBench ids are
#            listed in dapc/const.py as LONG_BENCH_DATASETS.
#   LIMIT: number of LongBench examples to run; default 20.
#   CHUNK_SIZE: context chunk size for DAPC scoring; default 1024.
#   TARGET_LEN: compressed token budget; default 2000.
#   ALPHA: DAPC contrast weight in score = pos - ALPHA * neg; default 1.0.
#   QUERY_ATTN_TYPE: suffix-token aggregation; options mean, max, last.
#   BUDGET_POLICY: token allocation; options chunk, global.
#   DEVICE_MAP: HuggingFace device_map for compression model; default auto.
#   TORCH_DTYPE: compression model dtype; options auto, float32, float16, bfloat16.
#   WORKERS: concurrent vLLM request workers; default 4.
#   HOST: bind host if START_VLLM=1; default 127.0.0.1.
#   PORT: vLLM server port; default 8000.
#   BASE_URL: OpenAI-compatible vLLM endpoint; default http://localhost:$PORT/v1.
#   START_VLLM: set to 1 to launch vLLM inside this script; otherwise use an existing server.
#   VLLM_ARGS: extra raw args appended to `vllm serve`, e.g.
#              "--tensor-parallel-size 2 --gpu-memory-utilization 0.9".

COMPRESS_MODEL="${COMPRESS_MODEL:-${1:-Qwen/Qwen2.5-0.5B-Instruct}}"
INFER_MODEL="${INFER_MODEL:-$COMPRESS_MODEL}"
SERVED_MODEL="${SERVED_MODEL:-$(basename "$INFER_MODEL")}"
DATA_ROOT="${DATA_ROOT:-data}"
OUT_DIR="${OUT_DIR:-runs/full}"
DATASET="${DATASET:-narrativeqa}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
BASE_URL="${BASE_URL:-http://localhost:${PORT}/v1}"

mkdir -p "$OUT_DIR"

if [[ "${START_VLLM:-0}" == "1" ]]; then
  vllm serve "$INFER_MODEL" \
    --served-model-name "$SERVED_MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    ${VLLM_ARGS:-} > "$OUT_DIR/vllm.log" 2>&1 &
  VLLM_PID=$!
  trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT
  echo "Waiting for vLLM at $BASE_URL ..."
  python - <<PY
import time
from openai import OpenAI
client = OpenAI(api_key="EMPTY", base_url="$BASE_URL")
for _ in range(180):
    try:
        client.models.list()
        raise SystemExit(0)
    except Exception:
        time.sleep(2)
raise SystemExit("vLLM server did not become ready")
PY
else
  echo "Using existing vLLM server at $BASE_URL"
fi

python -m dapc.run_longbench_compress \
  --model "$COMPRESS_MODEL" \
  --data-root "$DATA_ROOT" \
  --dataset "$DATASET" \
  --limit "${LIMIT:-20}" \
  --chunk-size "${CHUNK_SIZE:-1024}" \
  --target-len "${TARGET_LEN:-2000}" \
  --alpha "${ALPHA:-1.0}" \
  --query-attn-type "${QUERY_ATTN_TYPE:-mean}" \
  --budget-policy "${BUDGET_POLICY:-chunk}" \
  --device-map "${DEVICE_MAP:-auto}" \
  --torch-dtype "${TORCH_DTYPE:-auto}" \
  --out "$OUT_DIR/${DATASET}_compressed.jsonl"

python -m dapc.run_vllm_infer \
  --compressed "$OUT_DIR/${DATASET}_compressed.jsonl" \
  --dataset "$DATASET" \
  --base-url "$BASE_URL" \
  --served-model "$SERVED_MODEL" \
  --workers "${WORKERS:-4}" \
  --out "$OUT_DIR/${DATASET}_preds.jsonl"

python -m dapc.run_eval \
  --pred "$OUT_DIR/${DATASET}_preds.jsonl" \
  --dataset "$DATASET" \
  --out "$OUT_DIR/${DATASET}_score.json"

echo "Full pipeline done. Outputs are under $OUT_DIR/"
