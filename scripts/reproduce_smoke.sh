#!/usr/bin/env bash
set -euo pipefail

# DAPC paper lightweight smoke test.
#
# Common parameters:
#   MODEL: HF model id or local model path for DAPC scoring; can also be passed as $1.
#   DATA_ROOT: local LongBench/cache root; default data.
#   DATASET: LongBench dataset id; default narrativeqa. All LongBench ids are
#            listed in dapc/const.py as LONG_BENCH_DATASETS.
#   LIMIT: number of LongBench examples for the smoke compression run; default 4.
#   CHUNK_SIZE: context chunk size for DAPC scoring; default 1024.
#   TARGET_LEN: LongBench compressed token budget; default 2000.
#   TARGET_LEN_MQAR: MQAR compressed token budget; default 96.
#   ALPHA: DAPC contrast weight in score = pos - ALPHA * neg; default 1.0.
#   QUERY_ATTN_TYPE: suffix-token aggregation; options mean, max, last.
#   BUDGET_POLICY: token allocation; options chunk, global.
#   DEVICE_MAP: HuggingFace device_map; default auto.
#   TORCH_DTYPE: model dtype; options auto, float32, float16, bfloat16.

MODEL="${1:-${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}}"
DATA_ROOT="${DATA_ROOT:-data}"
DATASET="${DATASET:-narrativeqa}"
OUT_DIR="${OUT_DIR:-runs}"

mkdir -p "$OUT_DIR"

python -m dapc.run_mqar_observation \
  --model "$MODEL" \
  --records "${MQAR_RECORDS:-12}" \
  --pairs "${MQAR_PAIRS:-48}" \
  --target-len "${TARGET_LEN_MQAR:-96}" \
  --alpha "${ALPHA:-1.0}" \
  --query-attn-type "${QUERY_ATTN_TYPE:-mean}" \
  --device-map "${DEVICE_MAP:-auto}" \
  --torch-dtype "${TORCH_DTYPE:-auto}" \
  --out "$OUT_DIR/mqar_observation.json"

python -m dapc.run_longbench_compress \
  --model "$MODEL" \
  --data-root "$DATA_ROOT" \
  --dataset "$DATASET" \
  --limit "${LIMIT:-4}" \
  --chunk-size "${CHUNK_SIZE:-1024}" \
  --target-len "${TARGET_LEN:-2000}" \
  --alpha "${ALPHA:-1.0}" \
  --query-attn-type "${QUERY_ATTN_TYPE:-mean}" \
  --budget-policy "${BUDGET_POLICY:-chunk}" \
  --device-map "${DEVICE_MAP:-auto}" \
  --torch-dtype "${TORCH_DTYPE:-auto}" \
  --out "$OUT_DIR/longbench_${DATASET}_dapc.jsonl"

echo "Done. Outputs are under $OUT_DIR/"
