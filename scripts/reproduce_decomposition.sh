#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
"${PYTHON:-python3}" -m experiments.decomposition --model "${MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
  --work "${WORK:-runs/calibration}" --out "${OUT:-runs/decomposition}" "$@"
