#!/usr/bin/env bash
# Run from the repository root. Use absolute paths for external inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
py="${PYTHON:-python3}"
reader="${READER_PYTHON:-$py}"
model="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
out="${OUT:-runs/calibration}"
strict=()
bootstrap=()
plot=()
if "$py" -c 'import matplotlib' 2>/dev/null; then
    plot+=(--plot-2k)
fi
if [[ "${STRICT:-0}" == 1 ]]; then strict+=(--strict); fi
if [[ "${BOOTSTRAP:-0}" == 1 ]]; then bootstrap+=(--bootstrap); fi

prepare() {
    "$py" -m experiments.calibration.prepare --data "${DATA:?Set DATA to the LongBench v1 zip or directory}" \
        --model "$model" --out "$out"
}
score_prompts() {
    "$py" -m experiments.calibration.quality both --work "$out" --model "$model" \
        --workers "${WORKERS:-2}" "${strict[@]}"
    "$py" -m experiments.calibration.reader --check-inputs --work "$out" "${strict[@]}"
}
answer() {
    "$reader" -m experiments.calibration.reader --work "$out" --model "$model" \
        --gpu-memory-utilization "${READER_MEMORY:-0.28}" "${strict[@]}"
    "$py" -m experiments.calibration.evaluate --work "$out"
}
measure() {
    "$py" -m experiments.calibration.timing --work "$out" --model "$model" \
        --repeats 3 --verify-qa
}
report() {
    "$py" -m experiments.calibration.report --work "$out" "${bootstrap[@]}" "${plot[@]}"
}
case "${1:-reference}" in
    reference) "$py" -m experiments.calibration.report --reference \
        --out "${OUT:-runs/reference/calibration}" "${bootstrap[@]}" "${plot[@]}" ;;
    prepare) prepare ;;
    score) score_prompts ;;
    read) answer ;;
    timing) measure ;;
    report) report ;;
    full) prepare; score_prompts; answer; report; measure; report ;;
    *)
        echo "Usage: bash $0 [reference|prepare|score|read|timing|report|full]" >&2
        exit 2 ;;
esac
