#!/usr/bin/env bash
# Offline by default. Full runs generate synthetic documents during compression.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
py="${PYTHON:-python3}"
reader="$py"
if [[ "${ENGINE:-hf}" == vllm ]]; then reader="${READER_PYTHON:-$py}"; fi
model="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
design="${DESIGN:-sweep}"
out="${OUT:-runs/dense-$design}"
corpus=(--design "$design" --contexts "${CONTEXTS:-50}" --pairs "${PAIRS:-50}" --seed "${SEED:-42}")
extra=()
if [[ "${ENTRY:-0}" == 1 ]]; then extra+=(--entry); fi
if [[ "${LEGACY_ATTN:-0}" == 1 ]]; then extra+=(--legacy-attn); fi
dense() { "$py" -m experiments.denseneedle "$1" --out "$out" "${@:2}"; }
summarize() {
    if "$py" -c 'import matplotlib' 2>/dev/null; then
        dense "$1"
    else
        echo "Matplotlib unavailable. Saving tables only." >&2
        dense "$1" --no-plot
    fi
}
compress() { dense compress --model "$model" "${corpus[@]}" "${extra[@]}"; }
answer() {
    "$reader" -m experiments.denseneedle read --out "$out" --model "$model" \
        --engine "${ENGINE:-hf}" --batch-size "${BATCH_SIZE:-8}" --seed "${SEED:-42}"
}
case "${1:-reference}" in
    reference)
        out="${OUT:-runs/reference/dense}"
        dense generate "${corpus[@]}"
        summarize archive ;;
    generate) dense generate "${corpus[@]}" ;;
    compress) compress ;;
    read) answer ;;
    report) summarize report ;;
    full) compress; answer; summarize report ;;
    *)
        echo "Usage: bash $0 [reference|generate|compress|read|report|full]" >&2
        exit 2 ;;
esac
