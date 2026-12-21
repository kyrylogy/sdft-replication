#!/usr/bin/env bash
# Train or evaluate one run from its config.
#
#   GPU=0 ./run.sh train configs/experiments/sdft_ema_lora_7b_tooluse_s1.yaml
#   GPU=0 ./run.sh eval  configs/experiments/sdft_ema_lora_7b_tooluse_s1.yaml
#   GPU=0 ./run.sh eval  <config> --base               # base model without an adapter
#   GPU=0 ./run.sh eval  <config> --mode forgetting --set eval.forgetting.enabled=true
#
# GPU=<id> or --gpu <id> selects the GPU. SEEDS="42 1234 2024" trains one run per seed,
# each in its own folder <output_root>/<name>_seed<N>. Every --set key=value is passed on.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PYTHON:-.venv/bin/python}"

export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
mkdir -p "$HF_HOME" 2>/dev/null || true

if [[ $# -lt 2 ]]; then
    echo "usage: [GPU=id] [SEEDS='42 ...'] ./run.sh <train|eval> <config.yaml> [--gpu id] [--set k=v ...] [eval flags]" >&2
    exit 2
fi
MODE="$1"; CONFIG="$2"; shift 2
case "$MODE" in train|eval) ;; *) echo "unknown mode: $MODE (train|eval)" >&2; exit 2 ;; esac

GPU="${GPU:-}"
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        *) PASS+=("$1"); shift ;;
    esac
done
if [[ -n "$GPU" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
    echo "[run] CUDA_VISIBLE_DEVICES=$GPU"
fi
[[ -x "$PY" ]] || { echo "python not found at $PY (set PYTHON=...)" >&2; exit 1; }

mkdir -p logs
LOG="logs/$(basename "${CONFIG%.yaml}")_${MODE}_$(date +%Y%m%d_%H%M%S).log"

run_one() {
    echo "[run] $MODE $CONFIG $*  -> $LOG"
    "$PY" -m "sdft.$MODE" --config "$CONFIG" "$@" 2>&1 | tee "$LOG"
}

if [[ "$MODE" == "train" && -n "${SEEDS:-}" ]]; then
    for s in $SEEDS; do
        run_one --set "train.seed=$s" --set "experiment.tag=seed$s" ${PASS[@]+"${PASS[@]}"}
    done
else
    run_one ${PASS[@]+"${PASS[@]}"}
fi
