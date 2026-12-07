#!/usr/bin/env bash
# Run every configuration of the thesis (Table 1) on one GPU, in the order that the stages
# need. Finished steps are skipped, so the script can be started again after an interruption.
#
#   GPU=0 ./run_all.sh preflight     # dry run of every stage-1 config, no GPU needed
#   GPU=0 ./run_all.sh run           # under tmux or nohup; the log goes to logs/
#
#   SFT, SDFT                         every seed, stage 1 and stage 2
#   early-stopped SFT (acq50)         every seed: the SFT run after 50 steps, then stage 2
#   SDFT with frozen teacher,         first seed, stage 1
#   teacher-sampled distillation
#   joint SFT                         first seed
#
# SEEDS defaults to the seeds of the thesis. Set HF_HOME and WANDB_API_KEY before a run.

set -uo pipefail   # no -e: one failed step must not stop the others
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

GPU="${GPU:?set GPU=<id>}"
SEEDS="${SEEDS:-42 1234 2024}"
MIN_FREE_MIB="${MIN_FREE_MIB:-40000}"
PY="${PYTHON:-.venv/bin/python}"
E=configs/experiments
FG=(--mode forgetting --set eval.forgetting.enabled=true)
FAILED=()

# run.sh loops over SEEDS itself when it trains. Every call here sets its own seed, so SEEDS
# is cleared. Otherwise each training would run once per seed into the same folder.
r() { echo "  + GPU=$GPU ./run.sh $*"; if ! GPU="$GPU" SEEDS='' ./run.sh "$@"; then FAILED+=("$*"); echo "  [FAIL] $*"; fi; }

# seedset seed42 | seedset acq50_seed42
seedset() { echo "--set train.seed=${1##*seed} --set experiment.tag=$1"; }

# The benchmark run creates its folder long before it finishes. Only a results file counts.
fg_done() { [ -n "$(find "$1" -name 'results*.json' 2>/dev/null | head -1)" ]; }

gpu_guard() {
  command -v nvidia-smi >/dev/null || return 0
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null || echo 999999)
  if [ "$free" -lt "$MIN_FREE_MIB" ]; then
    echo "[all] GPU $GPU has only ${free} MiB free (< ${MIN_FREE_MIB}). Choose another GPU." >&2
    exit 1
  fi
}

base_model() {   # accuracy, accuracy with the demonstration in the prompt, benchmarks
  local cfg="$E/sft_lora_7b_tooluse_s1.yaml" d="runs/sft_lora_7b_tooluse_s1"
  echo "[all] === base model ==="
  [ -d "$d/eval/base_anchor" ]      || r eval "$cfg" --base
  [ -d "$d/eval/ceiling" ]          || r eval "$cfg" --base --set eval.teacher_ceiling=true --set 'eval.sets=[holdout]'
  fg_done "$d/eval/forgetting_base" || r eval "$cfg" --base "${FG[@]}"
}

stage1() {   # stage1 <config name> <tag>: train on Tool-Use, evaluate, run the benchmarks
  local cfg="$E/$1.yaml" d="runs/$1_$2"; local tag; tag=$(seedset "$2")
  echo "[all] === $1 $2 ==="
  [ -f "$d/lora_adapter/adapter_config.json" ] || r train "$cfg" $tag
  [ -d "$d/eval/final" ]       || r eval "$cfg" $tag
  fg_done "$d/eval/forgetting" || r eval "$cfg" $tag "${FG[@]}"
}

stage2() {   # stage2 <sft_lora|sdft_ema_lora> <tag>: continue on Science, evaluate both tasks
  local cfg="$E/$1_7b_science_s2.yaml" s1d="runs/$1_7b_tooluse_s1_$2" d="runs/$1_7b_science_s2_$2"
  local tag; tag=$(seedset "$2")
  echo "[all] === $1 stage 2 $2 ==="
  [ -f "$d/lora_adapter/adapter_config.json" ] || r train "$cfg" $tag --set data.init_adapter="$s1d/lora_adapter"
  [ -d "$d/eval/final/science_eval_data" ] || r eval "$cfg" $tag
  [ -d "$d/eval/final/tooluse_holdout" ]   || r eval "$cfg" $tag --set data.dataset=tooluse --set 'eval.sets=[holdout]'
  [ -d "$d/eval/final/tooluse_eval_data" ] || r eval "$cfg" $tag --set data.dataset=tooluse --set 'eval.sets=[eval_data]' --set eval.checkpoint_curve=false
  fg_done "$d/eval/forgetting" || r eval "$cfg" $tag "${FG[@]}"
}

early_stop() {   # early_stop <seed>: the SFT run after 50 of its 248 steps becomes a run of its own
  local src="runs/sft_lora_7b_tooluse_s1_seed$1" d="runs/sft_lora_7b_tooluse_s1_acq50_seed$1"
  echo "[all] === early-stopped SFT seed$1 ==="
  if [ ! -f "$d/lora_adapter/adapter_config.json" ]; then
    if [ ! -f "$src/checkpoint-50/adapter_config.json" ] || [ ! -d "$src/eval/step50" ]; then
      FAILED+=("early_stop $1"); echo "  [FAIL] $src has no checkpoint-50 or no evaluation of it"; return 1
    fi
    mkdir -p "$d/eval"
    cp -r "$src/checkpoint-50" "$d/lora_adapter"
    cp -r "$src/eval/step50" "$d/eval/final"
    cp "$src/resolved_config.yaml" "$d/resolved_config.yaml"
  fi
  fg_done "$d/eval/forgetting" || r eval "$E/sft_lora_7b_tooluse_s1.yaml" $(seedset "acq50_seed$1") "${FG[@]}"
}

joint() {   # joint <seed>: one SFT run on both tasks, evaluated on each
  local cfg="$E/sft_lora_7b_joint_s1.yaml" d="runs/sft_lora_7b_joint_s1_seed$1"; local tag; tag=$(seedset "seed$1")
  echo "[all] === joint SFT seed$1 ==="
  [ -f "$d/lora_adapter/adapter_config.json" ] || r train "$cfg" $tag
  [ -f "$d/lora_adapter/adapter_config.json" ] || return 0
  [ -d "$d/eval/final/tooluse_holdout" ]   || r eval "$cfg" $tag --set data.dataset=tooluse
  [ -d "$d/eval/final/science_eval_data" ] || r eval "$cfg" $tag --set data.dataset=science --set 'eval.sets=[eval_data]'
}

analyze() {   # tables, tests, update norms, figures and the summary page in results/
  echo "[all] === analysis ==="
  "$PY" -m sdft.analysis.collect
  "$PY" -m sdft.analysis.stats
  "$PY" -m sdft.analysis.update_norm --glob 'runs/*/*' --csv results/adapter_distance.csv || true
  "$PY" -m sdft.analysis.figures
  "$PY" -m sdft.analysis.summary
}

preflight() {
  for name in sft_lora sdft_ema_lora sdft_frozen_lora online_sft_lora; do
    ./run.sh train "$E/${name}_7b_tooluse_s1.yaml" --dry_run || true
  done
  ./run.sh train "$E/sft_lora_7b_joint_s1.yaml" --dry_run || true
}

run_all() {
  gpu_guard
  base_model
  local first=${SEEDS%% *}
  for s in $SEEDS; do
    for method in sft_lora sdft_ema_lora; do
      stage1 "${method}_7b_tooluse_s1" "seed$s"
      stage2 "$method" "seed$s"
    done
    early_stop "$s" && stage2 sft_lora "acq50_seed$s"
  done
  stage1 sdft_frozen_lora_7b_tooluse_s1 "seed$first"
  stage1 online_sft_lora_7b_tooluse_s1 "seed$first"
  joint "$first"
  analyze
  echo "[all] done. failed steps: ${#FAILED[@]}"
  for f in ${FAILED[@]+"${FAILED[@]}"}; do echo "   - $f"; done
}

# The tests source this file to call its functions. Nothing below runs in that case.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  mkdir -p logs
  LOG="logs/all_$(date +%Y%m%d_%H%M%S).log"
  exec > >(tee -a "$LOG") 2>&1
  echo "[all] GPU=$GPU SEEDS='$SEEDS' log=$LOG"
  case "${1:-run}" in
    preflight) preflight ;;
    run)       run_all ;;
    *) echo "usage: GPU=<id> [SEEDS='42 ...'] $0 {preflight|run}" >&2; exit 2 ;;
  esac
fi
