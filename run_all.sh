#!/usr/bin/env bash
# The final run: every configuration of the thesis on one GPU, in the order that the stages
# need. Finished steps are skipped, so the script can be started again after an interruption.
#
#   ./run_all.sh preflight         # dry run of every training config, no GPU needed
#   GPU=0 ./run_all.sh run         # under tmux or nohup; the log goes to logs/
#   ./run_all.sh tables [records]  # every table and figure, from $OUT or from exported records
#
# Seven configurations, each with every seed:
#   SFT, SDFT, SDFT with a frozen teacher     stage 1 (Tool-Use) and stage 2 (Science)
#   early SFT, early SDFT (acq50)             the SFT and the SDFT run after 50 steps, then stage 2
#   teacher-sampled distillation              stage 1
#   joint SFT                                 one stage on both tasks
#
# Every run is written to $OUT (runs_final). The pilot runs in runs/ are not touched. `run`
# starts only from the commit with the tag $TAG and with no uncommitted change.
# SEEDS defaults to the seeds of the thesis. Set HF_HOME and WANDB_API_KEY before a run.

set -uo pipefail   # no -e: one failed step must not stop the others
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

GPU="${GPU:-}"
SEEDS="${SEEDS:-42 1234 2024}"
OUT="${OUT:-runs_final}"          # output root of the final run
TABLES="${TABLES:-results/final}" # tables, figures and exported records of the final run
TAG="${TAG:-final-design}"        # tag of the frozen design
EARLY_STEP=50                     # the early controls are the stage-1 runs after this step
MIN_FREE_MIB="${MIN_FREE_MIB:-40000}"
PY="${PYTHON:-.venv/bin/python}"
E=configs/experiments
FG=(--mode forgetting --set eval.forgetting.enabled=true)
FAILED=()

# run.sh loops over SEEDS itself when it trains. Every call here sets its own seed, so SEEDS
# is cleared. Otherwise each training would run once per seed into the same folder.
r() {
  echo "  + GPU=$GPU ./run.sh $* --set runtime.output_root=$OUT"
  if ! GPU="$GPU" SEEDS='' ./run.sh "$@" --set "runtime.output_root=$OUT"; then
    FAILED+=("$*"); echo "  [FAIL] $*"
  fi
}

# seedset seed42 | seedset acq50_seed42
seedset() { echo "--set train.seed=${1##*seed} --set experiment.tag=$1"; }

# A step counts as finished only by the file that it writes last. Its folder exists long
# before, so a folder says nothing after a crash.
trained()  { [ -f "$1/lora_adapter/adapter_config.json" ]; }
acc_done() { [ -f "$1/eval_results.json" ]; }
fg_done()  { [ -f "$1/DONE" ]; }

gpu_guard() {
  [ -n "$GPU" ] || { echo "[all] set GPU=<id>" >&2; exit 2; }
  command -v nvidia-smi >/dev/null || return 0
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null || echo 999999)
  if [ "$free" -lt "$MIN_FREE_MIB" ]; then
    echo "[all] GPU $GPU has only ${free} MiB free (< ${MIN_FREE_MIB}). Choose another GPU." >&2
    exit 1
  fi
}

code_guard() {   # the final run starts from the tagged design, and nothing else is in $OUT
  local at; at=$(git describe --tags --exact-match HEAD 2>/dev/null || true)
  if [ "$at" != "$TAG" ] && [ -z "${ALLOW_UNTAGGED:-}" ]; then
    echo "[all] HEAD is not the tag '$TAG' (found: '${at:-no tag}'). Check out the tag first." >&2
    exit 1
  fi
  if [ -n "$(git status --porcelain -- sdft configs data run.sh run_all.sh pyproject.toml requirements.txt)" ]; then
    echo "[all] uncommitted changes to code, configs or data. Commit them first." >&2
    exit 1
  fi
}

base_model() {   # accuracy on every set, accuracy with the demonstration in the prompt, benchmarks
  local cfg="$E/sft_lora_7b_tooluse_s1.yaml" d="$OUT/sft_lora_7b_tooluse_s1"
  echo "[all] === base model ==="
  acc_done "$d/eval/base_anchor/tooluse_holdout"   || r eval "$cfg" --base
  acc_done "$d/eval/base_anchor/science_eval_data" || r eval "$cfg" --base --set data.dataset=science --set 'eval.sets=[eval_data]'
  acc_done "$d/eval/ceiling/tooluse_holdout"       || r eval "$cfg" --base --set eval.teacher_ceiling=true --set 'eval.sets=[holdout]'
  fg_done "$d/eval/forgetting_base"                || r eval "$cfg" --base "${FG[@]}"
}

stage1() {   # stage1 <config name> <tag>: train on Tool-Use, evaluate, run the benchmarks
  local cfg="$E/$1.yaml" d="$OUT/$1_$2"; local tag; tag=$(seedset "$2")
  echo "[all] === $1 $2 ==="
  trained "$d" || r train "$cfg" $tag
  trained "$d" || return 1
  acc_done "$d/eval/final/tooluse_holdout" || r eval "$cfg" $tag
  fg_done "$d/eval/forgetting"             || r eval "$cfg" $tag "${FG[@]}"
}

stage2() {   # stage2 <sft_lora|sdft_ema_lora|sdft_frozen_lora> <tag>: continue on Science, evaluate both tasks
  local cfg="$E/$1_7b_science_s2.yaml" s1d="$OUT/$1_7b_tooluse_s1_$2" d="$OUT/$1_7b_science_s2_$2"
  local tag; tag=$(seedset "$2")
  echo "[all] === $1 stage 2 $2 ==="
  trained "$s1d" || { FAILED+=("stage2 $1 $2"); echo "  [FAIL] no stage-1 adapter in $s1d"; return 1; }
  trained "$d" || r train "$cfg" $tag --set data.init_adapter="$s1d/lora_adapter"
  trained "$d" || return 1
  acc_done "$d/eval/final/science_eval_data" || r eval "$cfg" $tag
  acc_done "$d/eval/final/tooluse_holdout"   || r eval "$cfg" $tag --set data.dataset=tooluse --set 'eval.sets=[holdout]'
  acc_done "$d/eval/final/tooluse_eval_data" || r eval "$cfg" $tag --set data.dataset=tooluse --set 'eval.sets=[eval_data]' --set eval.checkpoint_curve=false
  fg_done "$d/eval/forgetting"               || r eval "$cfg" $tag "${FG[@]}"
}

early() {   # early <sft_lora|sdft_ema_lora> <seed>: the stage-1 run after $EARLY_STEP steps becomes a run of its own
  local name="$1_7b_tooluse_s1"
  local src="$OUT/${name}_seed$2" d="$OUT/${name}_acq50_seed$2"
  echo "[all] === early $1 seed$2 ==="
  if ! trained "$d"; then
    if [ ! -f "$src/checkpoint-$EARLY_STEP/adapter_config.json" ] || ! acc_done "$src/eval/step$EARLY_STEP/tooluse_holdout"; then
      FAILED+=("early $1 $2"); echo "  [FAIL] $src has no checkpoint-$EARLY_STEP or no evaluation of it"; return 1
    fi
    mkdir -p "$d/eval"
    cp -r "$src/checkpoint-$EARLY_STEP" "$d/lora_adapter"
    cp -r "$src/eval/step$EARLY_STEP" "$d/eval/final"
    cp "$src/resolved_config.yaml" "$d/resolved_config.yaml"
  fi
  fg_done "$d/eval/forgetting" || r eval "$E/$name.yaml" $(seedset "acq50_seed$2") "${FG[@]}"
}

joint() {   # joint <seed>: one SFT run on both tasks, evaluated on each
  local cfg="$E/sft_lora_7b_joint_s1.yaml" d="$OUT/sft_lora_7b_joint_s1_seed$1"; local tag; tag=$(seedset "seed$1")
  echo "[all] === joint SFT seed$1 ==="
  trained "$d" || r train "$cfg" $tag
  trained "$d" || return 1
  acc_done "$d/eval/final/tooluse_holdout"   || r eval "$cfg" $tag --set data.dataset=tooluse
  acc_done "$d/eval/final/science_eval_data" || r eval "$cfg" $tag --set data.dataset=science --set 'eval.sets=[eval_data]'
  fg_done "$d/eval/forgetting"               || r eval "$cfg" $tag "${FG[@]}"
}

tables() {   # tables [records]: every table and figure of the final run, with one command
  local root="${1:-$OUT}"
  [ -d "$root" ] || root="$TABLES/records"
  echo "[all] === tables from $root -> $TABLES ==="
  if [ "$root" = "$OUT" ]; then   # on the training machine: reduce the samples of the harness, export the records
    "$PY" -m sdft.analysis.per_prompt --root "$OUT" || return 1
    rm -rf "$TABLES/records"
    "$PY" -m sdft.analysis.export_runs --root "$OUT" --out "$TABLES/records" || return 1
  fi
  "$PY" -m sdft.analysis.collect --root "$root" --out "$TABLES" --strict || return 1
  "$PY" -m sdft.analysis.stats   --root "$root" --out "$TABLES"
  "$PY" -m sdft.analysis.planned --root "$root" --out "$TABLES"
  "$PY" -m sdft.analysis.audit   --root "$root" --answers "$root" --out "$TABLES"
  # The distance of an adapter from the base model needs the weights, which exist in $OUT only.
  [ "$root" != "$OUT" ] || "$PY" -m sdft.analysis.update_norm --glob "$OUT/*/*" --csv "$TABLES/adapter_distance.csv" || true
  "$PY" -m sdft.analysis.figures --analysis "$TABLES"
  "$PY" -m sdft.analysis.summary --analysis "$TABLES" --wandb "$TABLES/wandb/runs_index.json"
}

preflight() {
  local name
  for name in sft_lora sdft_ema_lora sdft_frozen_lora; do
    ./run.sh train "$E/${name}_7b_tooluse_s1.yaml" --dry_run || true
    ./run.sh train "$E/${name}_7b_science_s2.yaml" --dry_run --set retention_gate.enabled=false || true
  done
  ./run.sh train "$E/online_sft_lora_7b_tooluse_s1.yaml" --dry_run || true
  ./run.sh train "$E/sft_lora_7b_joint_s1.yaml" --dry_run || true
}

run_all() {
  gpu_guard
  code_guard
  base_model
  local s method
  for s in $SEEDS; do      # the two methods of the paper first
    stage1 sft_lora_7b_tooluse_s1 "seed$s"      && stage2 sft_lora "seed$s"
    stage1 sdft_ema_lora_7b_tooluse_s1 "seed$s" && stage2 sdft_ema_lora "seed$s"
  done
  for s in $SEEDS; do
    stage1 sdft_frozen_lora_7b_tooluse_s1 "seed$s" && stage2 sdft_frozen_lora "seed$s"
  done
  for s in $SEEDS; do
    for method in sft_lora sdft_ema_lora; do
      early "$method" "$s" && stage2 "$method" "acq50_seed$s"
    done
  done
  for s in $SEEDS; do
    stage1 online_sft_lora_7b_tooluse_s1 "seed$s"
    joint "$s"
  done
  tables
  echo "[all] done. failed steps: ${#FAILED[@]}"
  for f in ${FAILED[@]+"${FAILED[@]}"}; do echo "   - $f"; done
}

# The tests source this file to call its functions. Nothing below runs in that case.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  mkdir -p logs
  LOG="logs/all_$(date +%Y%m%d_%H%M%S).log"
  exec > >(tee -a "$LOG") 2>&1
  echo "[all] GPU=${GPU:-none} SEEDS='$SEEDS' OUT=$OUT log=$LOG"
  case "${1:-run}" in
    preflight) preflight ;;
    run)       run_all ;;
    tables)    tables "${2:-}" ;;
    *) echo "usage: [GPU=<id>] [SEEDS='42 ...'] $0 {preflight|run|tables [records]}" >&2; exit 2 ;;
  esac
fi
