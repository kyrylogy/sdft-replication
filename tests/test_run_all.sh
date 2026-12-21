#!/usr/bin/env bash
# Regression tests for run_all.sh's resumability/skip logic -- no GPU, <1s.
# Sources the real run_all.sh (safe: its GPU-launching code is guarded behind
# `[[ "${BASH_SOURCE[0]}" == "${0}" ]]`, see the bottom of that file) so these
# tests exercise the exact functions the driver runs on the cluster,
# not a copy that can drift out of sync.
#
# Run: bash tests/test_run_all.sh

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PASS=0 FAIL=0
ok()   { PASS=$((PASS+1)); echo "  ok   - $1"; }
bad()  { FAIL=$((FAIL+1)); echo "  FAIL - $1"; }

# --- a step is finished only by the file that it writes last ---
# (A folder exists long before its step ends. After a crash a folder alone must not block
# the next start. The benchmark run has several harness commands, so a results file of one
# of them is not enough either: sdft/eval.py writes DONE after the last one.)
test_done_markers() {
  echo "[test_done_markers]"
  GPU=x SEEDS=42 source ./run_all.sh

  local d; d=$(mktemp -d)

  mkdir -p "$d/stale"; echo "x" > "$d/stale/resolved_config.yaml"
  if fg_done "$d/stale"; then bad "folder with a run record only should not be done"
  else ok "benchmarks: folder with a run record only is not done"; fi

  mkdir -p "$d/half/plain/modelhash"; echo "{}" > "$d/half/plain/modelhash/results_2026-01-01T00-00-00.json"
  if fg_done "$d/half"; then bad "results of one setting should not be done"
  else ok "benchmarks: results of one setting without DONE are not done"; fi

  echo "plain" > "$d/half/DONE"
  if fg_done "$d/half"; then ok "benchmarks: DONE marks a finished run"
  else bad "DONE should mark a finished run"; fi

  if fg_done "$d/does_not_exist"; then bad "missing folder should not be done"
  else ok "benchmarks: missing folder is not done"; fi

  mkdir -p "$d/acc"
  if acc_done "$d/acc"; then bad "empty accuracy folder should not be done"
  else ok "accuracy: empty folder is not done"; fi
  echo "{}" > "$d/acc/eval_results.json"
  if acc_done "$d/acc"; then ok "accuracy: eval_results.json marks a finished set"
  else bad "eval_results.json should mark a finished set"; fi

  mkdir -p "$d/run/lora_adapter"
  if trained "$d/run"; then bad "adapter folder without a config should not be trained"
  else ok "training: adapter folder without adapter_config.json is not trained"; fi

  rm -rf "$d"
}

# --- every call writes to the output root of the final run ---
test_r_sets_the_output_root() {
  echo "[test_r_sets_the_output_root]"
  local d; d=$(mktemp -d)
  cp run_all.sh "$d/run_all.sh"
  printf '#!/usr/bin/env bash\necho "$*" >> "$STUB_LOG"\n' > "$d/run.sh"; chmod +x "$d/run.sh"
  local log="$d/calls.log"; : > "$log"
  ( export STUB_LOG="$log" GPU=x; source "$d/run_all.sh"; r train fake_config.yaml )
  if grep -q -- "--set runtime.output_root=runs_final" "$log"; then ok "r() passes runtime.output_root=runs_final"
  else bad "r() did not pass the output root: $(cat "$log")"; fi
  rm -rf "$d"
}

# --- the final run refuses to start from an untagged commit ---
test_code_guard() {
  echo "[test_code_guard]"
  if ( GPU=x TAG=no-such-tag-for-the-test source ./run_all.sh; code_guard ) >/dev/null 2>&1; then
    bad "code_guard should stop when HEAD is not the tag"
  else ok "code_guard stops when HEAD is not the tag"; fi
}

# --- r(): must clear SEEDS before calling run.sh, or run.sh's own SEEDS loop ---
# (run.sh independently loops over $SEEDS for `train` mode. run_all.sh already
# seeds each call itself via --set train.seed=N; if SEEDS leaks through, every
# training step silently re-runs once per seed in $SEEDS -- ~3x GPU cost.)
#
# run_all.sh unconditionally `cd`s to its own directory on source, so the
# stub run.sh has to live NEXT TO a copy of run_all.sh, not just in a temp
# dir we cd into first -- otherwise the cd lands back in the real repo and
# the stub is never reached.
test_r_clears_seeds() {
  echo "[test_r_clears_seeds]"
  local d; d=$(mktemp -d)
  cp run_all.sh "$d/run_all.sh"
  cat > "$d/run.sh" <<'STUB'
#!/usr/bin/env bash
echo "SEEDS='${SEEDS:-<unset>}'" >> "$STUB_LOG"
exit 0
STUB
  chmod +x "$d/run.sh"
  local log="$d/calls.log"; : > "$log"

  ( export STUB_LOG="$log" SEEDS="42 1234 2024" GPU=x
    source "$d/run_all.sh"
    r train fake_config.yaml )

  local n; n=$(wc -l < "$log")
  if [ "$n" -ne 1 ]; then
    bad "r() should invoke run.sh exactly once regardless of outer SEEDS (got $n calls)"
  else
    ok "r() invokes run.sh exactly once"
  fi
  if grep -q "SEEDS='<unset>'" "$log"; then
    ok "r() clears SEEDS before calling run.sh (outer SEEDS='42 1234 2024' did not leak through)"
  else
    bad "r() leaked SEEDS into run.sh: $(cat "$log")"
  fi

  rm -rf "$d"
}

# --- sourcing must be side-effect-free (no logs/ dir, no stdout redirect) ---
# The driver's real dispatch (mkdir logs/, redirect stdout, run_all) is
# guarded behind `[[ "${BASH_SOURCE[0]}" == "${0}" ]]` so tests can source it
# safely -- confirm sourcing never creates a new log.
test_sourcing_has_no_side_effects() {
  echo "[test_sourcing_has_no_side_effects]"
  local before after
  before=$(find logs -name 'all_*.log' 2>/dev/null | wc -l)
  ( GPU=x SEEDS=42 source ./run_all.sh )
  after=$(find logs -name 'all_*.log' 2>/dev/null | wc -l)
  if [ "$before" -eq "$after" ]; then
    ok "sourcing run_all.sh does not create a new log"
  else
    bad "sourcing run_all.sh created a new log (before=$before after=$after) -- the source guard regressed"
  fi
}

test_done_markers
test_r_sets_the_output_root
test_code_guard
test_r_clears_seeds
test_sourcing_has_no_side_effects

echo
echo "== $PASS passed, $FAIL failed =="
[ "$FAIL" -eq 0 ]
