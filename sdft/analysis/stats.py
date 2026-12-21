"""Results on single examples, descriptive (thesis, Sections 4.6 and 5.4).

    python -m sdft.analysis.stats [--root runs] [--out results]

For the Tool-Use holdout and test set:
  1. per run: accuracy after stage 1 and after stage 2 on the same examples, with the number
     of gained and forgotten examples,
  2. per pair of configurations: the difference of the change from stage 1 to stage 2,
  3. regression of backward transfer on the accuracy after stage 1, and the spread between
     the configurations after each stage.

This script computes no test. The examples of one API are not independent, so a test over
examples gives p-values that are too small. The tests of the final run are the planned
comparisons in `planned.py` (DESIGN.md, section 6). `perm_test` stays for notebook 6, which
shows the tests of the pilot.

Writes `final_stats.txt`.
"""
from __future__ import annotations

import argparse
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from ..paths import RESULTS, RUNS
from .collect import load_runs, mcnemar_exact

_lines = []


def emit(s=""):
    print(s)
    _lines.append(s)


def group_of(meta, run):
    """Arm identity incl. the acq50 control. collect.arm_key() now returns
    "sft_acq50" itself; only append the suffix if the meta predates that (never twice)."""
    arm = meta["arm"]
    return arm if arm.endswith("_acq50") or "acq50" not in run else arm + "_acq50"


def paired_bwt_items(s1, s2):
    """Per-item BWT contribution (s2_i - s1_i), None where either side ungradeable."""
    return [None if (a is None or b is None) else (b - a) for a, b in zip(s1, s2)]


def perm_test(diffs, iters=20000, seed=0):
    """Two-sided sign-flip permutation on paired per-item differences. Not called by `main`:
    it takes every example as an independent unit (see the module text)."""
    diffs = [d for d in diffs if d is not None]
    if not diffs:
        return None, 0
    obs = abs(st.mean(diffs))
    rng = random.Random(seed)
    hits = sum(1 for _ in range(iters)
               if abs(st.mean([d if rng.random() < 0.5 else -d for d in diffs])) >= obs - 1e-12)
    return (hits + 1) / (iters + 1), len(diffs)


def main():
    ap = argparse.ArgumentParser(description="Results on single examples -> final_stats.txt")
    ap.add_argument("--root", default=str(RUNS))
    ap.add_argument("--out", default=str(RESULTS), help="directory for final_stats.txt")
    args = ap.parse_args()
    runs, acc, _ = load_runs(args.root)

    # chains[group][seed] = {"s1": stage1_run, "s2": stage2_run}
    chains = defaultdict(dict)
    for run_dir, meta in runs:
        if meta["scale"] == "7b" and meta["stage"] == 2 and meta["dataset"] == "science" and meta["stage1_run"]:
            chains[group_of(meta, meta["run"])][meta["seed"]] = {"s1": meta["stage1_run"], "s2": meta["run"]}

    def per(run, eset):
        rec = acc.get((run, "final", "tooluse", eset))
        return rec["per_sample"] if rec else None

    emit(f"chains: " + ", ".join(f"{g}({len(s)} seeds)" for g, s in sorted(chains.items())))

    for eset in ["holdout", "eval_data"]:
        emit(f"\n================ tooluse/{eset} ================")

        # ---- 1. per chain: stage 1 against stage 2 on the same examples ----
        emit(f"{'group':14} {'seed':>5} {'n':>5} {'acc1':>7} {'acc2':>7} {'bwt':>8} {'0->1':>5} {'1->0':>5}")
        items = {}  # (group, seed) -> per-item BWT list, for the arm comparisons below
        for g in sorted(chains):
            for seed in sorted(chains[g]):
                c = chains[g][seed]
                s1, s2 = per(c["s1"], eset), per(c["s2"], eset)
                if s1 is None or s2 is None:
                    emit(f"{g:14} {seed:>5}  MISSING per-sample ({'s1' if s1 is None else 's2'})")
                    continue
                b01, c10, _, _ = mcnemar_exact(s1, s2)  # 0->1 gains, 1->0 losses
                graded = [(a, b) for a, b in zip(s1, s2) if a is not None and b is not None]
                a1 = st.mean(a for a, _ in graded)
                a2 = st.mean(b for _, b in graded)
                items[(g, seed)] = paired_bwt_items(s1, s2)
                emit(f"{g:14} {seed:>5} {len(graded):>5} {a1:>7.4f} {a2:>7.4f} {a2-a1:>+8.4f} {b01:>5} {c10:>5}")

        # ---- 2. difference of the change between two configurations, no test ----
        emit("\ndifference of the change from stage 1 to stage 2 (seeds pooled, no test; the tests")
        emit("are in planned_comparisons.md):")
        for ga, gb in [("sdft_ema", "sft"), ("sdft_ema", "sft_acq50"), ("sdft_ema_acq50", "sft"),
                       ("sdft_frozen", "sdft_ema"), ("sft", "sft_acq50")]:
            if ga not in chains or gb not in chains:
                continue
            diffs = []
            for seed in sorted(set(chains.get(ga, {})) & set(chains.get(gb, {}))):
                da, db = items.get((ga, seed)), items.get((gb, seed))
                if da is None or db is None:
                    continue
                diffs += [None if (x is None or y is None) else x - y for x, y in zip(da, db)]
            graded = [d for d in diffs if d is not None]
            if not graded:
                emit(f"  {ga} vs {gb}: no paired items")
            else:
                emit(f"  {ga:14} vs {gb:10}: mean_bwt_diff={st.mean(graded):+.4f}  n_item_pairs={len(graded)}")

        # ---- 3. attractor: BWT vs stage-1 accuracy across chains ----
        pts = []  # (stage1_acc, bwt, group, seed)
        for (g, seed), d in items.items():
            c = chains[g][seed]
            s1, s2 = per(c["s1"], eset), per(c["s2"], eset)
            graded = [(a, b) for a, b in zip(s1, s2) if a is not None and b is not None]
            a1 = st.mean(a for a, _ in graded)
            pts.append((a1, st.mean(b for _, b in graded) - a1, g, seed))
        if len(pts) >= 3:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            mx, my = st.mean(xs), st.mean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            slope = sxy / sxx if sxx else float("nan")
            r = sxy / (sxx ** 0.5 * sum((y - my) ** 2 for y in ys) ** 0.5) if sxx else float("nan")
            emit(f"\nattractor check across {len(pts)} chains: BWT = a + b*stage1_acc  ->  slope={slope:+.3f}  pearson_r={r:+.3f}")
            emit("  (slope near -1, strongly negative r  =>  BWT tracks starting altitude above a common")
            emit("   post-stage-2 level, not a method-specific protection)")
            by_stage = defaultdict(list)
            for a1, bwt, g, _ in pts:
                by_stage[g].append((a1, a1 + bwt))
            emit(f"  {'group':14} {'stage1_mean':>12} {'stage2_mean':>12}")
            g_means = {}
            for g, vals in sorted(by_stage.items()):
                m1, m2 = st.mean(v[0] for v in vals), st.mean(v[1] for v in vals)
                g_means[g] = (m1, m2)
                emit(f"  {g:14} {m1:>12.4f} {m2:>12.4f}")
            s1v, s2v = [m[0] for m in g_means.values()], [m[1] for m in g_means.values()]
            emit(f"  across-arm spread (max-min): stage1={max(s1v)-min(s1v):.4f}  stage2={max(s2v)-min(s2v):.4f}")

    out = Path(args.out) / "final_stats.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(_lines) + "\n", newline="\n")   # LF on every OS
    print(f"\n[write] {out}")


if __name__ == "__main__":
    main()
