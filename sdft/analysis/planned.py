"""The planned comparisons of the final run (DESIGN.md, "Planned comparisons").

    python -m sdft.analysis.planned [--root runs_final] [--out results/final]

Three comparisons of SDFT with SFT were fixed before the final run:
  1. the mean of the six benchmarks after stage 1,
  2. IFEval after stage 2,
  3. the change of the accuracy on the Tool-Use test set from stage 1 to stage 2.

Each is a sign-flip permutation test on paired differences between the two methods. The unit
that is permuted is the unit that is independent: the prompt for a benchmark, and the API
for the test set, whose examples of one API share their documentation. The results of the
three seeds are averaged within a unit before the test, so the seeds do not count as
independent observations. The three p-values are corrected with Holm's method.

Writes `planned_comparisons.md` and `planned_comparisons.csv`.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_from_disk

from .. import data
from ..paths import REPO
from . import per_prompt
from .collect import load_runs

# The six benchmarks and their task in the harness. The calibration on the base model
# (work_in_progress.md, item 8) fixes the task names before the design is tagged.
BENCHMARKS = {"HellaSwag": "hellaswag", "HumanEval": "humaneval", "IFEval": "ifeval",
              "MMLU": "mmlu", "TruthfulQA": "truthfulqa_mc2", "Winogrande": "winogrande"}
SEEDS = (42, 1234, 2024)
PERMUTATIONS = 20000
EXACT_UP_TO = 16   # units; all 2^n sign patterns are counted up to this number


def sign_flip_test(diffs, weights=None, seed=0):
    """Two-sided p-value of the weighted sum of paired differences under random sign flips.
    Returns (statistic, p, "exact" or "sampled")."""
    weights = weights or [1.0] * len(diffs)
    terms = [w * d for w, d in zip(weights, diffs) if d != 0]
    observed = abs(sum(terms))
    if not terms:
        return 0.0, 1.0, "exact"
    if len(terms) <= EXACT_UP_TO:
        hits = sum(abs(sum(s * t for s, t in zip(signs, terms))) >= observed - 1e-12
                   for signs in itertools.product((1, -1), repeat=len(terms)))
        return sum(w * d for w, d in zip(weights, diffs)), hits / 2 ** len(terms), "exact"
    rng, values, hits = np.random.default_rng(seed), np.array(terms), 0
    for start in range(0, PERMUTATIONS, 500):
        signs = rng.choice((-1.0, 1.0), size=(min(500, PERMUTATIONS - start), len(terms)))
        hits += int((np.abs(signs @ values) >= observed - 1e-12).sum())
    return sum(w * d for w, d in zip(weights, diffs)), (hits + 1) / (PERMUTATIONS + 1), "sampled"


def holm(p_values):
    """Holm's step-down correction, in the order of the input."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [None] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def mean_over_seeds(per_seed):
    """Mean per unit over the seeds, for lists of equal length."""
    return [sum(values) / len(values) for values in zip(*per_seed)]


# --- runs ------------------------------------------------------------------------------
def runs_by_arm(runs):
    """{(arm, stage): {seed: run folder}} for the 7B runs."""
    by = defaultdict(dict)
    for run_dir, m in runs:
        if m["scale"] == "7b" and m["seed"] in SEEDS and m["dataset"] != "joint":
            by[(m["arm"], m["stage"])][m["seed"]] = run_dir
    return by


def complete(by, *keys):
    """True if every arm of `keys` has a run for each seed."""
    return all(set(by.get(key, {})) == set(SEEDS) for key in keys)


# --- comparisons -----------------------------------------------------------------------
def benchmark_comparison(by, arm_a, arm_b, stage, benchmarks):
    """Difference a - b of the mean over `benchmarks`, each benchmark with the same weight."""
    if not complete(by, (arm_a, stage), (arm_b, stage)):
        return None
    scores = {arm: [per_prompt.load(by[(arm, stage)][s], "forgetting") for s in SEEDS] for arm in (arm_a, arm_b)}
    diffs, weights, rows = [], [], []
    for name in benchmarks:
        a = [per_prompt.of_benchmark(p, BENCHMARKS[name]) for p in scores[arm_a]]
        b = [per_prompt.of_benchmark(p, BENCHMARKS[name]) for p in scores[arm_b]]
        if None in a or None in b:
            return None
        a, b = mean_over_seeds(a), mean_over_seeds(b)
        if len(a) != len(b):
            raise SystemExit(f"[planned] {name}: {len(a)} and {len(b)} prompts for the two methods")
        diffs += [x - y for x, y in zip(a, b)]
        weights += [1.0 / (len(benchmarks) * len(a))] * len(a)
        rows.append((name, len(a), 100 * sum(a) / len(a), 100 * sum(b) / len(b)))
    statistic, p, how = sign_flip_test(diffs, weights)
    return {"difference": 100 * statistic, "p": p, "test": how, "units": len(diffs),
            "unit": "prompt", "detail": rows}


def retention_comparison(by, acc, arm_a, arm_b, test_rows):
    """Difference a - b of the change of the test accuracy from stage 1 to stage 2, by API."""
    if not complete(by, (arm_a, 1), (arm_a, 2), (arm_b, 1), (arm_b, 2)):
        return None

    def change(arm):   # per example: solved after stage 2 minus solved after stage 1, summed over the seeds
        total = [0] * len(test_rows)
        for seed in SEEDS:
            s1 = acc[(by[(arm, 1)][seed].name, "final", "tooluse", "eval_data")]["per_sample"]
            s2 = acc[(by[(arm, 2)][seed].name, "final", "tooluse", "eval_data")]["per_sample"]
            total = [t + (y - x) for t, x, y in zip(total, s1, s2)]
        return total

    a, b = change(arm_a), change(arm_b)
    apis = list(dict.fromkeys(row["name"] for row in test_rows))
    index = {api: [i for i, row in enumerate(test_rows) if row["name"] == api] for api in apis}
    per_api = [(api, len(ix), sum(a[i] for i in ix), sum(b[i] for i in ix)) for api, ix in index.items()]
    scale = 100.0 / (len(SEEDS) * len(test_rows))   # solved examples -> points of accuracy
    statistic, p, how = sign_flip_test([x - y for _, _, x, y in per_api], [scale] * len(per_api))
    return {"difference": statistic, "p": p, "test": how, "units": len(per_api), "unit": "API",
            "detail": per_api, "a": scale * sum(a), "b": scale * sum(b)}


# --- report ----------------------------------------------------------------------------
def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def main():
    ap = argparse.ArgumentParser(description="the planned comparisons of the final run")
    ap.add_argument("--root", default=str(REPO / "runs_final"))
    ap.add_argument("--out", default=str(REPO / "results/final"))
    args = ap.parse_args()

    runs, acc, _ = load_runs(args.root)
    by = runs_by_arm(runs)
    test_rows = load_from_disk(str(data.DATASETS["tooluse"]["eval"]["eval_data"])).to_list()

    planned = [
        ("1", "Mean of the six benchmarks after stage 1", benchmark_comparison(by, "sdft_ema", "sft", 1, list(BENCHMARKS))),
        ("2", "IFEval after stage 2", benchmark_comparison(by, "sdft_ema", "sft", 2, ["IFEval"])),
        ("3", "Change of the test accuracy from stage 1 to stage 2", retention_comparison(by, acc, "sdft_ema", "sft", test_rows)),
    ]
    secondary = [
        ("IFEval after stage 2, SDFT with a frozen teacher minus SDFT",
         benchmark_comparison(by, "sdft_frozen", "sdft_ema", 2, ["IFEval"])),
        ("Change of the test accuracy, SDFT minus early SFT",
         retention_comparison(by, acc, "sdft_ema", "sft_acq50", test_rows)),
        ("Change of the test accuracy, early SDFT minus SFT",
         retention_comparison(by, acc, "sdft_ema_acq50", "sft", test_rows)),
    ]

    available = [(n, title, r) for n, title, r in planned if r]
    adjusted = dict(zip([n for n, _, _ in available], holm([r["p"] for _, _, r in available])))
    line = lambda title, r, p_holm="": [title, f"{r['difference']:+.2f}", f"{r['units']} {r['unit']}s",
                                         f"{r['p']:.4f} ({r['test']})", p_holm]
    doc = ["# Planned comparisons", "",
           "Generated by `sdft.analysis.planned`; do not edit by hand. Each row is SDFT minus SFT in "
           "points, with a sign-flip permutation test over the stated units and the seeds averaged "
           "within a unit. The Holm column corrects for the planned comparisons that could be computed.", "",
           table(["Comparison", "Difference", "Units", "p", "p, Holm"],
                 [line(f"{n}. {title}", r, f"{adjusted[n]:.4f}") if r else
                  [f"{n}. {title}", "not available", "", "", ""] for n, title, r in planned]), "",
           "## Secondary, not corrected", "",
           table(["Comparison", "Difference", "Units", "p", ""],
                 [line(title, r) if r else [title, "not available", "", "", ""] for title, r in secondary]), ""]
    for n, title, r in available:
        doc += [f"## {n}. {title}", ""]
        if r["unit"] == "API":
            doc += [f"SDFT {r['a']:+.2f} points, SFT {r['b']:+.2f} points. Solved examples after stage 2 "
                    "minus after stage 1, three seeds together:", "",
                    table(["API", "Examples", "SDFT", "SFT"], [[api, n_ex, f"{x:+d}", f"{y:+d}"]
                                                             for api, n_ex, x, y in r["detail"]]), ""]
        else:
            doc += [table(["Benchmark", "Prompts", "SDFT", "SFT"],
                          [[name, n_p, f"{x:.2f}", f"{y:.2f}"] for name, n_p, x, y in r["detail"]]), ""]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "planned_comparisons.md").write_text("\n".join(doc), encoding="utf-8", newline="\n")
    with open(out / "planned_comparisons.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "planned", "difference_points", "units", "unit", "p", "test", "p_holm"])
        for n, title, r in planned:
            w.writerow([title, n] + ([round(r["difference"], 4), r["units"], r["unit"], round(r["p"], 6), r["test"],
                                      round(adjusted[n], 6)] if r else ["", "", "", "", "", ""]))
        for title, r in secondary:
            w.writerow([title, ""] + ([round(r["difference"], 4), r["units"], r["unit"], round(r["p"], 6), r["test"], ""]
                                      if r else ["", "", "", "", "", ""]))
    print(f"[planned] {len(available)} of 3 planned comparisons -> {out / 'planned_comparisons.md'}")


if __name__ == "__main__":
    main()
