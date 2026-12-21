"""Audit of the Tool-Use results by class of example and by API, and of the answer formats.

    python -m sdft.analysis.audit [--root results/records] [--answers runs] [--out results]

Writes `AUDIT.md`. The tables by class and by API are built from the result of every example
in the run records. The sections on the scorer and on the Science answers also need the stored
answers (`eval_responses.json`), which exist in `runs/` only. They are left out without them.

The recorded results are those of the scorer that evaluated the run. For the pilot runs (tag
`pilot`) this scorer dropped every call whose arguments contain an object.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_from_disk

from .. import data
from ..labels import CLASSES, example_class
from ..paths import RESULTS, RUNS
from ..scoring import extract_calls, score_science, score_tooluse_strict
from .collect import load_runs

ARMS = {"sft": "SFT", "sft_acq50": "early-stopped SFT", "sdft_ema": "SDFT",
        "sdft_ema_acq50": "early-stopped SDFT",
        "sdft_frozen": "SDFT, frozen teacher", "online_sft": "teacher-sampled distillation",
        "sft_joint": "joint SFT"}
SETS = {"holdout": "holdout", "eval_data": "test set"}
BASE_RUN = "sft_lora_7b_tooluse_s1"   # the folder that holds the evaluations of the base model
_PILOT_CALL = re.compile(r"Action:\s*(\w+)\s*\n\s*Action Input:\s*(\{.*?\})", re.DOTALL)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def rows_of(path):
    return load_from_disk(str(path)).to_list()


def evaluated_rows(acc, eset, rows):
    """The rows of a set that the records cover. The pilot runs (tag `pilot`) were evaluated
    on the first 100 rows of the holdout, which was their whole holdout."""
    sizes = {len(rec["per_sample"]) for key, rec in acc.items()
             if key[2:] == ("tooluse", eset) and rec["per_sample"]}
    if not sizes:
        return rows
    if len(sizes) > 1 or max(sizes) > len(rows):
        raise SystemExit(f"[audit] the records of tooluse/{eset} have {sorted(sizes)} results, "
                         f"the set has {len(rows)} rows")
    return rows[:sizes.pop()]


def pct(k, n):
    return f"{100 * k / n:.1f}" if n else "–"


# --- runs ------------------------------------------------------------------------------
def groups(runs, acc):
    """{(arm, stage): {seed: run}} for the 7B runs that have a final Tool-Use evaluation, and
    {stage-2 run: stage-1 run}."""
    by, parent = defaultdict(dict), {}
    for _, m in runs:
        if m["scale"] != "7b" or (m["run"], "final", "tooluse", "holdout") not in acc:
            continue
        by[(m["arm"], m["stage"])][m["seed"]] = m["run"]
        if m["stage1_run"]:
            parent[m["run"]] = m["stage1_run"]
    return by, parent


def scores(acc, run, label, eset):
    rec = acc.get((run, label, "tooluse", eset))
    return rec["per_sample"] if rec else None


def evaluations(by, acc, eset):
    """[(row label, [result per example, one list per seed])] in the order of the tables."""
    out = [("base model", [scores(acc, BASE_RUN, "base_anchor", eset)]),
           ("base model with the demonstration", [scores(acc, BASE_RUN, "ceiling", eset)])]
    for arm, name in ARMS.items():
        for stage in (1, 2):
            runs = by.get((arm, stage), {})
            seeds = "" if len(runs) == 3 else f" ({len(runs)} seed)"
            out.append((f"{name}, stage {stage}{seeds}", [scores(acc, run, "final", eset) for run in runs.values()]))
    return [(label, [s for s in per_seed if s]) for label, per_seed in out if any(per_seed)]


# --- sections --------------------------------------------------------------------------
def classes_section(files):
    rows = []
    for name, examples in files.items():
        counts = Counter(example_class(r) for r in examples)
        rows.append([name, len(examples)] + [f"{counts[c]} ({pct(counts[c], len(examples))}%)" for c in CLASSES])
    return table(["File", "Examples"] + list(CLASSES.values()), rows)


def accuracy_by_class(by, acc, sets):
    parts = []
    for eset, name in SETS.items():
        classes = [example_class(r) for r in sets[eset]]
        n = Counter(classes)
        rows = []
        for label, per_seed in evaluations(by, acc, eset):
            solved = Counter(c for s in per_seed for c, x in zip(classes, s) if x)
            rows.append([label] + [pct(solved[c], n[c] * len(per_seed)) for c in CLASSES]
                        + [pct(sum(solved.values()), len(classes) * len(per_seed))])
        parts.append(f"**{name.capitalize()}**\n\n" + table(
            ["Model"] + [f"{CLASSES[c]} (n={n[c]})" for c in CLASSES] + [f"all (n={len(classes)})"], rows))
    return "\n\n".join(parts)


def changes_by_class(by, parent, acc, sets):
    """Forgotten: solved after stage 1 and not after stage 2. Gained: the reverse."""
    parts = []
    for eset, name in SETS.items():
        classes = [example_class(r) for r in sets[eset]]
        rows = []
        for arm, arm_name in ARMS.items():
            pairs = [(scores(acc, parent[run], "final", eset), scores(acc, run, "final", eset))
                     for run in by.get((arm, 2), {}).values() if run in parent]
            pairs = [(a, b) for a, b in pairs if a and b]
            if not pairs:
                continue
            cells = []
            for c in list(CLASSES) + [None]:
                keep = [i for i, k in enumerate(classes) if c in (None, k)]
                solved = sum(a[i] for a, _ in pairs for i in keep)
                forgot = sum(a[i] and not b[i] for a, b in pairs for i in keep)
                gained = sum(b[i] and not a[i] for a, b in pairs for i in keep)
                cells.append(f"−{forgot} of {solved}, +{gained} of {len(keep) * len(pairs) - solved}")
            rows.append([arm_name] + cells)
        parts.append(f"**{name.capitalize()}**\n\n" + table(["Model"] + list(CLASSES.values()) + ["all"], rows))
    return "\n\n".join(parts)


def by_api(by, parent, acc, test):
    """Solved test examples per API, three seeds together."""
    apis = list(dict.fromkeys(r["name"] for r in test))
    index = {api: [i for i, r in enumerate(test) if r["name"] == api] for api in apis}
    base = scores(acc, BASE_RUN, "base_anchor", "eval_data")
    total = {}
    for arm in ("sft", "sdft_ema"):
        for stage in (1, 2):
            per_seed = [scores(acc, run, "final", "eval_data") for run in by[(arm, stage)].values()]
            total[(arm, stage)] = {api: sum(s[i] for s in per_seed for i in ix) for api, ix in index.items()}
    rows, lead, bwt = [], Counter(), {"sft": Counter(), "sdft_ema": Counter()}
    sign = lambda x: "ahead" if x > 0 else "behind" if x < 0 else "equal"
    for api, ix in index.items():
        k = {key: total[key][api] for key in total}
        diff = k[("sdft_ema", 1)] - k[("sft", 1)]
        lead[sign(diff)] += 1
        for arm in bwt:
            bwt[arm][sign(k[(arm, 2)] - k[(arm, 1)])] += 1
        rows.append([api, len(ix), sum(base[i] for i in ix), 3 * len(ix), k[("sft", 1)], k[("sdft_ema", 1)],
                     f"{diff:+d}", k[("sft", 2)], k[("sdft_ema", 2)],
                     f"{k[('sft', 2)] - k[('sft', 1)]:+d}", f"{k[('sdft_ema', 2)] - k[('sdft_ema', 1)]:+d}"])
    s = {key: sum(v.values()) for key, v in total.items()}
    rows.append(["all", len(test), sum(base), 3 * len(test), s[("sft", 1)], s[("sdft_ema", 1)],
                 f"{s[('sdft_ema', 1)] - s[('sft', 1)]:+d}", s[("sft", 2)], s[("sdft_ema", 2)],
                 f"{s[('sft', 2)] - s[('sft', 1)]:+d}", f"{s[('sdft_ema', 2)] - s[('sdft_ema', 1)]:+d}"])
    text = table(["API", "Examples", "Base", "Of", "SFT, stage 1", "SDFT, stage 1", "SDFT − SFT",
                  "SFT, stage 2", "SDFT, stage 2", "Change SFT", "Change SDFT"], rows)
    counts = lambda c: f"{c['ahead']} ahead, {c['behind']} behind, {c['equal']} equal"
    text += (f"\n\nAfter stage 1, SDFT against SFT over the {len(apis)} APIs: {counts(lead)}. "
             f"From stage 1 to stage 2, SFT: {counts(bwt['sft'])}; SDFT: {counts(bwt['sdft_ema'])} "
             "(ahead means more solved examples after stage 2).")
    return text


def pilot_calls(text):
    calls = []
    for m in _PILOT_CALL.finditer(text):
        try:
            calls.append((m.group(1), json.loads(m.group(2))))
        except json.JSONDecodeError:
            continue
    return calls


def answers_of(root, run, label, name):
    path = Path(root) / run / "eval" / label / name / "eval_responses.json"
    return [a["response"] for a in json.loads(path.read_text())] if path.exists() else None


def scorer_section(files, by, acc, sets, answers_root):
    gold = lambda row: [(c["Action"], json.loads(c["Action_Input"])) for c in row["golden_answer"]]
    rejected = {name: [i for i, r in enumerate(rows) if pilot_calls(data.demonstration(r)[0]) != gold(r)]
                for name, rows in files.items()}
    text = "References that the scorer of the pilot rejects, because their arguments contain an object:\n\n"
    text += table(["File", "References", "Rejected"], [[n, len(files[n]), len(r)] for n, r in rejected.items()])

    with_demo = answers_of(answers_root, BASE_RUN, "ceiling", "tooluse_holdout")
    if with_demo:
        holdout = files["holdout"]
        text += ("\n\nThe base model with the demonstration in its prompt, on the rejected holdout references. "
                 "A rejection costs a point only where the model's calls equal the reference:\n\n")
        text += table(["Holdout example", "Reference calls", "Calls of the model", "Equal to the reference"],
                      [[i, len(holdout[i]["golden_answer"]),
                        len(extract_calls(with_demo[i])),
                        "yes" if score_tooluse_strict(with_demo[i], holdout[i]["golden_answer"]) else "no"]
                       for i in rejected["holdout"]])

    labels = dict.fromkeys(label for eset in SETS for label, _ in evaluations(by, acc, eset))
    recs, any_answers = [], False
    for label in labels:
        cells = [label]
        for eset in SETS:
            runs = runs_of(label, by, eset)
            recorded = repaired = n = 0
            for run, ckpt in runs:
                texts, stored = answers_of(answers_root, run, ckpt, f"tooluse_{eset}"), scores(acc, run, ckpt, eset)
                if not texts or not stored:
                    continue
                any_answers = True
                recorded += sum(stored)
                repaired += sum(score_tooluse_strict(t, r["golden_answer"]) for t, r in zip(texts, sets[eset]))
                n += len(stored)
            cells += [pct(recorded, n), pct(repaired, n)]
        recs.append(cells)
    if any_answers:
        text += "\n\nAccuracy as recorded and with the repaired scorer, in percent:\n\n"
        text += table(["Model", "Holdout, recorded", "Holdout, repaired", "Test set, recorded", "Test set, repaired"], recs)
    return text


def runs_of(label, by, eset):
    """[(run, evaluation folder)] behind a row label of `evaluations`."""
    if label == "base model":
        return [(BASE_RUN, "base_anchor")]
    if label == "base model with the demonstration":
        return [(BASE_RUN, "ceiling")]
    for arm, name in ARMS.items():
        for stage in (1, 2):
            if not label.startswith(f"{name}, stage {stage}"):
                continue
            if arm.endswith("_acq50") and stage == 1:   # an early-stopped run is step 50 of its stage-1 run
                return [(by[(arm.removesuffix("_acq50"), 1)][seed], "step50") for seed in by[(arm, stage)]]
            return [(run, "final") for run in by.get((arm, stage), {}).values()]
    return []


def science_section(runs, answers_root):
    """Form of the wrong Science answers. An answer counts only if the text inside its answer
    tags equals the reference letter."""
    test = rows_of(data.DATASETS["science"]["eval"]["eval_data"])
    per_arm = defaultdict(Counter)
    for _, m in runs:
        texts = answers_of(answers_root, m["run"], "final", "science_eval_data")
        if m["scale"] != "7b" or not texts:
            continue
        c = per_arm[m["arm"]]
        c["runs"] += 1
        for text, row in zip(texts, test):
            c["answers"] += 1
            if score_science(text, row["answer"]):
                c["correct"] += 1
                continue
            if "<answer>" not in text:
                letters = set(re.findall(r"answer is:?\s*\(?([ABCD])\b", text))
                c["no tags, names the right letter" if letters == {row["answer"]} else "no tags, no answer"] += 1
                continue
            inside = text.split("<answer>")[-1].split("</answer>")[0].strip()
            if inside in "ABCD" and len(inside) == 1:
                c["tags with another letter"] += 1
            else:
                first = re.match(r"\(?([ABCD])\b", inside)
                c["tags with other text, right letter" if first and first.group(1) == row["answer"]
                  else "tags with other text"] += 1
    if not per_arm:
        return None
    kinds = ["correct", "tags with another letter", "tags with other text, right letter",
             "tags with other text", "no tags, names the right letter", "no tags, no answer"]
    return table(["Model", "Runs", "Answers"] + kinds,
                 [[ARMS[arm], per_arm[arm]["runs"], per_arm[arm]["answers"]] + [per_arm[arm][k] for k in kinds]
                  for arm in ARMS if arm in per_arm])


def main():
    ap = argparse.ArgumentParser(description="run records -> AUDIT.md")
    ap.add_argument("--root", default=str(RESULTS / "records"), help="run records with the result of every example")
    ap.add_argument("--answers", default=str(RUNS), help="folder with the stored answers; optional")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    runs, acc, _ = load_runs(args.root)
    by, parent = groups(runs, acc)
    spec = data.DATASETS["tooluse"]
    sets = {name: evaluated_rows(acc, name, rows_of(path)) for name, path in spec["eval"].items()}
    files = {"training file": rows_of(spec["train"]), "holdout": sets["holdout"], "test set": sets["eval_data"]}

    doc = ["# Audit of the Tool-Use results", "",
           "Generated by `sdft.analysis.audit` from the run records; do not edit by hand. Accuracies are in "
           "percent and are the mean of the seeds. The results are those of the scorer that evaluated the run.", "",
           "## Classes of examples", "",
           "The rule is `sdft.labels.example_class`. The test for a value is literal.", "",
           classes_section(files), "",
           "## Accuracy by class", "", accuracy_by_class(by, acc, sets), "",
           "## Forgotten and gained examples by class", "",
           "From stage 1 to stage 2, three seeds together. −a of b: a of the b examples solved after stage 1 are "
           "not solved after stage 2. +c of d: c of the d examples not solved after stage 1 are solved after stage 2.", "",
           changes_by_class(by, parent, acc, sets), "",
           "## Test set by API", "",
           "Solved examples, three seeds together. The test set has 10 APIs, and the examples of one API are not "
           "independent of each other.", "",
           by_api(by, parent, acc, sets["eval_data"]), "",
           "## Scorer", "", scorer_section(files, by, acc, sets, args.answers), ""]
    science = science_section(runs, args.answers)
    if science:
        doc += ["## Form of the Science answers", "",
                "Final adapters on the 507 test examples, seeds together. An answer without tags is a text that "
                "ran to the limit of 2,048 new tokens unless it names a letter.", "", science, ""]
    out = Path(args.out) / "AUDIT.md"
    out.write_text("\n".join(doc), encoding="utf-8", newline="\n")
    print(f"[audit] {out}")


if __name__ == "__main__":
    main()
