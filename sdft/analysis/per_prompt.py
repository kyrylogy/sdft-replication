"""Results of single benchmark prompts.

    python -m sdft.analysis.per_prompt [--root runs_final]

With `--log_samples` the harness stores one line per prompt in `samples_<task>_<time>.jsonl`.
These files are large and stay on the training machine. This script writes a small
`per_prompt.json` next to every result file of the harness: for each task the value of the
reported metric for every prompt, in the order of the prompts. The export of the run records
copies it, and the planned comparisons read it.

The mean of the values of a task must equal the score in the result file. The script stops
if it does not, because it would then read another metric than the tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..paths import REPO
from . import benchmarks

NAME = "per_prompt.json"


def extract(results_path: Path) -> dict:
    """{task: [value per prompt]} for every task of a result file that has a samples file."""
    results = json.loads(results_path.read_text())["results"]
    stamp = results_path.stem.removeprefix("results_")
    out = {}
    for task, metrics in results.items():
        samples = results_path.with_name(f"samples_{task}_{stamp}.jsonl")
        if not samples.exists():
            continue   # a group such as mmlu has samples for its subtasks only
        key, score = benchmarks.read(task, metrics)   # the metric that the tables read
        if key is None:
            continue
        metric, _, filter_name = key.partition(",")
        values = {}
        for line in samples.read_text().splitlines():
            row = json.loads(line)
            if row.get("filter", "none") == filter_name:
                values[row["doc_id"]] = float(row[metric])
        ordered = [values[i] for i in sorted(values)]
        if not ordered or abs(sum(ordered) / len(ordered) - score) > 1e-6:
            raise SystemExit(f"[per_prompt] {results_path}: the prompts of {task} do not give its "
                             f"score {score} for the metric {key}")
        out[task] = [int(v) if v in (0.0, 1.0) else round(v, 6) for v in ordered]
    return out


def of_benchmark(per_prompt: dict, task: str) -> list | None:
    """Values of one benchmark. A group such as mmlu is the concatenation of its subtasks."""
    if task in per_prompt:
        return per_prompt[task]
    parts = sorted(t for t in per_prompt if t.startswith(task + "_"))
    return [v for t in parts for v in per_prompt[t]] or None


def load(run_dir: Path, folder: str) -> dict:
    """{task: [value per prompt]} of one run, from every setting of its benchmark folder."""
    out = {}
    for path in sorted((run_dir / "eval" / folder).glob(f"**/{NAME}")):
        out.update(json.loads(path.read_text()))
    return out


def main():
    ap = argparse.ArgumentParser(description="samples of the harness -> per_prompt.json")
    ap.add_argument("--root", default=str(REPO / "runs_final"))
    args = ap.parse_args()
    written = 0
    for results_path in sorted(Path(args.root).glob("*/eval/forgetting*/**/results_*.json")):
        per_prompt = extract(results_path)
        if per_prompt:
            results_path.with_name(NAME).write_text(json.dumps(per_prompt, separators=(",", ":")) + "\n")
            written += 1
    print(f"[per_prompt] wrote {written} files under {args.root}")


if __name__ == "__main__":
    main()
