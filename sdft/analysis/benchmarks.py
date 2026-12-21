"""The six benchmarks: their task in the LM Evaluation Harness and the metric that is read.

This is the only place that names the task or the metric of a benchmark. The tables
(`collect.py`), the results of single prompts (`per_prompt.py`), the planned comparisons
(`planned.py`) and the figures read it. The tasks that are run are listed in
`configs/base.yaml` (`eval.forgetting.settings`); a test checks that each of them is named here.

HellaSwag is read as raw accuracy (`acc`). The harness also reports the length-normalised
accuracy (`acc_norm`), which is 80.5 for the base model, where the paper has 62.0.

The rows of IFEval, HumanEval and TruthfulQA hold the pilot setting. The calibration on the
base model replaces them before the design is tagged (DESIGN.md, section 5).
"""

from __future__ import annotations

# name -> (task in the harness, metric in its result file as "<metric>,<filter>")
BENCHMARKS = {
    "HellaSwag": ("hellaswag", "acc,none"),
    "HumanEval": ("humaneval", "pass@1,create_test"),
    "IFEval": ("ifeval", "prompt_level_strict_acc,none"),
    "MMLU": ("mmlu", "acc,none"),
    "TruthfulQA": ("truthfulqa_mc2", "acc,none"),
    "Winogrande": ("winogrande", "acc,none"),
}
TASK = {name: task for name, (task, _) in BENCHMARKS.items()}
NAME = {task: name for name, task in TASK.items()}

# A task that is not one of the six has no named metric. The first of these keys is read.
OTHER_TASKS = ["acc,none", "exact_match,none", "exact_match,strict-match", "pass@1,create_test",
               "pass@1,none"]


def benchmark_of(task: str) -> str | None:
    """Name of the benchmark of a task. A subtask such as mmlu_anatomy belongs to its group."""
    if task in NAME:
        return NAME[task]
    return next((name for name, group in TASK.items() if task.startswith(group + "_")), None)


def metric_of(task: str) -> str | None:
    """The metric that is read for a task, or None if the task is not one of the six."""
    name = benchmark_of(task)
    return BENCHMARKS[name][1] if name else None


def read(task: str, metrics: dict) -> tuple[str | None, float | None]:
    """(metric, value) of one task from its entry in a result file of the harness.

    For one of the six benchmarks the named metric is read, and a result without it is an
    error: no other metric takes its place."""
    key = metric_of(task)
    if key is not None:
        if not isinstance(metrics.get(key), (int, float)):
            raise SystemExit(f"[benchmarks] the result of {task} has no metric {key}")
        return key, float(metrics[key])
    for key in OTHER_TASKS:
        if isinstance(metrics.get(key), (int, float)):
            return key, float(metrics[key])
    return None, None
