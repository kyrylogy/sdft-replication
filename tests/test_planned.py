"""Tests of the planned comparisons and of the results of single benchmark prompts.

Run: .venv/bin/python -m pytest tests/test_planned.py -v
"""
import json
from pathlib import Path

import pytest

pytest.importorskip("datasets")

from sdft.analysis import benchmarks, per_prompt, planned  # noqa: E402


def test_sign_flip_test_counts_every_sign_pattern_for_few_units():
    statistic, p, how = planned.sign_flip_test([1, 1, 1])
    assert (statistic, p, how) == (3, 2 / 8, "exact")           # only +++ and --- reach the observed sum
    assert planned.sign_flip_test([1, -1])[1] == 1.0
    assert planned.sign_flip_test([0, 0]) == (0.0, 1.0, "exact")
    assert planned.sign_flip_test([2, 0, 0, 0])[1] == 1.0        # one unit can never be significant


def test_sign_flip_test_samples_for_many_units():
    statistic, p, how = planned.sign_flip_test([1] * 40)
    assert how == "sampled" and p < 0.001
    assert planned.sign_flip_test([1, -1] * 20)[1] > 0.9


def test_holm_keeps_the_order_and_never_decreases():
    assert planned.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert planned.holm([0.5]) == [0.5]


def _run(root, name, stage1=None):
    run = root / name
    run.mkdir(parents=True)
    return run


def test_the_test_set_is_compared_by_api():
    rows = [{"name": "A"}] * 4 + [{"name": "B"}] * 2
    by = {(arm, stage): {s: Path(f"{arm}_{stage}_{s}") for s in planned.SEEDS}
          for arm in ("sdft_ema", "sft") for stage in (1, 2)}
    scores = {("sdft_ema", 1): [1, 1, 1, 1, 1, 0], ("sdft_ema", 2): [0, 0, 1, 1, 1, 0],   # loses 2 in A
              ("sft", 1): [1, 1, 0, 0, 0, 0], ("sft", 2): [1, 1, 0, 0, 1, 0]}             # gains 1 in B
    acc = {(by[key][s].name, "final", "tooluse", "eval_data"): {"per_sample": scores[key]}
           for key in by for s in planned.SEEDS}
    r = planned.retention_comparison(by, acc, "sdft_ema", "sft", rows)
    assert r["units"] == 2 and r["unit"] == "API" and r["test"] == "exact"
    assert r["detail"] == [("A", 4, -6, 0), ("B", 2, 0, 3)]
    assert r["difference"] == pytest.approx(100 * (-6 - 3) / 18)
    assert r["p"] == 0.5        # two APIs: the smallest possible two-sided p


def test_a_comparison_needs_every_seed():
    by = {("sdft_ema", 1): {42: Path("a")}, ("sft", 1): {s: Path("b") for s in planned.SEEDS}}
    assert planned.benchmark_comparison(by, "sdft_ema", "sft", 1, ["IFEval"]) is None


def _harness_output(folder, task, metric, filter_name, values, score=None):
    folder.mkdir(parents=True, exist_ok=True)
    score = sum(values) / len(values) if score is None else score
    (folder / "results_2026-01-01T00-00-00.json").write_text(json.dumps(
        {"results": {task: {f"{metric},{filter_name}": score, f"{metric}_stderr,{filter_name}": 0.1}}}))
    lines = [json.dumps({"doc_id": i, "filter": filter_name, metric: v}) for i, v in reversed(list(enumerate(values)))]
    (folder / f"samples_{task}_2026-01-01T00-00-00.jsonl").write_text("\n".join(lines) + "\n")
    return folder / "results_2026-01-01T00-00-00.json"


def test_per_prompt_values_are_read_in_the_order_of_the_prompts(tmp_path):
    results = _harness_output(tmp_path / "a", "ifeval", "prompt_level_strict_acc", "none", [True, False, True, True])
    assert per_prompt.extract(results) == {"ifeval": [1, 0, 1, 1]}
    results = _harness_output(tmp_path / "b", "humaneval", "pass@1", "create_test", [1.0, 0.0])
    assert per_prompt.extract(results) == {"humaneval": [1, 0]}


def test_per_prompt_values_must_give_the_score_of_the_result_file(tmp_path):
    results = _harness_output(tmp_path, "ifeval", "prompt_level_strict_acc", "none", [1, 0, 1, 1], score=0.5)
    with pytest.raises(SystemExit, match="do not give its score"):
        per_prompt.extract(results)


def test_a_group_of_tasks_is_one_benchmark():
    values = {"mmlu_b": [0, 1], "mmlu_a": [1], "humaneval": [1], "humaneval_instruct": [0]}
    assert per_prompt.of_benchmark(values, "mmlu") == [1, 0, 1]
    assert per_prompt.of_benchmark(values, "humaneval") == [1]
    assert per_prompt.of_benchmark(values, "ifeval") is None


def test_benchmarks_have_the_same_weight(tmp_path):
    def run(name, small, large):
        for task, values in (("ifeval", small), ("hellaswag", large)):
            metric, filter_name = benchmarks.metric_of(task).split(",")
            results = _harness_output(tmp_path / name / "eval/forgetting/plain" / task, task, metric, filter_name, values)
            results.with_name(per_prompt.NAME).write_text(json.dumps(per_prompt.extract(results)))
        return tmp_path / name
    a = run("a", [1, 1], [1] * 10)      # 100 and 100
    b = run("b", [0, 1], [1] * 10)      # 50 and 100
    by = {("sdft_ema", 1): {s: a for s in planned.SEEDS}, ("sft", 1): {s: b for s in planned.SEEDS}}
    old = dict(planned.BENCHMARKS)
    planned.BENCHMARKS.clear(); planned.BENCHMARKS.update({"IFEval": "ifeval", "HellaSwag": "hellaswag"})
    try:
        r = planned.benchmark_comparison(by, "sdft_ema", "sft", 1, ["IFEval", "HellaSwag"])
    finally:
        planned.BENCHMARKS.clear(); planned.BENCHMARKS.update(old)
    assert r["difference"] == pytest.approx(25.0) and r["units"] == 12   # mean of +50 and 0, not 1 of 12 prompts
