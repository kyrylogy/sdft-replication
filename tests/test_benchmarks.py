"""Tests of the task and the metric of each benchmark (sdft/analysis/benchmarks.py).

Run: .venv/bin/python -m pytest tests/test_benchmarks.py -v
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from sdft.analysis import benchmarks, per_prompt

REPO = Path(__file__).resolve().parent.parent
# The entry of HellaSwag in a result file of the harness: raw and length-normalised accuracy.
HELLASWAG = {"alias": "hellaswag", "acc,none": 0.62, "acc_stderr,none": 0.005,
             "acc_norm,none": 0.805, "acc_norm_stderr,none": 0.004}


def test_hellaswag_is_read_as_raw_accuracy():
    assert benchmarks.read("hellaswag", HELLASWAG) == ("acc,none", 0.62)
    assert benchmarks.read("hellaswag", dict(reversed(HELLASWAG.items()))) == ("acc,none", 0.62)   # not by the order in the file


def test_the_tables_hold_the_raw_accuracy_of_hellaswag(tmp_path):
    cfg = {"method": {"objective": "sft", "tuning": "lora", "teacher": "none"},
           "model": {"id": "Qwen/Qwen2.5-7B-Instruct", "scale": "7b"},
           "data": {"dataset": "tooluse", "stage": 1, "init_adapter": None},
           "train": {"seed": 42}, "eval": {"scorer": "strict", "forgetting": {"num_fewshot": None}}}
    for run, folder, entry in (("sft_lora_7b_tooluse_s1", "forgetting_base", HELLASWAG),
                               ("sft_lora_7b_tooluse_s1_seed42", "forgetting",
                                {**HELLASWAG, "acc,none": 0.60, "acc_norm,none": 0.79})):
        path = tmp_path / "runs" / run
        (path / "eval" / folder / "model").mkdir(parents=True)
        (path / "resolved_config.yaml").write_text(yaml.safe_dump(cfg))
        (path / "eval" / folder / "model" / "results_2026-01-01T00-00-00.json").write_text(
            json.dumps({"results": {"hellaswag": entry}}))
    done = subprocess.run([sys.executable, "-m", "sdft.analysis.collect", "--root", str(tmp_path / "runs"),
                           "--out", str(tmp_path / "tables")], capture_output=True, text=True, cwd=REPO)
    assert done.returncode == 0, done.stdout + done.stderr
    with open(tmp_path / "tables" / "forgetting.csv") as f:
        (row,) = list(csv.DictReader(f))
    assert float(row["base"]) == pytest.approx(0.62) and float(row["adapted"]) == pytest.approx(0.60)
    assert float(row["base_stderr"]) == pytest.approx(0.005)   # the error of the same metric


def test_the_results_of_single_prompts_hold_the_raw_accuracy_of_hellaswag(tmp_path):
    (tmp_path / "results_2026-01-01T00-00-00.json").write_text(json.dumps(
        {"results": {"hellaswag": {"acc,none": 0.5, "acc_norm,none": 1.0}}}))
    rows = [{"doc_id": i, "filter": "none", "acc": raw, "acc_norm": 1.0} for i, raw in enumerate([1.0, 0.0])]
    (tmp_path / "samples_hellaswag_2026-01-01T00-00-00.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert per_prompt.extract(tmp_path / "results_2026-01-01T00-00-00.json") == {"hellaswag": [1, 0]}


def test_a_result_without_the_named_metric_is_an_error():
    with pytest.raises(SystemExit, match="hellaswag has no metric acc,none"):
        benchmarks.read("hellaswag", {"acc_norm,none": 0.805})


def test_a_subtask_is_read_with_the_metric_of_its_benchmark():
    assert benchmarks.metric_of("mmlu_anatomy") == benchmarks.metric_of("mmlu") == "acc,none"
    assert benchmarks.benchmark_of("gsm8k") is None and benchmarks.read("gsm8k", {"exact_match,none": 0.5})[0] == "exact_match,none"


def test_every_task_of_the_config_has_a_named_metric():
    settings = yaml.safe_load((REPO / "configs/base.yaml").read_text())["eval"]["forgetting"]["settings"]
    tasks = [task for setting in settings.values() for task in setting["tasks"]]
    assert sorted(tasks) == sorted(benchmarks.TASK.values())   # the six benchmarks, each in one setting


def test_the_settled_benchmarks_give_the_base_scores_of_the_design():
    """HellaSwag, MMLU and Winogrande keep the pilot setting (DESIGN.md, section 5). Read from
    the pilot's record of the base model, they give the scores of that table."""
    files = list((REPO / "results/records/sft_lora_7b_tooluse_s1/eval/forgetting_base").glob("**/results*.json"))
    if not files:
        pytest.skip("no pilot records")
    results = json.loads(files[0].read_text())["results"]
    scores = {name: round(100 * benchmarks.read(benchmarks.TASK[name], results[benchmarks.TASK[name]])[1], 1)
              for name in ("HellaSwag", "MMLU", "Winogrande")}
    assert scores == {"HellaSwag": 62.0, "MMLU": 71.7, "Winogrande": 70.9}
