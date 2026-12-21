"""Tests of the design of the final run: holdout, limits, steps, guard and benchmark commands.

No GPU and no model. A small stand-in replaces the tokenizer.

Run: .venv/bin/python -m pytest tests/test_design.py -v
"""
import json
from pathlib import Path

import pytest

datasets = pytest.importorskip("datasets")
ev = pytest.importorskip("sdft.eval", reason="needs the project environment (torch)")

from sdft import config, data, gate, holdout, train  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
E = REPO / "configs/experiments"
STEP = 32   # examples per optimisation step in configs/base.yaml

# The seven configurations of the final run, as (stage-1 config, stage-2 config or None).
FINAL_RUN = {
    "SFT": ("sft_lora_7b_tooluse_s1", "sft_lora_7b_science_s2"),
    "SDFT": ("sdft_ema_lora_7b_tooluse_s1", "sdft_ema_lora_7b_science_s2"),
    "SDFT with a frozen teacher": ("sdft_frozen_lora_7b_tooluse_s1", "sdft_frozen_lora_7b_science_s2"),
    "early SFT": ("sft_lora_7b_tooluse_s1", "sft_lora_7b_science_s2"),          # tag acq50_seed<N>
    "early SDFT": ("sdft_ema_lora_7b_tooluse_s1", "sdft_ema_lora_7b_science_s2"),
    "teacher-sampled distillation": ("online_sft_lora_7b_tooluse_s1", None),
    "joint SFT": ("sft_lora_7b_joint_s1", None),
}


class WordTokenizer:
    """One token per word, and a chat template that joins the contents."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = " ".join(m["content"] for m in messages)
        return text.split() if tokenize else text

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [t.split() for t in texts]}


# --- holdout ---------------------------------------------------------------------------
def test_holdout_on_disk_is_the_fixed_draw():
    manifest, rows = holdout.build()
    assert json.loads(holdout.MANIFEST.read_text()) == manifest
    assert datasets.load_from_disk(str(holdout.HOLDOUT)).to_list() == rows.to_list()
    assert len(manifest["indices"]) == len(set(manifest["indices"])) == 400


def test_first_rows_of_the_holdout_are_the_pilot_holdout():
    pilot = datasets.load_from_disk(str(REPO / "data/tooluse_data/train_subset_holdout")).to_list()
    rows = datasets.load_from_disk(str(holdout.HOLDOUT)).to_list()
    assert len(pilot) == holdout.PILOT_SIZE and rows[:holdout.PILOT_SIZE] == pilot


def test_no_holdout_prompt_occurs_in_training():
    raw = datasets.load_from_disk(str(holdout.TRAIN))
    kept = data.filter_holdout(raw, "tooluse", True)
    held = set(datasets.load_from_disk(str(holdout.HOLDOUT))["prompt"])
    assert len(kept) == 4046 - 400 - 3
    assert not held & set(kept["prompt"])


def test_no_new_holdout_row_has_a_duplicated_prompt():
    prompts = list(datasets.load_from_disk(str(holdout.TRAIN))["prompt"])
    manifest = json.loads(holdout.MANIFEST.read_text())
    assert all(prompts.count(prompts[i]) == 1 for i in manifest["indices"][holdout.PILOT_SIZE:])


# --- steps -----------------------------------------------------------------------------
@pytest.mark.parametrize("dataset,rows", [("tooluse", 3616), ("science", 2656), ("joint", 6272)])
def test_sft_and_distillation_train_on_the_same_number_of_full_steps(dataset, rows):
    sft = data.load_train(dataset, "sft", 42, tokenizer=WordTokenizer(), step_size=STEP)
    sdft = data.load_train(dataset, "sdft", 42, step_size=STEP)
    assert len(sft) == len(sdft) == rows and rows % STEP == 0


def test_the_distillation_sampler_drops_nothing_from_full_steps():
    sampler = pytest.importorskip("trl.trainer.utils").RepeatSampler
    seen = lambda n: set(sampler(range(n), mini_repeat_count=1, batch_size=STEP, repeat_count=1, seed=0))
    assert len(seen(3643)) == 3616          # the pilot's cause of two missing steps
    assert seen(3616) == set(range(3616))


def test_planned_steps_are_equal_for_both_objectives():
    for a, b in [("sft_lora_7b_tooluse_s1", "sdft_ema_lora_7b_tooluse_s1"),
                 ("sft_lora_7b_science_s2", "sdft_ema_lora_7b_science_s2")]:
        ca, cb = config.load_config(E / f"{a}.yaml"), config.load_config(E / f"{b}.yaml")
        assert train.step_size(ca) == train.step_size(cb) == STEP
    cfg = config.load_config(E / "sft_lora_7b_tooluse_s1.yaml")
    assert train.planned_steps(cfg, 3616) == 226 and train.planned_steps(cfg, 2656) == 166


# --- limits ----------------------------------------------------------------------------
def _rows(objective, words):
    text = " ".join(["w"] * words)
    if objective == "sft":
        return datasets.Dataset.from_list([{"text": text}, {"text": "short"}])
    return datasets.Dataset.from_list([
        {"prompt": [{"role": "user", "content": "short"}], "teacher_prompt": [{"role": "user", "content": text}]}])


@pytest.mark.parametrize("objective,limit", [("sdft", 2048), ("online_sft", 2048), ("sft", 3072)])
def test_loading_stops_on_a_text_that_the_trainer_would_cut(objective, limit):
    assert data.check_lengths(_rows(objective, limit), objective, WordTokenizer(), 2048, 1024) == limit
    with pytest.raises(SystemExit, match="longer than"):
        data.check_lengths(_rows(objective, limit + 1), objective, WordTokenizer(), 2048, 1024)


def test_limits_of_the_final_run():
    t = config.load_config(E / "sdft_ema_lora_7b_tooluse_s1.yaml")["train"]
    assert (t["max_prompt_length"], t["max_completion_length"]) == (2048, 1024)


# --- check before stage 2 --------------------------------------------------------------
def test_the_check_before_stage_2_compares_the_same_rows(tmp_path):
    record = tmp_path / "s1/eval/final/tooluse_holdout/eval_results.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"accuracy": 0.25, "per_sample_scores": [1] * 60 + [0] * 40 + [0] * 300}))
    cfg = {"retention_gate": {"task": "tooluse", "set": "holdout", "max_samples": 100, "expected_accuracy": None},
           "eval": {"max_samples": None}, "data": {"init_adapter": str(tmp_path / "s1/lora_adapter")}}
    assert gate.gate_rows(cfg) == 100
    assert gate.stage1_accuracy(cfg) == 0.6
    cfg["retention_gate"]["max_samples"] = None
    assert gate.stage1_accuracy(cfg) == 0.15


# --- benchmarks ------------------------------------------------------------------------
def _benchmark_cfg(tmp_path):
    return {"model": {"id": "fake/model"},
            "eval": {"forgetting": {"enabled": True, "log_samples": True, "num_fewshot": None, "batch_size": 8,
                                    "settings": {"plain": {"chat_template": False, "tasks": ["mmlu", "hellaswag"]},
                                                 "chat": {"chat_template": True, "tasks": ["ifeval"]}}}},
            "_derived": {"output_dir": str(tmp_path / "run")}}


def test_one_harness_command_per_setting(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ev.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(ev, "stamp_run", lambda *a, **k: None)
    ev.run_forgetting(_benchmark_cfg(tmp_path))

    plain, chat = calls
    assert plain[plain.index("--tasks") + 1] == "mmlu,hellaswag" and "--apply_chat_template" not in plain
    assert chat[chat.index("--tasks") + 1] == "ifeval" and "--apply_chat_template" in chat
    assert all("--log_samples" in c and f"peft={tmp_path / 'run' / 'lora_adapter'}" in c[c.index("--model_args") + 1]
               for c in calls)
    assert plain[plain.index("--output_path") + 1].endswith("eval/forgetting/plain")
    assert (tmp_path / "run/eval/forgetting/DONE").exists()


def test_a_setting_with_results_is_not_run_again(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ev.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(ev, "stamp_run", lambda *a, **k: None)
    done = tmp_path / "run/eval/forgetting/plain/model/results_2026-01-01.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    ev.run_forgetting(_benchmark_cfg(tmp_path))
    assert len(calls) == 1 and "ifeval" in calls[0]


def test_a_failed_harness_command_leaves_no_done_marker(tmp_path, monkeypatch):
    def fail(cmd, **kw):
        raise ev.subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(ev.subprocess, "run", fail)
    monkeypatch.setattr(ev, "stamp_run", lambda *a, **k: None)
    with pytest.raises(ev.subprocess.CalledProcessError):
        ev.run_forgetting(_benchmark_cfg(tmp_path))
    assert not (tmp_path / "run/eval/forgetting/DONE").exists()


# --- guard -----------------------------------------------------------------------------
def test_a_run_stops_on_uncommitted_code(monkeypatch):
    final, smoke = {"runtime": {"require_committed_code": True}}, {"runtime": {"require_committed_code": False}}
    monkeypatch.setattr(config, "_git", lambda *a: " M sdft/data.py")
    with pytest.raises(SystemExit, match="uncommitted"):
        config.require_committed_code(final)
    config.require_committed_code(smoke)
    monkeypatch.setattr(config, "_git", lambda *a: "")
    config.require_committed_code(final)
    monkeypatch.setattr(config, "_git", lambda *a: None)
    with pytest.raises(SystemExit, match="git gives no status"):
        config.require_committed_code(final)


# --- configurations --------------------------------------------------------------------
def test_the_seven_configurations_of_the_final_run():
    assert len(FINAL_RUN) == 7
    for name, (s1, s2) in FINAL_RUN.items():
        for stem in filter(None, (s1, s2)):
            cfg = config.load_config(E / f"{stem}.yaml", ["experiment.tag=seed42"])
            assert Path(cfg["_derived"]["output_dir"]).parent.name == "runs_final", name
            assert cfg["runtime"]["require_committed_code"] is True
            assert train.step_size(cfg) == STEP

    frozen = config.load_config(E / "sdft_frozen_lora_7b_science_s2.yaml")
    assert (frozen["method"]["objective"], frozen["method"]["teacher"], frozen["data"]["stage"]) == ("sdft", "frozen", 2)
    sampled = config.load_config(E / "online_sft_lora_7b_tooluse_s1.yaml")
    assert (sampled["method"]["objective"], sampled["data"]["stage"]) == ("online_sft", 1)
    assert not (E / "online_sft_lora_7b_science_s2.yaml").exists()   # stage 1 only


def test_smoke_runs_stay_out_of_the_final_run():
    cfg = config.load_config(E / "smoke_sft_lora_tooluse_s1.yaml")
    assert Path(cfg["_derived"]["output_dir"]).parent.name == "runs_smoke"
    assert cfg["runtime"]["require_committed_code"] is False


def _checkpoints(run_dir, steps):
    for s in steps:
        (run_dir / f"checkpoint-{s}").mkdir(parents=True)
        (run_dir / f"checkpoint-{s}" / "adapter_config.json").write_text("{}")


def test_only_the_named_checkpoint_is_evaluated(tmp_path):
    _checkpoints(tmp_path, [50, 100, 150, 200, 226])
    cfg = {"eval": {"checkpoint_curve": True, "checkpoint_steps": [50]}}
    assert [label for _, label in ev._checkpoint_targets(cfg, tmp_path, None)] == ["step50", "final"]
    cfg = {"eval": {"checkpoint_curve": True, "checkpoint_steps": None}}
    assert [label for _, label in ev._checkpoint_targets(cfg, tmp_path, None)] == [
        "step50", "step100", "step150", "step200", "step226", "final"]
    cfg = {"eval": {"checkpoint_curve": False, "checkpoint_steps": [50]}}
    assert [label for _, label in ev._checkpoint_targets(cfg, tmp_path, None)] == ["final"]


def test_a_missing_named_checkpoint_stops_the_evaluation(tmp_path, monkeypatch):
    """The early controls are built from step 50. Without its checkpoint nothing is evaluated."""
    _checkpoints(tmp_path, [100, 150])
    cfg = {"model": {"id": "m", "dtype": "bfloat16"}, "_derived": {"output_dir": str(tmp_path)},
           "eval": {"checkpoint_curve": True, "checkpoint_steps": [50]}}
    monkeypatch.setattr(ev, "_eval_one", lambda *a, **k: pytest.fail("evaluated without the checkpoint"))
    with pytest.raises(SystemExit, match="checkpoint-50"):
        ev.run_accuracy(cfg)


def test_checkpoints_evaluated_in_the_final_run():
    """Step 50 of SFT and of SDFT in stage 1, because these two checkpoints are the early
    controls. Every other run is evaluated after its last step only. The two runs with a
    checkpoint keep all their checkpoints in training."""
    from sdft.sft import save_total_limit
    early = (REPO / "run_all.sh").read_text(encoding="utf-8")
    assert "EARLY_STEP=50 " in early
    with_step = {"sft_lora_7b_tooluse_s1", "sdft_ema_lora_7b_tooluse_s1"}
    stems = {s for pair in FINAL_RUN.values() for s in pair if s}
    assert with_step <= stems
    for stem in sorted(stems):
        cfg = config.load_config(E / f"{stem}.yaml")
        if stem in with_step:
            assert cfg["eval"]["checkpoint_curve"] is True and cfg["eval"]["checkpoint_steps"] == [50], stem
            assert save_total_limit(cfg) is None, stem
        else:
            assert cfg["eval"]["checkpoint_curve"] is False, stem
