"""Train one run from a config.

    python -m sdft.train --config configs/experiments/<name>.yaml [--set key=value ...]

The config selects the objective (`sft`, `sdft` or `online_sft`), the teacher, the dataset
and the stage. SFT and the distillation runs share the data loading and the optimiser
settings, so the objective is the only difference between them. `online_sft` is the name of
the reference code for teacher-sampled distillation: the loss of SDFT on samples that the
teacher writes.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from transformers import AutoTokenizer

from . import data
from .config import load_config, require_committed_code, stamp_run
from .distill import distil_args
from .gate import retention_gate, stage1_accuracy
from .lora import DTYPES, LoRAEMACallback, build_student, build_teacher
from .sft import ResponseOnlyCollator, save_total_limit, sft_args


def _record(cfg, gate_info):
    stamp_run(cfg, cfg["_derived"]["output_dir"],
              extra={"stage": cfg["data"]["stage"], "retention_gate": gate_info,
                     "data_fingerprint": data.fingerprint(cfg["data"]["dataset"])})


def step_size(cfg) -> int:
    """Examples per optimisation step."""
    return cfg["train"]["per_device_train_batch_size"] * cfg["train"]["gradient_accumulation_steps"]


def _train_set(cfg, tokenizer):
    """Training set in full optimisation steps. Stops if the trainer would cut a text."""
    d, t = cfg["data"], cfg["train"]
    train_set = data.load_train(d["dataset"], cfg["method"]["objective"], t["seed"],
                                tokenizer=tokenizer, holdout_filter=d["holdout_filter"],
                                max_samples=d["max_samples"], step_size=step_size(cfg),
                                longest_first=d.get("longest_first", False))
    data.check_lengths(train_set, cfg["method"]["objective"], tokenizer,
                       t["max_prompt_length"], t["max_completion_length"])
    return train_set


def planned_steps(cfg, rows: int) -> int:
    """Optimisation steps of a run on `rows` examples. The same for SFT and distillation,
    because the training set has full steps only."""
    return int(rows // step_size(cfg) * cfg["train"]["num_train_epochs"])


def train_sft(cfg, tokenizer, dtype):
    from trl import SFTTrainer

    student = build_student(cfg, dtype)
    train_set = _train_set(cfg, tokenizer)
    _record(cfg, retention_gate(cfg, student, tokenizer))
    trainer = SFTTrainer(model=student, args=sft_args(cfg), train_dataset=train_set,
                         processing_class=tokenizer,
                         data_collator=ResponseOnlyCollator(tokenizer, data.RESPONSE_TEMPLATE))
    trainer.train()
    return trainer, student


def train_distil(cfg, tokenizer, dtype):
    from .reference import DistilTrainer

    student = build_student(cfg, dtype)
    teacher, follows_student = build_teacher(cfg, dtype)
    train_set = _train_set(cfg, tokenizer)
    _record(cfg, retention_gate(cfg, student, tokenizer))
    trainer = DistilTrainer(model=student, ref_model=teacher, args=distil_args(cfg),
                            train_dataset=train_set, processing_class=tokenizer)
    if follows_student:
        trainer.add_callback(LoRAEMACallback(student, teacher, rate=cfg["sdft"]["ema_alpha"]))
    assert trainer.ref_model is not None, "the trainer has no teacher"
    trainer.train()
    return trainer, student


def dry_report(cfg):
    """Check the plan of a run without loading weights."""
    m, meth, t, s, d = cfg["model"], cfg["method"], cfg["train"], cfg["sdft"], cfg["data"]
    batch = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
    print(f"DRY RUN (train): {cfg['_derived']['run_stem']}")
    print(f"  plan    : {meth['objective']} / teacher={meth['teacher']} / stage={d['stage']}")
    print(f"  model   : {m['id']} ({m['dtype']})")
    print(f"  dataset : {d['dataset']}  holdout_filter={d['holdout_filter']}  max_samples={d['max_samples']}")
    print(f"  output  : {cfg['_derived']['output_dir']}")
    print(f"  optim   : lr={t['learning_rate']} epochs={t['num_train_epochs']} batch={batch} "
          f"schedule={t['lr_scheduler_type']}")
    print(f"  limits  : prompt={t['max_prompt_length']} sample={t['max_completion_length']} tokens")
    if meth["objective"] != "sft":
        print(f"  sdft    : kl_alpha={s['kl_alpha']} temperature={s['temperature']} "
              f"skip={s['num_loss_tokens_to_skip']} ema_alpha={s['ema_alpha']} vllm={cfg['vllm']['enabled']}")
    print(f"  save    : every {cfg['runtime']['save_steps']} steps, keep={save_total_limit(cfg)} (None=all)")

    if d["dataset"] != "joint":
        train_path = data.DATASETS[d["dataset"]]["train"]
        print(f"  [data] train path {'OK' if train_path.exists() else 'MISSING'}: {train_path}")
    try:
        rows = _train_set(cfg, AutoTokenizer.from_pretrained(m["id"]))
        print(f"  [data] format OK: columns={rows.column_names}")
        print(f"  [data] {len(rows)} rows in steps of {step_size(cfg)}: "
              f"{planned_steps(cfg, len(rows))} optimisation steps")
    except Exception as e:
        print(f"  [data] check failed: {e.__class__.__name__}: {e}")

    if d["stage"] == 2:
        init = d.get("init_adapter")
        print(f"  [stage2] init adapter {'OK' if (init and Path(init).exists()) else 'MISSING'}: {init}")
        gate = cfg["retention_gate"]
        if gate.get("enabled"):
            expected = stage1_accuracy(cfg)
            if expected is None and not gate.get("allow_missing_baseline"):
                print("  [gate] would stop: no stage-1 accuracy. Evaluate the stage-1 run first.")
            else:
                print(f"  [gate] expected={expected} tolerance={gate['tolerance']} "
                      f"set={gate['task']}/{gate['set']}")
    print("DRY RUN OK: nothing trained.")


def main():
    ap = argparse.ArgumentParser(description="Train one SFT or SDFT run")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--dry_run", action="store_true", help="check config and data without training")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.dry_run:
        dry_report(cfg)
        return
    require_committed_code(cfg)

    if cfg["runtime"].get("report_to") == "wandb":
        os.environ.setdefault("WANDB_PROJECT", cfg["runtime"]["wandb_project"])
        os.environ.setdefault("WANDB_WATCH", "false")
        os.environ.setdefault("WANDB_LOG_MODEL", "false")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["id"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    objective = cfg["method"]["objective"]
    print(f"[run] {cfg['_derived']['run_stem']} :: {objective} / teacher={cfg['method']['teacher']} "
          f"stage={cfg['data']['stage']} dataset={cfg['data']['dataset']}")
    dtype = DTYPES[cfg["model"]["dtype"]]
    trainer, student = (train_sft if objective == "sft" else train_distil)(cfg, tokenizer, dtype)

    if trainer.accelerator.is_main_process:
        adapter_dir = os.path.join(cfg["_derived"]["output_dir"], "lora_adapter")
        os.makedirs(adapter_dir, exist_ok=True)
        student.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        print(f"[save] adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()
