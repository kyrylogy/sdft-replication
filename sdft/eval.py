"""Evaluate one run from its config.

    python -m sdft.eval --config <config>                     # accuracy of the trained adapter
    python -m sdft.eval --config <config> --base              # accuracy of the base model
    python -m sdft.eval --config <config> --mode forgetting   # the six public benchmarks

Accuracy is measured with greedy decoding, one example at a time. The result of every
example is stored. The benchmarks run in the LM Evaluation Harness with commands that are
the same for the base model and every adapter.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from . import data
from .config import load_config, require_committed_code, stamp_run
from .scoring import score_rows, wilson_ci


# --- model and generation --------------------------------------------------------------
def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype(name, device):
    if device == "cpu":
        return torch.float32
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_hf(model_id, dtype, device, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_tokenizer = adapter and os.path.isfile(os.path.join(adapter, "tokenizer_config.json"))
    tokenizer = AutoTokenizer.from_pretrained(adapter if has_tokenizer else model_id,
                                              padding_side="left", trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, trust_remote_code=True).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def generate_hf(model, tokenizer, prompts, device, max_new_tokens=2048, temperature=0.0):
    """One answer per prompt. Temperature 0 is greedy decoding."""
    from tqdm import tqdm

    do_sample = temperature > 0
    answers = []
    for prompt in tqdm(prompts, desc="generate(hf)"):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        answers.append(tokenizer.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    return answers


def eval_in_process(model, tokenizer, dataset, set_name, device,
                    scorer="strict", max_new_tokens=2048, temperature=0.0, sample_size=None):
    """Accuracy of a loaded model on one evaluation set. Used by the check before stage 2."""
    rows, _ = data.load_eval(dataset, set_name, tokenizer, teacher_ceiling=False, max_samples=sample_size)
    responses = generate_hf(model, tokenizer, [r["text"] for r in rows], device, max_new_tokens, temperature)
    accuracy, n_scored, _ = score_rows(dataset, rows, responses, scorer)
    return {"accuracy": accuracy, "n_effective": n_scored, "n_total": len(rows)}


# --- accuracy --------------------------------------------------------------------------
def _eval_one(model_id, adapter, cfg, device, dtype, out_dir, label):
    """Evaluate the base model (`adapter` is None) or one adapter on every set of the config."""
    dataset, ev = cfg["data"]["dataset"], cfg["eval"]
    ceiling = ev.get("teacher_ceiling", False)
    model, tokenizer = load_hf(model_id, dtype, device, adapter=adapter)

    results = {}
    for set_name in ev["sets"]:
        rows, demo_source = data.load_eval(dataset, set_name, tokenizer, teacher_ceiling=ceiling,
                                           max_samples=ev.get("max_samples"))
        responses = generate_hf(model, tokenizer, [r["text"] for r in rows], device,
                                ev["max_new_tokens"], ev["temperature"])
        acc, n_eff, per = score_rows(dataset, rows, responses, ev["scorer"])
        k = int(round(acc * n_eff))
        lo, hi = wilson_ci(k, n_eff)
        rec = {"accuracy": acc, "n_correct": k, "n_effective": n_eff, "n_total": len(rows),
               "wilson95": [lo, hi], "scorer": ev["scorer"], "demo_source": demo_source,
               "teacher_ceiling": ceiling, "per_sample_scores": per}
        results[set_name] = rec
        sub = out_dir / f"{dataset}_{set_name}"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "eval_results.json").write_text(json.dumps(
            {**rec, "label": label, "model_id": model_id, "adapter": adapter}, indent=2))
        (sub / "eval_responses.json").write_text(json.dumps([
            {"prompt": rows[i]["text"], "response": responses[i], "correct": per[i]}
            for i in range(len(rows))], indent=2))
        print(f"[eval:{label}] {dataset}/{set_name}: acc={acc:.4f} ({k}/{n_eff})  95%CI=[{lo:.3f},{hi:.3f}]")
    return results


def _checkpoint_targets(cfg, run_dir, adapter_override):
    """[(adapter, label)]: saved checkpoints if `eval.checkpoint_curve` is set, then the final
    adapter. `eval.checkpoint_steps` names the steps; without it every saved checkpoint is
    evaluated, and the checkpoint of the last step then repeats the final adapter."""
    targets = []
    if cfg["eval"].get("checkpoint_curve"):
        wanted = cfg["eval"].get("checkpoint_steps")
        if wanted is not None:
            steps = {int(s): run_dir / f"checkpoint-{int(s)}" for s in wanted}
        else:
            steps = {int(p.name.split("-")[-1]): p for p in run_dir.glob("checkpoint-*")
                     if p.name.split("-")[-1].isdigit() and (p / "adapter_config.json").exists()}
        targets += [(str(steps[s]), f"step{s}") for s in sorted(steps)]
    targets.append((adapter_override or str(run_dir / "lora_adapter"), "final"))
    return targets


def _wandb_log_eval(cfg, all_res):
    """Log the accuracies to a separate W&B run. A failure here never stops the evaluation."""
    if cfg.get("runtime", {}).get("report_to") != "wandb":
        return
    try:
        import wandb
        os.environ.setdefault("WANDB_PROJECT", cfg["runtime"]["wandb_project"])
        wandb.init(project=cfg["runtime"]["wandb_project"],
                   name=f"{cfg['_derived']['run_stem']}__eval",
                   group=f"{cfg['model']['scale']}_{cfg['data']['dataset']}",
                   job_type="eval", reinit=True,
                   config={"scorer": cfg["eval"]["scorer"], "sets": cfg["eval"]["sets"],
                           "git_sha": (cfg.get("_provenance", {}) or {}).get("git_sha")})
        for label, sets in all_res.items():
            for set_name, rec in sets.items():
                key = f"eval/{label}/{cfg['data']['dataset']}_{set_name}"
                wandb.summary[f"{key}/accuracy"] = rec["accuracy"]
                wandb.summary[f"{key}/n"] = rec["n_effective"]
                wandb.summary[f"{key}/wilson_lo"], wandb.summary[f"{key}/wilson_hi"] = rec["wilson95"]
        wandb.finish()
        print("[wandb] logged eval summary")
    except Exception as e:
        print(f"[wandb] eval logging skipped: {e.__class__.__name__}: {e}")


def run_accuracy(cfg, adapter_override=None, use_base=False):
    device = pick_device()
    dtype = _dtype(cfg["model"]["dtype"], device)
    base_id = cfg["model"]["id"]
    run_dir = Path(cfg["_derived"]["output_dir"])
    out_root = run_dir / "eval"

    if use_base:
        # With the demonstration in its prompt the base model is the reference point that
        # the teacher starts from. It gets its own folder, next to the plain base model.
        label = "ceiling" if cfg["eval"].get("teacher_ceiling") else "base_anchor"
        stamp_run(cfg, out_root / label, extra={"mode": "accuracy", "target": label,
                                                "data_fingerprint": data.fingerprint(cfg["data"]["dataset"])})
        # A base-model evaluation has no training run, so the record of the run folder is
        # written here. The analysis finds runs by this record.
        stamp_run(cfg, run_dir, extra={"mode": "accuracy", "target": label})
        res = {label: _eval_one(base_id, None, cfg, device, dtype, out_root / label, label)}
        _wandb_log_eval(cfg, res)
        return res

    targets = _checkpoint_targets(cfg, run_dir, adapter_override)
    # A named step is evaluated because a later run is built from it (the early controls), so
    # its absence stops the evaluation before anything is written.
    named = {f"step{int(s)}" for s in cfg["eval"].get("checkpoint_steps") or []}
    missing = [a for a, label in targets if label in named and not (Path(a) / "adapter_config.json").exists()]
    if missing:
        raise SystemExit(f"[eval] no checkpoint at {missing} (eval.checkpoint_steps)")
    all_res = {}
    for adapter, label in targets:
        if not Path(adapter).exists():
            print(f"[eval] skip {label}: {adapter} missing")
            continue
        all_res[label] = _eval_one(base_id, adapter, cfg, device, dtype, out_root / label, label)
    stamp_run(cfg, out_root, extra={"mode": "accuracy", "targets": [label for _, label in targets],
                                    "data_fingerprint": data.fingerprint(cfg["data"]["dataset"])})
    _wandb_log_eval(cfg, all_res)
    return all_res


# --- general abilities -----------------------------------------------------------------
def benchmark_settings(fg) -> dict:
    """{name: {"tasks": [...], "chat_template": bool}}. Each setting is one harness command."""
    if fg.get("settings"):
        return fg["settings"]
    return {"plain": {"tasks": fg["tasks"], "chat_template": False}}


def run_forgetting(cfg, adapter_override=None, use_base=False):
    """Run the six benchmarks in the LM Evaluation Harness, without solved examples in the
    prompt. A setting states its tasks and whether their prompts get the chat template. A
    setting that already has results is skipped, and the file `DONE` marks a complete run."""
    fg = cfg["eval"]["forgetting"]
    if not fg.get("enabled"):
        raise SystemExit("eval.forgetting.enabled is false; set it to true to run the benchmarks")
    run_dir = Path(cfg["_derived"]["output_dir"])
    out_dir = run_dir / ("eval/forgetting_base" if use_base else "eval/forgetting")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_args = [f"pretrained={cfg['model']['id']}"]
    if not use_base:
        model_args.append(f"peft={adapter_override or str(run_dir / 'lora_adapter')}")
    model_args.append("dtype=bfloat16")

    commands = {}
    for name, setting in benchmark_settings(fg).items():
        cmd = [sys.executable, "-m", "lm_eval", "--model", "hf",
               "--model_args", ",".join(model_args),
               "--tasks", ",".join(setting["tasks"]),
               "--batch_size", str(fg["batch_size"]),
               "--output_path", str(out_dir / name),
               "--confirm_run_unsafe_code"]
        if setting.get("chat_template"):
            cmd.append("--apply_chat_template")
        if fg.get("log_samples"):
            cmd.append("--log_samples")   # the result of every prompt
        if fg.get("num_fewshot") is not None:
            cmd += ["--num_fewshot", str(fg["num_fewshot"])]
        commands[name] = cmd

    stamp_run(cfg, out_dir, extra={"mode": "forgetting", "target": "base" if use_base else "lora",
                                   "lm_eval_cmds": {n: " ".join(c) for n, c in commands.items()},
                                   "num_fewshot": fg.get("num_fewshot")})
    if use_base:
        stamp_run(cfg, run_dir, extra={"mode": "forgetting", "target": "base"})  # see run_accuracy
    for name, cmd in commands.items():
        if any((out_dir / name).glob("**/results*.json")):
            print(f"[forgetting] {name}: results exist, skipped")
            continue
        print(f"[forgetting] {name}: {' '.join(cmd)}")
        subprocess.run(cmd, env={**os.environ, "HF_ALLOW_CODE_EVAL": "1"}, check=True)
    (out_dir / "DONE").write_text("\n".join(commands) + "\n")


def dry_report(cfg, use_base, adapter_override):
    """Check the plan of an evaluation without loading weights."""
    d, e = cfg["data"], cfg["eval"]
    run_dir = Path(cfg["_derived"]["output_dir"])
    print(f"DRY RUN (eval): {cfg['_derived']['run_stem']}")
    print(f"  dataset={d['dataset']} scorer={e['scorer']} sets={e['sets']} "
          f"max_samples={e.get('max_samples')} teacher_ceiling={e.get('teacher_ceiling')}")
    if use_base:
        print(f"  target: base model {cfg['model']['id']}")
    else:
        for adapter, label in _checkpoint_targets(cfg, run_dir, adapter_override):
            print(f"  target[{label}]: {'OK' if Path(adapter).exists() else 'MISSING'}  {adapter}")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["id"])
        for s in e["sets"]:
            rows, _ = data.load_eval(d["dataset"], s, tokenizer,
                                     teacher_ceiling=e.get("teacher_ceiling", False), max_samples=2)
            print(f"  [data] {d['dataset']}/{s}: {len(rows)} rows format OK")
    except Exception as ex:
        print(f"  [data] format check skipped: {ex.__class__.__name__}")
    print(f"  output -> {run_dir / 'eval'}")
    print("DRY RUN OK: nothing evaluated.")


def main():
    ap = argparse.ArgumentParser(description="Evaluate one run")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--mode", choices=["accuracy", "forgetting"], default="accuracy")
    ap.add_argument("--adapter", default=None, help="adapter folder (default: <run>/lora_adapter)")
    ap.add_argument("--base", action="store_true", help="evaluate the base model without an adapter")
    ap.add_argument("--dry_run", action="store_true", help="check the plan without loading weights")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.dry_run:
        dry_report(cfg, args.base, args.adapter)
        return
    require_committed_code(cfg)
    if args.mode == "accuracy":
        run_accuracy(cfg, adapter_override=args.adapter, use_base=args.base)
    else:
        run_forgetting(cfg, adapter_override=args.adapter, use_base=args.base)


if __name__ == "__main__":
    main()
