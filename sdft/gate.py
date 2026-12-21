"""Check before stage 2 that the loaded adapter still has the stage-1 skill.

The loaded model is evaluated on the first rows of the Tool-Use holdout. The run stops if its
accuracy differs from the accuracy that the stage-1 evaluation recorded on the same rows by
more than the tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path


def gate_rows(cfg):
    """Number of rows that the check reads, or None for the whole set."""
    limits = [n for n in (cfg["retention_gate"].get("max_samples"), cfg["eval"].get("max_samples"))
              if n is not None]
    return min(limits) if limits else None


def stage1_accuracy(cfg):
    """Accuracy recorded after stage 1 on the rows of the check, from the config or from the
    stage-1 evaluation."""
    gate = cfg["retention_gate"]
    if gate.get("expected_accuracy") is not None:
        return float(gate["expected_accuracy"])
    init = cfg["data"].get("init_adapter")
    if not init:
        return None
    results = (Path(init).parent / "eval" / "final" / f"{gate['task']}_{gate['set']}"
               / "eval_results.json")
    if not results.exists():
        return None
    record = json.loads(results.read_text())
    scores = [s for s in (record.get("per_sample_scores") or [])[:gate_rows(cfg)] if s is not None]
    return sum(scores) / len(scores) if scores else float(record["accuracy"])


def retention_gate(cfg, student, tokenizer):
    gate = cfg["retention_gate"]
    if cfg["data"]["stage"] != 2 or not gate.get("enabled"):
        return None

    # The adapter must be trainable and must carry trained weights.
    if gate.get("structural", True):
        trainable = [n for n, p in student.named_parameters() if "lora_" in n and p.requires_grad]
        if not trainable:
            raise SystemExit("[gate] no trainable LoRA parameters: the stage-1 adapter was not loaded for training")
        if not any(p.abs().sum().item() > 0 for n, p in student.named_parameters() if "lora_B" in n):
            raise SystemExit("[gate] every LoRA B matrix is zero: the stage-1 adapter is untrained")
        print(f"[gate] structural OK: {len(trainable)} trainable LoRA tensors, B non-zero")

    # The loaded model must reproduce the stage-1 accuracy. The trainer moves the model to
    # the GPU only later, so it is moved here first.
    from . import eval as ev

    device = ev.pick_device()
    student.to(device)
    was_training = student.training
    student.eval()
    res = ev.eval_in_process(student, tokenizer, gate["task"], gate["set"], device,
                             scorer=cfg["eval"]["scorer"], max_new_tokens=cfg["eval"]["max_new_tokens"],
                             temperature=0.0, sample_size=gate_rows(cfg))
    if was_training:
        student.train()

    loaded, expected = res["accuracy"], stage1_accuracy(cfg)
    print(f"[gate] loaded {gate['task']}/{gate['set']} acc={loaded:.4f} "
          f"(n={res['n_effective']}); expected={expected}")
    if expected is None:
        if not gate.get("allow_missing_baseline", False):
            raise SystemExit(
                "[gate] no stage-1 accuracy found. Evaluate the stage-1 run first "
                "(./run.sh eval <stage-1 config>) or set retention_gate.expected_accuracy.")
        print("[gate] allow_missing_baseline=true: the accuracy is not compared")
    elif abs(loaded - expected) > gate["tolerance"]:
        raise SystemExit(f"[gate] failed: loaded accuracy {loaded:.4f} differs from the stage-1 "
                         f"accuracy {expected:.4f} by more than {gate['tolerance']}")
    else:
        print(f"[gate] passed: within tolerance {gate['tolerance']}")
    return {"loaded_accuracy": loaded, "expected_accuracy": expected, "n": res["n_effective"]}
