"""LoRA adapters for the student and the teacher (Section 3.3).

The base weights are fixed and shared. The student trains one adapter. The teacher carries
an adapter of the same shape, and every LoRA matrix of it is an exponential moving average
of the corresponding matrix of the student.

The teacher is not exactly the average of the student's effective weights, for two reasons.
The two matrices of a layer, A and B, are averaged separately. In stage 1 the teacher's A also
starts from its own random initialisation, which differs from the student's. Its B starts at
zero, so the teacher still equals the base model at the start. Notebook 4 shows both effects.
"""

from __future__ import annotations

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, TrainerCallback

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def lora_config(cfg) -> LoraConfig:
    lc = cfg["lora"]
    return LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                      bias=lc["bias"], target_modules=list(lc["target_modules"]),
                      task_type=TaskType.CAUSAL_LM)


def load_base(model_id, dtype):
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)


def build_student(cfg, dtype):
    """Base model with a trainable adapter. Stage 1 creates the adapter, and stage 2
    continues the adapter of the stage-1 run."""
    base = load_base(cfg["model"]["id"], dtype)
    if cfg["data"]["stage"] == 1:
        student = get_peft_model(base, lora_config(cfg))
    else:
        student = PeftModel.from_pretrained(base, cfg["data"]["init_adapter"], is_trainable=True)
    # Gradient checkpointing needs an input that requires gradients, and the embeddings are frozen.
    student.enable_input_require_grads()
    return student


def build_teacher(cfg, dtype):
    """Return (teacher, follows_student). The teacher is None for SFT.

    A frozen teacher is the base model. A moving-average teacher carries its own adapter.
    In stage 1 this is a new adapter, whose weight change is zero. In stage 2 it is the
    stage-1 adapter.
    """
    if cfg["method"]["objective"] == "sft":
        return None, False
    base = load_base(cfg["model"]["id"], dtype)
    for p in base.parameters():
        p.requires_grad_(False)
    if cfg["method"]["teacher"] == "frozen":
        return base, False

    if cfg["data"]["stage"] == 1:
        teacher = get_peft_model(base, lora_config(cfg))  # B is zero, so the teacher equals the base model
    else:
        teacher = PeftModel.from_pretrained(base, cfg["data"]["init_adapter"], is_trainable=False)
        print(f"[ema] teacher adapter initialized from stage-1: {cfg['data']['init_adapter']}")
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, True


def lora_parameters(model) -> dict:
    return {n: p for n, p in model.named_parameters() if "lora_" in n}


class LoRAEMACallback(TrainerCallback):
    """After every optimisation step: teacher <- (1 - rate) * teacher + rate * student,
    for each LoRA matrix."""

    def __init__(self, student, teacher, rate: float):
        self.rate = float(rate)
        s, t = lora_parameters(student), lora_parameters(teacher)
        self.pairs = [(sp, t[n]) for n, sp in s.items() if n in t and t[n].shape == sp.shape]
        print(f"[ema] matched {len(self.pairs)} LoRA pairs "
              f"(student={len(s)}, teacher={len(t)}); rate={self.rate}")
        assert self.pairs, "no matching LoRA matrices between student and teacher"

    @torch.no_grad()
    def on_step_end(self, args, state, control, **kwargs):
        for sp, tp in self.pairs:
            tp.data.mul_(1.0 - self.rate).add_(sp.data, alpha=self.rate)
