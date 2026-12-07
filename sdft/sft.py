"""Supervised baseline (Section 3.4).

SFT trains on the reference answers with cross-entropy. The loss is computed on the tokens
of the answer only.
"""

from __future__ import annotations

from transformers import DataCollatorForLanguageModeling


class ResponseOnlyCollator(DataCollatorForLanguageModeling):
    """Mask every token up to and including the last marker that opens the assistant's turn.
    An example without the marker, for instance after truncation, contributes no loss."""

    def __init__(self, tokenizer, response_template: str):
        super().__init__(tokenizer=tokenizer, mlm=False)
        self.marker = tokenizer.encode(response_template, add_special_tokens=False)

    def torch_call(self, examples):
        batch = super().torch_call(examples)
        n = len(self.marker)
        for i, ids in enumerate(batch["input_ids"].tolist()):
            starts = [j for j in range(len(ids) - n + 1) if ids[j:j + n] == self.marker]
            answer_start = starts[-1] + n if starts else len(ids)
            batch["labels"][i, :answer_start] = -100
        return batch


def sft_args(cfg):
    """Arguments of TRL's `SFTTrainer`. The optimiser settings equal those of `distil_args`."""
    from trl import SFTConfig

    t, rt = cfg["train"], cfg["runtime"]
    return SFTConfig(
        output_dir=cfg["_derived"]["output_dir"], run_name=cfg["_derived"]["run_name"],
        # batch and steps
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        num_train_epochs=t["num_train_epochs"], max_steps=-1,
        max_length=t["max_prompt_length"] + t["max_completion_length"],
        packing=False, dataset_text_field="text",
        # optimiser
        learning_rate=t["learning_rate"], warmup_ratio=t["warmup_ratio"],
        lr_scheduler_type=t["lr_scheduler_type"], max_grad_norm=t["max_grad_norm"],
        # precision and memory
        bf16=(cfg["model"]["dtype"] == "bfloat16"), fp16=(cfg["model"]["dtype"] == "float16"),
        gradient_checkpointing=t["gradient_checkpointing"], dataloader_pin_memory=False,
        # logging and checkpoints
        logging_steps=1, save_strategy="steps", save_steps=rt["save_steps"],
        save_total_limit=save_total_limit(cfg), report_to=rt["report_to"],
        remove_unused_columns=True, seed=t["seed"],
    )


def save_total_limit(cfg):
    """Keep every checkpoint when the checkpoints are evaluated later."""
    return None if cfg["eval"].get("checkpoint_curve") else cfg["runtime"]["save_total_limit"]
