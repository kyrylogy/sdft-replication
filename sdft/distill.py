"""SDFT on the reference trainer (Sections 3.1 and 3.2).

One optimisation step of `DistilTrainer`:
  1. the student writes one sample per prompt, in the inference engine,
  2. student and teacher compute next-token probabilities on the sample,
     the student after its own prompt and the teacher after the prompt with the demonstration,
  3. the loss is the KL divergence from the teacher's to the student's distribution at each
     token, averaged over the sample and then over the batch.

`distil_args` sets the details of this step that the paper states only in part (Table 1).
"""

from __future__ import annotations

from .sft import save_total_limit


def distil_args(cfg):
    from .reference import DistilConfig

    t, s, v, rt = cfg["train"], cfg["sdft"], cfg["vllm"], cfg["runtime"]
    return DistilConfig(
        output_dir=cfg["_derived"]["output_dir"], run_name=cfg["_derived"]["run_name"],
        # loss
        alpha=s["kl_alpha"],                                   # 0: forward KL, the teacher's distribution first
        beta=0.0,                                              # no additional KL term to the base model
        num_loss_tokens_to_skip=s["num_loss_tokens_to_skip"],  # first tokens of every sample without loss
        temperature=s["temperature"],                          # of the samples and of both distributions
        # samples
        generate_from_teacher=(cfg["method"]["objective"] == "online_sft"),  # teacher-sampled distillation
        num_generations=1, num_iterations=1,
        max_prompt_length=t["max_prompt_length"], max_completion_length=t["max_completion_length"],
        # inference engine. The correction weights each sample by the ratio of the token
        # probabilities in the trainer and in the engine, limited to at most 2.
        use_vllm=v["enabled"], vllm_mode=v["mode"],
        vllm_gpu_memory_utilization=v["gpu_memory_utilization"],
        vllm_enable_sleep_mode=v["enable_sleep_mode"],
        vllm_importance_sampling_correction=v["importance_sampling_correction"],
        # teacher. The reference code averages all weights. The LoRA teacher is averaged
        # by `lora.LoRAEMACallback` instead.
        sync_ref_model=False,
        # batch and steps
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        num_train_epochs=t["num_train_epochs"], max_steps=-1,
        # optimiser
        learning_rate=t["learning_rate"], warmup_ratio=t["warmup_ratio"],
        lr_scheduler_type=t["lr_scheduler_type"], max_grad_norm=t["max_grad_norm"],
        # precision and memory
        bf16=(cfg["model"]["dtype"] == "bfloat16"), fp16=(cfg["model"]["dtype"] == "float16"),
        gradient_checkpointing=t["gradient_checkpointing"], dataloader_pin_memory=False,
        use_transformers_paged=False, cache_implementation=None,
        # logging and checkpoints
        logging_steps=1, log_completions=False, save_strategy="steps", save_steps=rt["save_steps"],
        save_total_limit=save_total_limit(cfg), report_to=rt["report_to"],
        remove_unused_columns=False, seed=t["seed"],
    )
