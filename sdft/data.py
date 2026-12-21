"""Datasets and prompts (Sections 3.1, 3.4 and 4).

Training and evaluation build their prompts here, so both use the same teacher template and
the same holdout split. No text is cut: `check_lengths` stops a run whose data has a text
above the limits of the trainer.

Each dataset has three views:
    format_sdft(row)  -> {"prompt", "teacher_prompt"}   the student sees the prompt only,
                                                        the teacher also sees the demonstration
    format_sft(row)   -> {"text"}                       prompt and reference answer as one chat
    load_eval(...)    -> rows with a chat-formatted "text" prompt and the reference
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from string import Template

from datasets import concatenate_datasets, load_from_disk

from .holdout import HOLDOUT, MANIFEST
from .paths import DATA

# The template of the paper that puts the demonstration into the teacher's prompt.
# The leading newline is part of the template.
TEACHER_TEMPLATE = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")

# The marker that opens the assistant's turn in the Qwen2.5 chat template. The SFT loss is
# masked up to and including this marker.
RESPONSE_TEMPLATE = "<|im_start|>assistant\n"

# `eval_data` is the test file of the paper's release. `holdout` is the set of 400 Tool-Use
# training examples that are removed before training (see `holdout.py`).
DATASETS = {
    "tooluse": {
        "train": DATA / "tooluse_data/train_data",
        "eval": {
            "eval_data": DATA / "tooluse_data/eval_data",
            "holdout": HOLDOUT,
        },
        "holdout_indices": MANIFEST,
    },
    "science": {
        "train": DATA / "science_data/train_data",
        "eval": {"eval_data": DATA / "science_data/eval_data"},
        "holdout_indices": None,
    },
}


def _spec(dataset: str) -> dict:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {list(DATASETS)}")
    return DATASETS[dataset]


def fingerprint(dataset: str) -> dict:
    """Hash and size of the arrow files of every split. Written into each run record, so a
    changed dataset can be detected later."""
    if dataset == "joint":
        return {d: fingerprint(d) for d in ("tooluse", "science")}
    spec = _spec(dataset)
    out = {}
    for role, base in [("train", spec["train"])] + [(f"eval:{k}", v) for k, v in spec["eval"].items()]:
        h, total, n = hashlib.sha256(), 0, 0
        for arrow in sorted(Path(base).glob("*.arrow")):
            b = arrow.read_bytes()
            h.update(b)
            total += len(b)
            n += 1
        out[role] = {"sha256": h.hexdigest()[:16], "bytes": total, "arrow_files": n}
    return out


# --- prompts ---------------------------------------------------------------------------
def format_sdft(row: dict, dataset: str) -> dict:
    """Student prompt and teacher prompt of one training example."""
    if dataset == "tooluse":
        orig, demo = row["prompt"], "\n".join(row["golden_response"])
        return {
            "prompt": [{"role": "user", "content": orig}],
            "teacher_prompt": [{"role": "user", "content": TEACHER_TEMPLATE.substitute(
                orig_content=orig, output_text=demo)}],
        }
    if dataset == "science":
        system, user = row["messages"][0], row["messages"][1]
        return {
            "prompt": row["messages"],
            "teacher_prompt": [system, {"role": "user", "content": TEACHER_TEMPLATE.substitute(
                orig_content=user["content"], output_text=row["output_text"])}],
        }
    raise ValueError(dataset)


def format_sft(row: dict, dataset: str, tokenizer) -> dict:
    """Prompt and reference answer of one training example as one chat-formatted text."""
    if dataset == "tooluse":
        messages = [{"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": "\n".join(row["golden_response"])}]
    elif dataset == "science":
        messages = list(row["messages"]) + [{"role": "assistant", "content": row["output_text"]}]
    else:
        raise ValueError(dataset)
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


# --- training data ---------------------------------------------------------------------
def filter_holdout(raw, dataset: str, enabled: bool):
    """Remove the holdout examples from the training file, and the examples whose prompt
    also occurs in the holdout. Only Tool-Use has a holdout."""
    manifest = _spec(dataset)["holdout_indices"]
    if not enabled or manifest is None:
        return raw
    meta = json.loads(Path(manifest).read_text())
    assert meta["source_rows"] == len(raw), (
        f"holdout manifest expects {meta['source_rows']} rows, the dataset has {len(raw)}")
    removed = set(meta["indices"]) | set(meta["removed_from_training"])
    filtered = raw.select([i for i in range(len(raw)) if i not in removed])
    print(f"[holdout] removed {len(meta['indices'])} holdout rows and "
          f"{len(meta['removed_from_training'])} rows with a holdout prompt; "
          f"{len(raw)} -> {len(filtered)} rows")
    return filtered


def full_steps(formatted, step_size: int):
    """Leave out the last rows that do not fill an optimisation step.

    The distillation trainer drops an incomplete last batch and the SFT trainer takes a
    smaller last step. Without this cut SFT takes one step more per epoch. With it both take
    the same steps on the same examples.
    """
    n = len(formatted) - len(formatted) % step_size
    if n < len(formatted):
        print(f"[data] {len(formatted) - n} rows left out to fill steps of {step_size}; "
              f"{len(formatted)} -> {n} rows")
    return formatted.select(range(n))


def prompt_tokens(formatted, objective: str, tokenizer) -> list[int]:
    """Tokens of the longest text that the trainer reads for each row: the whole text for
    `sft`, the longer of the two prompts for the distillation objectives."""
    if objective == "sft":
        return [len(ids) for ids in tokenizer(list(formatted["text"]), add_special_tokens=False)["input_ids"]]

    def count(messages):
        return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    return [max(count(row["prompt"]), count(row["teacher_prompt"])) for row in formatted]


def check_lengths(formatted, objective: str, tokenizer, max_prompt_length: int,
                  max_completion_length: int) -> int:
    """Stop if the trainer would cut a text. Returns the number of tokens of the longest text.

    The distillation trainer cuts a prompt above `max_prompt_length` at its beginning. The SFT
    trainer cuts a text above `max_prompt_length + max_completion_length` at its end.
    """
    limit = max_prompt_length + (max_completion_length if objective == "sft" else 0)
    lengths = prompt_tokens(formatted, objective, tokenizer)
    too_long = [n for n in lengths if n > limit]
    what = "texts" if objective == "sft" else "prompts"
    if too_long:
        raise SystemExit(f"[data] {len(too_long)} of {len(lengths)} {what} are longer than {limit} "
                         f"tokens (longest: {max(too_long)}). The trainer would cut them. "
                         f"Raise train.max_prompt_length.")
    print(f"[data] longest of {len(lengths)} {what}: {max(lengths)} tokens, limit {limit}")
    return max(lengths)


def load_train(dataset: str, objective: str, seed: int, tokenizer=None,
               holdout_filter: bool = True, max_samples=None, step_size: int = 1,
               longest_first: bool = False):
    """Formatted and shuffled training set, cut to full optimisation steps of `step_size` rows.

    `sdft` and `online_sft` give the columns `prompt` and `teacher_prompt`. `sft` gives the
    column `text` and needs the tokenizer. The dataset `joint` is Tool-Use and Science
    concatenated and shuffled together, each cut as in its own run. `longest_first` orders the
    rows by their length instead, for the memory check before a run. It needs the tokenizer.
    """
    if dataset == "joint":
        parts = [load_train(d, objective, seed, tokenizer=tokenizer, holdout_filter=holdout_filter,
                            max_samples=None, step_size=step_size)
                 for d in ("tooluse", "science")]
        formatted = concatenate_datasets(parts).shuffle(seed=seed)
        print(f"[data] joint: {' + '.join(str(len(p)) for p in parts)} = {len(formatted)} rows")
    else:
        raw = load_from_disk(str(_spec(dataset)["train"]))
        print(f"[data] {dataset}/train: {len(raw)} raw rows")
        raw = filter_holdout(raw, dataset, holdout_filter)
        if objective == "sft":
            if tokenizer is None:
                raise ValueError("sft formatting needs a tokenizer")
            formatted = raw.map(lambda r: format_sft(r, dataset, tokenizer),
                                remove_columns=raw.column_names)
        elif objective in ("sdft", "online_sft"):
            formatted = raw.map(lambda r: format_sdft(r, dataset),
                                remove_columns=raw.column_names)
        else:
            raise ValueError(f"unknown objective {objective!r}")
        formatted = formatted.shuffle(seed=seed)

    if longest_first:
        if tokenizer is None:
            raise ValueError("longest_first needs a tokenizer")
        lengths = prompt_tokens(formatted, objective, tokenizer)
        formatted = formatted.select(sorted(range(len(lengths)), key=lambda i: -lengths[i]))
        print(f"[data] longest first: {lengths and max(lengths)} tokens in the first row")
    if max_samples is not None:
        formatted = formatted.select(range(min(max_samples, len(formatted))))
        print(f"[data] truncated to max_samples={max_samples} -> {len(formatted)} rows")
    return full_steps(formatted, step_size)


# --- evaluation data -------------------------------------------------------------------
def demonstration(row: dict) -> tuple[str, str]:
    """Demonstration text of a Tool-Use row and its source. Only the training file has a
    full reference response. For other rows the calls of the reference answer are used."""
    if row.get("golden_response"):
        return "\n".join(row["golden_response"]), "golden_response"
    calls = [f"Action: {s['Action']}\nAction Input: {s['Action_Input']}" for s in row["golden_answer"]]
    return "\n".join(calls), "synthesized_from_golden_answer"


def load_eval(dataset: str, set_name: str, tokenizer, teacher_ceiling: bool = False, max_samples=None):
    """Rows of an evaluation set, each with a chat-formatted prompt in `text`.

    With `teacher_ceiling` the prompt also contains the demonstration, as the teacher's
    prompt does in training. Returns (rows, source of the demonstration).
    """
    spec = _spec(dataset)
    if set_name not in spec["eval"]:
        raise ValueError(f"{dataset} has no eval set {set_name!r}; known: {list(spec['eval'])}")
    rows = load_from_disk(str(spec["eval"][set_name])).to_list()
    demo_source = None

    for row in rows:
        if dataset == "tooluse":
            content = row["prompt"]
            if teacher_ceiling:
                demo, source = demonstration(row)
                demo_source = demo_source or source
                content = TEACHER_TEMPLATE.substitute(orig_content=content, output_text=demo)
            messages = [{"role": "user", "content": content}]
        else:
            if teacher_ceiling:
                raise ValueError("the Science test file has no demonstration column")
            messages = row["prompt"]  # [system, user]
        row["text"] = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if max_samples is not None:
        rows = rows[:max_samples]
    return rows, demo_source
