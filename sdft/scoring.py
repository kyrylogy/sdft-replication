"""Scoring of generated answers (Section 4).

A Tool-Use answer is correct when its sequence of calls equals the reference sequence. A
Science answer is correct when the text inside its answer tags equals the reference letter.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

_CALL = re.compile(r"Action:\s*(\w+)\s*\n\s*Action Input:\s*(\{.*?\})", re.DOTALL)


def extract_calls(text: str) -> list[tuple[str, dict]]:
    """Every pair of action name and parsed JSON arguments in an answer, in order."""
    calls = []
    for m in _CALL.finditer(text):
        try:
            calls.append((m.group(1), json.loads(m.group(2))))
        except json.JSONDecodeError:
            continue
    return calls


def score_tooluse_strict(response, golden_answer):
    """1 if the answer has the same calls as the reference, in the same order, with equal
    names and equal parsed arguments. None if the reference itself cannot be parsed."""
    try:
        gold = [(item["Action"], json.loads(item["Action_Input"])) for item in golden_answer]
    except Exception:
        return None
    return int(extract_calls(response) == gold)


def score_tooluse_current(response, golden_answer):
    """Scorer of the reference code, kept for comparison. It ignores the order of the calls
    and merges the arguments of all calls into one dict."""
    pred_actions = re.findall(r"Action:\s*(\w+)", response)
    pred_inputs = {}
    for block in re.findall(r"Action Input:\s*({.*?})", response, re.DOTALL):
        try:
            pred_inputs.update(json.loads(block))
        except json.JSONDecodeError:
            continue
    gold_actions = [item["Action"] for item in golden_answer]
    gold_inputs = {}
    for item in golden_answer:
        try:
            gold_inputs.update(json.loads(item["Action_Input"]))
        except Exception:
            pass
    return int(Counter(pred_actions) == Counter(gold_actions) and pred_inputs == gold_inputs)


def score_science(response, answer):
    extracted = response.split("<answer>")[-1].split("</answer>")[0].strip()
    return int(extracted == answer)


def score_rows(dataset, rows, responses, scorer="strict"):
    """Return (accuracy, number of scored rows, score per row). A row whose reference cannot
    be parsed has the score None and is left out of the accuracy."""
    tooluse = score_tooluse_strict if scorer == "strict" else score_tooluse_current
    per_row = []
    for row, response in zip(rows, responses):
        if dataset == "tooluse":
            per_row.append(tooluse(response, row["golden_answer"]))
        elif dataset == "science":
            per_row.append(score_science(response, row["answer"]))
        else:
            raise ValueError(dataset)
    scored = [s for s in per_row if s is not None]
    accuracy = sum(scored) / len(scored) if scored else 0.0
    return accuracy, len(scored), per_row


def wilson_ci(k, n, z=1.96):
    """95% Wilson interval of k correct answers out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))
