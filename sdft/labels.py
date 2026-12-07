"""Classes of Tool-Use examples by what their reference answer requires.

The model writes its whole answer at once and never sees the output of a tool. Whether it can
reproduce a reference therefore depends on the reference itself:

    in_prompt       one call, and every argument value occurs in the prompt
    not_in_prompt   one call, with at least one value that the prompt does not state
    several_calls   more than one call

The test for a value is literal. A date that the question gives in words counts as not in the
prompt, so `not_in_prompt` also contains values that can be derived.
"""

from __future__ import annotations

import json

CLASSES = {
    "in_prompt": "one call, all values in the prompt",
    "not_in_prompt": "one call, a value not in the prompt",
    "several_calls": "several calls",
}


def _leaves(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v)
    else:
        yield value


def values_not_in_prompt(row: dict) -> list:
    """Argument values of the reference that occur nowhere in the prompt. Empty values and
    booleans are not tested."""
    prompt = row["prompt"].lower()
    values = [v for call in row["golden_answer"] for v in _leaves(json.loads(call["Action_Input"]))
              if not (v is None or isinstance(v, bool) or v == "")]
    return [v for v in values if str(v).strip().lower() not in prompt]


def example_class(row: dict) -> str:
    """Key of the class of one Tool-Use example, see `CLASSES`."""
    if len(row["golden_answer"]) > 1:
        return "several_calls"
    return "not_in_prompt" if values_not_in_prompt(row) else "in_prompt"
