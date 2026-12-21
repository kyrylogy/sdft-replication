"""Where the Tool-Use test set of the paper's release comes from.

    python -m sdft.analysis.test_set_origin --toolalpaca <clone of github.com/tangqiaoyu/ToolAlpaca>

ToolAlpaca has a test file with simulated APIs (`data/eval_simulated.json`, 10 APIs and 100
instructions) and one with real APIs (`data/eval_real.json`, 11 APIs). This script builds the
prompt of every simulated test instruction with the prompt template of the paper's files and
compares the result with the 97 rows of the paper's test file.

A second test set from the real APIs was planned under one condition: that the conversion
rebuilds the paper's 97 test prompts exactly. It does not. 68 rows are rebuilt exactly, with
their documentation and reference answers. The other 29 rows have instructions that are not
in ToolAlpaca's file, and 32 of ToolAlpaca's instructions are not in the paper's file. The
paper's test set is therefore an edited selection, and the editing step is not published.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_from_disk

from .. import data
from ..labels import example_class

TEMPLATE = (
    "Your task is to answer the user's question using available tools. \n"
    "You have access to the following tools:\n"
    "Name: {name}\nDescription: {description}\nDocumentation:\n{nl_documentation}\n"
    "Use the following format:\n"
    "Thought: you should always think about what to do\n"
    "Action: the action to take, should be one of the tool names.\n"
    "Action Input: the input to the action, must be in JSON format. "
    "All of the action input must be realistic and from the user.\n\n"
    "Begin!\nQuestion: {instruction}")
COLUMNS = ("prompt", "name", "description", "nl_documentation", "instruction", "golden_answer")


def convert(apis: list[dict]) -> list[dict]:
    """Rows in the format of the paper's files, one per instruction of a ToolAlpaca file."""
    rows = []
    for api in apis:
        for instruction, answer in zip(api["Instructions"], api["Golden_Answers"]):
            row = {"name": api["Name"], "description": api["Description"],
                   "nl_documentation": api["NLDocumentation"], "instruction": instruction,
                   "golden_answer": answer}
            rows.append({"prompt": TEMPLATE.format(**row), **row})
    return rows


def compare(converted: list[dict], test: list[dict]) -> dict:
    by_instruction = {row["instruction"]: row for row in converted}
    rebuilt = [i for i, row in enumerate(test)
               if all(by_instruction.get(row["instruction"], {}).get(c) == row[c] for c in COLUMNS)]
    in_both = [i for i, row in enumerate(test) if row["instruction"] in by_instruction]
    added = [i for i in range(len(test)) if i not in in_both]
    left_out = [row for row in converted if row["instruction"] not in {r["instruction"] for r in test}]
    return {"test": len(test), "converted": len(converted), "rebuilt_exactly": len(rebuilt),
            "same_instruction": len(in_both), "added_rows": added,
            "added_by_class": dict(Counter(example_class(test[i]) for i in added)),
            "left_out": len(left_out),
            "left_out_with_several_calls": sum(len(row["golden_answer"]) > 1 for row in left_out)}


def main():
    ap = argparse.ArgumentParser(description="compare the paper's test set with ToolAlpaca's test file")
    ap.add_argument("--toolalpaca", required=True, help="folder of a clone of the ToolAlpaca repository")
    args = ap.parse_args()
    simulated = json.loads((Path(args.toolalpaca) / "data/eval_simulated.json").read_text())
    test = load_from_disk(str(data.DATASETS["tooluse"]["eval"]["eval_data"])).to_list()
    r = compare(convert(simulated), test)
    print(f"paper's test file: {r['test']} rows; ToolAlpaca's simulated test file: {r['converted']} instructions")
    print(f"rebuilt exactly (prompt, documentation, reference answer): {r['rebuilt_exactly']} of {r['test']}")
    print(f"rows of the paper's file whose instruction is not in ToolAlpaca's file: {len(r['added_rows'])} "
          f"(rows {r['added_rows'][0]} to {r['added_rows'][-1]}), by class: {r['added_by_class']}")
    print(f"ToolAlpaca instructions that are not in the paper's file: {r['left_out']}, "
          f"{r['left_out_with_several_calls']} of them with several calls")
    print("condition for a second test set (all rows rebuilt exactly):",
          "met" if r["rebuilt_exactly"] == r["test"] else "NOT met")


if __name__ == "__main__":
    main()
