"""Tests of the Tool-Use scorer and of the classes of Tool-Use examples.

A reference answer must be correct under its own scorer. The scorer of the pilot runs ended the
arguments of a call at the first closing brace, so it rejected 205 references of the training
file, 3 of the holdout and 2 of the test set. No model could solve those examples.

Run: .venv/bin/python -m pytest tests/test_scoring.py -v
"""
import json
from collections import Counter

import pytest

load_from_disk = pytest.importorskip("datasets").load_from_disk

from sdft import data  # noqa: E402
from sdft.labels import CLASSES, example_class, values_not_in_prompt  # noqa: E402
from sdft.scoring import extract_calls, reference_calls, score_tooluse_strict  # noqa: E402

FILES = {"training file": data.DATASETS["tooluse"]["train"],
         "holdout": data.DATASETS["tooluse"]["eval"]["holdout"],
         "test set": data.DATASETS["tooluse"]["eval"]["eval_data"]}


def answer(calls):
    return "\n".join(f"Thought: next.\nAction: {name}\nAction Input: {json.dumps(args)}" for name, args in calls)


def gold(calls):
    return [{"Action": name, "Action_Input": json.dumps(args)} for name, args in calls]


def reference_texts(row):
    """The reference response as the dataset wrote it, and every call sequence it accepts."""
    if row.get("golden_response"):
        yield "\n".join(row["golden_response"])
    for calls in reference_calls(row["golden_answer"]):
        yield answer(calls)


@pytest.mark.parametrize("name", FILES)
def test_every_reference_is_correct_under_the_scorer(name):
    rows = load_from_disk(str(FILES[name])).to_list()
    rejected = [i for i, row in enumerate(rows)
                if any(score_tooluse_strict(text, row["golden_answer"]) != 1 for text in reference_texts(row))]
    assert rejected == []


def test_arguments_with_an_object_are_read_whole():
    calls = [("sendHttpRequest", {"method": "POST", "headers": {"Content-Type": "application/json"},
                                  "data": {"name": "John Doe", "tags": [{"k": "}"}]}})]
    assert extract_calls(answer(calls)) == calls
    assert score_tooluse_strict(answer(calls), gold(calls)) == 1


def test_a_tool_name_may_contain_a_space():
    calls = [("Search Twitch", {"query": "Puyo Puyo"})]
    assert score_tooluse_strict(answer(calls), gold(calls)) == 1


def test_the_rule_is_unchanged():
    a, b = ("getUser", {"id": 1, "full": True}), ("getPosts", {"user": 1})
    assert score_tooluse_strict(answer([a, b]), gold([a, b])) == 1
    assert score_tooluse_strict(answer([("getUser", {"full": True, "id": 1}), b]), gold([a, b])) == 1   # key order
    assert score_tooluse_strict(answer([b, a]), gold([a, b])) == 0              # order of the calls
    assert score_tooluse_strict(answer([a]), gold([a, b])) == 0                 # a call is missing
    assert score_tooluse_strict(answer([a, b, a]), gold([a, b])) == 0           # a call too many
    assert score_tooluse_strict(answer([("getUser", {"id": "1", "full": True}), b]), gold([a, b])) == 0   # type
    assert score_tooluse_strict("I cannot help with this request.", gold([a])) == 0
    assert score_tooluse_strict(answer([a]), [{"Action": "getUser", "Action_Input": "not json"}]) is None


def test_an_optional_call_may_be_present_or_absent():
    first, second = ("getUserProfile", {"userId": "u1"}), ("updateUserProfile", {"userId": "u1", "data": {"a": 1}})
    reference = gold([first, ("[Optional]" + second[0], second[1])])
    assert score_tooluse_strict(answer([first, second]), reference) == 1
    assert score_tooluse_strict(answer([first]), reference) == 1
    assert score_tooluse_strict(answer([second]), reference) == 0
    assert score_tooluse_strict(answer([first, (second[0], {"userId": "u2"})]), reference) == 0


def test_classes_of_examples():
    row = {"prompt": "Question: What is the weather in Paris on 2020-01-07?",
           "golden_answer": gold([("getWeather", {"city": "Paris", "date": "2020-01-07", "units": ""})])}
    assert example_class(row) == "in_prompt"
    row["golden_answer"] = gold([("getWeather", {"city": "Paris", "date": "2020-01-07", "apiKey": "12345"})])
    assert example_class(row) == "not_in_prompt" and values_not_in_prompt(row) == ["12345"]
    row["golden_answer"] = gold([("search", {"q": "Paris"}), ("getWeather", {"id": 7})])
    assert example_class(row) == "several_calls"


@pytest.mark.parametrize("name,rows,expected", [
    ("holdout", 400, {"in_prompt": 138, "not_in_prompt": 97, "several_calls": 165}),
    ("holdout", 100, {"in_prompt": 35, "not_in_prompt": 28, "several_calls": 37}),   # the pilot's holdout
    ("test set", 97, {"in_prompt": 50, "not_in_prompt": 12, "several_calls": 35}),
])
def test_class_counts_of_the_evaluation_sets(name, rows, expected):
    counts = Counter(example_class(row) for row in load_from_disk(str(FILES[name])).to_list()[:rows])
    assert dict(counts) == expected and set(counts) <= set(CLASSES)
