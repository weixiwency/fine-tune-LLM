"""Lossless course dev adapter. Test conversion is deliberately deferred to final-test."""

from collections import Counter
import csv
import json
from pathlib import Path

from .data import index_rows, load_dataset, read_jsonl, sha256, write_json


CATEGORY_COUNTS = {"simple": 160, "multiple": 80, "parallel": 80, "parallel_multiple": 80, "irrelevance": 100}
# Explicit exception documented on page 4 of the supplied assignment.
NAME_ALIASES = {"simple_363": {"find_closest": "restaurant_search.find_closest"}}


def normalize(questions, answers):
    questions, answers = index_rows(questions), index_rows(answers)
    if questions.keys() != answers.keys():
        raise ValueError("Course question and answer IDs differ")
    normalized_q, normalized_a = [], []
    for key, row in questions.items():
        turns = row["question"]
        if (not isinstance(turns, list) or len(turns) != 1 or len(turns[0]) != 1
                or turns[0][0]["role"] != "user" or not isinstance(turns[0][0]["content"], str)):
            raise ValueError(f"{key}: expected exactly one user message")
        category = key.rsplit("_", 1)[0]
        if category not in CATEGORY_COUNTS:
            raise ValueError(f"{key}: unknown course category")
        aliases = dict(NAME_ALIASES.get(key, {}))
        names = {tool["name"] for tool in row["function"]}
        q = {"id": key, "category": category, "request": turns[0][0]["content"],
             "tools": row["function"], "name_aliases": aliases}
        calls = []
        for target in answers[key]["ground_truth"]:
            if not isinstance(target, dict) or len(target) != 1:
                raise ValueError(f"{key}: each reference call must contain exactly one function")
            name, arguments = next(iter(target.items()))
            if name not in names and name not in aliases:
                matches = [tool for tool in names if "." not in name and tool.rsplit(".", 1)[-1] == name]
                if len(matches) != 1:
                    raise ValueError(f"{key}: reference name {name!r} has no unique schema alignment")
                aliases[name] = matches[0]
            calls.append({"name": name, "arguments": arguments})
        normalized_q.append(q)
        normalized_a.append({"id": key, "calls": calls})
    return normalized_q, normalized_a


def convert(benchmark, output, split="dev"):
    benchmark, output = Path(benchmark), Path(output)
    questions_path, answers_path = benchmark / f"{split}_questions.jsonl", benchmark / f"{split}_answers.jsonl"
    questions, answers = normalize(read_jsonl(questions_path), read_jsonl(answers_path))
    counts = Counter(row["category"] for row in questions)
    expected = CATEGORY_COUNTS if split == "dev" else {key: count * 3 // 2 for key, count in CATEGORY_COUNTS.items()}
    if counts != expected:
        raise ValueError(f"Unexpected {split} category counts: {counts}")
    output.mkdir(parents=True, exist_ok=False)
    for kind, rows in (("questions", questions), ("answers", answers)):
        with (output / f"{split}.{kind}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    load_dataset(output / f"{split}.questions.jsonl", output / f"{split}.answers.jsonl")
    metadata = {"split": split, "category_counts": dict(counts),
                "source_questions_sha256": sha256(questions_path), "source_answers_sha256": sha256(answers_path),
                "questions_sha256": sha256(output / f"{split}.questions.jsonl"),
                "answers_sha256": sha256(output / f"{split}.answers.jsonl"),
                "name_aliases": {row["id"]: row["name_aliases"] for row in questions if row["name_aliases"]},
                "name_aliases_source": "exact name first; bare reference names require a unique tool basename; simple_363 documented on course page 4"}
    if split == "dev":
        csv_path = benchmark / "quick100_ids.csv"
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        ids = [row["id"] for row in rows]
        by_id = index_rows(questions)
        if len(ids) != 100 or len(set(ids)) != 100 or set(ids) - by_id.keys():
            raise ValueError("Quick100 must contain 100 unique dev IDs")
        if any(row["category"] != by_id[row["id"]]["category"] for row in rows):
            raise ValueError("Quick100 category annotations differ from dev")
        write_json(output / "quick100.ids.json", ids)
        metadata["quick100_source_sha256"] = sha256(csv_path)
    write_json(output / "conversion.json", metadata)
    return metadata
