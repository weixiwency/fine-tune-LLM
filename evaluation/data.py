"""An explicit interchange schema; course-specific conversion must be audited."""

import hashlib
import json
from pathlib import Path

from .scoring import canonical_name, finite_json, strict_loads, tool_index


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return strict_loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(strict_loads(line))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return rows


def index_rows(rows):
    result = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Missing, invalid or duplicate ID: {key!r}")
        result[key] = row
    return result


def load_dataset(questions_path, answers_path):
    questions = index_rows(read_jsonl(questions_path))
    answers = index_rows(read_jsonl(answers_path))
    if not questions or questions.keys() != answers.keys():
        raise ValueError("Questions and answers must have exactly the same nonempty ID set")
    for key, question in questions.items():
        if not isinstance(question.get("category"), str) or not question["category"]:
            raise ValueError(f"{key}: missing category")
        if not isinstance(question.get("request"), str) or not isinstance(question.get("tools"), list):
            raise ValueError(f"{key}: request must be a string and tools an array")
        tools = tool_index(question)
        aliases = question.get("name_aliases", {})
        if not isinstance(aliases, dict):
            raise ValueError(f"{key}: name_aliases must be an object")
        for alias, target in aliases.items():
            if (not isinstance(target, str) or target not in tools or alias in tools
                    or target in aliases):
                raise ValueError(f"{key}: aliases must map non-tool names directly to an exact tool name")
        calls = answers[key].get("calls")
        if not isinstance(calls, list):
            raise ValueError(f"{key}: calls must be an array")
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                raise ValueError(f"{key}: invalid answer call")
            name = canonical_name(call["name"], aliases)
            if name not in tools or not isinstance(call.get("arguments"), dict):
                raise ValueError(f"{key}: answer references an unknown tool or invalid arguments")
            schema = tools[name].get("parameters", {})
            if not set(schema.get("required", [])) <= call["arguments"].keys():
                raise ValueError(f"{key}: answer omits required parameters")
            for candidates in call["arguments"].values():
                if not isinstance(candidates, list) or not candidates or not finite_json(candidates):
                    raise ValueError(f"{key}: each parameter needs a nonempty array of JSON candidates")
    return questions, answers


def select_ids(questions, ids_path):
    ids = read_json(ids_path)
    if (not isinstance(ids, list) or not all(isinstance(x, str) for x in ids)
            or len(ids) != len(set(ids)) or set(ids) - questions.keys()):
        raise ValueError("Selection must contain unique IDs drawn from this dataset")
    return {key: questions[key] for key in ids}
