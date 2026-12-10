"""Reproduce hyw's Base format diagnostics without changing official scores."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.scoring import score


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            rows.append(value)
    return rows


def classify_prefix(text):
    stripped = text.lstrip()
    if not stripped:
        return "empty", None
    if stripped.startswith("```"):
        return "markdown_fence", None
    if stripped.startswith("{"):
        try:
            value, end = json.JSONDecoder().raw_decode(stripped)
        except json.JSONDecodeError:
            return "broken_object_prefix", None
        if isinstance(value, dict) and isinstance(value.get("name"), str) and isinstance(value.get("arguments"), dict):
            suffix = stripped[end:].strip()
            return ("single_call_object_with_trailing_text" if suffix else "single_call_object_clean"), value
        return "other_json_object", value
    if stripped.startswith("["):
        return "array_prefix", None
    if stripped.startswith("<"):
        return "special_token_prefix", None
    if stripped[0].isalnum() or stripped[0] in {'"', "'"}:
        return "natural_language_prefix", None
    return "other_prefix", None


def leading_object_sequence(text):
    decoder = json.JSONDecoder()
    remaining = text.lstrip()
    calls = []
    while remaining.startswith("{"):
        try:
            value, end = decoder.raw_decode(remaining)
        except json.JSONDecodeError:
            break
        if not (isinstance(value, dict) and isinstance(value.get("name"), str)
                and isinstance(value.get("arguments"), dict)):
            break
        calls.append(value)
        remaining = remaining[end:].lstrip()
    return (calls, remaining) if len(calls) >= 2 else ([], text)


def later_call_array(text):
    decoder = json.JSONDecoder()
    prompt_markers = ("Return exactly one JSON array", "Available tools:", "User request:", "<|im_start|>")
    for index, character in enumerate(text):
        if character != "[":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if (isinstance(value, list)
                and all(isinstance(call, dict) and isinstance(call.get("name"), str)
                        and isinstance(call.get("arguments"), dict) for call in value)
                and not any(marker in text[:index] for marker in prompt_markers)):
            return index, value
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()

    digest = file_sha256(args.records)
    if args.expected_sha256 and digest.lower() != args.expected_sha256.lower():
        raise ValueError(f"records SHA256 mismatch: {digest}")
    rows = read_jsonl(args.records)
    if len(rows) != 500 or len({row.get("id") for row in rows}) != 500:
        raise ValueError("expected 500 unique records")

    format_rows = [row for row in rows if "format" in row.get("error_tags", [])]
    prefixes = Counter()
    categories = defaultdict(lambda: Counter(total=0, correct=0, format_error=0, semantic_error=0))
    recovered = set()
    clean_wrap = set()
    trailing_wrap = set()
    sequences = set()
    clean_sequences = set()
    later_arrays = set()
    details = []

    for row in rows:
        group = categories[row["category"]]
        group["total"] += 1
        if row["correct"]:
            group["correct"] += 1
        elif "format" in row["error_tags"]:
            group["format_error"] += 1
        else:
            group["semantic_error"] += 1

    for row in format_rows:
        text = row.get("completion_text", "")
        kind, obj = classify_prefix(text)
        if "not_array_prefix" in row.get("error_tags", []):
            prefixes[kind] += 1
        wrapped_correct = False
        if kind.startswith("single_call_object_"):
            wrapped_correct = score(row["question"], row["answer"], json.dumps([obj], ensure_ascii=False))["correct"]
            if wrapped_correct:
                recovered.add(row["id"])
                (clean_wrap if kind == "single_call_object_clean" else trailing_wrap).add(row["id"])
        object_calls, object_suffix = leading_object_sequence(text)
        sequence_correct = False
        if object_calls:
            sequence_correct = score(row["question"], row["answer"], json.dumps(object_calls, ensure_ascii=False))["correct"]
            if sequence_correct:
                recovered.add(row["id"])
                sequences.add(row["id"])
                if not object_suffix.strip():
                    clean_sequences.add(row["id"])
        array_index, array_value = later_call_array(text)
        later_correct = False
        if array_index is not None and array_index > 0:
            later_correct = score(row["question"], row["answer"], text[array_index:])["correct"]
            if later_correct:
                recovered.add(row["id"])
                later_arrays.add(row["id"])
        details.append({
            "id": row["id"], "category": row["category"], "error_reason": row["error_reason"],
            "prefix_type": kind, "stop_reason": row["stop_reason"],
            "generated_tokens": len(row.get("generated_token_ids", [])),
            "wrapped_object_correct": wrapped_correct,
            "object_sequence_count": len(object_calls), "object_sequence_correct": sequence_correct,
            "object_sequence_has_trailing_text": bool(object_suffix.strip()) if object_calls else False,
            "later_array_index": array_index, "later_array_correct": later_correct,
            "completion_preview": text.replace("\r", "\\r").replace("\n", "\\n")[:500],
        })

    official_correct = sum(row["correct"] for row in rows)
    result = {
        "records_sha256": digest,
        "records": len(rows),
        "integrity": {
            "unique_ids": len({row["id"] for row in rows}) == len(rows),
            "generation_boundary_matches": sum(row["generation_start"] == len(row["input_token_ids"]) for row in rows),
            "prompt_mask_matches": sum(row["prompt_tokens"] == sum(row["input_attention_mask"]) for row in rows),
            "raw_prefix_matches": sum(row["raw_output"].startswith(row["completion_text"]) for row in rows),
        },
        "official": {
            "correct": official_correct, "accuracy": official_correct / len(rows),
            "format_errors": len(format_rows),
            "semantic_errors": len(rows) - official_correct - len(format_rows),
        },
        "three_states_by_category": {key: dict(value) for key, value in sorted(categories.items())},
        "not_array_prefix_types": dict(sorted(prefixes.items())),
        "diagnostic_recovery": {
            "clean_object_wrap_correct": len(clean_wrap),
            "object_with_trailing_text_recovery_correct": len(trailing_wrap),
            "object_sequence_correct": len(sequences),
            "clean_object_sequence_correct": len(clean_sequences),
            "later_array_correct": len(later_arrays),
            "unique_new_correct": len(recovered),
            "official_plus_recovered_correct": official_correct + len(recovered),
            "official_plus_recovered_accuracy": (official_correct + len(recovered)) / len(rows),
        },
        "stop_reasons": dict(Counter(row["stop_reason"] for row in rows)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.details.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with args.details.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
