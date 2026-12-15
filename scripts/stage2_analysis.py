"""Audit unchanged dev runs and export ID-aligned three-state transitions."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.data import index_rows, load_dataset, read_json, read_jsonl, sha256, write_json
from evaluation.inference import build_prompt, decode_completion
from evaluation.reporting import summarize
from evaluation.runner import fingerprint, protocol_identity, validate_size, verify_run
from evaluation.scoring import DECODER, score


STATES = ("format_error", "call_error", "correct")
ERRORS = ("tool_name", "arguments", "call_count", "no_call_decision")
CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state(row):
    require(type(row["correct"]) is bool, "correct must be boolean")
    require(not (row["correct"] and row["error_tags"]), "Correct record has error tags")
    require(row["correct"] or bool(row["error_tags"]), "Wrong record lacks error tags")
    return "correct" if row["correct"] else "format_error" if "format" in row["error_tags"] else "call_error"


def audit_record(row, question, answer, protocol, tokenizer=None):
    label = row["id"]
    require(row["question"] == question and row["answer"] == answer, f"{label}: changed question/answer")
    require(row["category"] == question["category"], f"{label}: changed category")
    for key, value in score(question, answer, row["completion_text"]).items():
        require(row[key] == value, f"{label}: rescore mismatch: {key}")
    require(row["actual_input"] == build_prompt(question, protocol), f"{label}: changed prompt")
    ids, mask = row["input_token_ids"], row["input_attention_mask"]
    require(len(ids) == len(mask) == row["generation_start"], f"{label}: generation boundary")
    require(all(type(x) is int and x >= 0 for x in ids), f"{label}: invalid input token")
    require(all(type(x) is int and x in (0, 1) for x in mask), f"{label}: invalid mask")
    require(sum(mask) == row["prompt_tokens"] > 0, f"{label}: prompt length")
    require(mask == [0] * mask.count(0) + [1] * mask.count(1), f"{label}: non-left padding")
    require(all(token == protocol["pad_token_id"] for token, active in zip(ids, mask) if not active), f"{label}: pad token")
    generated = row["generated_token_ids"]
    require(all(type(x) is int and x >= 0 for x in generated), f"{label}: invalid generated token")
    require(0 < len(generated) <= protocol["max_new_tokens"], f"{label}: generated length")
    eos = protocol["eos_token_ids"]
    require(not any(x in eos for x in generated[:-1]), f"{label}: tokens after EOS")
    expected_stop = "eos" if generated[-1] in eos else "max_new_tokens"
    require(row["raw_output"].startswith(row["completion_text"]), f"{label}: raw/completion boundary")
    require(row["stop_reason"] == expected_stop, f"{label}: stop reason")
    require(expected_stop == "eos" or len(generated) == protocol["max_new_tokens"], f"{label}: premature stop")
    if tokenizer is not None:
        encoded = tokenizer(row["actual_input"]["prompt"], add_special_tokens=protocol["add_special_tokens"])["input_ids"]
        require(encoded == [token for token, active in zip(ids, mask) if active], f"{label}: input tokenization")
        for key, value in decode_completion(tokenizer, generated, 0, eos).items():
            require(row[key] == value, f"{label}: decoded boundary: {key}")


def audit_run(directory, questions_path, answers_path, tokenizer=None):
    directory = Path(directory)
    manifest = verify_run(directory)
    require(manifest["split"] == "dev" and manifest["expected_count"] == 500, "Only full dev runs may be compared")
    protocol = manifest["protocol"]["settings"]
    require(manifest["protocol"] == protocol_identity(protocol), "Scoring code or prompt changed")
    require(manifest["protocol_sha256"] == fingerprint(manifest["protocol"]), "Protocol fingerprint mismatch")
    require(manifest["questions_sha256"] == sha256(questions_path), "Question file hash mismatch")
    require(manifest["answers_sha256"] == sha256(answers_path), "Answer file hash mismatch")
    questions, answers = load_dataset(questions_path, answers_path)
    rows = read_jsonl(directory / "records.jsonl")
    indexed = index_rows(rows)
    validate_size(questions, "dev")
    require(indexed.keys() == questions.keys(), "Run IDs differ from full dev")
    for row in rows:
        audit_record(row, questions[row["id"]], answers[row["id"]], protocol, tokenizer)
    require(summarize(rows) == read_json(directory / "summary.json"), "Summary mismatch")
    return manifest, rows


def compare(before, after):
    left, right = index_rows(before), index_rows(after)
    require(left.keys() == right.keys(), "Comparisons require identical IDs")
    rows = []
    for key in sorted(left):
        a, b = left[key], right[key]
        for field in ("category", "question", "answer", "actual_input", "input_token_ids", "input_attention_mask", "generation_start"):
            require(a[field] == b[field], f"{key}: incomparable {field}")
        first, last = state(a), state(b)
        outcome = ("still_correct" if a["correct"] else "improved") if b["correct"] else ("regressed" if a["correct"] else "still_wrong")
        rows.append({"id": key, "category": a["category"], "before_state": first, "after_state": last,
                     "outcome": outcome, "before_errors": a["error_tags"], "after_errors": b["error_tags"],
                     "before_stop": a["stop_reason"], "after_stop": b["stop_reason"]})
    def aggregate(selected):
        matrix = {a: {b: 0 for b in STATES} for a in STATES}
        outcomes = {key: 0 for key in ("improved", "regressed", "still_correct", "still_wrong")}
        for row in selected:
            matrix[row["before_state"]][row["after_state"]] += 1
            outcomes[row["outcome"]] += 1
        return {"total": len(selected), "matrix": matrix, "outcomes": outcomes,
                "before": {s: sum(matrix[s].values()) for s in STATES},
                "after": {s: sum(matrix[t][s] for t in STATES) for s in STATES},
                "format_fixed": sum(matrix["format_error"][s] for s in ("call_error", "correct")),
                "format_fixed_but_still_wrong": matrix["format_error"]["call_error"],
                "after_call_errors": {tag: sum(r["after_state"] == "call_error" and tag in r["after_errors"] for r in selected) for tag in ERRORS}}
    return {"total": aggregate(rows), "categories": {c: aggregate([r for r in rows if r["category"] == c]) for c in CATEGORIES},
            "error_policy": "Scorer tags are multi-label and hierarchical; do not add overlapping counts.", "rows": rows}


def write_comparison(output, name, before, after):
    result = compare(before, after)
    rows = result.pop("rows")
    write_json(output / f"{name}.json", result)
    with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ";".join(v) if isinstance(v, list) else v for k, v in row.items()})
    groups = {}
    for row in rows:
        groups.setdefault(f'{row["before_state"]}__to__{row["after_state"]}', []).append(row["id"])
    for a in STATES:
        for b in STATES:
            groups.setdefault(f"{a}__to__{b}", [])
    write_json(output / f"{name}-ids.json", dict(sorted(groups.items())))
    indexed_before, indexed_after = index_rows(before), index_rows(after)
    cases = []
    # Deterministic coverage, not hand-picked successes: first ID per category/transition,
    # then first ID per category/residual tag. Full evidence remains in both record files.
    for category in CATEGORIES:
        buckets = {f"{a}->{b}": [r for r in rows if r["category"] == category and r["before_state"] == a and r["after_state"] == b]
                   for a in STATES for b in STATES}
        buckets.update({f"after:{tag}": [r for r in rows if r["category"] == category and r["after_state"] == "call_error" and tag in r["after_errors"]] for tag in ERRORS})
        for reason, candidates in buckets.items():
            if candidates:
                key = candidates[0]["id"]
                a, b = indexed_before[key], indexed_after[key]
                cases.append({"selection": f"{category}/{reason}: lexicographically first ID", "id": key,
                              "category": category, "request": a["question"]["request"], "answer": a["answer"],
                              "before": {k: a[k] for k in ("raw_output", "completion_text", "parsed", "correct", "error_tags")},
                              "after": {k: b[k] for k in ("raw_output", "completion_text", "parsed", "correct", "error_tags")}})
    write_json(output / f"{name}-cases.json", cases)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="results/base-v1/dev")
    parser.add_argument("--main", default="results/stage2/dev")
    parser.add_argument("--half", default="results/stage2-half/dev")
    parser.add_argument("--questions", default="private/course-dev/dev.questions.jsonl")
    parser.add_argument("--answers", default="private/course-dev/dev.answers.jsonl")
    parser.add_argument("--tokenizer", help="Local fixed tokenizer; additionally verify every input/output token boundary")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    manifests, records, audits = {}, {}, {}
    for name, directory in (("base", args.base), ("stage2", args.main), ("stage2-half", args.half)):
        manifest, rows = audit_run(directory, args.questions, args.answers, tokenizer)
        manifests[name], records[name] = manifest, rows
        audits[name] = {"directory": directory, "records_sha256": sha256(Path(directory) / "records.jsonl"),
                        "manifest_sha256": sha256(Path(directory) / "manifest.json"), "rescored": len(rows),
                        "boundary_checks": len(rows), "tokenizer_checks": len(rows) if tokenizer else 0,
                        "stop_counts": dict(sorted(Counter(row["stop_reason"] for row in rows).items())),
                        "length_limited_correct": sum(row["stop_reason"] == "max_new_tokens" and row["correct"] for row in rows),
                        "valid_array_with_nonempty_suffix": sum(
                            bool(row["completion_text"].lstrip()[DECODER.raw_decode(row["completion_text"].lstrip())[1]:].strip())
                            for row in rows if "format" not in row["error_tags"])}
        ref = manifests["base"]
        for field in ("protocol", "protocol_sha256", "questions_sha256", "answers_sha256"):
            require(manifest[field] == ref[field], f"{name}: incompatible {field}")
        require(manifest["model"]["base"] == ref["model"]["base"], f"{name}: different Base")
        for field in ("versions", "generation_config", "tokenizer_class", "device", "batch_size", "gpu"):
            require(manifest["runtime"][field] == ref["runtime"][field], f"{name}: runtime differs: {field}")
        if name != "base":
            expected = read_json(f"reports/lqr/{name}/sha256.json")
            adapter = manifest["model"]["adapter"]["files"]
            for filename, digest in adapter.items():
                require(expected.get(f"models/{name}/{filename}") == digest, f"{name}: unverified adapter file {filename}")
            require("adapter_model.safetensors" in adapter and "adapter_config.json" in adapter, f"{name}: incomplete adapter")
            require(manifest["runtime"]["active_adapters"] == ["default"], f"{name}: inactive adapter")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", audits)
    write_comparison(output, "base-to-stage2", records["base"], records["stage2"])
    write_comparison(output, "stage2-to-half", records["stage2"], records["stage2-half"])
    for name, rows in records.items():
        write_json(output / f"{name}-rebuilt-summary.json", summarize(rows))
    print("Audited 1500 records; exported two 500-ID comparisons")


if __name__ == "__main__":
    main()
