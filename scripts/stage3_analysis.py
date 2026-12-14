"""Audit stage 3 dev and rebuild the preregistered negative-example contrast."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import index_rows, read_json, sha256, write_json
from evaluation.reporting import summarize
from evaluation.scoring import DECODER
from scripts.stage2_analysis import CATEGORIES, audit_run, compare, require, state, write_comparison

RUNS = ("base-v1", "stage2", "stage3", "stage3-ablation")
PREREGISTRATION = "https://github.com/weixiwency/fine-tune-LLM/issues/3#issuecomment-7689779369"


def validate_comparable(name, manifest, reference):
    for field in ("protocol", "protocol_sha256", "questions_sha256", "answers_sha256", "split", "expected_count"):
        require(manifest[field] == reference[field], f"{name}: incompatible {field}")
    require(manifest["model"]["base"] == reference["model"]["base"], f"{name}: different Base")
    for field in ("versions", "generation_config", "tokenizer_class", "device", "batch_size", "gpu"):
        require(manifest["runtime"][field] == reference["runtime"][field], f"{name}: runtime differs: {field}")
    expected_stage = "base" if name == "base-v1" else "stage2" if name == "stage2" else "stage3"
    require(manifest["stage"] == manifest["model"]["stage"] == expected_stage, f"{name}: wrong stage")
    if name != "base-v1":
        expected = read_json(f"reports/lqr/{name}/sha256.json")
        prefix = f"models/{name}/"
        files = {path[len(prefix):]: digest for path, digest in expected.items() if path.startswith(prefix)}
        require(manifest["model"]["adapter"]["files"] == files, f"{name}: wrong or incomplete adapter")
        require(manifest["runtime"]["active_adapters"] == ["default"], f"{name}: inactive adapter")


def decision_metrics(rows):
    """Count valid empty/nonempty calls separately from malformed output."""
    result = {}
    for category in (*CATEGORIES, "other_four", "all"):
        subset = [r for r in rows if category == "all" or r["category"] == category or
                  (category == "other_four" and r["category"] != "irrelevance")]
        valid = [r for r in subset if state(r) != "format_error"]
        result[category] = {
            "n": len(subset), "correct": sum(r["correct"] for r in subset),
            "invalid": len(subset) - len(valid),
            "false_calls": sum(r["category"] == "irrelevance" and bool(r["parsed"]) for r in valid),
            "false_refusals": sum(r["category"] != "irrelevance" and r["parsed"] == [] for r in valid),
        }
    return result


def preregistered_contrast(main, control):
    target_delta = main["irrelevance"]["correct"] - control["irrelevance"]["correct"]
    false_calls_delta = main["irrelevance"]["false_calls"] - control["irrelevance"]["false_calls"]
    return {
        "target_correct_delta": target_delta,
        "target_false_call_delta": false_calls_delta,
        "directional_support": target_delta > 0 and false_calls_delta < 0,
        "target_format_error_delta": main["irrelevance"]["invalid"] - control["irrelevance"]["invalid"],
        "other_four_correct_delta": main["other_four"]["correct"] - control["other_four"]["correct"],
        "other_four_false_refusal_delta": main["other_four"]["false_refusals"] - control["other_four"]["false_refusals"],
        "overall_correct_delta": main["all"]["correct"] - control["all"]["correct"],
    }


def write_trajectory(output, records):
    indexed = {name: index_rows(rows) for name, rows in records.items()}
    fields = ["id", "category"] + [f"{name}_{field}" for name in RUNS for field in ("state", "correct", "errors", "stop")]
    with (output / "trajectory.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key in sorted(indexed["base-v1"]):
            row = {"id": key, "category": indexed["base-v1"][key]["category"]}
            for name in RUNS:
                current = indexed[name][key]
                row.update({f"{name}_state": state(current), f"{name}_correct": current["correct"],
                            f"{name}_errors": ";".join(current["error_tags"]), f"{name}_stop": current["stop_reason"]})
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", help="Local tokenizer directory enables full input/output token verification")
    args = parser.parse_args()
    output = Path(args.output)
    require(not output.exists(), "Analysis directory already exists")
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    records, manifests, audit, metrics = {}, {}, {}, {}
    for name in RUNS:
        directory = Path("results") / name / "dev"
        manifest, rows = audit_run(directory, "private/course-dev/dev.questions.jsonl",
                                   "private/course-dev/dev.answers.jsonl", tokenizer)
        manifests[name], records[name] = manifest, rows
        validate_comparable(name, manifest, manifests["base-v1"])
        audit[name] = {
            "directory": str(directory), "records_sha256": sha256(directory / "records.jsonl"),
            "manifest_sha256": sha256(directory / "manifest.json"), "rescored": len(rows),
            "boundary_checks": len(rows), "tokenizer_checks": len(rows) if tokenizer else 0,
            "stop_counts": dict(sorted(Counter(row["stop_reason"] for row in rows).items())),
            "length_limited_correct": sum(row["stop_reason"] == "max_new_tokens" and row["correct"] for row in rows),
            "valid_array_with_nonempty_suffix": sum(
                bool(row["completion_text"].lstrip()[DECODER.raw_decode(row["completion_text"].lstrip())[1]:].strip())
                for row in rows if "format" not in row["error_tags"]),
        }
        metrics[name] = decision_metrics(rows)
    # Cross-check against hyw's pre-published implementation and training provenance.
    from scripts.hyw_dev import analyze
    independent = analyze(future=True)
    for name in RUNS:
        for group, values in metrics[name].items():
            for field, value in values.items():
                require(value == independent["metrics"][name][group][field], f"hyw mismatch: {name}/{group}/{field}")
    contrast = preregistered_contrast(metrics["stage3"], metrics["stage3-ablation"])
    for key, value in independent["main_minus_ablation"].items():
        require(contrast[key] == value, f"Predeclared contrast mismatch: {key}")
    # Reject ID/input mismatches before writing any deliverables.
    first = compare(records["base-v1"], records["stage2"])
    first.pop("rows")
    require(first == read_json("reports/lwx-stage2-v1/analysis/base-to-stage2.json"), "Earlier transition changed")
    compare(records["stage2"], records["stage3"])
    compare(records["stage3-ablation"], records["stage3"])
    output.mkdir(parents=True)
    write_json(output / "audit.json", audit)
    write_json(output / "decision-metrics.json", {"preregistration": PREREGISTRATION, "metrics": metrics,
               "main_minus_ablation": contrast,
               "main_minus_stage2": preregistered_contrast(metrics["stage3"], metrics["stage2"]),
               "scope": "Directional support is descriptive for seed 42; includes supervision-length and replacement effects."})
    write_json(output / "hyw-comparison-rebuilt.json", independent)
    for a, b, name in (("base-v1", "stage2", "base-to-stage2"), ("stage2", "stage3", "stage2-to-stage3"),
                       ("stage3-ablation", "stage3", "ablation-to-stage3")):
        write_comparison(output, name, records[a], records[b])
    write_trajectory(output, records)
    write_json(output / "decision-ids.json", {
        name: {"irrelevance_correct": sorted(r["id"] for r in rows if r["category"] == "irrelevance" and r["correct"]),
               "irrelevance_false_calls": sorted(r["id"] for r in rows if r["category"] == "irrelevance" and state(r) != "format_error" and r["parsed"]),
               "irrelevance_format_errors": sorted(r["id"] for r in rows if r["category"] == "irrelevance" and state(r) == "format_error"),
               "other_four_false_refusals": sorted(r["id"] for r in rows if r["category"] != "irrelevance" and state(r) != "format_error" and r["parsed"] == [])}
        for name, rows in records.items()})
    for name, rows in records.items():
        write_json(output / f"{name}-rebuilt-summary.json", summarize(rows))
    print("Audited 2000 records; both primary transitions and preregistered ablation cross-checked")


if __name__ == "__main__":
    main()
