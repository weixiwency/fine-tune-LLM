"""Preflight a frozen three-model test, or audit completed outputs without inference."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.course import convert
from evaluation.data import index_rows, load_dataset, read_json, read_jsonl, sha256, write_json
from evaluation.inference import build_prompt, model_identity
from evaluation.reporting import summarize
from evaluation.runner import protocol_identity, validate_size, verify_run
from scripts.stage2_analysis import audit_record, require
from scripts.stage3_analysis import validate_comparable

STAGES = ("base", "stage2", "stage3")


def audit_recovery(frozen_path, directory):
    marker_path = Path(str(frozen_path) + ".resume-started")
    if not marker_path.exists():
        require("recovery" not in read_json(directory / "stage2/test/manifest.json"), "Missing recovery lock")
        return None
    root = Path("reports/lwx-stage3-v1/interruption")
    marker, checkpoint = read_json(marker_path), read_json(root / "checkpoint.json")
    receipt, completion = read_json(root / "preflight.json"), read_json(root / "completion.json")
    manifest = read_json(directory / "stage2/test/manifest.json")
    require(marker["freeze_sha256"] == checkpoint["freeze_sha256"] == completion["freeze_sha256"] == sha256(frozen_path),
            "Recovery freeze mismatch")
    require(marker["preflight_sha256"] == sha256(root / "preflight.json"), "Recovery preflight changed")
    require(receipt["checkpoint_sha256"] == sha256(root / "checkpoint.json"), "Recovery checkpoint changed")
    require(sha256(root / "stage2-manifest-before.json") == checkpoint["stage2_manifest_sha256"], "Original partial manifest changed")
    require(sha256("reports/lwx-stage3-v1/final-test.log") == checkpoint["original_log_sha256"], "Original run log changed")
    require(read_json(str(frozen_path) + ".started") == checkpoint["original_lock"], "Original one-shot lock changed")
    require(sha256(directory / "base/test/records.jsonl") == checkpoint["base_records_sha256"], "Completed Base was replaced")
    data = (directory / "stage2/test/records.jsonl").read_bytes()
    prefix = data[:checkpoint["stage2_prefix_bytes"]]
    require(hashlib.sha256(prefix).hexdigest() == checkpoint["stage2_prefix_sha256"] == marker["stage2_prefix_sha256"],
            "Saved stage2 prefix was replaced")
    require(prefix.endswith(b"\n") and prefix.count(b"\n") == checkpoint["saved_records"] == marker["saved_records"],
            "Recovery prefix length mismatch")
    for key, value in marker.items():
        require(manifest["recovery"][key] == value, "Stage2 recovery metadata mismatch")
    require(manifest["runtime"] == read_json(root / "stage2-manifest-before.json")["runtime"], "Recovery runtime changed")
    require(completion["preserved_base_records"] == 750 and completion["preserved_stage2_records"] == checkpoint["saved_records"]
            and completion["new_stage2_records"] == 750 - checkpoint["saved_records"] and completion["new_stage3_records"] == 750,
            "Recovery completion counts mismatch")
    return {"audited_recovery": True, "preserved_base_records": 750,
            "preserved_stage2_records": checkpoint["saved_records"],
            "stage2_prefix_sha256": checkpoint["stage2_prefix_sha256"],
            "new_stage2_records": completion["new_stage2_records"], "new_stage3_records": 750,
            "original_lock_and_prefix_preserved": True}


def check_plan(frozen):
    require(set(frozen["models"]) == set(STAGES), "Final test requires exactly three main models")
    for stage in STAGES:
        require(frozen["models"][stage]["spec"] == read_json(f"configs/{stage}.json"), f"{stage}: not the fixed main model")
        run = "base-v1" if stage == "base" else stage
        require(frozen["models"][stage]["dev_manifest_sha256"] == sha256(f"results/{run}/dev/manifest.json"),
                f"{stage}: frozen dev evidence changed")
    require(frozen["protocol_identity"] == protocol_identity(frozen["protocol"]), "Frozen protocol changed")
    for kind in ("questions", "answers"):
        require(sha256(frozen[f"test_{kind}"]) == frozen[f"test_{kind}_sha256"], f"Frozen test {kind} changed")
    require(frozen["test_format"] == "course", "Expected original course test")


def preflight(frozen, tokenizer):
    """Validate only shape, provenance and context limits after freezing; no inference."""
    for stage in STAGES:
        entry = frozen["models"][stage]
        require(model_identity(entry["spec"]) == entry["identity"], f"{stage}: weights changed")
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "prepared"
        conversion = convert(Path(frozen["test_questions"]).parent, output, "test")
        questions, _ = load_dataset(output / "test.questions.jsonl", output / "test.answers.jsonl")
        validate_size(questions, "test")
        protocol = frozen["protocol"]
        lengths = [len(tokenizer(build_prompt(q, protocol)["prompt"],
                                 add_special_tokens=protocol["add_special_tokens"])["input_ids"])
                   for q in questions.values()]
        require(max(lengths) <= protocol["max_input_tokens"], "Frozen test exceeds input limit")
        context = read_json("artifacts/base/model/config.json")["max_position_embeddings"]
        require(max(lengths) + protocol["max_new_tokens"] <= context, "Frozen test exceeds model context")
        return {"question_count": len(lengths), "category_counts": conversion["category_counts"],
                "max_prompt_tokens": max(lengths), "max_input_tokens": protocol["max_input_tokens"],
                "max_new_tokens": protocol["max_new_tokens"], "conversion": conversion,
                "main_models_verified": list(STAGES), "model_inference_performed": False}


def check_binding(manifest, frozen, stage, qhash, ahash):
    require(manifest["split"] == "test" and manifest["expected_count"] == 750, "Expected full 750-question test")
    require(manifest["model"] == frozen["models"][stage]["identity"], f"{stage}: wrong frozen model")
    require(manifest["stage"] == stage, "Stage mismatch")
    require(manifest["protocol"] == frozen["protocol_identity"], "Test protocol differs from freeze")
    require(manifest["questions_sha256"] == qhash and manifest["answers_sha256"] == ahash, "Test input hash mismatch")


def audit(frozen_path, frozen, directory, tokenizer, output):
    lock = read_json(str(frozen_path) + ".started")
    require(lock == {"freeze_sha256": sha256(frozen_path), "output": str(directory)}, "One-shot execution lock mismatch")
    require({p.name for p in directory.iterdir() if p.is_dir()} == {*STAGES, "prepared-test"}, "Unexpected final model directories")
    prepared = directory / "prepared-test"
    with tempfile.TemporaryDirectory() as temp:
        rebuilt = Path(temp) / "prepared"
        convert(Path(frozen["test_questions"]).parent, rebuilt, "test")
        for file in rebuilt.iterdir():
            require(file.read_bytes() == (prepared / file.name).read_bytes(), f"Changed test conversion: {file.name}")
    qpath, apath = prepared / "test.questions.jsonl", prepared / "test.answers.jsonl"
    questions, answers = load_dataset(qpath, apath)
    validate_size(questions, "test")
    summary, evidence = {}, {}
    reference = None
    for stage in STAGES:
        folder = directory / stage / "test"
        manifest = verify_run(folder)
        check_binding(manifest, frozen, stage, sha256(qpath), sha256(apath))
        dev_name = "base-v1" if stage == "base" else stage
        dev = read_json(f"results/{dev_name}/dev/manifest.json")
        for field in ("versions", "python", "cuda", "generation_config", "tokenizer_class",
                      "device", "batch_size", "gpu", "active_adapters"):
            require(manifest["runtime"][field] == dev["runtime"][field],
                    f"{stage}: test runtime differs from frozen dev: {field}")
        reference = manifest if reference is None else reference
        validate_comparable("base-v1" if stage == "base" else stage, manifest, reference)
        rows = read_jsonl(folder / "records.jsonl")
        require(index_rows(rows).keys() == questions.keys(), f"{stage}: test IDs differ")
        for row in rows:
            audit_record(row, questions[row["id"]], answers[row["id"]], frozen["protocol"], tokenizer)
        summary[stage] = summarize(rows)
        require(summary[stage] == read_json(folder / "summary.json"), f"{stage}: summary mismatch")
        evidence[stage] = {"records_sha256": sha256(folder / "records.jsonl"),
                           "manifest_sha256": sha256(folder / "manifest.json"), "rescored": len(rows),
                           "boundary_checks": len(rows), "tokenizer_checks": len(rows) if tokenizer else 0,
                           "stop_counts": dict(sorted(Counter(row["stop_reason"] for row in rows).items()))}
    require(summary == read_json(directory / "test_summary.json"), "Combined test summary mismatch")
    recovery = audit_recovery(frozen_path, directory)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", {"freeze_sha256": sha256(frozen_path), "models": evidence,
                                      "recovery": recovery})
    for stage in STAGES:
        write_json(output / f"{stage}-rebuilt-summary.json", summary[stage])
        require((output / f"{stage}-rebuilt-summary.json").read_bytes() ==
                (directory / stage / "test/summary.json").read_bytes(), "Rebuilt summary differs bytewise")
    write_json(output / "test-summary.json", summary)
    print("Audited 2250 frozen test records and original-to-normalized conversion; no inference repeated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "audit"))
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/final-v1"))
    parser.add_argument("--tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists")
    frozen = read_json(args.frozen)
    check_plan(frozen)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    if args.action == "preflight":
        require(tokenizer is not None, "Preflight requires the fixed tokenizer")
        require(not Path(str(args.frozen) + ".started").exists(), "Frozen test has already started")
        write_json(args.output, {"freeze_sha256": sha256(args.frozen), **preflight(frozen, tokenizer)})
        print("Frozen test preflight passed; no model inference performed")
    else:
        audit(args.frozen, frozen, args.results, tokenizer, args.output)


if __name__ == "__main__":
    main()
