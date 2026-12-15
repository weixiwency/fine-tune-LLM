"""Audited recovery of this interrupted frozen test, preserving every saved record."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.course import convert
from evaluation.data import load_dataset, read_json, read_jsonl, sha256, write_json
from evaluation.inference import HFGenerator, model_identity
from evaluation.reporting import summarize
from evaluation.runner import fingerprint, run, validate_size, verify_run
from evaluation.scoring import score
from scripts.final_test_audit import check_binding, check_plan
from scripts.stage2_analysis import audit_record, require

FROZEN = Path("configs/final-v1/frozen.json")
OUTPUT = Path("results/final-v1")
EVIDENCE = Path("reports/lwx-stage3-v1/interruption")


def validate_prefix(rows, question_rows, batch_size, expected_count):
    require(len(rows) == expected_count and 0 < len(rows) < len(question_rows), "Unexpected saved prefix count")
    require(len(rows) % batch_size == 0, "Cannot resume a partial batch without changing padding")
    require([r["id"] for r in rows] == [q["id"] for q in question_rows[:len(rows)]],
            "Saved records are not the exact ordered prefix")


def context():
    frozen = read_json(FROZEN)
    check_plan(frozen)
    checkpoint = read_json(EVIDENCE / "checkpoint.json")
    require(sha256(FROZEN) == checkpoint["freeze_sha256"], "Different frozen test")
    require(read_json(str(FROZEN) + ".started") == checkpoint["original_lock"], "Original one-shot lock changed")
    require(not Path(str(FROZEN) + ".resume-started").exists(), "Recovery has already started")
    require(not (OUTPUT / "stage3").exists() and not (OUTPUT / "test_summary.json").exists(), "Unexpected later results")
    require(sha256(OUTPUT / "base/test/records.jsonl") == checkpoint["base_records_sha256"], "Completed Base changed")
    base = verify_run(OUTPUT / "base/test")
    folder = OUTPUT / "stage2/test"
    require(sha256(folder / "manifest.json") == checkpoint["stage2_manifest_sha256"], "Partial manifest changed")
    require(sha256(folder / "records.jsonl") == checkpoint["stage2_prefix_sha256"], "Saved prefix changed")
    require((folder / "records.jsonl").read_bytes().endswith(b"\n"), "Incomplete JSONL record")
    manifest = read_json(folder / "manifest.json")
    require(manifest["status"] == "running", "Expected interrupted running manifest")
    require(not (folder / "summary.json").exists(), "Stage2 already completed")
    prepared = OUTPUT / "prepared-test"
    with tempfile.TemporaryDirectory() as temp:
        rebuilt = Path(temp) / "test"
        convert(Path(frozen["test_questions"]).parent, rebuilt, "test")
        for path in rebuilt.iterdir():
            require(path.read_bytes() == (prepared / path.name).read_bytes(), "Test conversion changed")
    qpath, apath = prepared / "test.questions.jsonl", prepared / "test.answers.jsonl"
    questions, answers = load_dataset(qpath, apath)
    validate_size(questions, "test")
    for stage, metadata in (("base", base), ("stage2", manifest)):
        check_binding(metadata, frozen, stage, sha256(qpath), sha256(apath))
        require(metadata["protocol_sha256"] == fingerprint(frozen["protocol_identity"]), "Protocol fingerprint changed")
    rows = read_jsonl(folder / "records.jsonl")
    validate_prefix(rows, list(questions.values()), frozen["protocol"]["batch_size"], checkpoint["saved_records"])
    return frozen, checkpoint, manifest, questions, answers, rows, qpath, apath


def audit():
    from transformers import AutoTokenizer
    frozen, checkpoint, manifest, questions, answers, rows, _, _ = context()
    tokenizer = AutoTokenizer.from_pretrained("artifacts/base/model", local_files_only=True, trust_remote_code=False)
    base_rows = read_jsonl(OUTPUT / "base/test/records.jsonl")
    require([r["id"] for r in base_rows] == list(questions), "Base IDs changed")
    for row in [*base_rows, *rows]:
        audit_record(row, questions[row["id"]], answers[row["id"]], frozen["protocol"], tokenizer)
    for stage in ("base", "stage2", "stage3"):
        entry = frozen["models"][stage]
        require(model_identity(entry["spec"]) == entry["identity"], f"{stage}: changed model")
    receipt = {"checkpoint_sha256": sha256(EVIDENCE / "checkpoint.json"),
               "freeze_sha256": sha256(FROZEN), "rescored": len(base_rows) + len(rows),
               "tokenizer_checks": len(base_rows) + len(rows),
               "saved_stage2_records": len(rows), "next_batch_start_0based": len(rows),
               "batch_size": frozen["protocol"]["batch_size"],
               "stage2_manifest_sha256": sha256(OUTPUT / "stage2/test/manifest.json"),
               "stage2_prefix_sha256": checkpoint["stage2_prefix_sha256"],
               "base_records_sha256": checkpoint["base_records_sha256"],
               "model_inference_performed": False, "audited_at": datetime.now(timezone.utc).isoformat()}
    with (EVIDENCE / "preflight.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Recovery audit passed: {len(base_rows)} Base + {len(rows)} stage2 records, no inference")


def resume():
    frozen, checkpoint, manifest, questions, answers, rows, qpath, apath = context()
    receipt = read_json(EVIDENCE / "preflight.json")
    require(receipt["checkpoint_sha256"] == sha256(EVIDENCE / "checkpoint.json") and
            receipt["stage2_manifest_sha256"] == sha256(OUTPUT / "stage2/test/manifest.json") and
            receipt["stage2_prefix_sha256"] == sha256(OUTPUT / "stage2/test/records.jsonl"), "Recovery audit is stale")
    for stage in ("stage2", "stage3"):
        require(model_identity(frozen["models"][stage]["spec"]) == frozen["models"][stage]["identity"], "Model changed")
    generator = HFGenerator(frozen["models"]["stage2"]["spec"], frozen["protocol"])
    require(generator.metadata == manifest["runtime"], "Recovered runtime differs from original run")
    require(generator.generation.do_sample is False and generator.generation.num_beams == 1,
            "Recovery is limited to the original stateless greedy batches")
    marker = {"freeze_sha256": sha256(FROZEN), "preflight_sha256": sha256(EVIDENCE / "preflight.json"),
              "stage2_prefix_sha256": checkpoint["stage2_prefix_sha256"], "saved_records": len(rows),
              "started_at": datetime.now(timezone.utc).isoformat()}
    with Path(str(FROZEN) + ".resume-started").open("x", encoding="utf-8") as stream:
        json.dump(marker, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    started = time.perf_counter()
    folder = OUTPUT / "stage2/test"
    record_path = folder / "records.jsonl"
    prefix_bytes = record_path.stat().st_size
    question_rows = list(questions.values())
    batch_size = frozen["protocol"]["batch_size"]
    with record_path.open("a", encoding="utf-8") as stream:
        for begin in range(len(rows), len(question_rows), batch_size):
            batch = question_rows[begin:begin + batch_size]
            generated_rows = generator.generate_many(batch)
            require(len(generated_rows) == len(batch), "Wrong generated batch size")
            for question, generated in zip(batch, generated_rows):
                row = {"id": question["id"], "category": question["category"],
                       "question": question, "answer": answers[question["id"]],
                       **generated, **score(question, answers[question["id"]], generated["completion_text"])}
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
            stream.flush()
            print(f"stage2 test recovery: {len(rows)}/750", flush=True)
    require(hashlib.sha256(record_path.read_bytes()[:prefix_bytes]).hexdigest() == checkpoint["stage2_prefix_sha256"],
            "Original prefix was modified")
    summary = summarize(rows)
    write_json(folder / "summary.json", summary)
    manifest.update(status="complete", records_sha256=sha256(record_path), summary_sha256=sha256(folder / "summary.json"),
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.perf_counter() - started,
                    elapsed_seconds_scope="recovered stage2 segment only; original active elapsed time unavailable",
                    recovery={**marker, "original_prefix_bytes": prefix_bytes,
                              "original_manifest": str(EVIDENCE / "stage2-manifest-before.json"),
                              "new_records_generated": 750 - marker["saved_records"]})
    write_json(folder / "manifest.json", manifest)
    verify_run(folder)
    del generator
    import torch
    torch.cuda.empty_cache()
    third = run(frozen["models"]["stage3"]["spec"], frozen["protocol"], qpath, apath,
                OUTPUT / "stage3/test", "test")
    write_json(OUTPUT / "test_summary.json", {"base": read_json(OUTPUT / "base/test/summary.json"),
                                             "stage2": summary, "stage3": third})
    write_json(EVIDENCE / "completion.json", {"freeze_sha256": sha256(FROZEN), "preserved_base_records": 750,
               "preserved_stage2_records": marker["saved_records"], "new_stage2_records": 750 - marker["saved_records"],
               "new_stage3_records": 750, "original_prefix_preserved": True,
               "completed_at": datetime.now(timezone.utc).isoformat()})
    print("Frozen test completed; original Base and stage2 prefix preserved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "resume"))
    args = parser.parse_args()
    audit() if args.action == "audit" else resume()
