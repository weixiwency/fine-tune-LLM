"""Run bookkeeping and a one-shot, three-model final test protocol."""

from datetime import datetime, timezone
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time

from . import SCORER_VERSION
from .data import load_dataset, read_json, read_jsonl, select_ids, sha256, write_json
from .inference import HFGenerator, model_identity, validate_protocol
from .reporting import summarize
from .scoring import score


def source_hashes():
    return {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))}


def protocol_identity(protocol):
    validate_protocol(protocol)
    return {"settings": protocol, "system_sha256": sha256(protocol["system_prompt"]),
            "user_format_sha256": sha256(protocol["user_message_format"]),
            "scorer_version": SCORER_VERSION, "source_sha256": source_hashes()}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_size(questions, split):
    expected = {"dev": 500, "test": 750, "quick100": 100}.get(split)
    if expected and len(questions) != expected:
        raise ValueError(f"{split} must contain exactly {expected} questions")
    if split in ("dev", "test"):
        from .course import CATEGORY_COUNTS
        counts = Counter(row["category"] for row in questions.values())
        expected_counts = CATEGORY_COUNTS if split == "dev" else {key: count * 3 // 2 for key, count in CATEGORY_COUNTS.items()}
        if counts != expected_counts:
            raise ValueError(f"{split} category counts differ from the course split: {counts}")
    if split == "dev" and "simple_363" not in questions:
        raise ValueError("Full dev must include simple_363 for the namespace regression")


def run(spec, protocol, questions_path, answers_path, output, split, ids_path=None,
        generator_factory=HFGenerator):
    questions, answers = load_dataset(questions_path, answers_path)
    if split == "quick100":
        validate_size(questions, "dev")
        if not ids_path:
            raise ValueError("Quick100 requires the course ID list; no invented subset")
        questions = select_ids(questions, ids_path)
    elif ids_path:
        raise ValueError("ID filtering is allowed only for Quick100")
    validate_size(questions, split)
    identity = protocol_identity(protocol)
    # Validate every template before opening output files or loading model weights.
    from .inference import build_prompt
    for question in questions.values():
        build_prompt(question, protocol)
    metadata = {
        "status": "running", "split": split, "stage": spec["stage"],
        "started_at": datetime.now(timezone.utc).isoformat(),
        "protocol": identity, "protocol_sha256": fingerprint(identity),
        "questions_sha256": sha256(questions_path), "answers_sha256": sha256(answers_path),
        "ids_sha256": sha256(ids_path) if ids_path else None,
        "model": model_identity(spec), "expected_count": len(questions),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", metadata)
    try:
        started = time.perf_counter()
        generator = generator_factory(spec, protocol)
        metadata["runtime"] = generator.metadata
        write_json(output / "manifest.json", metadata)
        records = []
        question_rows = list(questions.values())
        batch_size = protocol.get("batch_size", 1)
        with (output / "records.jsonl").open("x", encoding="utf-8") as stream:
            for begin in range(0, len(question_rows), batch_size):
                batch = question_rows[begin:begin + batch_size]
                generated_rows = (generator.generate_many(batch) if hasattr(generator, "generate_many")
                                  else [generator.generate(question) for question in batch])
                if len(generated_rows) != len(batch):
                    raise RuntimeError("Generator returned a different number of rows")
                for question, generated in zip(batch, generated_rows):
                    row = {"id": question["id"], "category": question["category"],
                           "question": question, "answer": answers[question["id"]],
                           **generated, **score(question, answers[question["id"]], generated["completion_text"])}
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    records.append(row)
                stream.flush()
                print(f"{spec['stage']} {split}: {len(records)}/{len(questions)}", flush=True)
        summary = summarize(records)
        write_json(output / "summary.json", summary)
        metadata.update(status="complete", records_sha256=sha256(output / "records.jsonl"),
                        summary_sha256=sha256(output / "summary.json"),
                        elapsed_seconds=time.perf_counter() - started,
                        completed_at=datetime.now(timezone.utc).isoformat())
        write_json(output / "manifest.json", metadata)
        return summary
    except Exception as error:
        metadata.update(status="failed", failure_type=type(error).__name__, failure=str(error))
        write_json(output / "manifest.json", metadata)
        raise


def verify_run(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete run: {directory}")
    for kind in ("records", "summary"):
        path = directory / ("records.jsonl" if kind == "records" else "summary.json")
        if sha256(path) != manifest[f"{kind}_sha256"]:
            raise ValueError(f"Changed {kind}: {directory}")
    records = read_jsonl(directory / "records.jsonl")
    if len(records) != manifest["expected_count"]:
        raise ValueError("Run record count differs from manifest")
    if summarize(records) != read_json(directory / "summary.json"):
        raise ValueError("Summary cannot be reconstructed from records")
    return manifest


def freeze(plan_path, output):
    """A plan binds three completed dev runs, reviewers, models and unseen test files."""
    plan = read_json(plan_path)
    protocol = read_json(plan["protocol"])
    identity = protocol_identity(protocol)
    if not all(isinstance(plan.get(key), str) and plan[key].strip() for key in ("hyw_review", "lqr_review", "simple_363_review")):
        raise ValueError("Record hyw/lqr independent review and actual simple_363 regression evidence")
    if set(plan["models"]) != {"base", "stage2", "stage3"}:
        raise ValueError("Freeze requires all three model stages")
    models, base_identity, dev_data = {}, None, None
    for stage, entry in plan["models"].items():
        spec = read_json(entry["spec"])
        model = model_identity(spec)
        if spec["stage"] != stage:
            raise ValueError("Stage key differs from model manifest")
        manifest = verify_run(entry["dev_run"])
        if (manifest["split"] != "dev" or manifest["expected_count"] != 500
                or manifest["model"] != model or manifest["protocol"] != identity):
            raise ValueError(f"{stage}: dev was not run with the frozen model/protocol")
        data_identity = (manifest["questions_sha256"], manifest["answers_sha256"])
        if base_identity is not None and (base_identity != model["base"] or dev_data != data_identity):
            raise ValueError("All stages must share the same Base and full dev dataset")
        base_identity, dev_data = model["base"], data_identity
        models[stage] = {"spec": spec, "identity": model, "dev_manifest_sha256": sha256(Path(entry["dev_run"]) / "manifest.json")}
    frozen = {"protocol": protocol, "protocol_identity": identity, "models": models,
              "reviews": {key: plan[key] for key in ("hyw_review", "lqr_review", "simple_363_review")},
              "test_questions": plan["test_questions"], "test_answers": plan["test_answers"],
              "test_format": plan.get("test_format", "normalized"),
              "test_questions_sha256": sha256(plan["test_questions"]),
              "test_answers_sha256": sha256(plan["test_answers"]),
              "frozen_at": datetime.now(timezone.utc).isoformat()}
    if frozen["test_format"] not in ("normalized", "course"):
        raise ValueError("test_format must be normalized or course")
    if frozen["test_format"] == "course":
        q, a = Path(plan["test_questions"]), Path(plan["test_answers"])
        if q.name != "test_questions.jsonl" or a != q.with_name("test_answers.jsonl"):
            raise ValueError("Course test paths must refer to the original paired files")
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, ensure_ascii=False, indent=2)
    return frozen


def final_test(frozen_path, output):
    frozen = read_json(frozen_path)
    if protocol_identity(frozen["protocol"]) != frozen["protocol_identity"]:
        raise ValueError("Evaluation code or protocol changed after freezing")
    for key in ("test_questions", "test_answers"):
        if sha256(frozen[key]) != frozen[key + "_sha256"]:
            raise ValueError("Test material changed after freezing")
    for entry in frozen["models"].values():
        if model_identity(entry["spec"]) != entry["identity"]:
            raise ValueError("Model changed after freezing")
    if Path(output).exists():
        raise FileExistsError(f"Final output already exists: {output}")
    # Exclusive sibling lock prevents accidentally rerunning this frozen test plan,
    # even if a different result directory is supplied. Failed runs need an audit.
    lock = Path(str(frozen_path) + ".started")
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"freeze_sha256": sha256(frozen_path), "output": str(output)}, stream)
    questions_path, answers_path = frozen["test_questions"], frozen["test_answers"]
    if frozen.get("test_format", "normalized") == "course":
        from .course import convert
        prepared = Path(output) / "prepared-test"
        convert(Path(questions_path).parent, prepared, "test")
        questions_path, answers_path = prepared / "test.questions.jsonl", prepared / "test.answers.jsonl"
    questions, _ = load_dataset(questions_path, answers_path)
    validate_size(questions, "test")
    summaries = {}
    for stage in ("base", "stage2", "stage3"):
        summaries[stage] = run(frozen["models"][stage]["spec"], frozen["protocol"],
                               questions_path, answers_path,
                               Path(output) / stage / "test", "test")
    write_json(Path(output) / "test_summary.json", summaries)
    return summaries
