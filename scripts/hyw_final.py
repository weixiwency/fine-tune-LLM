"""Portable read-only audit of #9; derive decision transitions, regressions and parallel-call counts."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.course import normalize
from evaluation.data import index_rows, load_dataset, read_json, read_jsonl, sha256
from evaluation.reporting import summarize
from evaluation.runner import validate_size, verify_run
from scripts.final_test_audit import STAGES, audit_recovery, check_binding, check_plan
from scripts.hyw_dev import analyze, kind, summary
from scripts.stage2_analysis import audit_record, audit_run, compare, require
from scripts.stage3_analysis import validate_comparable
from scripts.verify_stage3_delivery import verify_materials

REPORT = Path("reports/hyw/stage3-v1")
UPSTREAM = Path("reports/lwx-stage3-v1")
FROZEN = Path("configs/final-v1/frozen.json")
FINAL = Path("results/final-v1")


class Backend:
    def __init__(self):
        from tokenizers import Tokenizer
        self.model = Tokenizer.from_file("artifacts/base/model/tokenizer.json")

    def __call__(self, text, add_special_tokens):
        return {"input_ids": self.model.encode(text, add_special_tokens=add_special_tokens).ids}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return self.model.decode(ids, skip_special_tokens=skip_special_tokens)


def frozen_test(tokenizer):
    frozen = read_json(FROZEN)
    check_plan(frozen)
    require(read_json(str(FROZEN)+".started") ==
            {"freeze_sha256": sha256(FROZEN), "output": FINAL.as_posix()}, "Frozen lock mismatch")
    require({p.name for p in FINAL.iterdir() if p.is_dir()} == {*STAGES, "prepared-test"}, "Unexpected run")
    original = normalize(read_jsonl(frozen["test_questions"]), read_jsonl(frozen["test_answers"]))
    q, a = [FINAL / "prepared-test" / f"test.{name}.jsonl" for name in ("questions", "answers")]
    for path, rows in zip((q, a), original):
        data = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in rows)
        require(data.encode() == path.read_bytes(), "Changed test conversion")
    questions, answers = load_dataset(q, a)
    validate_size(questions, "test")
    reference = None
    metrics, rebuilt = {}, {}
    for stage in STAGES:
        folder = FINAL / stage / "test"
        manifest = verify_run(folder)
        check_binding(manifest, frozen, stage, sha256(q), sha256(a))
        name = "base-v1" if stage == "base" else stage
        reference = reference or manifest
        validate_comparable(name, manifest, reference)
        runtime = read_json(f"results/{name}/dev/manifest.json")["runtime"]
        for field in ("versions", "python", "cuda", "generation_config", "tokenizer_class",
                      "device", "batch_size", "gpu", "active_adapters"):
            require(runtime[field] == manifest["runtime"][field], f"{stage}: different {field}")
        rows = read_jsonl(folder / "records.jsonl")
        require(index_rows(rows).keys() == questions.keys(), "Wrong test IDs")
        for r in rows:
            audit_record(r, questions[r["id"]], answers[r["id"]], frozen["protocol"], tokenizer)
        rebuilt[stage] = summarize(rows)
        require(rebuilt[stage] == read_json(folder/"summary.json"), "Test rescore failed")
        metrics[stage] = summary(rows)
    require(rebuilt == read_json(FINAL/"test_summary.json"), "Test summary mismatch")
    recovery = audit_recovery(FROZEN, FINAL)
    require(recovery == read_json(UPSTREAM/"final-audit/audit.json")["recovery"], "Recovery mismatch")
    return metrics, recovery


def reason(row):
    if kind(row) == "false_refusal":
        return "false_refusal"
    return row["error_tags"][0] if row["error_tags"] else "correct"


def paired(left, right):
    comparison = compare(left, right)
    before, after = index_rows(left), index_rows(right)
    grouped = defaultdict(list)
    for key in sorted(before):
        a, b = before[key], after[key]
        if a["category"] == "irrelevance":
            grouped[f"{kind(a)} -> {kind(b)}"].append(key)
        elif b["correct"] and not a["correct"]:
            grouped["other_improved"].append(key)
        elif a["correct"] and not b["correct"]:
            grouped["lost_" + reason(b)].append(key)
    return {"by_category": {k: v["outcomes"] for k,v in comparison["categories"].items()},
            "counts": {k: len(v) for k,v in grouped.items()}, "ids": dict(grouped)}


def parallel(rows):
    result = {}
    for cat in ("parallel", "parallel_multiple"):
        subset = [r for r in rows if r["category"] == cat]
        errors = Counter(reason(r) for r in subset)
        calls = Counter()
        for r in subset:
            if reason(r) == "call_count":
                calls["too_few" if len(r["parsed"]) < len(r["answer"]["calls"]) else "too_many"] += 1
        require(sum(calls.values()) == errors["call_count"], "Call count mismatch")
        result[cat] = {"outcomes": dict(errors), "count_direction": dict(calls)}
    return result


def rebuild(tokenizer=None):
    counts = verify_materials()
    check = analyze(True)
    require(check == read_json(UPSTREAM/"analysis/hyw-comparison-rebuilt.json"), "Independent dev mismatch")
    dev, metrics, training = {}, {}, {}
    for name in ("base-v1","stage2","stage2-half","stage3-ablation","stage3"):
        m, rows = audit_run(f"results/{name}/dev", "private/course-dev/dev.questions.jsonl",
                            "private/course-dev/dev.answers.jsonl", tokenizer)
        if name == "base-v1":
            ref = m
        if name != "stage2-half":
            validate_comparable(name, m, ref)
        else:
            require(m["protocol"] == ref["protocol"] and m["model"]["base"] == ref["model"]["base"],
                    "Half-rate protocol mismatch")
            hashes = read_json("reports/lqr/stage2-half/sha256.json")
            require(m["model"]["adapter"]["files"]["adapter_model.safetensors"] ==
                    hashes["models/stage2-half/adapter_model.safetensors"], "Wrong half-rate adapter")
        if name != "base-v1":
            folder = Path("reports/lqr")/name
            log = read_json(folder/"summary.json")
            cfg = read_json(folder/"config.json")["training"]
            expected = read_json("configs/training.json")
            if name == "stage2-half":
                expected["learning_rate"] /= 2
            require(cfg == expected, f"{name}: config drift")
            require(log["supervised_tokens_seen"] == read_json(folder/"data.json")["train_stats"]["supervised"]["sum"],
                    "Supervision mismatch")
            training[name] = log
        dev[name] = rows
        metrics[name] = summary(rows)
    for x,y in (("stage2","stage2-half"),("stage3","stage3-ablation")):
        require(training[x]["order_sha256"] == training[y]["order_sha256"], "Sample order differs")
    test, recovery = frozen_test(tokenizer)
    return dict(upstream_files=counts, dev=metrics, test=test, training=training,
                freeze_sha256=sha256(FROZEN), recovery=recovery,
                hypothesis=check["main_minus_ablation"],
                parallel={k:parallel(v) for k,v in dev.items()},
                false_refusals={r["id"]:{k:reason(index_rows(dev[k])[r["id"]]) for k in dev}
                                for r in dev["stage3"] if kind(r)=="false_refusal"},
                matched={name:paired(dev[name],dev["stage3"]) for name in ("stage2","stage3-ablation")},
                learning_rate=compare(dev["stage2"],dev["stage2-half"])["total"]["outcomes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", action="store_true", help="Also encode/decode with tokenizers 0.22.2")
    parser.add_argument("--output", type=Path, help="New file only. Default verifies committed evidence.")
    args = parser.parse_args()
    result = rebuild(Backend() if args.tokens else None)
    data = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode()
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as f:
            f.write(data)
    else:
        require((REPORT/"evidence.json").read_bytes() == data, "Different final evidence")
    print("Verified 2500 dev + 2250 test records. Extra token checks:", args.tokens)
    print(result["hypothesis"])
