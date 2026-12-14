"""Reproduce lwx's page 2/4/7/8 checks for the exact reviewed final PDF. No inference."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import index_rows, read_json, read_jsonl, sha256
from evaluation.reporting import summarize
from evaluation.runner import protocol_identity, verify_run
from scripts.final_test_audit import audit_recovery, check_plan
from scripts.stage2_analysis import require
from scripts.stage3_analysis import decision_metrics
from scripts.validate_and_audit import benchmark_request

ROOT = Path("reports/lwx-final-review-v1")
PDF = Path("reports/hyw/stage3-v1/Project2.pdf")
PDF_SHA = "c3bdaccad2e6b02ee9a4463d6aee33449bf892b0f637c07d62761d2297af0015"
REPORT_SOURCE_SHA = "c5b5adf8aeda4de21f42a77f3e5ceeeff49a84e3d06b70a87c4754f5d740ac4b"
REVIEWED_COMMIT = "e2acd5647ffe90c202b10b7a48ef1530bb1c3e17"


def normalized(text):
    return " ".join(text.split()).lower()


def training_statistics():
    stats, requests = {}, {}
    for name in ("initial_train", "validation", "extension_pool"):
        path = Path("作业二_学生发放包/train") / (name + ".jsonl" + (".gz" if name == "extension_pool" else ""))
        opener = gzip.open if path.suffix == ".gz" else open
        fingerprints, request_set, counts = set(), set(), Counter()
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                tools_text, request = row["messages"][1]["content"].removeprefix("Available tools:\n").split("\n\nUser request:\n", 1)
                tools, calls = json.loads(tools_text), json.loads(row["messages"][2]["content"])
                fingerprints.add(hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
                request_set.add(normalized(request))
                counts.update(records=1, multi_call=int(len(calls) > 1), empty=int(not calls),
                              duplicate_tool_names=int(len(tools) != len({t["name"] for t in tools})))
        stats[name] = {**counts, "unique_records": len(fingerprints), "unique_requests": len(request_set), "source_sha256": sha256(path)}
        requests[name] = request_set
    expected = {"initial_train": (2000, 1998, 1996, 1034), "validation": (200, 200, 200, 101),
                "extension_pool": (57758, 57404, 56037, 30403)}
    for name, values in expected.items():
        require(tuple(stats[name][k] for k in ("records", "unique_records", "unique_requests", "multi_call")) == values,
                f"Page 2 training counts differ: {name}")
        require(stats[name]["empty"] == 0, "Page 2 empty-call count differs")
    require(stats["initial_train"]["duplicate_tool_names"] == 10, "Page 2 duplicate tools differ")
    return stats, requests


def main_claims():
    require(sha256(PDF) == PDF_SHA, "PDF changed: a new page review is required")
    require(sha256("scripts/hyw_report.py") == REPORT_SOURCE_SHA, "Report generator changed")
    for row in read_json("reports/hyw/stage3-v1/materials.json")["files"]:
        p = Path(row["path"])
        require(p.stat().st_size == row["bytes"] and sha256(p) == row["sha256"], f"Changed report handoff: {p}")
    runs, manifests = {}, {}
    for name in ("base-v1", "stage2", "stage2-half", "stage3-ablation", "stage3"):
        directory = Path("results") / name / "dev"
        manifests[name] = verify_run(directory)
        runs[name] = read_jsonl(directory / "records.jsonl")
    tests = {}
    for name in ("base", "stage2", "stage3"):
        directory = Path("results/final-v1") / name / "test"
        verify_run(directory)
        tests[name] = read_jsonl(directory / "records.jsonl")
    protocol = read_json("configs/protocol.json")
    require(protocol_identity(protocol) == manifests["base-v1"]["protocol"], "Frozen scoring implementation changed")
    frozen = read_json("configs/final-v1/frozen.json")
    check_plan(frozen)
    recovery = audit_recovery(Path("configs/final-v1/frozen.json"), Path("results/final-v1"))
    training, train_requests = training_statistics()
    dev_requests = {normalized(r["question"]["request"]) for r in runs["base-v1"]}
    test_requests = {normalized(r["question"]["request"]) for r in tests["base"]}
    all_training = set().union(*train_requests.values())
    overlaps = {"initial_extension": len(train_requests["initial_train"] & train_requests["extension_pool"]),
                "train_dev": len(all_training & dev_requests), "train_test": len(all_training & test_requests),
                "dev_test": len(dev_requests & test_requests)}
    require(overlaps == {"initial_extension": 89, "train_dev": 0, "train_test": 0, "dev_test": 0}, "Page 2 overlap counts differ")
    for split, rows in (("dev", runs["base-v1"]), ("test", tests["base"])):
        raw = read_jsonl(Path("作业二_学生发放包/benchmark") / f"{split}_questions.jsonl")
        requests = {r["id"]: benchmark_request(r["question"]) for r in raw}
        require(requests == {r["id"]: r["question"]["request"] for r in rows},
                f"Corrected audit parser disagrees with frozen evaluation input: {split}")
        require(len({normalized(v) for v in requests.values()}) ==
                read_json(ROOT / "data-audit/data_audit.json")["benchmark"][split]["unique_request_hashes"],
                f"Published request audit differs: {split}")
    dev = {n: summarize(runs[n]) for n in ("base-v1", "stage2", "stage3")}
    test = {n: summarize(rows) for n, rows in tests.items()}
    require([v["total"]["correct"] for v in dev.values()] == [34, 233, 303], "Page 4 dev totals differ")
    require([v["total"]["correct"] for v in test.values()] == [38, 331, 433], "Page 4 test totals differ")
    decisions = decision_metrics(tests["stage3"])
    require(decisions["irrelevance"] == dict(n=150, correct=84, invalid=2, false_calls=64, false_refusals=0), "Page 4 test decisions differ")
    require(decisions["other_four"]["correct"] == 349 and decisions["other_four"]["false_refusals"] == 1, "Page 4 tool-required claims differ")
    indexed = {n: index_rows(rows) for n, rows in runs.items()}
    regressions = [r for r in runs["stage3"] if indexed["stage2"][r["id"]]["correct"] and not r["correct"]]
    require(len(regressions) == 22 and sum("arguments" in r["error_tags"] for r in regressions) == 18
            and sum(r["parsed"] == [] for r in regressions) == 1, "Page 4 regression explanation differs")
    parallel, grouped = {}, {}
    for cat in ("parallel", "parallel_multiple"):
        rows = [r for r in runs["stage3"] if r["category"] == cat]
        counters = Counter()
        for r in rows:
            key = ("correct" if r["correct"] else "format" if "format" in r["error_tags"] else
                   ("too_few" if len(r["parsed"]) < len(r["answer"]["calls"]) else "too_many")
                   if "call_count" in r["error_tags"] else r["error_tags"][0])
            counters[key] += 1
        parallel[cat] = {k: counters[k] for k in ("correct", "too_few", "too_many", "arguments", "tool_name", "format")}
        grouped[cat] = {}
        for label, minimum, maximum in (("two", 2, 2), ("three_plus", 3, 5)):
            part = [r for r in rows if minimum <= len(r["answer"]["calls"]) <= maximum]
            grouped[cat][label] = {"correct": sum(r["correct"] for r in part), "n": len(part),
                                   "too_few": sum(r["parsed"] is not None and len(r["parsed"]) < len(r["answer"]["calls"]) for r in part)}
    require(list(parallel["parallel"].values()) == [43, 10, 2, 14, 0, 11], "Page 7 first row differs")
    require(list(parallel["parallel_multiple"].values()) == [18, 24, 4, 20, 6, 8], "Page 7 second row differs")
    for cat, pairs in (("parallel", [(24,44),(19,36)]), ("parallel_multiple", [(13,26),(5,54)])):
        require([(v["correct"],v["n"]) for v in grouped[cat].values()] == pairs, "Page 7 plot differs")
    require(grouped["parallel_multiple"]["three_plus"]["too_few"] == 22, "Page 7 grouped omissions differ")
    main = runs["stage3"]
    false_calls = [r for r in main if r["category"] == "irrelevance" and r["parsed"] and "format" not in r["error_tags"]]
    supplied = sum(all(c["name"] in {t["name"] for t in r["question"]["tools"]} for c in r["parsed"]) for r in false_calls)
    require((len(false_calls), supplied) == (34,33), "Page 7 residual call claims differ")
    ids = ("multiple_153", "multiple_119", "irrelevance_25", "irrelevance_178", "irrelevance_7", "parallel_139")
    cases = {}
    for key in ids:
        r = indexed["stage3"][key]
        cases[key] = {"question": r["question"], "answer": r["answer"],
                      "models": {n: {f: indexed[n][key][f] for f in ("parsed", "correct", "error_tags")}
                                 for n in ("stage2", "stage3-ablation", "stage3")}}
    from evaluation.scoring import DECODER
    valid = [r for r in main if "format" not in r["error_tags"]]
    suffixes = sum(bool(r["completion_text"].lstrip()[DECODER.raw_decode(r["completion_text"].lstrip())[1]:].strip()) for r in valid)
    limits = [r for r in main if r["stop_reason"] == "max_new_tokens"]
    require((len(valid), suffixes, len(limits), sum(r["correct"] for r in limits)) == (479,479,82,40), "Page 8 suffix/length claims differ")
    runtime = manifests["stage3"]["runtime"]
    require((runtime["python"],runtime["cuda"],runtime["gpu"]) == ("3.13.11","13.0","NVIDIA GeForce RTX 4090"), "Page 8 evaluation environment differs")
    return {"upstream_report_commit": REVIEWED_COMMIT, "pdf_sha256": PDF_SHA, "report_source_sha256": REPORT_SOURCE_SHA,
            "pages": [2,4,7,8], "record_hashes": {**{f"{n}/dev": sha256(f"results/{n}/dev/records.jsonl") for n in runs},
                         **{f"{n}/test": sha256(f"results/final-v1/{n}/test/records.jsonl") for n in tests}},
            "page2": {"training": training, "overlaps": overlaps, "protocol": protocol},
            "page4": {"dev":dev, "test":test, "stage3_test_decisions":decisions, "stage2_to_stage3_regression_ids":sorted(r["id"] for r in regressions),
                      "freeze_sha256":sha256("configs/final-v1/frozen.json"), "recovery":recovery},
            "page7": {"parallel":parallel, "call_count_groups":grouped, "cases":cases},
            "page8": {"errors":summarize(main)["error_tags"], "valid_arrays":len(valid),"nonempty_suffixes":suffixes,
                      "length_limited":len(limits), "length_limited_correct":sum(r["correct"] for r in limits),
                      "evaluation_runtime":{k:runtime[k] for k in ("python","cuda","gpu","versions")}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new evidence file; otherwise verify the published receipt")
    args = parser.parse_args()
    data = (json.dumps(main_claims(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(data)
    else:
        require((ROOT / "claims.json").read_bytes() == data, "Review claims differ from the published receipt")
        for entry in read_json(ROOT / "materials.json")["files"]:
            path = Path(entry["path"])
            require(path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"],
                    f"Changed final review material: {path}")
    print("Page 2/4/7/8 claims and exact reviewed PDF verified; no training or inference")
