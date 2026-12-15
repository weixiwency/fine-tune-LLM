"""Recheck stage 2 and evaluate the predeclared contrast once BOTH stage 3 runs exist."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import read_json, sha256
from scripts.stage2_analysis import audit_run, compare, require, CATEGORIES, state


def kind(row):
    if state(row) == "format_error":
        return "invalid"
    if not row["parsed"]:
        return "correct_empty" if row["category"] == "irrelevance" else "false_refusal"
    if row["category"] != "irrelevance":
        return "correct_call" if row["correct"] else "wrong_call"
    names = {tool["name"] for tool in row["question"]["tools"]}
    return "outside_candidates" if any(c["name"] not in names for c in row["parsed"]) else "supplied_only"


def summary(rows):
    result = {}
    for c in (*CATEGORIES, "other_four", "all"):
        part = [r for r in rows if c == "all" or r["category"] == c or
                (c == "other_four" and r["category"] != "irrelevance")]
        groups = Counter(map(kind, part))
        result[c] = dict(n=len(part), correct=sum(r["correct"] for r in part),
                         false_calls=groups["outside_candidates"]+groups["supplied_only"],
                         false_refusals=groups["false_refusal"], invalid=groups["invalid"],
                         groups=dict(sorted(groups.items())))
    return result


def contrast(main, control):
    m, c = main["irrelevance"], control["irrelevance"]
    return {"target_correct_delta": m["correct"]-c["correct"],
            "target_false_call_delta": m["false_calls"]-c["false_calls"],
            "directional_support": m["correct"] > c["correct"] and m["false_calls"] < c["false_calls"],
            "other_four_correct_delta": main["other_four"]["correct"]-control["other_four"]["correct"],
            "overall_correct_delta": main["all"]["correct"]-control["all"]["correct"]}


def analyze(future=False):
    names = ["base-v1", "stage2"] + (["stage3", "stage3-ablation"] if future else [])
    runs, metrics, evidence = {}, {}, {}
    for name in names:
        path = Path("results") / name / "dev"
        manifest, rows = audit_run(path, "private/course-dev/dev.questions.jsonl",
                                   "private/course-dev/dev.answers.jsonl")
        if name == "base-v1":
            ref = manifest
        else:
            require(manifest["protocol_sha256"] == ref["protocol_sha256"] and
                    manifest["model"]["base"] == ref["model"]["base"], "Protocol or Base drift")
            if future and name.startswith("stage3"):
                from training.data import load_inputs
                label = "main" if name == "stage3" else "ablation"
                spec = load_inputs(name, f"configs/hyw-{label}.json")[-1]
                recorded = read_json(f"reports/lqr/{name}/data.json")
                require(recorded["train_sha256"] == spec["train_sha256"], "Different training data")
                require(read_json(f"reports/lqr/{name}/config.json")["training"] ==
                        read_json("reports/lqr/stage2/config.json")["training"], "Changed training settings")
                hashes = read_json(f"reports/lqr/{name}/sha256.json")
                weights = manifest["model"]["adapter"]["files"]["adapter_model.safetensors"]
                require(hashes[f"models/{name}/adapter_model.safetensors"] == weights, "Wrong adapter")
        runs[name] = rows
        metrics[name] = summary(rows)
        evidence[name] = sha256(path / "records.jsonl")
    transitions = compare(runs["base-v1"], runs["stage2"])
    transitions.pop("rows")
    require(transitions == read_json("reports/lwx-stage2-v1/analysis/base-to-stage2.json"), "PR #6 mismatch")
    focus = {r["id"]: kind(r) for r in runs["stage2"] if r["category"]=="irrelevance"}
    result = dict(records_sha256=evidence, metrics=metrics, target_ids=dict(sorted(focus.items())),
                  base_to_stage2=transitions["total"])
    if future:
        result["main_minus_ablation"] = contrast(metrics["stage3"], metrics["stage3-ablation"])
        for a,b in [("stage2","stage3"),("stage3-ablation","stage3")]:
            result[f"{a}_to_{b}"] = compare(runs[a],runs[b])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = analyze(args.stage3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Verified", list(data["metrics"]), data.get("main_minus_ablation",""))
