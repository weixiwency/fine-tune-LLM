"""Restore stage 2 or stage 3 LoRA artifacts without accessing benchmark questions."""

import argparse
import hashlib
import json
import random
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASES = "https://github.com/weixiwency/fine-tune-LLM/releases/download"
STAGE3 = {"stage3": "main", "stage3-ablation": "ablation"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {path}")


def verify_stage3(run, cfg, data, history, summary):
    """Independently reconstruct the index order and token budget of every update."""
    prior = ROOT / "reports/lqr/stage2"
    baseline = read(prior / "config.json")
    previous_data = read(prior / "data.json")
    spec = read(ROOT / f"configs/hyw-{STAGE3[run]}.json")
    stats = read(ROOT / "reports/hyw/stage2-v1/statistics.json")["runs"][run]["tokens"]
    if (cfg != dict(baseline, run=run, id=run, train_rows=2400)
            or spec["run"] != run or spec["rows"] != 2400 or spec["seed"] != cfg["training"]["seed"]
            or data != dict(previous_data, train=spec["data"], handoff=spec,
                            train_sha256=spec["sha256"], train_stats=stats)
            or read(ROOT / f"reports/lqr/{run}/environment.json") != read(prior / "environment.json")):
        raise ValueError(f"Different configuration, data, or environment: {run}")
    check(ROOT / spec["data"], spec["sha256"])
    check(ROOT / spec["source_manifest"], spec["source_sha256"])
    src = (ROOT / spec["source_manifest"]).read_text(encoding="utf-8").splitlines()
    counts = [json.loads(line)["supervised"] for line in src]
    order = list(range(spec["rows"]))
    random.Random(spec["seed"]).shuffle(order)
    size = cfg["training"]["effective_batch"]
    if (len(counts) != len(order) or sum(counts) != stats["supervised"]["sum"]
            or summary["order_sha256"] != hashlib.sha256(json.dumps(order).encode()).hexdigest()
            or len(history) != 300 or [r["step"] for r in history if "validation_loss" in r] != [125, 250, 300]):
        raise ValueError(f"Order, token totals or validation schedule changed: {run}")
    added_shares = []
    for i, rec in enumerate(history):
        batch = order[i*size:(i+1)*size]
        if (rec["epoch"], rec["step"], rec["examples"], rec["tokens"]) != (
                1, i+1, size, sum(counts[j] for j in batch)):
            raise ValueError(f"{run}: incorrect training budget at step {i+1}")
        added_shares.append(sum(counts[j] for j in batch if j >= 2000) / rec["tokens"])
    return {"added_tokens": sum(counts[2000:]), "added_share": sum(counts[2000:]) / sum(counts),
            "batches_with_additions": sum(x > 0 for x in added_shares),
            "mean_batch_share": sum(added_shares) / len(history)}


def verify(run, download):
    out = ROOT / "reports/lqr" / run
    hashes = read(out / "sha256.json")
    weights = f"models/{run}/adapter_model.safetensors"
    tag = "lqr-stage3-v1" if run in STAGE3 else "lqr-stage2-v1"
    for name, digest in hashes.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Unexpected path outside repository")
        if download and name == weights and not path.exists():
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(f"{RELEASES}/{tag}/{run}.safetensors", timeout=120) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            check(tmp, digest)
            tmp.replace(path)
        check(path, digest)
    cfg = read(out / "config.json")
    if run == "smoke":
        print("smoke (8-row verification only)", hashes[weights])
        return
    summary = read(out / "summary.json")
    data = read(out / "data.json")
    adapter = read(ROOT / "models" / run / "adapter_config.json")
    history = [json.loads(l) for l in (out / "history.jsonl").read_text().splitlines()]
    best = min((r["validation_loss"], r["step"]) for r in history if "validation_loss" in r)
    if (best != (summary["best_validation_loss"], summary["best_step"])
            or len(history) != summary["steps"]
            or sum(r["examples"] for r in history) != (2400 if run in STAGE3 else 2000)
            or sum(r["tokens"] for r in history) != summary["supervised_tokens_seen"]
            or any(r["lr"] != cfg["training"]["learning_rate"] for r in history)
            or adapter["base_model_name_or_path"] != cfg["base"]["base"]
            or adapter["revision"] != cfg["base"]["revision"]
            or read(out / "reload.json")["max_abs_logit_change"] <= 0):
        raise ValueError(f"Invalid training evidence: {run}")
    if run in STAGE3:
        print(run, verify_stage3(run, cfg, data, history, summary))
    print(run, hashes[weights], "best", best)
    settings = cfg["training"].copy()
    lr = settings.pop("learning_rate")
    return lr, (settings, cfg["base"], cfg["protocol_sha256"], data, summary["order_sha256"],
                [(r["step"], r["examples"], r["tokens"]) for r in history], read(out / "environment.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--with-smoke", action="store_true")
    group.add_argument("--stage3", action="store_true", help="Only the matched stage 3 pair")
    args = parser.parse_args()
    if args.stage3:
        for run in STAGE3:
            verify(run, not args.verify_only)
        print("Stage 3 verified against stage 2 settings and both source manifests.")
        return
    main_lr, control = verify("stage2", not args.verify_only)
    half_lr, experiment = verify("stage2-half", not args.verify_only)
    if args.with_smoke:
        verify("smoke", not args.verify_only)
    if half_lr != main_lr / 2 or control != experiment:
        raise ValueError("Learning-rate comparison is not controlled")
    print("Both adapters verified. Same data, environment, hyperparameters except LR, and order.")


if __name__ == "__main__":
    main()
