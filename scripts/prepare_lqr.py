"""Restore and verify both selected LoRA adapters, without accessing any questions."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/weixiwency/fine-tune-LLM/releases/download/lqr-stage2-v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {path}")


def verify(run, download):
    out = ROOT / "reports/lqr" / run
    hashes = read(out / "sha256.json")
    weights = f"models/{run}/adapter_model.safetensors"
    for name, digest in hashes.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Unexpected path outside repository")
        if download and name == weights and not path.exists():
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(f"{RELEASE}/{run}.safetensors", timeout=120) as src, tmp.open("wb") as dst:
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
            or len(history) != summary["steps"] or sum(r["examples"] for r in history) != 2000
            or sum(r["tokens"] for r in history) != summary["supervised_tokens_seen"]
            or any(r["lr"] != cfg["training"]["learning_rate"] for r in history)
            or adapter["base_model_name_or_path"] != cfg["base"]["base"]
            or adapter["revision"] != cfg["base"]["revision"]
            or read(out / "reload.json")["max_abs_logit_change"] <= 0):
        raise ValueError(f"Invalid training evidence: {run}")
    print(run, hashes[weights], "best", best)
    settings = cfg["training"].copy()
    lr = settings.pop("learning_rate")
    return lr, (settings, cfg["base"], cfg["protocol_sha256"], data, summary["order_sha256"],
                [(r["step"], r["examples"], r["tokens"]) for r in history], read(out / "environment.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--with-smoke", action="store_true")
    args = parser.parse_args()
    main_lr, control = verify("stage2", not args.verify_only)
    half_lr, experiment = verify("stage2-half", not args.verify_only)
    if args.with_smoke:
        verify("smoke", not args.verify_only)
    if half_lr != main_lr / 2 or control != experiment:
        raise ValueError("Learning-rate comparison is not controlled")
    print("Both adapters verified. Same data, environment, hyperparameters except LR, and order.")


if __name__ == "__main__":
    main()
