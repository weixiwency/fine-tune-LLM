"""Run from repository root. The smoke model is deliberately kept separate."""

import argparse
import gc
import os
import re
from pathlib import Path

import torch
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoTokenizer

from evaluation.data import read_json, sha256, write_json
from evaluation.inference import HFGenerator
from .data import BASE_DIR, encode, inspect_sample, load_inputs, question, stats
from .fit import train


def config(run):
    cfg = read_json("configs/training.json")
    if run == "stage2-half":
        cfg["learning_rate"] /= 2
    return cfg


def reload_check(spec, protocol, device, example, encoded):
    check = dict(protocol, device=device, dtype="bfloat16" if device == "cuda" else "float32",
                 batch_size=1, max_new_tokens=96)
    generator = HFGenerator(spec, check)
    result = generator.generate(question(example))
    ids, boundary = encoded
    if result["input_token_ids"] != ids[:boundary] or result["generation_start"] != boundary:
        raise ValueError("Generation boundary differs from training")
    prompt = torch.tensor([ids[:boundary]], device=device)
    with torch.inference_mode():
        adapted = generator.model(prompt, logits_to_keep=1).logits.float()
        with generator.model.disable_adapter():
            original = generator.model(prompt, logits_to_keep=1).logits.float()
    delta = (adapted - original).abs().max().item()
    if not 0 < delta < float("inf"):
        raise ValueError("No finite adapter effect on logits")
    return {"purpose": "reload check only, first training prompt", "protocol": check,
            "max_abs_logit_change": delta, "active": generator.metadata["active_adapters"],
            "generation": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=["smoke", "stage2", "stage2-half", "stage3", "stage3-ablation"])
    parser.add_argument("--handoff")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--id", help="Unique run ID, default is the experiment name")
    args = parser.parse_args()
    run = args.run
    name = args.id or run
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        parser.error("Invalid run ID")
    out = Path("reports/lqr") / name
    adapter = Path("models") / name
    spec_path = Path("configs") / f"{name}.json"
    if out.exists() or adapter.exists() or spec_path.exists():
        parser.error("Run exists. Choose a fresh --id.")
    cfg = config(run)
    base, protocol, raw, val, data = load_inputs(run, args.handoff)
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR, local_files_only=True)
    encoded, validation = ([encode(r, tokenizer, protocol, cfg["max_length"]) for r in split]
                           for split in (raw, val))
    out.mkdir(parents=True)
    write_json(out / "data.json", {**data, "train_stats": stats(encoded), "validation_stats": stats(validation)})
    sample = inspect_sample(encoded, tokenizer, protocol)
    write_json(out / "sample.json", sample)
    print("Prompt:", sample["prompt_decoded"], "Target:", sample["target_decoded"],
          "First label:", sample["first_label_index_0based"], "EOS:", sample["eos_id"], flush=True)
    if run == "smoke":
        encoded, validation = encoded[:8], validation[:4]
    write_json(out / "config.json", {"run": run, "id": name, "base": base, "device": args.device,
                                    "train_rows": len(encoded), "validation_rows": len(validation),
                                    "protocol_sha256": sha256("configs/protocol.json"), "training": cfg})
    # Resolve the exact checked files in HFGenerator's pinned offline snapshot.
    cache = Path(HF_HUB_CACHE).resolve()
    snapshot = cache / ("models--" + base["base"].replace("/", "--")) / "snapshots" / base["revision"]
    snapshot.mkdir(parents=True, exist_ok=True)
    for src in BASE_DIR.iterdir():
        if src.suffix not in (".json", ".txt", ".safetensors"):
            continue
        dest = snapshot / src.name
        if not dest.exists():
            try:
                os.link(src, dest)
            except OSError:
                from shutil import copyfile
                copyfile(src, dest)
        if not src.samefile(dest) and sha256(src) != sha256(dest):
            raise ValueError("Cached snapshot mismatch")
    summary = train(base, data["weights"], cfg, encoded, validation, protocol["pad_token_id"],
                    out, adapter, args.device)
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
    write_json(out / "summary.json", summary)
    spec = {**base, "stage": "stage3" if run.startswith("stage3") else "stage2", "adapter": adapter.as_posix()}
    result = reload_check(spec, protocol, args.device, raw[0], encoded[0])
    write_json(out / "reload.json", result)
    write_json(spec_path, spec)
    write_json(out / "sha256.json", {p.as_posix(): sha256(p) for p in
                                     [spec_path, *sorted(adapter.iterdir()), *sorted(out.iterdir())]})
    print(summary, "Reload verified:", result["max_abs_logit_change"], flush=True)


if __name__ == "__main__":
    main()
