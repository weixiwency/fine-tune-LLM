"""Verify actual Base cache, published handoffs and active stage 3 adapters."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import read_json, sha256, write_json
from evaluation.inference import HFGenerator, build_prompt
from evaluation.runner import protocol_identity


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    protocol = read_json("configs/protocol.json")
    baseline = read_json("results/base-v1/dev/manifest.json")
    if protocol_identity(protocol) != baseline["protocol"]:
        raise ValueError("Frozen Base evaluation protocol changed")
    snapshot = Path(baseline["runtime"]["resolved_base"])
    materials = read_json("artifacts/materials.json")
    expected = {Path(row["path"]).name: row["sha256"] for row in materials["files"]
                if row["path"] in materials["base"]["files"]}
    expected["model.safetensors"] = materials["base"]["weights"]["sha256"]
    actual = {name: sha256(snapshot / name) for name in expected}
    if actual != expected:
        raise ValueError("Actual Base/tokenizer cache differs from published files")
    handoff_checks = {}
    for file in ("reports/hyw/stage2-v1/materials.json", "reports/lqr/stage3-logs/materials.json"):
        manifest = read_json(file)
        for row in manifest["files"]:
            if sha256(row["path"]) != row["sha256"]:
                raise ValueError(f"Changed handoff: {row['path']}")
        handoff_checks[file] = {"sha256": sha256(file), "files_checked": len(manifest["files"])}
    question = {"id": "synthetic_stage3_adapter_probe", "request": "What is 2 plus 3?",
                "tools": [{"name": "add", "parameters": {"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}]}
    report = {"purpose": "Independent synthetic activation check; not a benchmark score",
              "device": args.device, "base_cache_sha256": actual, "handoffs": handoff_checks,
              "evaluation_protocol_sha256": sha256("configs/protocol.json"), "question": question, "models": {}}
    protocol = dict(protocol, device=args.device)
    for name in ("stage3", "stage3-ablation"):
        for path, digest in read_json(f"reports/lqr/{name}/sha256.json").items():
            if sha256(path) != digest:
                raise ValueError(f"Changed model artifact: {path}")
        runner = HFGenerator(read_json(f"configs/{name}.json"), protocol)
        prompt = build_prompt(question, protocol)["prompt"]
        inputs = runner.tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                                  return_token_type_ids=False).to(args.device)
        with torch.inference_mode():
            enabled = runner.model(**inputs).logits[:, -1].float().cpu()
            with runner.model.disable_adapter():
                disabled = runner.model(**inputs).logits[:, -1].float().cpu()
        delta = (enabled - disabled).abs()
        if not torch.isfinite(delta).all() or delta.max().item() <= 0:
            raise ValueError(f"{name}: adapter failed activation check")
        report["models"][name] = {"identity": runner.identity, "runtime": runner.metadata,
                                  "input_token_ids": inputs["input_ids"][0].tolist(),
                                  "max_abs_logit_change": delta.max().item(),
                                  "changed_logits": (delta > 0).sum().item(), "logits_compared": delta.numel()}
        del runner, inputs
        torch.cuda.empty_cache()
    write_json(args.output, report)
    print("Published handoffs, actual Base cache and both active stage 3 adapters verified")


if __name__ == "__main__":
    main()
