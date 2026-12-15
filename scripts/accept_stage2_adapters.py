"""Check both delivered adapters affect logits on one synthetic, non-benchmark input."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.data import read_json, sha256, write_json
from evaluation.inference import HFGenerator, build_prompt


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    protocol = read_json("configs/protocol.json")
    protocol["device"] = args.device  # Probe device only; never rewrite the evaluation protocol.
    question = {"id": "synthetic_adapter_probe", "request": "What is 2 plus 3?",
                "tools": [{"name": "add", "parameters": {"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}]}
    result = {"purpose": "Synthetic adapter activation check; not a benchmark score", "device": args.device,
              "question": question, "evaluation_protocol_sha256": sha256("configs/protocol.json"), "models": {}}
    for name in ("stage2", "stage2-half"):
        spec = read_json(f"configs/{name}.json")
        expected = read_json(f"reports/lqr/{name}/sha256.json")
        for path, digest in expected.items():
            if sha256(path) != digest:
                raise ValueError(f"Delivered artifact changed: {path}")
        runner = HFGenerator(spec, protocol)
        prompt = build_prompt(question, protocol)["prompt"]
        inputs = runner.tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                                  return_token_type_ids=False).to(args.device)
        with torch.inference_mode():
            enabled = runner.model(**inputs).logits[:, -1].float().cpu()
            with runner.model.disable_adapter():
                disabled = runner.model(**inputs).logits[:, -1].float().cpu()
        difference = (enabled - disabled).abs()
        maximum = difference.max().item()
        changed = (difference > 0).sum().item()
        if not torch.isfinite(difference).all() or maximum <= 0 or changed == 0:
            raise ValueError(f"{name}: loaded adapter does not change finite logits")
        result["models"][name] = {"identity": runner.identity, "runtime": runner.metadata,
                                  "input_token_ids": inputs["input_ids"][0].tolist(),
                                  "max_abs_logit_change": maximum, "changed_logits": changed,
                                  "logits_compared": difference.numel(),
                                  "active_adapters": list(runner.model.active_adapters)}
        del runner, inputs
        torch.cuda.empty_cache()
    write_json(args.output, result)
    print("Both delivered adapters independently loaded and changed finite logits")


if __name__ == "__main__":
    main()
