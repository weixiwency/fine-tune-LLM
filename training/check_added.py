"""Check the first new pair with the actual training collator before fitting."""
import json
from pathlib import Path

from evaluation.data import read_json
from .data import BASE_DIR, encode, inspect_sample, load_inputs, question


def check(tokenizer):
    output = {}
    paired = {}
    for name, label in (("stage3", "main"), ("stage3-ablation", "ablation")):
        _, protocol, rows, _, data = load_inputs(name, f"configs/hyw-{label}.json")
        pair = rows[2000:2002]
        paired[name] = list(map(question, pair))
        encoded = [encode(r, tokenizer, protocol, read_json("configs/training.json")["max_length"]) for r in pair]
        sample = inspect_sample(encoded, tokenizer, protocol)
        sample["line_1based"] = 2001
        sample["train_sha256"] = data["train_sha256"]
        for row, (ids, start) in zip(pair, encoded):
            target = row["messages"][2]["content"]
            if tokenizer.decode(ids[start:]) != target + "<|im_end|>":
                raise ValueError("Target or EOS mismatch")
            if (target == "[]") != (name == "stage3"):
                raise ValueError("Incorrect call label for paired sample")
        output[name] = sample
    for i in range(2):
        main, control = paired["stage3"][i], paired["stage3-ablation"]
        if main["tools"] != control[i]["tools"] or main["request"] != control[1-i]["request"]:
            raise ValueError("Unexpected pairing")
    return output


if __name__ == "__main__":
    from transformers import AutoTokenizer
    samples = check(AutoTokenizer.from_pretrained(BASE_DIR, local_files_only=True))
    path = Path("reports/lqr/stage3-logs/added-samples.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    result = json.dumps(samples, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_bytes() != result.encode():
        raise ValueError("Added sample evidence has changed")
    if not path.exists():
        path.write_text(result, encoding="utf-8", newline="\n")
    for name, sample in samples.items():
        print(name, sample["first_label_index_0based"], sample["target_decoded"])
