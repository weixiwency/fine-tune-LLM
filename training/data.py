"""Encode the supplied messages with the evaluator's exact generation prefix."""

import math
from pathlib import Path

from evaluation.data import read_json, read_jsonl, sha256
from evaluation.inference import build_prompt, validate_protocol
from evaluation.scoring import strict_loads

COURSE = Path("作业二_学生发放包/train")
BASE_DIR = Path("artifacts/base/model")


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return Path(path)


def load_inputs(run, handoff=None):
    materials = read_json("artifacts/materials.json")
    hashes = {item["path"]: item["sha256"] for item in materials["files"]}
    base = read_json("configs/base.json")
    if (base["base"], base["revision"]) != (materials["base"]["repo"], materials["base"]["revision"]):
        raise ValueError("Base revision differs from materials")
    for name in materials["base"]["files"]:
        checked(name, hashes[name])
    protocol = read_json("configs/protocol.json")
    validate_protocol(protocol)
    for key in ("system_prompt", "user_message_format"):
        checked(protocol[key], hashes[protocol[key]])
    val = COURSE / "validation.jsonl"
    validation = read_jsonl(checked(val, hashes[val.as_posix()]))
    initial = COURSE / "initial_train.jsonl"
    path, count = checked(initial, hashes[initial.as_posix()]), 2000
    if run.startswith("stage3"):
        if not handoff:
            raise ValueError("Stage 3 needs hyw's rebuilt data and handoff manifest")
        spec = read_json(handoff)
        if spec["run"] != run or not all(spec[k] for k in ("hypothesis", "rebuild", "source_manifest")):
            raise ValueError("Wrong or incomplete stage 3 handoff")
        checked(spec["source_manifest"], spec["source_sha256"])
        path, count = checked(spec["data"], spec["sha256"]), spec["rows"]
        if sha256(path) == sha256(initial) and run == "stage3":
            raise ValueError("Stage 3 main data has not changed")
    elif handoff:
        raise ValueError("Stage 2 uses the unchanged course file")
    train = read_jsonl(path)
    if not train or len(train) != count or len(validation) != 200:
        raise ValueError("Incorrect train/validation counts")
    if {r["messages"][1]["content"] for r in train} & {r["messages"][1]["content"] for r in validation}:
        raise ValueError("Validation prompt included in training")
    return base, protocol, train, validation, {
        "train": path.as_posix(), "train_sha256": sha256(path), "validation_sha256": sha256(val),
        "handoff": read_json(handoff) if handoff else None,
        "weights": materials["base"]["weights"],
    }


def question(row):
    system, user, assistant = row["messages"]
    if [m["role"] for m in (system, user, assistant)] != ["system", "user", "assistant"]:
        raise ValueError("Expected system/user/assistant messages")
    tools, request = user["content"].removeprefix("Available tools:\n").split("\n\nUser request:\n", 1)
    return {"tools": strict_loads(tools), "request": request}


def encode(row, tokenizer, protocol, max_length):
    rendered = build_prompt(question(row), protocol)
    system, user, assistant = row["messages"]
    if (rendered["system"], rendered["user"]) != (system["content"], user["content"]):
        raise ValueError("Training prompt differs from evaluation")
    target = assistant["content"]
    calls = strict_loads(target)
    if not isinstance(calls, list) or any(not isinstance(c.get("name"), str)
                                          or not isinstance(c.get("arguments"), dict) for c in calls):
        raise ValueError("Expected a tool-call array")
    prefix = tokenizer.encode(rendered["prompt"], add_special_tokens=False)
    answer = tokenizer.encode(target, add_special_tokens=False)
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos != 151645 or eos not in protocol["eos_token_ids"] or set(answer) & set(tokenizer.all_special_ids):
        raise ValueError("Invalid end marker or special tokens in target")
    ids = prefix + answer + [eos]
    if len(ids) > max_length:
        raise ValueError(f"{len(ids)} > {max_length}, refusing to truncate")
    return ids, len(prefix)


def batch(rows, pad, device="cpu"):
    import torch
    width = max(len(ids) for ids, _ in rows)
    inputs, masks, labels = [], [], []
    for ids, start in rows:
        n = width - len(ids)
        inputs.append(ids + [pad] * n)
        masks.append([1] * len(ids) + [0] * n)
        labels.append([-100] * start + ids[start:] + [-100] * n)
    return tuple(torch.tensor(x, device=device) for x in (inputs, masks, labels))


def stats(rows):
    def describe(lengths):
        ordered = sorted(lengths)
        return {"sum": sum(ordered), "min": ordered[0], "max": ordered[-1],
                **{f"p{q}": ordered[math.ceil(len(rows)*q/100)-1] for q in (50, 95, 99)}}
    return {"rows": len(rows), "truncated": 0,
            "sequence": describe([len(ids) for ids, _ in rows]),
            "prompt": describe([start for _, start in rows]),
            "supervised": describe([len(ids)-start for ids, start in rows]),
            "targets_over_512": sum(len(ids)-start > 512 for ids, start in rows)}


def inspect_sample(rows, tokenizer, protocol):
    sample = rows[0]
    other = max(rows, key=lambda x: abs(len(x[0]) - len(sample[0])))
    ids, start = sample
    inputs, mask, labels = batch([sample, other], protocol["pad_token_id"])
    for i, (tokens, boundary) in enumerate((sample, other)):
        if (inputs[i][mask[i].bool()].tolist() != tokens
                or labels[i][labels[i] != -100].tolist() != tokens[boundary:]
                or (labels[i, :boundary] != -100).any() or (labels[i, len(tokens):] != -100).any()):
            raise ValueError("Incorrect attention or supervision mask")
    return {"line_1based": 1, "prompt_decoded": tokenizer.decode(ids[:start]),
            "target_decoded": tokenizer.decode(ids[start:]), "first_label_index_0based": start,
            "input_ids_unpadded": ids, "labels_unpadded": labels[0, :len(ids)].tolist(),
            "eos_id": ids[-1], "pad_id": protocol["pad_token_id"],
            "padding_positions_checked": int((mask == 0).sum()), "padding_label": -100}
