"""A new Base and new LoRA for every experiment. Never resume another run."""

import hashlib
import json
import math
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, set_seed

from evaluation.data import write_json
from .data import BASE_DIR, batch, checked


def loss_sum(model, tensors):
    # PEFT injects LoRA directly into Qwen's attention projections. Project
    # only hidden states that predict a supervised token, avoiding prompt logits.
    inputs, mask, labels = tensors
    causal = model.get_base_model()
    hidden = causal.model(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
    gold = labels[:, 1:]
    valid = gold != -100
    logits = causal.lm_head(hidden[:, :-1][valid])
    return torch.nn.functional.cross_entropy(logits.float(), gold[valid], reduction="sum")


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def token_count(rows):
    return sum(len(ids) - boundary for ids, boundary in rows)


@torch.no_grad()
def validate(model, rows, micro, pad, device):
    model.eval()
    total = sum(loss_sum(model, batch(part, pad, device)).item() for part in chunks(rows, micro))
    model.train()
    if not math.isfinite(total):
        raise ValueError("Non-finite validation loss")
    return total / token_count(rows)


def peak_mib(device):
    if device == "cuda":
        return {"peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    if sys.platform == "win32":
        import psutil
        value = psutil.Process().memory_info().peak_wset
    else:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"peak_rss_mib": value / 2**20}


def train(base, weights, cfg, train_rows, validation, pad, out, adapter, device):
    checked(weights["output"], weights["sha256"])
    set_seed(cfg["seed"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    raw = AutoModelForCausalLM.from_pretrained(BASE_DIR, local_files_only=True, dtype=dtype,
                                               attn_implementation="sdpa")
    raw.name_or_path = base["base"]
    model = get_peft_model(raw, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]),
                           revision=base["revision"]).to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    trainable, total = model.get_nb_trainable_parameters()
    if not trainable or any("lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
        raise ValueError("Expected LoRA-only training")
    env = {"hardware": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
           "cuda": torch.version.cuda, "dtype": str(dtype), "attention": "sdpa",
           "python": platform.python_version(), "platform": platform.platform(),
           "versions": {k: version(k) for k in ("torch", "transformers", "peft", "accelerate",
                                                "tokenizers", "safetensors", "huggingface-hub")},
           "trainable": trainable, "total": total, "trainable_percent": 100 * trainable / total}
    write_json(out / "environment.json", env)
    print(env, flush=True)
    if cfg["optimizer"] != "AdamW" or cfg["schedule"] != "constant":
        raise ValueError("Unsupported optimizer or schedule")
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    rng = random.Random(cfg["seed"])
    micro, size = cfg["micro_batch"], cfg["effective_batch"]
    steps = cfg["epochs"] * math.ceil(len(train_rows) / size)
    best, step, seen, cumulative = math.inf, 0, 0, 0.
    order_hash = hashlib.sha256()
    start = time.perf_counter()
    with (out / "history.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for epoch in range(cfg["epochs"]):
            indices = list(range(len(train_rows)))
            rng.shuffle(indices)
            order_hash.update(json.dumps(indices).encode())
            for group in chunks(indices, size):
                step += 1
                rows = [train_rows[i] for i in group]
                count = token_count(rows)
                opt.zero_grad(set_to_none=True)
                total_loss = 0.
                for part in chunks(rows, micro):
                    loss = loss_sum(model, batch(part, pad, device))
                    (loss / count).backward()
                    total_loss += loss.item()
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
                opt.step()
                seen += count
                cumulative += total_loss
                record = {"step": step, "epoch": epoch + 1, "examples": len(rows), "tokens": count,
                          "lr": opt.param_groups[0]["lr"], "loss": total_loss / count, "grad_norm": norm.item()}
                if step % cfg["eval_every_steps"] == 0 or step == steps:
                    val = validate(model, validation, micro, pad, device)
                    record["validation_loss"] = val
                    if val < best:
                        best, selected = val, step
                        model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
                record["elapsed_s"] = time.perf_counter() - start
                log.write(json.dumps(record, allow_nan=False) + "\n")
                if step % 10 == 0 or "validation_loss" in record:
                    print(record, flush=True)
    return {"steps": step, "supervised_tokens_seen": seen, "train_loss": cumulative / seen,
            "best_step": selected, "best_validation_loss": best, "selection": "earliest minimum validation token NLL",
            "order_sha256": order_hash.hexdigest(), "elapsed_s": time.perf_counter() - start, **peak_mib(device)}
