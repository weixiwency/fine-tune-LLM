"""Single-example causal generation, shared by Base and PEFT adapters."""

import importlib.metadata
import json
import re
import platform
from pathlib import Path

from .data import sha256


def replace_fields(template, values):
    """Substitute only declared fields, once; JSON braces and request text survive."""
    for field in values:
        if "{" + field + "}" not in template:
            raise ValueError(f"Template lacks {{{field}}}")
    pattern = re.compile("(" + "|".join(re.escape("{" + key + "}") for key in values) + ")")
    return pattern.sub(lambda match: values[match[0][1:-1]], template)


def build_prompt(question, protocol):
    # Strip file terminators only, matching the supplied training messages.
    # Never strip the request, which is inserted after this operation.
    system = Path(protocol["system_prompt"]).read_bytes().decode("utf-8").rstrip("\r\n")
    template = Path(protocol["user_message_format"]).read_bytes().decode("utf-8").rstrip("\r\n")
    values = {protocol["tools_field"]: json.dumps(question["tools"], ensure_ascii=False, separators=(",", ":"), allow_nan=False),
              protocol["request_field"]: question["request"]}
    if all(field.startswith("<") and field.endswith(">") for field in values):
        for field in values:
            if template.count(field) != 1:
                raise ValueError(f"Course template must contain exactly one {field}")
        pattern = re.compile("|".join(re.escape(field) for field in values))
        user = pattern.sub(lambda match: values[match[0]], template)
    else:
        user = replace_fields(template, values)
    # Explicit wrapper includes the assistant generation prefix agreed with lqr.
    prompt = replace_fields(protocol["input_format"], {"system": system, "user": user})
    return {"system": system, "user": user, "prompt": prompt}


def validate_protocol(protocol):
    required = {"system_prompt", "user_message_format", "tools_field", "request_field",
                "input_format", "max_new_tokens", "max_input_tokens", "eos_token_ids",
                "pad_token_id", "add_special_tokens", "seed", "dtype", "device"}
    if required - protocol.keys() or protocol.keys() - required - {"batch_size"}:
        raise ValueError(f"Protocol keys differ: {set(protocol) ^ required}")
    if type(protocol.get("batch_size", 1)) is not int or protocol.get("batch_size", 1) <= 0:
        raise ValueError("batch_size must be positive")
    for key in ("max_new_tokens", "max_input_tokens"):
        if type(protocol[key]) is not int or protocol[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if protocol["dtype"] not in ("float32", "float16", "bfloat16"):
        raise ValueError("Unsupported dtype")
    if (not isinstance(protocol["eos_token_ids"], list) or not protocol["eos_token_ids"]
            or any(type(v) is not int or v < 0 for v in protocol["eos_token_ids"])):
        raise ValueError("Explicit nonempty EOS token IDs are required")
    if type(protocol["pad_token_id"]) is not int or protocol["pad_token_id"] < 0:
        raise ValueError("Explicit pad_token_id is required")
    if type(protocol["add_special_tokens"]) is not bool or type(protocol["seed"]) is not int:
        raise ValueError("Invalid special-token or seed setting")
    if protocol["tools_field"] == protocol["request_field"]:
        raise ValueError("Template fields must differ")
    if "REPLACE" in json.dumps(protocol):
        raise ValueError("Replace all example placeholders before running")


def artifact_identity(path, revision=None):
    local = Path(path)
    if local.is_dir():
        files = {str(p.relative_to(local)): sha256(p) for p in sorted(local.rglob("*")) if p.is_file()}
        if not files:
            raise ValueError(f"Empty model directory: {path}")
        return {"path": str(local.resolve()), "files": files}
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Hub artifact {path!r} needs an immutable 40-character commit revision")
    return {"repo": path, "revision": revision}


def model_identity(spec):
    if set(spec) - {"stage", "base", "revision", "adapter", "adapter_revision"}:
        raise ValueError("Unknown model manifest key")
    if spec["stage"] not in ("base", "stage2", "stage3"):
        raise ValueError("stage must be base, stage2 or stage3")
    if (spec["stage"] == "base") == bool(spec.get("adapter")):
        raise ValueError("Base must have no adapter; stage2/stage3 must specify one")
    result = {"stage": spec["stage"], "base": artifact_identity(spec["base"], spec.get("revision"))}
    if spec.get("adapter"):
        result["adapter"] = artifact_identity(spec["adapter"], spec.get("adapter_revision"))
    return result


def decode_completion(tokenizer, sequence, input_length, eos_ids):
    """Never decode the prompt; retain raw new-token text including special tokens."""
    ids = sequence[input_length:]
    # Batched generation appends padding after an individual row's EOS.
    stop = next((i for i, token in enumerate(ids) if token in eos_ids), None)
    if stop is not None:
        ids = ids[:stop + 1]
    # Strip only the terminal stop token for scoring, never arbitrary special tokens.
    content_ids = ids[:-1] if ids and ids[-1] in eos_ids else ids
    return {
        "generated_token_ids": ids,
        "raw_output": tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        "completion_text": tokenizer.decode(content_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        "stop_reason": "eos" if ids and ids[-1] in eos_ids else "max_new_tokens",
    }


class HFGenerator:
    def __init__(self, spec, protocol):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

        validate_protocol(protocol)
        self.identity = model_identity(spec)
        self.protocol = protocol
        self.torch = torch
        set_seed(protocol["seed"])
        torch.use_deterministic_algorithms(True, warn_only=True)
        resolved_base = spec["base"]
        if not Path(resolved_base).is_dir():
            # Prefer the exact cached snapshot. Transformers 4.57.3 can otherwise
            # make a tokenizer metadata request even with offline mode enabled.
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError
            try:
                cached = Path(snapshot_download(spec["base"], revision=spec["revision"], local_files_only=True))
                if (cached / "model.safetensors").is_file() or (cached / "model.safetensors.index.json").is_file():
                    resolved_base = str(cached)
            except LocalEntryNotFoundError:
                pass
        self.tokenizer = AutoTokenizer.from_pretrained(resolved_base, revision=spec.get("revision"), trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token_id = protocol["pad_token_id"]
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved_base, revision=spec.get("revision"), trust_remote_code=False,
            dtype=getattr(torch, protocol["dtype"]), attn_implementation="eager",
        )
        if spec.get("adapter"):
            from peft import PeftConfig, PeftModel
            adapter_config = PeftConfig.from_pretrained(spec["adapter"], revision=spec.get("adapter_revision"))
            if adapter_config.base_model_name_or_path != spec["base"]:
                raise ValueError("Adapter base_model_name_or_path differs from the declared Base")
            if adapter_config.revision and adapter_config.revision != spec.get("revision"):
                raise ValueError("Adapter Base revision differs from the declared revision")
            self.model = PeftModel.from_pretrained(self.model, spec["adapter"], revision=spec.get("adapter_revision"), is_trainable=False)
            if not self.model.peft_config or not self.model.active_adapters:
                raise ValueError("Adapter did not become active")
        self.model.to(protocol["device"]).eval()
        # Fresh configuration avoids inherited model-specific sampling/penalty settings.
        self.generation = GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=protocol["max_new_tokens"],
            eos_token_id=protocol["eos_token_ids"], pad_token_id=protocol["pad_token_id"],
            use_cache=True, repetition_penalty=1.0,
        )
        self.metadata = {
            "identity": self.identity,
            "resolved_base": resolved_base,
            "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "tokenizers", "accelerate", "safetensors", "huggingface-hub")},
            "python": platform.python_version(),
            "cuda": torch.version.cuda,
            "generation_config": self.generation.to_dict(),
            "tokenizer_class": type(self.tokenizer).__name__,
            "active_adapters": getattr(self.model, "active_adapters", []) if spec.get("adapter") else [],
            "device": protocol["device"],
            "batch_size": protocol.get("batch_size", 1),
            "gpu": torch.cuda.get_device_name(torch.device(protocol["device"])) if protocol["device"].startswith("cuda") else None,
        }

    def generate(self, question):
        return self.generate_many([question])[0]

    def generate_many(self, questions):
        rendered = [build_prompt(question, self.protocol) for question in questions]
        encoded = self.tokenizer([row["prompt"] for row in rendered], padding=True,
                                 return_tensors="pt", truncation=False, return_token_type_ids=False,
                                 add_special_tokens=self.protocol["add_special_tokens"])
        input_ids = encoded["input_ids"].tolist()
        masks = encoded["attention_mask"].tolist()
        length = len(input_ids[0])
        if length > self.protocol["max_input_tokens"]:
            raise ValueError(f"Batch beginning {questions[0]['id']}: input exceeds max_input_tokens; truncation is forbidden")
        context = getattr(self.model.config, "max_position_embeddings", None)
        if context and length + self.protocol["max_new_tokens"] > context:
            raise ValueError(f"Batch beginning {questions[0]['id']}: prompt plus generation exceeds model context")
        encoded = {key: value.to(self.protocol["device"]) for key, value in encoded.items()}
        with self.torch.inference_mode():
            outputs = self.model.generate(**encoded, generation_config=self.generation).tolist()
        results = []
        for prompt, ids, mask, output in zip(rendered, input_ids, masks, outputs):
            if output[:length] != ids:
                raise RuntimeError("Model generation did not preserve the input prefix")
            results.append({"actual_input": prompt, "input_token_ids": ids, "input_attention_mask": mask,
                            "prompt_tokens": sum(mask), "generation_start": length,
                            **decode_completion(self.tokenizer, output, length, self.protocol["eos_token_ids"])})
        return results
