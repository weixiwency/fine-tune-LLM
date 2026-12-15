"""Opt-in offline integration: random tiny Qwen2 and nonzero LoRA, no benchmark."""
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("RUN_HF_INTEGRATION") == "1", "Set RUN_HF_INTEGRATION=1 with inference dependencies installed")
class HFIntegration(unittest.TestCase):
    def test_base_and_adapter_use_same_generation_entry(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        from evaluation.inference import HFGenerator

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, adapter = root / "base", root / "adapter"
            torch.manual_seed(42)
            tokenizer = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "system": 2, "request": 3, "[": 4, "]": 5, "answer": 6}, unk_token="<unk>"))
            tokenizer.pre_tokenizer = Whitespace()
            fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>")
            fast.save_pretrained(base)
            model = Qwen2ForCausalLM(Qwen2Config(vocab_size=7, hidden_size=16, intermediate_size=32,
                                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                                max_position_embeddings=128, eos_token_id=1, pad_token_id=1))
            model.save_pretrained(base)
            reloaded = Qwen2ForCausalLM.from_pretrained(base)
            adapted = get_peft_model(reloaded, LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
            with torch.no_grad():
                for name, parameter in adapted.named_parameters():
                    if "lora_B" in name:
                        parameter.fill_(0.5)
            adapted.save_pretrained(adapter)
            (root / "system.txt").write_text("system", encoding="utf-8")
            (root / "user.txt").write_text("{tools} {query}", encoding="utf-8")
            protocol = {"system_prompt": str(root / "system.txt"), "user_message_format": str(root / "user.txt"),
                        "tools_field": "tools", "request_field": "query", "input_format": "{system} {user} answer",
                        "max_input_tokens": 64, "max_new_tokens": 4, "eos_token_ids": [1], "pad_token_id": 1,
                        "add_special_tokens": False, "seed": 42,
                        "dtype": "bfloat16" if os.environ.get("HF_TEST_DEVICE", "cpu").startswith("cuda") else "float32",
                        "device": os.environ.get("HF_TEST_DEVICE", "cpu")}
            q = {"id": "synthetic_hf", "request": "request", "tools": []}
            base_runner = HFGenerator({"stage": "base", "base": str(base)}, protocol)
            adapter_runner = HFGenerator({"stage": "stage2", "base": str(base), "adapter": str(adapter)}, protocol)
            base_output, adapter_output = base_runner.generate(q), adapter_runner.generate(q)
            self.assertEqual(base_output["input_token_ids"], adapter_output["input_token_ids"])
            for output in (base_output, adapter_output):
                self.assertEqual(output["generation_start"], len(output["input_token_ids"]))
                self.assertGreater(len(output["generated_token_ids"]), 0)
                self.assertLessEqual(len(output["generated_token_ids"]), 4)
            self.assertEqual(adapter_runner.metadata["active_adapters"], ["default"])
            batched = base_runner.generate_many([q, dict(q, request="request request request")])
            self.assertEqual(batched[0]["generation_start"], batched[1]["generation_start"])
            self.assertLess(batched[0]["prompt_tokens"], batched[1]["prompt_tokens"])
            self.assertEqual(batched[0]["input_attention_mask"][0], 0)
            for row in batched:
                self.assertEqual(row["generation_start"], len(row["input_token_ids"]))
            inputs = torch.tensor([base_output["input_token_ids"]], device=protocol["device"])
            with torch.inference_mode():
                plain_logits = base_runner.model(inputs).logits
                adapted_logits = adapter_runner.model(inputs).logits
            self.assertFalse(torch.equal(plain_logits, adapted_logits), "Loaded adapter must affect forward computation")
