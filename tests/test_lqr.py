import importlib.util
import unittest

from training.data import load_inputs, question, stats
from evaluation.inference import build_prompt


class CourseInputTests(unittest.TestCase):
    def test_fixed_data(self):
        base, protocol, train, val, _ = load_inputs("stage2")
        self.assertEqual(base["base"], "Qwen/Qwen2.5-0.5B")
        self.assertEqual((len(train), len(val)), (2000, 200))
        for row in (train[0], train[-1], val[0]):
            expected = row["messages"][1]["content"]
            rendered = build_prompt(question(row), protocol)
            self.assertEqual(rendered["user"], expected)
            self.assertTrue(rendered["prompt"].endswith("<|im_start|>assistant\n"))

    def test_protect_splits(self):
        with self.assertRaises(ValueError):
            load_inputs("stage2-half", "custom.json")
        with self.assertRaises(ValueError):
            load_inputs("stage3")
        with self.assertRaises(ValueError):
            load_inputs("stage3-ablation")

    def test_token_counts(self):
        result = stats([([1, 2, 3], 1), ([1, 2, 3, 4], 3)])
        self.assertEqual(result["supervised"]["sum"], 3)
        self.assertEqual(result["sequence"]["max"], 4)


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch", "peft", "transformers")),
                     "Install requirements-train.txt for the training tests")
class TrainingTests(unittest.TestCase):
    def test_one_variable(self):
        from training.__main__ import config
        cfg = config("stage2")
        self.assertEqual(cfg, config("stage3"))
        self.assertEqual(cfg, config("stage3-ablation"))
        cfg["learning_rate"] /= 2
        self.assertEqual(cfg, config("stage2-half"))

    def test_real_tokenizer(self):
        from transformers import AutoTokenizer
        from training.data import BASE_DIR, batch, encode
        _, protocol, train, _, _ = load_inputs("stage2")
        tok = AutoTokenizer.from_pretrained(BASE_DIR, local_files_only=True)
        rows = [encode(r, tok, protocol, 4096) for r in train[:2]]
        ids, masks, labels = batch(rows, 151643)
        self.assertTrue((masks == 0).any())
        self.assertTrue((labels[masks == 0] == -100).all())
        for i, (tokens, start) in enumerate(rows):
            self.assertEqual(tok.decode(tokens[start:]), train[i]["messages"][-1]["content"] + "<|im_end|>")
            self.assertEqual(tokens[:start], tok.apply_chat_template(
                train[i]["messages"][:2], tokenize=True, add_generation_prompt=True))
            self.assertEqual(labels[i, start:len(tokens)].tolist(), tokens[start:])
            self.assertTrue((labels[i, :start] == -100).all())
            self.assertEqual(ids[i, len(tokens)-1].item(), 151645)
        with self.assertRaises(ValueError):
            encode(train[0], tok, protocol, 10)

    def test_sparse_loss_and_gradients_match_full_causal_lm(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from peft import LoraConfig, get_peft_model
        from training.data import batch
        from training.fit import loss_sum
        torch.manual_seed(42)
        raw = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
                                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1))
        model = get_peft_model(raw, LoraConfig(task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
        tensors = batch([([3, 4, 5, 6, 7], 2), ([8, 9, 7], 2)], 0)
        ids, mask, labels = tensors
        ref = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        params = [p for p in model.parameters() if p.requires_grad]
        expected = torch.autograd.grad(ref, params)
        actual = loss_sum(model, tensors) / 4
        torch.testing.assert_close(ref, actual)
        for a, b in zip(expected, torch.autograd.grad(actual, params)):
            torch.testing.assert_close(a, b)
        self.assertTrue(any(p.abs().sum().item() > 0 for p in expected))
