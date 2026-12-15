"""Smoke-test the published evidence, including on CI without model weights."""

import unittest
from pathlib import Path

from evaluation.data import read_json, read_jsonl, sha256
from scripts.prepare_lqr import STAGE3, verify_stage3


def evidence(run):
    out = Path("reports/lqr") / run
    return (read_json(out / "config.json"), read_json(out / "data.json"),
            read_jsonl(out / "history.jsonl"), read_json(out / "summary.json"))


class Stage3Tests(unittest.TestCase):
    def test_matched_order_and_token_budget(self):
        for run, extra in zip(STAGE3, (800, 10823)):
            cfg, data, history, summary = evidence(run)
            values = verify_stage3(run, cfg, data, history, summary)
            self.assertEqual(values["added_tokens"], extra)
            self.assertEqual(values["batches_with_additions"], 230)
            self.assertEqual(summary["supervised_tokens_seen"], 83010 + extra)
            self.assertEqual(min((r["validation_loss"], r["step"]) for r in history if "validation_loss" in r),
                             (summary["best_validation_loss"], summary["best_step"]))

    def test_evidence_integrity(self):
        for run in STAGE3:
            hashes = read_json(f"reports/lqr/{run}/sha256.json")
            weights = f"models/{run}/adapter_model.safetensors"
            self.assertRegex(hashes[weights], r"^[a-f0-9]{64}$")
            for name, expected in hashes.items():
                if name != weights or Path(name).exists():
                    self.assertEqual(sha256(name), expected, name)
            self.assertEqual(read_json(f"configs/{run}.json")["adapter"], f"models/{run}")
            self.assertGreater(read_json(f"reports/lqr/{run}/reload.json")["max_abs_logit_change"], 0)

    def test_reject_reordered_budget_even_if_total_unchanged(self):
        cfg, data, history, summary = evidence("stage3")
        history[0]["tokens"] += 1
        history[1]["tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "budget"):
            verify_stage3("stage3", cfg, data, history, summary)

    def test_reject_wrong_configuration_and_dataset(self):
        cfg, data, history, summary = evidence("stage3-ablation")
        cfg["training"]["learning_rate"] /= 2
        with self.assertRaises(ValueError):
            verify_stage3("stage3-ablation", cfg, data, history, summary)
        with self.assertRaises(ValueError):
            verify_stage3("stage3-ablation", evidence("stage3-ablation")[0],
                          evidence("stage3")[1], history, summary)
