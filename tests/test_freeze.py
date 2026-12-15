"""Protocol lifecycle tests use synthetic metadata, not measured course runs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.data import write_json
from evaluation.course import CATEGORY_COUNTS
from evaluation.inference import model_identity
from evaluation.runner import final_test, freeze, protocol_identity


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name, text in (("system.txt", "system"), ("user.txt", "{tools}{query}")):
            (self.root / name).write_text(text, encoding="utf-8")
        protocol = {"system_prompt": str(self.root / "system.txt"), "user_message_format": str(self.root / "user.txt"),
                    "tools_field": "tools", "request_field": "query", "input_format": "{system}{user}",
                    "max_input_tokens": 50, "max_new_tokens": 5, "eos_token_ids": [1], "pad_token_id": 1,
                    "add_special_tokens": False, "seed": 42, "dtype": "float32", "device": "cpu"}
        write_json(self.root / "protocol.json", protocol)
        self.plan = {"protocol": str(self.root / "protocol.json"), "models": {},
                     "hyw_review": "synthetic lifecycle test", "lqr_review": "synthetic lifecycle test",
                     "simple_363_review": "synthetic lifecycle test; NOT an actual regression"}
        self.manifests = {}
        for stage in ("base", "stage2", "stage3"):
            spec = {"stage": stage, "base": "synthetic/base", "revision": "a" * 40}
            if stage != "base":
                spec.update(adapter="synthetic/" + stage, adapter_revision="b" * 40)
            write_json(self.root / f"{stage}.json", spec)
            dev = self.root / stage / "dev"
            dev.mkdir(parents=True)
            manifest = {"status": "complete", "split": "dev", "expected_count": 500,
                        "model": model_identity(spec), "protocol": protocol_identity(protocol),
                        "questions_sha256": "synthetic_same_questions", "answers_sha256": "synthetic_same_answers"}
            write_json(dev / "manifest.json", manifest)
            self.manifests[str(dev)] = manifest
            self.plan["models"][stage] = {"spec": str(self.root / f"{stage}.json"), "dev_run": str(dev)}
        for key in ("test_questions", "test_answers"):
            path = self.root / (key + ".jsonl")
            path.write_text("synthetic placeholder", encoding="utf-8")
            self.plan[key] = str(path)
        self.plan_path, self.frozen = self.root / "plan.json", self.root / "frozen.json"
        write_json(self.plan_path, self.plan)

    def freeze_synthetic(self):
        # verify_run has separate real file/hash/summary tests; isolate the lifecycle.
        with patch("evaluation.runner.verify_run", side_effect=lambda path: self.manifests[path]):
            return freeze(self.plan_path, self.frozen)

    def test_freeze_rejects_different_dev(self):
        self.manifests[self.plan["models"]["stage2"]["dev_run"]]["answers_sha256"] = "different"
        with self.assertRaises(ValueError):
            self.freeze_synthetic()

    def test_freeze_rejects_different_protocol(self):
        manifest = self.manifests[self.plan["models"]["stage2"]["dev_run"]]
        manifest["protocol"]["settings"]["seed"] = 99
        with self.assertRaises(ValueError):
            self.freeze_synthetic()

    def test_freeze_and_final_reject_modified_prompt(self):
        self.freeze_synthetic()
        (self.root / "system.txt").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after freezing"):
            final_test(self.frozen, self.root / "output")

    def test_final_rejects_changed_test_file(self):
        self.freeze_synthetic()
        Path(self.plan["test_answers"]).write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Test material changed"):
            final_test(self.frozen, self.root / "output")

    def test_final_runs_three_models_once(self):
        self.freeze_synthetic()
        questions = {f"{category}_{i}": {"id": f"{category}_{i}", "category": category}
                     for category, count in CATEGORY_COUNTS.items() for i in range(count * 3 // 2)}
        output = self.root / "output"

        def synthetic_run(spec, protocol, q, a, directory, split):
            self.assertEqual(split, "test")
            Path(directory).mkdir(parents=True)
            return {"synthetic": True}

        with patch("evaluation.runner.load_dataset", return_value=(questions, {})), patch("evaluation.runner.run", side_effect=synthetic_run) as run_mock:
            result = final_test(self.frozen, output)
            self.assertEqual(set(result), {"base", "stage2", "stage3"})
            self.assertEqual(run_mock.call_count, 3)
            with self.assertRaises(FileExistsError):
                final_test(self.frozen, self.root / "another-output")
            self.assertEqual(run_mock.call_count, 3)
