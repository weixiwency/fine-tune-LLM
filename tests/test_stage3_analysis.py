"""Exercise refusal accounting, the two-part hypothesis and model identity guards."""

from copy import deepcopy
import unittest

from evaluation.data import read_json
from scripts.stage3_analysis import decision_metrics, preregistered_contrast, validate_comparable


def record(category, parsed, correct=False, invalid=False):
    return {"category": category, "parsed": parsed, "correct": correct,
            "error_tags": ["format", "invalid_json"] if invalid else [] if correct else ["call_count"]}


class Stage3AnalysisTests(unittest.TestCase):
    def test_target_groups_exclude_invalid_outputs_from_refusal_success(self):
        rows = [record("irrelevance", [], True), record("irrelevance", [{"name": "wrong"}]),
                record("irrelevance", None, invalid=True)]
        counts = decision_metrics(rows)["irrelevance"]
        self.assertEqual(counts, {"n": 3, "correct": 1, "invalid": 1, "false_calls": 1, "false_refusals": 0})

    def test_empty_arrays_on_required_calls_are_false_refusals(self):
        rows = [record("simple", []), record("parallel", []), record("multiple", None, invalid=True),
                record("parallel_multiple", [{"name": "good"}], True)]
        counts = decision_metrics(rows)
        self.assertEqual(counts["other_four"], {"n": 4, "correct": 1, "invalid": 1, "false_calls": 0, "false_refusals": 2})
        self.assertEqual(counts["irrelevance"]["n"], 0)
        self.assertEqual(counts["simple"]["false_refusals"], 1)

    def test_both_preregistered_conditions_are_required_and_costs_remain_visible(self):
        control = decision_metrics([record("irrelevance", [{"name": "wrong"}]),
                                    record("simple", [{"name": "good"}], True),
                                    record("parallel", [{"name": "good"}], True)])
        format_only = decision_metrics([record("irrelevance", None, invalid=True)])
        self.assertFalse(preregistered_contrast(format_only, control)["directional_support"])
        main = decision_metrics([record("irrelevance", [], True), record("simple", []), record("parallel", [])])
        contrast = preregistered_contrast(main, control)
        self.assertTrue(contrast["directional_support"])
        self.assertEqual(contrast["overall_correct_delta"], -1)
        self.assertEqual(contrast["other_four_false_refusal_delta"], 2)
        unchanged_calls = deepcopy(main)
        unchanged_calls["irrelevance"]["false_calls"] = control["irrelevance"]["false_calls"]
        self.assertFalse(preregistered_contrast(unchanged_calls, control)["directional_support"])

    def test_wrong_adapter_and_runtime_drift_are_rejected(self):
        reference = read_json("results/base-v1/dev/manifest.json")
        candidate = deepcopy(reference)
        candidate["stage"] = candidate["model"]["stage"] = "stage3"
        prefix = "models/stage3/"
        files = {path[len(prefix):]: digest for path, digest in read_json("reports/lqr/stage3/sha256.json").items() if path.startswith(prefix)}
        candidate["model"]["adapter"] = {"files": files}
        candidate["runtime"]["active_adapters"] = ["default"]
        validate_comparable("stage3", candidate, reference)
        wrong = deepcopy(candidate)
        wrong["model"]["adapter"]["files"]["adapter_model.safetensors"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "adapter"):
            validate_comparable("stage3", wrong, reference)
        for field in ("generation_config", "versions", "batch_size"):
            wrong = deepcopy(candidate)
            wrong["runtime"][field] = "changed"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "runtime"):
                validate_comparable("stage3", wrong, reference)
        wrong = deepcopy(candidate)
        wrong["model"]["stage"] = "stage2"
        with self.assertRaisesRegex(ValueError, "stage"):
            validate_comparable("stage3", wrong, reference)


if __name__ == "__main__":
    unittest.main()
