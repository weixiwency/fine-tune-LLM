"""Reject incomparable or tampered evidence; count all transitions including zeros."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from evaluation.data import read_json, read_jsonl
from scripts.stage2_analysis import STATES, audit_record, compare, write_comparison


def fixture(key, status):
    return {"id": key, "category": "simple", "question": {"id": key}, "answer": {},
            "actual_input": {"prompt": "fixed"}, "input_token_ids": [1, 2],
            "input_attention_mask": [1, 1], "generation_start": 2,
            "correct": status == "correct", "stop_reason": "eos",
            "error_tags": [] if status == "correct" else ["format"] if status == "format_error" else ["call_count", "no_call_decision"]}


class TransitionTests(unittest.TestCase):
    def test_nine_cells_id_join_and_overlapping_errors(self):
        before, after = [], []
        for i, a in enumerate(STATES):
            for j, b in enumerate(STATES):
                key = f"case_{i}_{j}"
                before.append(fixture(key, a))
                after.append(fixture(key, b))
        result = compare(before, list(reversed(after)))
        self.assertEqual(result["total"]["matrix"], {s: {t: 1 for t in STATES} for s in STATES})
        self.assertEqual(result["total"]["outcomes"], {"improved": 2, "regressed": 2, "still_correct": 1, "still_wrong": 4})
        self.assertEqual(result["total"]["format_fixed"], 2)
        self.assertEqual(result["total"]["format_fixed_but_still_wrong"], 1)
        self.assertEqual(result["total"]["after_call_errors"], {"tool_name": 0, "arguments": 0, "call_count": 3, "no_call_decision": 3})
        self.assertEqual(result["categories"]["irrelevance"]["total"], 0)

    def test_rejects_duplicate_missing_id_or_changed_inputs(self):
        a = fixture("one", "correct")
        for bad in ([a, a], [fixture("two", "correct")], []):
            with self.assertRaises(ValueError):
                compare([a], bad)
        for key, value in (("category", "parallel"), ("question", {"changed": True}),
                           ("answer", {"changed": True}), ("input_token_ids", [2, 1]),
                           ("actual_input", {"prompt": "different"}), ("input_attention_mask", [0, 1])):
            b = deepcopy(a)
            b[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare([a], [b])

    def test_real_record_rescores_and_detects_tampering(self):
        row = read_jsonl("results/base-v1/dev/records.jsonl")[0]
        protocol = read_json("configs/protocol.json")
        audit_record(row, row["question"], row["answer"], protocol)
        mutations = {"correct": not row["correct"], "generation_start": 0,
                     "input_attention_mask": [1, 0], "generated_token_ids": [],
                     "raw_output": "tampered", "stop_reason": "unknown"}
        for key, value in mutations.items():
            altered = deepcopy(row)
            altered[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit_record(altered, row["question"], row["answer"], protocol)

    def test_case_selection_is_deterministic_and_preserves_zero_cells(self):
        row = read_jsonl("results/base-v1/dev/records.jsonl")[0]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            write_comparison(output, "same", [row], [row])
            ids = read_json(output / "same-ids.json")
            self.assertEqual(len(ids), 9)
            self.assertEqual(sum(map(len, ids.values())), 1)
            cases = read_json(output / "same-cases.json")
            self.assertTrue(cases)
            self.assertEqual(cases[0]["before"]["raw_output"], row["raw_output"])


if __name__ == "__main__":
    unittest.main()
