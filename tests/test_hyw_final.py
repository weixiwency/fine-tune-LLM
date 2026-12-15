import unittest
from pathlib import Path

from evaluation.data import read_json, sha256
from scripts.hyw_final import REPORT, rebuild


class FinalHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_json(REPORT / "evidence.json")

    def test_rebuild(self):
        self.assertEqual(rebuild(), self.data)

    def test_effect_is_paired(self):
        result = self.data["matched"]["stage3-ablation"]
        counts = result["counts"]
        wins = sum(n for key,n in counts.items() if key.endswith("-> correct_empty"))
        losses = sum(n for key,n in counts.items() if key.startswith("lost_"))
        self.assertEqual((wins, losses, counts["other_improved"]), (66,23,18))
        self.assertEqual(wins+counts["other_improved"]-losses, self.data["hypothesis"]["overall_correct_delta"])
        self.assertEqual(self.data["hypothesis"]["target_false_call_delta"], -57)
        self.assertTrue(self.data["hypothesis"]["directional_support"])

    def test_decisions_and_parallel_errors(self):
        refusals = self.data["false_refusals"]
        self.assertEqual(set(refusals), {"multiple_119", "multiple_153"})
        self.assertEqual(refusals["multiple_119"]["stage2"], "arguments")
        self.assertEqual(refusals["multiple_153"]["stage2"], "correct")
        both = self.data["parallel"]["stage3"].values()
        self.assertEqual(sum(v["count_direction"]["too_few"] for v in both), 34)
        self.assertEqual(sum(v["outcomes"]["call_count"] for v in both), 40)

    def test_delivery_files(self):
        for entry in read_json(REPORT/"materials.json")["files"]:
            path = Path(entry["path"])
            self.assertEqual(path.stat().st_size, entry["bytes"], str(path))
            self.assertEqual(sha256(path), entry["sha256"], str(path))
