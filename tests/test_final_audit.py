"""Ensure final-test audit cannot silently accept a dev split or alternate adapter."""

from copy import deepcopy
import unittest
from scripts.final_test_audit import check_binding


class FinalAuditTests(unittest.TestCase):
    def setUp(self):
        self.identity = {"stage": "stage3", "base": {"revision": "fixed"}, "adapter": {"files": {"weights": "main"}}}
        self.frozen = {"protocol_identity": {"fixed": True}, "models": {"stage3": {"identity": self.identity}}}
        self.manifest = {"split": "test", "expected_count": 750, "stage": "stage3", "model": self.identity,
                         "protocol": {"fixed": True}, "questions_sha256": "q", "answers_sha256": "a"}

    def test_valid_frozen_binding(self):
        check_binding(self.manifest, self.frozen, "stage3", "q", "a")

    def test_reject_dev_partial_test_changed_protocol_and_answers(self):
        for field, value in (("split", "dev"), ("expected_count", 500), ("protocol", {"fixed": False}),
                             ("questions_sha256", "changed"), ("answers_sha256", "changed"), ("stage", "stage2")):
            bad = deepcopy(self.manifest)
            bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_binding(bad, self.frozen, "stage3", "q", "a")

    def test_reject_ablation_in_main_model_slot(self):
        bad = deepcopy(self.manifest)
        bad["model"]["adapter"]["files"]["weights"] = "ablation"
        with self.assertRaisesRegex(ValueError, "wrong frozen model"):
            check_binding(bad, self.frozen, "stage3", "q", "a")


if __name__ == "__main__":
    unittest.main()
