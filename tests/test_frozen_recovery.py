"""Recovery must preserve batch membership and cannot resample saved IDs."""
import unittest
from scripts.resume_frozen_test import validate_prefix


class FrozenRecoveryTests(unittest.TestCase):
    def test_accept_exact_complete_batch_prefix(self):
        questions = [{"id": str(i)} for i in range(10)]
        validate_prefix(questions[:4], questions, 4, 4)

    def test_reject_partial_batch_reordering_duplicate_and_complete_run(self):
        q = [{"id": str(i)} for i in range(10)]
        for rows, batch_size, count in ((q[:3], 4, 3), (list(reversed(q[:4])), 4, 4),
                                        ([q[0]] * 4, 4, 4), (q, 2, 10), (q[:4], 4, 8)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_prefix(rows, q, batch_size, count)


if __name__ == "__main__":
    unittest.main()
