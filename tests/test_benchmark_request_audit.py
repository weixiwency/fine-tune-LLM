import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.validate_and_audit import Issues, audit_benchmark_split, benchmark_request


class BenchmarkRequestAudit(unittest.TestCase):
    def test_nested_course_request_preserves_text(self):
        self.assertEqual(benchmark_request([[{"role": "user", "content": "  Question\nA  "}]]), "  Question\nA  ")

    def test_invalid_structure_cannot_become_an_empty_request(self):
        for question in (None, [], [{}], [[{"role": "assistant", "content": "A"}]],
                         [[{"role": "user", "content": "  "}]],
                         [[{"role": "user", "content": 1}]],
                         [[{"role": "user", "content": "A"}, {"role": "user", "content": "B"}]]):
            with self.subTest(question=question), self.assertRaises(ValueError):
                benchmark_request(question)

    def test_distinct_nested_requests_have_no_false_overlap(self):
        issues, results = Issues(), []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, content in (("dev", "  Question\nA "), ("test", "Question B")):
                questions, answers = root / (split + ".jsonl"), root / (split + ".answers.jsonl")
                rows = [{"id": "simple_1", "function": [], "question": [[{"role": "user", "content": content}]]},
                        {"id": "simple_2", "function": [], "question": [{}]}]
                questions.write_text("".join(json.dumps(row) + "\n" for row in rows))
                answers.write_text("".join(json.dumps({"id": row["id"], "ground_truth": []}) + "\n" for row in rows))
                results.append(audit_benchmark_split(split, questions, answers, issues))
        self.assertEqual(results[0]["request_hashes"], {hashlib.sha256(b"question a").hexdigest()})
        self.assertFalse(results[0]["request_hashes"] & results[1]["request_hashes"])
        self.assertEqual(sum(row["code"] == "bad_question_messages" for row in issues.rows), 2)
