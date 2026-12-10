"""Real private course regression; never substitute a synthetic simple_363."""
import os
import unittest

from evaluation.data import load_dataset, read_json
from evaluation.scoring import score


@unittest.skipUnless(all(os.environ.get(key) for key in (
    "COURSE_DEV_QUESTIONS", "COURSE_DEV_ANSWERS", "SIMPLE363_CASES")),
    "Real dev and hyw-reviewed simple_363 cases have not been supplied")
class CourseRegression(unittest.TestCase):
    def test_actual_simple_363(self):
        questions, answers = load_dataset(os.environ["COURSE_DEV_QUESTIONS"], os.environ["COURSE_DEV_ANSWERS"])
        cases = read_json(os.environ["SIMPLE363_CASES"])
        self.assertEqual(cases["id"], "simple_363")
        self.assertTrue(cases["reviewer"].strip())
        self.assertEqual({case["correct"] for case in cases["cases"]}, {True, False})
        for case in cases["cases"]:
            self.assertIs(type(case["correct"]), bool)
            with self.subTest(label=case["label"]):
                actual = score(questions["simple_363"], answers["simple_363"], case["raw_output"])
                self.assertEqual(actual["correct"], case["correct"])
