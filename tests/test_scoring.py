import json
import unittest

from evaluation.scoring import json_equal, parse_output, score


def question(required=(), names=("weather",)):
    return {"id": "synthetic", "category": "simple", "request": "synthetic",
            "tools": [{"name": name, "parameters": {"type": "object", "required": list(required)}} for name in names]}


def call(value, name="weather"):
    return {"name": name, "arguments": value}


def grade(actual, expected, q=None):
    return score(q or question(), {"calls": expected}, json.dumps(actual))


class ParsingTests(unittest.TestCase):
    def test_nested_arrays_and_brackets_in_strings(self):
        values = [call({"x": [["]", "\\\"["], {"key": [1, 2]}]})]
        self.assertEqual(parse_output(" \n\t" + json.dumps(values))[0], values)

    def test_first_array_only(self):
        for suffix in (" explanation", "[", "[]", "\n```", " NaN"):
            with self.subTest(suffix=suffix):
                self.assertEqual(parse_output("[]" + suffix), ([], None))

    def test_invalid_outputs_are_not_repaired(self):
        cases = {"": "empty_output", " \n": "empty_output", "```json\n[]\n```": "not_array_prefix",
                 "Here: []": "not_array_prefix", "{}": "not_array_prefix", "[": "invalid_json",
                 '[{"name":"x","arguments":{}}': "invalid_json", "[1,]": "invalid_json",
                 '[{"name":"x","arguments":{"v":NaN}}]': "invalid_json",
                 '[{"name":"x","arguments":{"v":1e999}}]': "invalid_json",
                 '[{"name":"x","name":"y","arguments":{}}]': "invalid_json"}
        for raw, reason in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_output(raw), (None, reason))

    def test_call_schema(self):
        for value in ([[]], [1], [{}], [{"name": 1, "arguments": {}}], [{"name": "x", "arguments": []}]):
            with self.subTest(value=value):
                self.assertEqual(parse_output(json.dumps(value))[1], "invalid_call_schema")


class MatchingTests(unittest.TestCase):
    def test_json_type_equivalence(self):
        for left, right in [(True, 1), (False, 0), ("1", 1), ([True], [1]), ({"v": False}, {"v": 0})]:
            with self.subTest(left=left, right=right):
                self.assertFalse(json_equal(left, right))
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal({"a": [None, 1]}, {"a": [None, 1.0]}))

    def test_candidates_compare_whole_values(self):
        expected = [call({"x": [[1, 2], [3]]})]
        self.assertTrue(grade([call({"x": [1, 2]})], expected)["correct"])
        self.assertFalse(grade([call({"x": 1})], expected)["correct"])
        self.assertFalse(grade([call({"x": [2, 1]})], expected)["correct"])

    def test_optional_omission_requires_empty_string_candidate(self):
        self.assertTrue(grade([call({})], [call({"x": ["", "NY"]})])["correct"])
        self.assertFalse(grade([call({})], [call({"x": [None]})])["correct"])
        self.assertFalse(grade([call({})], [call({"x": [""]})], question(required=("x",)))["correct"])
        self.assertTrue(grade([call({"x": ""})], [call({"x": [""]})], question(required=("x",)))["correct"])

    def test_extra_argument_is_wrong(self):
        self.assertFalse(grade([call({"x": 1})], [call({})])["correct"])

    def test_calls_can_reorder(self):
        self.assertTrue(grade([call({"x": 2}), call({"x": 1})], [call({"x": [1]}), call({"x": [2]})])["correct"])

    def test_overlapping_candidates_require_augmenting_path(self):
        self.assertTrue(grade([call({"x": 1}), call({"x": 2})], [call({"x": [1, 2]}), call({"x": [1]})])["correct"])

    def test_duplicate_multiplicity(self):
        expected = [call({"x": [1]}), call({"x": [1]})]
        self.assertTrue(grade([call({"x": 1}), call({"x": 1})], expected)["correct"])
        self.assertFalse(grade([call({"x": 1})], expected)["correct"])
        self.assertFalse(grade([call({"x": 1}), call({"x": 2})], expected)["correct"])

    def test_empty_call_decision(self):
        self.assertTrue(grade([], [])["correct"])
        self.assertFalse(grade([], [call({})])["correct"])
        self.assertFalse(grade([call({})], [])["correct"])

    def test_namespaces_are_not_stripped(self):
        q = question(names=("a.lookup", "b.lookup"))
        expected = [call({}, "a.lookup")]
        self.assertTrue(grade([call({}, "a.lookup")], expected, q)["correct"])
        for name in ("lookup", "b.lookup", "A.lookup"):
            self.assertFalse(grade([call({}, name)], expected, q)["correct"])
        q["name_aliases"] = {"legacy_lookup": "a.lookup"}
        self.assertTrue(grade([call({}, "legacy_lookup")], expected, q)["correct"])

    def test_wrong_name_and_arguments_tags(self):
        self.assertEqual(grade([call({}, "unknown")], [call({})])["error_tags"], ["tool_name"])
        self.assertEqual(grade([call({"x": True})], [call({"x": [1]})])["error_tags"], ["arguments"])


if __name__ == "__main__":
    unittest.main()
