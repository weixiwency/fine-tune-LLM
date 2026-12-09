import unittest

from evaluation.course import normalize


class CourseAdapterTests(unittest.TestCase):
    def test_preserve_request_tools_candidates_and_duplicate_calls(self):
        tools = [{"name": "a.f", "parameters": {"required": ["x"]}}]
        question = {"id": "parallel_99999", "question": [[{"role": "user", "content": "  literal <marker>\n"}]], "function": tools}
        call = {"a.f": {"x": [[1, 2], [3]]}}
        answer = {"id": question["id"], "ground_truth": [call, call]}
        q, a = normalize([question], [answer])
        self.assertEqual(q[0]["request"], "  literal <marker>\n")
        self.assertEqual(q[0]["tools"], tools)
        self.assertEqual(a[0]["calls"], [{"name": "a.f", "arguments": call["a.f"]}] * 2)
        self.assertEqual(q[0]["name_aliases"], {})

    def test_do_not_silently_flatten_multi_turn(self):
        message = {"role": "user", "content": "x"}
        with self.assertRaises(ValueError):
            normalize([{"id": "simple_99999", "question": [[message, message]], "function": []}],
                      [{"id": "simple_99999", "ground_truth": []}])

    def test_only_unique_bare_reference_names_can_align(self):
        q = {"id": "simple_99999", "question": [[{"role": "user", "content": "synthetic"}]], "function": [{"name": "a.f"}]}
        answer = {"id": q["id"], "ground_truth": [{"f": {}}]}
        self.assertEqual(normalize([q], [answer])[0][0]["name_aliases"], {"f": "a.f"})
        with self.assertRaises(ValueError):
            normalize([dict(q, function=[{"name": "a.f"}, {"name": "b.f"}])], [answer])
        with self.assertRaises(ValueError):
            normalize([q], [dict(answer, ground_truth=[{"wrong.f": {}}])])
