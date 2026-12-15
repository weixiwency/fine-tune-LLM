import json
from pathlib import Path
import tempfile
import unittest

from evaluation.data import index_rows, load_dataset, read_json, read_jsonl, select_ids, write_json
from evaluation.inference import build_prompt, decode_completion, replace_fields
from evaluation.reporting import comparison, summarize
from evaluation.runner import final_test, freeze, run, verify_run


class FakeTokenizer:
    def decode(self, ids, **kwargs):
        return "".join({0: "PROMPT []", 1: "[", 2: "]", 3: "<eos>", 4: "<other>"}[x] for x in ids)


class BoundaryTests(unittest.TestCase):
    def test_only_new_tokens_are_scored(self):
        output = decode_completion(FakeTokenizer(), [0, 1, 2, 3], 1, [3])
        self.assertEqual(output["raw_output"], "[]<eos>")
        self.assertEqual(output["completion_text"], "[]")
        self.assertEqual(output["generated_token_ids"], [1, 2, 3])

    def test_nonterminal_special_tokens_are_preserved(self):
        output = decode_completion(FakeTokenizer(), [0, 4, 1, 2], 1, [3])
        self.assertEqual(output["completion_text"], "<other>[]")
        self.assertEqual(output["stop_reason"], "max_new_tokens")

    def test_batch_padding_after_eos_is_not_part_of_output(self):
        output = decode_completion(FakeTokenizer(), [0, 1, 2, 3, 3, 3], 1, [3])
        self.assertEqual(output["raw_output"], "[]<eos>")
        self.assertEqual(output["generated_token_ids"], [1, 2, 3])

    def test_substitution_does_not_reinterpret_user_text_or_json_braces(self):
        self.assertEqual(replace_fields('{"x": 1} {query} {tools}', {"query": "{tools}", "tools": "[]"}), '{"x": 1} {tools} []')
        with self.assertRaises(ValueError):
            replace_fields("{query}", {"query": "x", "tools": "[]"})


class FileFixtures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.questions = self.root / "questions.jsonl"
        self.answers = self.root / "answers.jsonl"

    def write_rows(self, path, rows):
        path.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")


class DatasetTests(FileFixtures):
    def test_duplicate_and_missing_ids_fail(self):
        for rows in ([{"id": "x"}, {"id": "x"}], [{}]):
            with self.assertRaises(ValueError):
                index_rows(rows)

    def test_answers_are_joined_by_id(self):
        questions = [{"id": key, "category": "none", "request": "keep  spaces\n", "tools": []} for key in ("a", "b")]
        answers = [{"id": key, "calls": []} for key in ("b", "a")]
        self.write_rows(self.questions, questions)
        self.write_rows(self.answers, answers)
        q, a = load_dataset(self.questions, self.answers)
        self.assertEqual(a[q["a"]["id"]]["id"], "a")
        self.write_rows(self.answers, answers[:1])
        with self.assertRaises(ValueError):
            load_dataset(self.questions, self.answers)

    def test_alias_cannot_shadow_a_real_tool(self):
        q = {"id": "a", "category": "simple", "request": "x", "tools": [{"name": "a.f"}, {"name": "b.f"}],
             "name_aliases": {"a.f": "b.f"}}
        self.write_rows(self.questions, [q])
        self.write_rows(self.answers, [{"id": "a", "calls": []}])
        with self.assertRaises(ValueError):
            load_dataset(self.questions, self.answers)

    def test_quick_selection_must_be_unique_subset(self):
        path = self.root / "ids.json"
        for ids in (["a", "a"], ["b"]):
            write_json(path, ids)
            with self.assertRaises(ValueError):
                select_ids({"a": {}}, path)

    def test_summary_keeps_format_failures_and_rejects_duplicates(self):
        rows = [{"id": "a", "category": "simple", "correct": True, "error_tags": []},
                {"id": "b", "category": "simple", "correct": False, "error_tags": ["format", "empty_output"]}]
        self.assertEqual(summarize(rows)["total"], {"correct": 1, "total": 2, "accuracy": 0.5})
        with self.assertRaises(ValueError):
            summarize(rows + rows)
        after = [dict(row, correct=True, error_tags=[]) for row in rows]
        self.assertEqual(comparison(rows, after)["counts"], {"still_correct": 1, "improved": 1})


class RunTests(FileFixtures):
    def prepare(self, count=2):
        system = self.root / "system.txt"
        user = self.root / "user.txt"
        system.write_text("synthetic system\n", encoding="utf-8")
        user.write_text("TOOLS={tools}\nREQUEST={query}\n", encoding="utf-8")
        self.protocol = {"system_prompt": str(system), "user_message_format": str(user),
                         "tools_field": "tools", "request_field": "query", "input_format": "{system}\n{user}\nANSWER:",
                         "max_input_tokens": 100, "max_new_tokens": 10, "eos_token_ids": [3], "pad_token_id": 3,
                         "add_special_tokens": False, "seed": 42, "dtype": "float32", "device": "cpu"}
        self.spec = {"stage": "base", "base": "synthetic/test", "revision": "a" * 40}
        questions = [{"id": f"synthetic_{i}", "category": f"class{i % 5}",
                      "request": "preserve {tools}  \n", "tools": []} for i in range(count)]
        self.write_rows(self.questions, questions)
        self.write_rows(self.answers, [{"id": q["id"], "calls": []} for q in reversed(questions)])

    def test_run_records_and_summary_can_be_verified(self):
        self.prepare()
        protocol = self.protocol

        class Generator:
            metadata = {"synthetic": True}

            def __init__(self, *_):
                pass

            def generate(self, q):
                return {"actual_input": build_prompt(q, protocol), "raw_output": "[]", "completion_text": "[]"}

        directory = self.root / "run"
        summary = run(self.spec, protocol, self.questions, self.answers, directory, "smoke", generator_factory=Generator)
        self.assertEqual(summary["total"]["total"], 2)
        self.assertEqual(verify_run(directory)["status"], "complete")
        records = read_jsonl(directory / "records.jsonl")
        self.assertIn("preserve {tools}  \n", records[0]["actual_input"]["prompt"])
        self.assertEqual(summarize(records), read_json(directory / "summary.json"))
        with self.assertRaises(FileExistsError):
            run(self.spec, protocol, self.questions, self.answers, directory, "smoke", generator_factory=Generator)
        (directory / "records.jsonl").write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            verify_run(directory)

    def test_dev_cannot_silently_run_fewer_questions(self):
        self.prepare()
        with self.assertRaises(ValueError):
            run(self.spec, self.protocol, self.questions, self.answers, self.root / "dev", "dev")

    def test_incomplete_freeze_is_rejected(self):
        self.prepare()
        protocol_path = self.root / "protocol.json"
        write_json(protocol_path, self.protocol)
        plan = self.root / "plan.json"
        write_json(plan, {"protocol": str(protocol_path)})
        with self.assertRaises(ValueError):
            freeze(plan, self.root / "frozen.json")


if __name__ == "__main__":
    unittest.main()
