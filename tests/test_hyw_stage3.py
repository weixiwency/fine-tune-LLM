import unittest
from pathlib import Path

from evaluation.data import read_json, read_jsonl, sha256
from scripts.hyw_dev import analyze, contrast, kind
from scripts.hyw_stage3 import OUT, REPORT, compatible, verify, norm
from training.data import question, load_inputs


class HandoffTests(unittest.TestCase):
    def test_training_contract_and_pairs(self):
        verify()
        with self.assertRaises(ValueError):
            load_inputs("stage3", "configs/hyw-ablation.json")

    def test_no_dev_prompts_or_request_overlap(self):
        dev = {norm(r["request"]) for r in read_jsonl("private/course-dev/dev.questions.jsonl")}
        for run in ("main", "ablation"):
            train = read_jsonl(OUT / f"{run}.jsonl")
            self.assertFalse(dev & {norm(question(r)["request"]) for r in train})

    def test_reject_adjacent_domains_and_mismatched_tool_counts(self):
        a = ("music", "query", [{"name":"music"}])
        self.assertFalse(compatible(a, ("social", "query", [{"name":"video"}])))
        self.assertFalse(compatible(a, ("travel", "query", [{"name":"a"},{"name":"b"}])))
        self.assertFalse(compatible(a, ("travel", "query", [{"name":"music"}])))

    def test_rescored_dev(self):
        out = analyze()
        self.assertEqual(out, read_json(REPORT / "dev.json"))
        self.assertEqual(out["metrics"]["stage2"]["irrelevance"]["groups"],
                         {"invalid":10,"supplied_only":70,"outside_candidates":20})
        self.assertEqual(len(out["target_ids"]),100)

    def test_direction_requires_both_changes(self):
        baseline = read_json(REPORT / "dev.json")["metrics"]["stage2"]
        for correct, false_calls, expected in [(0,80,False),(1,90,False),(1,89,True)]:
            main = dict(baseline, irrelevance=dict(correct=correct,false_calls=false_calls))
            self.assertEqual(contrast(main,baseline)["directional_support"],expected)
        row = dict(category="simple",correct=False,error_tags=["call_count"],parsed=[])
        self.assertEqual(kind(row),"false_refusal")
        self.assertEqual(kind(dict(row,error_tags=["format"],parsed=None)),"invalid")

    def test_materials(self):
        for file in read_json(REPORT / "materials.json")["files"]:
            path = Path(file["path"])
            self.assertEqual(path.stat().st_size,file["bytes"],path)
            self.assertEqual(sha256(path),file["sha256"],path)
