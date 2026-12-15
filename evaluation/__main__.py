import argparse
import json
from pathlib import Path

from .data import index_rows, load_dataset, read_json, read_jsonl, write_json
from .reporting import comparison, summarize
from .runner import final_test, freeze, run, verify_run
from .scoring import score


def main():
    parser = argparse.ArgumentParser(description="lwx: strict tool-call evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    course = commands.add_parser("prepare-dev", help="Convert only the supplied course dev and Quick100")
    course.add_argument("benchmark")
    course.add_argument("--output", required=True)
    evaluate = commands.add_parser("run", help="Run dev, course Quick100, or a synthetic smoke test")
    for name in ("model", "protocol", "questions", "answers", "output"):
        evaluate.add_argument("--" + name, required=True)
    evaluate.add_argument("--split", choices=("dev", "quick100", "smoke"), required=True)
    evaluate.add_argument("--ids")
    scoring = commands.add_parser("score", help="Score recorded completions joined by ID")
    for name in ("questions", "answers", "predictions", "output"):
        scoring.add_argument("--" + name, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("records")
    summary.add_argument("--output", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("before")
    compare.add_argument("after")
    compare.add_argument("--output", required=True)
    check = commands.add_parser("verify")
    check.add_argument("directory")
    frozen = commands.add_parser("freeze")
    frozen.add_argument("plan")
    frozen.add_argument("--output", required=True)
    final = commands.add_parser("final-test")
    final.add_argument("frozen")
    final.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare-dev":
        from .course import convert
        result = convert(args.benchmark, args.output)
    elif args.command == "run":
        result = run(read_json(args.model), read_json(args.protocol), args.questions, args.answers,
                     args.output, args.split, args.ids)
    elif args.command == "score":
        questions, answers = load_dataset(args.questions, args.answers)
        predictions = index_rows(read_jsonl(args.predictions))
        if questions.keys() != predictions.keys():
            raise ValueError("Prediction IDs must exactly match question IDs; missing predictions are not dropped")
        rows = []
        for key, question in questions.items():
            prediction = predictions[key]
            if not isinstance(prediction.get("completion_text"), str) or not isinstance(prediction.get("raw_output"), str):
                raise ValueError("Predictions must contain raw_output and completion_text strings")
            rows.append({**prediction, "id": key, "category": question["category"],
                         **score(question, answers[key], prediction["completion_text"])})
        with Path(args.output).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        result = summarize(rows)
    elif args.command == "summarize":
        result = summarize(read_jsonl(args.records))
        write_json(args.output, result)
    elif args.command == "compare":
        result = comparison(read_jsonl(args.before), read_jsonl(args.after))
        write_json(args.output, result)
    elif args.command == "verify":
        result = verify_run(args.directory)
    elif args.command == "freeze":
        result = freeze(args.plan, args.output)
    else:
        result = final_test(args.frozen, args.output)
    # Avoid printing prompts, answers or private model paths from manifests.
    if args.command in ("run", "score", "summarize"):
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{args.command}: complete")


if __name__ == "__main__":
    main()
