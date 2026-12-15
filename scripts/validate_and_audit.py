#!/usr/bin/env python3
"""Audit Project2 training and benchmark data using only the Python standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


USER_PREFIX = "Available tools:\n"
USER_MARKER = "\n\nUser request:\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def describe(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "p50": None, "p90": None, "p95": None, "max": None, "mean": None}
    ordered = sorted(values)

    def percentile(q: float) -> int:
        index = round((len(ordered) - 1) * q)
        return ordered[index]

    return {
        "min": ordered[0],
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "max": ordered[-1],
        "mean": round(statistics.fmean(ordered), 2),
    }


class Issues:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(
        self,
        dataset: str,
        line: int | str,
        source_id: str,
        severity: str,
        code: str,
        detail: str,
    ) -> None:
        self.rows.append(
            {
                "dataset": dataset,
                "line_1based": line,
                "source_id": source_id,
                "severity": severity,
                "code": code,
                "detail": detail,
            }
        )


def load_id_map(path: Path, issues: Issues, dataset: str) -> dict[int, dict[str, str]]:
    mapping: dict[int, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                line_no = int(row["line_1based"])
            except (KeyError, TypeError, ValueError):
                issues.add(dataset, "", "", "error", "bad_id_map_row", json.dumps(row, ensure_ascii=False))
                continue
            if line_no in mapping:
                issues.add(dataset, line_no, row.get("source_id", ""), "error", "duplicate_line_in_id_map", "line_1based repeated")
            mapping[line_no] = row
    return mapping


def parse_user(content: str) -> tuple[list[dict[str, Any]], str]:
    if not content.startswith(USER_PREFIX) or USER_MARKER not in content:
        raise ValueError("expected 'Available tools' prefix and 'User request' marker")
    tools_text, request = content[len(USER_PREFIX) :].split(USER_MARKER, 1)
    tools = json.loads(tools_text)
    if not isinstance(tools, list):
        raise ValueError("tool definitions are not a JSON list")
    return tools, request


def schema_fields(tool: dict[str, Any]) -> tuple[set[str], set[str]]:
    parameters = tool.get("parameters", {})
    if not isinstance(parameters, dict):
        return set(), set()
    is_json_schema = (
        isinstance(parameters.get("properties"), dict)
        and (
            isinstance(parameters.get("type"), str)
            or isinstance(parameters.get("required"), list)
            or "additionalProperties" in parameters
            or "$schema" in parameters
        )
    )
    if is_json_schema:
        allowed = set(parameters["properties"])
    else:
        # Some xLAM records use a flat {parameter_name: definition} mapping.
        # In that representation, "type" may itself be a real parameter name.
        allowed = set(parameters)
        if isinstance(parameters.get("type"), str):
            allowed.discard("type")
        if isinstance(parameters.get("required"), list):
            allowed.discard("required")
        if isinstance(parameters.get("additionalProperties"), (bool, type(None))):
            allowed.discard("additionalProperties")
        allowed.discard("$schema")
    required_value = parameters.get("required", [])
    required = set(required_value) if isinstance(required_value, list) else set()
    return allowed, required


def audit_training_file(
    dataset: str,
    data_path: Path,
    ids_path: Path,
    expected_system: str,
    issues: Issues,
) -> dict[str, Any]:
    id_map = load_id_map(ids_path, issues, dataset)
    counts = Counter()
    call_count_hist = Counter()
    candidate_count_hist = Counter()
    message_chars: list[int] = []
    request_chars: list[int] = []
    assistant_chars: list[int] = []
    record_hashes: set[str] = set()
    request_hashes: set[str] = set()
    first_record_by_hash: dict[str, int] = {}
    first_request_by_hash: dict[str, int] = {}
    request_duplicate_pairs = 0

    with data_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            counts["records"] += 1
            source_id = id_map.get(line_no, {}).get("source_id", "")
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                issues.add(dataset, line_no, source_id, "error", "invalid_record_json", str(exc))
                continue
            record_digest = stable_hash(obj)
            if record_digest in first_record_by_hash:
                counts["exact_duplicate_records"] += 1
                issues.add(dataset, line_no, source_id, "warning", "exact_duplicate_record", f"same as line {first_record_by_hash[record_digest]}")
            else:
                first_record_by_hash[record_digest] = line_no
            record_hashes.add(record_digest)

            messages = obj.get("messages") if isinstance(obj, dict) else None
            if not isinstance(messages, list) or len(messages) != 3:
                issues.add(dataset, line_no, source_id, "error", "bad_messages_shape", "expected exactly 3 messages")
                continue
            roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
            if roles != ["system", "user", "assistant"]:
                issues.add(dataset, line_no, source_id, "error", "bad_role_order", str(roles))
            contents = [message.get("content") if isinstance(message, dict) else None for message in messages]
            if not all(isinstance(content, str) for content in contents):
                issues.add(dataset, line_no, source_id, "error", "non_string_content", "all message contents must be strings")
                continue
            system_text, user_text, assistant_text = contents
            message_chars.append(sum(len(content) for content in contents))
            assistant_chars.append(len(assistant_text))
            if system_text.strip() != expected_system:
                counts["system_prompt_mismatch"] += 1
                issues.add(dataset, line_no, source_id, "warning", "system_prompt_mismatch", "system message differs from benchmark/system_prompt.txt")

            try:
                tools, request = parse_user(user_text)
            except (ValueError, json.JSONDecodeError) as exc:
                issues.add(dataset, line_no, source_id, "error", "invalid_user_template", str(exc))
                continue
            request_chars.append(len(request))
            request_digest = hashlib.sha256(normalize_text(request).encode("utf-8")).hexdigest()
            if request_digest in first_request_by_hash:
                request_duplicate_pairs += 1
                counts["duplicate_normalized_requests"] += 1
            else:
                first_request_by_hash[request_digest] = line_no
            request_hashes.add(request_digest)

            names: list[str] = []
            tool_by_name: dict[str, dict[str, Any]] = {}
            malformed_tools = False
            for tool in tools:
                if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                    malformed_tools = True
                    continue
                name = tool["name"]
                names.append(name)
                tool_by_name[name] = tool
            if malformed_tools:
                issues.add(dataset, line_no, source_id, "error", "malformed_tool_definition", "one or more tools lack a string name")
            if len(names) != len(set(names)):
                issues.add(dataset, line_no, source_id, "warning", "duplicate_candidate_tool_name", "candidate tool names are not unique")
            candidate_count_hist[len(tools)] += 1

            try:
                calls = json.loads(assistant_text)
            except json.JSONDecodeError as exc:
                issues.add(dataset, line_no, source_id, "error", "invalid_assistant_json", str(exc))
                continue
            if not isinstance(calls, list):
                issues.add(dataset, line_no, source_id, "error", "assistant_not_array", "assistant label must be a JSON array")
                continue
            call_count_hist[len(calls)] += 1
            if not calls:
                counts["no_call_labels"] += 1
            if len(calls) > 1:
                counts["multi_call_labels"] += 1
            if len(calls) >= 10:
                counts["extreme_call_count"] += 1
                issues.add(dataset, line_no, source_id, "warning", "extreme_call_count", f"assistant label contains {len(calls)} calls")
            called_names: list[str] = []
            for call_index, call in enumerate(calls):
                if not isinstance(call, dict):
                    issues.add(dataset, line_no, source_id, "error", "call_not_object", f"call index {call_index}")
                    continue
                if set(call) != {"name", "arguments"}:
                    issues.add(dataset, line_no, source_id, "error", "bad_call_keys", f"call index {call_index}; keys={sorted(call)}")
                name = call.get("name")
                arguments = call.get("arguments")
                if not isinstance(name, str):
                    issues.add(dataset, line_no, source_id, "error", "bad_call_name", f"call index {call_index}")
                    continue
                called_names.append(name)
                if name not in tool_by_name:
                    issues.add(dataset, line_no, source_id, "error", "unknown_called_tool", name)
                if not isinstance(arguments, dict):
                    issues.add(dataset, line_no, source_id, "error", "arguments_not_object", f"call index {call_index}")
                    continue
                if name in tool_by_name:
                    allowed, required = schema_fields(tool_by_name[name])
                    unknown_args = set(arguments) - allowed if allowed else set()
                    missing_args = required - set(arguments)
                    if unknown_args:
                        issues.add(dataset, line_no, source_id, "warning", "unknown_argument_name", f"{name}: {sorted(unknown_args)}")
                    if missing_args:
                        issues.add(dataset, line_no, source_id, "warning", "missing_required_argument", f"{name}: {sorted(missing_args)}")
            if len(set(called_names)) > 1:
                counts["multiple_distinct_tools"] += 1
            if len(called_names) > len(set(called_names)):
                counts["repeated_same_tool"] += 1

    if len(id_map) != counts["records"]:
        issues.add(dataset, "", "", "error", "id_map_count_mismatch", f"ids={len(id_map)}, records={counts['records']}")
    missing_lines = sorted(set(range(1, counts["records"] + 1)) - set(id_map))
    if missing_lines:
        issues.add(dataset, "", "", "error", "id_map_missing_lines", f"first missing lines: {missing_lines[:20]}")

    return {
        "path": str(data_path),
        "ids_path": str(ids_path),
        "sha256": sha256_file(data_path),
        "counts": dict(counts),
        "call_count_histogram": {str(k): v for k, v in sorted(call_count_hist.items())},
        "candidate_tool_count_histogram": {str(k): v for k, v in sorted(candidate_count_hist.items())},
        "message_chars": describe(message_chars),
        "request_chars": describe(request_chars),
        "assistant_chars": describe(assistant_chars),
        "unique_record_hashes": len(record_hashes),
        "unique_request_hashes": len(request_hashes),
        "record_hashes": record_hashes,
        "request_hashes": request_hashes,
        "request_duplicate_pairs": request_duplicate_pairs,
    }


def category_from_id(item_id: str) -> str:
    return item_id.rsplit("_", 1)[0] if "_" in item_id else "unknown"


def benchmark_request(question: Any) -> str:
    """Read the course's single-turn [[user message]] structure; never hash blanks."""
    if not isinstance(question, list) or len(question) != 1:
        raise ValueError("expected exactly one question turn")
    turn = question[0]
    if not isinstance(turn, list) or len(turn) != 1 or not isinstance(turn[0], dict):
        raise ValueError("expected exactly one message in the question turn")
    message = turn[0]
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, str) or not content.strip():
        raise ValueError("expected a user message with nonempty text")
    return content


def audit_benchmark_split(
    split: str,
    questions_path: Path,
    answers_path: Path,
    issues: Issues,
) -> dict[str, Any]:
    question_ids: list[str] = []
    answer_ids: list[str] = []
    categories = Counter()
    tool_counts: list[int] = []
    request_hashes: set[str] = set()
    duplicate_ids = 0
    seen_ids: set[str] = set()

    with questions_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                issues.add(f"benchmark_{split}", line_no, "", "error", "invalid_question_json", str(exc))
                continue
            item_id = obj.get("id")
            if not isinstance(item_id, str):
                issues.add(f"benchmark_{split}", line_no, "", "error", "missing_question_id", "")
                continue
            if item_id in seen_ids:
                duplicate_ids += 1
                issues.add(f"benchmark_{split}", line_no, item_id, "error", "duplicate_question_id", "")
            seen_ids.add(item_id)
            question_ids.append(item_id)
            categories[category_from_id(item_id)] += 1
            functions = obj.get("function")
            if not isinstance(functions, list):
                functions = [functions] if isinstance(functions, dict) else []
            tool_counts.append(len(functions))
            try:
                request = benchmark_request(obj.get("question"))
            except ValueError as exc:
                issues.add(f"benchmark_{split}", line_no, item_id, "error", "bad_question_messages", str(exc))
            else:
                request_hashes.add(hashlib.sha256(normalize_text(request).encode("utf-8")).hexdigest())

    seen_answer_ids: set[str] = set()
    with answers_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                issues.add(f"benchmark_{split}", line_no, "", "error", "invalid_answer_json", str(exc))
                continue
            item_id = obj.get("id")
            if not isinstance(item_id, str):
                issues.add(f"benchmark_{split}", line_no, "", "error", "missing_answer_id", "")
                continue
            if item_id in seen_answer_ids:
                issues.add(f"benchmark_{split}", line_no, item_id, "error", "duplicate_answer_id", "")
            seen_answer_ids.add(item_id)
            answer_ids.append(item_id)

    missing_answers = sorted(set(question_ids) - set(answer_ids))
    extra_answers = sorted(set(answer_ids) - set(question_ids))
    if missing_answers:
        issues.add(f"benchmark_{split}", "", "", "error", "missing_answer_ids", str(missing_answers[:20]))
    if extra_answers:
        issues.add(f"benchmark_{split}", "", "", "error", "extra_answer_ids", str(extra_answers[:20]))

    return {
        "questions_path": str(questions_path),
        "answers_path": str(answers_path),
        "question_count": len(question_ids),
        "unique_request_hashes": len(request_hashes),
        "answer_count": len(answer_ids),
        "duplicate_question_ids": duplicate_ids,
        "categories": dict(sorted(categories.items())),
        "candidate_tool_count": describe(tool_counts),
        "question_ids": set(question_ids),
        "request_hashes": request_hashes,
    }


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items() if key not in {"record_hashes", "request_hashes", "question_ids"}}
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    return value


def write_markdown(report: dict[str, Any], path: Path) -> None:
    training = report["training"]
    benchmark = report["benchmark"]
    overlaps = report["overlaps"]
    issues = report["issues_summary"]
    lines = [
        "# Project2 数据审计报告",
        "",
        "> 本报告由 `scripts/validate_and_audit.py` 生成。测试集只检查结构、ID 和精确文本泄漏，不利用答案调参。",
        "",
        "## 1. 数据规模",
        "",
        "| 数据集 | 记录数 | 唯一完整样本 | 唯一请求 | 空调用 | 多调用 | 多种工具调用 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("initial_train", "validation", "extension_pool"):
        item = training[name]
        counts = item["counts"]
        lines.append(
            f"| {name} | {counts.get('records', 0):,} | {item['unique_record_hashes']:,} | {item['unique_request_hashes']:,} | "
            f"{counts.get('no_call_labels', 0):,} | {counts.get('multi_call_labels', 0):,} | {counts.get('multiple_distinct_tools', 0):,} |"
        )
    lines.extend([
        "",
        "### 值得人工关注的训练数据现象",
        "",
        f"- initial_train：完整重复 {training['initial_train']['counts'].get('exact_duplicate_records', 0):,} 条；重复候选工具名和极端调用数见问题清单。",
        f"- extension_pool：完整重复 {training['extension_pool']['counts'].get('exact_duplicate_records', 0):,} 条；归一化请求重复 {training['extension_pool']['counts'].get('duplicate_normalized_requests', 0):,} 条。",
        f"- 三个训练侧文件的空调用标签均为 0；dev 中有 {benchmark['dev']['categories'].get('irrelevance', 0):,} 道 Irrelevance 题，这是需结合模型结果验证的候选覆盖缺口。",
        f"- initial_train 最大调用数：{max(int(key) for key in training['initial_train']['call_count_histogram']):,}；extension_pool 最大调用数：{max(int(key) for key in training['extension_pool']['call_count_histogram']):,}。",
        "- 上述均先标记为 warning，是否删除必须结合阶段二错误和人工复核决定。",
    ])
    lines.extend([
        "",
        "## 2. 评测集结构",
        "",
        "| 划分 | 题目数 | 答案数 | 类别分布 |",
        "|---|---:|---:|---|",
    ])
    for split in ("dev", "test"):
        item = benchmark[split]
        categories = ", ".join(f"{key}={value}" for key, value in item["categories"].items())
        lines.append(f"| {split} | {item['question_count']:,} | {item['answer_count']:,} | {categories} |")
    lines.extend([
        "",
        "## 3. 重复与泄漏检查",
        "",
        "| 检查项 | 精确匹配数 |",
        "|---|---:|",
    ])
    for key, value in overlaps.items():
        lines.append(f"| {key} | {value:,} |")
    lines.extend([
        "",
        "## 4. 质量问题汇总",
        "",
        f"- error：{issues.get('error', 0):,}",
        f"- warning：{issues.get('warning', 0):,}",
        f"- info：{issues.get('info', 0):,}",
        "",
        "逐条问题见 `quality_issues.csv`。warning 需要人工复核，不等同于确认错误。",
        "",
        "## 5. 使用建议",
        "",
        "1. 阶段二固定使用 `initial_train.jsonl`；`validation.jsonl` 只用于验证与选点。",
        "2. 阶段三定型前，只使用 dev 诊断结果提出假设；不要依据 test 结果改数据。",
        "3. 构造阶段三数据后重新运行本审计，并保存数据文件 SHA-256、来源清单与随机种子。",
        "4. 参数名 warning 可能来自非标准工具 schema，需结合原始定义人工确认。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    issues = Issues()
    expected_system = (root / "benchmark" / "system_prompt.txt").read_text(encoding="utf-8").strip()

    training: dict[str, Any] = {}
    for name in ("initial_train", "validation", "extension_pool"):
        training[name] = audit_training_file(
            name,
            root / "train" / f"{name}.jsonl",
            root / "train" / f"{name}_ids.csv",
            expected_system,
            issues,
        )

    benchmark = {
        split: audit_benchmark_split(
            split,
            root / "benchmark" / f"{split}_questions.jsonl",
            root / "benchmark" / f"{split}_answers.jsonl",
            issues,
        )
        for split in ("dev", "test")
    }

    quick_ids: list[str] = []
    with (root / "benchmark" / "quick100_ids.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        quick_ids = [row.get("id", "") for row in csv.DictReader(handle)]
    if len(quick_ids) != 100 or len(set(quick_ids)) != 100:
        issues.add("quick100", "", "", "error", "quick100_size_or_uniqueness", f"rows={len(quick_ids)}, unique={len(set(quick_ids))}")
    missing_quick = sorted(set(quick_ids) - benchmark["dev"]["question_ids"])
    if missing_quick:
        issues.add("quick100", "", "", "error", "quick100_not_in_dev", str(missing_quick[:20]))

    overlaps = {
        "initial_vs_validation_exact_records": len(training["initial_train"]["record_hashes"] & training["validation"]["record_hashes"]),
        "initial_vs_extension_exact_records": len(training["initial_train"]["record_hashes"] & training["extension_pool"]["record_hashes"]),
        "validation_vs_extension_exact_records": len(training["validation"]["record_hashes"] & training["extension_pool"]["record_hashes"]),
        "initial_vs_validation_normalized_requests": len(training["initial_train"]["request_hashes"] & training["validation"]["request_hashes"]),
        "initial_vs_extension_normalized_requests": len(training["initial_train"]["request_hashes"] & training["extension_pool"]["request_hashes"]),
        "validation_vs_extension_normalized_requests": len(training["validation"]["request_hashes"] & training["extension_pool"]["request_hashes"]),
        "train_all_vs_dev_normalized_requests": len((training["initial_train"]["request_hashes"] | training["extension_pool"]["request_hashes"]) & benchmark["dev"]["request_hashes"]),
        "train_all_vs_test_normalized_requests": len((training["initial_train"]["request_hashes"] | training["extension_pool"]["request_hashes"]) & benchmark["test"]["request_hashes"]),
        "dev_vs_test_normalized_requests": len(benchmark["dev"]["request_hashes"] & benchmark["test"]["request_hashes"]),
    }
    severity_counts = Counter(row["severity"] for row in issues.rows)
    code_counts = Counter(row["code"] for row in issues.rows)
    report = {
        "project_root": str(root),
        "training": training,
        "benchmark": benchmark,
        "quick100": {"rows": len(quick_ids), "unique_ids": len(set(quick_ids)), "missing_from_dev": len(missing_quick)},
        "overlaps": overlaps,
        "issues_summary": dict(severity_counts),
        "issue_code_counts": dict(sorted(code_counts.items())),
    }

    with (output_dir / "quality_issues.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, lineterminator="\n", fieldnames=["dataset", "line_1based", "source_id", "severity", "code", "detail"])
        writer.writeheader()
        writer.writerows(issues.rows)
    (output_dir / "data_audit.json").write_text(json.dumps(json_ready(report), ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(json_ready(report), output_dir / "data_audit.md")
    print(json.dumps({"outputs": str(output_dir), "issues": dict(severity_counts), "overlaps": overlaps}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
