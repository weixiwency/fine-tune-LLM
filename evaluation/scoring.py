"""JSON-only matching. Benchmark schema errors raise; model errors get a score."""

import json
import math


def reject_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate object key: {key}")
        result[key] = value
    return result


DECODER = json.JSONDecoder(parse_constant=reject_constant, object_pairs_hook=unique_object)


def strict_loads(text):
    return DECODER.decode(text)


def json_equal(left, right):
    """JSON numbers share a type; booleans never equal numbers. No coercion."""
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    return left == right


def finite_json(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_json(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_json(v) for v in value)
    return True


def parse_output(raw):
    """Read only the first complete array at the start, without repairing text."""
    text = raw.lstrip()
    if not text:
        return None, "empty_output"
    if not text.startswith("["):
        return None, "not_array_prefix"
    try:
        calls, _ = DECODER.raw_decode(text)
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if not finite_json(calls):
        return None, "invalid_json"
    for call in calls:
        if (not isinstance(call, dict) or not isinstance(call.get("name"), str)
                or not isinstance(call.get("arguments"), dict)):
            return None, "invalid_call_schema"
    return calls, None


def tool_index(question):
    result = {}
    for tool in question["tools"]:
        function = tool.get("function", tool)
        name = function["name"]
        if name in result:
            raise ValueError(f"Duplicate tool name: {name}")
        result[name] = function
    return result


def canonical_name(name, aliases):
    # Explicit, question-scoped aliases only. Never strip namespace prefixes.
    return aliases.get(name, name)


def arguments_match(actual, expected, required):
    if set(actual) - set(expected):
        return False
    for key, candidates in expected.items():
        if key not in actual:
            if key in required or not any(json_equal(v, "") for v in candidates):
                return False
        elif not any(json_equal(actual[key], candidate) for candidate in candidates):
            return False
    return required <= actual.keys()


def perfect_match(edges, count):
    """Bipartite augmenting paths handle overlapping candidates and duplicates."""
    owners = {}

    def assign(left, seen):
        for right in edges[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in owners or assign(owners[right], seen):
                owners[right] = left
                return True
        return False

    return len(edges) == count and all(assign(i, set()) for i in range(count))


def score(question, answer, raw):
    calls, error = parse_output(raw)
    result = {"parsed": calls, "correct": False, "error_tags": [], "error_reason": None}
    if error:
        result.update(error_tags=["format", error], error_reason=error)
        return result
    expected = answer["calls"]
    aliases = question.get("name_aliases", {})
    tools = tool_index(question)
    tags = []
    if len(calls) != len(expected):
        tags.append("call_count")
    if bool(calls) != bool(expected):
        tags.append("no_call_decision")
    names, full = [], []
    for actual in calls:
        name = canonical_name(actual["name"], aliases)
        matching_names, matching_calls = [], []
        for j, target in enumerate(expected):
            target_name = canonical_name(target["name"], aliases)
            if name == target_name:
                matching_names.append(j)
                required = set(tools[target_name].get("parameters", {}).get("required", []))
                if arguments_match(actual["arguments"], target["arguments"], required):
                    matching_calls.append(j)
        names.append(matching_names)
        full.append(matching_calls)
    if not tags:
        if not perfect_match(names, len(expected)):
            tags.append("tool_name")
        elif not perfect_match(full, len(expected)):
            tags.append("arguments")
    result.update(correct=not tags, error_tags=tags, error_reason=",".join(tags) or None)
    return result
