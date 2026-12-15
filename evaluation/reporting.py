"""Reconstruct all totals from per-question decisions, including format failures."""

from collections import Counter

from .data import index_rows


def summarize(records):
    index_rows(records)
    categories, errors = {}, Counter()
    for row in records:
        if type(row["correct"]) is not bool:
            raise ValueError("correct must be a JSON boolean")
        group = categories.setdefault(row["category"], {"correct": 0, "total": 0})
        group["total"] += 1
        group["correct"] += int(row["correct"])
        errors.update(set(row["error_tags"]))
    total = {"correct": sum(x["correct"] for x in categories.values()),
             "total": len(records)}
    for group in [*categories.values(), total]:
        group["accuracy"] = group["correct"] / group["total"] if group["total"] else None
    return {"categories": dict(sorted(categories.items())), "total": total,
            "error_tags": dict(sorted(errors.items())), "error_tag_policy": "multi-label; counts may overlap"}


def comparison(before, after):
    left, right = index_rows(before), index_rows(after)
    if left.keys() != right.keys():
        raise ValueError("Comparisons require identical question IDs")
    rows = []
    for key in sorted(left):
        a, b = left[key], right[key]
        if a["category"] != b["category"]:
            raise ValueError(f"Category changed for {key}")
        state = ("still_correct" if a["correct"] else "improved") if b["correct"] else ("regressed" if a["correct"] else "still_wrong")
        rows.append({"id": key, "category": a["category"], "transition": state,
                     "before_errors": a["error_tags"], "after_errors": b["error_tags"]})
    return {"counts": dict(Counter(row["transition"] for row in rows)), "rows": rows}
