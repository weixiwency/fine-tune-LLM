"""Verify delivered Git materials and independently rebuilt stage3/final evidence."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import read_json, sha256
from scripts.stage2_analysis import require


def verify_materials():
    counts = {}
    manifests = (
        "artifacts/materials.json", "reports/lwx-stage2-v1/materials.json",
        "reports/hyw/stage2-v1/materials.json", "reports/lqr/stage3-logs/materials.json",
        "reports/lwx-stage3-v1/materials.json",
    )
    for manifest in manifests:
        rows = read_json(manifest)["files"]
        seen = set()
        for row in rows:
            path = Path(row["path"])
            require(not path.is_absolute() and ".." not in path.parts, f"Non-repository path: {path}")
            require(str(path) not in seen, f"Duplicate material: {path}")
            seen.add(str(path))
            require(path.is_file(), f"Missing material: {path}")
            require(path.stat().st_size == row["bytes"], f"Changed material size: {path}")
            require(sha256(path) == row["sha256"], f"Changed material hash: {path}")
        counts[manifest] = len(rows)
    return counts


def compare_rebuilt(rebuilt, published):
    require({p.name for p in rebuilt.iterdir()} == {p.name for p in published.iterdir()},
            f"Different rebuilt file set: {rebuilt}")
    for path in rebuilt.iterdir():
        if path.name != "audit.json":
            require(path.read_bytes() == (published / path.name).read_bytes(), f"Rebuilt output differs: {path}")
    a, b = read_json(rebuilt / "audit.json"), read_json(published / "audit.json")
    # CPU-only reproduction skips token decoding; every other audit field must agree.
    left, right = (a["models"], b["models"]) if "models" in a else (a, b)
    require(left.keys() == right.keys(), "Different audited models")
    for key in left:
        count = left[key]["tokenizer_checks"]
        require(count in (0, left[key]["rescored"]), "Partial tokenizer audit")
        require(right[key]["tokenizer_checks"] == right[key]["rescored"], "Published tokenizer audit incomplete")
        left[key]["tokenizer_checks"] = right[key]["tokenizer_checks"]
    require(a == b, f"Rebuilt audit differs: {rebuilt}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--final-audit", type=Path, required=True)
    args = parser.parse_args()
    counts = verify_materials()
    compare_rebuilt(args.analysis, Path("reports/lwx-stage3-v1/analysis"))
    compare_rebuilt(args.final_audit, Path("reports/lwx-stage3-v1/final-audit"))
    from scripts.render_stage3_tables import render
    require(Path("reports/lwx-stage3-v1/tables.md").read_text(encoding="utf-8") == render(),
            "Report tables differ from audited summaries")
    for manifest, count in counts.items():
        print(f"{manifest}: {count} file sizes and SHA256 values verified")
    print("All stage3 dev and final-test evidence reconstructed; no inference repeated")


if __name__ == "__main__":
    main()
