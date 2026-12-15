"""Join lwx's verified dev runs to the learning-rate experiment."""

import argparse
from pathlib import Path

from evaluation.data import read_json, read_jsonl
from evaluation.runner import verify_run


def row(name, path, reference):
    manifest = verify_run(path)
    out = Path("reports/lqr") / name
    cfg = read_json(out / "config.json")
    summary = read_json(out / "summary.json")
    if any(manifest[k] != reference[k] for k in ("protocol", "questions_sha256", "answers_sha256",
                                                "split", "expected_count")):
        raise ValueError("Incompatible input, split, or protocol")
    expected = read_json(out / "sha256.json")[f"models/{name}/adapter_model.safetensors"]
    model = manifest["model"]
    if (model["stage"] != "stage2" or model["base"] != reference["model"]["base"]
            or model["adapter"]["files"]["adapter_model.safetensors"] != expected):
        raise ValueError(f"Wrong adapter or Base for {name}")
    records = read_jsonl(path / "records.jsonl")
    ids = {r["id"]: r["category"] for r in read_jsonl("results/base-v1/dev/records.jsonl")}
    if len(ids) != 500 or {r["id"]: r["category"] for r in records} != ids:
        raise ValueError("Expected the same 500 dev IDs and categories")
    scores = read_json(path / "summary.json")
    cells = [name, str(cfg["training"]["learning_rate"]), f'{summary["elapsed_s"]:.2f}',
             f'{summary["peak_cuda_allocated_mib"]/1024:.2f}']
    for key in ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance", "total"):
        metric = scores["total"] if key == "total" else scores["categories"][key]
        cells.append(f'{metric["correct"]}/{metric["total"]} ({metric["accuracy"]:.2%})')
    return "| " + " | ".join(cells) + " |", scores["total"]["accuracy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_dev", type=Path)
    parser.add_argument("half_dev", type=Path)
    args = parser.parse_args()
    ref = verify_run("results/base-v1/dev")
    normal, a = row("stage2", args.main_dev, ref)
    half, b = row("stage2-half", args.half_dev, ref)
    print("| 模型 | 学习率 | 秒 | 峰值 GiB | Simple | Multiple | Parallel | Parallel Multiple | Irrelevance | 总计 |")
    print("|---" * 10 + "|")
    print(normal)
    print(half)
    print(f"\n学习率减半后，dev 整题准确率变化为 {(b-a)*100:+.2f} 个百分点。仅比较种子 42。")


if __name__ == "__main__":
    main()
