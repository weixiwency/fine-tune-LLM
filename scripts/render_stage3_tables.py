"""Render final report tables directly from the audited summaries and transitions."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import read_json
from scripts.stage2_analysis import CATEGORIES, STATES


def accuracy_cell(group):
    return f'{group["correct"]}/{group["total"]}（{100 * group["accuracy"]:.2f}%）'


def render():
    lines = ["# 可重建结果表", "", "由 `scripts/render_stage3_tables.py` 从已验收记录的汇总生成；格式失败包含在分母中。", ""]
    for split, names in (("dev", ("base-v1", "stage2", "stage3", "stage2-half", "stage3-ablation")),
                         ("test", ("base", "stage2", "stage3"))):
        lines += [f"## {split}", "", "| 模型 | " + " | ".join((*CATEGORIES, "总计")) + " |",
                  "|---|" + "---:|" * 6]
        for name in names:
            folder = Path("results/final-v1") if split == "test" else Path("results")
            summary = read_json(folder / name / split / "summary.json")
            cells = [accuracy_cell(summary["categories"][c]) for c in CATEGORIES] + [accuracy_cell(summary["total"])]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += [""]
    root = Path("reports/lwx-stage3-v1/analysis")
    for name in ("base-to-stage2", "stage2-to-stage3", "ablation-to-stage3"):
        comparison = read_json(root / f"{name}.json")["total"]
        lines += [f"## {name}：dev 三状态迁移", "", "行表示前版，列表示后版；500 个相同题目 ID。", "",
                  "| 前版 → 后版 | 格式错误 | 合法但调用错误 | 整题正确 |", "|---|---:|---:|---:|"]
        for state, label in zip(STATES, ("格式错误", "合法但调用错误", "整题正确")):
            lines.append(f"| {label} | " + " | ".join(str(comparison["matrix"][state][s]) for s in STATES) + " |")
        values = comparison["outcomes"]
        lines += ["", f'改对 {values["improved"]}；退步 {values["regressed"]}；持续正确 {values["still_correct"]}；持续错误 {values["still_wrong"]}。', ""]
    decision = read_json(root / "decision-metrics.json")
    lines += ["## dev 调用决策", "", "合法误调用仅统计 Irrelevance 的非空数组；合法误拒仅统计其他四类的空数组。格式错误单列。", "",
              "| 模型 | Irrelevance 正确 /100 | 合法误调用 /100 | Irrelevance 格式错误 /100 | 其他四类正确 /400 | 合法误拒 /400 | 其他四类格式错误 /400 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, metrics in decision["metrics"].items():
        target, other = metrics["irrelevance"], metrics["other_four"]
        numbers = (target["correct"], target["false_calls"], target["invalid"], other["correct"], other["false_refusals"], other["invalid"])
        lines.append(f"| {name} | " + " | ".join(map(str, numbers)) + " |")
    lines += ["", "## 第三轮训练记录", "", "| 模型 | steps | 选点 | 验证 NLL | 监督 token | 训练秒数 | 峰值 allocated MiB |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("stage3", "stage3-ablation"):
        row = read_json(f"reports/lqr/{name}/summary.json")
        lines.append(f'| {name} | {row["steps"]} | {row["best_step"]} | {row["best_validation_loss"]:.6f} | {row["supervised_tokens_seen"]} | {row["elapsed_s"]:.3f} | {row["peak_cuda_allocated_mib"]:.3f} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(render())


if __name__ == "__main__":
    main()
