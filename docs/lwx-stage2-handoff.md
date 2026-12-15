# lwx 第二轮：首次微调评测与学习率对照交接

本轮接收 lqr 的固定标签 `lqr-stage2-v1`（`7b805d0`），并合入 hyw 的独立 Base 复核与数据审计（`496ba45`）。交付分支为 `lwx/issue-1-stage2-evaluation`。上游 PR #4、#5 尚未合并时，请检出本交付分支；本轮没有把任一 PR 直接合入 main。

## 接收和运行范围

- 主模型：`configs/stage2.json`，训练学习率 0.0002；对照：`configs/stage2-half.json`，学习率 0.0001。两版均为 lqr 交付的第 250 步检查点，没有根据 dev 改选模型。
- 两版适配器从本仓库 Release 下载，核对全部训练交付文件、权重 SHA256、样本顺序与仅学习率不同的控制条件。详见 [lqr 材料验收](../reports/lwx-stage2-v1/lqr-materials-verification.log)。
- 实际用于推理的本地 Base 权重与 7 个 tokenizer/配置/许可文件均核对到公开材料清单，见 [缓存文件校验](../reports/lwx-stage2-v1/base-cache-verification.json)。
- 独立加载两版真实适配器，在同一合成输入上比较启用/禁用时的 logits，确认均有效。该检查使用空闲的 `cuda:1`，不产生评测成绩；正式两版 dev 顺序运行于 `cuda:0`。详见 [加载验收](../reports/lwx-stage2-v1/adapter-acceptance.json)。
- 正式评测沿用 Base 的评分源码、Base revision、实际提示与协议、全部 500 个 dev ID、BF16、batch 16、最大 512 新 token 和双 EOS。推理依赖版本与 GPU 型号也对齐。原始评测源码未修改。
- 两份逐题文件均保留输入、token、原文、解析与判定。逐条重算评分，重新编码输入和解码输出，核对 padding、生成边界、EOS 与长度；重建汇总后按 ID 形成三状态迁移。
- hyw 的 `private/simple_363_hyw_cases.json` 已通过独立回归，并纳入 CI。最终冻结时可引用该文件及其提交版本。

## 交付入口

| 交付 | 位置 |
| --- | --- |
| 主模型完整 500 题记录、manifest、汇总 | [results/stage2/dev](../results/stage2/dev/) |
| 减半学习率完整 500 题记录、manifest、汇总 | [results/stage2-half/dev](../results/stage2-half/dev/) |
| Base → 主模型逐题迁移、全部题号与代表案例 | [analysis/base-to-stage2.csv](../reports/lwx-stage2-v1/analysis/base-to-stage2.csv)、[统计](../reports/lwx-stage2-v1/analysis/base-to-stage2.json)、[题号](../reports/lwx-stage2-v1/analysis/base-to-stage2-ids.json)、[案例](../reports/lwx-stage2-v1/analysis/base-to-stage2-cases.json) |
| 两个学习率之间的逐题差异（仅对照） | [analysis/stage2-to-half.csv](../reports/lwx-stage2-v1/analysis/stage2-to-half.csv) |
| 五类成绩与训练资源对照 | [learning-rate-comparison.md](../reports/lwx-stage2-v1/learning-rate-comparison.md) |
| 结果解释、三状态表和后续任务 | [report.md](../reports/lwx-stage2-v1/report.md) |
| 1500 条记录的复核结果 | [analysis/audit.json](../reports/lwx-stage2-v1/analysis/audit.json) |
| 文件 SHA256 清单 | [materials.json](../reports/lwx-stage2-v1/materials.json) |

三状态互斥；错误标签有层级且可能重叠，`call_count` 与 `no_call_decision` 不能相加当成不同题数。合法数组后的续写仍完整保留，严格沿用首个数组评分规则，不修补原文。代表案例按“类别 × 状态迁移”和残留错误标签选择字典序首个 ID，未出现的迁移显式记 0；全量题号表可用于独立复核。

## 重建和复现

在仓库根目录执行，Python 与推理依赖沿用 [evaluation.md](evaluation.md)。已有结果目录不可覆盖。

```bash
python3 scripts/prepare_materials.py --verify-only
python3 -m evaluation verify results/stage2/dev
python3 -m evaluation verify results/stage2-half/dev
python3 scripts/stage2_analysis.py --output private/stage2-analysis-rebuilt
python3 -m training.compare results/stage2/dev results/stage2-half/dev
```

仅重建分析无需 GPU 或模型权重。需要验收适配器文件时，先运行 `python3 scripts/prepare_lqr.py` 下载，再用 `--verify-only` 复核。完整 token 复核另外需要 Transformers，但仍无需 GPU 或权重：

```bash
python scripts/stage2_analysis.py --tokenizer artifacts/base/model \
  --output private/stage2-analysis-token-rebuilt
```

需要重新推理时，先按 [lqr-training.md](lqr-training.md) 准备固定 Base 与适配器，使用新的输出目录：

```bash
export HF_HOME="$PWD/private/hf-cache"
export HF_HUB_OFFLINE=1
for run in stage2 stage2-half; do
  python -m evaluation run --split dev --model configs/$run.json \
    --protocol configs/protocol.json \
    --questions private/course-dev/dev.questions.jsonl \
    --answers private/course-dev/dev.answers.jsonl \
    --output results/$run-reproduction/dev || exit 1
done
python scripts/accept_stage2_adapters.py --device cuda:0 \
  --output private/stage2-adapter-recheck.json
```

## 下一位接手

**hyw**：以 Base → stage2 主模型的逐题变化为依据，复核代表性改善、退化和残留错例；结合其训练数据审计，选一项可证伪的数据假设，预先固定主数据与消融版的比较口径，再给 lqr 两份可重建数据、来源清单、样本数、长度/token 统计及 SHA256。学习率对照单列，不混入主实验改数证据。

**lqr**：接收两份 dev 目录，使用已提供的对照表补齐学习率实验报告。第三轮继续固定原主训练配置，从同一 Base 独立训练 hyw 的主数据版与消融版；先交主模型，再交消融模型。不能因半学习率的 dev 表现改变第三轮主实验设置。

两版所有格式通过记录都在首个合法数组后有非空后缀，见 audit.json 的续写计数。请在训练报告中保留这一停止行为局限；当前正式成绩继续按已约定的首数组规则计算。

**lwx**：收到第三轮主模型与消融模型后统一评 dev，交付第二次主实验三状态迁移及数据消融表。三版主模型、协议和复核证据齐备后再冻结并统一执行 test；本轮没有启动最终测试，也没有把学习率对照当作第三轮主模型。
