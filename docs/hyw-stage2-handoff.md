# hyw → lqr、lwx｜阶段三训练数据 v1

请检出 `hyw/issue-3-stage3-data`，基于 [PR #6](https://github.com/weixiwency/fine-tune-LLM/pull/6) 的 `8af332d`。原始 2,000 条全部保留。主版增加 400 条无适用工具的负例，消融版增加同源 400 条正例，优先训练主版。两版已分别通过 training.data.load_inputs 和全量编码。尚未训练或评测阶段三。

[假设登记](https://github.com/weixiwency/fine-tune-LLM/issues/3#issuecomment-7689779369) · [错例、差异与预定指标](../reports/hyw/stage2-v1/report.md) · [目标题号](../reports/hyw/stage2-v1/dev.json) · [token 与来源哈希](../reports/hyw/stage2-v1/statistics.json) · [交付文件清单](../reports/hyw/stage2-v1/materials.json)

| 优先级 | 数据 | 来源 | 训练交接配置 |
|---|---|---|---|
| 1 | [主版 2,400 行](../data/hyw-v1/main.jsonl) | [逐行清单](../data/hyw-v1/main.sources.jsonl) | [hyw-main.json](../configs/hyw-main.json) |
| 2 | [消融版 2,400 行](../data/hyw-v1/ablation.jsonl) | [逐行清单](../data/hyw-v1/ablation.sources.jsonl) | [hyw-ablation.json](../configs/hyw-ablation.json) |

清单每行对应同序号训练行。source、line_1based、source_id 指向课程 train 目录中的原工具记录，压缩池按解压后 1 起算。新增行的 request_line_1based 与 request_source_id 给出请求来源，pair 标识互换对。operation 和 reason 解释操作，sequence 和 supervised 含 EOS。两份配置分别固定数据与来源清单的完整 SHA256。

## 先验收，再训练

在仓库根目录执行。快速检查和诊断重算只需 Python 标准库。完整重建另需 tokenizers==0.22.2，已包含在 requirements-train.txt，使用本地 tokenizer.json，无需权重。构建实测 Python 3.14.4，训练仍使用 lqr 的 Python 3.12 环境。

```bash
git fetch origin hyw/issue-3-stage3-data
git switch hyw/issue-3-stage3-data
python scripts/hyw_stage3.py --quick
python scripts/hyw_stage3.py
python -m unittest discover -s tests -p test_hyw_stage3.py -v
```

第二条 Python 命令从原始训练包在内存中重建两版，逐字节比对已交付数据、来源、配置和统计。若在仅含源文件的副本中恢复缺失产物，运行 `python scripts/hyw_stage3.py --write`。已有文件不同会报错，不覆盖。若需复算第一轮到第二轮证据，使用 `python scripts/hyw_dev.py --output private/hyw-dev-recheck.json`，输出文件须不存在。

lqr 按[训练环境与 Base 准备步骤](lqr-training.md)配置权重，在同一份配置下从原始 Base 分别运行。无需下载 stage2 适配器来续训。

```bash
python -m training stage3 --handoff configs/hyw-main.json
python -m training stage3-ablation --handoff configs/hyw-ablation.json
```

固定种子 42、学习率 0.0002、LoRA r=8、有效 batch 8、1 epoch。两版预计各 300 步，于 125、250、300 步用原 validation 选点。先将主版适配器和配置交 lwx。两版均保留 reports/lqr 下的 data、config、history、summary、reload、权重校验及日志。检查两版样本顺序、实际 token 量和选点差异。

## lwx 交回两份 dev 后

沿用原提示、协议、评分和 500 个 ID，使用默认运行名及 results/stage3/dev、results/stage3-ablation/dev。两版真实训练材料和 dev 均到齐后再执行下列命令。分析脚本校验训练数据、配置、适配器权重、逐题评分与同题输入，输出分组、差值、两组迁移及题号。若实际运行名变化需先同步目录。

```bash
python scripts/hyw_dev.py --stage3 --output reports/hyw/stage3-v1/comparison.json
```

仅三版主模型冻结后由 lwx 统一跑 test。消融和减半学习率只比较 dev。
