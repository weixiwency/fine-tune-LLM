# hyw 当前交接：Base 误差分析与训练数据审计

对应 Issue #3。当前提交只覆盖已经具备证据的部分：接收并独立验证 lwx 的 Base 评测、分析 500 条逐题记录、审计训练侧数据、固定后续对接接口。阶段三最终假设和训练数据必须等待首次 SFT 的 dev 结果，不在本次提前定型。

## 已完成

- 验证 39 个仓库材料文件、原交接包、500 条 Base records 和规范化 dev 的 SHA256。
- `python -m evaluation verify results/base-v1/dev` 通过。
- 独立完成真实 `simple_363` 正反例复核，判例见 `private/simple_363_hyw_cases.json`。
- 检查 500/500 生成起点、attention mask、raw/completion 边界，未发现推理截取错误。
- 建立 Base 三状态基线与 379 条格式错误明细。
- 审计 initial_train、validation、extension_pool 的结构、重复和覆盖情况。

## Base 三状态基线

| 类别 | 格式错误 | 格式合法但调用错误 | 整题正确 |
| --- | ---: | ---: | ---: |
| Simple | 147 | 3 | 10 |
| Multiple | 54 | 24 | 2 |
| Parallel | 45 | 18 | 17 |
| Parallel Multiple | 38 | 37 | 5 |
| Irrelevance | 95 | 5 | 0 |
| **合计** | **379** | **87** | **34** |

370 个 `not_array_prefix` 中，180 个是干净单对象，167 个是单对象后继续生成，18 个以自然语言开头，3 个对象损坏，2 个是其他对象。诊断性修复去重后可得到 171/500，但正式成绩仍是 34/500；诊断值只用来区分格式服从与语义能力，不能替换课程评分。

详细结论见：

- `reports/hyw/base-v1/analysis.md`
- `reports/hyw/base-v1/metrics.json`
- `reports/hyw/base-v1/format-errors.csv`
- `reports/hyw/base-v1/representative-cases.md`
- `reports/hyw/base-v1/handoff-verification.json`
- `reports/hyw/manifest.json`（本次交付文件的大小与 SHA256）

重建诊断：

```bash
python scripts/hyw_format_diagnostics.py \
  --records results/base-v1/dev/records.jsonl \
  --output reports/hyw/base-v1/rebuilt-metrics.json \
  --details reports/hyw/base-v1/rebuilt-format-errors.csv \
  --expected-sha256 e23286aeb5a1e5f30f9a7c6082a9ee67c64fd15c785748b9b8571d326f3f5334
```

## 给 lwx

1. `private/simple_363_hyw_cases.json` 可作为 hyw 独立复核证据加入最终 freeze 清单。
2. 首次 SFT 与阶段三模型继续使用完全相同的 dev、prompt、解码和评分器。
3. 每轮提交完整 `records.jsonl`、manifest、summary 和文件 SHA256。
4. 收到首次 SFT 后，需要按同一 500 个 ID 交付三状态迁移：格式错误、格式合法但调用错误、整题正确。

## 给 lqr

1. 阶段二仍固定使用 2,000 条 `initial_train.jsonl`，不要因 Base 结果提前修改数据。
2. `validation.jsonl` 的 200 条只用于验证损失和选检查点，不并入训练。
3. 训练侧三个文件均没有 assistant 标签为 `[]` 的无调用样本，而 dev 有 100 道 Irrelevance；这是阶段三候选缺口，不是当前阶段二改数依据。
4. 初始训练集有 2 条完整重复、10 条候选工具名重复；扩展池有 354 条完整重复、250 条候选工具名重复。明细见 `reports/hyw/data-audit/quality-issues.csv`。
5. 交付首次 SFT 时请提供：适配器或可下载资产、SHA256、Base revision、加载命令、实际训练配置、随机种子、训练/验证损失、训练时长和显存。

## 等待首次 SFT 后的工作

1. 对齐 Base 与首次 SFT 的 500 条记录。
2. 统计格式修复、真正答对、仍错和退化。
3. 验证 Irrelevance 是否仍是主要残留错误。
4. 只选择一个有证据、可证伪的数据假设。
5. 构造阶段三主数据和可选消融数据，再交给 lqr 从同一 Base 重训。

原始 test 虽已按项目要求归档，但当前不读取模型结果、不据此选数或调参。
