# Project2 数据审计报告

> 本报告由 `scripts/validate_and_audit.py` 生成。测试集只检查结构、ID 和精确文本泄漏，不利用答案调参。

## 1. 数据规模

| 数据集 | 记录数 | 唯一完整样本 | 唯一请求 | 空调用 | 多调用 | 多种工具调用 |
|---|---:|---:|---:|---:|---:|---:|
| initial_train | 2,000 | 1,998 | 1,996 | 0 | 1,034 | 679 |
| validation | 200 | 200 | 200 | 0 | 101 | 67 |
| extension_pool | 57,758 | 57,404 | 56,037 | 0 | 30,403 | 19,702 |

### 值得人工关注的训练数据现象

- initial_train：完整重复 2 条；重复候选工具名和极端调用数见问题清单。
- extension_pool：完整重复 354 条；归一化请求重复 1,721 条。
- 三个训练侧文件的空调用标签均为 0；dev 中有 100 道 Irrelevance 题，这是需结合模型结果验证的候选覆盖缺口。
- initial_train 最大调用数：52；extension_pool 最大调用数：30。
- 上述均先标记为 warning，是否删除必须结合阶段二错误和人工复核决定。

## 2. 评测集结构

| 划分 | 题目数 | 答案数 | 类别分布 |
|---|---:|---:|---|
| dev | 500 | 500 | irrelevance=100, multiple=80, parallel=80, parallel_multiple=80, simple=160 |
| test | 750 | 750 | irrelevance=150, multiple=120, parallel=120, parallel_multiple=120, simple=240 |

## 3. 重复与泄漏检查

| 检查项 | 精确匹配数 |
|---|---:|
| initial_vs_validation_exact_records | 0 |
| initial_vs_extension_exact_records | 16 |
| validation_vs_extension_exact_records | 0 |
| initial_vs_validation_normalized_requests | 0 |
| initial_vs_extension_normalized_requests | 89 |
| validation_vs_extension_normalized_requests | 0 |
| train_all_vs_dev_normalized_requests | 0 |
| train_all_vs_test_normalized_requests | 0 |
| dev_vs_test_normalized_requests | 1 |

## 4. 质量问题汇总

- error：0
- warning：655
- info：0

逐条问题见 `quality_issues.csv`。warning 需要人工复核，不等同于确认错误。

## 5. 使用建议

1. 阶段二固定使用 `initial_train.jsonl`；`validation.jsonl` 只用于验证与选点。
2. 阶段三定型前，只使用 dev 诊断结果提出假设；不要依据 test 结果改数据。
3. 构造阶段三数据后重新运行本审计，并保存数据文件 SHA-256、来源清单与随机种子。
4. 参数名 warning 可能来自非标准工具 schema，需结合原始定义人工确认。
