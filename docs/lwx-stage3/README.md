# lwx 第三轮与最终评测交接

本交接接续 hyw 数据提交 `82871fa27c3b92e82cd358fa69f2190c6cd55809` 和 lqr 模型标签 `lqr-stage3-v1`，对应 [PR #9](https://github.com/weixiwency/fine-tune-LLM/pull/9)。数值表、迁移矩阵与病例解读见[评测报告](report.md)；项目最新状态见 [PROJECT_STATUS.md](../../PROJECT_STATUS.md)。

## 方法与结果适用范围

- 主实验统一使用 Qwen/Qwen2.5-0.5B，revision `060db6499f32faf8b98477b0a26969ef7d8b9987`；评测源码、课程提示、Base 配置和 `configs/protocol.json` 自 Base 正式 dev 以来保持不变。
- BF16、CUDA 第 0 卡、batch 16、seed 42、贪心解码、最多 512 个新 token、输入上限 8192、左 padding 151643、EOS 151643/151645。输入使用课程两份提示与紧凑 JSON 工具定义，保留请求文本。
- 仅对新生成文本评分，去掉前导空白后必须以 JSON 数组开头，只解析首个完整数组；合法数组后的续写保留原文但不判格式失败。代码围栏、前置解释、空输出、截断或调用结构非法均不修补。格式失败仍计入分母。
- 参数候选逐个按 JSON 类型匹配，布尔值与数字、字符串区分；JSON 数字 1 与 1.0 等价。只在非必填且答案允许空串时认可省略。多调用允许换序，使用一对一匹配保留重复次数。合法 `[]` 仅在答案无需调用时正确。
- 名称默认大小写敏感、完整字符串匹配。转换时，仅当参考短名不含点且唯一对应一个工具的末级名称，才记录逐题别名；歧义或错误前缀不放宽。dev 仅 `simple_363` 使用 `find_closest` → `restaurant_search.find_closest`，依据课程说明第 4 页，并保留 lwx/hyw 的真实回归样例。禁止无条件删除命名空间。
- 五类计数与总体准确率按整题统计；错误标签可重叠，不能相加当作错题数。Quick100 只用于早期调试，不额外加入 dev 分母。
- test 仅包含 Base、stage2 主模型、stage3 主模型。stage2-half 学习率对照及 stage3-ablation 数据对照均只评 dev；主模型选择不根据 test 结果调整。

本次实际评测环境：Python 3.13.11、CUDA 13.0、RTX 4090；torch 2.11.0、transformers 4.57.3、peft 0.18.0、tokenizers 0.22.2、accelerate 1.12.0、safetensors 0.8.0、huggingface-hub 0.36.2。完整运行元数据保留在各 `manifest.json`，最终审计核对 test 与对应 dev 的环境和解码设置。CI 的标准库重评分使用 Python 3.12，不进行模型推理。

## 第三轮消融解释

hyw 在获得第三轮输出前[登记假设与判据](https://github.com/weixiwency/fine-tune-LLM/issues/3#issuecomment-7689779369)：新增请求与全部工具不匹配的负例，应提高 Irrelevance 正确数并减少合法误调用，同时检查其余四类的错误拒答与总分。两个方向条件必须同时成立，才称为本次对照的方向性支持。

两组都从原始 Base 独立训练，保留原始 2000 条，增加同源 400 条；主组将请求重新配对到不匹配工具、监督 `[]`，对照组保留原正例配对。相同 seed 42、样本顺序、LoRA r=8、学习率 0.0002、1 epoch / 300 steps。checkpoint 只按验证 token NLL 选择，两组均为 step 300。

两组提示部分（prompt）token 总数均为 862721；监督 token 为主组 83810、对照组 93833，其中新增部分分别为 800 与 10823。含目标输出的完整训练序列总数分别为 946531 与 956554。因此这是“重新配对请求与工具并换成短负例监督”的组合对照，不能据此声称排除了监督长度、梯度预算或正例被替换的影响。验证集没有空调用样例，其 loss 无法直接验证拒答能力。仅有一个训练随机种子，不能据单次差值声称统计显著或多种子稳定。

## 材料入口

| 材料 | 路径 |
|---|---|
| 主模型 / 消融 dev 完整输入输出 | `results/stage3/dev/`、`results/stage3-ablation/dev/` |
| 四版 dev 独立复核、三状态迁移、全部 ID 与病例 | `reports/lwx-stage3-v1/analysis/` |
| 原始训练材料校验、逐字节重建与真实适配器加载 | `reports/lwx-stage3-v1/*verification.log`、`data-rebuild.log`、`adapter-acceptance.json` |
| 最终三模型冻结方案与唯一启动锁 | `configs/final-v1/plan.json`、`frozen.json`、`frozen.json.started` |
| 用户暂停后的审计恢复证据与排他恢复锁 | `reports/lwx-stage3-v1/interruption/`、`configs/final-v1/frozen.json.resume-started` |
| 最终 test 转换、完整输入输出与汇总 | `results/final-v1/` |
| test 预检与逐条独立验收 | `reports/lwx-stage3-v1/test-preflight.json`、`final-audit/` |
| 本轮 Git 文件字节数及 SHA256 | `reports/lwx-stage3-v1/materials.json` |
| 原始 Base 交接包（字节未改） | `private/handoff/lwx-base-dev-20261209.tar.gz` |
| Base 与全部适配器准备方法 | [原材料说明](../materials.md)、[lqr 第三轮交接](../lqr-stage3.md) |

上述文件通过本仓库 Git 交付，大权重通过本仓库 Releases 下载并校验。历史交接文档中“未交付”“线下传递”等语句只描述当时状态；请以本页和项目状态入口为准。

## 接收方复核（不再次推理）

从仓库根目录执行，分析输出目录必须尚不存在。以下复核只需 Python 标准库，不需要 GPU 或权重。

Windows 首次接收建议用 `git clone --config core.autocrlf=false https://github.com/weixiwency/fine-tune-LLM.git` 创建新目录，保留原始换行字节。已有工作目录可另建干净检出进行复核。

```bash
git fetch origin
git checkout lwx/issue-1-stage3-evaluation
python -m unittest discover -s tests -v
python scripts/prepare_materials.py --verify-only
python scripts/stage3_analysis.py --output /tmp/lwx-stage3-analysis
python scripts/final_test_audit.py audit --frozen configs/final-v1/frozen.json \
  --output /tmp/lwx-final-audit
python scripts/verify_stage3_delivery.py --analysis /tmp/lwx-stage3-analysis \
  --final-audit /tmp/lwx-final-audit
```

需要额外核验每条输入分词与新 token 解码时，使用已记录的 transformers 环境，对两条分析命令分别增加 `--tokenizer artifacts/base/model`。标准库复核重算所有判分、输入文本、生成边界和汇总；tokenizer 复核还核对 token 与文本逐项对应。

历史正式执行命令是 `python -m evaluation freeze configs/final-v1/plan.json --output configs/final-v1/frozen.json`，继而 `python -m evaluation final-test configs/final-v1/frozen.json --output results/final-v1`。冻结文件及 `.started` 锁已交付后，不删除锁重跑。最终测试结果只用于报告，不回调模型、提示或评分规则。

本次运行包含一次有审计的中断恢复：用户要求暂停后原进程被挂起，后来要求继续时原进程已不存在，原因不明。已保存的 Base 750 条和 stage2 384 条经完整重评分与 token 核验，与暂停时哈希一致；384 恰为 batch 16 的边界。恢复提交 `b5a3ce3` 及 [事前说明](https://github.com/weixiwency/fine-tune-LLM/issues/1#issuecomment-7692103356)公布后，`scripts/resume_frozen_test.py resume` 严格核对原环境，仅追加 stage2 剩余 366 条，再运行尚未开始的 stage3 750 条。复用原 `HFGenerator` 的无采样 greedy 独立批次，不修改评分源码或原冻结方案，原记录前缀及原锁均保留。恢复入口有独立排他锁，不能再次执行；接收方只运行上面的审计命令。stage2 manifest 的 `elapsed_seconds` 仅覆盖恢复段，不能作为完整推理用时。

## 接下来交给谁

- **hyw / @Misttyi**：用自己的 `scripts/hyw_dev.py --stage3` 独立重建预注册对照；复核两轮迁移、剩余误调用、格式失败及错误拒答案例；将 dev 与 test 分开写入误差分析和最终报告，并说明监督长度及单种子限制。主模型 dev 已在[首次交接评论](https://github.com/weixiwency/fine-tune-LLM/issues/3#issuecomment-7691037345)提前交付。
- **lqr / @Roxxxannee**：核对本轮所用 Base revision、两个适配器哈希及验证集选点证据，将训练配置、学习率对照、数据对照的监督量和资源统计纳入最终报告。最终 test 的三版模型已固定，不再依据成绩重新训练或换点。
- **lwx**：交付统一评测代码、全部记录、可重建汇总、迁移表、测试与复现证据；处理两位对材料一致性或评分实现提出的复核问题。

PR 按 #4 → #5 → #6 → #7 → #8 → #9 依赖顺序审阅和整合，当前没有代替合作者合并其 PR。
