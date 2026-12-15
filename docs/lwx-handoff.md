# lwx 第一轮交接记录

本页保留 2026-12-09/10 的第一轮交接记录。当时两轮适配器尚未交付。2026-12-14 已接收首次 LoRA 与学习率对照并完成第二轮 dev，当前进度、结果与下一步请见 [第二轮交接](lwx-stage2-handoff.md)。第三轮模型与统一 test 仍待后续完成。

Base dev 已完成：**34/500（6.80%）**；Quick100 调试为 6/100。36 项自动测试通过，500 条正式记录重算与 token 边界核验通过，重建汇总逐字节一致。

## 给 hyw

- 评分代码：`evaluation/scoring.py`；人工判例：`tests/test_scoring.py`。
- 真实 `simple_363` 回归入口：`tests/test_course_regression.py`；仓库内 lwx 判例在 `private/simple_363_cases.json`。hyw 后续独立复核见 `private/simple_363_hyw_cases.json`，现已纳入第二轮回归与 CI。
- Base 完整 dev：`results/base-v1/dev/records.jsonl`。每行含实际输入、完整输出、仅新 token 的解析文本、答案、判定及错误标签。
- 原交接包已补入仓库：[lwx-base-dev-20261209.tar.gz](../private/handoff/lwx-base-dev-20261209.tar.gz)，包含完整 dev 记录、manifest、汇总、真实回归判例与验证日志；原 SHA256 保持不变，见 `reports/base-v1/private-handoff.json`。解包内容也已按原路径提交，拉取正确分支即可直接使用。
- 公共统计与校验：`reports/base-v1/`。正式成绩以 `dev-summary.json` 为准，Quick100 不另加分。
- 使用 `python -m evaluation verify results/base-v1/dev` 验证文件与汇总；按文档的 `summarize` 命令可重建五类计数。39 个资料文件的完整目录与校验见 `artifacts/materials.json`。

## 给 lqr

- 官方 Base/tokenizer revision：`060db6499f32faf8b98477b0a26969ef7d8b9987`；模型清单为 `configs/base.json`。
- 使用 `configs/protocol.json` 的 ChatML 包装。`evaluation.inference.build_prompt` 可直接生成推理文本；已逐条核对 500 题与官方 tokenizer 的对话模板一致。
- 课程提示文件末尾的 CR/LF 作为文件终止符去除，与训练 messages 一致；请求文本本身保留。生成起点为 `<|im_start|>assistant\n` 之后，不预填数组符号。
- batch 16、BF16、贪心、512 新 token 上限、seed 42、EOS 151643/151645、左 padding 151643。主实验三阶段共用此协议。
- 交付每轮适配器路径、文件 SHA256、Base revision、加载命令及训练设置。清单示例见 `configs/stage2.example.json` 和 `configs/stage3.example.json`。适配器里的 `base_model_name_or_path` 应与清单的 Base 名称一致。
- 本机已用同一入口验证随机小型 Qwen2 和非零 LoRA 在 CPU/CUDA 上加载与生成，并确认 LoRA 改变 logits；实际两轮适配器仍需独立重载验收。

## 接下来

收到每版模型后，用完全相同 dev、协议及评分器运行并交给 hyw；第二轮改数与重训由 hyw/lqr 按任务顺序完成。三版模型、规则与复核证据齐备后才执行 `freeze` / `final-test`。test 已按用户要求随资料归档，尚未进行模型评测；格式转换仍留到最终入口。

本次交付仅覆盖第一轮。按 README 与任务单新增安排，后续还需在模型交付后补齐三状态（格式错误 / 格式合法但调用错误 / 整题正确）迁移表、学习率对照和数据消融的 dev 汇总；这些不在本次完成声明内，最终 test 仍只评三版主模型。

评测方法和报告章节分别见 [evaluation.md](evaluation.md)、[evaluation-report.md](evaluation-report.md)。

## 资料接收

按 2026-12-10 新要求，所有项目资料经 Git 与本仓库 Releases 交付，取消线下传包步骤。具体下载、解压、校验及 Base 权重准备命令见 [materials.md](materials.md)。
