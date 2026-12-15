# lwx：统一推理与评分

对应 [Issue #1](https://github.com/weixiwency/fine-tune-LLM/issues/1)。入口为 `python -m evaluation`，所有命令从仓库根目录执行。仅推理需要第三方依赖，评分、汇总和默认测试使用 Python 标准库。

## 当前状态

已实现严格评分、课程格式转换、Base/PEFT 统一推理、逐题记录、汇总重建、阶段对照、冻结与最终测试入口。课程包已接入；真实 `simple_363` 的 lwx/hyw 判例回归和随机小模型 Base/LoRA 加载测试已通过，首次微调模型及学习率对照已完成验收与 dev 评测。正式成绩见报告章节，人工样例和随机小模型结果不作为课程成绩。

已固定 Base revision 为 `060db6499f32faf8b98477b0a26969ef7d8b9987`。2026-12-14 已验收 lqr 的首次微调及减半学习率适配器，确认使用相同 tokenizer、输入包装与 EOS；hyw 的独立评分判例也已纳入回归。完整结果与当前交接见 [第二轮说明](lwx-stage2-handoff.md)。第三轮适配器等待改数与重训。上传包自带的旧模型和旧推理输出不计入本次运行结果。

## 安装与验证

```bash
python3 -m venv .venv
source .venv/bin/activate
# 先按机器 CUDA 安装 PyTorch，再安装推理依赖。
python -m pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
RUN_HF_INTEGRATION=1 python -m unittest discover -s tests -p test_hf_integration.py -v
```

最后一条在临时目录构造随机小型 Qwen2 和非零 LoRA，验证保存、重载、共享生成边界及适配器实际影响 logits，不下载模型或读取课程数据。正式实验固定同一环境，运行时 manifest 记录框架版本、GPU、生成配置；不保证跨硬件逐 token 一致。

## 仓库数据接口

`evaluation/course.py` 将课程的 `question=[[user_message]]`、`function`、`ground_truth` 按 ID 转为下列 JSONL。仅接受一个 user 回合；保留请求、工具顺序、候选值及重复调用，记录转换前后 SHA256。按新的仓库交付要求，原始材料、转换数据和逐题记录均已归档；权重经本仓库 Release 交付，入口见 [materials.md](materials.md)。

```bash
python3 scripts/prepare_materials.py
# 已有转换数据位于 private/course-dev；需要重建时使用新目录：
python -m evaluation prepare-dev 作业二_学生发放包/benchmark --output private/course-dev-rebuilt
```

转换命令只处理 dev 与 Quick100。test 已随原始课程材料归档，实验中仍不据此分析或改数；冻结文件使用 `test_format: "course"`，到 `final-test` 才转换和评测。

题目每行（人工示例）：

```json
{"id":"synthetic_1","category":"simple","request":"保留原请求，包括空格和换行","tools":[{"name":"weather.lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"name_aliases":{}}
```

答案每行：

```json
{"id":"synthetic_1","calls":[{"name":"weather.lookup","arguments":{"city":["北京","Beijing"]}}]}
```

每个参数值是**允许值的候选列表**：允许数组 `[1,2]` 写 `"x":[[1,2]]`，允许 null 写 `"x":[null]`。无需调用写 `"calls":[]`。同工具重复调用保留多条，不能压缩成以名称为键的字典。题目与答案严格按 ID 连接，重复、缺失、多余 ID 均中止。工具定义支持直接函数对象及 `{"type":"function","function":{...}}`；原列表按紧凑 JSON 插入提示，保持工具顺序与请求原字符串。

Quick100 文件是含 100 个唯一字符串 ID 的 JSON 数组，全部来自完整 dev。使用课程清单，不随机抽取替代。

## 评分规则

1. 仅去前导空白，开头必须是 `[`。解析首个完整数组，后续文本保留原文但不参与匹配。围栏、前置解释、空输出、截断、非法 JSON 均判错，不修补。
2. 调用必须含字符串 `name` 和对象 `arguments`。拒绝重复 JSON 对象键、NaN/Infinity 和溢出非有限数。调用对象其他字段不参与评分；这项边界也需 hyw 复核。
3. 候选值逐个比较完整 JSON 值。数字 1 与 1.0 等价；true、1、"1" 互不等价。对象键顺序无关，数组顺序有关。无浮点容差，不转换单位、大小写或字符串空白。
4. 只有 schema 中非必填、且答案候选含空字符串的参数可以省略。null 不代表可省略；多余参数判错；required 参数必须出现，即使候选允许空串。
5. 名称默认大小写敏感、完整字符串匹配，不删除命名空间。课程转换器先精确匹配参考名；仅当参考名不含点且恰好唯一匹配某工具的末级名称时，记录“参考短名 → 工具完整名称”的逐题别名，歧义或错误前缀会报错。评分器仅使用记录下来的别名，禁止覆盖真实工具和链式映射。dev 中仅 `simple_363` 需要映射，依据是课程说明第 4 页；错误的其他命名空间不会被接受。
6. 二分图增广路完成调用的一对一完全匹配，允许换序、保留重复次数，处理重叠候选。仅当答案也无需调用时，合法 `[]` 才正确。
7. 标签按层级判定：先格式；合法输出先记调用次数、无需调用判断；次数一致才检查名称多重集，再检查参数。`format` 与子标签、`call_count` 与 `no_call_decision` 可重叠，不能把标签计数相加当作错题数。

真实 `simple_363` 回归读取仓库内 dev，不用虚构题替代。判例 JSON 含 `id`、`reviewer`、`cases`；每个 case 含 `label`、`raw_output`、布尔值 `correct`，至少一个正例与一个反例，并覆盖真实名称差异。

```bash
COURSE_DEV_QUESTIONS=private/course-dev/dev.questions.jsonl \
COURSE_DEV_ANSWERS=private/course-dev/dev.answers.jsonl \
SIMPLE363_CASES=private/simple_363_cases.json \
python -m unittest discover -s tests -p test_course_regression.py -v
```

## 输入与生成

可复用已核对的 `configs/base.json`、`configs/protocol.json`。其他阶段复制 `configs/stage*.example.json` 后填写 lqr 清单。`REPLACE` 占位符会阻止运行。

`tools_field` / `request_field` 支持课程的两个中文尖括号标记，也支持花括号字段名；一次替换，不重新解释请求里的标记。仅移除模板文件末尾 CR/LF，与发放包训练 messages 一致；原请求不 strip。`input_format` 使用官方 ChatML 包装，止于 assistant 换行，不补 `[`。500 条 dev 的完整 prompt 均已与官方 tokenizer 的 `apply_chat_template(..., add_generation_prompt=True)` 逐条核对一致，长度为 157–825 token。

三阶段从同一 Base revision 加载 tokenizer。Hub revision 必须是完整 commit SHA；本地模型、适配器逐文件计算 SHA256。适配器声明的 Base 必须匹配模型清单；本地路径与 Hub 名称有差异时先与 lqr 对齐，不静默放宽。

主协议 batch 16、左 padding、BF16、贪心解码、一个 beam、不采样、重复惩罚 1.0、种子 42、最多 512 个新 token；EOS 为 151643 和 151645，padding 为 151643，输入上限 8192。使用新建 GenerationConfig 避免继承采样配置。停止于 EOS 或长度上限，超过输入/上下文上限中止，不截断或减少分母。

记录实际 prompt、含左 padding 的输入 token IDs、attention mask、有效输入长度、批次生成起点、全部有效新 token IDs、完整新文本 `raw_output`。按 padded 输入宽度切开生成区，去掉该行首个 EOS 之后的批处理 padding；评分的 `completion_text` 仅移除末尾停止 EOS，其他特殊 token 保留。从不执行工具。

## 三轮 dev 与交接

```bash
# 本机将下载缓存放在仓库的忽略目录中。
export HF_HOME="$PWD/private/hf-cache"
python -m evaluation run --model configs/base.json --protocol configs/protocol.json \
  --questions private/course-dev/dev.questions.jsonl --answers private/course-dev/dev.answers.jsonl \
  --split quick100 --ids private/course-dev/quick100.ids.json --output results/base-debug-reproduction/quick100

python -m evaluation run --model configs/base.json --protocol configs/protocol.json \
  --questions private/course-dev/dev.questions.jsonl --answers private/course-dev/dev.answers.jsonl \
  --split dev --output results/base-reproduction/dev

# 第三轮把 stage2 替换为 stage3。
python -m evaluation run --model configs/stage2.json --protocol configs/protocol.json \
  --questions private/course-dev/dev.questions.jsonl --answers private/course-dev/dev.answers.jsonl \
  --split dev --output results/stage2-v1/dev

python -m evaluation verify results/base-v1/dev
python -m evaluation summarize results/base-v1/dev/records.jsonl \
  --output results/base-v1/dev/rebuilt-summary.json
python -m evaluation compare results/base-v1/dev/records.jsonl results/stage2-v1/dev/records.jsonl \
  --output results/base-to-stage2.json
```

每个目录含 `records.jsonl`、`summary.json`、`manifest.json`。逐题记录含 ID、类别、原题、答案、实际输入、输出、解析、整题对错与原因；提交仓库并在任务单附上路径与校验值。对照文件给出逐题改善、退化、仍错、仍对。运行目录必须不存在，异常保留 failed 状态和已有记录，不当作完整成绩。

完整 dev 强制 500 题、五类且包含 `simple_363`；Quick100 仅调试，格式失败保留在分母。逐题记录、完整 manifest、汇总、校验值和复现命令一并经仓库交接。`.gitignore` 保留环境、凭据、缓存和下载碎片的排除规则，`results/` 与已交付材料不再被整体忽略。大权重放本仓库 Release；原始运行记录中的本机路径保留为历史证据，实际复现使用仓库配置和资料准备脚本。

已有输出可用 `score` 重评：predictions JSONL 每行含 `id`、`raw_output`、`completion_text`，可附实际输入。缺失 ID 中止；确实空生成时保留空串计错，不丢题。

## 冻结后统一 test

填写 `configs/final-plan.example.json` 的三份模型、完整 dev 目录、test 路径和 hyw/lqr/真实 `simple_363` 复核证据。三阶段必须共享 Base、dev、提示、协议和评分源码；开发期改过评分或提示，应重建一致的 dev 结果。

```bash
python -m evaluation freeze configs/final-plan.json --output configs/frozen.json
python -m evaluation final-test configs/frozen.json --output results/final-v1
```

最终入口校验冻结内容、test 750 题与五类，顺序测三版模型。冻结文件旁排他创建 `.started`，防止误重跑；中断时保留证据，协调记录恢复方案，不直接删标记或据测试结果调参。这是防误操作机制，不能阻止人为另建冻结文件绕过实验纪律。

## 官方接口参考

- [Transformers 4.57.3 generate / GenerationConfig](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/text_generation)
- [PEFT PeftModel.from_pretrained](https://huggingface.co/docs/peft/en/package_reference/peft_model)

评分器由本仓库自行实现，不用模型作裁判。
