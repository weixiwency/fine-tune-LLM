# 仓库资料目录与验收

2026-12-14 第二轮新增资料：首次微调主模型与学习率对照的完整 dev、三状态迁移、验收与下一步交接见 [lwx-stage2-handoff.md](lwx-stage2-handoff.md)，新增文件校验清单为 [reports/lwx-stage2-v1/materials.json](../reports/lwx-stage2-v1/materials.json)。下方 39 文件清单与原始 Base 包保持不变。

## lqr 阶段二训练交接

[训练与加载说明](lqr-training.md)包含两版模型和调试适配器的下载、校验及 dev 命令。[训练记录](../reports/lqr/)含实际配置、每步损失、样本、版本及重载证据。[报告段落](lqr-report.md)给出选点、资源开销和限制。运行 `python scripts/prepare_lqr.py --with-smoke` 从 [lqr-stage2-v1 Release](https://github.com/weixiwency/fine-tune-LLM/releases/tag/lqr-stage2-v1) 恢复权重。

自 2026-12-10 起，按用户要求，所有项目资料通过本仓库交接。此前“仅本机保存、组内另传”的规则已替换。`private/` 仅沿用旧路径名称，下表中的文件现在均为 Git 跟踪文件。

## hyw 立即可用

| 资料 | 仓库路径 |
| --- | --- |
| 原交接压缩包，保持原 SHA256 | [private/handoff/lwx-base-dev-20261209.tar.gz](../private/handoff/lwx-base-dev-20261209.tar.gz) |
| 完整 dev 500 条逐题输入、原文、解析和判定 | [results/base-v1/dev/records.jsonl](../results/base-v1/dev/records.jsonl) |
| 运行清单、汇总、重建汇总 | [results/base-v1/dev/](../results/base-v1/dev/) |
| Quick100 的完整记录与运行清单 | [results/base-debug/quick100/](../results/base-debug/quick100/) |
| 已转换的 dev 问题、答案、Quick100 ID、转换校验 | [private/course-dev/](../private/course-dev/) |
| 真实 simple_363 正反例 | [private/simple_363_cases.json](../private/simple_363_cases.json) |
| 自动测试日志 | [private/validation-gpu.log](../private/validation-gpu.log) |
| 推理日志 | [private/base-dev.log](../private/base-dev.log)、[private/base-quick100.log](../private/base-quick100.log) |

原包 SHA256：`91985426860cf3fee1b895bfd7e51088ecce79e4e3652f7c5e073567a822839c`。

records.jsonl SHA256：`e23286aeb5a1e5f30f9a7c6082a9ee67c64fd15c785748b9b8571d326f3f5334`。

包内文件与单独提交的文件逐字节一致，不必先解包。原包保留用于兼容此前的验收清单。

## lqr / hyw 共用的课程资料

`作业二_学生发放包/benchmark/` 包含原始 dev、test、Quick100 清单、system/user 模板；`train/` 包含 initial_train、validation 和三个 ID 映射表。课程 PDF 也保存在原目录。

扩展池原文件超过普通 Git 单文件限制，仓库提供无损 `train/extension_pool.jsonl.gz`。以下命令解压到原路径并核对 SHA256，不更改 57,758 条原始记录；重复运行会核对并复用现有文件，遇到不同内容则报错。

```bash
python3 scripts/prepare_materials.py
```

归档 test 不等于启动最终测试。三个主模型和评测协议冻结之前，不使用 test 做诊断、调参或改数。

## 固定 Base 权重

tokenizer、模型配置和原 LICENSE 已保存在 `artifacts/base/model/`。988,097,824 字节的权重通过[本仓库 materials-20261210 Release](https://github.com/weixiwency/fine-tune-LLM/releases/tag/materials-20261210)交付，完整索引为 `artifacts/materials.json`。下载源是本仓库的 Release 资产。

```bash
python3 scripts/prepare_materials.py --with-base
export HF_HOME="$PWD/private/hf-cache"
export HF_HUB_OFFLINE=1
```

脚本验证权重 SHA256 并建立固定 revision 的本地缓存，`configs/base.json`、`configs/protocol.json` 和评测源码不变。权重 SHA256：`88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`。原始模型来源为 `Qwen/Qwen2.5-0.5B`，revision 为 `060db6499f32faf8b98477b0a26969ef7d8b9987`。

## 拉取与验收

PR #4 合并前，需要取交付分支，不能只更新 main：

```bash
git fetch origin
git switch --track origin/lwx/issue-1-evaluation
# 已有此分支时：git switch lwx/issue-1-evaluation && git pull --ff-only
python3 scripts/prepare_materials.py --verify-only
python3 -m evaluation verify results/base-v1/dev
COURSE_DEV_QUESTIONS=private/course-dev/dev.questions.jsonl \
COURSE_DEV_ANSWERS=private/course-dev/dev.answers.jsonl \
SIMPLE363_CASES=private/simple_363_cases.json \
python3 -m unittest discover -s tests -p test_course_regression.py -v
```

完整的 39 个 Git 资料文件校验值、压缩池原文件校验值、权重下载入口见 `artifacts/materials.json`。自动测试会在干净检出中检查材料完整性并运行真实 dev 回归。

## 后续交付约定

- 代码和实际运行配置提交 Git；新的模型清单放 `configs/`，实际适配器放 `models/<run_id>/`。
- 每次评测的完整记录、manifest、汇总和日志提交 `results/<run_id>/<split>/`，附文件 SHA256；输出目录不可覆盖既有运行。
- 数据构建清单和脚本提交 Git；大数据使用可校验的无损压缩或本仓库 Release。
- Base、适配器等大权重上传本仓库 Release，随 Git 提交版本、资产链接、SHA256 和准备命令。交接时验证 Git 文件及 Release 资产均可取得，再标记已交付。
- 本地环境、GitHub 登录凭据、软件缓存、未完成下载和重复的旧运行副本不属于项目交付资料，不纳入仓库。

GitHub 对普通 Git 文件设有大小限制，Release 用于大文件交付，见[官方说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。
