# 大语言模型微调与应用分析｜课程提交入口

[八页实验报告 PDF](reports/hyw/stage3-v1/Project2.pdf) · [独立复核统计和题号](reports/hyw/stage3-v1/evidence.json) · [最终交付校验清单](reports/hyw/stage3-v1/materials.json)

lwx 已完成第 2、4、7、8 页复核，见[复核记录与勘误](reports/lwx-final-review-v1/README.md)。旧数据审计未展开嵌套题文，误报 dev/test 有 1 个相同请求；现已修正解析并重算为 **0 个**，PDF 与生成脚本同步修正。训练侧与评测侧的精确请求交集也重新核验为 0；所有模型成绩、逐题输出及冻结记录保持不变。

本版接续 [PR #9 的 d7ca4d2](https://github.com/weixiwency/fine-tune-LLM/pull/9)，已包含四次训练、五版 dev 及冻结后三版 test。早期 README 等文件由历史清单绑定，原样保留。提交材料以本页为准，成员复核进度见可更新的 [PROJECT_STATUS.md](PROJECT_STATUS.md)。模型权重通过本仓库 Releases 按需恢复，离线重评分不需要权重、GPU 或网络。

| 主实验 | dev /500 | test /750 |
|---|---:|---:|
| Base | 34（6.80%） | 38（5.07%） |
| 首次微调 | 233（46.60%） | 331（44.13%） |
| 负样本增强 | 303（60.60%） | 433（57.73%） |

## 如何复核

在解压后的仓库根目录运行，推荐 Python 3.12。请直接使用本压缩包中的文件复核，保留原始换行。以下命令不会执行推理或改变冻结锁。

```bash
python scripts/prepare_materials.py --verify-only
python scripts/hyw_stage3.py --quick
python scripts/hyw_final.py
python scripts/lwx_final_review.py
python -m unittest discover -s tests -v
```

第三条核对上游五份清单，按原提示与评分器重算 5×500 + 3×750 条记录，核验同题输入、模型绑定、训练监督量、原始 test 转换和中断前缀，最后逐字节核对 evidence.json。可用 `--output 新路径.json` 单独导出。第四条绑定修订 PDF 的 SHA256，从原始材料核对 lwx 负责页的结论及本轮交付清单。不修改历史文件。Windows 和 Linux 均按原始冻结锁中的正斜杠路径及 LF 序列化比较，避免历史 Linux 脚本中的本机路径和换行差异。普通单测按依赖、实际判例环境变量和 GPU 条件跳过部分测试。

如需复核全部 token 和样本生成过程，先安装 `tokenizers==0.22.2`（训练环境已包含）。以下最后两条要求新输出路径。

```bash
python scripts/hyw_final.py --tokens
python scripts/hyw_stage3.py
python scripts/prepare_materials.py
python -X utf8 scripts/validate_and_audit.py --project-root 作业二_学生发放包 --output-dir private/audit-recheck
python scripts/hyw_dev.py --stage3 --output private/paired-recheck.json
```

第一条重新编码提示并解码每份生成 token。第二条从原始训练包重建数据，检查哈希、来源与编码。第三条仅解压训练池。第四条重建[修正后的数据审计](reports/lwx-final-review-v1/data-audit/)，只做结构和精确请求重合检查；旧版审计保留作为历史快照，其 dev/test 重合数已由本次勘误替代。最后一条结果与 [PR #9 已有副本](reports/lwx-stage3-v1/analysis/hyw-comparison-rebuilt.json) 字节相同，SHA256 为 `a244c8bbdbfd439bb23af5473579d9d719f586b61c3ef1c384d9ab929a2f9cf1`。

## 实验复现与事实依据

- [数据调整说明](reports/hyw/stage2-v1/report.md)与[训练数据、来源和清单](docs/hyw-stage2-handoff.md)给出筛选规则和两组固定输入。[事前假设](https://github.com/weixiwency/fine-tune-LLM/issues/3#issuecomment-7689779369)在首次微调的 dev 交付后、第三轮训练前登记。
- [训练环境与命令](docs/lqr-training.md)、[训练报告](docs/lqr-report.md)、[第三轮权重](docs/lqr-stage3.md)。主配置在 configs/training.json。Linux 下先安装对应 CUDA 的 PyTorch 2.11.0 与 requirements-train.txt，设置 HF_HOME 和 HF_HUB_CACHE，执行 `python scripts/prepare_materials.py --with-base`。按需运行 `python scripts/prepare_lqr.py` 和 `python scripts/prepare_lqr.py --stage3` 恢复两组适配器。
- [评分协议和推理命令](docs/evaluation.md)、[第三轮评测与中断恢复](docs/lwx-stage3/README.md)及[逐题迁移](reports/lwx-stage3-v1/analysis/trajectory.csv)。采用 configs/protocol.json，按首个完整数组一对一匹配，格式错误计入分母。冻结 test 只用于汇报，绝不删除启动锁或再次执行 final-test / resume。
- [训练日志和选点](reports/lqr/)、[五类成绩和迁移表](reports/lwx-stage3-v1/tables.md)、[最终评测输出](results/final-v1/)。如需独立复训，必须用新运行名，避免覆盖正式产物。

```bash
python -m training stage2 --id repro-initial
python -m training stage2-half --id repro-half
python -m training stage3 --handoff configs/hyw-main.json --id repro-negative
python -m training stage3-ablation --handoff configs/hyw-ablation.json --id repro-positive
python -m evaluation run --split dev --model configs/repro-negative.json --protocol configs/protocol.json --questions private/course-dev/dev.questions.jsonl --answers private/course-dev/dev.answers.jsonl --output results/repro-negative/dev
python -m evaluation verify results/repro-negative/dev
```

其余 dev 运行分别替换模型配置和未使用的输出目录。原始基座为 configs/base.json。正式运行使用固定模型 revision；具体硬件和版本见报告第 8 页及各次 manifest。不同硬件下不承诺重新训练后每个 token 相同。

## 复核结果与报告说明

1. 学习率减半仅净增 1/500（20 题改善、19 题退化）。对照模型不进入 test。
2. 主组比同源正例消融组多对 61/500。无需调用题新增正确 66，其中原先误用候选 47、出现候选外工具 10、格式错误 9。合法误调用由 91 降至 34，两个登记条件均满足。其余四类 18 题改善、23 题退化。两道误拒中只有 multiple_153 造成新增失分。监督量不同且仅单种子，结论限于本次配对方案。
3. [细分结果](reports/hyw/stage3-v1/evidence.json)中，matched 按两种对照分别给出改对来源、退化原因和题号，parallel 区分少调、多调、参数、工具名和格式。主组两类并行答对 61/160，消融组 62/160。次数错的 40 题中 34 题少调，尚无证据说明本次负样本专门改善了并行能力。
4. 报告由罗唯溪、吕琦融、黄意雯署名。第 5–7 页分别为学习率对照、配对消融和细粒度误差分析。图 1 依据参考答案中的调用次数分组，相关计算见报告脚本的 by_length 函数。本次复核修正数据审计、报告及提交说明，沿用原有的逐题预测和评分协议。

## 生成报告

在本包根目录运行下列命令。脚本使用 ReportLab 4.4.9 及 Windows 系统字体宋体、微软雅黑粗体、Times New Roman 常规与粗体。其他系统可通过 --regular、--bold、--roman 和 --romanbold 提供对应字体文件。请使用尚不存在的输出路径。

```bash
python -m pip install reportlab==4.4.9
python scripts/hyw_report.py --output Project2-check.pdf
```

报告脚本针对随附的实验快照排版，使用 evidence.json 和诊断集逐题结果核算表格和分组统计。更换实验后须另行复核分析文字。
