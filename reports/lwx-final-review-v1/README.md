# lwx 最终报告复核与勘误

2026-12-14，接续 hyw [PR #10](https://github.com/weixiwency/fine-tune-LLM/pull/10) 的 `e2acd5647ffe90c202b10b7a48ef1530bb1c3e17`。按 hyw 的分工，lwx 复核第 **2、4、7、8 页**的评分、数据统计、病例、冻结和恢复说明；修正下述问题后，这四页通过。第 3、5、6 页仍待 lqr 确认训练设置、选点、显存及监督量，本记录不代替其确认。

交付入口：[修订 PDF](../hyw/stage3-v1/Project2.pdf) · [逐项事实与完整病例](claims.json) · [修正数据审计](data-audit/data_audit.md) · [材料 SHA256 清单](materials.json)。所有材料通过本仓库交接。

## 必须修正的问题

`scripts/validate_and_audit.py` 原先按平铺消息读取 `question`，而课程格式实际为 `[[{"role":"user","content":"..."}]]`。原脚本过滤掉内层列表后，对全部 dev/test 题文都计算了空字符串哈希，因此错误报告两集合有 **1** 个归一化请求交集；原先训练与评测交集为 0 的统计也没有检查到真实题文。

现按课程单轮结构展开并校验，缺失、空内容、错误角色或异常消息结构均记录错误，不进入请求哈希集合。新增 3 项回归测试，包含两个不同嵌套题文不再产生虚假重合的场景。修正脚本重新检查了 2,000 条初始训练、200 条验证、57,758 条扩展池、500 道 dev 和 750 道 test；无结构错误，655 条历史 warning 保持不变。

| 重算项目 | 结果 |
|---|---:|
| dev 不同归一化请求 | 458 |
| test 不同归一化请求 | 687 |
| dev 与 test 请求交集 | **0** |
| 初始训练、验证及扩展池请求并集与 dev / test 交集 | 0 / 0 |
| 初始训练与扩展池请求交集 | 89 |

独立复核脚本另从原始训练压缩包和逐题记录重算上述交集，并逐条核对原始 1,250 道课程题文与冻结评测输入完全一致。这里的去重只针对忽略大小写、合并空白后的精确请求，不能排除语义相近的改写。

旧 `reports/hyw/data-audit/` 是校验清单绑定的历史快照，保留原字节；本目录的修正审计替代其中 dev/test 请求重合为 1 的结论。修正 Markdown 仅这一项数值不同；质量问题 CSV 与历史版 SHA256 相同。新 JSON 将本机绝对路径转换为仓库相对路径，其他内容保持审计原输出。

修正的是数据审计脚本。冻结评分器本来就正确处理嵌套题文，`evaluation/`、协议、预测、答案、冻结锁和中断恢复记录均未变；未重训或重跑正式推理，未按 test 结果调参。

## 负责页面的核验结果

| 页 | 核验内容与结论 |
|---|---|
| 2 | 从原始训练包重算样本数、完整去重、请求去重、多调用及空调用统计。修正请求交集为 0。ChatML、生成上限、停止 token、首数组评分、名称别名、参数与无调用规则符合冻结协议。 |
| 4 | 主模型 dev 为 34/233/303，test 为 38/331/433；五类分数和分母一致。stage3 test 无需调用题 84 正确、64 合法误调用、2 格式错误；其余四类 349 正确、1 误拒。stage2→stage3 dev 的 22 道退化中有 18 道参数错、1 道误拒。 |
| 7 | stage3 并行两类分别 43/80、18/80；少调 10/24、多调 2/4、参数错 14/20、工具名错 0/6、格式错 11/8。三次及以上多工具调用仅 5/54 正确，其中 22 道少调；所有分组分母及图中比率已重算。六个病例的题文、工具定义、参考答案及三版输出逐项核对。 |
| 8 | stage3 dev 的 197 道错误为参数 93、次数 76、格式 21、工具名 7；36 个调用决策错误是次数错误的子集，不重复加总。479 个合法首数组后均有非空续写；82 条达到生成上限，其中 40 条首数组正确。Python 3.13.11、CUDA 13.0、RTX 4090 与评测清单一致。 |

病例注意事项：`multiple_153` 是从对照正确到主组拒答的新增失分；`multiple_119` 在两版对照已参数错误，不能算新增失分。`irrelevance_25` 将凝固点需求误交给沸点工具，`irrelevance_178` 将助攻需求误交给进球工具。`irrelevance_7` 的工具语义可能满足需求但参考答案为空，报告保留语义疑点，成绩仍按原参考答案计算。`parallel_139` 的两次调用均漏掉用户明确要求的 `data_field`；虽 schema 标为可选，参考答案不允许省略，报告没有误称其为 schema 必填字段。

冻结方案 SHA256 为 `6a18e167e38fc5237276925a2f2d7734ccafce46ecded5e3ab78de561976f208`。方案在 test 前提交；暂停后恢复审计证明原 Base 750 条及 stage2 前 384 条保留原字节，随后补完剩余部分。原启动锁及一次恢复锁均保留，报告已披露这一过程。

## PDF 与源码一致性

- 原 PDF SHA256：`4faa86e4d9363d45b2b823c63dfb537662f1ade757c2f6a23613a988ed8911ec`。
- 修订 PDF SHA256：`c3bdaccad2e6b02ee9a4463d6aee33449bf892b0f637c07d62761d2297af0015`。
- `scripts/hyw_report.py` 的对应文字同步改为 0。当前机器无原 Windows 字体文件，使用 `scripts/lwx_patch_report_overlap.py` 和 pypdf 5.9.0 定点修改原 PDF 的一个数字，保留原嵌入字体和元数据；未替换字体或重新排版。
- 全文提取只相差这一位数字；8 页均以 110 DPI 对比，第 2 页变化限于该数字的 9×13 像素范围，其余 7 页逐像素一致。已目视检查负责的四页及修订后的第 2 页，无裁切、遮挡或溢出。[对比记录](pdf-comparison.json)。

如需独立重做这处 PDF 修订，先从上述上游 commit 提取原 `Project2.pdf`，安装 `pypdf==5.9.0`，然后运行 `python scripts/lwx_patch_report_overlap.py 原PDF 新PDF`（新路径必须不存在）。完整 ReportLab 生成方法仍见根目录 `SUBMISSION.md`。

## 验证与接棒

[72 项测试全部通过](tests.log)，包括真实课程判例、GPU 适配器集成及本次 3 项回归测试。[4750 条记录的完整 token 核验](token-audit.log)通过，覆盖五版 dev 和三版最终 test。独立复核结论见 [claims.json](claims.json) 及 [检查日志](claims-check.log)。

另从提交 `c3122d13b123b403662d2a7fed03c6ee05f5afe9` 的 Git archive 导出全新目录，不带本机缓存、环境、模型权重或解压训练池，两条复核命令均通过；系统 Python 的 72 项测试中 67 通过、5 项按条件跳过，无失败。见[干净检出记录](clean-checkout.json)和[日志](clean-checkout-tests.log)。后续提交只补充本记录和交付清单，不改已验证代码。

干净检出后在仓库根目录运行（Python 3.12+，无需 GPU、模型权重或网络）：

```bash
python scripts/hyw_final.py
python scripts/lwx_final_review.py
python -m unittest discover -s tests -v
```

无额外依赖的环境会跳过依赖 tokenizers、真实课程环境变量或 GPU 的测试；本轮完整本地测试已启用全部条件。`lwx_final_review.py` 直接读取随仓库提交的训练池 gzip，无需先解压；它绑定修订 PDF 和报告源码哈希，重新计算页面事实，再核验本轮清单。新增 GitHub Actions 对此持续检查。

重新运行数据审计：先执行 `python scripts/prepare_materials.py`，再执行 `python scripts/validate_and_audit.py --project-root 作业二_学生发放包 --output-dir 新目录`。生成 Markdown 和 CSV 应与本目录对应文件逐字节一致；JSON 仅运行机器的根路径不同。

接棒：hyw 接收修订 PDF、源码和勘误；lqr 在该 PDF 上确认第 3、5、6 页的训练事实并留下 comment。三方确认、相关 CI 通过后，按 PR 依赖顺序合并并整理课程提交。正式 test 已完成，无需重跑。本轮完成 1 号的指定复核，保留任务单供最终协同收尾。
