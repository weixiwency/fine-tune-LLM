# 项目当前交接入口

2026-12-14，hyw 已交付八页最终报告（[PR #10](https://github.com/weixiwency/fine-tune-LLM/pull/10)），lwx 完成第 2、4、7、8 页复核并修正一处数据审计错误。当前交付分支 `lwx/issue-1-final-review`，见[课程提交入口](SUBMISSION.md)、[复核与勘误](reports/lwx-final-review-v1/README.md)。评测主体已在 [PR #9](https://github.com/weixiwency/fine-tune-LLM/pull/9) 完成，见[完整交接](docs/lwx-stage3/README.md)、[评测报告](docs/lwx-stage3/report.md)。旧版交接文档是带 SHA256 的历史材料，其“待交付”状态不代表当前进度。

- hyw 第二轮数据与预注册：已交付，见 [PR #7](https://github.com/weixiwency/fine-tune-LLM/pull/7)。
- lqr 第三轮主模型与同源正例消融：已交付，见 [PR #8](https://github.com/weixiwency/fine-tune-LLM/pull/8) 和同仓库 Release `lqr-stage3-v1`。
- lwx 第三轮 dev：主模型 303/500（60.60%），同源正例消融 242/500（48.40%）；[主模型记录](results/stage3/dev/)、[消融记录](results/stage3-ablation/dev/)、[四版共 2000 条独立验收](reports/lwx-stage3-v1/analysis/audit.json)。主模型较消融 Irrelevance 多对 66 题、合法误调用少 57 题，但其他四类少对 5 题、增加 2 题错误拒答，符合预注册方向且存在代价。
- 最终 test：Base 38/750（5.07%）、stage2 331/750（44.13%）、stage3 433/750（57.73%）；[原始记录](results/final-v1/)、[验收](reports/lwx-stage3-v1/final-audit/audit.json)。模型、规则及原始 test 在推理前已冻结并推送；用户暂停后进行一次审计恢复，原 Base 750 条与 stage2 前 384 条均保留原样，恢复证据和排他锁全部交付，结果未用于回调。
- hyw 最终报告与配对病例：已完成，PR #10 已包含学习率对照、消融和细粒度误差分析。lwx 从原始题文发现旧数据审计误把嵌套消息读成空字符串，现修正后 dev/test 精确请求交集为 0；PDF 第 2 页和源码同步修正。原始预测、评分协议及全部模型成绩保持不变。
- 当前验证：72 项测试全部通过；五版 dev 与三版 test 共 4750 条逐条重评分和 token 核验；[复核材料清单](reports/lwx-final-review-v1/materials.json)。历史评测交付清单继续保持原字节。
- 下一步：hyw 接收修订报告及数据审计勘误；lqr 确认报告第 3、5、6 页的训练设置、选点、显存和监督量，并留下最终 comment。lwx 指定页面的复核已完成，保留 #1 开放供三人最终协同收尾；之后按依赖顺序合并并整理课程提交。

PR 依赖顺序：#4 → #5 → #6 → #7 → #8 → #9 → #10 → lwx 本次复核修订。接收材料请拉取最新交付分支；所有材料均通过 Git 或本仓库 Releases 取得，不需要线下传包。
