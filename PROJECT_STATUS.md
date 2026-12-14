# 项目当前交接入口

2026-12-14，lwx 已完成第三轮 dev、数据消融和三版主模型最终 test；最新分支 `lwx/issue-1-stage3-evaluation`，见 [PR #9](https://github.com/weixiwency/fine-tune-LLM/pull/9)、[完整交接](docs/lwx-stage3/README.md)、[评测报告](docs/lwx-stage3/report.md)。旧版交接文档是带 SHA256 的历史材料，其“待交付”状态不代表当前进度。

- hyw 第二轮数据与预注册：已交付，见 [PR #7](https://github.com/weixiwency/fine-tune-LLM/pull/7)。
- lqr 第三轮主模型与同源正例消融：已交付，见 [PR #8](https://github.com/weixiwency/fine-tune-LLM/pull/8) 和同仓库 Release `lqr-stage3-v1`。
- lwx 第三轮 dev：主模型 303/500（60.60%），同源正例消融 242/500（48.40%）；[主模型记录](results/stage3/dev/)、[消融记录](results/stage3-ablation/dev/)、[四版共 2000 条独立验收](reports/lwx-stage3-v1/analysis/audit.json)。主模型较消融 Irrelevance 多对 66 题、合法误调用少 57 题，但其他四类少对 5 题、增加 2 题错误拒答，符合预注册方向且存在代价。
- 最终 test：Base 38/750（5.07%）、stage2 331/750（44.13%）、stage3 433/750（57.73%）；[原始记录](results/final-v1/)、[验收](reports/lwx-stage3-v1/final-audit/audit.json)。模型、规则及原始 test 在推理前已冻结并推送；用户暂停后进行一次审计恢复，原 Base 750 条与 stage2 前 384 条均保留原样，恢复证据和排他锁全部交付，结果未用于回调。
- 验证：65 项测试通过；四版 dev 与三版 test 共 4250 条逐条重评分和 token 核验；[可重建表格](reports/lwx-stage3-v1/tables.md)、[本轮材料清单](reports/lwx-stage3-v1/materials.json)。
- 下一步：hyw 复核预注册对照及病例，整合误差分析和最终报告；lqr 核对冻结模型、训练条件、监督量及资源统计，补齐训练对照章节。lwx 的评测交付完成，保留 #1 开放供三人最终复核。

PR 依赖顺序：#4 → #5 → #6 → #7 → #8 → #9。接收材料请拉取最新交付分支；所有材料均通过 Git 或本仓库 Releases 取得，不需要线下传包。
