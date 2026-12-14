# 项目当前交接入口

2026-12-14，lwx 正在完成第三轮评测；最新分支 `lwx/issue-1-stage3-evaluation`，见 [PR #9](https://github.com/weixiwency/fine-tune-LLM/pull/9)。旧版交接文档是带 SHA256 的历史材料，其“待交付”状态不代表当前进度。

- hyw 第二轮数据与预注册：已交付，见 [PR #7](https://github.com/weixiwency/fine-tune-LLM/pull/7)。
- lqr 第三轮主模型与同源正例消融：已交付，见 [PR #8](https://github.com/weixiwency/fine-tune-LLM/pull/8) 和同仓库 Release `lqr-stage3-v1`。
- lwx 第三轮 dev：主模型 303/500（60.60%），同源正例消融 242/500（48.40%）；[主模型记录](results/stage3/dev/)、[消融记录](results/stage3-ablation/dev/)、[四版共 2000 条独立验收](reports/lwx-stage3-v1/analysis/audit.json)。主模型较消融 Irrelevance 多对 66 题、合法误调用少 57 题，但其他四类少对 5 题、增加 2 题错误拒答，符合预注册方向且存在代价。
- 最终 test：三版主模型与原始测试材料已冻结于 [configs/final-v1/](configs/final-v1/)，将在冻结方案推送后一次性运行。正式结果尚未产出；本页会随最终交接更新。

PR 依赖顺序：#4 → #5 → #6 → #7 → #8 → #9。接收材料请拉取最新交付分支；所有材料均通过 Git 或本仓库 Releases 取得，不需要线下传包。
