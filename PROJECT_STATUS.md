# 项目当前交接入口

2026-12-15，三人复核完成。定稿采用 [PR #11](https://github.com/weixiwency/fine-tune-LLM/pull/11) 的提交 `8bf9a6716bbddfd2e64b0c70f579458d8aa57a7b`。[课程提交入口](SUBMISSION.md) · [修订报告](reports/hyw/stage3-v1/Project2.pdf) · [提交文件与校验值](https://github.com/weixiwency/fine-tune-LLM/releases/tag/project2-final-v1)。

请使用同一版本的 `Project2.pdf` 和 `Project2-code.zip`。报告 SHA256 为 `c3bdaccad2e6b02ee9a4463d6aee33449bf892b0f637c07d62761d2297af0015`。第 2 页诊断集与测试集的归一化请求交集为 **0**，已替代 #10 原稿中的 1。报告生成脚本与此修订一致。仓库中的阶段记录按原校验值保留，其中“待交付”“待复核”等描述仅代表当时状态。

- hyw 第二轮数据与预注册：已交付，见 [PR #7](https://github.com/weixiwency/fine-tune-LLM/pull/7)。
- lqr 第三轮主模型与同源正例消融：已交付，见 [PR #8](https://github.com/weixiwency/fine-tune-LLM/pull/8) 和同仓库 Release `lqr-stage3-v1`。
- lwx 第三轮 dev：主模型 303/500（60.60%），同源正例消融 242/500（48.40%）；[主模型记录](results/stage3/dev/)、[消融记录](results/stage3-ablation/dev/)、[四版共 2000 条独立验收](reports/lwx-stage3-v1/analysis/audit.json)。主模型较消融 Irrelevance 多对 66 题、合法误调用少 57 题，但其他四类少对 5 题、增加 2 题错误拒答，符合预注册方向且存在代价。
- 最终 test：Base 38/750（5.07%）、stage2 331/750（44.13%）、stage3 433/750（57.73%）；[原始记录](results/final-v1/)、[验收](reports/lwx-stage3-v1/final-audit/audit.json)。模型、规则及原始 test 在推理前已冻结并推送；用户暂停后进行一次审计恢复，原 Base 750 条与 stage2 前 384 条均保留原样，恢复证据和排他锁全部交付，结果未用于回调。
- hyw 最终报告与配对病例：已完成，PR #10 已包含学习率对照、消融和细粒度误差分析。lwx 从原始题文发现旧数据审计误把嵌套消息读成空字符串，现修正后 dev/test 精确请求交集为 0；PDF 第 2 页和源码同步修正。原始预测、评分协议及全部模型成绩保持不变。
- 当前验证：72 项测试全部通过；五版 dev 与三版 test 共 4750 条逐条重评分和 token 核验；[复核材料清单](reports/lwx-final-review-v1/materials.json)。历史评测交付清单继续保持原字节。
- lwx 已完成[评分、病例、数据审计和冻结记录复核](reports/lwx-final-review-v1/README.md)。lqr 已在 [PR #10 的复核评论](https://github.com/weixiwency/fine-tune-LLM/pull/10#issuecomment-7697221441)确认训练设置、选点、显存和监督量，并认可 #11 修订版。2026-12-15，组内转达 hyw 最后一轮复核通过，指定使用 #11 版本整合。

整合保留 #4 至 #11 的完整提交历史。代码包包含此版本跟踪的源代码、配置、运行说明、题目、逐题记录和校验材料。大权重按 [SUBMISSION.md](SUBMISSION.md) 从本仓库既有 Releases 恢复。课程平台的上传状态以平台回执为准。
