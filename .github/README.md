# 大语言模型微调与应用分析

罗唯溪、吕琦融、黄意雯以 Qwen2.5-0.5B 为基座，研究工具调用微调以及加入无调用样本后的效果。

[八页实验报告](../reports/hyw/stage3-v1/Project2.pdf) · [代码与运行说明](../SUBMISSION.md) · [课程提交文件下载](https://github.com/weixiwency/fine-tune-LLM/releases/tag/project2-final-v1) · [复核记录](../PROJECT_STATUS.md)

| 模型 | 诊断集（500 题） | 最终测试集（750 题） |
|---|---:|---:|
| Base | 34（6.80%） | 38（5.07%） |
| 首次微调 | 233（46.60%） | 331（44.13%） |
| 负样本增强 | 303（60.60%） | 433（57.73%） |

同源正例消融组在诊断集答对 242 题。负样本组在无需调用题上多答对 66 题，在其余四类少答对 5 题。实验只使用一个随机种子，两组监督 token 数不同。报告另列学习率对照与细粒度错误分析。

## 离线核验

解压 `Project2-code.zip`，在含 `SUBMISSION.md` 的目录中运行以下命令。推荐 Python 3.12，无需下载模型或使用 GPU。

```bash
python scripts/hyw_final.py
python scripts/lwx_final_review.py
```

第一条命令重算五版诊断集和三版测试集共 4,750 条记录。第二条核对报告、统计、病例和材料哈希。训练、推理和可选依赖的说明见 [SUBMISSION.md](../SUBMISSION.md)。

最终报告采用 [PR #11](https://github.com/weixiwency/fine-tune-LLM/pull/11) 修订版，第 2 页诊断集与测试集的归一化请求交集为 **0**。根目录的 [README.md](../README.md) 是由早期校验清单绑定的阶段记录，当前进度见 [PROJECT_STATUS.md](../PROJECT_STATUS.md)。
