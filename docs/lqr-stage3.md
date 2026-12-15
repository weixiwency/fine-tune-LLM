# 第三阶段训练交接 · lqr

接续 [PR #7](https://github.com/weixiwency/fine-tune-LLM/pull/7)，固定数据提交 `82871fa27c3b92e82cd358fa69f2190c6cd55809`。先交主模型给 lwx。两组都评 dev，只有 stage3 主模型可进入最终三阶段对照。评测前不以验证损失推断无需调用题是否改善。

## 交付材料

[本轮 Git 文件与 Release 资产哈希清单](../reports/lqr/stage3-logs/materials.json)包含运行时版本、交付代码、训练记录、适配器及对应校验值。

| 内容 | 主模型 | 消融 |
|---|---|---|
| 运行名 | stage3 | stage3-ablation |
| 数据清单 | [原始 2,000 + 400 条负例](../configs/hyw-main.json) | [原始 2,000 + 400 条正例](../configs/hyw-ablation.json) |
| 评测清单 | [stage3.json](../configs/stage3.json) | [stage3-ablation.json](../configs/stage3-ablation.json) |
| 适配器权重 | [stage3.safetensors](https://github.com/weixiwency/fine-tune-LLM/releases/download/lqr-stage3-v1/stage3.safetensors) | [stage3-ablation.safetensors](https://github.com/weixiwency/fine-tune-LLM/releases/download/lqr-stage3-v1/stage3-ablation.safetensors) |
| 控制条件与验证曲线 | [主模型目录](../reports/lqr/stage3/) | [消融目录](../reports/lqr/stage3-ablation/) |
| 逐文件 SHA256 | [主模型清单](../reports/lqr/stage3/sha256.json) | [消融清单](../reports/lqr/stage3-ablation/sha256.json) |
| 重载抽检 | [主模型生成](../reports/lqr/stage3/reload.json) | [消融生成](../reports/lqr/stage3-ablation/reload.json) |

[训练与学习率对照报告](lqr-report.md) · [两组日志和环境](../reports/lqr/stage3-logs/) · [新增样本编码](../reports/lqr/stage3-logs/added-samples.json) · [来源与事先登记的假设](hyw-stage2-handoff.md)

## lwx 加载和评测

使用标签 `lqr-stage3-v1` 或分支 `codex/lqr-stage3-training`。从仓库根目录运行。Linux 使用与阶段二一致的 Python 3.12、BF16 和 CUDA 环境，安装方法见[训练复现](lqr-training.md)。Windows 检出注意关闭 Git 的自动换行转换，避免改变原始校验值。

```bash
export HF_HOME="$PWD/private/hf-cache"
export HF_HUB_CACHE="$HF_HOME/hub"
python scripts/prepare_materials.py --with-base
python scripts/prepare_lqr.py --stage3
python scripts/prepare_lqr.py --stage3 --verify-only
export HF_HUB_OFFLINE=1
```

下载脚本将两版放入各自 `models/<运行名>/adapter_model.safetensors`。核对哈希、训练配置、数据与来源、实际顺序、300 步逐批监督量、三次验证选点和重载结果。仅需两版第三阶段权重。原先不带参数的命令仍下载阶段二的两个适配器。

确认两版独立加载后按原协议评 dev，保留所有原始输出。优先评主版并将逐题结果交给 hyw。以下命令仅用于还没有结果的目录。

```bash
for run in stage3 stage3-ablation; do
  python -m evaluation run --split dev --model configs/$run.json \
    --protocol configs/protocol.json --questions private/course-dev/dev.questions.jsonl \
    --answers private/course-dev/dev.answers.jsonl --output results/$run/dev || exit 1
  python -m evaluation verify results/$run/dev || exit 1
done
```

## hyw 对照与复现

等两个 dev 目录齐全后由 hyw 执行。主版与消融的差异、阶段二到主版的变化需分开报告。关注 Irrelevance 正确数及合法误调用数，同时看其余 400 题误拒和总分变化。

```bash
python scripts/hyw_dev.py --stage3 --output reports/hyw/stage3-v1/comparison.json
```

从原始材料重新训练见[阶段三入口](lqr-training.md#阶段三入口)。两版同一随机种子、相同样本编号顺序，具体请求到工具的对应关系不同。先逐字节重建和抽检，再独立从原始 Base 运行。不得从阶段二适配器续训。
