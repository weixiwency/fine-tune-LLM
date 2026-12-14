# 2 号 lqr｜训练与复现

第三阶段的两个适配器、材料清单、训练证据和交接命令见[第三阶段交接说明](lqr-stage3.md)。本页前两节保留阶段二的复现步骤。

阶段二主模型为 `stage2`，减半学习率对照为 `stage2-half`。两者均已完成训练和独立进程可用的适配器保存，并通过 lwx 的 HFGenerator 重载。先评主模型。对照仅用于 dev，不能进入最终三模型测试。阶段三等待 hyw 的数据交付。

## 直接加载已训练模型

使用本分支或标签 `lqr-stage2-v1`，从仓库根目录运行。示例环境为 Linux、Python 3.12、支持 BF16 的 NVIDIA GPU。已在单张 24 GiB RTX 3090 上运行。完整版本见 [环境清单](../reports/lqr/logs/environment.txt)，训练脚本用 PyTorch、Transformers 和 PEFT。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-train.txt
export HF_HOME="$PWD/private/hf-cache"
export HF_HUB_CACHE="$HF_HOME/hub"
python scripts/prepare_materials.py --with-base
python scripts/prepare_lqr.py --with-smoke
export HF_HUB_OFFLINE=1
python scripts/prepare_lqr.py --verify-only --with-smoke
```

[Release 适配器](https://github.com/weixiwency/fine-tune-LLM/releases/tag/lqr-stage2-v1) 以运行名命名。脚本下载至 `models/<运行名>/adapter_model.safetensors`，核对 Git 内相应 `reports/lqr/<运行名>/sha256.json`。已存在的不同文件会触发错误。省略 `--with-smoke` 只取两版正式模型。PEFT 自动生成的 README 保留原字节，实际版本由 adapter_config.json 及 configs 下的清单指定。

| 运行 | 资产 SHA256 | 记录 |
|---|---|---|
| stage2 | `d494772d339b093a3901ae9f3e49945c132bb98b67a2824e5df8b383f1426b3c` | [主实验](../reports/lqr/stage2/) |
| stage2-half | `bcef2f89581c46c8c9ba5e22ca90cd13f2814c319cd0deb07864569c8a58cbd6` | [对照](../reports/lqr/stage2-half/) |
| smoke | `802c97d5482e1bab2fa73c13e553cc1d79e767c0ad826734ce9603f71431edac` | [仅调试](../reports/lqr/smoke/) |

### 给 lwx 的 dev 命令

两组共用现有协议和评分器。默认目录必须未使用。请先回传主模型逐题结果供 hyw 分析。两组都完成后，最后一条命令核验模型、评测协议、数据与题号，并生成五类及总计对照表。

```bash
for run in stage2 stage2-half; do
  python -m evaluation run --split dev --model configs/$run.json \
    --protocol configs/protocol.json --questions private/course-dev/dev.questions.jsonl \
    --answers private/course-dev/dev.answers.jsonl --output results/$run/dev || exit 1
  python -m evaluation verify results/$run/dev || exit 1
done
python -m training.compare results/stage2/dev results/stage2-half/dev
```

### 从 Base 复训

前述 Base 准备完成后即可复训，无需下载已有适配器。每个新运行名只用一次，模型清单、适配器、训练记录分别写到 configs、models、reports/lqr。smoke 用前 8 条训练、前 4 条验证，其 data.json 记录全量预检，config.json 记录实际数量。正式训练每次重新加载相同 Base，使用独立的 LoRA，不接受旧适配器参数。数据检查、编码和打印首条样本发生在第一次反传前。

```bash
python -m training smoke --id smoke-repro
python -m training stage2 --id stage2-repro
python -m training stage2-half --id stage2-half-repro
RUN_HF_INTEGRATION=1 COURSE_DEV_QUESTIONS=private/course-dev/dev.questions.jsonl \
COURSE_DEV_ANSWERS=private/course-dev/dev.answers.jsonl SIMPLE363_CASES=private/simple_363_cases.json \
python -m unittest discover -s tests -v
```

### 阶段三入口

使用 hyw [PR #7 的交接材料](hyw-stage2-handoff.md)，在仓库根目录重建两版数据。交接 JSON 指定假设、重建命令、逐行来源清单及其哈希、训练文件及其哈希和行数。训练脚本只检查和读取，不执行交接文件中的命令。复训要用新 ID，以免覆盖发布的记录。

```bash
python scripts/hyw_stage3.py
python -m training.check_added
python -m training stage3 --handoff configs/hyw-main.json --id stage3-repro
python -m training stage3-ablation --handoff configs/hyw-ablation.json --id stage3-ablation-repro
```

两版自动继承主训练配置。对比每次 data.json 的长度与监督量、summary.json 的实际步数和开销。验证集不改。若任一序列超长程序直接终止，需记录处理方式后再重跑。

[报告训练段落](lqr-report.md) · [运行日志和版本](../reports/lqr/logs/) · [任务单 #2](https://github.com/weixiwency/fine-tune-LLM/issues/2)
