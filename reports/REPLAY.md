# 采购询价抽取复核 | Procurement extraction audit

> 历史预测回放。修复数据后重新训练及生成的结果见[新报告](retrain_7b/README.md)。
> Archived replay. See the [fresh 7B experiment](retrain_7b/README.md) for new predictions.

2026-12-15 · Qwen2.5-Instruct · [原始训练日志](train_metrics_7b-qlora.json) · [逐条改动和错误索引](replay.json) · [独立检查](checks.json)

## 哪些结果来自微调 | Model and pipeline results

在 350 条合成询价中，7B 基座答对 68 条，7B 微调后答对 323 条。用原文复核已有模型输出后，答对 337 条。下表以整条为单位，要求九个键齐全、通过结构校验并且各字段按项目归一化规则匹配。所有行使用相同的原文和标签。

The December run rescored saved predictions from commit `7d1d957`. It did not retrain the 7B model or run fresh generation. Rules were developed after inspecting errors. These are retrospective results on a synthetic benchmark. They do not estimate production accuracy.

| 模型 Model | 同类原始 Raw / 200 | 同类校验 Checked / 200 | 未见文体原始 Raw / 150 | 未见文体校验 Checked / 150 |
| --- | ---: | ---: | ---: | ---: |
| 1.5B base | 25 | 31 | 11 | 18 |
| 1.5B LoRA | 175 | 181 | 121 | 136 |
| 7B base, NF4 | 45 | 49 | 23 | 29 |
| 7B QLoRA | 186 | 192 | 137 | 145 |

- **7B QLoRA** 的原始结果为 93.0% 和 91.3%，校验后为 96.0% 和 96.7%。按样本数合并，92.3% 提升至 96.3%。8 条数量和 7 条交期得到纠正，另有 1 条由对变错。原模型在 364 个标注为空的位置中没有填入非空值，这个统计不包含非空值之间的误判。
- **例子**。同类索引 143 的发件日是 2025 年 2 月 23 日，22 个自然日后为 3 月 17 日，模型输出为 3 月 16 日。同类索引 66 写着“数量 1 千只”，历史标签却是 1,500。校验将预测改成 1,000，仍按原标签扣分。最后的 13 条错例包含 12 条交期和这条数量冲突。
- **日历检查**。旧评分只检验日期格式，允许 2025-02-29 和 2025-02-31。新评分使微调模型的同类结构合规数降至 198/200，整条正确数不变。解析器允许从围栏和说明中提取对象，字段有归一化和类型转换，不能据此声称原始字符串都严格符合 JSON Schema。

The rules fixed 15 records and introduced one mismatch against the original labels. The verifier sees only source text and generated output. It skips absent values, needs an explicit year for relative date arithmetic and ignores quoted history. Multiple items, revisions and working-day calendars need additional handling. Raw and checked scores are kept separately.

## 原始实验与新版数据 | Reproducibility

- 数据种子 20251015。清洗后 3,000 条，训练 1,590 条、验证 120 条、同类测试 200 条、未见文体测试 150 条。测试集限额和分组留出使 940 条未被选入。验证集从训练候选池随机抽取。同类测试按子句骨架留出，未见文体从电话记录及邮件回复中选取长样本。
- 旧预测没有保存正文。按旧合成器生成的清洗池中，文体与产品型号的组合唯一。用它恢复[行号](replay_indices.json)，再核对四种输出各自的序号、文体、九项标签及文本池 SHA-256。独立复查了同类 200 条索引和未见文体 150 个长度排名。旧版在 696 token 处有并列，新版稳定排序会替换其中两条。回放始终使用存档对应行号。
- 新版修复千位表达截断，3,000 条中 47 条正文改变，标签保持不变。训练和预处理共用包含对话模板与 EOS 的编码路径。用 Qwen2.5-1.5B-Instruct 分词器复核，最长训练样本 810 token，768 会排除 4 条，832 全部容纳。旧版统计见 [dataset_stats.md](dataset_stats.md)，新版统计写入输出目录。
- 原始 7B 训练耗时 6,486.56 秒，峰值分配量 7.161 GiB，6.04 GiB 来自单步探测。40,370,176 个可训练参数可直接从日志核对。旧分母按打包后的张量计数，0.919% 不宜当作逻辑参数占比。新版训练优先使用 PEFT 的逻辑参数计数接口。

The manifest pins original rows even when tied lengths lead to different sort orders. The revised training pipeline preserves fractional thousands and rejects incomplete answers. A small, randomly initialised Qwen2 with LoRA on CPU verifies loss and gradient equivalence for right-padded batches. This test does not establish GPU memory or accuracy for a retrained 7B model.

## 新种子测试 | Independent rule probes

使用种子 17、73、20261215 各生成 3,000 条新文本。向校验器提供故意错误的占位值，以观察候选值和覆盖范围。数量覆盖 7,310/8,070 个有值位置，日期覆盖 1,371/7,460 个有值位置。所有触发的候选值都与对应合成标签一致。未触发的值仍需模型处理。

The 9,000 probes exercise the rules on new draws from the same generator. They use sentinel values instead of model inference. Coverage is lower for delivery dates because the verifier only computes explicit relative deadlines with a reliable year. Freeze the rules before evaluating on a separate, de-identified customer sample.

## 复现 | Reproduce

Windows PowerShell，项目根目录。第一组命令只需基础依赖，无需模型权重。The first block requires no model weights.

```powershell
uv venv venv --python 3.12
$py = ".\venv\Scripts\python.exe"
uv pip install --python $py -e . pytest
& $py -m llm_extract.evaluate.replay --out outputs/replay.json
& $py -m pytest tests/test_verification.py
```

以下命令用于 CPU 复核，需本地分词器文件。训练 GPU 环境另见 README。For CPU verification, put the tokenizer files in the indicated model directory. The GPU training environment is documented in the README.

```powershell
uv pip install --python $py torch==2.9.1 transformers==4.57.6 peft==0.18.1 datasets==5.0.1 accelerate==1.16.0
& $py -m llm_extract.data.pipeline --tokenizer models/Qwen2.5-1.5B-Instruct --max-tokens 832
& $py scripts/check_evidence.py --out outputs/checks.json
& $py -m pytest -ra
```

新增推理时给 `llm_extract.evaluate.run_eval` 传入 `--verify`，原始输出与校验结果分别保存在 `raw_output` 和 `verified_output`，修改前后的值见 `changes`。批量运行脚本将新结果写到 `outputs/eval_v2`。Use separate paths for fresh runs to preserve archived predictions. The verifier is opt-in for individual inference runs.
