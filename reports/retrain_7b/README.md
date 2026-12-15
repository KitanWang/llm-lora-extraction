# 修复数据后的 7B 重训与评测 | 7B QLoRA retraining

2026-12-16 · [训练前的版本 f1a7da3](https://github.com/KitanWang/llm-lora-extraction/commit/f1a7da3f5d6a0f04d0452b226256dd929aaad1bb) · [固定的测试约定](protocol.json) · [训练日志](training.json) · [详细指标](metrics.json) · [English](#english)

## 结果

在同一批合成询价上，比较 Qwen2.5-7B-Instruct 加载新适配器前后的原始答案。两边都用 4 位 NF4、同一提示、贪心解码，每批 4 条，最多生成 256 个 token。每行链接指向对应的原文、标签和逐条生成结果。文件中 `idx` 从 0 开始。

| 测试范围 | 基座 | 微调后 | 基座加校验 | 微调加校验 |
| --- | ---: | ---: | ---: | ---: |
| 同类文体，句子组合留出 | [42/200](base_test_iid.jsonl) | [191/200](qlora_test_iid.jsonl) | 46/200 | 194/200 |
| 电话记录与邮件回复，整类留出 | [21/150](base_test_ood.jsonl) | [139/150](qlora_test_ood.jsonl) | 26/150 | 144/150 |
| **主测试合计** | **63/350 (18.0%)** | **330/350 (94.3%)** | 72/350 | 338/350 |
| 新格式挑战，单独计分 | [50/100](base_challenge.jsonl) | [67/100](qlora_challenge.jsonl) | 50/100 | 67/100 |

主指标要求回答直接解析成一个 JSON 对象，九个键齐全且不重复，不接受额外键或解释。顺序不限，类型和值都要正确，单价允许 12 与 12.0 等值。各组的 `raw.strict_hits` 为原始成绩，`verified.strict_hits` 为原文校验后成绩。宽松归一化分数另存于 `normalized_hits`。

- 主测试的 700 条回答都能解析成 JSON。逐题比较，267 条从错变对，0 条从全对变错。239 条有单价的询价中，基座漏抽了 187 条，微调后没有漏抽。367 个应为空的字段中，误填次数从 6 降到 0。
- 微调后的 20 条错误中，19 条交期错误，1 条漏掉采购方。[原文校验](../../src/llm_extract/evaluate/verify.py)修正 8 条交期，未观察到整条回退。例见[同类第 144 行](qlora_test_iid.jsonl#L144)，2025 年 2 月 23 日往后 22 天应为 3 月 17 日，模型提前了一天。
- [挑战题](challenge.jsonl)使用四套另写的模板，每套 25 条。数量改口两边均对 25 条，美元表格从 0 到 25 条，相对日期从 0 到 17 条，历史引用从 25 到 0 条。共新增 42 条正确、损失 25 条。对比[基座](base_challenge.jsonl#L4)与[微调后](qlora_challenge.jsonl#L4)，后者把旧单的 42 元当成了当前单价。校验器只处理数量和交期，未改变挑战结果。

## 数据与训练

[生成器](../../src/llm_extract/data/synth.py)旧版整除会把 1,500 件写成 1 千件。[数据流程](../../src/llm_extract/data/pipeline.py)按种子 20251015 重建数据。3,628 条中按长度、全文重复和近重复分别去掉 156、255 和 217 条，清洗后 3,000 条中有 47 条数量表述发生变化，其中 31 条进入训练集。

训练 1,590 条，验证 120 条，主测试 350 条。受分组留出和抽取上限影响，余下 940 条未使用。训练与验证允许共享句子骨架，同类测试与二者隔离。留出文体优先取长文本。主测试来自同一合成器，开发中已接触过同类错例。挑战集只有四种写法，组内高度相关。所有数字来自一次离线实验，无法单独量化数据修复的贡献，也无法推断生产环境的正确率。

[训练配置](../../configs/qwen25-7b-qlora.yaml)使用秩 16、alpha 32、dropout 0.05，覆盖注意力和前馈的七个投影。单卡 RTX 5060 Laptop 8 GB，微批量 1，累积 16 次，训练种子 42。训练序列最长 810，限制为 832。实际精度以 [training.json](training.json) 记录为准，量化层计算用 BF16，嵌入和输出层 FP16，适配器参数 FP32。可训练参数 40,370,176，占 PEFT 统计的逻辑参数总量约 0.5273%。

两轮共 200 步，验证损失分别为 0.004351 和 0.002892。Trainer 计时 33,631 秒，另计推理耗时。PyTorch 峰值分配量 7.113 GiB，来自 `torch.cuda.max_memory_allocated()`，系统总占用另计。每份预测旁的同名 JSON 保存生成参数、耗时、峰值和文件摘要。模型和适配器权重仅保留在本地。

## English

We trained a fresh Qwen2.5-7B-Instruct adapter on 1,590 synthetic inquiries after correcting fractional quantities. Training ran for two epochs (200 updates) on one 8 GB RTX 5060 Laptop GPU. Peak PyTorch allocation reached 7.113 GiB. The [training record](training.json) includes software versions, validation loss and SHA-256 hashes of the local model files and adapter.

Under identical NF4 and greedy decoding settings, the base model got 63/350 records exactly right and the adapted model got 330/350. A record must contain exactly nine unique JSON keys with correct types and values. A separate source check corrected eight delivery dates. The two held-out formats share a generator with training and favor longer examples.

On four additional synthetic layouts, the adapter gained 42 cases and lost 25, moving from 50 to 67 correct out of 100. Every loss involved copying a historical price. Cases within each layout are correlated. This single run measures neither production accuracy nor the isolated effect of the data fix.

## 复核与复现 | Reproduction

在项目根目录用 Python 3.12 复核 900 条原始答案，无需第三方包、模型或 GPU。此检查能核实输入、输出、逐题变化与汇总的一致性。训练耗时和显存以归档日志为依据。

From the repository root, audit all 900 generations with the Python standard library. This checks input and output integrity and recomputes primary scores and paired transitions. Runtime and memory figures come from the training log.

```powershell
python scripts/check_7b_results.py
```

如需重算所有辅助指标，在项目虚拟环境安装基础依赖并运行以下命令。第二个脚本会重写指标文件。

For the full scoring pipeline, install the project in a local environment. The scoring command rewrites the metrics file.

```powershell
uv venv venv --python 3.12
uv pip install --python venv/Scripts/python.exe -e .
venv/Scripts/python.exe scripts/benchmark_7b.py score
```

重训请在独立目录展开训练前版本，避免沿用已保存的预测。将 ModelScope 的 `Qwen/Qwen2.5-7B-Instruct` 文件放入新目录下的 `models/Qwen2.5-7B-Instruct`，按训练日志核对文件摘要。下列命令适用于 Windows PowerShell 和 CUDA 12.8 版 PyTorch。不同设备和算子可能改变输出。

For a new training run, export the pre-run commit into a fresh directory so the runner cannot reuse published generations. Put the ModelScope snapshot of `Qwen/Qwen2.5-7B-Instruct` under `models/Qwen2.5-7B-Instruct` there. Compare the files with the hashes in the original training record. These commands target Windows and PyTorch with CUDA 12.8. Outputs can vary across devices and kernels.

```powershell
$dest = New-Item -ItemType Directory -Path ../llm-lora-reproduction -ErrorAction Stop
git archive --format=zip --output="$dest/source.zip" f1a7da3
Expand-Archive "$dest/source.zip" -DestinationPath $dest
Copy-Item scripts/run_7b.ps1 "$dest/scripts/"
Copy-Item reports/retrain_7b/requirements.txt "$dest/requirements-run.txt"
Set-Location $dest
uv venv venv --python 3.12
$py = 'venv/Scripts/python.exe'
uv pip install --python $py --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128
uv pip install --python $py -r requirements-run.txt
uv pip install --python $py --no-deps -e .
# Place the local model files before running the data pipeline.
$env:PYTHONUTF8 = '1'
& $py -m llm_extract.data.pipeline --n 3000 --seed 20251015 --tokenizer models/Qwen2.5-7B-Instruct --max-tokens 832
& ./scripts/run_7b.ps1
```
