# 中文采购询价抽取 | QLoRA for Chinese procurement inquiries

输入一段询价，提取九个字段。项目包含指令数据构建、单卡微调、逐条评测和可选的原文校验。

**2026-12-16 · 修复数据后重新训练 7B** · [中英报告和复现步骤](reports/retrain_7b/README.md) · [训练记录](reports/retrain_7b/training.json) · [逐组指标](reports/retrain_7b/metrics.json)

在单张 RTX 5060 Laptop 8 GB 上，用 1,590 条合成询价微调 Qwen2.5-7B-Instruct 两轮，PyTorch 峰值显存分配量为 7.113 GiB。比较同一批 350 条合成测试样本，原始 JSON 九项全对的从 **63 条增至 330 条**。用原文重算交期后，微调模型再多答对 8 条。另设的 100 条挑战题中，微调后答对 67 条，25 条旧订单引用都出现了单价误填。

On the same 350 synthetic inquiries, raw nine-field accuracy rose from **18.0% to 94.3%** with a fresh 7B QLoRA adapter. On a separate four-template challenge it rose from 50/100 to 67/100, with regressions on every historical quotation. Production accuracy remains unknown. Run `python scripts/check_7b_results.py` to audit all 900 saved answers without packages, a GPU or weights.

[历史回放 / Previous replay](reports/REPLAY.md) · 第 2、7 节保留旧实验背景。本次重训环境、耗时和严格评分以[新报告](reports/retrain_7b/README.md)为准。

## 1. 任务定义

**输入**：一段中文 B2B 采购询价文本（邮件 / 微信聊天 / 电话记录 / 询价单，共 6 种文体）
**输出**：9 个字段的 JSON

```json
{
  "customer_name": "深圳宏昌精密五金有限公司",
  "product_model": "HX-1234",
  "quantity": 1000,
  "unit_price": 25.5,
  "currency": "CNY",
  "delivery_date": "2025-06-01",
  "payment_terms": "30%定金+70%尾款",
  "is_urgent": true,
  "contact_phone": "13800138000"
}
```

**为什么选这个任务**（而不是"情感分类"这类玩具任务）：

| 难点 | 具体表现 | 考察模型什么能力 |
| :--- | :--- | :--- |
| 多实体混淆 | 正文里同时出现**收件方**公司、**客户**公司、**第三方**公司 | 角色识别，不是见名就抽 |
| 型号 vs 单号 | `HX-1234`（型号）与 `PO20250315-07`（订单号）形似 | 语义区分而非正则匹配 |
| 中文数量词 | 「1.2万台」「3千件」「1,200 台」都要归一到整数 | 语言理解 + 归一化 |
| 只给总价 | 有总价但没单价 → **必须输出 null**，不能拿总价除以数量蒙 | **抑制幻觉** |
| 相对日期 | "发件日期 3/15，希望 30 天内交货" → 要算出 `2025-04-14` | 多步推理 |
| 口语化付款条件 | "先打三成定金，货到再付七成" → `30%定金+70%尾款` | 表达归一化到枚举 |
| 否定陷阱 | "不着急"、"非加急" → `is_urgent: false` | 否定语义 |
| 干扰号码 | 传真号、总机分机号 vs 手机号 | 细粒度实体区分 |

---

## 2. 早期 WSL 实验的硬件与选型记录

本机实测（`venv/bin/python scripts/check_env.py` 可一键复现）：

| 项 | 配置 |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 5060 Laptop，**8 GB** 显存，Blackwell / `sm_120` |
| CPU / 内存 | AMD Ryzen 9 9955HX 16C32T / 19 GB |
| 系统 | WSL2 Ubuntu 24.04，驱动 596.13 / CUDA 13.2 |

**选型结论**：



| 模型 | 方案 | **实测**训练峰值 | 是否采用 |
| :--- | :--- | :--- | :--- |
| Qwen2.5-0.5B-Instruct | LoRA bf16 | 3.60 GiB | 冒烟测试 |
| **Qwen2.5-1.5B-Instruct** | **LoRA bf16，不量化** | **5.41 GiB** | ✅ 主对照（无量化误差，对比最干净） |
| **Qwen2.5-7B-Instruct** | **QLoRA NF4 4bit** | **7.16 GiB** | 完整训练峰值，单步探测为 6.04 GiB |
| Qwen2.5-14B / 32B | — | >8 GB | ❌ 显存不足 |

> **为什么是 Qwen2.5**：中文能力在同尺寸开源模型里第一梯队；0.5B/1.5B/7B 同一家族
> 便于做尺寸对比；`Instruct` 版本自带 chat template，SFT 不需要额外对齐模板。
>
> **为什么 1.5B 不量化**：LoRA 对比实验里，量化误差会混进"微调带来的收益"里，
> 主对照用 bf16 可以把变量控制到只剩"有没有微调"。
> **7B 走 QLoRA** 则是为了验证「单张 8 GB 消费级显卡也能微调 7B」这一可行性边界
> —— 训练了 **40,370,176** 个参数。

### 2.1 8 GB 显存训 7B 的三个关键优化

**官方推荐写法在 8 GB 卡上跑不动**，必须做三件事（详见 `reports/EXPERIMENT_REPORT.md` 第四节）：

| # | 优化 | 效果 | 原理 |
| :--- | :--- | :--- | :--- |
| 1 | `fp32_upcast_non_quantized: false` | 常驻 7.38 → **5.34 GiB** | `prepare_model_for_kbit_training` 会把 `embed_tokens`/`lm_head` 升到 fp32；7B 的 `tie_word_embeddings=False` 使两者互不共享，各 152064×3584，升级后合计多占 **2.04 GB** |
| 2 | `logits_to_keep: true` | 峰值降 **58%** | lm_head 输出 `[B, T, 151936]`，而答案只有约 80 token，90% 以上 logits 算完即弃；只对答案位置投影。**与完整计算数学等价**（loss 相对差 9.4e-08） |
| 3 | `bs=1` + 梯度累积 16 + 梯度检查点 + `paged_adamw_8bit` | 撑住 7B | 优化器状态分页到内存 |

> ⚠️ **优化 1 不做的话不会报 OOM**：WSL 允许显存超售，溢出到主机内存的表现是
> 「能跑，但 110 秒/步」。必须用 `scripts/probe_vram.py` 实测才能发现。
>
> ⚠️ **优化 2 有个容易写错的地方**：右侧 padding 使答案不在序列末尾，
> 若照搬「labels 左移后取末尾 k 个」会整体错位 —— loss 照样下降、训练照样收敛，
> 但学的是错位一环的标签。正确公式为 `k = T - min(first_sup) + 1`。

---

## 3. 环境安装

使用 `uv`（Python 3.12）：

```bash
cd projects/llm-lora-extraction
uv venv venv --python 3.12

# ① PyTorch 必须走 cu128 专用索引：RTX 50 系是 sm_120，
#    默认 PyPI 轮子不含该架构内核，装了会报 "no kernel image is available"
uv pip install --python venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 -r requirements-torch.txt

# ② 其余依赖走 PyPI
uv pip install --python venv/bin/python -r requirements.txt

# ③ 把本项目装成可编辑包（src 布局）
uv pip install --python venv/bin/python -e . --no-deps

# ④ 自检
venv/bin/python scripts/check_env.py
```

---

## 4. 旧版对照流程

本次 7B 对照使用本地 7B 分词器和单独的生成脚本，见[重训步骤](reports/retrain_7b/README.md)。下方命令适用于旧版流程。

```bash
# 1) 合成 + 清洗 + 切分（默认 3000 条，产出 train/val/test_iid/test_ood）
venv/bin/python -m llm_extract.data.pipeline --n 3000 --max-tokens 832 --tokenizer Qwen/Qwen2.5-1.5B-Instruct

# 2) 冒烟测试：60 步跑通全链路
venv/bin/python -m llm_extract.train.sft --config configs/smoke.yaml --max-steps 60

# 3) 正式训练
venv/bin/python -m llm_extract.train.sft --config configs/qwen25-1.5b-lora.yaml   # LoRA  bf16
venv/bin/python -m llm_extract.train.sft --config configs/qwen25-7b-qlora.yaml    # QLoRA NF4

# 4) 评测并分别报告原始与校验后结果，保留历史存档
bash scripts/run_all_experiments.sh 1.5b
bash scripts/run_all_experiments.sh 7b-eval
bash scripts/run_all_experiments.sh report

# 5) 无需权重即可复核历史预测
venv/bin/python -m llm_extract.evaluate.replay --out outputs/replay.json

# 6) 测试
venv/bin/python -m pytest tests/ -v
```

---

## 5. 目录结构

```
llm-lora-extraction/
├── configs/                     # 训练配置（YAML，dataclass 校验未知字段）
│   ├── smoke.yaml               #   冒烟测试
│   ├── qwen25-1.5b-lora.yaml    #   主力 A：bf16 LoRA
│   └── qwen25-7b-qlora.yaml     #   主力 B：NF4 QLoRA
├── src/llm_extract/
│   ├── schema.py                # 抽取 schema + 字段元信息（单一事实来源）
│   ├── prompts.py               # 训练/评测共用的 prompt 模板
│   ├── data/
│   │   ├── synth.py             # 可控数据合成器（模板族 + 槽位 + 干扰项）
│   │   └── pipeline.py          # pandas 清洗 / token 统计 / 严格切分
│   ├── train/sft.py             # SFT（手写 label mask，不依赖 trl）
│   └── evaluate/
│       ├── metrics.py           # 指标定义
│       └── run_eval.py          # 批量推理 + 评测
├── scripts/
│   ├── check_env.py             # 环境自检 + 选型建议
│   └── make_report.py           # 汇总成 RESULTS.md
├── tests/                       # 单元测试
└── reports/                     # 数据集统计、指标汇总、最终报告
```

---

## 6. 关键设计决策

### 6.1 数据：为什么是"合成"而不是"标注"

- 真实业务文本涉及客户隐私，无法公开；纯手工标注 1500 条的成本又太高。
- 采用**模板化合成 + 槽位随机**：先定义 6 个文本模板族（正式邮件 / 微信聊天 /
  编号列表 / 电话记录 / 邮件回复 / 无格式混排），再往槽位里填随机值。
- 加入上批订单、第三方公司、传真和报价有效期，观察模型能否区分当前采购需求和干扰信息。
- 可空字段按设定比例注入缺失，使得**幻觉率**成为可测量指标：
  模型必须学会说"不知道"，而不是编一个看起来合理的值。

### 6.2 切分：为什么必须做 OOD

只做随机切分会有两个问题：

1. **同骨架泄漏**：同一模板骨架的样本被分到训练集和测试集两边，
   测试集本质上是"训练集见过的句式"，指标虚高。
   → 用 `skeleton_key`（子句模板 id 组合）隔离同类测试与训练、验证数据。训练与验证之间允许共享骨架。
2. **测不出泛化**：随机切分无法回答"换个说法还能不能抽对"。
   → 单独留出 **2 个模板族（电话记录、邮件回复）完全不进训练集**作为 OOD 测试集。

留出文体优先取长文本，单凭两组分差无法分离文体和长度的影响。

### 6.3 训练：手写 label mask 而不是直接用 SFTTrainer

`trl.SFTTrainer` 在 0.13 → 0.29 之间把 `tokenizer=` / `processing_class=`、
`dataset_text_field` / `max_seq_length` 反复改名，锁版本会牺牲可复现性。
本项目直接用 `transformers.Trainer` + 手写 collator，换来的是 **SFT 的核心细节完全可见**：

```
input_ids:  <|im_start|>system ... <|im_start|>user ... <|im_start|>assistant {"customer_name":...
labels:     -100 -100 -100 ... -100 -100 -100 ... -100 -100 -100      {"customer_name":...
            └──────────── prompt 段不计 loss ────────────┘            └── 只对答案算 loss ──┘
```

**只对答案算 loss，不对题目算 loss** —— 这是 SFT 与"继续预训练"的本质区别，
也是本项目在实现上最容易出错的地方。

### 6.4 QLoRA 与解码

7B 在 8 GB 显卡上使用 NF4、分页优化器和非重入梯度检查点。低显存配置跳过非量化层整体升精度的步骤。评测关闭采样，固定提示和贪心解码。解码过程仍可能受到硬件和算子差异的影响。

### 6.5 指标

| 指标 | 为什么需要它 |
| :--- | :--- |
| JSON 合法率 | 下游要 `json.loads()`，格式不对等于不可用 |
| Schema 合规率 | 枚举越界、多余字段同样是生产事故 |
| 字段级准确率 | 定位到具体是哪个字段不行 |
| 全字段准确率 | 最严苛：9 个字段全对才算对 |
| **幻觉率** | 标注为 null 却编出值——**比漏抽危险得多** |
| 漏抽率 | 标注有值却输出 null |
| 枚举错分方向 | 看错误是"系统性"还是"随机"的 |

---

## 7. 原始实验结果 | Archived model results

完整表格见 [`reports/RESULTS.md`](reports/RESULTS.md)（由 `scripts/make_report.py` 自动生成），
分析与工程记录见 [`reports/EXPERIMENT_REPORT.md`](reports/EXPERIMENT_REPORT.md)。

**全字段准确率（9 个字段全对且格式合规）**：

| 模型 | 测试集 | 基座零样本 | **微调后** | 提升 |
| :--- | :--- | ---: | ---: | ---: |
| Qwen2.5-1.5B | IID | 12.5% | **87.5%** | +75.0 pp |
| Qwen2.5-1.5B | OOD | 7.3% | **80.7%** | +73.3 pp |
| **Qwen2.5-7B** | IID | 22.5% | **93.0%** | +70.5 pp |
| **Qwen2.5-7B** | OOD | 15.3% | **91.3%** | +76.0 pp |

**结果解读**

1. 7B 基座在同类样本中漏掉了 146 个已给单价中的 114 个，微调后为 0 个。两组共 364 个标注为空的字段中，基座误填 6 次，微调后观察到 0 次。两类错误分开统计。
2. 7B 微调模型在同类与留出文体上的整条正确率相差约 1.7 个百分点。两组共用合成器，仍需真实业务数据验证。
3. 旧评分允许不可能的日历日期。更严格的日期校验使微调 7B 的同类结构合规率变为 99.0%，整条正确率仍为 93.0%。

**剩余短板**（如实记录，非微调可轻易解决）：

| 字段 | 错误率(IID/OOD) | 表现 |
| :--- | ---: | :--- |
| 交付日期 | 5.0% / 6.0% | 「发件日期 10/26，希望 72 天内交货」跨月运算错 12~20 天 |
| 数量 | 2.0% / 2.7% | 「1千件」换算不稳，旧合成器还将部分 1200 和 1500 写成 1 千 |

**成本**：

| 实验 | 方案 | 可训练参数 | 占比 | 峰值显存 | 训练耗时 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | LoRA (bf16) | 18.5 M | 1.182% | 5.41 GiB | 32.7 min |
| **Qwen2.5-7B** | **QLoRA (NF4)** | 40.4 M | 见注 | **7.16 GiB** | 108.1 min |

---

> 注：历史 7B 日志直接统计了打包后的 4 位张量元素数，比例分母与逻辑参数量不同。新版改用 PEFT 接口。

## 8. 局限性

- 训练数据是**合成**的，分布与真实业务文本有差距；真实场景需要少量真实样本做校准。
- 只做了 **LoRA / QLoRA**，没有做全参微调对比（8 GB 显存做不了 7B 全参）。
- 评测集同样是合成的，指标绝对值不代表线上表现；**但基座与微调后的相对差异是可信的**，
  因为两者面对的是完全相同的输入。
- 未做量化部署（GPTQ/AWQ）与推理加速（vLLM）对比，属于后续工作。
