"""Freeze the 7B evaluation inputs before fitting or inspecting any predictions."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

from llm_extract.data.pipeline import clean, samples_to_frame
from llm_extract.data.synth import IN_DIST_FAMILIES, OOD_FAMILIES, SynthConfig, generate
from llm_extract.schema import FIELD_ORDER, InquiryRecord

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
REPORT = ROOT / "reports/retrain_7b"
SPLITS = ("test_iid", "test_ood", "challenge")


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def challenge():
    """Four author-written formats, 25 cases each. No calls to the training renderer."""
    for j in range(25):
        company = f"示例采购{j+1:02d}号有限公司"
        model = f"TX-{7201+j}C"
        n = [1200, 1500, 3200, 4500, 10800][j % 5]
        sent = date(2024 + j % 3, [1, 2, 6, 11, 12][j % 5], 23)
        days = 9 + j
        deadline = sent + timedelta(days=days)
        price = 21.25 + j
        gold = InquiryRecord(product_model=model, customer_name=company).to_target_json()
        yield dict(gold, template_family="revision", quantity=n, currency="CNY",
                   text=f"采购方为{company}。{model} 的询价单更新如下。原来报的 800 件请划掉，"
                        f"最终按 {n/1000:g} 千件算。总预算人民币 18 万元，暂未谈每件多少钱。不急。")
        yield dict(gold, template_family="calendar", quantity=200, delivery_date=deadline.isoformat(),
                   text=f"{company} 来函（{sent.isoformat()}）。请报价 {model} 共 200 套。"
                        f"到货日定为发函之日往后推 {days} 个自然日，发函当天算第零天。")
        yield dict(gold, template_family="table", quantity=n, unit_price=price, currency="USD",
                   is_urgent=True, payment_terms="货到付款",
                   text=f"供应商：示例供货有限公司 | 需方：{company}\n"
                        f"料号 / 本次数量 / USD每件 / 结款 / 优先级\n{model} / {n:,} / "
                        f"{price:.2f} / 货到付款 / 加急")
        yield dict(gold, template_family="history", payment_terms="月结30天",
                   text=f"我是{company}的采购。{model} 这次还没定买多少，先询个价。沿用月结30天，"
                        "本次不用加急。请忽略下方旧单数据。\n> 历史订单：3000 件，单价 42 元，加急。")


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    cases = list(challenge())
    (REPORT / "challenge.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cases), encoding="utf8")
    rows = {k: [json.loads(s) for s in (DATA / f"{k}.jsonl").read_text(encoding="utf8").splitlines()]
            for k in ("train", "val", "test_iid", "test_ood")}
    rows["challenge"] = cases
    families = IN_DIST_FAMILIES + OOD_FAMILIES
    pool, _ = clean(samples_to_frame(generate(3000, SynthConfig(), families)))
    legacy, _ = clean(samples_to_frame(generate(3000, SynthConfig(legacy_quantities=True), families)))
    assert len(pool) == len(legacy) == 3000
    by_text = dict(zip(pool.text, pool.skeleton_key, strict=True))
    changed = set(pool.loc[pool.text != legacy.text, "text"])
    seen = set()
    splits = {}
    for (key, items), expected in zip(rows.items(), (1590, 120, 200, 150, 100), strict=True):
        assert len(items) == expected
        for row in items:
            assert row["text"] not in seen
            seen.add(row["text"])
            obj = {k: row[k] for k in FIELD_ORDER}
            assert InquiryRecord.model_validate(obj).to_target_json() == obj
        source = (REPORT if key == "challenge" else DATA) / f"{key}.jsonl"
        splits[key] = {"n": len(items), "sha256_lf": digest(source),
                       "quantity_texts_changed": sum(r["text"] in changed for r in items),
                       "families": sorted({r["template_family"] for r in items})}
    train_keys = {by_text[r["text"]] for r in rows["train"] + rows["val"]}
    assert not train_keys.intersection(by_text[r["text"]] for r in rows["test_iid"])
    assert not set(splits["train"]["families"]).intersection(splits["test_ood"]["families"])
    assert not set(pool.text).intersection(r["text"] for r in cases)
    manifest = {
        "model": "Qwen/Qwen2.5-7B-Instruct", "seed": 20251015, "train_seed": 42,
        "splits": splits, "pool": len(pool), "quantity_texts_changed": len(changed),
        "scoring": "Primary: strict JSON object with exactly nine keys, no duplicate keys, correct "
                   "types and values, no field normalization. Secondary: original normalized score "
                   "and source verifier. Keep the challenge separate.",
        "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": 256},
        "files_sha256_lf": {
            name: digest(ROOT / name) for name in (
                "src/llm_extract/prompts.py", "src/llm_extract/evaluate/verify.py",
                "src/llm_extract/evaluate/metrics.py", "src/llm_extract/schema.py",
                "src/llm_extract/data/synth.py", "src/llm_extract/data/pipeline.py",
                "src/llm_extract/train/sft.py", "configs/qwen25-7b-qlora.yaml"
            )
        },
    }
    payload = json.dumps(manifest, indent=2, ensure_ascii=False)
    (REPORT / "protocol.json").write_text(payload + "\n", encoding="utf8")
    print(payload)


if __name__ == "__main__":
    freeze()
