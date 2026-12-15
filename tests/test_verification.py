"""Independent cases, including inputs outside the synthetic templates."""

import json
from pathlib import Path

import pytest

from llm_extract.data.synth import fmt_quantity
from llm_extract.evaluate.metrics import evaluate_one
from llm_extract.evaluate.replay import replay, score
from llm_extract.evaluate.verify import verify_output
from llm_extract.schema import InquiryRecord


def check(text, **fields):
    raw = json.dumps(fields)
    checked, edits = verify_output(text, raw)
    return json.loads(checked), edits


@pytest.mark.parametrize("source,expected", [
    ("上批拿了800件。本次数量为1.2千件。", 1200),
    ("数量：1,200 件", 1200),
    ("数量 1.25 万套，先报价", 12500),
    ("数量是 5千米。", 5000),
    ("数量 500支。\n> 数量 3千支。", 500),
])
def test_quantity(source, expected):
    result, edits = check(source, quantity=3, unit_price=None)
    assert result == {"quantity": expected, "unit_price": None}
    assert edits == {"quantity": {"before": 3, "after": expected}}


@pytest.mark.parametrize("source", [
    "上批数量 1千件。", "数量 1,20件", "数量 1.2件", "数量 100件。数量 2千件。",
    "数量 3千件。更正为 2千件。", "数量 100件或更多", "数量 1千件，另要 100件。",
    "订单号 20250101，单价 1千元。", "数量 500件，或 700 件。", "数量 0件",
    "数量 5千件，待定。", "上一轮沟通记录：数量 1千件。", "数量 2千件，后改成 3千件。",
])
def test_no_quantity_guess(source):
    assert check(source, quantity=30)[1] == {}


@pytest.mark.parametrize("source,expected", [
    ("发件日期是2024年2月27日，希望 2 天内能交货。", "2024-02-29"),
    ("发件日期：2025-12-31，要求1个自然天内到货。", "2026-01-01"),
    ("发件日期是 12/31，希望 2 天内能交货。（发件日期 2025-12-31）", "2026-01-02"),
    ("发件日期是 2025年2月23日，希望 22 天内能交货。", "2025-03-17"),
])
def test_calendar(source, expected):
    assert check(source, delivery_date="2025-02-31")[0]["delivery_date"] == expected


@pytest.mark.parametrize("source", [
    "发件日期是 12/31，希望 2 天内能交货。",
    "发件日期是 2025-02-29，希望 2 天内能交货。",
    "发件日期是 2025-03-01，希望 2 个工作日内能交货。",
    "发件日期是 2025-03-01，希望 2 天内能交货。交期为 3/23。",
    "发件日期是 2025-03-01，希望 2 天内能交货。（发件日期 2024年3月1日）",
    "发件日期是 2025-03-01，希望 2 天内能交货。另有一批 3/5 到货。",
    "发件日期是 3/1，希望 3 天内交货。（以下为对方原邮件）发件日期 2025-03-01",
])
def test_no_calendar_guess(source):
    assert not check(source, delivery_date="2025-01-01")[1]


def test_keep_originals():
    for raw in ("", "bad", "[]", '{"quantity":null}', '{"quantity":true}', '{"quantity":"12"}'):
        assert verify_output("数量 500件。", raw) == (raw, {})


def test_schema_requires_valid_calendar_and_all_fields():
    gold = InquiryRecord(product_model="AB").to_target_json()
    for pred in (dict(gold, delivery_date="2025-02-29"), {"product_model": "AB"}):
        rec = evaluate_one(0, json.dumps(pred), gold)
        assert rec.json_ok and not rec.schema_ok and not rec.exact_match


def test_thousands_are_lossless():
    from random import Random

    for n in (1000, 1200, 1500, 1234, 50000):
        for seed in range(100):
            rendered = fmt_quantity(Random(seed), n, "件")
            assert check(f"数量 {rendered}", quantity=1)[0]["quantity"] == n


def test_replay_fails_on_misalignment():
    gold = InquiryRecord(product_model="AB").to_target_json()
    sample = dict(gold, text="AB", template_family="email")
    row = dict(idx=0, template_family="email", gold=gold, raw_output=json.dumps(gold))
    for rows in ([], [dict(row, idx=1)], [dict(row, gold={})], [dict(row, template_family="im")]):
        with pytest.raises(ValueError):
            score([sample], rows)


def test_replay_matches_committed_evidence():
    report = Path(__file__).resolve().parents[1] / "reports" / "replay.json"
    assert replay() == json.loads(report.read_text(encoding="utf8"))
