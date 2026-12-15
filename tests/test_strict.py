import json

import pytest

from llm_extract.evaluate.strict import audit, strict_fields
from llm_extract.schema import InquiryRecord

GOLD = InquiryRecord(product_model="AB-1", quantity=1, unit_price=12).to_target_json()
RAW = json.dumps(GOLD)


def test_json_object_order_and_numbers():
    assert strict_fields(json.dumps(dict(reversed(list(GOLD.items())))), GOLD)[1]
    assert strict_fields(json.dumps(dict(GOLD, unit_price=12)), GOLD)[1]


@pytest.mark.parametrize("bad", [
    f"~~~{RAW}~~~", f"Answer: {RAW}", RAW[:-1] + ', "quantity": 1}', "{}", "null",
    json.dumps(dict(GOLD, quantity=True)), json.dumps(dict(GOLD, quantity=1.0)),
    json.dumps(dict(GOLD, is_urgent=0)), json.dumps(dict(GOLD, unit_price="12")),
    json.dumps(dict(GOLD, product_model="AB1")), json.dumps(dict(GOLD, extra=None)),
    json.dumps({k: v for k, v in GOLD.items() if k != "payment_terms"}),
])
def test_no_silent_repair(bad):
    assert not strict_fields(bad, GOLD)[1]


def test_raw_and_checked_do_not_mix():
    row = {"gold": GOLD, "text": "数量 1件。", "template_family": "test",
           "raw_output": json.dumps(dict(GOLD, quantity=2))}
    summary, details = audit([row])
    assert summary["raw"]["strict_hits"] == 0
    assert summary["verified"]["strict_hits"] == 1
    assert summary["fixed"] == [0] and not summary["regressed"]
    assert details[0]["changes"]["quantity"]["before"] == 2
    assert json.loads(row["raw_output"])["quantity"] == 2
