"""Conservative, opt-in checks for single-item procurement inquiries."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from decimal import Decimal

from llm_extract.evaluate.metrics import extract_json_object

# Only accept a direct, single current quantity, never a standalone count in history.
_AMOUNT = re.compile(
    r"(?:^|[。！？\n：:，,、])\s*(?:\d+\.\s*)?(?:本次|本批|这次|采购)?数量\s*"
    r"(?:是|为|[:：])?\s*(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<scale>[千万]?)\s*[台件套个只箱支米](?=\s*(?:[，,。；;\n]|$))"
)
_DATE = r"(?:\d{4}年\d{1,2}月\d{1,2}[日号]|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}月\d{1,2}[日号]|\d{1,2}/\d{1,2})"
_RELATIVE = re.compile(
    rf"发件日期(?:是|为|[：:])?\s*({_DATE})\s*[，,。]\s*(?:希望|要求)?\s*"
    r"(\d{1,3})\s*(?:个?自然)?天内(?:能|完成)?(?:交货|到货|交付)(?=[。！；，,\s]|$)"
)
_SENT = re.compile(rf"发件日期(?:是|为|[：:])?\s*({_DATE})")
_QUOTE = re.compile(r"以下为对方原邮件|历史邮件|上一轮沟通|转发的原邮件|(?m:^\s*>)")


def relative_delivery(text: str) -> str | None:
    """Require one delivery clause and an explicit, consistent send year."""
    matches = _RELATIVE.findall(text)
    if len(matches) != 1:
        return None
    other = _RELATIVE.sub("", text)
    if re.search(r"交货|到货|交付(?!稳定性)|交期\s*(?:[：:为是\d]|不得|不晚于)", other):
        return None
    _, days = matches[0]
    parts = [tuple(map(int, re.findall(r"\d+", s))) for s in _SENT.findall(text)]
    dates = {p for p in parts if len(p) == 3}
    if len(dates) != 1 or len({p[-2:] for p in parts}) != 1:
        return None
    try:
        sent = date(*dates.pop())
        return (sent + timedelta(days=int(days))).isoformat()
    except (ValueError, OverflowError):
        return None


def current_quantity(text: str) -> int | None:
    matches = list(_AMOUNT.finditer(text))
    if len(matches) != 1 or text.count("数量") != 1:
        return None
    if re.search(r"(?:另[要需加购]|追加|再[加要买]|还[要需]|增加|减少|改成|实际要|或者|或\s*\d)", text):
        return None
    match = matches[0]
    number = match["num"].replace(",", "")
    if len(number) > 16:
        return None
    amount = Decimal(number) * {"": 1, "千": 1000, "万": 10000}[match["scale"]]
    if amount > 0 and amount == amount.to_integral_value():
        return int(amount)
    return None


def verify_output(text: str, raw: str) -> tuple[str, dict]:
    """Never read labels, infer a missing field or change the original record."""
    obj = extract_json_object(raw)
    if not obj:
        return raw, {}
    current = _QUOTE.split(text, maxsplit=1)[0]
    if re.search(r"改为|更正|取消|作废|调整为|暂定|待定|不确定|以.+为准", current):
        return raw, {}
    changes = {}
    for key, parser in (("delivery_date", relative_delivery), ("quantity", current_quantity)):
        old = obj.get(key)
        if type(old) is not (int if key == "quantity" else str):
            continue
        new = parser(current)
        if new is not None and old != new:
            changes[key] = {"before": old, "after": new}
            obj[key] = new
    return (json.dumps(obj, ensure_ascii=False) if changes else raw), changes
