"""Audit the original responses without cleaning, value coercion or key repair."""

import json
import math
from collections import Counter

from llm_extract.evaluate.metrics import evaluate_one, summarize
from llm_extract.evaluate.verify import verify_output
from llm_extract.schema import FIELD_ORDER


def unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def invalid_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def strict_fields(raw, gold):
    try:
        obj = json.loads(raw, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (ValueError, RecursionError):
        return False, False, list(FIELD_ORDER)
    if not isinstance(obj, dict):
        return False, False, list(FIELD_ORDER)
    errors = []
    for field in FIELD_ORDER:
        pred, ref = obj.get(field), gold[field]
        matches = type(pred) is type(ref) and pred == ref
        if field == "unit_price" and ref is not None:
            matches = type(pred) in (int, float) and pred == ref and math.isfinite(ref)
        if field not in obj or not matches:
            errors.append(field)
    if set(obj) - set(FIELD_ORDER):
        errors.append("extra_keys")
    return True, not errors, errors


def audit(rows):
    """Recompute every metric from raw strings and frozen inputs."""
    records = {"raw": [], "verified": []}
    details = []
    for i, r in enumerate(rows):
        raw = r["raw_output"]
        verified, changes = verify_output(r["text"], raw)
        detail = {"idx": i, "changes": changes}
        for label, out in (("raw", raw), ("verified", verified)):
            rec = evaluate_one(i, out, r["gold"], r["template_family"])
            records[label].append(rec)
            parsed, exact, errors = strict_fields(out, r["gold"])
            detail[label] = {"plain_object": parsed, "strict": exact, "errors": errors,
                             "normalized": rec.exact_match}
        details.append(detail)

    result = {}
    for label, recs in records.items():
        scores = [d[label] for d in details]
        counts = Counter(k for s in scores for k in s["errors"])
        result[label] = {
            "plain_objects": sum(s["plain_object"] for s in scores),
            "strict_hits": sum(s["strict"] for s in scores),
            "strict_field_errors": dict(sorted(counts.items())),
            "normalized_hits": sum(s["normalized"] for s in scores),
            "gold_nulls": sum(v is None for r in recs for v in r.gold.values()),
            "false_fills": sum(v is None and (r.pred or {}).get(k) is not None
                               for r in recs for k, v in r.gold.items()),
            "strict_by_family": {
                family: {"hits": sum(s["strict"] for s, r in zip(scores, rows)
                                     if r["template_family"] == family),
                         "n": sum(r["template_family"] == family for r in rows)}
                for family in sorted({r["template_family"] for r in rows})
            },
            "normalized_metrics": summarize(recs),
        }
    result["changed"] = [d["idx"] for d in details if d["changes"]]
    result["fixed"] = [d["idx"] for d in details if not d["raw"]["strict"] and d["verified"]["strict"]]
    result["regressed"] = [d["idx"] for d in details if d["raw"]["strict"] and not d["verified"]["strict"]]
    result["n"] = len(rows)
    return result, details
