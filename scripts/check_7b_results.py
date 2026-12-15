"""Verify the published primary scores with the Python standard library only."""

import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "retrain_7b"
FIELDS = ("customer_name", "product_model", "quantity", "unit_price", "currency",
          "delivery_date", "payment_terms", "is_urgent", "contact_phone")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((REPORT / name).read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def pairs(items):
    require(len(items) == len(dict(items)), "Duplicate key")
    return dict(items)


def reject_constant(value):
    raise ValueError(value)


def matches(raw, gold):
    try:
        obj = json.loads(raw, parse_float=Decimal, object_pairs_hook=pairs,
                         parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return False
    if not isinstance(obj, dict) or obj.keys() != gold.keys():
        return False
    for k, expected in gold.items():
        value = obj[k]
        if k == "unit_price" and expected is not None:
            if type(value) not in (int, Decimal) or value != Decimal(str(expected)):
                return False
        elif type(value) is not type(expected) or value != expected:
            return False
    return True


def verify():
    protocol, training, summary = map(read, ("protocol.json", "training.json", "metrics.json"))
    for source, fingerprint in protocol["files_sha256_lf"].items():
        require(sha((ROOT / source).read_bytes()) == fingerprint, f"Source changed: {source}")
    require((training["train_samples"], training["val_samples"], training["global_step"],
             training["train_metrics"]["epoch"]) == (1590, 120, 200, 2), "Incomplete training")
    val = [(r["step"], r["eval_loss"]) for r in training["history"] if "eval_loss" in r]
    require([step for step, _ in val] == [100, 200], "Missing validation")
    # Qwen2.5-7B uses 28 layers, hidden size 3584, KV size 512 and MLP size 18944.
    dimensions = [3584 + size for size in (3584, 512, 512, 3584, 18944, 18944, 18944)]
    require(training["param_trainable"] == 28 * 16 * sum(dimensions), "Wrong LoRA dimensions")
    require(sha((REPORT / "challenge.jsonl").read_bytes()) ==
            protocol["splits"]["challenge"]["sha256_lf"], "Challenge set changed")

    counts = Counter()
    for split in ("test_iid", "test_ood", "challenge"):
        spec = protocol["splits"][split]
        scores = {}
        for stage in ("base", "qlora"):
            name = f"{stage}_{split}"
            meta = read(name + ".json")
            setup = meta["setup"]
            dataset = (REPORT / (name + ".jsonl")).read_bytes()
            require(sha(dataset) == meta["raw_sha256_lf"], f"Output hash mismatch: {name}")
            require(setup["decoding"] == protocol["decoding"] and setup["batch_size"] == 4
                    and setup["variant"] == stage and setup["split"] == split
                    and setup["dataset_sha256_lf"] == spec["sha256_lf"]
                    and setup["n"] == spec["n"], f"Run settings differ: {name}")
            expected_adapter = training["adapter_sha256"] if stage == "qlora" else None
            require(setup["adapter_sha256"] == expected_adapter, f"Wrong adapter: {name}")
            results, inputs = [], []
            for i, line in enumerate(dataset.splitlines()):
                record = json.loads(line)
                gold = record["gold"]
                require(record["idx"] == i and set(gold) == set(FIELDS), f"Invalid {name}:{i}")
                copied = {field: gold[field] for field in FIELDS}
                tail = ("template_family", "text") if split == "challenge" else ("text", "template_family")
                copied.update({key: record[key] for key in tail})
                inputs.append(json.dumps(copied, ensure_ascii=False) + "\n")
                results.append(matches(record["raw_output"], gold))
            require(sha("".join(inputs).encode()) == spec["sha256_lf"], f"Input mismatch: {name}")
            require(len(results) == spec["n"] == summary[name]["n"], f"Wrong length: {name}")
            require(sum(results) == summary[name]["raw"]["strict_hits"], f"Score mismatch: {name}")
            print(f"{name}: {sum(results)}/{len(results)} ({sum(results) / len(results):.1%})")
            scores[stage] = results
            if split != "challenge":
                counts[stage] += sum(results)
        changes = {"gained": [], "lost": []}
        for i, (a, b) in enumerate(zip(scores["base"], scores["qlora"], strict=True)):
            if a != b:
                changes["gained" if b else "lost"].append(i)
        require(changes == summary[f"paired_{split}"], f"Paired transitions differ: {split}")
    print(f"Main benchmark: {counts['base']}/350 -> {counts['qlora']}/350")
    print(f"Validation: {val}. Peak allocation: {training['peak_gpu_gib']} GiB")
    return counts


if __name__ == "__main__":
    verify()
