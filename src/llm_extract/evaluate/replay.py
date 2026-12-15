"""Replay the frozen v1 predictions without downloading model weights."""

import argparse
import hashlib
import json
from pathlib import Path

from llm_extract.data.pipeline import clean, frame_to_records, samples_to_frame
from llm_extract.data.synth import IN_DIST_FAMILIES, OOD_FAMILIES, SynthConfig, generate
from llm_extract.evaluate.metrics import evaluate_one
from llm_extract.evaluate.verify import verify_output
from llm_extract.schema import FIELD_ORDER

REPORTS = Path(__file__).resolve().parents[3] / "reports"


def pool(seed: int, legacy: bool) -> list[dict]:
    samples = generate(3000, SynthConfig(seed=seed, legacy_quantities=legacy),
                       IN_DIST_FAMILIES + OOD_FAMILIES)
    frame, _ = clean(samples_to_frame(samples))
    return frame_to_records(frame)


def score(source: list[dict], archived: list[dict]) -> dict:
    if not source:
        raise ValueError("Empty replay")
    raw_hits = checked_hits = raw_schema = checked_schema = 0
    false_fills = nulls = 0
    edits, fixed, regressed, remaining = [], [], [], []
    for i, (sample, row) in enumerate(zip(source, archived, strict=True)):
        gold = {k: sample[k] for k in FIELD_ORDER}
        if (i != row["idx"] or sample["template_family"] != row["template_family"]
                or gold != row["gold"]):
            raise ValueError(f"Archive mismatch at row {i}")
        raw = row["raw_output"]
        checked, changes = verify_output(sample["text"], raw)
        before = evaluate_one(i, raw, gold)
        after = evaluate_one(i, checked, gold)
        raw_schema += before.schema_ok
        checked_schema += after.schema_ok
        raw_hits += before.exact_match
        checked_hits += after.exact_match
        for key, value in gold.items():
            if value is None:
                nulls += 1
                false_fills += (before.pred or {}).get(key) is not None
        if changes:
            edits.append({"idx": i, "changes": changes})
        if before.exact_match != after.exact_match:
            (fixed if after.exact_match else regressed).append(i)
        if not after.exact_match:
            remaining.append(i)
    return {
        "n": len(source), "raw_hits": raw_hits, "verified_hits": checked_hits,
        "raw_schema": raw_schema, "verified_schema": checked_schema,
        "raw_false_fills": false_fills, "gold_nulls": nulls,
        "fixed": fixed, "regressed": regressed, "remaining_errors": remaining,
        "edits": edits,
    }


def replay() -> dict:
    manifest = json.loads((REPORTS / "replay_indices.json").read_text(encoding="utf8"))
    original = pool(manifest["seed"], True)
    digest = hashlib.sha256("\n".join(s["text"] for s in original).encode()).hexdigest()
    if digest != manifest["pool_sha256"]:
        raise ValueError("Text pool changed, refusing to rescore")
    corrected = pool(manifest["seed"], False)
    changed = set()
    for i, (a, b) in enumerate(zip(original, corrected, strict=True)):
        if any(a[k] != b[k] for k in [*FIELD_ORDER, "template_family"]):
            raise ValueError(f"Target drift at row {i}")
        if a["text"] != b["text"]:
            changed.add(i)
    result = {"pool_size": len(original), "quantity_texts_updated": len(changed)}
    used = set()
    for split, size in (("iid", 200), ("ood", 150)):
        indices = manifest[split]
        if (len(indices) != size or len(set(indices)) != size or used.intersection(indices)
                or not all(0 <= i < len(original) for i in indices)):
            raise ValueError(f"Invalid indices for {split}")
        used.update(indices)
        source = [original[i] for i in indices]
        results = {"quantity_conflict_indices": [j for j, i in enumerate(indices) if i in changed]}
        for tag in ("base_1.5b", "lora_1.5b", "base_7b", "lora_7b"):
            path = REPORTS / "preds" / f"{tag}_{split}.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
            results[tag] = score(source, rows)
        result[split] = results
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORTS / "replay.json")
    args = parser.parse_args()
    result = replay()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for split in ("iid", "ood"):
        for key, s in result[split].items():
            if isinstance(s, dict):
                print(f"{split} {key}: {s['raw_hits']} -> {s['verified_hits']} / {s['n']} "
                      f"(fixed {len(s['fixed'])}, regressed {len(s['regressed'])})")


if __name__ == "__main__":
    main()
