"""Check rule coverage on new synthetic texts and reproduce the original split keys."""

import argparse
import json
from pathlib import Path

from llm_extract.data.pipeline import clean, frame_to_records, samples_to_frame, split_dataset
from llm_extract.data.synth import IN_DIST_FAMILIES, OOD_FAMILIES, SynthConfig, generate
from llm_extract.evaluate.replay import REPORTS
from llm_extract.evaluate.verify import verify_output
from llm_extract.prompts import build_messages, encode_pair


def check_rules(seed):
    frame, _ = clean(samples_to_frame(generate(
        3000, SynthConfig(seed=seed), IN_DIST_FAMILIES + OOD_FAMILIES
    )))
    stats = {k: dict(non_null=0, triggered=0, correct=0) for k in ("quantity", "delivery_date")}
    # Use sentinel mistakes to observe every candidate, including false positives.
    raw = '{"quantity":-1, "delivery_date":"invalid"}'
    for row in frame_to_records(frame):
        _, edits = verify_output(row["text"], raw)
        for name, counts in stats.items():
            counts["non_null"] += row[name] is not None
            if name in edits:
                counts["triggered"] += 1
                counts["correct"] += edits[name]["after"] == row[name]
    return {"rows": len(frame), **stats}


def original_splits(tokenizer):
    manifest = json.loads((REPORTS / "replay_indices.json").read_text(encoding="utf8"))
    cfg = SynthConfig(seed=manifest["seed"], legacy_quantities=True)
    frame, _ = clean(samples_to_frame(generate(3000, cfg, IN_DIST_FAMILIES + OOD_FAMILIES)))
    frame["pool_index"] = frame.index
    # Reproduce the v1 length proxy, including its omission of the chat template.
    texts = ["".join(m["content"] for m in build_messages(t)) + target
             for t, target in zip(frame.text, frame.target_json)]
    frame["n_tokens"] = [len(ids) for ids in tokenizer(texts)["input_ids"]]
    splits = split_dataset(frame, 120, 200, 150, cfg.seed)
    if splits["test_iid"].pool_index.tolist() != manifest["iid"]:
        raise ValueError("IID indices do not match the archived experiment")
    # The original sort did not specify a tie breaker. Use the archived row ids
    # for ties, but independently verify every rank and the held-out families.
    original = frame.loc[manifest["ood"]]
    if (not original.template_family.isin(OOD_FAMILIES).all()
            or original.n_tokens.tolist() != splits["test_ood"].n_tokens.tolist()):
        raise ValueError("OOD families or token ranks differ from the archived experiment")
    return {"iid_exact_indices": len(manifest["iid"]), "ood_token_ranks": len(original),
            "ood_cutoff": int(original.n_tokens.min()),
            "ood_tied_rows_replaced_by_stable_sort": len(
                set(manifest["ood"]) - set(splits["test_ood"].pool_index)
            )}


def training_budget(tokenizer):
    frame, _ = clean(samples_to_frame(generate(3000, SynthConfig(), IN_DIST_FAMILIES + OOD_FAMILIES)))
    frame["n_tokens"] = [sum(map(len, encode_pair(tokenizer, t, target)))
                         for t, target in zip(frame.text, frame.target_json)]
    train = split_dataset(frame, 120, 200, 150, SynthConfig().seed)["train"]
    return {"rows": len(train), "max_tokens": int(train.n_tokens.max()),
            "above_768": int((train.n_tokens > 768).sum()),
            "above_832": int((train.n_tokens > 832).sum())}


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=Path, default=REPORTS / "checks.json")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    result = {
        "original_split_checks": original_splits(tokenizer),
        "v2_training_budget": training_budget(tokenizer),
        "synthetic_rule_probes": {seed: check_rules(seed) for seed in (17, 73, 20261215)},
    }
    payload = json.dumps(result, indent=2) + "\n"
    print(payload)
    args.out.write_text(payload, encoding="utf8")


if __name__ == "__main__":
    main()
