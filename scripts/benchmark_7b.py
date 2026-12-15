"""Generate and independently rescore a fresh, paired 7B extraction benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from llm_extract.evaluate.strict import audit
from llm_extract.schema import FIELD_ORDER

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/retrain_7b"
MODEL = ROOT / "models/Qwen2.5-7B-Instruct"
TRAIN = ROOT / "outputs/qwen25-7b-qlora"
SPLITS = ("test_iid", "test_ood", "challenge")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")


def check_inputs(protocol):
    for name, expected in protocol["files_sha256_lf"].items():
        if canonical(ROOT / name) != expected:
            raise ValueError(f"Code drift: {name}")
    inputs = {}
    for split, spec in protocol["splits"].items():
        folder = EVIDENCE if split == "challenge" else ROOT / "data/processed"
        path = folder / f"{split}.jsonl"
        if canonical(path) != spec["sha256_lf"]:
            raise ValueError(f"Data drift: {split}")
        inputs[split] = read_jsonl(path)
        if len(inputs[split]) != spec["n"]:
            raise ValueError(f"Incorrect size: {split}")
    return inputs


def infer(variant, batch_size):
    import torch
    from llm_extract.evaluate.run_eval import build_model, generate_batch
    from llm_extract.prompts import build_messages

    protocol = json.loads((EVIDENCE / "protocol.json").read_text(encoding="utf8"))
    inputs = check_inputs(protocol)
    adapter = TRAIN / "final_adapter" if variant == "qlora" else None
    model, tokenizer = build_model(str(MODEL), str(adapter) if adapter else None, True)
    if not torch.cuda.is_available() or not model.is_loaded_in_4bit:
        raise RuntimeError("Expected a CUDA 4-bit model")
    for split in SPLITS:
        rows = inputs[split]
        path = EVIDENCE / f"{variant}_{split}.jsonl"
        metadata = path.with_suffix(".json")
        setup = {
            "variant": variant, "split": split, "batch_size": batch_size,
            "dataset_sha256_lf": protocol["splits"][split]["sha256_lf"],
            "adapter_sha256": sha(adapter / "adapter_model.safetensors") if adapter else None,
            "decoding": protocol["decoding"], "quantization": "NF4, double quantization, BF16 compute",
            "gpu": torch.cuda.get_device_name(), "n": len(rows),
        }
        if path.exists() and metadata.exists():
            prev = json.loads(metadata.read_text(encoding="utf8"))
            if prev["setup"] != setup or prev["raw_sha256_lf"] != canonical(path):
                raise ValueError(f"Incompatible saved predictions: {path}")
            continue
        if path.exists() or metadata.exists():
            raise ValueError(f"Incomplete prior export: {path}")
        start = datetime.now(timezone.utc).isoformat()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        partial = path.with_suffix(".partial")
        with partial.open("w", encoding="utf8") as out:
            for i in range(0, len(rows), batch_size):
                batch = rows[i:i + batch_size]
                texts = [r["text"] for r in batch]
                prompts = [tokenizer.apply_chat_template(build_messages(t), tokenize=True,
                                                          add_generation_prompt=True) for t in texts]
                if any(len(ids) > 2048 for ids in prompts):
                    raise ValueError("Truncated prompt")
                outputs = generate_batch(model, tokenizer, texts, setup["decoding"]["max_new_tokens"])
                for j, (row, raw) in enumerate(zip(batch, outputs, strict=True)):
                    record = {"idx": i + j, "template_family": row["template_family"],
                              "text": row["text"], "gold": {f: row[f] for f in FIELD_ORDER},
                              "raw_output": raw}
                    out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
                print(variant, split, i + len(batch), "/", len(rows),
                      round(time.perf_counter() - t0, 1), "s", flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        partial.replace(path)
        write(metadata, {"setup": setup, "start_utc": start, "elapsed_seconds": round(elapsed, 3),
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "raw_sha256_lf": canonical(path)})


def score():
    protocol = json.loads((EVIDENCE / "protocol.json").read_text(encoding="utf8"))
    summary = {}
    for split in SPLITS:
        spec = protocol["splits"][split]
        paired = {}
        for variant in ("base", "qlora"):
            key = f"{variant}_{split}"
            path = EVIDENCE / f"{key}.jsonl"
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            rows = read_jsonl(path)
            if len(rows) != spec["n"] or canonical(path) != meta["raw_sha256_lf"]:
                raise ValueError(f"Incomplete or modified run: {key}")
            source = []
            for i, row in enumerate(rows):
                if row["idx"] != i or set(row["gold"]) != set(FIELD_ORDER):
                    raise ValueError(f"Unexpected record at {key}/{i}")
                item = {k: row["gold"][k] for k in FIELD_ORDER}
                item.update(text=row["text"], template_family=row["template_family"])
                if split == "challenge":
                    item = dict(row["gold"], template_family=row["template_family"], text=row["text"])
                source.append(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            if hashlib.sha256("".join(source).encode()).hexdigest() != spec["sha256_lf"]:
                raise ValueError(f"Original input mismatch: {key}")
            setup = meta["setup"]
            if (setup["split"] != split or setup["variant"] != variant
                    or setup["dataset_sha256_lf"] != spec["sha256_lf"]
                    or setup["decoding"] != protocol["decoding"]):
                raise ValueError(f"Wrong metadata: {key}")
            if variant == "qlora":
                if setup["adapter_sha256"] != training["adapter_sha256"]:
                    raise ValueError("Adapter changed between training and generation")
                if setup["batch_size"] != base_size:
                    raise ValueError("Batch size mismatch")
            else:
                base_size = setup["batch_size"]
                training = json.loads((EVIDENCE / "training.json").read_text(encoding="utf8"))
            summary[key], paired[variant] = audit(rows)
        summary[f"paired_{split}"] = {
            "gained": [i for i, (a, b) in enumerate(zip(paired["base"], paired["qlora"]))
                       if not a["raw"]["strict"] and b["raw"]["strict"]],
            "lost": [i for i, (a, b) in enumerate(zip(paired["base"], paired["qlora"]))
                     if a["raw"]["strict"] and not b["raw"]["strict"]],
        }
    write(EVIDENCE / "metrics.json", summary)
    for k, v in summary.items():
        if "raw" in v:
            print(k, v["n"], "raw", v["raw"]["strict_hits"],
                  "normalized", v["raw"]["normalized_hits"], "verified", v["verified"]["strict_hits"])


def collect():
    history = json.loads((TRAIN / "train_metrics.json").read_text(encoding="utf8"))
    config = history["config"]
    if (history["train_samples"], history["val_samples"], history["train_metrics"]["epoch"],
            config["max_train_samples"], config["load_in_4bit"]) != (1590, 120, 2, None, True):
        raise ValueError("Expected two full epochs of the repaired dataset")
    if len([r for r in history["history"] if "eval_loss" in r]) != 2:
        raise ValueError("Missing validation results")
    history["adapter_sha256"] = sha(TRAIN / "final_adapter/adapter_model.safetensors")
    history["model_sha256"] = {p.name: sha(p) for p in sorted(MODEL.iterdir()) if p.is_file()}
    write(EVIDENCE / "training.json", history)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["base", "qlora", "score", "collect", "check"])
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()
    if args.stage == "score":
        score()
    elif args.stage == "collect":
        collect()
    elif args.stage == "check":
        check_inputs(json.loads((EVIDENCE / "protocol.json").read_text(encoding="utf8")))
    else:
        infer(args.stage, args.batch_size)
