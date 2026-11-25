"""Build the strictly in-scope 30,540-record unified suite `evals/kev-sota-v1` from Kev-0.8B / Kev-4B's exact 5 original
public training corpora:
  1. evals/v7/decision-v7               (train: 12,576 records)
  2. evals/night2/dates_unknowable.jsonl (1,425 records)
  3. evals/documents-v1                 (train: 5,219 records)
  4. evals/hard-v1                      (train: 6,000 records)
  5. evals/devtools-v1                  (train: 5,320 records)
Also builds a balanced ~320-record `development.jsonl` (keeping `pair_id` siblings intact so `kev.benchmark` paired_flip
validation works natively) and a full `manifest.json` declaring all Qwen3.5 `base_revisions` and trainable sources so both
`kev.train --suite` and `scripts/calibrate_checkpoint.py` validate natively with zero leakage.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kev.data import EVAL_ONLY  # noqa: E402
from kev.model import MAX_TRAIN_STATE_8K, training_context  # noqa: E402
from kev.suite import digest, load_split, read_manifest, validate_training, write_json, write_jsonl  # noqa: E402


def sample_pair_safe(records: list[dict], target_n: int, rng: random.Random) -> list[dict]:
    groups = defaultdict(list)
    for r in records:
        meta = r.get("_meta") or {}
        key = meta.get("pair_id") or meta.get("id")
        groups[key].append(r)
    keys = sorted(groups.keys())
    rng.shuffle(keys)
    out = []
    for k in keys:
        if len(out) >= target_n:
            break
        out.extend(groups[k])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_suite", default="evals/kev-sota-v1")
    ap.add_argument("--dev_per_suite", type=int, default=80)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    out_dir = Path(a.out_suite)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records = []
    dev_records = []
    rng = random.Random(a.seed)

    for suite in ("evals/v7/decision-v7", "evals/documents-v1", "evals/hard-v1", "evals/devtools-v1"):
        tr = load_split(suite, "train")
        print(f"loaded {len(tr):6d} train records from {suite}", flush=True)
        train_records.extend(tr)

        dv = [r for r in load_split(suite, "development")
              if (r.get("_meta") or {}).get("variant", "clean") == "clean" and (r.get("_meta") or {}).get("source") != "unknowable"]
        dev_records.extend(sample_pair_safe(dv, a.dev_per_suite, rng))

    night2_path = Path("evals/night2/dates_unknowable.jsonl")
    night2 = [json.loads(line) for line in night2_path.open(encoding="utf-8") if line.strip()]
    print(f"loaded {len(night2):6d} train records from {night2_path}", flush=True)
    train_records.extend(night2)

    trainable_sources = sorted({r["_meta"]["source"] for r in train_records})
    forbidden = set(trainable_sources) & set(EVAL_ONLY)
    if forbidden:
        raise ValueError(f"forbidden eval-only sources found: {sorted(forbidden)}")

    train_path = out_dir / "train.jsonl"
    dev_path = out_dir / "development.jsonl"
    write_jsonl(train_path, train_records)
    write_jsonl(dev_path, dev_records)

    base_revs = {
        **dict(read_manifest("evals/v7/decision-v7")["base_revisions"]),
        "Qwen/Qwen3.5-0.8B-Base": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
        "Qwen/Qwen3.5-4B-Base": "1001bb4d826a52d1f399e183466143f4da7b741b",
        "Qwen/Qwen3.5-9B-Base": "68c46c4b3498877f3ef123c856ecfde50c39f404",
    }
    manifest = {
        "version": out_dir.name,
        "partitions": ["train", "development"],
        "locked": [],
        "files": {
            "train.jsonl": {
                "sha256": digest(train_path),
                "records": len(train_records),
                "questions": sum(len(r["questions"]) for r in train_records),
            },
            "development.jsonl": {
                "sha256": digest(dev_path),
                "records": len(dev_records),
                "questions": sum(len(r["questions"]) for r in dev_records),
            },
        },
        "trainable_sources": trainable_sources,
        "holdout_sources": [],
        "eval_only_sources": sorted(EVAL_ONLY),
        "context": {**training_context(MAX_TRAIN_STATE_8K), "truncate": False},
        "base_revisions": base_revs,
        "inputs": {
            "components": {
                "decision-v7-train": True,
                "documents-v1-train": True,
                "hard-v1-train": True,
                "devtools-v1-train": True,
            }
        },
    }
    validate_training(train_records, manifest)
    write_json(out_dir / "manifest.json", manifest)
    n_pairs = sum(1 for r in train_records if (r.get("_meta") or {}).get("pair_id"))
    print(f"built suite {out_dir}: {len(train_records)} train records ({n_pairs} paired siblings), "
          f"{len(dev_records)} pair-safe dev records across {len(trainable_sources)} trainable sources", flush=True)


if __name__ == "__main__":
    main()
