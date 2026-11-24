"""Build the strictly in-scope 30,540-record unified training JSONL from Kev-0.8B's exact 5 original public training sets:
  1. evals/v7/decision-v7       (train: 12,576 records)
  2. evals/night2/dates_unknowable.jsonl (1,425 records)
  3. evals/documents-v1         (train: 5,219 records)
  4. evals/hard-v1              (train: 6,000 records)
  5. evals/devtools-v1          (train: 5,320 records)
Zero external corpora, zero closed-model distillation, zero eval-only sources.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kev.data import EVAL_ONLY  # noqa: E402
from kev.suite import load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/data/kev08b_unified_30540.jsonl")
    a = ap.parse_args()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_records = []
    for suite in ("evals/v7/decision-v7", "evals/documents-v1", "evals/hard-v1", "evals/devtools-v1"):
        part = load_split(suite, "train")
        print(f"loaded {len(part):6d} records from {suite}:train", flush=True)
        all_records.extend(part)

    night2_path = Path("evals/night2/dates_unknowable.jsonl")
    night2 = [json.loads(line) for line in night2_path.open(encoding="utf-8") if line.strip()]
    print(f"loaded {len(night2):6d} records from {night2_path}", flush=True)
    all_records.extend(night2)

    sources = Counter(r["_meta"]["source"] for r in all_records)
    forbidden = set(sources) & set(EVAL_ONLY)
    if forbidden:
        raise ValueError(f"forbidden eval-only sources found: {sorted(forbidden)}")

    with out_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_pairs = sum(1 for r in all_records if (r.get("_meta") or {}).get("pair_id"))
    print(f"wrote {len(all_records)} total records ({n_pairs} paired siblings) across {len(sources)} sources -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
