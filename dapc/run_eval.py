from __future__ import annotations

import argparse
import json
import os

from .metrics import load_jsonl, score_predictions
from .const import DEFAULT_DATASET, LONG_BENCH_DATASETS


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate LongBench prediction JSONL.")
    p.add_argument("--pred", required=True)
    p.add_argument("--dataset", default=DEFAULT_DATASET, choices=LONG_BENCH_DATASETS)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rows = list(load_jsonl(args.pred))
    result = score_predictions(rows, args.dataset)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
