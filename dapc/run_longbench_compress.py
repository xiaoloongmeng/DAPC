from __future__ import annotations

import argparse
import json
import os

from tqdm import tqdm

from .compressor import DAPCConfig, DAPCCompressor
from .const import DEFAULT_DATA_ROOT, DEFAULT_DATASET, LONG_BENCH_DATASETS
from .longbench import load_longbench


def main() -> None:
    p = argparse.ArgumentParser(description="Extract DAPC scores and compressed prompts on LongBench.")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", default=DEFAULT_DATASET, choices=LONG_BENCH_DATASETS)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--out", default="runs/longbench_narrativeqa_dapc.jsonl")
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--target-len", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--query-attn-type", default="mean", choices=["mean", "max", "last"])
    p.add_argument("--budget-policy", default="chunk", choices=["chunk", "global"])
    p.add_argument("--pos-prefix", default=" Pay more attention to key information about:")
    p.add_argument("--neg-prefix", default=" Pay attention to redundant information.")
    p.add_argument("--device-map", default=None, help="HF device_map, default auto on CUDA else cpu")
    p.add_argument("--torch-dtype", default=None, help="auto, float32, float16, or bfloat16")
    args = p.parse_args()

    cfg = DAPCConfig(
        chunk_size=args.chunk_size,
        target_len=args.target_len,
        alpha=args.alpha,
        query_attn_type=args.query_attn_type,
        budget_policy=args.budget_policy,
        pos_prefix=args.pos_prefix,
        neg_prefix=args.neg_prefix,
    )
    compressor = DAPCCompressor(
        args.model,
        cfg,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    data = load_longbench(args.dataset, args.data_root, args.limit)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in tqdm(data, desc=f"DAPC/{args.dataset}"):
            rec = dict(ex)
            comp = compressor.compress(ex["context"], ex.get("input", ""))
            rec.update(comp)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
