from __future__ import annotations

import argparse
import json
import os

import torch
from tqdm import tqdm

from .compressor import DAPCConfig, DAPCCompressor
from .mqar import find_answer_span, make_mqar_records


def topk_mask(score, k: int):
    n = score.numel()
    k = min(max(1, k), n)
    idx = torch.topk(score, k=k).indices
    mask = torch.zeros(n, dtype=torch.bool)
    mask[idx] = True
    return mask


def main() -> None:
    p = argparse.ArgumentParser(description="Small MQAR retention check for the DAPC observation.")
    p.add_argument("--model", required=True)
    p.add_argument("--records", type=int, default=24)
    p.add_argument("--pairs", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-len", type=int, default=96)
    p.add_argument("--chunk-size", type=int, default=2048)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--query-attn-type", default="mean", choices=["mean", "max", "last"])
    p.add_argument("--out", default="runs/mqar_observation.json")
    p.add_argument("--device-map", default=None, help="HF device_map, default auto on CUDA else cpu")
    p.add_argument("--torch-dtype", default=None, help="auto, float32, float16, or bfloat16")
    args = p.parse_args()

    cfg = DAPCConfig(
        chunk_size=args.chunk_size,
        target_len=args.target_len,
        alpha=args.alpha,
        query_attn_type=args.query_attn_type,
        budget_policy="global",
    )
    compressor = DAPCCompressor(
        args.model,
        cfg,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    records = make_mqar_records(args.records, args.pairs, args.seed)

    totals = {
        "attn_qa_any": 0,
        "attn_qa_all": 0,
        "dapc_any": 0,
        "dapc_all": 0,
        "answer_found": 0,
    }
    examples = []
    for rec in tqdm(records, desc="MQAR observation"):
        scored = compressor.score_context(rec["context"], rec["input"])
        token_ids = scored["original_tokens"]
        pos = torch.tensor([x for chunk in scored["scores_pos"] for x in chunk], dtype=torch.float32)
        dapc = torch.tensor([x for chunk in scored["scores"] for x in chunk], dtype=torch.float32)
        answer_idx = find_answer_span(compressor.tokenizer, token_ids, rec["answer"])
        if not answer_idx:
            continue
        totals["answer_found"] += 1
        attn_mask = topk_mask(pos, args.target_len)
        dapc_mask = topk_mask(dapc, args.target_len)

        attn_kept = sum(bool(attn_mask[i]) for i in answer_idx)
        dapc_kept = sum(bool(dapc_mask[i]) for i in answer_idx)
        totals["attn_qa_any"] += int(attn_kept > 0)
        totals["attn_qa_all"] += int(attn_kept == len(answer_idx))
        totals["dapc_any"] += int(dapc_kept > 0)
        totals["dapc_all"] += int(dapc_kept == len(answer_idx))

        if len(examples) < 3:
            examples.append(
                {
                    "_id": rec["_id"],
                    "answer": rec["answer"],
                    "answer_token_positions": answer_idx,
                    "attn_qa_kept_tokens": attn_kept,
                    "dapc_kept_tokens": dapc_kept,
                }
            )

    n = max(1, totals["answer_found"])
    summary = {
        "config": vars(args),
        "n_with_answer_span": totals["answer_found"],
        "attn_qa_any_pct": 100.0 * totals["attn_qa_any"] / n,
        "attn_qa_all_pct": 100.0 * totals["attn_qa_all"] / n,
        "dapc_any_pct": 100.0 * totals["dapc_any"] / n,
        "dapc_all_pct": 100.0 * totals["dapc_all"] / n,
        "examples": examples,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
