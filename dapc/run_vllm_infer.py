from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from .const import DEFAULT_DATASET, LONG_BENCH_DATASETS, LONG_BENCH_MAX_NEW_TOKENS
from .longbench import build_prompt, iter_jsonl


def call_model(client, served_model, prompt, max_tokens, temperature, retries):
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=served_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:
            last_err = exc
            time.sleep(2 + attempt)
    raise RuntimeError(f"vLLM request failed after {retries} retries: {last_err}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run inference through a vLLM OpenAI-compatible server.")
    p.add_argument("--compressed", required=True, help="JSONL from run_longbench_compress.py")
    p.add_argument("--dataset", default=DEFAULT_DATASET, choices=LONG_BENCH_DATASETS)
    p.add_argument("--out", default="runs/longbench_narrativeqa_preds.jsonl")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--served-model", required=True, help="model name exposed by vLLM")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--retries", type=int, default=3)
    args = p.parse_args()

    from openai import OpenAI

    rows = list(iter_jsonl(args.compressed))
    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    max_tokens = args.max_tokens or LONG_BENCH_MAX_NEW_TOKENS.get(args.dataset, 128)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def work(row):
        item = dict(row)
        item["context"] = item.get("compressed_prompt", item.get("context", ""))
        prompt = build_prompt(item, args.dataset)
        pred = call_model(client, args.served_model, prompt, max_tokens, args.temperature, args.retries)
        item["pred"] = pred.replace('"', " ")
        return item

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex, open(args.out, "w", encoding="utf-8") as f:
        futures = [ex.submit(work, row) for row in rows]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"vLLM/{args.dataset}"):
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
            f.flush()

    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
