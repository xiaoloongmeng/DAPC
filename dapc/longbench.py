from __future__ import annotations

import json
import os
from typing import Iterable, List

from datasets import load_dataset

from .const import DEFAULT_DATA_ROOT, LONG_BENCH_PROMPTS


def load_longbench(dataset: str, data_root: str = DEFAULT_DATA_ROOT, limit: int | None = None):
    local_jsonl = os.path.join(data_root, "THUDM/LongBench/data", f"{dataset}.jsonl")
    if os.path.exists(local_jsonl):
        rows: List[dict] = []
        with open(local_jsonl, encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
        return rows

    local_dataset = os.path.join(data_root, "THUDM/LongBench")
    dataset_name = local_dataset if os.path.exists(local_dataset) else "THUDM/LongBench"
    ds = load_dataset(dataset_name, dataset, split="test", cache_dir=data_root)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return list(ds)


def build_prompt(example: dict, dataset: str, context_key: str = "context") -> str:
    template = LONG_BENCH_PROMPTS.get(dataset)
    if template is None:
        raise KeyError(f"No LongBench prompt template for {dataset!r}. Add it in dapc/const.py.")
    item = dict(example)
    item["context"] = item[context_key]
    return template.format(**item)


def iter_jsonl(path: str) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
