from __future__ import annotations

import random
from typing import List


def make_mqar_records(n: int = 32, pairs: int = 48, seed: int = 0) -> List[dict]:
    rng = random.Random(seed)
    records = []
    for rid in range(n):
        keys = [f"K{rid:03d}_{i:03d}" for i in range(pairs)]
        vals = [f"V{rid:03d}_{i:03d}" for i in range(pairs)]
        order = list(range(pairs))
        rng.shuffle(order)
        target = rng.choice(order)
        facts = [f"{keys[i]} maps to {vals[i]}." for i in order]
        records.append(
            {
                "_id": f"mqar-{rid}",
                "context": " ".join(facts),
                "input": f"What value is mapped to {keys[target]}?",
                "answer": vals[target],
            }
        )
    return records


def find_answer_span(tokenizer, token_ids, answer: str):
    candidates = [
        tokenizer(" " + answer, add_special_tokens=False).input_ids,
        tokenizer(answer, add_special_tokens=False).input_ids,
    ]
    for ans_ids in candidates:
        if not ans_ids:
            continue
        k = len(ans_ids)
        for i in range(0, len(token_ids) - k + 1):
            if token_ids[i : i + k] == ans_ids:
                return list(range(i, i + k))
    return []
