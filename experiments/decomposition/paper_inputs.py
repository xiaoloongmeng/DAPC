"""Reconstruct the six-task, 12-question, 10-order protocol of Appendix B.2."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from experiments.calibration.prepare import lines
from experiments.calibration.protocol import MODEL, POS

TASKS = ("narrativeqa", "hotpotqa", "musique", "qasper", "gov_report", "passage_retrieval_en")
# The original sampler falls back to other tasks and then fixed prompts
# when there are not enough different question fields (e.g., GovReport).
EXTRA = ("What is the capital of France?", "Explain quantum mechanics in simple terms.",
         "How does photosynthesis work?", "Who wrote Romeo and Juliet?",
         "Summarize the main points.", "What are the key arguments?",
         "List all dates mentioned.", "Rewrite in simpler language.",
         "What is the author's tone?", "Compare and contrast the views.",
         "Translate to Chinese.", "Find all proper nouns.")


def questions(source, task, data, rng):
    original = source.get("input", "")
    same = [r.get("input", "") for r in data[task] if r.get("input", "") != original]
    rng.shuffle(same)
    selected = [original] + same[:15]
    other = [r["input"] for t, rows in data.items() if t != task
             for r in rows[:2] if r.get("input") and r["input"] not in selected]
    rng.shuffle(other)
    selected.extend(other[:10])
    selected.extend(q for q in EXTRA if q not in selected)
    return selected[:12]


def sentences(text, tokenizer, limit=2048):
    # Tokenize growing prefixes to preserve the original whitespace and budget.
    kept = []
    for line in text.split("\n"):
        parts = line.split(". ")
        for j, part in enumerate(parts):
            item = (part + ("." if j+1 < len(parts) else "")).strip()
            if not item:
                continue
            trial = " ".join(kept + [item])
            n = len(tokenizer.encode(trial, add_special_tokens=False))
            if n > limit and kept:
                return kept
            kept.append(item)
            if n >= limit:
                return kept
    return kept


def encode(tokenizer, units, orders):
    """Align on (sentence id, offset). -1 denotes missing or first-position cells."""
    sources, maps = [], []
    for perm in orders:
        parts = [units[j] for j in perm]
        text = " ".join(parts)
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        starts = np.cumsum([0] + [len(part)+1 for part in parts[:-1]])
        mids = np.mean(enc["offset_mapping"], axis=1)
        slot = np.searchsorted(starts, mids, side="right") - 1
        ids = enc["input_ids"]
        unit = np.asarray(perm)[slot]
        offset = np.arange(len(ids)) - np.searchsorted(slot, slot)
        keys = list(zip(unit, offset))
        if not sources:
            canonical = keys
        lookup = dict(zip(keys, range(len(keys))))
        lookup.pop((perm[0], 0), None)
        maps.append([lookup.get(key, -1) for key in canonical])
        sources.append(ids)
    return sources, maps


def pack(rows):
    lengths = np.array(list(map(len, rows)), dtype=np.int32)
    ids = np.zeros((len(rows), max(lengths)), dtype=np.int32)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = row
    return ids, lengths


def build(data, tokenizer, out):
    rng, perm_rng = random.Random(42), np.random.RandomState(42)
    datasets = {t: [json.loads(line) for line in lines(data, t) if line.strip()] for t in TASKS}
    out.mkdir(parents=True, exist_ok=True)
    for task, records in datasets.items():
        taken = 0
        for row in records:
            parts = sentences(row["context"], tokenizer)
            if len(parts) < 8:
                continue
            orders = [np.arange(len(parts))] + [perm_rng.permutation(len(parts)) for _ in range(9)]
            prompts = [tokenizer.encode(POS + q + " ", add_special_tokens=False)
                       for q in questions(row, task, datasets, rng)]
            sources, maps = encode(tokenizer, parts, orders)
            ids, lengths = pack(sources)
            suffix, counts = pack(prompts)
            payload = dict(ids=ids, lengths=lengths, suffix=suffix, counts=counts,
                           maps=np.asarray(maps, dtype=np.int32))
            key = hashlib.sha256(b"".join(v.tobytes() for v in payload.values())).hexdigest()
            name = f"{task}-{taken:02d}"
            np.savez_compressed(out / (name + ".npz"), key=key, **payload)
            print(name, str(row["_id"]), key, max(lengths), max(counts), flush=True)
            taken += 1
            if taken == 50:
                break
        if taken != 50:
            raise ValueError(f"Only {taken} eligible examples in {task}")


if __name__ == "__main__":
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path, default=Path("runs/decomposition/paper-inputs"))
    args = parser.parse_args()
    build(args.data, AutoTokenizer.from_pretrained(args.model), args.out)
