"""Deterministic DenseNeedle contexts. All character intervals are half-open."""
from __future__ import annotations

import hashlib
import json
import random
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOCABULARY = (
    "background auxiliary metadata placeholder context archive log comment neutral "
    "description record buffer payload segment header footer index mapping registry schema"
).split()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, rows):
    """Do not publish a partial file if the producer failed."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out)
    tmp.replace(path)


def jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def codes(rng, n):
    # Preserve first-draw order. Converting a set to a list depends on PYTHONHASHSEED.
    unique = {}
    while len(unique) < n:
        name = "".join(rng.choice(string.ascii_lowercase) for _ in range(6))
        unique[name] = None
    return list(unique)


def contexts(count=50, pairs=50, seed=42):
    if count < 1 or not 2 <= pairs <= 999:
        raise ValueError("Need at least one context and 2 to 999 entries")
    rng = random.Random(seed)
    for index in range(count):
        keys, values = codes(rng, pairs), codes(rng, pairs)
        records = []
        for i, (key, value) in enumerate(zip(keys, values)):
            filler = " ".join(rng.choices(VOCABULARY, k=5))
            text = f"Entry {i + 1:03d}: key {key} maps_to value {value}. Note {filler}."
            records.append({"text": text, "key": key, "value": value})
        yield {"context_id": index, "records": records}


def examples(documents, design="sweep", seed=42):
    """One example for each base document and position. No labels enter scoring."""
    if design not in {"sweep", "relocate"}:
        raise ValueError("Unknown design")
    targets = random.Random(seed)
    for doc in documents:
        records = doc["records"]
        n = len(records)
        target = targets.randrange(n)
        for pos in range(n):
            ordered = records.copy()
            if design == "relocate":
                # Keep the question, record labels and all distractor texts fixed.
                ordered.insert(pos, ordered.pop(target))
            spans = []
            start = 0
            for entry in ordered:
                end = start + len(entry["text"])
                spans.append([start, end])
                start = end + 1
            answer = ordered[pos]["value"]
            key = ordered[pos]["key"]
            offset = spans[pos][0] + ordered[pos]["text"].index("maps_to value ") + len("maps_to value ")
            yield {
                "_id": doc["context_id"] * 10000 + pos,
                "context_id": doc["context_id"], "position": pos, "relative_position": pos / (n - 1),
                "context": " ".join(x["text"] for x in ordered),
                "input": f"What is the value for key {key}?", "answer": answer,
                "entry_spans": spans, "value_span": [offset, offset + len(answer)],
            }


def generate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    src, dst = args.out / "contexts.jsonl", args.out / "examples.jsonl"
    spec = args.out / "dataset.json"
    if spec.exists():
        old = json.loads(spec.read_text())
        if any(old[key] != getattr(args, key) for key in ("contexts", "pairs", "seed", "design")):
            raise ValueError("Use a new output directory for a different synthetic dataset")
    write_jsonl(src, contexts(args.contexts, args.pairs, args.seed))
    if (args.contexts, args.pairs, args.seed) == (50, 50, 42):
        if digest(src) != digest(ROOT / "reference" / "contexts.jsonl"):
            raise ValueError("Generated contexts differ from the distributed data")
    write_jsonl(dst, examples(jsonl(src), args.design, args.seed))
    config = dict(contexts=args.contexts, pairs=args.pairs, design=args.design, seed=args.seed,
                  contexts_sha256=digest(src), examples_sha256=digest(dst))
    (args.out / "dataset.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config), flush=True)
    return config
