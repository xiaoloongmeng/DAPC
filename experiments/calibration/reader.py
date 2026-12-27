"""Offline vLLM reader for the paired LongBench comparison. No reference answers are loaded."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .protocol import BUDGETS, HERE, METHODS, MODEL, SEED, digest

BATCH = 384


def key(r):
    return r["sid"], r["arm"], r["budget"]


def lines(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def inputs(work):
    files = sorted((work / "prompts").glob("*.jsonl"))
    if len(files) != 261:
        raise ValueError("Run the full pack stage before reading")
    rows = [r for file in files for r in lines(file)]
    counts = Counter((r["arm"], r["budget"]) for r in rows)
    if counts != {(a, b): 450 for a in METHODS for b in BUDGETS}:
        raise ValueError("Missing or duplicate arm/budget cells")
    pilot = list(lines(work / "pilot.jsonl"))
    if len(pilot) != 100 or any(r["arm"] != "soft7" or r["dataset"] != "qasper" for r in pilot):
        raise ValueError("Expected the 100 interleaved pilot requests")
    rows.extend(pilot)
    if len(set(map(key, rows))) != len(rows):
        raise ValueError("Repeated reader key")
    for r in rows:
        if (not 0 < len(r["prompt_ids"]) <= 16384 - 128
                or digest(r["prompt_ids"]) != r["expected_sha"]):
            raise ValueError(f"Invalid prompt for {key(r)}")
    random.Random(SEED).shuffle(rows)
    return rows


def batches(work, rows):
    for start in range(0, len(rows), BATCH):
        yield work / "reader" / f"batch_{start:05d}.jsonl", rows[start:start + BATCH]


def validate_batch(path, prompts):
    rows = list(lines(path))
    if len(rows) != len(prompts):
        raise ValueError(f"Incomplete batch: {path}")
    for r, p in zip(rows, prompts):
        if (any(r[k] != p[k] for k in p if k != "prompt_ids")
                or r["finish_reason"] not in ("stop", "length") or len(r["generated_ids"]) > 128
                or r["prompt_sha"] != p["expected_sha"] or r["prompt_tokens"] != len(p["prompt_ids"])):
            raise ValueError(f"Unexpected reader result in {path} for {key(p)}")
    return rows


def run(args):
    rows = inputs(args.work)
    order = digest([(key(r), r["expected_sha"]) for r in rows])
    exact = order == json.loads((HERE / "reference/run.json").read_text())["order_hash"]
    print(f"Inputs: {len(rows)}, shuffled prompt digest: {order}, reference match: {exact}", flush=True)
    if args.strict and not exact:
        raise ValueError("Reader input or permutation differs from the archived run")
    if args.check_inputs:
        return
    import torch
    import transformers
    import vllm

    out = args.work / "reader"
    out.mkdir(exist_ok=True)
    options = dict(model=args.model, dtype="bfloat16", max_model_len=16384, max_num_seqs=24,
                   max_num_batched_tokens=4096, enable_chunked_prefill=True,
                   enable_prefix_caching=False, gpu_memory_utilization=args.gpu_memory_utilization,
                   enforce_eager=True, seed=SEED)
    config = dict(model=options, seed=SEED, temperature=0, max_tokens=128, order_hash=order,
                  input_count=len(rows), reference_inputs=exact, torch=str(torch.__version__),
                  vllm=vllm.__version__, transformers=transformers.__version__)
    meta = out / "engine.json"
    if meta.exists():
        if json.loads(meta.read_text()) != config:
            raise ValueError("Reader configuration has changed. Choose another work directory.")
    elif any(out.glob("batch_*.jsonl")):
        raise ValueError("Cannot resume a run with no engine metadata")
    else:
        meta.write_text(json.dumps(config, indent=2) + "\n")
    engine = vllm.LLM(**options)
    tok = engine.get_tokenizer()
    settings = vllm.SamplingParams(temperature=0, max_tokens=128, seed=SEED)

    def infer(ids):
        outputs = engine.generate([{"prompt_token_ids": x} for x in ids], settings, use_tqdm=False)
        if len(outputs) != len(ids) or any(o.prompt_token_ids != x for o, x in zip(outputs, ids)):
            raise ValueError("Output and prompt order differ")
        return [o.outputs[0] for o in outputs]

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()

    questions = ["Reply with only the word OK.", "What is 2 + 2? Answer with only the number."]
    health = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True,
                                      add_generation_prompt=True) for q in questions]
    if [decode(o.token_ids).rstrip("!.") for o in infer(health)] != ["OK", "4"]:
        raise RuntimeError("Reader health check failed")
    for path, batch in batches(args.work, rows):
        if path.exists():
            validate_batch(path, batch)
            continue
        outputs = infer([r["prompt_ids"] for r in batch])
        tmp = path.with_suffix(".part")
        with tmp.open("w", encoding="utf-8") as f:
            for prompt, o in zip(batch, outputs):
                row = dict(prompt)
                ids = row.pop("prompt_ids")
                gen = list(o.token_ids)
                row.update(pred=decode(gen), generated_ids=gen, finish_reason=o.finish_reason,
                           prompt_tokens=len(ids), prompt_sha=digest(ids))
                print(json.dumps(row, ensure_ascii=False), file=f)
        validate_batch(tmp, batch)
        tmp.replace(path)
        print(f"Saved {path.name} ({len(batch)} answers)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.28)
    parser.add_argument("--strict", action="store_true", help="Require the original shuffled prompt hash")
    parser.add_argument("--check-inputs", action="store_true", help="Validate without importing vLLM")
    run(parser.parse_args())
