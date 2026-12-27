"""Compute original-order attention and reconstruct every calibration reader prompt."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .prepare import DOCS_SHA
from .protocol import (BUDGETS, HERE, METHODS, MODEL, SEED, TEMPLATES, choose, decode,
                       digest, make_refs, scores, suffix)
from .timing import groups, profile


def questions(tok, doc):
    task = doc["dataset"]
    refs = make_refs(tok, task, ("N", "Q", "NA"))
    queries = [suffix(tok, task, q["input"]) for q in doc["qs"]]
    if any(digest(ids) != q["sha"] for ids, q in zip(queries, doc["qs"])):
        raise ValueError(f"Question suffix changed for {doc['doc']}")
    return refs["N"] + refs["Q"] + refs["NA"] + queries


def score_document(model, doc, queries):
    """Score one set of equally sized chunks at a time, reusing each source prefill."""
    import torch
    from transformers import DynamicCache

    x = np.empty((len(queries), len(doc["ids"])), dtype=np.float32)
    start = 0
    with torch.inference_mode():
        for blocks in groups(doc["ids"]):
            b, n = len(blocks), len(blocks[0])
            src = torch.tensor(blocks, device=model.device)
            cache = model(input_ids=src, past_key_values=DynamicCache(), use_cache=True,
                          num_logits_to_keep=1, output_attentions=False,
                          return_dict=True).past_key_values
            for j, query in enumerate(queries):
                x[j, start:start+b*n] = profile(model, cache, b, n, query)
            start += b * n
            del cache
    if start != len(doc["ids"]) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Incomplete or non-finite attention")
    return x


def score(args, tok, docs):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    torch.manual_seed(SEED)
    folder = args.work / "vectors"
    folder.mkdir(exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa").eval()
    run = dict(model=str(args.model), device=torch.cuda.get_device_name(),
               revision=getattr(model.config, "_commit_hash", None),
               transformers=transformers.__version__, torch=str(torch.__version__),
               templates=digest(TEMPLATES), attention="sdpa+eager", seed=SEED)
    meta = folder / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != run:
        raise ValueError("Different model or scoring environment. Choose a new work directory.")
    if not meta.exists() and any(folder.glob("*.npz")):
        raise ValueError("Unidentified vectors. Use the pack stage or a new work directory.")
    meta.write_text(json.dumps(run, indent=2) + "\n")
    for i, doc in enumerate(docs, 1):
        dest = folder / (doc["doc"] + ".npz")
        if dest.exists():
            load(dest, tok, doc)
            continue
        seq = questions(tok, doc)
        x = score_document(model, doc, seq)
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(f, x=x, sids=[q["sid"] for q in doc["qs"]], lengths=list(map(len, seq)),
                     doc=doc["doc"], dataset=doc["dataset"])
        tmp.replace(dest)
        print(f"Scored {i}/{len(docs)} {doc['dataset']} ({len(doc['ids'])} tokens)", flush=True)


def load(path, tok, doc):
    with np.load(path, allow_pickle=False) as z:
        x = z["x"]
        if (str(z["doc"]) != doc["doc"] or str(z["dataset"]) != doc["dataset"]
                or z["sids"].tolist() != [q["sid"] for q in doc["qs"]]
                or z["lengths"].tolist() != list(map(len, questions(tok, doc)))
                or x.shape != (5 + len(doc["qs"]), len(doc["ids"]))
                or x.dtype != np.float32 or not np.isfinite(x).all() or x.min() < 0):
            raise ValueError(f"Incompatible attention file: {path}")
        return x


def render(tok, d, q, arm, budget, ix, text):
    raw = TEMPLATES[d["dataset"]]["reader"].format(context=text, input=q["input"])
    ids = tok.apply_chat_template([{"role": "user", "content": raw}],
                                  tokenize=True, add_generation_prompt=True)
    if len(ids) + 128 > 16384:
        raise ValueError(f"Input exceeds the reader window for {q['sid']}")
    return dict(sid=q["sid"], dataset=d["dataset"], doc=d["doc"], arm=arm, budget=budget,
                selection=digest(ix), expected_sha=digest(ids), prompt_ids=ids)


def pack_doc(d, tok, x):
    bases = {"N": x[0], "P1": x[1], "Q": x[1:4].mean(0, dtype=np.float64), "NA": x[4]}
    for j, q in enumerate(d["qs"]):
        s = scores(x[5+j], bases)
        for arm in METHODS:
            for b in BUDGETS:
                ix, text = choose(tok, d["ids"], d["eligible"], s, q["sid"], arm, b)
                yield render(tok, d, q, arm, b, ix, text)


def pilot_rows(docs, tok):
    """Restore the interleaved Qasper pilot requests, excluded from the twelve QA arms."""
    by_id = {q["sid"]: (d, q) for d in docs for q in d["qs"]}
    with gzip.open(HERE / "reference/pilot_positions.jsonl.gz", "rt", encoding="utf-8") as f:
        for pilot in map(json.loads, f):
            d, q = by_id[pilot["sid"]]
            ix = pilot["ix"]
            row = render(tok, d, q, "soft7", pilot["budget"], ix, decode(tok, d["ids"], ix))
            if row["expected_sha"] != pilot["sha"]:
                raise ValueError("Pilot reader inputs do not match the frozen template")
            yield row


def write_rows(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=out)
    tmp.replace(path)


def pack_one(doc, tok, vector_dir, out_dir):
    x = load(vector_dir / (doc["doc"] + ".npz"), tok, doc)
    rows = list(pack_doc(doc, tok, x))
    write_rows(out_dir / (doc["doc"] + ".jsonl"), rows)
    return [((r["sid"], r["arm"], r["budget"]), (r["selection"], r["expected_sha"])) for r in rows]


def pack_part(model, docs, vector_dir, out_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    return [r for d in docs for r in pack_one(d, tok, vector_dir, out_dir)]


def pack(args, tok, docs):
    folder = args.work / "prompts"
    folder.mkdir(exist_ok=True)
    with gzip.open(HERE / "reference/quality.csv.gz", "rt", encoding="utf-8") as f:
        reference = {(r["sid"], r["arm"], r["budget"]): (r["selection"], r["prompt_sha"])
                     for r in csv.DictReader(f)}
    vectors = args.vectors or args.work / "vectors"
    workers = min(len(docs), args.workers)
    if workers == 1:
        pairs = [r for d in docs for r in pack_one(d, tok, vectors, folder)]
    else:
        import multiprocessing
        # Distribute documents by question count. Each process writes distinct files.
        parts = [[] for _ in range(workers)]
        lengths = [0] * workers
        for doc in sorted(docs, key=lambda d: -len(d["qs"]) * len(d["ids"])):
            i = lengths.index(min(lengths))
            parts[i].append(doc)
            lengths[i] += len(doc["qs"]) * len(doc["ids"])
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            groups_out = pool.starmap(pack_part, [(args.model, part, vectors, folder) for part in parts])
        pairs = [r for chunk in groups_out for r in chunk]
    total = len(pairs)
    matched = sum(reference[key] == pair for key, pair in pairs)
    if len(docs) == 261:
        write_rows(args.work / "pilot.jsonl", pilot_rows(docs, tok))
    result = dict(questions=sum(len(d["qs"]) for d in docs), prompts=total,
                  matched_selection_and_prompt=matched)
    (args.work / "pack.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if args.strict and matched != total:
        raise ValueError("Selection or input hashes differ. Check weights and attention backend.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "pack", "both"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, help="Existing attention directory, only for pack")
    parser.add_argument("--strict", action="store_true", help="Require historical selection and prompt hashes")
    parser.add_argument("--limit-docs", type=int, help="Engineering check only, no full report")
    parser.add_argument("--workers", type=int, default=1, help="CPU processes for packing prompts")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected at least one worker")
    if args.vectors and args.stage != "pack":
        parser.error("--vectors is for pack only")
    path = args.work / "docs.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DOCS_SHA:
        raise ValueError("Recreate the cohort with the prepare command")
    docs = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    if args.limit_docs is not None and not 1 <= args.limit_docs <= len(docs):
        parser.error("--limit-docs is outside the cohort")
    docs = docs[:args.limit_docs]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if args.stage != "pack":
        score(args, tok, docs)
    if args.stage != "score":
        pack(args, tok, docs)


if __name__ == "__main__":
    main()
