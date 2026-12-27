"""Rebuild the fixed block, order maps and suffixes from the public calibration cohort."""
from functools import lru_cache
import hashlib
import json

import numpy as np

from dapc.decomposition import align
from experiments.calibration.prepare import DOCS_SHA
from experiments.calibration.protocol import digest, make_refs, suffix
from experiments.calibration.quality import score_document

SIZE = 1024
BATCH = 8
SEED = 20261027


def orders(ids, decode_one, task, doc, chunk):
    """Draw three within-chunk orders on complete original token-ID segments."""
    ix = np.arange(len(ids), dtype="<i4")
    ends = [i + 1 for i, tok in enumerate(ids[:-1])
            if any(c in decode_one(int(tok)) for c in ".!?\n")]
    units = np.split(ix, ends)
    result = [ix]
    for j in range(1, 4):
        key = str([SEED, task, doc, chunk]) + ":" + str(j)
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        perm = np.random.default_rng(seed).permutation(len(units))
        if len(units) > 1 and np.array_equal(perm, np.arange(len(units))):
            perm = np.roll(perm, 1)
        result.append(np.concatenate([units[i] for i in perm]))
    return np.stack(result)


def inputs(path, manifest, tokenizer):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DOCS_SHA:
        raise ValueError("Prepare the fixed calibration cohort first")
    docs = {r["doc"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}

    @lru_cache(None)
    def decode_one(t):
        return tokenizer.decode([t])

    for r in manifest:
        task, key, chunk = r["task"], r["doc"], r["chunk"]
        row = docs[key]
        chosen = min(row["qs"], key=lambda q: hashlib.sha256(str([122323, q["sid"]]).encode()).digest())
        if chosen["sid"] != r["sid"] or row["dataset"] != task:
            raise ValueError("Question or task changed")
        target = suffix(tokenizer, task, chosen["input"])
        if digest(target) != chosen["sha"]:
            raise ValueError("Target suffix changed")
        refs = make_refs(tokenizer, task, ("N", "Q"))
        # Recreate just the batch containing the chosen block to preserve batch shape.
        begin = chunk // BATCH * BATCH
        end = min(begin + BATCH, len(row["ids"]) // SIZE)
        group = np.array(row["ids"][begin*SIZE:end*SIZE]).reshape(-1, SIZE)
        maps = np.stack([orders(ids, decode_one, task, key, begin+i) for i, ids in enumerate(group)])
        index = chunk - begin
        if hashlib.sha256(maps[index].tobytes()).hexdigest() != r["maps_sha256"]:
            raise ValueError(f"Order mismatch for {key}, block {chunk}")
        yield group, maps, index, [target, *refs["Q"], *refs["N"]]


def measure(model, group, maps, index, prompts):
    positive = np.empty((4, 4, SIZE), dtype=np.float32)
    for j in range(4):
        seq = np.take_along_axis(group, maps[:, j], axis=1).ravel().tolist()
        # A negative reference is needed only in the original order.
        x = score_document(model, {"ids": seq}, prompts if j == 0 else prompts[:4])
        block = x[:, index*SIZE:(index+1)*SIZE]
        positive[:, j] = block[:4]
        if j == 0:
            negative = block[4].copy()
    return align(positive, maps[index]), negative


def run(args, manifest):
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    batches = inputs(args.work / "docs.jsonl", manifest, tok)
    if args.mode == "check-inputs":
        from .measure_layers import layer_inputs
        from .layers import layer_blocks
        layers = layer_inputs(args.work / "docs.jsonl", layer_blocks()[:len(manifest)], tok)
        print(f"Verified {sum(1 for _ in batches)} signed and {sum(1 for _ in layers)} layer blocks, suffixes and order maps")
        return

    import torch
    from experiments.calibration.protocol import SEED as MODEL_SEED

    torch.manual_seed(MODEL_SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("Fresh scoring needs a BF16 CUDA device. Use reference for CPU replay.")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa").eval()
    cache = args.out / "measured"
    cache.mkdir(parents=True, exist_ok=True)
    spec = dict(model=args.model, torch=str(torch.__version__), transformers=transformers.__version__,
                revision=getattr(model.config, "_commit_hash", None), seed=SEED, batch=BATCH,
                device=torch.cuda.get_device_name(), input_sha=DOCS_SHA)
    config = cache / "run.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("Use a new output directory for a different configuration")
    config.write_text(json.dumps(spec, indent=2) + "\n")
    pos, neg = [], []
    for i, (row, batch) in enumerate(zip(manifest, batches, strict=True), 1):
        file = cache / (row["doc"] + ".npz")
        if not file.exists():
            x, l = measure(model, *batch)
            tmp = file.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, positive=x, negative=l, block=digest(row))
            tmp.replace(file)
        with np.load(file, allow_pickle=False) as data:
            if str(data["block"]) != digest(row):
                raise ValueError("Selected document or order changed")
            pos.append(data["positive"])
            neg.append(data["negative"])
        print(f"{i}/{len(manifest)} {row['task']}", flush=True)
    return np.stack(pos), np.stack(neg)
