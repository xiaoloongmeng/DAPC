"""Regenerate per-layer projections on the matched diagonal of the order experiment."""
import hashlib
import json
from functools import lru_cache

import numpy as np

from experiments.calibration.prepare import DOCS_SHA
from experiments.calibration.protocol import digest, make_refs, suffix
from .collect import SEED, SIZE, orders
from .layers import aggregate, moments


def layer_inputs(path, manifest, tokenizer):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DOCS_SHA:
        raise ValueError("Prepare the fixed calibration cohort first")
    docs = {r["doc"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}

    @lru_cache(None)
    def decode_one(t):
        return tokenizer.decode([t])

    for item in manifest:
        doc = docs[item["doc"]]
        task, key = item["task"], item["doc"]
        def priority(index):
            value = json.dumps([SEED, "mechanism_chunk", task, key, index])
            return hashlib.sha256(value.encode()).digest()
        block = min(range(len(doc["ids"]) // SIZE), key=priority)
        if block != item["chunk"] or doc["dataset"] != task:
            raise ValueError("Layer block changed")
        ids = np.asarray(doc["ids"][SIZE*block:SIZE*(block+1)])
        maps = orders(ids, decode_one, task, key, block)
        if hashlib.sha256(maps.tobytes()).hexdigest() != item["maps_sha256"]:
            raise ValueError("Layer order changed")
        by_id = {q["sid"]: q for q in doc["qs"]}
        prompts = make_refs(tokenizer, task, ("Q",))["Q"]
        for sid in item["sids"]:
            prompt = suffix(tokenizer, task, by_id[sid]["input"])
            if digest(prompt) != by_id[sid]["sha"]:
                raise ValueError("Question changed")
            prompts.append(prompt)
        yield ids, maps, prompts


def read_layers(model, ids, maps, prompts, *, heads=False, exclude_prefix=None):
    """Read the Qwen2 layer profiles without changing the native SDPA trajectory.

    The four batch elements each use their own original rotary geometry.
    Cached keys already include their rotation. Reorder them to canonical token
    order before recomputing the causal softmax with the matching rotated queries.
    """
    import torch
    from transformers import DynamicCache

    if exclude_prefix is not None and (heads or not 0 < exclude_prefix < min(map(len, prompts))):
        raise ValueError("Trimming is only supported for pooled, nonempty suffixes")
    b, n = maps.shape
    if n != len(ids) or not np.all(np.sort(maps) == np.arange(n)):
        raise ValueError("Invalid source mapping")
    inv = torch.tensor(np.argsort(maps, axis=1).copy(), device=model.device)
    cfg = model.config
    h = cfg.num_attention_heads
    d = cfg.hidden_size // h
    queries = {}
    results = []
    def capture(i):
        def hook(module, args, value):
            queries[i] = value.view(b, -1, h, d).transpose(1, 2)
        return hook

    with torch.inference_mode():
        cache = model(input_ids=torch.tensor(ids[maps], device=model.device),
                      past_key_values=DynamicCache(), use_cache=True,
                      output_attentions=False, num_logits_to_keep=1).past_key_values
        handles = [layer.self_attn.q_proj.register_forward_hook(capture(i))
                   for i, layer in enumerate(model.model.layers)]
        try:
            freq = model.model.rotary_emb.inv_freq.float()
            for tokens in prompts:
                m = len(tokens)
                mask = torch.ones((b, n + m), dtype=torch.long, device=model.device)
                model(input_ids=torch.tensor([tokens] * b, device=model.device), attention_mask=mask,
                      past_key_values=cache, use_cache=True, output_attentions=False, num_logits_to_keep=1)
                pos = torch.arange(n, n + m, device=model.device)
                angles = (pos.float()[:, None] * freq).repeat(1, 2)
                future = pos[None, :] > pos[:, None]
                layers = []
                for i in range(cfg.num_hidden_layers):
                    q = queries.pop(i)
                    half = torch.cat((-q[..., d//2:], q[..., :d//2]), dim=-1)
                    q = q * angles.cos().to(q.dtype) + half * angles.sin().to(q.dtype)
                    keys = cache.key_cache[i]
                    src = keys.gather(2, inv[:, None, :, None].expand(-1, keys.shape[1], -1, d))
                    k = torch.cat((src, keys[:, :, n:]), dim=2)
                    k = k.repeat_interleave(h // keys.shape[1], dim=1)
                    logits = (q @ k.transpose(-1, -2)) / d**.5
                    logits[..., n:].masked_fill_(future, float("-inf"))
                    attn = torch.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype)
                    mean = attn[..., :n].float().mean(2)
                    if exclude_prefix is not None:
                        tail = attn[..., exclude_prefix:, :n].float().mean(2)
                        layers.append(torch.stack([mean.sum(1), tail.sum(1)], dim=1))
                    elif heads:
                        layers.append(torch.stack((attn[:, :, -1, :n].float(), mean)))
                    else:
                        layers.append(mean.sum(1))
                if heads:
                    results.append(torch.stack(layers, dim=2))
                else:
                    results.append(torch.stack(layers, dim=1).cpu().numpy())
                cache.crop(n)
                if cache.get_seq_length() != n:
                    raise ValueError("Suffix changed the source cache")
        finally:
            for hook in handles:
                hook.remove()
    return torch.stack(results, dim=1) if heads else np.stack(results)


def score_layers(args, manifest):
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("Fresh measurement needs a BF16 CUDA GPU. Use reference for offline analysis.")
    torch.manual_seed(SEED)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    batches = layer_inputs(args.work / "docs.jsonl", manifest, tok)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa").eval()
    cache = args.out / "measured-layers"
    cache.mkdir(exist_ok=True, parents=True)
    spec = dict(model=args.model, revision=getattr(model.config, "_commit_hash", None),
                torch=str(torch.__version__), transformers=transformers.__version__,
                seed=SEED, source=DOCS_SHA, device=torch.cuda.get_device_name())
    meta = cache / "run.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Use a new directory for a different configuration")
    meta.write_text(json.dumps(spec, indent=2) + "\n")
    sids, stats = [], []
    for i, (row, batch) in enumerate(zip(manifest, batches, strict=True), 1):
        path = cache / (row["doc"] + ".npz")
        if not path.exists():
            x = read_layers(model, *batch)
            cells = [moments(x[[j, 0, 1, 2]], batch[1]) for j in range(3, len(x))]
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, stats=np.stack(cells), key=digest(row))
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["key"]) != digest(row):
                raise ValueError("Layer block identity mismatch")
            stats.extend(saved["stats"])
        sids.extend(row["sids"])
        print(f"{i}/{len(manifest)} {row['task']}", flush=True)
    return aggregate(manifest, sids, np.stack(stats))
