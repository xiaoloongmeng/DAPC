"""Qwen2 replication of the additive head-wise experiment in Appendix B.2."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments.calibration.protocol import MODEL
from .paper_inputs import TASKS


def read_last(model, ids, lengths, suffix, counts, maps):
    """Return [question, order, layer, head, source identity] with invalid entries zeroed.

    Right padding has no influence on real prefill tokens. Mask these pad keys
    for each suffix and place its RoPE positions just after the unpadded source.
    """
    import torch
    from transformers import DynamicCache

    b, n = ids.shape
    cfg = model.config
    h, d = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    device = model.device
    real = torch.as_tensor(lengths, device=device, dtype=torch.long)
    valid = torch.arange(n, device=device)[None] < real[:, None]
    mapping = torch.as_tensor(maps, device=device, dtype=torch.long)[:, None, :]
    index = mapping.clamp_min(0).expand(-1, h, -1)
    queries = {}

    def capture(i):
        def hook(module, args, value):
            queries[i] = value[:, -1].reshape(b, h, d)
        return hook

    with torch.inference_mode():
        cache = model(input_ids=torch.as_tensor(ids, device=device, dtype=torch.long),
                      past_key_values=DynamicCache(), use_cache=True,
                      output_attentions=False, num_logits_to_keep=1).past_key_values
        handles = [layer.self_attn.q_proj.register_forward_hook(capture(i))
                   for i, layer in enumerate(model.model.layers)]
        try:
            grid = []
            freq = model.model.rotary_emb.inv_freq.float()
            for row, m in zip(suffix, counts, strict=True):
                pos = real[:, None] + torch.arange(int(m), device=device)
                mask = torch.cat([valid, torch.ones_like(pos, dtype=torch.bool)], 1)
                model(input_ids=torch.as_tensor(row[:m], device=device, dtype=torch.long).expand(b, -1),
                      attention_mask=mask.long(), position_ids=pos, past_key_values=cache,
                      use_cache=True, output_attentions=False, num_logits_to_keep=1)
                angles = (pos[:, -1:].float() * freq).repeat(1, 2)[:, None, :]
                cos = angles.cos().to(model.dtype)
                sin = angles.sin().to(model.dtype)
                layers = []
                for i in range(cfg.num_hidden_layers):
                    q = queries.pop(i)
                    half = torch.cat((-q[..., d//2:], q[..., :d//2]), dim=-1)
                    q = q * cos + half * sin
                    k = cache.key_cache[i]
                    logits = (q.reshape(b, k.shape[1], -1, d) @ k.transpose(-1, -2))
                    logits = logits.reshape(b, h, -1).div_(d**.5)
                    logits.masked_fill_(~mask[:, None, :], float("-inf"))
                    attn = torch.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype)
                    layers.append(attn.gather(2, index).masked_fill_(mapping < 0, 0))
                grid.append(torch.stack(layers, dim=1))
                cache.crop(n)
                if cache.get_seq_length() != n:
                    raise ValueError("KV cache did not reset")
            return torch.stack(grid)
        finally:
            for hook in handles:
                hook.remove()


def split(grid, maps):
    """Group the paper's seven terms, also compute a complete-case sensitivity check.

    A missing identity in one permutation is missing for *every* query. On
    this mask Q+TQ equals the energy of the order-averaged query residual.
    Keep the original P and TP formulas separately for the unbalanced case.
    """
    import torch

    valid = torch.as_tensor(maps >= 0, device=grid.device)[None, :, None, None, :]
    if valid.all(1).sum() < 2:
        raise ValueError("Not enough complete identities")

    def calculate(x, mask):
        q = x.shape[0]
        counts = mask.sum(1, keepdim=True)
        def ss(z):
            return (z.square() * mask).sum((0, 1, 4))
        tp = x.mean(0, keepdim=True)
        t = (tp * mask).sum(1, keepdim=True) / counts.clamp_min(1)
        p = (tp * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)
        avg = (tp * mask).sum((1, 4), keepdim=True) / mask.sum()
        tq = (x * mask).sum(1, keepdim=True) / counts.clamp_min(1)
        total = ss(x-avg)
        i = q * ss(t-avg)
        s = q * (ss(p-avg) + ss(tp-t-p+avg))
        r = ss(tq-t)
        divisor = total.clamp_min(1e-15)
        return torch.stack([i, s, r, total-i-s-r], dim=-1).div(divisor[..., None]).masked_fill(
            (total <= 1e-15)[..., None], 0.)

    # Layer chunks bound memory for 12 × 10 × 28 × 28 × 2048 grids.
    results = []
    for chunk in grid.split(4, dim=2):
        x = chunk.double()
        results.append(torch.stack([calculate(x, valid),
                                    calculate(x, valid.all(1, keepdim=True).expand_as(valid))]))
    return torch.cat(results, dim=1).cpu().numpy()


def run(args):
    import torch
    import transformers

    if not 0 <= args.rank < args.shards:
        raise ValueError("Invalid shard")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the bundled reference for CPU analysis")
    torch.manual_seed(42)
    args.out.mkdir(parents=True, exist_ok=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa").eval()
    config = dict(model=args.model, revision=getattr(model.config, "_commit_hash", None),
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  device=torch.cuda.get_device_name(), seed=42)
    meta = args.out / f"run-{args.rank}.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("Use a new directory for a different configuration")
    meta.write_text(json.dumps(config, indent=2) + "\n")
    names = [f"{t}-{i:02d}" for i in range(50)
             for t in TASKS[i % 6:] + TASKS[:i % 6]][args.rank::args.shards]
    start = time.monotonic()
    for i, name in enumerate(names, 1):
        path = args.inputs / (name + ".npz")
        dest = args.out / path.name
        with np.load(path, allow_pickle=False) as data:
            a = [data[k] for k in ("ids", "lengths", "suffix", "counts", "maps")]
            key = hashlib.sha256(b"".join(v.tobytes() for v in a)).hexdigest()
            if key != str(data["key"]):
                raise ValueError(f"Input changed for {name}")
        if dest.exists():
            with np.load(dest, allow_pickle=False) as saved:
                if str(saved["key"]) != key:
                    raise ValueError(f"Input changed for {name}")
            continue
        grid = read_last(model, *a)
        values = split(grid, a[-1])
        del grid
        if values.shape != (2, 28, 28, 4) or not np.isfinite(values).all():
            raise ArithmeticError(f"Bad shares for {name}")
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, values=values, key=key)
        dest.with_suffix(".part").replace(dest)
        print(f"{i}/{len(names)} {name} {time.monotonic()-start:.1f}s "
              f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
              (100 * values[0].mean((0, 1))).round(3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--inputs", type=Path, default=Path("runs/decomposition/paper-inputs"))
    parser.add_argument("--out", type=Path, default=Path("runs/decomposition/measured-paper"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    run(parser.parse_args())
