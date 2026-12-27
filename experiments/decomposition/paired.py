"""Hold the input block, question, three references and four orders fixed.

Each suffix is read once per order. Collect the last row and the row mean from
the very same attention matrices, and compare head-wise and pooled estimates.
"""
import json
import time
from pathlib import Path

import numpy as np

from experiments.calibration.protocol import POS, REFS, digest
from .collect import SEED
from .measure_layers import layer_inputs, read_layers


def shares(x, keep):
    """[row, question, order, layer, head, token] -> [row, reduction, layer, I/S/R/D]."""
    import torch

    def calculate(z):
        b = z.mean(1, keepdim=True)
        i = b.mean(2, keepdim=True)
        c = z - b
        r = c.mean(2, keepdim=True)
        def ms(a):
            return a.square().mean((1, 2, 5))
        energy = torch.stack((ms(i - i.mean(-1, keepdim=True)), ms(b-i),
                              ms(r), ms(c-r)), -1)
        return (energy / energy.sum(-1, keepdim=True)).mean(2)

    y = x.index_select(-1, keep)
    return torch.stack([calculate(y), calculate(y.sum(4, keepdim=True))], dim=1)


def paired(args, manifest):
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("Use the bundled reference for CPU analysis")
    torch.manual_seed(SEED)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    path = args.work / "docs.jsonl"
    docs = {r["doc"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    batches = layer_inputs(path, manifest, tok)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa").eval()
    root = args.out / "measured-pairs"
    root.mkdir(parents=True, exist_ok=True)
    spec = dict(model=args.model, revision=getattr(model.config, "_commit_hash", None),
                torch=str(torch.__version__), transformers=transformers.__version__,
                seed=SEED, device=torch.cuda.get_device_name())
    meta = root / "run.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Use a new directory for a different configuration")
    meta.write_text(json.dumps(spec, indent=2) + "\n")
    start = time.monotonic()
    for count, (row, (ids, maps, long)) in enumerate(zip(manifest, batches, strict=True), 1):
        dest = root / (row["doc"] + ".npz")
        if dest.exists():
            continue
        queries = {q["sid"]: q["input"] for q in docs[row["doc"]]["qs"]}
        texts = REFS["queries"] + [queries[sid] for sid in row["sids"]]
        short = [tok.encode(POS + q + " ", add_special_tokens=False) for q in texts]
        keep = np.setdiff1d(np.arange(len(ids)), maps[:, 0])
        keep = torch.as_tensor(keep, device=model.device)
        grid = read_layers(model, ids, maps, short + long, heads=True)
        # Same prompt set in both wrappers. First three slots contain the references.
        cells = []
        for j in range(3, len(texts)):
            cells.append(torch.stack([shares(g[:, [j, 0, 1, 2]], keep)
                                      for g in grid.chunk(2, dim=1)]))
        a = torch.stack(cells).cpu().numpy()
        if not np.isfinite(a).all() or not np.allclose(a.sum(-1), 1, atol=1e-6):
            raise ArithmeticError("Invalid shares")
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, shares=a, key=digest(row), lengths=[list(map(len, x)) for x in (short, long)])
        dest.with_suffix(".part").replace(dest)
        del grid
        print(f"{count}/{len(manifest)} {row['task']} {time.monotonic()-start:.1f}s "
              f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)


def gather(root, manifest):
    values, sids = [], []
    for row in manifest:
        with np.load(Path(root) / (row["doc"] + ".npz"), allow_pickle=False) as z:
            v = z["shares"]
            if str(z["key"]) != digest(row) or v.shape != (len(row["sids"]), 2, 2, 2, 28, 4):
                raise ValueError("Incompatible measurements")
            values.extend(v)
            sids.extend(row["sids"])
    return np.array(sids), np.stack(values)
