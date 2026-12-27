"""Keep the entire forward pass fixed and vary the suffix rows used to score a key."""
from os.path import commonprefix
from pathlib import Path

import numpy as np

from experiments.calibration.protocol import digest
from .layers import fractions, moments
from .measure_layers import layer_inputs, read_layers


def read(model, ids, maps, prompts):
    prefix = len(commonprefix(prompts[:3]))
    if any(len(commonprefix([prompts[0], p])) < prefix for p in prompts):
        raise ValueError("Different common prefixes in the same document")
    x = read_layers(model, ids, maps, prompts, exclude_prefix=prefix)
    # x is [question, order, layer, full/tail, token]
    length = np.asarray(list(map(len, prompts)))
    tail = x[:, :, :, 1]
    weighted = tail * ((length-prefix)/length)[:, None, None, None]
    scores = [x[:, :, :, 0], weighted, tail]
    return np.stack([np.stack([fractions(moments(v[[j, 0, 1, 2]], maps))
                              for v in scores]) for j in range(3, len(x))]), prefix, length


def measure(args, manifest):
    import torch
    import transformers
    from .collect import SEED

    if not torch.cuda.is_available():
        raise RuntimeError("Use the bundled reference for CPU analysis")
    torch.manual_seed(SEED)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    batches = layer_inputs(args.work / "docs.jsonl", manifest, tok)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa").eval()
    root = args.out / "measured-prefix"
    root.mkdir(exist_ok=True, parents=True)
    for i, (row, batch) in enumerate(zip(manifest, batches, strict=True), 1):
        dest = root / (row["doc"] + ".npz")
        if dest.exists():
            continue
        values, prefix, lengths = read(model, *batch)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, values=values, prefix=prefix, lengths=lengths,
                                key=digest(row), model=args.model, torch=str(torch.__version__),
                                transformers=transformers.__version__)
        dest.with_suffix(".part").replace(dest)
        print(f"{i}/{len(manifest)} {row['task']} {prefix} rows "
              f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)


def gather(root, manifest):
    values, sids, coverage = [], [], []
    for row in manifest:
        with np.load(Path(root) / (row["doc"] + ".npz"), allow_pickle=False) as z:
            v = z["values"]
            if str(z["key"]) != digest(row) or v.shape != (len(row["sids"]), 3, 28, 4):
                raise ValueError("Incompatible prefix measurements")
            values.extend(v)
            sids.extend(row["sids"])
            coverage.extend(int(z["prefix"]) / z["lengths"][3:])
    return np.array(sids), np.stack(values), np.array(coverage)
