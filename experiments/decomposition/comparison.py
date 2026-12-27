"""Summarize the matched readouts and the reconstruction of the paper protocol."""
from collections import defaultdict
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from experiments.calibration.report import write
from .layers import COMPONENTS, layer_blocks
from .paper_inputs import TASKS
from .study import REFERENCE

ARCHIVES = {
    "paired": "0cbd5cfaad1c6578b498381649797b176a66b8da2dfbe69b88c688fce5a4a43c",
    "prefix": "d043a737750468563a933569163125968dca8217896ee4d8358f7abd0f311559",
    "paper": "881f8859b9d5fdb8b2fc4d0222c1558ad25de07033436838eb0a5b94e9cf418e",
}


def read(name):
    path = REFERENCE / (name + ".npz")
    if sha256(path.read_bytes()).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Changed statistics for {name}")
    return np.load(path, allow_pickle=False)


def summarize(manifest, sids, scores):
    """Group by document before averaging tasks. Preserve any axes after sample."""
    if list(sids) != [sid for m in manifest for sid in m["sids"]] or len(scores) != len(sids):
        raise ValueError("Question order changed")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite observations")
    groups = defaultdict(list)
    start = 0
    for m in manifest:
        stop = start + len(m["sids"])
        groups[m["task"]].append(scores[start:stop].mean(axis=0, dtype=np.float64))
        start = stop
    by_task = {t: 100 * np.mean(v, axis=0) for t, v in groups.items()}
    return {"macro": np.mean(list(by_task.values()), axis=0), **by_task}


def cells(vals):
    return {**dict(zip(COMPONENTS, map(float, vals), strict=True)), "R_plus_D": float(vals[2] + vals[3])}


def readout_report(dest, manifest, sids, scores):
    if scores.shape != (len(sids), 2, 2, 2, 28, 4) or not np.allclose(scores.sum(-1), 1):
        raise ValueError("Incomplete matched readout grid")
    table = summarize(manifest, sids, scores)
    rows = []
    for t, matrix in table.items():
        for i, prompt in enumerate(("short", "task")):
            for j, query_row in enumerate(("last", "mean")):
                for k, heads in enumerate(("individual", "pooled")):
                    v = matrix[i, j, k].mean(0)
                    rows.append(dict(task=t, prompt=prompt, row=query_row, heads=heads, **cells(v)))
    write(dest / "readouts.csv", rows)
    print("Query shares (%) in readouts.csv")
    for r in rows[:8]:
        print(r["prompt"], r["row"], r["heads"], round(float(r["R_plus_D"]), 4))
    return table["macro"]


def prefix_report(dest, manifest, sids, scores, coverage):
    if (scores.shape != (len(sids), 3, 28, 4) or not np.allclose(scores.sum(-1), 1)
            or coverage.shape != (len(sids),) or not ((coverage > 0) & (coverage < 1)).all()):
        raise ValueError("Incomplete prefix grid")
    table = summarize(manifest, sids, scores)
    common = summarize(manifest, sids, coverage)
    rows = []
    for t, matrix in table.items():
        for label, v in zip(("full", "omit_fixed_denominator", "omit_tail_mean"), matrix, strict=True):
            rows.append(dict(task=t, scoring=label, target_common_pct=common[t], **cells(v.mean(0))))
    write(dest / "prefix.csv", rows)
    print("Query shares (%) in prefix.csv", [round(float(r["R_plus_D"]), 4) for r in rows[:3]])
    return table["macro"]


def paper_files(root):
    values, keys = [], []
    names = [f"{t}-{i:02d}" for t in TASKS for i in range(50)]
    for name in names:
        with np.load(Path(root) / (name + ".npz"), allow_pickle=False) as z:
            values.append(z["values"])
            keys.append(str(z["key"]))
    return np.array(names), np.array(keys), np.stack(values)


def paper_report(dest, names, keys, scores):
    expected = [f"{t}-{i:02d}" for t in TASKS for i in range(50)]
    if (list(names) != expected or len(keys) != len(expected) or
            scores.shape != (300, 2, 28, 28, 4) or not np.isfinite(scores).all()):
        raise ValueError("Incomplete paper grid")
    totals = scores.sum(-1)
    if not np.all(np.isclose(totals, 1) | np.isclose(totals, 0)):
        raise ValueError("Inconsistent shares")
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "paper_inputs.csv", [dict(sample=n, input_sha256=k) for n, k in zip(names, keys)])
    mean = 100 * scores.mean(axis=(0, 3), dtype=np.float64)
    write(dest / "paper_layers.csv", [
        dict(mask=mask, layer=layer, **cells(v))
        for mask, matrix in zip(("first_position", "complete_cases"), mean)
        for layer, v in enumerate(matrix)])
    write(dest / "paper_tasks.csv", [
        dict(task=task, **cells(100*scores[i*50:(i+1)*50, 0].mean(axis=(0, 1, 2), dtype=np.float64)))
        for i, task in enumerate(TASKS)])
    print("Head-wise replication (%)", cells(mean[0].mean(0)))
    print("Complete identities (%)", cells(mean[1].mean(0)))
    if find_spec("matplotlib") is not None:
        from .plot import compare
        compare(dest, mean[0])
    return mean


def replay(dest, pooled):
    with read("paired") as z:
        paired = readout_report(dest, layer_blocks(), z["sids"], z["values"])
    with read("prefix") as z:
        prefix = prefix_report(dest, layer_blocks(), z["sids"], z["values"], z["coverage"])
        if find_spec("matplotlib") is not None:
            from .plot import readouts
            readouts(dest, paired, summarize(layer_blocks(), z["sids"], z["values"]))
    # Independent collections of the full-template row mean after pooling heads.
    for other in (paired[1, 1, 1], prefix[0]):
        if not np.allclose(other, pooled, atol=1e-4, rtol=0):
            raise ValueError("Pooled readouts disagree")
    with read("paper") as z:
        paper_report(dest, z["names"], z["keys"], z["values"])


def fresh(args):
    if args.mode == "paper-report":
        paper_report(args.out / args.mode, *paper_files(args.out / "measured-paper"))
        return
    manifest = layer_blocks()[:args.limit]
    label = args.mode if len(manifest) == 261 else f"{args.mode}-first-{len(manifest)}"
    dest = args.out / label
    dest.mkdir(exist_ok=True, parents=True)
    if args.mode == "score-pairs":
        from .paired import paired, gather
        paired(args, manifest)
        readout_report(dest, manifest, *gather(args.out / "measured-pairs", manifest))
    elif args.mode == "score-prefix":
        from .prefix import measure, gather
        measure(args, manifest)
        prefix_report(dest, manifest, *gather(args.out / "measured-prefix", manifest))
