"""Four orthogonal groups of a balanced attention experiment, computed per layer."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.calibration.report import write

COMPONENTS = ("I", "S", "R", "D")


def moments(x, maps):
    """Return unnormalized sums of squares for four nested projections per layer.

    x is [question, order, layer, original token]. Exclude the union of the
    identities seen first in any order so the remaining grid is balanced.
    """
    a = np.asarray(x, dtype=np.float64)
    p = np.asarray(maps)
    if (a.ndim != 4 or a.shape[:2] != (4, 4) or not np.isfinite(a).all()
            or p.shape != (4, a.shape[-1]) or not np.issubdtype(p.dtype, np.integer)
            or not np.all(np.sort(p) == np.arange(a.shape[-1]))
            or not np.array_equal(p[0], np.arange(a.shape[-1]))):
        raise ValueError("Expected four queries and four aligned orders")
    keep = np.ones(a.shape[-1], dtype=bool)
    keep[p[:, 0]] = False
    if keep.sum() < 2:
        raise ValueError("Too few token identities after removing first keys")
    y = a[..., keep]
    y = y - y.mean(axis=(0, 1, 3), keepdims=True)
    def ss(z):
        return (z**2).sum(axis=(0, 1, 3))
    return np.stack([16 * ss(y.mean(axis=(0, 1), keepdims=True)),
                     4 * ss(y.mean(axis=0, keepdims=True)),
                     4 * ss(y.mean(axis=1, keepdims=True)), ss(y)], axis=-1)


def fractions(stats):
    """Convert projections T, TP, TQ and full into disjoint variance shares."""
    t, tp, tq, full = np.moveaxis(stats, -1, 0)
    if np.any(full <= 0) or not np.isfinite(stats).all():
        raise ValueError("Nonfinite statistics or zero total variance")
    values = np.stack((t, tp-t, tq-t, full-tp-tq+t), axis=-1) / full[..., None]
    if np.min(values) < -1e-10 or not np.allclose(values.sum(axis=-1), 1):
        raise ValueError("Inconsistent projection sums")
    return values


def aggregate(manifest, sids, stats):
    """Average within documents, then within tasks, then equally across tasks."""
    docs = defaultdict(list)
    expected = {sid: (m["task"], m["doc"]) for m in manifest for sid in m["sids"]}
    if (len(expected) != len(sids) or set(expected) != set(sids)
            or stats.shape != (len(sids), 28, 4)):
        raise ValueError("Incomplete layer grid")
    for sid, matrix in zip(sids, fractions(stats), strict=True):
        docs[expected[sid]].append(matrix)
    tasks = defaultdict(list)
    for (task, _), values in docs.items():
        tasks[task].append(np.mean(values, axis=0))
    return 100 * np.mean([np.mean(v, axis=0) for v in tasks.values()], axis=0)


def save(dest, curve):
    write(Path(dest) / "layers.csv", [
        {"layer": i, **dict(zip(COMPONENTS, vals)), "R_plus_D": vals[2]+vals[3]}
        for i, vals in enumerate(curve)])


def layer_blocks():
    import hashlib
    import json
    from experiments.calibration.report import identity

    path = Path(__file__).with_name("reference") / "layer_blocks.jsonl"
    raw = path.read_text(encoding="utf-8")
    if hashlib.sha256(raw.encode()).hexdigest() != "1248a59a4dfdf888b0f4091b00c905dee68aa379450dec75ba9bcba8c6b7de72":
        raise ValueError("Layer manifest changed")
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != 261 or {(r["task"], sid): r["doc"] for r in rows for sid in r["sids"]} != identity():
        raise ValueError("Layer cohort changed")
    return rows


def archived_curve():
    import hashlib

    file = Path(__file__).with_name("reference") / "projections.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != "8f68cd1e96f5c685c12c2a7fd0e95017ab82f5e99623833bbd78252adc6f39f3":
        raise ValueError("Layer statistics changed")
    with np.load(file, allow_pickle=False) as data:
        return aggregate(layer_blocks(), data["sids"].tolist(), data["stats"])


def emit(dest, curve):
    from importlib.util import find_spec

    dest.mkdir(parents=True, exist_ok=True)
    save(dest, curve)
    averages = dict(zip(COMPONENTS, curve.mean(0).round(4).tolist()))
    q = curve[:, 2:].sum(axis=1)
    print("Shares of total variance (%)", averages)
    print(f"R+D across layers {q.mean():.4f}%, maximum {q.max():.4f}% at layer {q.argmax()}")
    if find_spec("matplotlib") is not None:
        from .plot import draw
        draw(dest, curve)
