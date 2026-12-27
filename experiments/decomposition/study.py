"""Replay the matched-block analysis and export signed scores for each token."""
import hashlib
import json
from pathlib import Path

import numpy as np

from dapc.decomposition import decompose, variance_shares
from dapc.selection import scores
from experiments.calibration.report import identity, write

REFERENCE = Path(__file__).resolve().parent / "reference"
BLOCKS_SHA = "9fb40977ddc40fcfefa4f8e5bb8bb84be7aebdc8cb105afb12c4ddb71026e59c"
ATTENTION_SHA = "6cac5708fd20634ab66cfb5baa6595afa899faeeeb4cd74b5719acce31577e28"


def blocks():
    path = REFERENCE / "blocks.jsonl"
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != BLOCKS_SHA:
        raise ValueError("Unexpected block manifest")
    records = list(map(json.loads, text.splitlines()))
    manifest = identity()
    if (len(records) != 261 or len({r["doc"] for r in records}) != 261
            or any(manifest[(r["task"], r["sid"])] != r["doc"] for r in records)):
        raise ValueError("Unexpected cohort")
    return records


def reference():
    path = REFERENCE / "attention.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ATTENTION_SHA:
        raise ValueError("Unexpected archived profiles")
    with np.load(path, allow_pickle=False) as data:
        return data["positive"], data["negative"]


def analyze_block(x, negative):
    """Evaluate anchor overlap on the full block and the Q margin in the interior."""
    parts = decompose(x)
    a = x[0, 0].astype(float)
    f = x[1:, 0].mean(axis=0, dtype=np.float64)
    q = parts["R"] + parts["D"]
    v = f - negative
    # The quality experiment subtracts the two original single profiles in FP32.
    profile = scores(x[0, 0], {"N": negative, "Q": f})
    errors = [np.max(abs(a - sum(parts.values()))), np.max(abs(q - profile["Q"])),
              np.max(abs((a - negative) - (v + 4 * q / 3)))]
    if max(errors) > 1e-9:
        raise ArithmeticError("Signed decomposition or calibration identity failed")

    def top(values):
        return np.argsort(-values, kind="stable")[:204]

    n = top(profile["N"])
    rank = 8 + np.argsort(-profile["Q"][8:-8], kind="stable")
    def gap(z):
        return float(z[rank[:204]].mean() - z[rank[204:408]].mean())

    metrics = dict(overlap_NV=float(np.isin(n, top(v)).mean()),
                   overlap_NQ=float(np.isin(n, top(profile["Q"])).mean()),
                   gap_R=gap(parts["R"]), gap_D=gap(parts["D"]), gap_Q=gap(q))
    return parts, metrics, errors


def aggregate(rows):
    """Macro over tasks, averaging documents within task. Ratios use pooled gaps."""
    tasks = sorted({r["task"] for r in rows})
    def macro(key):
        return float(np.mean([np.mean([r[key] for r in rows if r["task"] == t]) for t in tasks]))
    denom = macro("gap_Q")
    if denom <= 0:
        raise ValueError("The selected Q margin must be positive")
    return dict(documents=len(rows), tasks=len(tasks), overlap_NV_pct=100*macro("overlap_NV"),
                overlap_NQ_pct=100*macro("overlap_NQ"), R_gap_pct=100*macro("gap_R")/denom,
                D_gap_pct=100*macro("gap_D")/denom)


def report(out, manifest, positive, negative, label):
    rows, effects, errors, variances = [], [], [], []
    n = len(manifest)
    if (positive.shape != (n, 4, 4, 1024) or negative.shape != (n, 1024) or n == 0
            or not np.isfinite(negative).all() or negative.min() < 0 or positive.min() < 0):
        raise ValueError("Expected nonnegative profiles from all four prompts and orders")
    for item, x, neg in zip(manifest, positive, negative):
        components, metrics, err = analyze_block(x, neg)
        rows.append({**item, **metrics})
        effects.append(np.stack(list(components.values())))
        errors.append(err)
        variances.append({"doc": item["doc"], **variance_shares(x)})
    dest = out / label
    dest.mkdir(parents=True, exist_ok=True)
    arr = np.stack(effects)
    np.savez_compressed(dest / "components.npz", **dict(zip(("I", "S", "R", "D"), arr.transpose(1, 0, 2))))
    write(dest / "blocks.csv", rows)
    write(dest / "variance.csv", variances)
    summary = dict(source=label, **aggregate(rows),
                   max_error=dict(zip(("A", "Q", "N"), np.max(errors, axis=0).tolist())))
    text = json.dumps(summary, indent=2)
    (dest / "summary.json").write_text(text + "\n")
    print(text)
    return summary
