"""Rebuild the six-row appendix from measured per-question counts and per-request times."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .evaluate import f1
from .prepare import COUNTS, cohort
from .protocol import BUDGETS, HERE, MAIN, METHODS

NAMES = dict(POSITIVE="Attn-QA", NN="DAPC (NN)", NQ="Original spans (NQ)",
             P1="One date question (P1)", NA="N/A placeholder", QQ="Three references (QQ)")
MODES = ("first", "fresh", "bg", "kv")
PAIR_TASKS = {"qasper", "multifieldqa_en", "narrativeqa"}


def load(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def identity():
    return {(r["dataset"], r["_id"] if r["dataset"] == "narrativeqa"
             else r["dataset"] + ":" + r["_id"]): r["doc"] for r in cohort()}


def quality(records):
    manifest = identity()
    grid = {}
    for r in records:
        task, sid, b, arm = (r[k] for k in ("task", "sid", "budget", "arm"))
        key = task, sid, b, arm
        if (key in grid or manifest.get((task, sid)) != r["doc"]
                or b not in BUDGETS or arm not in METHODS):
            raise ValueError(f"Unexpected or duplicate QA cell: {key}")
        grid[key] = f1(int(r["shared"]), int(r["predicted"]), int(r["gold"]))
    if len(grid) != len(manifest) * len(METHODS) * len(BUDGETS):
        raise ValueError("Incomplete paired QA grid")
    groups = defaultdict(list)
    for (t, _, b, a), value in grid.items():
        groups[t, b, a].append(value)
    task = {k: mean(v) for k, v in groups.items()}
    macro = {(a, b): mean(task[t, b, a] for t in COUNTS) for a in METHODS for b in BUDGETS}
    return grid, task, macro


def latency(records, budget=None):
    """Mean over repeated requests and budgets, then documents, then tasks."""
    if budget is not None and budget not in BUDGETS:
        raise ValueError("Unexpected timing budget")
    manifest = identity()
    rows = {}
    arms, reps = set(), set()
    selected = defaultdict(set)
    for r in records:
        t, doc, a, sid, m, b = (r[k] for k in ("task", "doc", "arm", "sid", "mode", "budget"))
        rep = int(r["rep"])
        ms = float(r["total_ms"])
        k = t, doc, a, m, b, rep
        if (manifest.get((t, sid)) != doc or not math.isfinite(ms) or ms <= 0
                or m not in MODES or b not in BUDGETS or a not in METHODS or k in rows
                or (m != "first" and t not in PAIR_TASKS)):
            raise ValueError(f"Invalid timing record: {k}")
        rows[k] = ms
        selected[t, doc, m == "first"].add(sid)
        arms.add(a)
        reps.add(rep)
    if arms not in (set(MAIN), set(METHODS)) or reps != set(range(len(reps))):
        raise ValueError("Expected all six or twelve arms and consecutive repetitions")
    for (t, doc, first), sids in selected.items():
        if len(sids) != 1 or (not first and selected.get((t, doc, True), set()) & sids):
            raise ValueError("Cache paths must score the same, distinct second question")
    docs = {t: sorted(d for task, d, first in selected if task == t and first) for t in COUNTS}
    if any(len(v) != (2 if t in PAIR_TASKS else 1) for t, v in docs.items()):
        raise ValueError("Expected nine timing documents, six with two questions")
    means = {}
    seen = 0
    for arm in arms:
        for m in MODES:
            tasks = COUNTS if m == "first" else sorted(PAIR_TASKS)
            vals = []
            for t in tasks:
                by_doc = []
                for doc in docs[t]:
                    keys = [(t, doc, arm, m, b, rep) for b in BUDGETS for rep in sorted(reps)]
                    if any(k not in rows for k in keys):
                        raise ValueError(f"Missing paired duration for {t}/{arm}/{m}")
                    by_doc.append(mean(rows[k] for k in keys if budget is None or k[4] == budget))
                    seen += len(keys)
                vals.append(mean(by_doc))
            means[arm, m] = mean(vals)
    if seen != len(rows):
        raise ValueError("Unexpected timing rows")
    return means


def intervals(grid, dest, budgets=BUDGETS, filename="paired.csv"):
    """Paired document bootstrap with two extra exploratory contrasts for the 2K panel."""
    import numpy as np

    rng = np.random.default_rng(20261224)
    manifest = identity()
    contrast = [("P1", "QQ"), ("NA", "QQ"), ("NA", "NN"), ("NQ", "NN"), ("QQ", "NQ")]
    if tuple(budgets) == ("b2000",):
        contrast.extend([("QQ", "NN"), ("NN", "POSITIVE")])
    curves = []
    for task in sorted(COUNTS):
        ids = sorted(i for t, i in manifest if t == task)
        docs, ix = np.unique([manifest[task, i] for i in ids], return_inverse=True)
        n = len(docs)
        count = rng.multinomial(n, np.full(n, 1 / n), 20000)[:, ix]
        count = np.vstack([np.ones(len(ids)), count])
        values = np.array([[mean(grid[task, i, b, a] - grid[task, i, b, c] for b in budgets)
                            for a, c in contrast] for i in ids])
        curves.append(count @ values / count.sum(1, keepdims=True))
    rows = []
    for (a, b), samples in zip(contrast, np.mean(curves, axis=0).T):
        lo, hi = np.percentile(samples[1:], [2.5, 97.5])
        rows.append(dict(contrast=a + "-" + b, estimate=samples[0], lo95=lo, hi95=hi))
    write(dest / filename, rows)


def report(work, dest, bootstrap=False, plot=False):
    if work:
        path = work / "quality.csv"
        times = work / "timing/requests.csv"
    else:
        ref = HERE / "reference"
        meta = json.loads((ref / "run.json").read_text())
        for name, sha in meta["hashes"].items():
            if hashlib.sha256((ref / name).read_bytes()).hexdigest() != sha:
                raise ValueError(f"Changed reference file: {name}")
        path = ref / "quality.csv.gz"
        times = ref / "timing.csv.gz"
    grid, task, macro = quality(load(path))
    time_rows = load(times) if times.exists() else None
    ms = latency(time_rows) if time_rows is not None else {}
    if not work and not ms:
        raise ValueError("Missing reference times")
    dest.mkdir(exist_ok=True, parents=True)
    rows, tex = [], []
    header = ["Method", "2K", "20%", "Mean F1"]
    if ms:
        header += ["First (ms)", "New question, BG + KV (ms)"]
    md = ["| " + " | ".join(header) + " |", "|---|" + "---:|"*(len(header)-1)]
    best = [max(macro[a, b] for a in MAIN) for b in BUDGETS]
    best.append(max(mean(macro[a, b] for b in BUDGETS) for a in MAIN))
    for arm in MAIN:
        k, r = (macro[arm, b] for b in BUDGETS)
        row = dict(method=arm, b2000=k, r20=r, mean_f1=(k + r) / 2)
        cells = [NAMES[arm], f"{k:.2f}", f"{r:.2f}", f"{row['mean_f1']:.2f}"]
        if ms:
            row.update({m + "_ms": ms[arm, m] for m in MODES})
            cells += [f"{ms[arm, 'first']:.0f}", f"{ms[arm, 'kv']:.0f}"]
            if arm in ("NQ", "P1"):
                tex.append(r"\midrule")
            latex = cells[:]
            for i, value in enumerate((k, r, row["mean_f1"]), 1):
                if value == best[i - 1]:
                    latex[i] = r"\textbf{" + cells[i] + "}"
            tex.append(" & ".join(latex) + r" \\")
        rows.append(row)
        md.append("| " + " | ".join(cells) + " |")
    write(dest / "table.csv", rows)
    write(dest / "tasks.csv", [dict(task=t, arm=a, budget=b, F1=task[t, b, a])
                               for t in COUNTS for a in METHODS for b in BUDGETS])
    origin = "New measurements" if work else "Archived measurements"
    if ms:
        (dest / "rows.tex").write_text("\n".join(tex) + "\n")
    if bootstrap:
        intervals(grid, dest)
        intervals(grid, dest, ("b2000",), "paired_2k.csv")
    table = "\n".join(md)
    (dest / "table.md").write_text(f"## {origin}\n\n{table}\n")
    # The homepage figure uses only the 2K measurements, including the timing rows.
    ms2 = latency(time_rows, "b2000") if ms else {}
    short = []
    for arm in MAIN:
        record = dict(method=arm, f1=macro[arm, "b2000"])
        if ms2:
            record.update({m + "_ms": ms2[arm, m] for m in MODES})
        short.append(record)
    write(dest / "comparison_2k.csv", short)
    if plot:
        from .figure import draw
        draw(dest, short)
    print(origin, table, sep="\n")
    if not ms:
        print("Quality only. Run the timing stage and repeat this command to add measured durations.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", action="store_true", help="Replay the shipped statistics, no model")
    source.add_argument("--work", type=Path, help="Use only new measurements from this directory")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", action="store_true", help="Also compute paired intervals (requires NumPy)")
    parser.add_argument("--plot-2k", action="store_true", help="Render the homepage figure with Matplotlib")
    args = parser.parse_args()
    dest = args.out or (args.work / "report" if args.work else Path("runs/reference/calibration"))
    report(args.work, dest, args.bootstrap, args.plot_2k)
