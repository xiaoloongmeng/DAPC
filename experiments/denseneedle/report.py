"""Reconstruct the two observational panels from archived or new experimental data."""
from __future__ import annotations

import csv
import json
from collections import Counter
from math import sqrt
from statistics import mean, stdev

from .data import ROOT, digest, jsonl, write_jsonl

ARCHIVE = ROOT / "reference"
DISPLAY = {"vanilla (original)": "Vanilla", "attn": "Attn",
           "attn-qa": "Attn-QA", "p-contrast-qa": "CAD"}
OUTCOMES = ("correct", "missing", "truncated", "extra")


def outcome(prediction, answer, value_tokens, keep):
    """B.3, Eq. (4). Correctness always takes precedence over source retention."""
    if not answer or not value_tokens:
        raise ValueError("Missing answer or value span")
    count = len(set(value_tokens).intersection(keep))
    if answer in prediction:
        return "correct"
    if count == 0:
        return "missing"
    if count < len(value_tokens):
        return "truncated"
    return "extra"


def summarize(method, scores):
    if not scores:
        raise ValueError("Empty scores")
    bins = [[] for _ in range(10)]
    regions = [[] for _ in range(3)]
    for position, em in scores:
        if not 0 <= position <= 1 or em not in (0, 1):
            raise ValueError("Invalid relative position or EM")
        bins[min(int(position * 10), 9)].append(em)
        regions[min(int(position * 3), 2)].append(em)
    table = []
    for b, vals in enumerate(bins):
        # Match the figure script. This descriptive interval treats questions as independent.
        half = 196 * stdev(vals) / sqrt(len(vals)) if len(vals) >= 2 else None
        table.append(dict(method=method, bin=b, midpoint=(b+0.5)/10, n=len(vals), correct=int(sum(vals)),
                          accuracy_pct=100*mean(vals) if vals else None, halfwidth_pp=half))
    h, m, t = [100*mean(vals) if vals else None for vals in regions]
    gap = max(h, t) - m if None not in [h, m, t] else None
    return table, dict(method=method, n=len(scores), accuracy_pct=100*mean(y for _, y in scores),
                       head_pct=h, middle_pct=m, tail_pct=t, bias_gap_pp=gap)


def archived():
    path = ARCHIVE / "position_em.json"
    if digest(path) != "8c8d1df3c9e399d9e9b1d6b9ecd09f918cc1f041e0a5429402c91cfda787de22":
        raise ValueError("Unexpected position archive")
    if digest(ARCHIVE / "failure_pct.csv") != "a48f1b8a49eb4dd58bc4ec7f7c179840ad72888635c08c8a6ab1ec3cee520702":
        raise ValueError("Unexpected failure archive")
    raw = json.loads(path.read_text())
    scores = {}
    for source, name in DISPLAY.items():
        cells = raw[source]
        if set(map(float, cells)) != {i/49 for i in range(50)} or any(len(v)!=50 for v in cells.values()):
            raise ValueError("Incomplete historical panel")
        scores[name] = [(float(pos), y) for pos, vals in cells.items() for y in vals]
    with (ARCHIVE / "failure_pct.csv").open() as f:
        fractions = [{k: v if k == "method" else float(v) for k, v in row.items()}
                     for row in csv.DictReader(f)]
    return scores, fractions


def verified_rows(out, methods):
    data = json.loads((out / "dataset.json").read_text())
    run = json.loads((out / "compress.json").read_text())
    reader = json.loads((out / "reader.json").read_text())
    if run["dataset"] != data or run["selections_sha256"] != reader["selections_sha256"]:
        raise ValueError("Dataset, selections or reader came from a different run")
    for stem, meta in (("contexts", data), ("examples", data), ("selections", run), ("predictions", reader)):
        if digest(out / (stem+".jsonl")) != meta[stem + "_sha256"]:
            raise ValueError(f"{stem}.jsonl changed")
    samples = {e["_id"]: e for e in jsonl(out / "examples.jsonl")}
    if len(samples) != data["contexts"] * data["pairs"]:
        raise ValueError("Incomplete data")
    answers = {}
    for prediction in jsonl(out / "predictions.jsonl"):
        key = prediction["id"], prediction["method"]
        if key in answers:
            raise ValueError(f"Duplicate prediction {key}")
        answers[key] = prediction["prediction"]
    required = {(i, m) for i in samples for m in methods}
    if required != set(answers):
        raise ValueError("Incomplete or additional predictions")
    for r in jsonl(out / "selections.jsonl"):
        key = r["id"], r["method"]
        if key not in required:
            raise ValueError(f"Duplicate or unexpected selection {key}")
        required.remove(key)
        sample = samples[r["id"]]
        gold = sample["answer"]
        value = r["value_tokens"]
        keep = r["keep"]
        n = r["source_tokens"]
        if (not keep or keep != sorted(set(keep)) or keep[0] < 0 or keep[-1] >= n or not value
                or value != list(range(value[0], value[-1]+1)) or value[0] < 0 or value[-1] >= n):
            raise ValueError(f"Invalid token positions for {key}")
        budget = int(n*run["rate"])
        if r["method"] in {"CAD", "Attn", "Attn-QA"} and len(keep) != budget:
            raise ValueError(f"Budget mismatch for {key}")
        if (r["method"] == "Vanilla" and len(keep) != n) or (r["method"] in {"Entry", "Attn-1024"} and len(keep) > budget):
            raise ValueError(f"Budget mismatch for {key}")
        state = outcome(answers[key], gold, value, keep)
        yield dict(id=r["id"], method=r["method"], relative_position=sample["relative_position"],
                   answer=gold, prediction=answers[key], em=int(state=="correct"), outcome=state,
                   retained=len(set(keep).intersection(value)), value_length=len(value),
                   selected=len(keep), source_length=n)
    if required:
        raise ValueError("Missing selections")


def measured(out):
    methods = json.loads((out / "compress.json").read_text())["methods"]
    scores = {m: [] for m in methods}
    counts = {m: Counter() for m in methods}
    path = out / "diagnostics.jsonl"
    write_jsonl(path, verified_rows(out, methods))
    for row in jsonl(path):
        counts[row["method"]][row["outcome"]] += 1
        scores[row["method"]].append((row["relative_position"], row["em"]))
    failures = []
    for method, tally in counts.items():
        n = sum(tally.values())
        failures.append(dict(method=method, n=n, **{k: tally[k] for k in OUTCOMES},
                             **{k+"_pct": 100*tally[k]/n for k in OUTCOMES}))
    return scores, failures


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(out, archive=False, plot=True):
    folder = out / ("archive" if archive else "metrics")
    folder.mkdir(parents=True, exist_ok=True)
    scores, failures = archived() if archive else measured(out)
    positions, totals = [], []
    for method, observations in scores.items():
        bins, stats = summarize(method, observations)
        positions.extend(bins)
        totals.append(stats)
        print(f"{method:12s}   n={len(observations):5d}   EM={stats['accuracy_pct']:.2f}%")
    write_csv(folder / "position.csv", positions)
    write_csv(folder / "summary.csv", totals)
    write_csv(folder / "failure.csv", failures)
    if plot:
        from .plot import draw
        draw(folder, positions, failures, archive)
    return totals
