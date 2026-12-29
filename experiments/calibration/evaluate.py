"""Compute the English LongBench max-reference F1, keeping only count statistics."""
import argparse
import csv
import json
import re
import string
from collections import Counter
from pathlib import Path

from .protocol import BUDGETS, METHODS, digest


def normalize_answer(text):
    """Use LongBench English QA normalization before computing word overlap."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def counts(prediction, answers):
    """Return (overlap, predicted words, reference words) at the best reference."""
    p = Counter(normalize_answer(prediction).split())

    def compare(answer):
        gold = Counter(normalize_answer(answer).split())
        return sum((p & gold).values()), sum(p.values()), sum(gold.values())

    return max((compare(g) for g in answers), key=lambda row: f1(*row))


def f1(shared, predicted, gold):
    if min(shared, predicted, gold) < 0 or shared > min(predicted, gold):
        raise ValueError("Impossible word counts")
    return 200.0 * shared / max(1, predicted + gold)


def record(r, answers):
    shared, predicted, gold = counts(r["pred"], answers)
    task, sid = r["dataset"], r["sid"]
    return dict(task=task, sid=sid, doc=r["doc"], budget=r["budget"], arm=r["arm"],
                shared=shared, predicted=predicted, gold=gold, selection=r["selection"],
                prompt_sha=r["expected_sha"])


def evaluate(work):
    answers = {}
    with (work / "answers.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            if r["sid"] in answers or not r["answers"]:
                raise ValueError("Duplicate or missing references")
            answers[r["sid"]] = r["answers"]
    from .reader import inputs, key, batches, validate_batch

    prompts = inputs(work)
    spec = json.loads((work / "reader/engine.json").read_text())
    if spec["order_hash"] != digest([(key(r), r["expected_sha"]) for r in prompts]):
        raise ValueError("Reader order or input has changed")
    rows = []
    for file, batch in batches(work, prompts):
        for r in validate_batch(file, batch):
            if r["arm"] in METHODS:
                rows.append(record(r, answers[r["sid"]]))
    keys = {(r["sid"], r["budget"], r["arm"]) for r in rows}
    expected = {(sid, b, a) for sid in answers for b in BUDGETS for a in METHODS}
    if len(rows) != len(keys) or keys != expected:
        raise ValueError("Incomplete or unpaired quality grid")
    with (work / "quality.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Scored {len(rows)} answers in {work / 'quality.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    evaluate(parser.parse_args().work)
