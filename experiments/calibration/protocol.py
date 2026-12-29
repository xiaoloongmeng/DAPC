"""Scoring rules shared by the six-task quality and single-request timing runs.

Keep prompt whitespace, the FP64 reduction for Q and the stable position tie
breaks unchanged when comparing with the released reference run.
"""
import hashlib
import json
from pathlib import Path

from dapc import compressor
from dapc.compressor import NEG, POS, REFS, decode, plan
from dapc.selection import METHODS, scores, select_method

HERE = Path(__file__).resolve().parent
TEMPLATES = json.loads((HERE / "templates.json").read_text(encoding="utf-8"))
MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAIN = ("POSITIVE", "NN", "NQ", "P1", "NA", "QQ")
BUDGETS = ("b2000", "r20")
SEED = 20261025


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def suffix(tok, name, q):
    return compressor.suffix(tok, TEMPLATES[name]["scorer"], q)


def make_refs(tok, name, keys, refs=REFS):
    return compressor.make_refs(tok, TEMPLATES[name]["scorer"], keys, refs)


def budget_size(length, budget):
    if budget == "b2000":
        return min(2000, length // 16 * 16)
    if budget == "r20":
        return length // 80 * 16
    raise ValueError(f"Unknown budget: {budget}")


def choose(tok, ids, n, s, sid, method, budget):
    if n != len(ids) // 16 * 16:
        raise ValueError(f"Unexpected eligible prefix length for {sid}")
    ix = select_method(s, method, budget_size(len(ids), budget), eligible=n)
    return ix, decode(tok, ids, ix)
