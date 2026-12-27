"""Scoring rules shared by the six-task quality and single-request timing runs.

Keep prompt whitespace, the FP64 reduction for Q and the stable position tie
breaks unchanged when comparing with the released reference run.
"""
import hashlib
import json
from pathlib import Path

from dapc.selection import METHODS, scores, select as select, select_method

HERE = Path(__file__).resolve().parent
TEMPLATES = json.loads((HERE / "templates.json").read_text(encoding="utf-8"))
MODEL = "Qwen/Qwen2.5-7B-Instruct"
POS = " Pay more attention to key information about: "
NEG = " Pay attention to redundant information. "
REFS = {"queries": [
    "What dates and time periods are mentioned?",
    "Which people and organizations are named?",
    "What locations and places are described?",
]}
MAIN = ("POSITIVE", "NN", "NQ", "P1", "NA", "QQ")
BUDGETS = ("b2000", "r20")
SEED = 20261025


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def suffix(tok, name, q):
    text = POS + TEMPLATES[name]["scorer"].format(input=q) + " "
    return tok.encode(text, add_special_tokens=False)


def plan(arm):
    bound, rank = METHODS[arm]
    keys = ["N"] if "N" in (bound, rank) else []
    if rank in ("Q", "P1", "NA"):
        keys.append(rank)
    return keys


def make_refs(tok, name, keys, refs=REFS):
    result = {}
    for key in keys:
        if key == "N":
            result[key] = [tok.encode(NEG, add_special_tokens=False)]
        else:
            values = {"Q": refs["queries"], "P1": refs["queries"][:1], "NA": ["N/A"]}[key]
            result[key] = [suffix(tok, name, text) for text in values]
    return result


def budget_size(length, budget):
    if budget == "b2000":
        return min(2000, length // 16 * 16)
    if budget == "r20":
        return length // 80 * 16
    raise ValueError(f"Unknown budget: {budget}")


def decode(tok, ids, ix):
    return tok.decode([ids[i] for i in ix], skip_special_tokens=False,
                      clean_up_tokenization_spaces=False)


def choose(tok, ids, n, s, sid, method, budget):
    if n != len(ids) // 16 * 16:
        raise ValueError(f"Unexpected eligible prefix length for {sid}")
    ix = select_method(s, method, budget_size(len(ids), budget), eligible=n)
    return ix, decode(tok, ids, ix)
