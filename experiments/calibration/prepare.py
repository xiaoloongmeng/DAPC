"""Rebuild the fixed six-task QA inputs from a local LongBench v1 release."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from .protocol import MODEL, digest, suffix

COUNTS = {
    "narrativeqa": 200, "qasper": 50, "multifieldqa_en": 50,
    "hotpotqa": 50, "2wikimqa": 50, "musique": 50,
}
COHORT_SHA = "48dfdfcfa2edf54ca7aad9e83375237d42f381e61dbe795974cb15531c0f530c"
DOCS_SHA = "8776b0313e8aef7c0ec90d47b350d17a9f7b1ecde9d8d243fd7d6e7d418de514"
ANSWERS_SHA = "417a28fb7615e1e2adfa140bff3c186ae0ce8d449f3d9808a4ccec9d5f7673d4"


def cohort():
    # Normalize checkout line endings. The public manifest contains no text or labels.
    text = Path(__file__).with_name("cohort.jsonl").read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != COHORT_SHA:
        raise ValueError("Unexpected cohort.jsonl checksum")
    records = [json.loads(line) for line in text.splitlines()]
    if (Counter(r["dataset"] for r in records) != COUNTS
            or len({(r["dataset"], r["_id"]) for r in records}) != 450
            or len({r["doc"] for r in records}) != 261):
        raise ValueError("Unexpected LongBench cohort")
    return records


def lines(data, task):
    name = task + ".jsonl"
    if data.is_dir():
        path = data / name
        if not path.is_file():
            path = data / "data" / name
        with path.open("rb") as source:
            yield from source
    else:
        with ZipFile(data) as archive, archive.open("data/" + name) as source:
            yield from source


def select_records(data, manifest):
    """Join by LongBench ID, preserving the manifest order within each document."""
    wanted = defaultdict(dict)
    for entry in manifest:
        wanted[entry["dataset"]][entry["_id"]] = entry["doc"]
    for task, ids in wanted.items():
        found = {}
        for line in lines(data, task):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["_id"]
            if key not in ids:
                continue
            if key in found or row["dataset"] != task:
                raise ValueError(f"Duplicate or mismatched LongBench record {task}/{key}")
            if sha256(row["context"].encode()).hexdigest() != ids[key]:
                raise ValueError(f"Context checksum mismatch for {task}/{key}")
            found[key] = row
        for key, doc in ids.items():
            if key not in found:
                raise ValueError(f"Missing LongBench record {task}/{key}")
            # The original NarrativeQA cohort used bare IDs. Later tasks added a prefix.
            sid = key if task == "narrativeqa" else task + ":" + key
            yield task, doc, sid, found[key]


def assemble(data, manifest, tokenizer, inputs_only=False):
    groups = {}
    labels = {}
    for task, doc, sid, row in select_records(data, manifest):
        if (task, doc) not in groups:
            ids = tokenizer.encode(row["context"], add_special_tokens=False)
            groups[task, doc] = dict(dataset=task, doc=doc, ids=ids, eligible=len(ids) // 16 * 16, qs=[])
        question = row["input"]
        groups[task, doc]["qs"].append(
            dict(sid=sid, input=question, sha=digest(suffix(tokenizer, task, question)))
        )
        if not inputs_only:
            labels[sid] = row["answers"]
    docs = [groups[key] for key in sorted(groups)]
    answers = [] if inputs_only else [
        dict(sid=q["sid"], answers=labels[q["sid"]]) for doc in docs for q in doc["qs"]
    ]
    return docs, answers


def verified_jsonl(name, records, expected):
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    actual = sha256(content).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{name} checksum mismatch ({actual}). Check the LongBench revision, "
            "Qwen tokenizer and prompt templates documented in DATA.md."
        )
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="LongBench data.zip or extracted data directory")
    parser.add_argument("--model", default=MODEL, help="Qwen tokenizer ID or local model directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inputs-only", action="store_true", help="Ignore gold labels and write only docs.jsonl")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    docs, answers = assemble(args.data, cohort(), tokenizer, args.inputs_only)
    files = {"docs.jsonl": verified_jsonl("docs.jsonl", docs, DOCS_SHA)}
    if not args.inputs_only:
        files["answers.jsonl"] = verified_jsonl("answers.jsonl", answers, ANSWERS_SHA)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = args.out / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Different data already present at {path}. Use another --out directory.")
    for name, data in files.items():
        path = args.out / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        print(sha256(data).hexdigest(), path)
    print(f"Verified {len(docs)} documents and {sum(len(d['qs']) for d in docs)} QA records.")


if __name__ == "__main__":
    main()
