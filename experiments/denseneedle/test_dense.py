"""Model-free contract tests. Run from the repository root with unittest discover."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from experiments.denseneedle.compress import entry_selection, legacy_chunks, select, token_span
from experiments.denseneedle.data import contexts, digest, examples, jsonl, write_jsonl
from experiments.denseneedle.report import ARCHIVE, archived, outcome, summarize, verified_rows


class DataTest(unittest.TestCase):
    def test_default_dataset(self):
        docs = list(contexts())
        self.assertEqual(docs, list(jsonl(ARCHIVE / "contexts.jsonl")))
        ids, bins = set(), Counter()
        for doc in docs:
            self.assertEqual(len(doc["records"]), 50)
            for key in ("key", "value"):
                codes = {item[key] for item in doc["records"]}
                self.assertEqual(len(codes), 50)
                for code in codes:
                    self.assertRegex(code, r"^[a-z]{6}$")
        for row in examples(docs):
            ids.add(row["_id"])
            slot = row["position"]
            text = row["context"]
            start, end = row["value_span"]
            self.assertEqual(text[start:end], row["answer"])
            lo, hi = row["entry_spans"][slot]
            self.assertTrue(lo < start < end < hi)
            self.assertEqual(text[lo:hi], docs[row["context_id"]]["records"][slot]["text"])
            self.assertEqual(row["relative_position"], slot/49)
            bins[min(9, int(row["relative_position"] * 10))] += 1
        self.assertEqual(len(ids), 2500)
        self.assertEqual([bins[i] for i in range(10)], [250]*10)

    def test_fixed_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            for design, expected in {
                "sweep": "b748d673aefdadd048cd5310f731ba746c07e007ea94583bdf43669fef80ae45",
                "relocate": "937a90fc8daa08409e0ba62a27e1ebcbbfdbbee474c7a84960e51027af87a8a8",
            }.items():
                write_jsonl(path, examples(contexts(), design))
                self.assertEqual(digest(path), expected)

    def test_moving_record(self):
        rows = list(examples(contexts(1, 10), "relocate"))
        self.assertEqual(len({(r["input"], r["answer"]) for r in rows}), 1)
        self.assertEqual(len({r["context"] for r in rows}), 10)
        moves = set()
        for row in rows:
            entries = [row["context"][a:b] for a,b in row["entry_spans"]]
            target = entries.pop(row["position"])
            self.assertIn(row["answer"], target)
            moves.add((target, tuple(entries)))
        self.assertEqual(len(moves), 1)


class AnalysisTest(unittest.TestCase):
    def test_archived_curve(self):
        scores, failure = archived()
        expected = {"Vanilla": [98.4,99.2,95.6,95.2,98.8,97.2,96.4,96,97.2,99.2],
                    "Attn": [0,0,0,0,0,0,0,10.4,20,10.8],
                    "Attn-QA": [53.6,4.8,2.4,3.6,1.6,4.8,2,2.4,9.2,76],
                    "CAD": [98.8,89.2,90,86.4,80.4,86.8,74.8,96,96,95.6]}
        self.assertEqual(set(expected), set(scores))
        for method, values in scores.items():
            bins, stats = summarize(method, values)
            self.assertEqual(stats["n"], 2500)
            self.assertEqual([r["n"] for r in bins], [250]*10)
            self.assertEqual([round(r["accuracy_pct"], 1) for r in bins], expected[method])
        self.assertEqual(failure[1]["truncated_pct"], 78.6)
        self.assertEqual(failure[2]["correct_pct"], 89.3)

    def test_span_and_outcomes(self):
        value = token_span([(0,4), (4,6), (6,9), (9,11)], [5,9])
        self.assertEqual(value, [1,2])
        # Substring EM is case sensitive and takes precedence over the retained count.
        self.assertEqual(outcome("foo abc.", "abc", value, []), "correct")
        self.assertEqual(outcome("ABC", "abc", value, [0,3]), "missing")
        self.assertEqual(outcome("xyz", "abc", value, [1]), "truncated")
        self.assertEqual(outcome("xyz", "abc", value, [1,2]), "extra")

    def test_token_and_record_budgets(self):
        scores = [1,5,5,3,7,0,0]
        self.assertEqual(select(scores, 2), [1,4])
        self.assertEqual(entry_selection(scores, [[0,1],[2,3],[4,5,6]], 4), [4,5,6])
        self.assertEqual(list(legacy_chunks(["x"]*1000+["."]+["x"]*230)), [(0,1001),(1001,1231)])

    def test_integrity_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write_jsonl(out / "contexts.jsonl", contexts(1, 2))
            write_jsonl(out / "examples.jsonl", examples(contexts(1, 2)))
            data = {"contexts": 1, "pairs": 2}
            for name in ("examples", "contexts"):
                data[name+"_sha256"] = digest(out / (name+".jsonl"))
            (out / "dataset.json").write_text(json.dumps(data))
            selections = [dict(id=i, method="CAD", keep=[1,2], value_tokens=[2,3], source_tokens=8)
                          for i in range(2)]
            write_jsonl(out / "selections.jsonl", selections)
            run = dict(dataset=data, methods=["CAD"], rate=.3, selections_sha256=digest(out / "selections.jsonl"))
            (out / "compress.json").write_text(json.dumps(run))
            def prepare(indices):
                write_jsonl(out / "predictions.jsonl", (dict(id=i, method="CAD", prediction="?") for i in indices))
                meta = dict(predictions_sha256=digest(out / "predictions.jsonl"),
                            selections_sha256=run["selections_sha256"])
                (out / "reader.json").write_text(json.dumps(meta))
                return list(verified_rows(out, run["methods"]))
            self.assertEqual([x["outcome"] for x in prepare([0,1])], ["truncated"]*2)
            for indices in ([0], [0,0], [0,1,2]):
                with self.assertRaises(ValueError):
                    prepare(indices)
            (out / "predictions.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "changed"):
                list(verified_rows(out, run["methods"]))


if __name__ == "__main__":
    unittest.main()
