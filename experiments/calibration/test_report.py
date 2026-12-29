"""Offline tests for the six-arm table, pairing and the public selector."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path

from . import report
from .evaluate import counts, f1
from .protocol import HERE, MAIN, NEG, REFS, budget_size, make_refs, plan, suffix

REFERENCE = HERE / "reference"


class TableTests(unittest.TestCase):
    def test_archive_and_readme(self):
        expected = [
            ("34.33", "35.99", "35.16", 1196, 235),
            ("38.83", "35.90", "37.37", 1311, 248),
            ("42.37", "41.31", "41.84", 1902, 247),
            ("41.15", "43.38", "42.26", 1405, 247),
            ("42.69", "42.55", "42.62", 1408, 253),
            ("43.95", "43.08", "43.51", 1797, 249),
        ]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            rows = report.report(None, out)
            self.assertEqual(tuple(r["method"] for r in rows), MAIN)
            self.assertEqual([(f"{r['b2000']:.2f}", f"{r['r20']:.2f}", f"{r['mean_f1']:.2f}",
                               round(r["first_ms"]), round(r["kv_ms"])) for r in rows], expected)
            self.assertEqual(len(report.load(out / "tasks.csv")), 144)
            table = (out / "table.md").read_text().split("\n\n", 1)[1]
            self.assertIn(table, (HERE / "README.md").read_text())
            chart = report.load(out / "comparison_2k.csv")
            self.assertEqual([r["method"] for r in chart], list(MAIN))
            self.assertEqual([round(float(r["f1"]), 2) for r in chart], [float(r[0]) for r in expected])
            self.assertEqual([(round(float(r["first_ms"])), round(float(r["kv_ms"]))) for r in chart],
                             [(1194, 234), (1310, 247), (1901, 246), (1405, 246), (1407, 252), (1796, 248)])
            self.assertEqual((out / "rows.tex").read_text().count(r"\textbf"), 3)

    def test_paired_quality(self):
        rows = report.load(REFERENCE / "quality.csv.gz")
        self.assertEqual(len(rows), 10800)
        for bad in (rows[:-1], rows[:-1] + rows[:1], [dict(rows[0], doc="wrong")] + rows[1:]):
            with self.assertRaises(ValueError):
                report.quality(bad)

    def test_timing_rejects_incomplete_or_wrong_pairs(self):
        rows = report.load(REFERENCE / "timing.csv.gz")
        self.assertEqual(len(rows), 1944)
        first = {(r["task"], r["doc"]): r["sid"] for r in rows if r["mode"] == "first"}
        change = next(i for i, r in enumerate(rows) if r["mode"] == "kv")
        r = rows[change]
        altered = rows[:]
        altered[change] = dict(r, sid=first[r["task"], r["doc"]])
        for bad in (rows[:-1], rows + rows[:1], altered):
            with self.assertRaises(ValueError):
                report.latency(bad)

    def test_reference_scoring(self):
        self.assertEqual(counts("The six million dollars!", ["ten dollars", "six million dollars"]),
                         (3, 3, 3))
        self.assertAlmostEqual(f1(*counts("blue blue", ["blue"])), 200 / 3)
        self.assertEqual(f1(*counts("", [""])), 0)
        with self.assertRaises(ValueError):
            f1(3, 2, 4)

    def test_templates_and_budgets(self):
        class Echo:
            def encode(self, text, add_special_tokens=False):
                return text
        tok = Echo()
        self.assertEqual(plan("NQ"), ["N", "Q"])
        self.assertEqual(plan("QQ"), ["Q"])
        self.assertEqual(plan("POSITIVE"), [])
        refs = make_refs(tok, "qasper", ("N", "Q", "P1", "NA"))
        self.assertEqual(refs["N"], [NEG])
        self.assertEqual(refs["P1"], refs["Q"][:1])
        self.assertEqual(refs["Q"], [suffix(tok, "qasper", q) for q in REFS["queries"]])
        self.assertEqual(refs["NA"], [suffix(tok, "qasper", "N/A")])
        self.assertEqual(budget_size(2017, "b2000"), 2000)
        self.assertEqual(budget_size(239, "r20"), 32)
        self.assertEqual(budget_size(240, "r20"), 48)


@unittest.skipUnless(find_spec("numpy"), "Install NumPy for score tests")
class SelectorTests(unittest.TestCase):
    def test_scores_and_endpoints(self):
        from dapc.selection import scores, select_method, spans
        import numpy as np
        a = np.full(10, 10, dtype=np.float32)
        n = np.array([1, 9, 1, 8, 0, 0, 0, 0, 0, 0])
        q = np.array([0, 1, 2, 4, 9, 8, 0, 0, 0, 0])
        profiles = scores(a, {"N": a - n, "Q": a - q, "NA": a, "P1": a - 2})
        np.testing.assert_array_equal(profiles["Q"], .75 * q)
        np.testing.assert_array_equal(profiles["NA"], np.zeros_like(a))
        np.testing.assert_array_equal(profiles["P1"], 2 * np.ones_like(a))
        self.assertEqual(list(spans(profiles["N"])), [(0, 2), (2, 4)])
        self.assertEqual(select_method(profiles, "NN", 2), [0, 1])
        self.assertEqual(select_method(profiles, "NQ", 2), [2, 3])
        self.assertEqual(select_method(profiles, "QQ", 2), [4, 5])
        self.assertEqual(select_method(profiles, "POSITIVE", 2), [0, 1])

    def test_compressor_uses_experiment_policy(self):
        """Check the public text interface against the same six selectors."""
        import numpy as np
        from unittest.mock import patch
        from dapc import DAPCCompressor, DAPCConfig
        from dapc.selection import scores, select_method
        from .protocol import TEMPLATES

        class Tokenizer:
            def encode(self, text, **kwargs):
                return list(text.encode())

            def decode(self, ids, **kwargs):
                return bytes(ids).decode()

        tok = Tokenizer()
        text, question = "abcdefghij", "What changed?"
        task = "qasper"
        a = np.full(10, 10, dtype=np.float32)
        neg = a - np.array([1, 9, 1, 8, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        ref = a - np.array([0, 1, 2, 4, 9, 8, 0, 0, 0, 0], dtype=np.float32)
        raw = {"N": [neg], "Q": [ref, ref / 2, ref / 3], "NA": [a / 2]}
        refs = make_refs(tok, task, raw)
        lookup = {bytes(ids): x for k in raw for ids, x in zip(refs[k], raw[k])}
        lookup[bytes(suffix(tok, task, question))] = a
        mean = np.mean(raw["Q"], axis=0, dtype=np.float64)
        expected = scores(a, {"N": neg, "P1": ref, "Q": mean, "NA": a / 2})
        compressor = DAPCCompressor.__new__(DAPCCompressor)
        compressor.tokenizer, compressor.model = tok, None

        def score(_, ids, prompts, chunk_size):
            self.assertEqual(ids, tok.encode(text))
            self.assertEqual(chunk_size, 1024)
            return np.stack([lookup[bytes(q)] for q in prompts]).astype(np.float32)

        reads = {"POSITIVE": 1, "NN": 2, "NQ": 5, "P1": 2, "NA": 2, "QQ": 4}
        with patch("dapc.compressor.score_document", side_effect=score) as forward:
            for method in MAIN:
                compressor.cfg = DAPCConfig(target_len=2, method=method, template=TEMPLATES[task]["scorer"])
                out = compressor.compress(text, question)
                ix = select_method(expected, method, 2)
                self.assertEqual(out["selected_positions"], ix)
                self.assertEqual(out["compressed_prompt"], "".join(text[i] for i in ix))
                self.assertEqual(len(forward.call_args.args[2]), reads[method])
            compressor.cfg = DAPCConfig(target_len=50)
            self.assertEqual(compressor.compress(text, question)["compressed_prompt"], text)
            self.assertEqual(forward.call_count, len(MAIN))

    def test_residual_fill_and_chunk_edges(self):
        import numpy as np
        from dapc.selection import select, spans, scores
        boundary = np.array([0, 8, 9, 0, 9, 0, 8, 0])
        self.assertEqual(list(spans(boundary, 4)), [(0, 2), (2, 3), (4, 5), (5, 7)])
        self.assertEqual(select([1, 0, 1, 7, 0, 0, 0, 4], boundary, 7, 4), list(range(7)))
        with self.assertRaises(ValueError):
            scores([1, 2], {"N": [0]})
        with self.assertRaises(ValueError):
            select([float("nan")], None, 1)
