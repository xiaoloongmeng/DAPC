"""Offline checks for timing, cache equality, and recorded-run replay."""
from contextlib import redirect_stdout
import csv
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import timing
from .protocol import BUDGETS, budget_size


class TimingTests(unittest.TestCase):
    def test_unpadded_groups_keep_source_order(self):
        for length, sizes in [(500, [(1, 500)]), (8192, [(8, 1024)]),
                              (10251, [(8, 1024), (2, 1024), (1, 11)])]:
            ids = list(range(length))
            groups = list(timing.groups(ids))
            self.assertEqual([(len(g), len(g[0])) for g in groups], sizes)
            self.assertEqual([x for g in groups for block in g for x in block], ids)

    def test_sampling_keeps_distinct_questions(self):
        def doc(task, i, questions):
            return dict(dataset=task, doc=f"{task}{i}", ids=[0] * i,
                        qs=[{"input": q} for q in questions])

        pairs = [doc("a", i, ["Which date?", " WHICH  date? ", "Where?", "When?"])
                 for i in range(4)]
        singles = [doc("b", i, ["When?"]) for i in range(3)]
        chosen = timing._sample(reversed(pairs + singles))
        self.assertEqual([d["doc"] for d in chosen], ["a1", "a3", "b1"])
        self.assertEqual([q["input"] for q in chosen[0]["qs"]], ["Which date?", "Where?"])

    def test_device_filter_excludes_only_own_pid(self):
        gpu = "GPU-01234567-89ab-cdef-0123-456789abcdef"
        with patch("subprocess.check_output", return_value=f"{os.getpid()}\n100000001\n") as cmd:
            self.assertEqual(timing._foreign(gpu), ["100000001"])
            self.assertEqual(cmd.call_args.args[0][1:3], ["-i", gpu])

    @unittest.skipUnless(find_spec("torch"), "requires the compression environment")
    def test_profile_reads_only_source_and_restores_cache(self):
        import torch

        cache = SimpleNamespace(size=3)
        cache.get_seq_length = lambda: cache.size
        cache.crop = lambda n: setattr(cache, "size", n)
        # Large suffix columns must never enter the profile.
        weights = torch.arange(40).reshape(2, 2, 2, 5).to(torch.bfloat16)
        weights[:, :, :, 3:] = 800

        def forward(**kw):
            self.assertIs(kw["past_key_values"], cache)
            self.assertEqual(kw["input_ids"].tolist(), [[1, 2], [1, 2]])
            self.assertEqual(kw["attention_mask"].tolist(), [[1] * 5] * 2)
            cache.size += 2
            return SimpleNamespace(attentions=[weights, weights])

        forward.device = "cpu"
        scores = timing.profile(forward, cache, 2, 3, [1, 2])
        expected = [sum(float(weights[b, h, j, i]) for h in range(2) for j in range(2))
                    for b in range(2) for i in range(3)]
        self.assertEqual(scores.tolist(), expected)
        self.assertEqual(cache.size, 3)
        with self.assertRaisesRegex(ValueError, "source tokens"):
            timing.profile(forward, cache, 2, 4, [1, 2])


class ReplayTests(unittest.TestCase):
    @staticmethod
    def _row(mode):
        cold = mode in ("first", "fresh")
        kv = mode in ("first", "kv")
        stages = dict.fromkeys(timing.STAGES, 0.001)
        if not cold:
            stages["background"] = 0.0
        if mode == "kv":
            stages["source"] = 0.0
        common = sum(stages.values())
        budgets = {b: dict(select=0.002, total=common + 0.002, selected=budget_size(1040, b),
                           selection="a" * 64, text="b" * 64) for b in BUDGETS}
        return dict(sid="q1" if mode == "first" else "q2", mode=mode, common=common, times=stages,
                    budgets=budgets, extra_tokens=7 if cold else 0, kv_bytes=2000 if kv else 0,
                    background_bytes=0 if mode == "fresh" else 4160, peak_alloc=3000, base_alloc=400,
                    score_sha={"A": "c" * 64, "N": "d" * 64})

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.spec = dict(docs=[dict(doc="doc", task="qasper", n=1040, sids=["q1", "q2"])],
                         arms=["NN"], seed=1, repeats=1, schedule=[[0, 0, "NN"]])
        self.record = dict(key=[0, 0, "NN"], start=10, end=11, before=[], after=[],
                           rows=[self._row(m) for m in timing.MODES])
        (self.source / "spec.json").write_text(json.dumps(self.spec))
        self.save()

    def save(self):
        (self.source / "row_0000.json").write_text(json.dumps(self.record))

    def test_archive_export(self):
        out = self.source / "replay"
        (self.source / "gpu.csv").write_text("t, 0, 70, 123, 200\nt, 0, 90, 113, 210\n")
        with redirect_stdout(io.StringIO()):
            timing.summarize(self.source, out)
        with (out / "requests.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]["matches_qa"], "")
        self.assertAlmostEqual(float(rows[0]["total_ms"]), 9.)
        self.assertAlmostEqual(float(rows[2]["total_ms"]), 7.)
        meta = json.loads((out / "verified.json").read_text())
        self.assertEqual(meta["gpu_util_mean"], 80)
        self.assertEqual(meta["max_smi_used_MiB"], 123)

    def test_detect_cache_mismatch(self):
        self.record["rows"][2]["budgets"]["r20"]["text"] = "f" * 64
        self.save()
        with self.assertRaisesRegex(ValueError, "selection changed"):
            list(timing.request_rows(self.source, self.spec))

    def test_detect_bad_totals_and_concurrency(self):
        self.record["rows"][0]["common"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "Stage totals"):
            list(timing.request_rows(self.source, self.spec))
        self.record["before"] = ["123"]
        self.save()
        with self.assertRaisesRegex(ValueError, "concurrency"):
            list(timing.request_rows(self.source, self.spec))


if __name__ == "__main__":
    unittest.main()
