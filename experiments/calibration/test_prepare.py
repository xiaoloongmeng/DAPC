"""Offline fixture tests. No external dataset, weights or download required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from experiments.calibration.prepare import assemble, cohort, verified_jsonl


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("No special tokens expected")
        return list(text.encode())


class PrepareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.path = self.data / "qasper.jsonl"
        context = "an example paper."
        doc = hashlib.sha256(context.encode()).hexdigest()
        self.rows = [dict(dataset="qasper", _id=key, context=context, input="Ask " + key, answers=[key])
                     for key in ("a", "b", "c")]
        self.manifest = [dict(dataset="qasper", _id=key, doc=doc) for key in ("b", "a")]
        self.save(self.rows)

    def save(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_manifest(self):
        records = cohort()
        self.assertEqual(len(records), 450)
        self.assertEqual(len({r["doc"] for r in records}), 261)
        self.assertTrue(all(set(r) == {"dataset", "_id", "doc"} for r in records))

    def test_manifest_order_same_document_and_archive(self):
        expected = assemble(self.data, self.manifest, FakeTokenizer())
        (doc,), answers = expected
        self.assertEqual(doc["eligible"], 16)
        self.assertEqual(len(doc["ids"]), 17)
        self.assertEqual([q["sid"] for q in doc["qs"]], ["qasper:b", "qasper:a"])
        self.assertEqual(answers, [dict(sid="qasper:b", answers=["b"]), dict(sid="qasper:a", answers=["a"])])
        self.save(self.rows[::-1])
        archive = self.data / "data.zip"
        with ZipFile(archive, "w") as z:
            z.write(self.path, "data/qasper.jsonl")
        self.assertEqual(assemble(archive, self.manifest, FakeTokenizer()), expected)

    def test_unlabeled_inputs(self):
        docs, _ = assemble(self.data, self.manifest, FakeTokenizer())
        for r in self.rows:
            del r["answers"]
        self.save(self.rows)
        self.assertEqual(assemble(self.data, self.manifest, FakeTokenizer(), inputs_only=True), (docs, []))

    def test_missing_duplicate_or_changed_context_fails(self):
        for rows, expected in [
            (self.rows[1:], "Missing"),
            (self.rows + self.rows[:1], "Duplicate"),
            ([dict(r, context="changed") for r in self.rows], "Context checksum"),
        ]:
            with self.subTest(case=expected):
                self.save(rows)
                with self.assertRaisesRegex(ValueError, expected):
                    assemble(self.data, self.manifest, FakeTokenizer())

    def test_changed_question_or_template_fails_output_hash(self):
        docs, _ = assemble(self.data, self.manifest, FakeTokenizer())
        original = hashlib.sha256((json.dumps(docs[0]) + "\n").encode()).hexdigest()
        verified_jsonl("docs.jsonl", docs, original)
        self.rows[0]["input"] = "changed"
        self.save(self.rows)
        modified, _ = assemble(self.data, self.manifest, FakeTokenizer())
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verified_jsonl("docs.jsonl", modified, original)


if __name__ == "__main__":
    unittest.main()
