# LongBench data for the calibration comparison

The follow-up comparison uses the English QA test sets in LongBench v1.
[cohort.jsonl](cohort.jsonl) lists the task, original LongBench record ID
and SHA-256 of the UTF-8 context for each selected row. It contains no
questions, documents, generated predictions or reference answers.

## Prepare the inputs

Use the compression environment from the repository root. Download the
[pinned data.zip](https://huggingface.co/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip)
from the [LongBench dataset](https://huggingface.co/datasets/zai-org/LongBench)
and follow its terms. The archive SHA-256 is
`cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`.

~~~bash
python -m experiments.calibration.prepare \
  --data data.zip --model Qwen/Qwen2.5-7B-Instruct --out runs/calibration
~~~

`--data` also accepts an extracted directory containing the six
`<task>.jsonl` files directly or under `data/`. For offline use, set
`--model` to a local Qwen2.5-7B-Instruct directory. Only the tokenizer is
loaded. The reference run used Transformers 4.45.2 and a `tokenizer.json`
with SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`.
No GPU or model weights are needed for this step.

The command verifies the following files before writing them.

| Local artifact | Contents | SHA-256 |
|---|---|---|
| `docs.jsonl` | 261 contexts, 3,004,640 source IDs, 450 questions and suffix checksums | `8776b0313e8aef7c0ec90d47b350d17a9f7b1ecde9d8d243fd7d6e7d418de514` |
| `answers.jsonl` | 450 arrays of reference answers keyed by `sid`, in document and question order | `417a28fb7615e1e2adfa140bff3c186ae0ce8d449f3d9808a4ccec9d5f7673d4` |

Use `--inputs-only` to prepare the scorer and reader inputs without
accessing the answer field. A later run with the same inputs can add
`answers.jsonl` for evaluation. Keep both files local. A missing,
duplicate or changed selected example, a different tokenizer output or
a changed scorer template fails validation. The command never replaces
different output files or substitutes another example.

## Cohort and ordering

We use all 200 NarrativeQA records and 50 each from Qasper, MultiFieldQA-en,
HotpotQA, 2WikiMQA and MuSiQue. The six filenames are `narrativeqa.jsonl`,
`qasper.jsonl`, `multifieldqa_en.jsonl`, `hotpotqa.jsonl`,
`2wikimqa.jsonl` and `musique.jsonl`. Do not use the `_e` subsets.

The five 50-record cohorts were drawn separately. The original sampling
step retained records for which the full reader chat prompt, including
the generation prefix, fit within 32,768 tokens with room for 128 output
tokens. All 950 source records across these five tasks passed this
check on the pinned archive. We sorted eligible rows by context token count and then ID.
For a list of length n, quartile i uses the half-open slice
`[i*n//4 : (i+1)*n//4]`. A Python `random.Random("20261025-" + task)`
instance drew 13, 13, 12 and 12 rows without replacement from the four
slices in order. Selected records were then sorted by ID. The released
manifest fixes the exact draws across Python versions.

The loader joins by LongBench `_id`. To preserve the original evaluation
keys, `sid` is the bare ID for NarrativeQA and `task + ":" + _id` for the
other tasks. Identical question texts with distinct IDs remain separate
records. Documents are ordered by task and context hash. Within a document,
questions follow the manifest. The full context is encoded without added
special tokens. The eligible prefix for selection ends at the last complete
16-token block. The scorer still sees the entire context.

Offline fixture tests run with `python -m unittest experiments.calibration.test_prepare`.
