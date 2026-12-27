# DenseNeedle · position sensitivity and target truncation

This is the synthetic retrieval experiment from [Figure 1a–b and Appendices B.1, B.3 and D.2](../../paper/DAPC-complete.pdf). Run commands in the repository root. The original MQAR smoke test in the demo has a different data format and metric.

| Goal | Command | Output under the run directory |
|---|---|---|
| Inspect the published observation offline | archive | archive/observation.pdf, archive/observation.png and three CSVs |
| Regenerate the synthetic inputs | generate | contexts.jsonl, examples.jsonl and dataset.json |
| Recompute token selections | compress | The generated data, selections.jsonl and compress.json |
| Answer every question | read | predictions.jsonl and reader.json |
| Recompute the observation on the new answers | report | diagnostics.jsonl, metrics/observation.pdf, metrics/observation.png and three CSVs |

## Offline reproduction

Python 3.10+ is sufficient for data generation, checks and tables. Install Matplotlib 3.6+ for PDF and PNG plots, or add `--no-plot` to archive and report.

```bash
python -m unittest discover -s experiments/denseneedle -v
python -m experiments.denseneedle generate --out runs/dense
python -m experiments.denseneedle archive --out runs/dense
```

**Panel a.** [The archived observations](reference/position_em.json) contain 50 binary outcomes per position per method. The archive command rebins all 10,000 outcomes, including the right endpoint. All 40 binned accuracies match the values extracted from the published vector figure. The fourth series, labeled DAPC in the figure, was saved as `p-contrast-qa` and used token-level contrastive selection. We label it CAD to distinguish it from the separate whole-entry control. The archive contains no per-example identifiers to support paired cross-method tests.

| Method | Overall EM (%) | First position bin | Sixth bin | Final bin |
|---|---:|---:|---:|---:|
| Vanilla | 97.32 | 98.4 | 97.2 | 99.2 |
| Attn | 4.12 | 0.0 | 0.0 | 10.8 |
| Attn-QA | 16.04 | 53.6 | 4.8 | 76.0 |
| CAD | 89.40 | 98.8 | 86.8 | 95.6 |

**Panel b.** Only the [rounded percentages](reference/failure_pct.csv) survived in the plotting script. No answer strings or retention masks were archived with this panel. The archive command displays these values on a linear scale. The published chart used square-root rescaling for small segments. CAD's archived 89.40% in panel a and the 89.3% label in panel b differ by 0.10 percentage points. They remain separate. New runs compute both panels from the same predictions.

## Synthetic data and experimental control

The [fixed corpus](reference/contexts.jsonl) contains 50 base documents with 50 records each. Keys and values are six random lowercase letters, unique within their respective sets in a document. Each entry has five filler words. The [generator](data.py) preserves the vocabulary, random draws, seed 42, entry template and question template of the original position experiment.

The old generator used Python set iteration to order codes, so the random seed alone did not determine the key–value pairing. The original flat examples were unavailable. This release fixes first-draw order, distributes all generated documents and checks file hashes. With the Qwen2.5-7B-Instruct tokenizer the resulting documents have 1,227–1,258 tokens, mean 1,244.32. The default 2,500 value spans decode exactly. The new examples reproduce the design. Their historical order and individual answers cannot be verified.

* **sweep** follows Appendix B.1 and the original plotting pipeline. Keep each document fixed and query every record once.
* **relocate** implements the additional fixed-query control described in the main text. Sample one target per base document with a separate seeded generator and move that intact record through all 50 positions. Preserve all record labels and the relative order of the other records. Do not pool the two designs.

```bash
python -m experiments.denseneedle generate --design relocate --out runs/dense-relocate
```

Each examples.jsonl row contains a document, question, answer, base document ID, zero-based position, relative position, and half-open character offsets of all entries and the target value. The same question and answer repeat across positions in relocate. The default SHA-256 checks are part of the tests.

| File | SHA-256 |
|---|---|
| Base documents | 20f0afdb76de2d4ac08886b28194b218124aeb06036629900a3389ab25eaed48 |
| Sweep examples | b748d673aefdadd048cd5310f731ba746c07e007ea94583bdf43669fef80ae45 |
| Relocate examples | 937a90fc8daa08409e0ba62a27e1ebcbbfdbbee474c7a84960e51027af87a8a8 |

## Fresh model runs

The shell entry point runs generation, compression, the Transformers reader and reporting in sequence. For an existing scoring environment, run

~~~bash
PYTHON=.venv-score/bin/python bash scripts/reproduce_denseneedle.sh full
DESIGN=relocate PYTHON=.venv-score/bin/python bash scripts/reproduce_denseneedle.sh full
~~~

The default destinations are `runs/dense-sweep/` and `runs/dense-relocate/`. Add `ENTRY=1 LEGACY_ATTN=1` for both controls. Set `CONTEXTS=1 PAIRS=10` and a new `OUT` for a small test. The optional vLLM path uses `ENGINE=vllm READER_PYTHON=.venv-reader/bin/python`. See the [environment pins](../requirements-score.txt) and [reader pins](../requirements-reader.txt).

Use a clean environment for scoring and the Transformers reader. Match the PyTorch build to the hardware. The scorer uses the Transformers 4.45.2 dynamic-cache API.

```bash
python -m pip install -r experiments/requirements-score.txt
MODEL=Qwen/Qwen2.5-0.5B-Instruct
OUT=runs/dense-smoke
python -m experiments.denseneedle compress --model "$MODEL" --out "$OUT" --contexts 1 --pairs 10 --entry
python -m experiments.denseneedle read --model "$MODEL" --out "$OUT" --engine hf --batch-size 4 --max-tokens 8
python -m experiments.denseneedle report --out "$OUT"
```

This short run tests the code and outputs. Its ten questions do not estimate the published result. A local checkpoint directory can replace either model ID. The full comparison uses Qwen2.5-7B-Instruct and the same scorer and reader model. The first command below regenerates and validates the data, so keep a separate output directory for each configuration.

```bash
MODEL=Qwen/Qwen2.5-7B-Instruct
OUT=runs/dense-sweep
python -m experiments.denseneedle compress --out "$OUT" --model "$MODEL" --design sweep --entry --legacy-attn
python -m experiments.denseneedle read --out "$OUT" --model "$MODEL" --engine hf --batch-size 8
python -m experiments.denseneedle report --out "$OUT"
```

To isolate fixed-query relocation, change `--design sweep` to `--design relocate` in compress and use a new output directory for all stages. Relocation needs a separate document prefill for each insertion, while sweep shares one per document.

The original experiment used a vLLM chat endpoint. An optional offline vLLM reader avoids starting a server. Run the following in place of the HF read command, in a separate vLLM environment with the same model files and run directory. Keep the scorer's Transformers pin separate from vLLM dependencies.

```bash
python -m experiments.denseneedle read --out "$OUT" --model "$MODEL" --engine vllm \
  --batch-size 24 --gpu-memory-utilization 0.8
```

Both readers use the original question template, a user chat message, temperature 0.5, top-p 0.8, top-k 20, repetition penalty 1.05 and a 128-token output cap. Sampling, kernels, numerical precision and batching can affect the answers. Set `--temperature 0` for a separate greedy comparison. The reader gets only the selected text and question. It does not receive value spans, labels or gold answers. Metadata and checksums link each stage to its inputs.

## Methods and metrics

The compressor uses one document chunk up to 8,192 source tokens. A positive suffix asks the model to pay more attention to key information about the current question. The negative suffix asks it to pay attention to redundant information. Exact strings and whitespace are in [compress.py](compress.py). The model reads each suffix on a shared document KV cache and crops back to the document length. Each head averages attention over the suffix rows. The scorer sums heads in layer order. The original loader chose NF4 quantization when bitsandbytes was installed. That historical environment is incomplete, so this release defaults to BF16 on CUDA or FP32 on CPU. For a separate CUDA NF4 sensitivity run, install bitsandbytes and pass `--nf4` explicitly.

* Vanilla uses the complete document. Attn uses the last document row aggregated across heads and layers, with the first token reserved. Attn-QA scores with the positive suffix. CAD subtracts the negative profile from the positive profile. Token selection keeps floor(0.3 × document length) positions with stable ties, then restores source order.
* `--legacy-attn` adds Attn-1024. The older query-independent branch used a hard-coded 1,024-token punctuation split despite the experiment's 8,192-token argument. This comparison scores each resulting chunk separately and floors its budget separately. The archived scores cannot establish which implementation ran on each example.
* `--entry` adds the controlled Entry ablation. Rank complete entries by their maximum CAD token score. Pack whole entries greedily until none fits. This uses known record boundaries but never the identity of the target entry. The natural-language Anchor2Span selector is a different comparison.

The position of record `i` is `i/(n−1)`. Bins use `min(9, floor(10 × position))`. With 50 documents and 50 records, every bin has 250 questions. Bias gap is the better of the first and last thirds minus the middle third, in percentage points. Shading matches the historical descriptive convention of 1.96 sample standard errors per bin. Repeated questions on the same document are dependent, so this shading cannot establish significance.

EM is case-sensitive containment of the gold value in the generated answer. Following Appendix B.3, a match is always Correct. Among wrong answers, Missing means zero original value tokens retained, Truncated means partial retention and Extra means all retained. All percentages use all questions for that method. The original token offsets determine retention. A matching string spliced together elsewhere cannot count toward the original span. Check `diagnostics.jsonl` for predictions, answer strings, EM, outcome, budget and retained token counts. `selections.jsonl` stores the exact position sets and compressed text.
