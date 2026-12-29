# Single-request compression latency

This benchmark measures how long it takes to turn a source document and a
question into compressed text. Timing starts with a resident, warmed model
and ends when the selected text has been decoded. Reader inference,
generation and time to first token are outside this measurement.

## Run from the repository root

[Prepare the fixed LongBench cohort](DATA.md) first. Only the unlabeled
`docs.jsonl` is needed for measurement. Use the compression environment
with PyTorch 2.6.0, Transformers 4.45.2, NumPy and Accelerate for the
reference setup. Point the model argument to a local snapshot for offline use.

~~~bash
python -m unittest experiments.calibration.test_timing
CUDA_VISIBLE_DEVICES='' python -m experiments.calibration.timing --cpu-check

CUDA_VISIBLE_DEVICES=0 python -m experiments.calibration.timing \
  --work runs/calibration --model Qwen/Qwen2.5-7B-Instruct --repeats 3
~~~

The CPU check runs a tiny randomly initialized Qwen2 with an in-memory
byte tokenizer. It exercises both a full chunk and a short tail, all cache
paths and both budgets. It needs no external data or model download.

Use an otherwise idle NVIDIA GPU with BF16 support and `nvidia-smi`.
The program checks for concurrent compute processes on the UUID of the
current CUDA device before and after each trajectory. It stops if a check
finds another process. A contaminated trajectory goes into a separate
excluded file. After the device is free, rerun the same command to resume.
The spec records the question IDs, schedule, model configuration, software
versions, GPU and code checksums. A changed spec requires a new work
directory.

The default measures all 12 methods. `--arms 6` selects POSITIVE, NN, NQ, P1,
NA and QQ. Choose this option at the start of a separate run. The
[shared protocol](protocol.py) and [compressor](../../dapc/compressor.py) define the scorer templates, references,
boundary and ranking rules. Pass `--verify-qa` to compare score, selection and
compressed-text hashes against the quality run in the same work directory.
This requires the independently computed vectors. If prompt files exist,
the check also compares their recorded selections. All QA checks occur
after timing.

## Compare like with like

| Mode | Question | Source processing | Reference processing |
|---|---|---|---|
| first | First | Tokenize and prefill | Compute and retain |
| kv | Second | Reuse token IDs and source KV | Reuse |
| bg | Same second | Tokenize and prefill again | Reuse |
| fresh | Same second | Tokenize and prefill again | Recompute |

For a fair measure of savings, compare **fresh with bg or kv**. These
paths read the same second question. The first question has different
content and length. Each path scores the current question from scratch.
The program checks that scores, positions and compressed text match
across cache paths and repetitions. POSITIVE has no background profile,
so bg and fresh both recompute the source.

The cohort contains 261 documents. Within each document we keep the first
two distinct questions after case folding and whitespace normalization.
Within each task we sort documents by source token count, breaking ties
by context hash. Where multiple questions are available, we restrict to
documents with at least two distinct questions and take zero-based
indices floor(0.25 n) and floor(0.75 n). Otherwise we take floor(0.5 n).

| Task | Source lengths in tokens | Questions per document |
|---|---|---:|
| NarrativeQA | 13,415 and 38,109 | 2 |
| Qasper | 3,904 and 6,159 | 2 |
| MultiFieldQA-en | 3,150 and 6,380 | 2 |
| 2WikiMQA | 6,602 | 1 |
| HotpotQA | 14,589 | 1 |
| MuSiQue | 16,731 | 1 |

First-question results cover nine documents from six tasks. Cache
comparisons cover six documents from the three tasks with actual question
changes. These are independent questions on one source. There is no
conversation history. The sample supports a controlled cost comparison
and is too small to characterize production traffic.

## Accounting and outputs

Each repetition shuffles document and method pairs with seed 20261224.
A trajectory runs first, kv, bg and fresh in that order, releasing the
source KV before bg and the background profiles before fresh. The fixed
order may introduce thermal or ordering effects. A single-question
trajectory ends after first. The full schedule contains 324 trajectories,
972 requests and 1,944 budget-specific measurements.

The scorer prefills batches of up to eight 1,024-token chunks with SDPA.
A short final chunk runs alone. Reading attention on suffixes uses the
explicit all-ones mask and falls back to eager attention in Transformers
4.45.2. Cropping the KV after each suffix restores the document length.
The warning about eager fallback is expected.

Each request scores the document once. Selection and decoding run
independently for each budget, with alternating order. Each budget's
total includes the common scoring time and its own selection time.
Adding both totals would count the common work twice. Report arithmetic
means over repetitions within documents, then over documents within
each task, then equally over tasks and, if combining budgets, over both
budgets. Individual timings will vary with the backend, GPU and system
load.

All files appear under `<work>/timing/`.

- `spec.json` and `row_*.json` contain the run metadata, individual stages
  in seconds and fingerprints of every score profile and output.
- `requests.csv` gives milliseconds per budget. The sum of encode,
  suffix preparation, source prefill, background, positive query, score
  combination, remaining overhead and selection equals total_ms. Each
  stage uses CUDA synchronization. The two QA comparison fields are
  empty unless the independent QA check ran.
- `gpu.csv` records timestamp, GPU index, GPU-Util in percent, used memory
  in MiB and power in watts every two seconds from warm-up through the
  timed trajectories. Sampling only at trajectory boundaries for other
  processes can miss brief overlaps.
- `verified.json` records integrity checks, GPU utilization and memory
  separately. KV bytes count distinct storage retained by cropped views.
  Background bytes count retained NumPy arrays on the host. The GPU
  allocator peak includes resident weights. Host metadata and token lists
  are excluded from cache byte counts.

To rebuild the CSV from a complete run without loading a model, use

~~~bash
python -m experiments.calibration.timing --work runs/calibration --summarize-only
~~~

For a separate read-only archive, add `--rows path/to/archive` and use a
different output work directory. The archive must contain the spec and
every scheduled row. Add `--verify-qa --model path/to/snapshot` when the
output work directory also contains the prepared documents and vectors.
Without this option the replay uses only timing records and leaves QA
comparisons blank. The released [compact reference CSV](reference/timing.csv.gz)
is for comparing aggregated timings and does not contain the raw stage
records.
