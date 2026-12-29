# Reference prompts for DAPC

[Appendix G, page 29](../../paper/DAPC-extended.pdf#page=29) asks how the background attention estimate affects span selection and cost. Run all commands from the repository root. The release separates recomputing statistics from generating new answers.

## Offline table

~~~bash
bash scripts/reproduce_calibration.sh
~~~

Python 3.10+ suffices. The [report](report.py) verifies file digests, the document and question IDs and the paired grid before computing the table from [word counts](reference/quality.csv.gz) and [request times](reference/timing.csv.gz). Results appear in `runs/reference/calibration/`.

| File | Contents |
|---|---|
| `table.md` and `rows.tex` | Six rows rounded for display |
| `table.csv` | Full precision, including second-question recomputation and background-only reuse |
| `tasks.csv` | 12 methods × 6 tasks × 2 budgets |
| `comparison_2k.csv` | F1 and time for the 2,000-token budget only |
| `comparison_2k.png` and `.pdf` | [Homepage chart](../../docs/comparison_2k.pdf) if Matplotlib is installed |
| `paired.csv` and `paired_2k.csv` | Optional document bootstrap contrasts for both budgets together and 2K alone |

With NumPy installed, run `BOOTSTRAP=1 bash scripts/reproduce_calibration.sh` to include 20,000 bootstrap draws. Each draw resamples documents independently within each task and keeps all associated questions, budgets and methods together. Intervals are pointwise 2.5th and 97.5th percentiles. This exploratory sample cannot establish equivalence between one and three references.

### Appendix G and the homepage

| Method | 2K | 20% | Mean F1 | First (ms) | New question, BG + KV (ms) |
|---|---:|---:|---:|---:|---:|
| Attn-QA | 34.33 | 35.99 | 35.16 | 1196 | 235 |
| DAPC (NN) | 38.83 | 35.90 | 37.37 | 1311 | 248 |
| Original spans (NQ) | 42.37 | 41.31 | 41.84 | 1902 | 247 |
| One date question (P1) | 41.15 | 43.38 | 42.26 | 1405 | 247 |
| N/A placeholder | 42.69 | 42.55 | 42.62 | 1408 | 253 |
| Three references (QQ) | 43.95 | 43.08 | 43.51 | 1797 | 249 |

This table averages timing across both budgets. The [homepage chart](../../docs/comparison_2k.png) restricts the same measurements to 2K for both F1 and timing. Its arrows change ranking first and endpoints second. They are paired differences in this order. See the [three-component experiment](../decomposition/README.md) for the derivation of the ranking score and [timing](TIMING.md) for the reuse conditions.

## Reference prompts and scoring

For each 1,024-token source chunk, prefill once and read each suffix against its KV cache. Average suffix-to-source attention over suffix rows, then sum heads and layers in FP32. Crop back to the source length after each read. [Task templates](templates.json) and [suffix construction](../../dapc/compressor.py) preserve whitespace, including the original NarrativeQA spelling.

- `A` is the profile for the actual question in the positive task template.
- `L` uses the standalone negative instruction *Pay attention to redundant information.* The original contrast is `N = A − L`.
- `F1`, `F2` and `F3` use the positive task template with one of the following substitute questions. `P1 = A − F1`.
  1. *What dates and time periods are mentioned?*
  2. *Which people and organizations are named?*
  3. *What locations and places are described?*
- `U` puts the literal string `N/A` in the question field, leaving the rest of the positive template intact. `NA = A − U`.
- `F = mean(F1, F2, F3)` is the average over the three substitutes. The shared background `B = I + S = (A + 3F)/4` also includes the target. The three-reference score is `Q = A − B = 0.75 × (A − F)`. Accumulate the three-reference mean in FP64. The positive scale factor preserves rankings.

| Display name | Code | Right endpoints | Ranking | Extra reference reads per chunk |
|---|---|---|---|---:|
| Attn-QA | POSITIVE | Individual tokens | A | 0 |
| DAPC | NN | N | N | 1 |
| Original spans | NQ | N | Q | 4 |
| One date question | P1 | P1 | P1 | 1 |
| N/A placeholder | NA | NA | NA | 1 |
| Three references | QQ | Q | Q | 3 |

NQ needs the original negative prompt to determine the endpoints and the three matched references for ranking. Single matched prompts still contain the task instructions. The original experiment also included the token controls `tokN`, `tokQ`, `tokP1` and `tokNA` and the fixed-boundary controls `NP1` and `NNA`. All twelve run together to preserve the original reader batches.

The [selector](../../dapc/selection.py) closes a candidate span at each of the top 20% of positions in a chunk, with at least two endpoints when possible. It ranks spans globally by their mean, takes whole spans that fit, then fills residual capacity by individual score, including any unclosed tails. Ties prefer earlier positions. Final text follows the source order. For the two budgets, retain at most 2,000 tokens or 20% of the source rounded down to a multiple of 16. Only complete 16-token blocks are eligible.

Use the same selector directly on aligned, one-dimensional NumPy profiles. The `"Q"` entry in the input dictionary holds `F`, the three-reference mean. The `scores` function converts it to the signed query score `Q`.

~~~python
import numpy as np
from dapc.selection import scores, select_method

def compare(question, negative, date, people, places, placeholder, budget):
    references = np.mean([date, people, places], axis=0, dtype=np.float64)
    profiles = scores(question, {"N": negative, "Q": references,
                                 "P1": date, "NA": placeholder})
    return {arm: select_method(profiles, arm, budget)
            for arm in ("POSITIVE", "NN", "NQ", "P1", "NA", "QQ")}
~~~

For your own documents, import `DAPCCompressor` and `DAPCConfig` from `dapc` in the scoring environment. The [compressor](../../dapc/compressor.py) uses the same scoring and selection rules. By default, all positions are eligible and the question template is `{input}`. The benchmark applies the task templates and the 16-token eligibility rule above.

## Fresh model run

Use two Python environments on Linux. The tested compressor uses PyTorch 2.6.0 with CUDA 12.4 and Transformers 4.45.2. The archived reader used vLLM 0.17.1, PyTorch 2.10.0 with CUDA 12.8 and Transformers 4.57.6. Match the PyTorch wheels to the CUDA runtime. Use a BF16-capable GPU. The original run used an A100 80 GB PCIe.

~~~bash
python3 -m venv .venv-score
.venv-score/bin/python -m pip install -r experiments/requirements-score.txt
python3 -m venv .venv-reader
.venv-reader/bin/python -m pip install -r experiments/requirements-reader.txt
~~~

Download the [pinned LongBench v1 archive](DATA.md) as `data.zip`. The public manifest contains only identifiers and context hashes. Provide the same Qwen2.5-7B-Instruct weights to both environments. To verify a local snapshot, compare it with [model.sha256](reference/model.sha256) from the snapshot directory using `sha256sum -c` and the absolute path to the checksum file.

~~~bash
export PYTHON="$PWD/.venv-score/bin/python"
export READER_PYTHON="$PWD/.venv-reader/bin/python"
export DATA="$PWD/data.zip"
export MODEL=Qwen/Qwen2.5-7B-Instruct
export OUT="$PWD/runs/calibration"
export CUDA_VISIBLE_DEVICES=0
export BOOTSTRAP=1
bash scripts/reproduce_calibration.sh full
~~~

`full` executes the following stages. For separate machines or jobs, keep the same work directory and run these stages individually. Use a new directory for a different configuration.

~~~bash
bash scripts/reproduce_calibration.sh prepare
bash scripts/reproduce_calibration.sh score
bash scripts/reproduce_calibration.sh read
bash scripts/reproduce_calibration.sh timing
bash scripts/reproduce_calibration.sh report
~~~

1. [Prepare](prepare.py) verifies the fixed 450 examples on 261 documents, saves unlabeled inputs to `docs.jsonl` and isolates references in `answers.jsonl`. See [sampling and checksums](DATA.md).
2. [Score and pack](quality.py) produces per-document attention vectors, selection fingerprints and chat prompts. `WORKERS=4` parallelizes CPU packing. The SDPA prefill and eager suffix fallback are intentional. `pack.json` records how many selection and prompt hashes match the archive. Set `STRICT=1` to require every match, including reader input order.
3. [Read](reader.py) runs offline BF16 greedy generation with a 128-token cap. To preserve the exact permutation, the released [position lists](reference/pilot_positions.jsonl.gz) reconstruct 100 interleaved pilot requests. They are excluded from every QA statistic. The 450 × 12 × 2 comparison contains 10,800 predictions. `READER_MEMORY=0.28` sets the original vLLM memory fraction. Increase it if needed on a smaller card. [Evaluate](evaluate.py) computes normalized English word F1 against the best reference and writes `quality.csv`.
4. [Time](TIMING.md) requires an otherwise idle GPU and `nvidia-smi`. It validates each request against the QA selections. It includes compression through text reconstruction and excludes answer generation. Compare the same second question under full recomputation, background reuse and background plus KV reuse. Timing depends on hardware and load.
5. [Report](report.py) writes `$OUT/report/` from that run only. If the timing stage has not run, the report contains quality columns only. We first average questions within each task, then give tasks and budgets equal weight. The 200 NarrativeQA questions have the same task weight as each 50-question cohort. Compute differences before rounding.

The archived reader input digest is `b3b9a333986ad707c1b00bfbf1c7ef0f90f20e5784bc88081dae090be821939d`. Matched inputs still allow small generation differences across inference environments. A warmed, independent timing pass is necessary because the quality run shares work across methods.

## Checks and paper build

~~~bash
"$PYTHON" -m unittest discover -s experiments -v
CUDA_VISIBLE_DEVICES='' "$PYTHON" -m experiments.calibration.timing --cpu-check
~~~

To rebuild Appendix G, install PyMuPDF 1.24+ and a TeX Live distribution with pdfLaTeX, TeX Gyre Termes, Courier, booktabs and microtype. Run `PYTHON=python3 bash paper/build.sh` using the environment with PyMuPDF. The script replaces only page 29 in a temporary copy of the [extended paper](../../paper/DAPC-extended.pdf). It verifies the text and 144 dpi rendering of all 29 pages before writing `runs/paper/DAPC-extended.pdf`.
