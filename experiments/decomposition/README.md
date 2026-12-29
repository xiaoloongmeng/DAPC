# Three components of attention

[Vector figure](../../docs/three_components.pdf) · [Signed decomposition](../../dapc/decomposition.py) · [Token scoring](../../dapc/selection.py) · [QA and timing](../calibration/README.md)

![The published three variance components and the two token scores used for compression.](../../docs/three_components.png)

## Reproduce the figure and scores

Run from the repository root with Python 3.10+ and Bash. NumPy suffices for the numbers. Matplotlib generates the PNG and PDF.

~~~bash
python -m pip install -r requirements.txt
bash scripts/reproduce_decomposition.sh
~~~

The command writes to `runs/decomposition/three/`. The left and right panels use different measurements.

| Output | What it contains |
|---|---|
| `three_components.png` and `three_components.pdf` | Published layer curves with the two token scoring rules |
| `published_layers.csv` | Approximate $I$, $S$ and $Q$ shares at each of the 28 layers in Figure 1c |
| `components.npz` | Eight arrays of signed scores and input profiles, each covering 261 blocks × 1,024 source positions |
| `identities.csv` and `summary.json` | Block identifiers, reconstruction errors and the summary across blocks |

## What the paper measured

For a fixed source token, vary question $q$ and sentence order $p$. Let $A_{q,p}$ be attention from the final prompt token to that source position, aligned by sentence and within-sentence offset. Define the shared profile $B_p$ by averaging over questions in order $p$.

$$
B_p=\operatorname{avg}_q A_{q,p},\qquad
I=\operatorname{avg}_p B_p,\qquad S_p=B_p-I,\qquad Q_{q,p}=A_{q,p}-B_p.
$$

This gives $A_{q,p}=I+S_p+Q_{q,p}$. In the original sentence order we write $A$, $B$, $S$ and $Q$ for the corresponding quantities under the real question.

| Symbol | Meaning | Terms grouped in Figure 1c | Approximate variance share |
|---|---|---|---:|
| $I$ | Token identity, averaged across questions and orders | Token main effect | 22.2% |
| $S$ | Change in shared attention when sentence order changes | Order and token × order | 57.7% |
| $Q$ | Question-specific deviation in the current order | Every term involving the question | 20.1% |

The left panel reproduces [Figure 1c](../../paper/DAPC-extended.pdf) from the [values extracted from its vector paths](reference/figure1c.csv). The paper used 300 samples, 12 queries and 10 sentence orders, with the first context position excluded. The paper and the QA study use different question sets. Each defines its own background and query component. The fractions are computed per head, then averaged across heads and samples within a layer. The legend averages the 28 layers. Variance analysis centers $I$ before measuring its energy. The signed decomposition retains its mean.

With PyMuPDF installed, the plotted values can be [extracted](extract_published.py) again directly from the unchanged paper.

~~~bash
python -m experiments.decomposition.extract_published --out runs/decomposition/figure1c.csv
~~~

The original per-head tensors were unavailable. A separate replication gave 23.24%, 59.65% and 17.11%, respectively. See the [protocol, replication gap and readout controls](SUPPLEMENT.md) for details. The published curve and the replication are kept separate.

## Turning the decomposition into a token score

The right panel applies the same grouping to a different question pool and attention readout. The compressor scores each 1,024-token source chunk, averaging **all** suffix rows and summing heads and layers. It preserves signs after subtraction. The percentages in the left panel never enter this calculation.

| Symbol | Attention to the same source token in its original order |
|---|---|
| $A$ | Real question in the task template |
| $L$ | Standalone negative prompt, *Pay attention to redundant information.* |
| $F_1$ | Same task template with *What dates and time periods are mentioned?* |
| $F_2$ | Same template with *Which people and organizations are named?* |
| $F_3$ | Same template with *What locations and places are described?* |
| $F$ | Average of the three reference scores, $(F_1+F_2+F_3)/3$ |
| $B$ | Average over the real question and all three references, $(A+3F)/4=I+S$ |

**Original CAD.** The negative prompt provides an inexpensive proxy for the background. The original score is

$$
N=A-L.
$$

**Three-reference score.** With the four-question pool above, the query-context component is

$$
Q=A-(I+S)=A-\frac{A+3F}{4}=\frac{3}{4}(A-F).
$$

The scale factor is positive and constant, so $Q$ and $A-F$ induce the same ranking in exact arithmetic. The identity $N=\frac{4}{3}Q+(F-L)$ shows where the original ranking can change. Each token can have a different $F-L$. The query component $Q$ still contains question–order interactions and may reflect surface cues as well as meaning.

**Worked example.** Suppose one token receives $A=0.80$, $L=0.50$ and reference scores 0.20, 0.30 and 0.40. Then $F=0.30$, $B=0.425$, $N=0.30$ and $Q=0.375$. These numbers illustrate the arithmetic. The script checks the identities on the [measured profiles](reference/attention.npz).

## Using the scores in Anchor2Span

Attn-QA ranks individual tokens by the original attention score $A$ and uses no anchors. For the three Anchor2Span variants, the first letter specifies the endpoint score. The second specifies the score averaged within a candidate span and used for residual token selection. NQ keeps NN’s endpoints fixed. QQ recomputes the endpoints using the same score already used to rank spans in NQ.

| Method | Anchor score | Ranking score | Extra prompts per block | 2K F1 |
|---|---|---|---:|---:|
| Attn-QA | — | $A$ (tokens) | 0 | 34.33 |
| NN | $N=A-L$ | $N=A-L$ | 1 | 38.83 |
| NQ | $N=A-L$ | $Q=\frac{3}{4}(A-F)$ | 4 | 42.37 |
| QQ | $Q=\frac{3}{4}(A-F)$ | $Q=\frac{3}{4}(A-F)$ | 3 | **43.95** |

The [QA run](../calibration/README.md) uses the full eligible source for each of 450 questions. Compute $N$ and $Q$ directly in the original order. No sentence permutations are needed at compression time. The diagnostic separately uses one fixed question and block per document, three substitutes, and the original plus three permuted orders to separate $I$ and $S$. Each block in [the manifest](reference/blocks.jsonl) has one row in `components.npz`. Confirm the score identities offline with

~~~python
import numpy as np

with np.load("runs/decomposition/three/components.npz") as x:
    np.testing.assert_allclose(x["A"], x["I"] + x["S"] + x["Q"], atol=1e-10)
    np.testing.assert_allclose(x["B"], x["I"] + x["S"], atol=1e-10)
    np.testing.assert_allclose(x["Q"], x["A"] - x["B"], atol=1e-10)
    np.testing.assert_array_equal(x["N"], x["A"] - x["L"])
~~~

## Fresh measurements

Use the [compressor environment](../requirements-score.txt), [LongBench v1 archive](../calibration/DATA.md) and [model snapshot](../calibration/reference/model.sha256) from the QA protocol. The following example assumes the compressor environment is active and a BF16 GPU is visible.

~~~bash
export PYTHON=python
export MODEL=Qwen/Qwen2.5-7B-Instruct
export DATA="$PWD/data.zip"
export WORK="$PWD/runs/calibration"
export OUT="$PWD/runs/decomposition"
OUT="$WORK" bash scripts/reproduce_calibration.sh prepare
bash scripts/reproduce_decomposition.sh check-inputs
bash scripts/reproduce_decomposition.sh score-three
~~~

The fresh signed scores go to `$OUT/score-three/`. Add `--limit 1` to check one block. Use `bash scripts/reproduce_calibration.sh` for the archived F1 and timing data, or follow the [full QA protocol](../calibration/README.md#fresh-model-run) to generate new answers. [Additional controls](SUPPLEMENT.md) measure how sentence order and the choice of attention rows affect the result.
