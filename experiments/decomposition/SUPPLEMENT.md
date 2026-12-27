# Supplementary analysis of query and order effects

[Back to the three components and scoring rules](README.md)

The paper groups seven terms of a three-factor ANOVA into three components. We split the query group in two. This gives **four components of the same three factors**. No new factor or extra forward pass is needed for the split itself.

~~~bash
python -m pip install numpy matplotlib
bash scripts/reproduce_decomposition.sh reference
~~~

Run from the repository root with Python 3.10+. NumPy suffices for the tables. Matplotlib adds the PNG and PDF figures under `runs/decomposition/reference/`. [Fresh runs](#fresh-measurements) are separate.

## Reconstructing the paper experiment

![The three and four components of a single replicated experiment](../../docs/four_components.png)

[Vector figure](../../docs/four_components.pdf) · [Sample construction](paper_inputs.py) · [Attention and variance calculation](paper_score.py)

Let $t$ denote a source token identity, $p$ a sentence order and $q$ a question. All percentages are shares of total centered attention variance within a head and sample. A subscript with two or three letters denotes an interaction.

| Group | Terms | What changes |
|---|---|---|
| $I$ | $t$ | Average attention varies across token identities |
| $S$ | $p + tp$ | Attention shared across questions varies with the order |
| $R$ | $q + tq$ | The response to the question persists on average over orders |
| $D$ | $qp + tqp$ | The question response varies with the order |

The paper’s query-context component contains **all four terms involving $q$**. Its share is exactly the sum of the shares for $R$ and $D$ at every layer on the same data. $I$ is specific to the observed token within its sentence. $S$ includes changes to contextual representations when sentences move. None of the terms identifies semantic importance by itself.

| Additive Qwen2.5-7B-Instruct analysis | Token $I$ | Order $S$ | $R$ | $D$ | Query total |
|---|---:|---:|---:|---:|---:|
| [Published Figure 1c](../../paper/DAPC-extended.pdf), approximate | 22.20 | 57.70 | — | — | 20.10 |
| Replication, same first-position rule | 23.24 | 59.65 | 3.26 | 13.85 | 17.11 |
| Replication, complete identities only | 23.13 | 59.74 | 3.25 | 13.89 | 17.14 |

We read the historical three-group values from the vector figure. The four-group values come from a new run. The original head tensors and full numerical environment were unavailable. The difference between the published and replicated query totals is **2.99 percentage points**. The split itself accounts for zero of that difference. In the replication $D$ exceeds $R$ in each of the 28 layer averages and in each of the six task averages. The ratio of the two overall averages $D/(R+D)$ is 80.96%.

**Protocol.** Follow [Appendix B.2](../../paper/DAPC-extended.pdf) with 50 eligible LongBench v1 examples each from NarrativeQA, HotpotQA, MuSiQue, Qasper, GovReport and PassageRetrieval-en. Keep complete sentences within 2,048 tokens, requiring at least eight. Use the original order plus nine permutations and the original question plus eleven alternatives. The sampler draws other question fields within the dataset first, then falls back to other datasets and fixed prompts when needed. The generator uses seed 42. It recreates all 300 examples, 3,000 source orders, question lists and position maps under the recovered sampling code.

Use the short suffix `" Pay more attention to key information about: {query} "`. For each layer and head, take the final suffix row, align keys by sentence and within-sentence offset, and exclude the first context position of each order. Each head contributes its own normalized fractions. Average the fractions over heads, examples and finally layers. The replication uses BF16, SDPA and reconstruction of the final row from the rotated query and cached keys. The historical implementation used eager attention. We have not isolated the remaining numerical differences.

The original missing-cell rule drops the first position of each permutation and unmapped offsets. We retain its weighted marginal formulas and residual convention for comparability. The masked design is unbalanced, so small negative residuals are possible for individual heads. We leave them intact. The complete-case row removes any token identity missing under any order, giving a balanced orthogonal decomposition.

## Which attention rows are we measuring?

![Task-template readouts by head reduction, plus a within-forward comparison of full suffix and post-prefix rows on six tasks.](../../docs/readouts.png)

[Vector figure](../../docs/readouts.pdf) · [Matched readouts](paired.py) · [Prefix control](prefix.py) · [Pooled layers and zoom](../../docs/pooled_layers.pdf)

The follow-up uses the [calibration cohort](../calibration/DATA.md), a different six-task sample of 450 questions in 261 documents. Each document contributes one fixed 1,024-token block, four orders and a grid of the target question plus three references. We align exact token IDs, exclude every identity that occurs first in any order, and compute fractions for each question’s grid. We average questions within document, documents within task and then the six tasks equally. The table gives $R+D$ as a percentage of total variance, averaged over the 28 layers.

| Wrapper | Last row, per head | Last row, pooled | All rows, per head | All rows, pooled |
|---|---:|---:|---:|---:|
| Short suffix | 12.85 | 5.14 | 6.46 | 3.29 |
| Full task template | 27.16 | 22.49 | 2.58 | 1.40 |

On a given forward pass, **per head** decomposes each head before averaging the fractions. **Pooled** sums the heads in a layer first. Squaring and normalizing do not commute with summation. Strong features that many heads share may dominate a pooled profile. In the full-template condition, changing the rows while keeping heads separate moves the share from 27.16% to 2.58%. Pooling then gives 1.40%. Reversing the order gives an intermediate value of 22.49%. The effect of the wrapper also depends on the readout.

**A check on the mechanism.** The common initial token sequence occupies 78.49% of the target suffix on average. A causal row before the first differing token cannot use a later question. We keep the full forward pass and sum heads as before, varying only the statistic used to score a context token.

| Rows summed | Divisor for each prompt | Query share |
|---|---|---:|
| Entire suffix | Full suffix length | 1.40% |
| After the shared prefix | Full suffix length | 22.77% |
| After the shared prefix | Remaining length | 17.18% |

Removing the shared rows from the statistic increases the share on all six tasks. The remaining rows include any tokens after the question. Both the common profile and the choice of denominator matter when suffix lengths differ. The 1.40% describes the pooled, full-template readout. It does not quantify how much the question matters for answering. No downstream accuracy is inferred from this control.

## From signed token scores to NN, NQ and QQ

[Score decomposition](../../dapc/decomposition.py) · [Block analysis](study.py) · [Selector](../../dapc/selection.py) · [QA experiment](../calibration/README.md)

For one token, let $A_p$ be its target attention in order $p$ and $F_p$ the average of three task-matched profiles. The substitute questions ask about dates, people and organizations, and locations. The four-profile background $B_p$ includes the target. Let $C_p$ be its residual.

$$
B_p = (A_p+3F_p)/4, \qquad C_p=A_p-B_p.
$$

For the original order $p=0$, the **signed** effects are

$$
I=\operatorname{avg}_p B_p, \qquad S=B_0-I, \qquad
R=\operatorname{avg}_p C_p, \qquad D=C_0-R.
$$

Thus $A_0=I+S+R+D$. Signed effects can be negative. Variance shares use centered sums of squares across the full grid. Squaring these four scores at one token in the original order would answer a different question.

$$
Q=R+D=C_0=\frac{3}{4}(A_0-F_0), \qquad
N=A_0-L=\frac{4}{3}Q+(F_0-L).
$$

The original negative prompt gives $L$. It is a cheap proxy for the matched reference profile $F_0$. The positive scale factor alone preserves rankings. The additional term $F_0-L$ varies by token and can move both anchors and spans. We only need permutations to separate $R$ and $D$. Their sum can be obtained directly in the original order.

- **NN** uses $N$ for candidate endpoints and ranking.
- **NQ** keeps those endpoints, ranks the resulting spans by their average $Q$ and uses $Q$ for residual token selection. This requires the negative prompt and three matched references.
- **QQ** also selects endpoints with $Q$. It no longer needs $L$.
- **P1** and **N/A** each use one matched profile for both steps. Their scores subtract the date question or the literal placeholder in the same task template. The reader always receives the real question.

**What changed in the ranking?** A separate signed-score analysis uses one fixed question and block per document, with suffix rows averaged and heads and layers summed. On the full block, the top 204 positions of $F_0-L$ alone overlap the top 204 of $N$ by **75.23%**. The top 204 of $Q$ overlap those of $N$ by **36.71%**. After excluding eight tokens at each end, we compare the top 204 positions under $Q$ to the next 204. The across-order component $R$ accounts for **84.42%** of that signed score gap and $D$ for **15.58%**. These are ratios of task-averaged score differences on positions chosen by $Q$. They have a different denominator from the variance shares above and do not measure answer recall.

The [signed-score blocks](reference/blocks.jsonl) and [layer blocks](reference/layer_blocks.jsonl) were fixed separately. Both use one full block per document. The QA experiment scores the full eligible source for every question. The signed-score collector uses the original eight-block batching and eager suffix attention. The layer analysis reconstructs weights on the SDPA trajectory.

## Files and checks

| Offline output | Input and interpretation |
|---|---|
| `paper_layers.csv`, `paper_tasks.csv`, `paper_inputs.csv`, `four_components.*` | [Replication](reference/paper.npz) with per-head fractions under both masks and hashes of the reconstructed inputs |
| `readouts.csv`, `prefix.csv`, `readouts.*` | [Eight combinations](reference/paired.npz) and [prefix controls](reference/prefix.npz), including results by task |
| `layers.csv`, `pooled_layers.*` | [Independent projection sums](reference/projections.npz) for the full-template pooled readout, with a zoom on the same denominator |
| `components.npz`, `blocks.csv`, `summary.json` | [Signed profiles](reference/attention.npz) and identities for $A$, $Q$ and $N$ |
| `variance.csv` | Seven terms on the separate signed-score blocks, using all positions and summed layers |

The offline check compares all three independent full-template pooled estimates layer by layer. The [tests](test_study.py) check the algebra, the first-position mask, alignment, direct eager attention on a tiny Qwen2 and the archived results. The release contains derived measurements and identifiers. Original LongBench text and answers must be obtained separately.

## Fresh measurements

Use the pinned [compressor environment](../requirements-score.txt), the [LongBench v1 data](../calibration/DATA.md) and the [verified model](../calibration/reference/model.sha256). The measurement scripts target Qwen2.5-7B-Instruct on a BF16 GPU. Run from the repository root and use a fresh output directory if the inputs, model or software change.

~~~bash
export PYTHON="$PWD/.venv-score/bin/python"
export MODEL=Qwen/Qwen2.5-7B-Instruct
export DATA="$PWD/data.zip"
export WORK="$PWD/runs/calibration"
export OUT="$PWD/runs/decomposition"

# Reconstruct the 300-example experiment from Appendix B.2.
"$PYTHON" -m experiments.decomposition.paper_inputs --data "$DATA" --model "$MODEL" --out "$OUT/paper-inputs"
"$PYTHON" -m experiments.decomposition.paper_score --model "$MODEL" --inputs "$OUT/paper-inputs" --out "$OUT/measured-paper"
bash scripts/reproduce_decomposition.sh paper-report

# Prepare the separate QA cohort once, then run independent controls.
OUT="$WORK" bash scripts/reproduce_calibration.sh prepare
bash scripts/reproduce_decomposition.sh check-inputs
bash scripts/reproduce_decomposition.sh score-pairs
bash scripts/reproduce_decomposition.sh score-prefix
bash scripts/reproduce_decomposition.sh score-layers
bash scripts/reproduce_decomposition.sh score
~~~

The paper scorer supports disjoint `--rank i --shards n` jobs with zero-based ranks. Combine all 300 outputs in one directory before reporting. The other measurement modes support `--limit 1` for an engineering check. They cache completed documents so the same command can resume. The three-reference ranking and QA timings use original order only. None of these permutation sweeps is part of the reported compression latency.
