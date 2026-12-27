![DAPC · Efficient Prompt Compression with Debiased Attention for Long-Context Transformer Inference · AAAI-27 Oral](docs/dapc.svg)

<p align="center">
  <a href="paper/DAPC-extended.pdf"><strong>Extended paper</strong></a> &nbsp; · &nbsp;
  <a href="paper/DAPC-Poster.pdf"><strong>Poster</strong></a> &nbsp; · &nbsp;
  <a href="https://raw.githubusercontent.com/xiaoloongmeng/DAPC/main/paper/DAPC-Oral.pptx"><strong>PPT</strong></a>
</p>

## Abstract

**Observation.** Attention often favors the same tokens across questions, partly because of their position and local context. Within a multi-token answer, uneven attention can lead a compressor to keep only part of the phrase.

**Method.** DAPC compresses prompts without training. Contrast-based Attention Debiasing (CAD) subtracts the attention profile of a short negative prompt from the question’s profile. Anchor2Span (A2S) treats high-scoring tokens as candidate right endpoints and ranks spans by their average debiased score.

## Key observations and conclusions

![Original Figure 1. Position sensitivity and phrase fragmentation on DenseNeedle, the three-component decomposition, and examples of local and vertical attention.](docs/figure1.png)

**A compressor can find the right phrase and still lose the answer.** In panels (a–b), Attn-QA often retains only part of the target. In panel (c), about four fifths of the variance is shared across questions. Panel (d) illustrates how a vertical stripe can mark a useful endpoint for a span. A peak alone cannot tell us whether a token answers the question.

<p align="center">
  <img src="docs/figure2.png" width="640" alt="Original Figure 2. CAD scores the negative and positive queries against the same cached chunk, then subtracts their attention profiles.">
</p>

**CAD** subtracts a background profile for each chunk. **Anchor2Span** treats high scores as candidate right endpoints, ranks spans by their average score and fills any remaining space with individual tokens. With Qwen2.5-7B-Instruct and 2,000 retained tokens, DAPC raises the 16-task LongBench score from **36.51** for Attn-QA to **42.09**.

## Reproduction

Run the three commands below from the repository root with Bash and Python 3.10+. Install NumPy and Matplotlib with `python -m pip install numpy matplotlib`. The default runs use the released measurements offline. Each experiment also includes instructions for collecting new observations with a model.

### 1. Where does the answer disappear?

[DenseNeedle](experiments/denseneedle/README.md) places 50 six-letter values in each context. We ask for each value in turn and group answers by position.

~~~bash
bash scripts/reproduce_denseneedle.sh
~~~

At 30% retention, Attn-QA exact match falls from **53.6%** in the first bin to **4.8%** in the sixth and reaches **76.0%** in the last. Partial retention followed by an incorrect answer accounts for **78.6% of all trials** with Attn-QA and **9.0%** with CAD. The curve labeled DAPC in panel (a) used token-level CAD.

The script reconstructs all 40 position bins from 10,000 outcomes and generates 2,500 examples for fresh runs. The new corpus fixes the key order because the historical order could not be recovered.

### 2. Which part of attention changes with the question?

[Three-component decomposition](experiments/decomposition/README.md) · [Vector figure](docs/three_components.pdf)

~~~bash
bash scripts/reproduce_decomposition.sh
~~~

![Figure 1c and the two scoring rules. Token identity accounts for 22.2% of variance, position and order for 57.7%, and query-context for 20.1%. CAD subtracts one negative profile. The three-reference score subtracts the four-question average.](docs/three_components.png)

**What the three colors mean.** We follow each source token while varying the question and the order of the sentences. Its attention score under the real question is $A=I+S+Q$.

- **$I$ · Token identity** is the token’s average attention across questions and orders.
- **$S$ · Position and order** is the shift in that average for the original sentence order.
- **$Q$ · Query-context** is the change associated with the real question at that order. It includes interactions with sentence order.

The two blue bands together account for about **79.9%** of the variance in the published Figure 1c. This motivates subtracting a shared background $B=I+S$. The percentages describe variation across the experiment. We use the **signed score of each token** for compression.

### 3. How do we estimate the background?

All scores below refer to the same source token in the original order. The compressor averages attention over the entire prompt suffix and sums across heads and layers. Figure 1c uses the final suffix row of each head separately and a different set of questions.

**Original CAD score $N$.** Let $L$ be the attention score for that token under *Pay attention to redundant information.* One extra prompt provides a lightweight estimate of the shared background.

$$
N=A-L.
$$

**Why these references?** Asking only about dates may draw extra attention to years. To see which tokens attract attention across topics, we keep the document and task template fixed and vary only the question. All six tasks use [the same three questions](experiments/calibration/README.md#reference-prompts-and-scoring) about dates and time periods, people and organizations, and locations. We chose them before evaluation, without using answers or F1 scores.

**Three-reference score $Q$.** Let $F_1,F_2,F_3$ be a token’s scores for these questions, in order. Their mean $F=(F_1+F_2+F_3)/3$ gives each topic equal weight. The background averages over **all four questions**, including the real one, so $B=I+S=(A+3F)/4$.

$$
Q=A-(I+S)=A-\frac{A+3F}{4}=\frac{3}{4}(A-F).
$$

The factor $3/4$ preserves rankings. What can change the ranking is the token-specific difference $F-L$. Computing $Q$ requires only the original order. Sentence permutations are needed to separate $I$ from $S$.

**From tokens to spans.** Attn-QA ranks individual tokens by raw attention $A$. For the three Anchor2Span variants, the first letter gives the score used to select right endpoints. The second gives the score used to rank spans and fill any remaining space with individual tokens. The [six-task experiment](experiments/calibration/README.md) keeps the reader’s real question fixed across 450 questions in 261 documents.

| Method | Anchor score | Ranking score | 2K F1 |
|---|---|---|---:|
| Attn-QA | — | $A$ (tokens) | 34.33 |
| NN · original DAPC | $N=A-L$ | $N=A-L$ | 38.83 |
| NQ · change ranking | $N=A-L$ | $Q=\frac{3}{4}(A-F)$ | 42.37 |
| QQ · change both | $Q=\frac{3}{4}(A-F)$ | $Q=\frac{3}{4}(A-F)$ | **43.95** |

~~~bash
bash scripts/reproduce_calibration.sh
~~~

![Six-task F1 at 2,000 tokens. Changing ranking from NN to NQ adds 3.54 points. Changing endpoints from NQ to QQ adds 1.58. The bottom rows show first-question and reuse times.](docs/comparison_2k.png)

- **Attn-QA → NN → NQ → QQ.** At 2K, NN gains **4.50 F1 points** over Attn-QA. Switching to $Q$ adds **3.54** for ranking and another **1.58** for endpoints. QQ reaches **43.95 F1** (**+5.12** over NN).
- **One reference.** P1 (dates) scores **41.15 F1**. The `N/A` placeholder reaches **42.69 F1** and saves **389 ms** on first-question compression compared with QQ.

[2K compression times](experiments/calibration/TIMING.md) exclude generation. We timed first questions on nine documents across six tasks and follow-ups on six documents across three tasks, all on a warmed A100. For each follow-up, we reuse the background, source IDs and compressor KV cache and score the new question.

## Citation

[arXiv:2612.08622](https://arxiv.org/abs/2612.08622)

```bibtex
@misc{meng2026dapcefficientpromptcompression,
  title={{DAPC}: Efficient Prompt Compression with Debiased Attention for Long-Context Transformer Inference},
  author={Xiaolong Meng and Junping Du and Zhe Xue and Yingxia Shao
          and Zeli Guan and Tong Zhao and Di Wang and Ming Weng},
  year={2026},
  eprint={2612.08622},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.08622},
}
```
