# Head-aggregation in Sparse-Q token selection: findings

Setup: RULER Variable Tracking, 16K context (~16.3K tokens), 4K-style
reusable body segment. Ground truth = KV deviation at the scoring layer
between full-context and position-aligned body-only cache.
Metric: recall@20% of top-KV-deviation body tokens.
Sparse-Q per paper Eq. 1-2: softmax(Q_nr K^T / sqrt(d)), causal-masked,
summed over non-reuse query rows, then aggregated over heads (max vs mean).

## Finding 1 — the head-aggregation operator flips sign across depth

Mistral-7B-Instruct-v0.3, n=30 (layers 2/5/10/15), n=10 (layers 20/26):

| layer | winner | avg diff (mean-max) | consistency | wilcoxon p |
|-------|--------|---------------------|-------------|------------|
| 2     | mean   | +0.0075             | 30/30       | 1.7e-06    |
| 5     | max    | -0.0149             | 0/30        | 1.7e-06    |
| 10    | mean   | +0.0089             | 28/30       | 2.9e-06    |
| 15    | max    | -0.0073             | 5/30        | 7.9e-05    |
| 20    | mean   | +0.0140             | 10/10       | -          |
| 26    | mean   | +0.0267             | 10/10       | -          |

Non-monotonic. Every layer individually significant. Not sampling noise.

## Finding 2 — not a model-architecture effect

Qwen3-8B (36L, 32 q-heads / 8 kv-heads) at layer 5: max wins,
avg diff -0.0369, 50/50 samples, wilcoxon p=7.5e-10.
Mistral-7B (32L, 32 q-heads / 8 kv-heads) at layer 5: max wins,
avg diff -0.0146, 20/20 samples.

Both models are GQA with identical 32/8 head ratio, and agree at layer 5.
GQA head duplication is ruled out as the explanation.

## Mechanism: unresolved. Two hypotheses tested and falsified.

H1 — head-concentration: "if signal concentrates in few heads, max wins."
Per-head recall spread (top-head minus median-head recall), 10 samples:
layer 2: 0.236 (mean wins) | layer 5: 0.077 (max wins) | layer 10: 0.137 (mean)
layer 15: 0.129 (max) | layer 20: 0.194 (mean) | layer 26: 0.138 (mean)
Direction is opposite to prediction. Falsified.

H2 — head-agreement: "if most heads carry real signal, mean wins."
Per-head Spearman correlation with ground truth, 10 samples:
layer 2:  mean_corr -0.189, frac_positive 0.125, frac>0.3 0.000 (mean wins)
layer 5:  mean_corr -0.032, frac_positive 0.381, frac>0.3 0.000 (max wins)
layer 10: mean_corr +0.080, frac_positive 0.741, frac>0.3 0.000 (mean wins)
layer 15: mean_corr +0.223, frac_positive 0.906, frac>0.3 0.328 (max wins)
layer 20: mean_corr +0.105, frac_positive 0.728, frac>0.3 0.138 (mean wins)
layer 26: mean_corr +0.196, frac_positive 0.919, frac>0.3 0.212 (mean wins)
Layer 15 has the highest head-agreement yet favours max. Falsified.

## Known confound (open)

The ground truth is recomputed at each layer, so "which operator wins at
layer L" mixes two effects: change in Sparse-Q head structure with depth,
and change in the KV-deviation target with depth. Layer 2's negative mean
head-correlation suggests the shallow-layer target may be weakly structured.
Disentangling these is not attempted here.

## Practical implication

SparseX's full->sparse boundary layer is configurable and reported as
roughly 10-20% of depth, varying by model and task. That range spans layers
where the optimal head-aggregation operator differs. A single hardcoded
operator is therefore suboptimal somewhere inside the paper's own
recommended boundary range. The paper's Eq. 2 does not specify which
operator is used.
