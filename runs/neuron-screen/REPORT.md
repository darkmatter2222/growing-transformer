# Growing-transformer experiment report

Generated from measured run artifacts. Missing, interrupted and failed runs are not successes.

| Run | Status | Validation loss | Test loss | Parameters | Seconds | Widths |
|---|---|---:|---:|---:|---:|---|
| tinystories/s17/adaptive | completed | 2.9251 | not evaluated | 585255 | 39.4 | [109, 118, 79, 53] |
| tinystories/s17/cadence5 | completed | 2.9253 | not evaluated | 595200 | 42.0 | [128, 128, 128, 128] |
| tinystories/s17/cadence50 | completed | 2.9328 | not evaluated | 572710 | 35.3 | [44, 41, 39, 42] |
| tinystories/s17/dense_support | completed | 2.8018 | not evaluated | 654183 | 39.7 | [86, 112, 92, 69] |
| tinystories/s17/noise0.0 | completed | 2.9263 | not evaluated | 585255 | 37.7 | [101, 128, 74, 56] |
| tinystories/s17/noise0.01 | completed | 2.9241 | not evaluated | 585255 | 40.3 | [107, 127, 73, 52] |
| tinystories/s17/threshold0.65 | completed | 2.9247 | not evaluated | 585255 | 41.1 | [98, 128, 78, 55] |
| tinystories/s17/threshold0.9 | completed | 2.9296 | not evaluated | 572060 | 34.3 | [40, 48, 35, 33] |
| tinystories/s17/two_splits | completed | 2.9235 | not evaluated | 595200 | 41.4 | [128, 128, 128, 128] |

## Hypotheses

Primary practical effect: 0.02 nats/token lower loss. Paired seed bootstrap, 10,000 resamples, 95% interval; at least five seeds and frozen test results for a supported verdict. These intervals do not correct exploratory multiple comparisons.

- **H1 / tinystories: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Online growth improves final quality over the fixed seed architecture. Paired seeds=0, improvement=None, CI=None.
- **H3 / tinystories: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Chosen growth locations improve quality over budget-matched random locations. Paired seeds=0, improvement=None, CI=None.

- **H0 (capacity bottleneck): INCONCLUSIVE until pilot learning curves and learning-rate controls are reviewed.** A larger model winning at one budget does not prove saturation.
- **H2 (adaptive vs scheduled growth efficiency): requires matching measured compute/time and reporting growth-monitor overhead.**
- **H4 (grow vs final architecture from scratch): requires time-to-target/compute-matched curves; final token-matched loss is insufficient.**
- **H5 (initialization/optimizer stability): use unit tests, logit drift, gradient and loss spikes, plus initializer ablations.**
- **H6 (noise specificity): inspect noise runs for growth without predictive improvement; conflict may reflect irreducible noise.**
- **H7 (distribution shift): compare original and shifted validation after shift, against fixed and scheduled baselines.**
- **H8 (robustness): threshold, cadence, increment, seed and probe-budget sensitivity remain exploratory until independently confirmed.**

## Interpretation limits

Parameter-tokens are a cost proxy, NOT measured FLOPs. Throughput includes growth on event steps; total elapsed includes evaluation/checkpoint overhead. Compare the same device, precision, batch and data. No infinite-growth, biological-equivalence or general intelligence claim follows from these results.

Finish the narrative with FINAL_REPORT_TEMPLATE.md. Explain every deferred/failed hypothesis, exact budgets, negative results, and next experiment.
