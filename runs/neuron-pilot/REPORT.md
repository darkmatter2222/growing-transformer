# Growing-transformer experiment report

Generated from measured run artifacts. Missing, interrupted and failed runs are not successes.

| Run | Status | Validation loss | Test loss | Parameters | Seconds | Widths |
|---|---|---:|---:|---:|---:|---|
| tinystories/s17/width128 | completed | 3.7867 | not evaluated | 595200 | 8.5 | [128, 128, 128, 128] |
| tinystories/s17/width16 | completed | 3.8519 | not evaluated | 566080 | 8.7 | [16, 16, 16, 16] |
| tinystories/s17/width32 | completed | 3.8348 | not evaluated | 570240 | 8.4 | [32, 32, 32, 32] |
| tinystories/s17/width64 | completed | 3.7542 | not evaluated | 578560 | 7.9 | [64, 64, 64, 64] |
| tinystories/s17/width8 | completed | 3.8578 | not evaluated | 564000 | 8.5 | [8, 8, 8, 8] |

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
