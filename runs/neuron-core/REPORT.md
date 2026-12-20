# Growing-transformer experiment report

Generated from measured run artifacts. Missing, interrupted and failed runs are not successes.

| Run | Status | Validation loss | Test loss | Parameters | Seconds | Widths |
|---|---|---:|---:|---:|---:|---|
| tinystories/s211/adaptive | completed | 2.8864 | 2.9000 | 585255 | 36.9 | [111, 109, 76, 63] |
| tinystories/s211/final_static | completed | 2.8579 | 2.8730 | 585255 | 35.6 | [111, 109, 76, 63] |
| tinystories/s211/random_replay | completed | 2.8783 | 2.8931 | 585255 | 38.3 | [102, 90, 91, 76] |
| tinystories/s211/replay | completed | 2.8823 | 2.8953 | 585255 | 41.6 | [111, 109, 76, 63] |
| tinystories/s211/scheduled | completed | 2.8804 | 2.8935 | 585255 | 49.9 | [128, 103, 64, 64] |
| tinystories/s211/small | completed | 2.8887 | 2.9021 | 570240 | 32.1 | [32, 32, 32, 32] |
| tinystories/s211/symmetric_replay | completed | 2.8773 | 2.8916 | 585255 | 33.5 | [111, 109, 76, 63] |
| tinystories/s223/adaptive | completed | 2.9378 | 2.9230 | 585255 | 42.7 | [112, 108, 78, 61] |
| tinystories/s223/final_static | completed | 2.8487 | 2.8392 | 585255 | 40.5 | [112, 108, 78, 61] |
| tinystories/s223/random_replay | completed | 2.9376 | 2.9225 | 585255 | 41.8 | [79, 97, 90, 93] |
| tinystories/s223/replay | completed | 2.9379 | 2.9236 | 585255 | 41.7 | [112, 108, 78, 61] |
| tinystories/s223/scheduled | completed | 2.9386 | 2.9254 | 585255 | 47.3 | [128, 103, 64, 64] |
| tinystories/s223/small | completed | 2.9440 | 2.9287 | 570240 | 39.5 | [32, 32, 32, 32] |
| tinystories/s223/symmetric_replay | completed | 2.9388 | 2.9246 | 585255 | 40.4 | [112, 108, 78, 61] |
| tinystories/s227/adaptive | completed | 2.9063 | 2.9107 | 585255 | 42.6 | [93, 118, 81, 67] |
| tinystories/s227/final_static | completed | 2.8094 | 2.8175 | 585255 | 38.1 | [93, 118, 81, 67] |
| tinystories/s227/random_replay | completed | 2.9052 | 2.9116 | 585255 | 40.7 | [71, 107, 88, 93] |
| tinystories/s227/replay | completed | 2.9056 | 2.9112 | 585255 | 41.1 | [93, 118, 81, 67] |
| tinystories/s227/scheduled | completed | 2.9039 | 2.9086 | 585255 | 48.4 | [128, 103, 64, 64] |
| tinystories/s227/small | completed | 2.9107 | 2.9158 | 570240 | 37.4 | [32, 32, 32, 32] |
| tinystories/s227/symmetric_replay | completed | 2.9084 | 2.9130 | 585255 | 39.1 | [93, 118, 81, 67] |
| tinystories/s229/adaptive | completed | 2.9117 | 2.8622 | 585255 | 42.3 | [92, 111, 102, 54] |
| tinystories/s229/final_static | completed | 2.8960 | 2.8451 | 585255 | 37.5 | [92, 111, 102, 54] |
| tinystories/s229/random_replay | completed | 2.9146 | 2.8636 | 585255 | 39.7 | [81, 101, 97, 80] |
| tinystories/s229/replay | completed | 2.9136 | 2.8646 | 585255 | 40.2 | [92, 111, 102, 54] |
| tinystories/s229/scheduled | completed | 2.9146 | 2.8640 | 585255 | 48.4 | [128, 103, 64, 64] |
| tinystories/s229/small | completed | 2.9190 | 2.8704 | 570240 | 38.2 | [32, 32, 32, 32] |
| tinystories/s229/symmetric_replay | completed | 2.9112 | 2.8607 | 585255 | 37.9 | [92, 111, 102, 54] |
| tinystories/s233/adaptive | completed | 2.9588 | 2.9367 | 585255 | 40.8 | [106, 91, 93, 69] |
| tinystories/s233/final_static | completed | 2.8688 | 2.8449 | 585255 | 31.3 | [106, 91, 93, 69] |
| tinystories/s233/random_replay | completed | 2.9617 | 2.9386 | 585255 | 39.5 | [88, 92, 89, 90] |
| tinystories/s233/replay | completed | 2.9584 | 2.9378 | 585255 | 39.8 | [106, 91, 93, 69] |
| tinystories/s233/scheduled | completed | 2.9544 | 2.9351 | 585255 | 46.7 | [128, 103, 64, 64] |
| tinystories/s233/small | completed | 2.9651 | 2.9427 | 570240 | 35.6 | [32, 32, 32, 32] |
| tinystories/s233/symmetric_replay | completed | 2.9610 | 2.9406 | 585255 | 40.8 | [106, 91, 93, 69] |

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
