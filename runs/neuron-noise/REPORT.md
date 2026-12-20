# Growing-transformer experiment report

Generated from measured run artifacts. Missing, interrupted and failed runs are not successes.

| Run | Status | Validation loss | Test loss | Parameters | Seconds | Widths |
|---|---|---:|---:|---:|---:|---|
| noise/s17/adaptive | completed | 5.5311 | not evaluated | 326495 | 6.2 | [32, 37, 44, 46] |
| noise/s17/final_static | completed | 5.5310 | not evaluated | 326495 | 5.1 | [32, 37, 44, 46] |
| noise/s17/random_replay | completed | 5.5311 | not evaluated | 326495 | 5.7 | [38, 41, 40, 40] |
| noise/s17/replay | completed | 5.5311 | not evaluated | 326495 | 5.7 | [32, 37, 44, 46] |
| noise/s17/scheduled | completed | 5.5311 | not evaluated | 326495 | 6.0 | [63, 32, 32, 32] |
| noise/s17/small | completed | 5.5311 | not evaluated | 324480 | 5.9 | [32, 32, 32, 32] |
| noise/s17/symmetric_replay | completed | 5.5311 | not evaluated | 326495 | 5.6 | [32, 37, 44, 46] |

## Hypotheses

Primary practical effect: 0.02 nats/token lower loss. Paired seed bootstrap, 10,000 resamples, 95% interval; at least five seeds and frozen test results for a supported verdict. These intervals do not correct exploratory multiple comparisons.

- **H1 / noise: NEGATIVE CONTROL: inspect H6; predictive growth gains are not expected.** Online growth improves final quality over the fixed seed architecture. Paired seeds=0, improvement=None, CI=None.
- **H3 / noise: NEGATIVE CONTROL: inspect H6; predictive growth gains are not expected.** Chosen growth locations improve quality over budget-matched random locations. Paired seeds=0, improvement=None, CI=None.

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
