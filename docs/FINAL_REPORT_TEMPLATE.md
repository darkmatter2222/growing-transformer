# Online local transformer growth: final experiment report

> Replace placeholders with measured evidence. Use NOT RUN or INCONCLUSIVE when
> evidence is missing. Never convert a software test into a model-quality result.

## Outcome

One paragraph: what ran, whether the primary hypothesis was supported at the
preregistered threshold, and the most important limitation or negative result.

## Reproduction

| Item | Measured value |
|---|---|
| Commit / dirty diff | |
| Training GPU / driver / CUDA / torch | |
| Dataset revision / tokenizer hash / split hashes | |
| Seed list / excluded or failed runs | |
| Config and preregistration paths | |
| Training tokens / target tokens / elapsed time | |
| Precision / microbatch / accumulation / sequence length | |
| Initial and final per-block widths / growth count | |
| Peak allocated and externally observed VRAM | |
| Total campaign wall time / budget remaining | |

## Hypotheses

| ID | Verdict | Effect / interval / seeds | Evidence | Limitation |
|---|---|---|---|---|
| H0 capacity gap | | | | |
| H1 growth vs small | | | | |
| H2 growth vs schedules | | | | |
| H3 useful location selection | | | | |
| H4 efficiency vs final-static | | | | |
| H5 stable state-preserving growth | | | | |
| H6 noise specificity | | | | |
| H7 shift/retention | | | | |
| H8 robustness | | | | |

## Comparisons

Include per-seed results, aggregate estimates, 95% paired intervals and practical
effect thresholds. Label token-matched, parameter-token-matched and time-matched
comparisons separately. Do not call the parameter-token proxy measured FLOPs.
Report time-to-target with the target chosen before confirmation; runs never reaching
it are censored/not reached, never omitted from the comparison.

## Figures

1. Held-out loss vs processed tokens (same tokenizer within task).
2. Held-out loss vs elapsed GPU-host wall time including growth overhead.
3. Parameter count and per-block widths vs steps, with growth-event markers.
4. Pressure scores and growth decisions, including noise/easy controls.
5. Post-growth logit drift, loss and gradient-norm spikes.
6. Shifted-task and original-task retention if H7 ran.

## Reliability and failures

Tests passed/skipped, CUDA verification, seed failures, OOM/non-finite events,
checkpoint recovery, data limitations, budget-deferred jobs, and modified recipes.
Explain any post-hoc choice and mark it exploratory.

## Interpretation and next experiment

State the narrow supported conclusion. Distinguish whether extra parameters helped,
whether the local trigger helped, and whether the procedure saved actual time.
Give one next experiment that discriminates between the remaining explanations.
