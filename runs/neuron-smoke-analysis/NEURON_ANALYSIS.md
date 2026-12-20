# Independent lineage campaign analysis — runs\neuron-smoke

Task: recall; seeds: 17; bootstrap seed 20261220, 10000 resamples, gate 0.02 nats/token.

## Integrity

- Run statuses: {"adaptive": {"completed": 1}, "replay": {"completed": 1}, "random_replay": {"completed": 1}, "final_static": {"completed": 1}}
- Unique data manifests: 0
- processed_tokens mismatches vs 19,660,800: [(17, 'adaptive', 256), (17, 'final_static', 256), (17, 'random_replay', 256), (17, 'replay', 256)]

| Seed | adaptive splits | replay steps match | random_replay match | symmetric_replay match (specs/sibling-dist) |
|---|---:|---|---|---|
| 17 | 4 | True | True / pt-ok=True / parent-overlap=0.00 | None / specs=None / sib=None |

## Paired contrasts (baseline − adaptive; positive = adaptive better)

| Contrast | Split | n | Mean | 95% CI | Verdict |
|---|---|---:|---:|---|---|
| N1_small | validation | 0 | — | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| N2_random_replay | validation | 1 | -0.0000 | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| N3_symmetric_replay | validation | 0 | — | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| replay_exact | validation | 1 | +0.0000 | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| scheduled | validation | 0 | — | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |

## N4 descriptive (adaptive vs final_static, equal final graph)

| Seed | Topology equal | adaptive test | final_static test | adaptive val | final_static val | param-tokens (ad vs fs) | seconds (ad vs fs) |
|---|---|---:|---:|---:|---:|---|---|
| 17 | True | None | None | 3.4244 | 3.4800 | 852352 vs 858112 | 0.5 vs 0.4 |

## Growth and trigger quality (adaptive)

| Seed | Splits | First/last step | Final widths | Cap blocks | Pending final birth | Specialized | Mean birth drift | Sibling distance | Selection rate | Selected score | Pool score | Selected percentile | Above threshold |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 4 | 2/8 | [11, 13] | none | True | 3 | 0.0000 | 0.003231 | 1.00 | 0.920 | 0.821 | 1.000 | 1.00 |
