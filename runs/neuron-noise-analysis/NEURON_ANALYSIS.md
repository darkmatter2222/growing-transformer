# Independent lineage campaign analysis — runs\neuron-noise

Task: noise; seeds: 17; bootstrap seed 20261220, 10000 resamples, gate 0.02 nats/token.

## Integrity

- Run statuses: {"small": {"completed": 1}, "adaptive": {"completed": 1}, "scheduled": {"completed": 1}, "replay": {"completed": 1}, "random_replay": {"completed": 1}, "symmetric_replay": {"completed": 1}, "final_static": {"completed": 1}}
- Unique data manifests: 0
- processed_tokens mismatches vs 19,660,800: [(17, 'adaptive', 1638400), (17, 'final_static', 1638400), (17, 'random_replay', 1638400), (17, 'replay', 1638400), (17, 'scheduled', 1638400), (17, 'small', 1638400), (17, 'symmetric_replay', 1638400)]

| Seed | adaptive splits | replay steps match | random_replay match | symmetric_replay match (specs/sibling-dist) |
|---|---:|---|---|---|
| 17 | 31 | True | True / pt-ok=True / parent-overlap=0.00 | True / specs=0 / sib=0.0 |

## Paired contrasts (baseline − adaptive; positive = adaptive better)

| Contrast | Split | n | Mean | 95% CI | Verdict |
|---|---|---:|---:|---|---|
| N1_small | validation | 1 | -0.0000 | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| N2_random_replay | validation | 1 | +0.0000 | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| N3_symmetric_replay | validation | 1 | +0.0000 | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| replay_exact | validation | 1 | +0.0000 | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |
| scheduled | validation | 1 | +0.0000 | — | INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing |

## N4 descriptive (adaptive vs final_static, equal final graph)

| Seed | Topology equal | adaptive test | final_static test | adaptive val | final_static val | param-tokens (ad vs fs) | seconds (ad vs fs) |
|---|---|---:|---:|---:|---:|---|---|
| 17 | True | None | None | 5.5311 | 5.5310 | 532866048000 vs 534929408000 | 6.2 vs 5.1 |

## Growth and trigger quality (adaptive)

| Seed | Splits | First/last step | Final widths | Cap blocks | Pending final birth | Specialized | Mean birth drift | Sibling distance | Selection rate | Selected score | Pool score | Selected percentile | Above threshold |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 31 | 100/400 | [32, 37, 44, 46] | none | True | 30 | 0.0177 | 0.003956 | 0.78 | 0.924 | 0.870 | 1.000 | 1.00 |
