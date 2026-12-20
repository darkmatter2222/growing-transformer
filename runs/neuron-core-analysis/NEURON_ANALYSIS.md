# Independent lineage campaign analysis — runs\neuron-core

Task: tinystories; seeds: 211, 223, 227, 229, 233; bootstrap seed 20261220, 10000 resamples, gate 0.02 nats/token.

## Integrity

- Run statuses: {"small": {"completed": 5}, "adaptive": {"completed": 5}, "scheduled": {"completed": 5}, "replay": {"completed": 5}, "random_replay": {"completed": 5}, "symmetric_replay": {"completed": 5}, "final_static": {"completed": 5}}
- Unique data manifests: 1
- processed_tokens mismatches vs 19,660,800: none

| Seed | adaptive splits | replay steps match | random_replay match | symmetric_replay match (specs/sibling-dist) |
|---|---:|---|---|---|
| 211 | 231 | True | True / pt-ok=True / parent-overlap=0.00 | True / specs=0 / sib=0.0 |
| 223 | 231 | True | True / pt-ok=True / parent-overlap=0.01 | True / specs=0 / sib=0.0 |
| 227 | 231 | True | True / pt-ok=True / parent-overlap=0.00 | True / specs=0 / sib=0.0 |
| 229 | 231 | True | True / pt-ok=True / parent-overlap=0.00 | True / specs=0 / sib=0.0 |
| 233 | 231 | True | True / pt-ok=True / parent-overlap=0.00 | True / specs=0 / sib=0.0 |

## Paired contrasts (baseline − adaptive; positive = adaptive better)

| Contrast | Split | n | Mean | 95% CI | Verdict |
|---|---|---:|---:|---|---|
| N1_small | test | 5 | +0.0054 | [+0.0036, +0.0071] | NOT SUPPORTED at the preregistered practical-effect threshold |
| N2_random_replay | test | 5 | -0.0006 | [-0.0038, +0.0015] | NOT SUPPORTED at the preregistered practical-effect threshold |
| N3_symmetric_replay | test | 5 | -0.0004 | [-0.0046, +0.0028] | NOT SUPPORTED at the preregistered practical-effect threshold |
| replay_exact | test | 5 | +0.0000 | [-0.0025, +0.0017] | NOT SUPPORTED at the preregistered practical-effect threshold |
| scheduled | test | 5 | -0.0012 | [-0.0040, +0.0014] | NOT SUPPORTED at the preregistered practical-effect threshold |

## N4 descriptive (adaptive vs final_static, equal final graph)

| Seed | Topology equal | adaptive test | final_static test | adaptive val | final_static val | param-tokens (ad vs fs) | seconds (ad vs fs) |
|---|---|---:|---:|---:|---:|---|---|
| 211 | True | 2.899983122944832 | 2.8730043321847916 | 2.8864 | 2.8579 | 11352827904000 vs 11506581504000 | 36.9 vs 35.6 |
| 223 | True | 2.922956332564354 | 2.8391788601875305 | 2.9378 | 2.8487 | 11352827904000 vs 11506581504000 | 42.7 vs 40.5 |
| 227 | True | 2.9107333570718765 | 2.817456007003784 | 2.9063 | 2.8094 | 11352827904000 vs 11506581504000 | 42.6 vs 38.1 |
| 229 | True | 2.8621625304222107 | 2.8450972735881805 | 2.9117 | 2.8960 | 11352827904000 vs 11506581504000 | 42.3 vs 37.5 |
| 233 | True | 2.936711832880974 | 2.8449446260929108 | 2.9588 | 2.8688 | 11352827904000 vs 11506581504000 | 40.8 vs 31.3 |

## Growth and trigger quality (adaptive)

| Seed | Splits | First/last step | Final widths | Cap blocks | Pending final birth | Specialized | Mean birth drift | Sibling distance | Selection rate | Selected score | Pool score | Selected percentile | Above threshold |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 211 | 231 | 100/2400 | [111, 109, 76, 63] | none | True | 230 | 0.0483 | 0.013155 | 0.96 | 0.895 | 0.871 | 1.000 | 1.00 |
| 223 | 231 | 100/2400 | [112, 108, 78, 61] | none | True | 230 | 0.0561 | 0.011038 | 0.96 | 0.895 | 0.872 | 1.000 | 1.00 |
| 227 | 231 | 100/2400 | [93, 118, 81, 67] | none | True | 230 | 0.0532 | 0.010122 | 0.96 | 0.894 | 0.871 | 1.000 | 1.00 |
| 229 | 231 | 100/2400 | [92, 111, 102, 54] | none | True | 230 | 0.0505 | 0.011064 | 0.96 | 0.895 | 0.872 | 1.000 | 1.00 |
| 233 | 231 | 100/2400 | [106, 91, 93, 69] | none | True | 230 | 0.0751 | 0.012414 | 0.96 | 0.895 | 0.872 | 1.000 | 1.00 |
