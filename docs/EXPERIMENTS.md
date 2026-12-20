# Hypotheses, protocols and exploration matrix

All numeric settings here are initial experimental choices. Record changes before
confirmation. No dataset guarantees a quickly saturated transformer. Establish a
finite-budget capacity gap and keep optimization explanations alive.

## Primary hypotheses

| ID | Hypothesis | Required evidence | Verdict gate |
|---|---|---|---|
| H0 | The seed architecture is a useful capacity-limited starting point | Fixed widths 32–512, three-seed curves; small-model extra-time and LR controls | Wider model improves consistently after a reasonable optimization check. Say “finite-budget capacity evidence,” not proven saturation. |
| H1 | Online local growth improves generalization over remaining small | Adaptive vs fixed-small, identical training data stream/recipe/token budget | Primary: >0.02 nats/token test loss improvement, paired 95% interval wholly above 0.02, at least 5 seeds. |
| H2 | Signal-driven growth is more efficient than simple scheduled growth | Adaptive vs round-robin/random schedules; time-to-fixed-quality and token-matched curves | Improvement at matched measured time/compute, including monitoring costs; no automatic verdict from parameter count. |
| H3 | The signal chooses useful growth locations | Adaptive vs random-location replay with same event times and counts | Same primary loss threshold and seed gate; verify equal parameter-tokens. |
| H4 | Starting small is preferable to training the final architecture from scratch | Adaptive vs final-static; same final allocation; quality vs time/compute | Preregister target loss after pilot. Reach it earlier without degraded final quality, with uncertainty. |
| H5 | Growth preserves useful learned behavior and stable optimization | Preservation/Adam tests, logit drift, gradient norms and post-event loss curves | Software invariants pass; empirical stability assessed over seeds. Exact preservation is not expected for noisy splitting. |
| H6 | The trigger is selective rather than a noise/growth detector | Random-label negative control, easy copy control, saturation/cap frequency | No predictive gains expected on independent random targets. Persistent noise growth is evidence against specificity. |
| H7 | Growth adapts to increasing task complexity without excessive forgetting | Recall 8→16 pairs; fixed/adaptive/scheduled controls; original-task retention | Better shifted-task quality with original-task retention at comparable budget. No universal lifelong-learning claim. |
| H8 | The conclusion survives reasonable hyperparameter changes | One-factor trigger/cadence/initializer/increment screens plus independent confirmation | Report sensitivity, boundaries and failures; do not select best settings and call the entire screen confirmatory. |

Automatic report code evaluates only H1/H3 when evidence is present. H0/H2/H4–H8
require human/agent interpretation. Code correctness is not scientific support.

## Campaign sizes and priorities

| Stage | Tasks | Arms per task/seed | Seeds | Priority |
|---|---|---:|---:|---|
| Smoke | recall | 1 | 1 | Required |
| Capacity pilot | TinyStories | 5 widths | 3 | Required before main claim |
| Main | TinyStories | 8 | 3 screening, 5 confirmation | Highest scientific value |
| Recall transfer | recall | 8 | 1 initially | Secondary |
| Negative/easy controls | noise, copy, reverse | 8 each | 1 initially | Noise and fixed/adaptive are the first priorities |
| Extended | TinyStories, recall | 11, 13 | 1 initially | Only after correctness/main comparisons |

Do not run the full cross-product by default. If time is short, run the necessary
arms directly using growlab.train, then evaluate/report matching names and seeds.
The report auto-contrasts names ending in `/adaptive`, `/small`, `/random_replay`.
It does not infer comparability from friendly labels alone.

At default settings, a TinyStories core run processes 2400 × 32 × 256 =
19,660,800 tokens; a synthetic core run processes 1200 × 32 × 128 =
4,915,200 tokens. Accumulation multiplies these figures. They are **processed**
tokens; recall/copy/reverse supervise fewer positions. Data can be revisited through
sampling; unique tokens and processed tokens are not interchangeable.

## Additional runnable experiments

Use new output directories for every variant. The commands below show individual
arms; replicate the corresponding controls and seeds before interpreting them.

### A. Does the signal actually need smoothing?

```bash
python -m growlab.train --config configs/recall.json --set ema=0.0 --set patience=1 --out runs/ablation/no-smoothing
python -m growlab.train --config configs/recall.json --set ema=0.95 --set patience=3 --out runs/ablation/slow-smoothing
```

Track growth events per 1,000 steps, time to first event, final per-block allocation,
maximum width fraction and validation quality. An immediately saturated growth cap
is not proof of adaptive behavior. Compare with fixed-time additions.

### B. Probe overhead and sampling stability

```bash
python -m growlab.train --config configs/recall.json --set probe_tokens=16 --out runs/ablation/probe16
python -m growlab.train --config configs/recall.json --set probe_tokens=256 --out runs/ablation/probe256
```

Compare exact replay against adaptive for overhead: same growth times/topology,
but replay avoids backward monitoring. Report both wall-time overhead and any
numeric/path differences. Warm up kernels; use several repeats and alternate run
order to reduce thermal-order bias. The suite's simple deterministic order is not
a randomized performance study.

### C. Growth amount and maximum allocation

```bash
python -m growlab.train --config configs/tinystories.json --set increment=8 --set max_width=128 --out runs/ablation/small-cap
python -m growlab.train --config configs/tinystories.json --set increment=32 --set max_width=512 --out runs/ablation/large-cap
```

Check whether improvements follow total parameters rather than localization. A
larger cap is not free compute. Include parameter-token/time curves and final-static
controls for each allocation, not one reused baseline with a different cap.

### D. True neuron splitting versus adding unrelated features

```bash
python -m growlab.train --config configs/tinystories.json --set initializer=split --set split_noise=0.0 --out runs/ablation/split-identical
python -m growlab.train --config configs/tinystories.json --set initializer=split --set split_noise=0.01 --out runs/ablation/split-perturbed
python -m growlab.train --config configs/tinystories.json --set initializer=random --out runs/ablation/random-add
```

Identical clones can remain symmetric and fail to exploit new capacity. Perturbed
clones test specialization at the cost of a small output change. Random additions
test whether preservation helps. The location trigger and added-neuron initialization
are separate hypotheses: do not credit one for a change in the other.

### E. Complexity shift and retention

```bash
python -m growlab.train --config configs/recall.json --set shift_at=600 --set shift_pairs=16 --out runs/shift/adaptive
python -m growlab.train --config configs/recall.json --set policy=fixed --set shift_at=600 --set shift_pairs=16 --out runs/shift/small
python -m growlab.train --config configs/recall.json --set policy=scheduled --set shift_at=600 --set shift_pairs=16 --out runs/shift/scheduled
```

`validation_original` logs the original complexity after the shift. Independent
random mappings mean this tests an algorithmic complexity change, not memorization
of a permanent knowledge base. Keep sequence length fixed so changing context
length does not confound the main test. Longer-context transfer is a separate study.

### F. Trigger specificity on noise

```bash
python -m growlab.train --config configs/noise.json --out runs/noise/adaptive
python -m growlab.train --config configs/noise.json --set policy=fixed --out runs/noise/small
```

For vocabulary V, noise targets are uniform over V−4 symbols; the ideal test loss
is ln(V−4), accuracy 1/(V−4). A much better held-out result warrants a leakage/bug
investigation. Growth may continue to the resource cap; that is an informative
negative result for the heuristic, not a benchmark failure to be hidden.

### G. Does the narrow baseline just have the wrong learning rate?

```bash
python -m growlab.train --config configs/tinystories.json --set policy=fixed --set lr=0.0003 --out runs/lr/small-low
python -m growlab.train --config configs/tinystories.json --set policy=fixed --set lr=0.0012 --out runs/lr/small-high
python -m growlab.train --config configs/tinystories.json --set policy=fixed --set steps=4800 --out runs/lr/small-long
```

The main schedule is linear warmup followed by a constant LR. Extending steps does
not secretly change a cosine schedule. If fixed-small improves with tuning/extra
time, weaken the saturation claim and reassess the fair comparison.

### H. Numerical precision and optimizer age

```bash
python -m growlab.train --config configs/recall.json --set precision=fp32 --out runs/numerics/fp32
```

Compare growth decisions/drift in FP32 versus BF16. Inherited Adam scalar age is a
known limitation. A per-slice-age optimizer or independent parameter blocks would
require new implementation/tests and an explicit new experiment; it is not currently
a config flag. A reset-all-moments ablation is also future work, not implemented.

## Before calling the concept successful

1. A wider fixed reference learns better than the seed under a defensible recipe.
2. The adaptive run physically changes tensors and carries training state forward.
3. Its new dimensions get useful gradient updates; logits are not merely duplicated.
4. It beats fixed-small on untouched data across independent seeds.
5. The signal beats a budget-matched alternative, or the claim is narrowed to
   “growth helped” rather than “the trigger chose well.”
6. Added monitoring and resizing costs are included in efficiency claims.
7. Final-static and noise-control findings are disclosed, including unfavorable ones.

## Planned extensions (not included in runnable claims)

After the above works, possible next studies include adding attention heads while
preserving head dimension, adding identity-initialized residual blocks, local low-rank
branches, gradient-novelty/SVD triggers, pruning with hysteresis, full official MQAR,
and a second natural-language corpus. Each changes the hypothesis and needs matched
controls and a new preregistration. Do not silently label these as already tested.
