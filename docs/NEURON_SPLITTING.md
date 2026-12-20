# Individual-neuron splitting in a transformer

This is the current experiment. Start from `feature/neuron-lineage-splitting`,
which preserves the previous `campaign/tinystories-growth` results. Those results
tested dense block expansion and are historical evidence, not results for this design.
Use `growlab.neuron_suite` and `NEURON_REPORT.md` for this campaign.

## What actually changes

Each transformer FFN contains individual GELU neurons with persistent IDs and
explicit incoming/outgoing residual-channel indices. The default has 32 neurons
per block, each with 32 incoming and 32 outgoing connections among 128 channels.
These are compact edge parameter arrays: a nonexistent connection has no parameter
and cannot become active through AdamW. Roots have seeded random connection sets.

A selected neuron becomes two children. One replaces its row; one new row is
allocated. A 10-neuron FFN becomes 11, while the other nine neurons, their connections,
their weights, and their optimizer state stay unchanged at the event. Both children
inherit exactly the parent's connection lists. There is no new attention head,
residual coordinate, layer, or connection to another hidden neuron. Attention remains
dense; local FFN connectivity is sparse. Width is the count of live neurons, so it
necessarily increases by one when one neuron splits; this does not expand every
neuron or every layer.

For parent contribution `v * GELU(w·x + b)`, birth creates
`(v/2) * GELU(w·x + b) + (v/2) * GELU(w·x + b)` over the same allowed neighbors.
Copy the incoming weights and bias; halve the outgoing weights. Halving both sides
would not preserve a nonlinear neuron's function. Exact mathematical preservation
is checked in FP32 to tolerance, with separate BF16 roundoff diagnostics.

Identical children receive identical gradients and can remain redundant forever.
The main treatment therefore waits for their first subsequent optimizer update,
then applies equal/opposite incoming-weight perturbations on inherited edges only.
Default perturbation standard deviation is `0.002 / sqrt(fan_in)`. This deliberately
breaks symmetry and may change predictions. It is logged in `specialization.jsonl`,
separately from exact birth drift in `events.jsonl`. Zero perturbation is a required
control. Child divergence alone is not evidence of useful specialization.

Adam's scalar step is retained. The children inherit incoming/bias first moments
divided by two and second moments divided by four, and copied outgoing moments.
All unrelated moments remain unchanged. This follows the initial gradient scaling
but is a heuristic: neither optimizer dynamics nor the future learning trajectory
is preserved. Weight decay also makes split and unsplit training different.

The prototype assembles zero-filled small matrices from edge arrays for ordinary
GPU GEMMs. This enforces a sparse trainable graph while using existing PyTorch
autograd and CUDA. It is **not a custom sparse CUDA engine or a sparse speedup claim**.
Dense temporary matrices still cost memory/compute. Actual live arrays grow; no
maximum-width network is preallocated. This version tests the learning hypothesis
before investing in custom kernels.

## Trigger and event timing

Every `check_every=10` optimizer steps, sample up to 64 token positions from the
last accumulation microbatch. For each neuron j, compute its sampled incoming-edge
gradient vector `g[t,j] = dz[t,j] * x[t, sources[j]]` and the score

`disagreement[j] = clamp(1 - ||mean_t g[t,j]|| / sqrt(mean_t ||g[t,j]||²), 0, 1)`.

Maintain an EMA and above-threshold streak **per neuron ID**, with no layer averaging.
Reject nearly zero gradients. After backward, clipping, AdamW update, and gradient
clearing, select the highest eligible score. Split at most `splits_per_check=1`
neuron (configurable 1–4). New descendants have their own patience and birth cooldown;
other old neurons remain eligible. Checks can run every step by setting cadence to 1.
No validation-based accept/reject loop, candidate training, or training restart occurs.

Default warmup is 100 steps, threshold .8, EMA .8, patience two checks, and descendant
cooldown 100 steps. Caps: 128 neurons per block, five million parameters, 28 GiB
allocated VRAM. The score is a gradient-dispersion proxy; it is **not measured
information density, biological stress, or a proven saturation detector**. Root
connection sets never expand, so a poorly connected lineage cannot fix missing
neighbors through splitting. A dense-support ablation tests this limitation.

## Same dataset and provenance

Reuse the existing `data/tinystories` directory, tokenizer, and `manifest.json` from
the earlier campaign. Do not prepare it again, overwrite it, or change splits.
The config expects vocab 2048; the loader validates the actual manifest vocabulary.
Source: <https://huggingface.co/datasets/roneneldan/TinyStories>.
Preparation streams a pinned revision of that dataset, takes 50,000 unique training
stories, and deterministically partitions official validation stories into 2,000
local validation and 2,000 local test stories. The tokenizer learns only training
stories. Reuse the previously recorded revision if reconstructing missing data:

```bash
python -m growlab.prepare --out data/tinystories --train-stories 50000 --heldout-stories 2000 --vocab 2048 --revision REPLACE_WITH_PREVIOUS_MANIFEST_REVISION
```

Check reconstructed manifests against the prior copy. If no prior manifest is
available, omit `--revision` to pin the resolved current revision, record that the
exact prior subset could not be verified, and never claim identical data provenance.
There is no download in CPU smoke tests. The new experiment uses the same preparation
and language-model objective as the earlier experiment, not a new synthetic benchmark.

The previous campaign has already inspected this dataset's held-out test results.
New seed replication is useful, but it does not create a never-seen test set. Label
conclusions as follow-up evidence on this reused benchmark. Independently confirming
generalization requires a separately frozen, untouched holdout later. Never use
test results to tune the new primary recipe.

## Run on the local RTX 5090

The LLM on the 3090 coordinates commands executed on the 5090 host. Use the README's
isolated Python environment and CUDA PyTorch setup. Do not install into its inference
environment or terminate competing jobs. Preserve any dirty checkout before switching.

```bash
git fetch origin
git switch feature/neuron-lineage-splitting
git pull --ff-only
python -m pip install -e '.[test,data]'
nvidia-smi -L
# If more than one GPU is visible, set CUDA_VISIBLE_DEVICES to the 5090 UUID.
python -m growlab.doctor --device cuda --architecture lineage
python -m pytest -q
python -m growlab.neuron_suite --tier smoke --out runs/neuron-smoke --hours 0.1 --execute
```

Smoke performs eight training steps on generated recall data: adaptive splits,
exact replay, random replay, and fixed training from the final graph. It verifies
plumbing; its loss is not scientific evidence. CUDA tests must actually execute,
not be skipped, on the training host. Inspect birth drift and pending specialization.
For a CPU-only developer smoke add `--set device=cpu --set precision=fp32`.

All suites print their complete plan. Omitting `--execute` performs a dry run.
Every invocation has an overall wall-clock cap and a per-run cap (default 0.5h).
Jobs run sequentially and checkpoint. Append `--resume` with exactly the same
recipe to continue interrupted runs and skip completed runs. Never change a recipe
inside an existing output directory. The total investigation remains **12 GPU
wall-hours across all invocations**, including setup, final evaluation, and retries.
Measure throughput during pilot; CPU timings do not predict 5090 throughput.

```bash
# Five fixed widths: 8, 16, 32, 64, 128; 600 steps each. Validation only.
python -m growlab.neuron_suite --tier pilot --seeds 17 --out runs/neuron-pilot --hours 2 --execute

# Seven arms x five new paired seeds = 35 runs. Freeze the recipe first.
python -m growlab.neuron_suite --tier core --seeds 211 223 227 229 233 --out runs/neuron-core --hours 6 --execute

# Generated unlearnable targets; threshold should not be interpreted as capacity.
python -m growlab.neuron_suite --tier core --seeds 17 --set task=noise --set vocab=256 --set seq_len=128 --set steps=400 --out runs/neuron-noise --hours 1 --execute

# Optional nine-arm, one-seed validation screen. Spend remaining budget only.
python -m growlab.neuron_suite --tier screen --seeds 17 --out runs/neuron-screen --hours 1 --execute
```

Reserve the remaining ~2 hours for setup, final evaluation, and pilot follow-ups.
If the budget is exhausted, report incomplete comparisons; do not silently shorten
some arms or count partial runs as successes. If pilot shows no learning, investigate
targets and optimization before running core. To distinguish capacity limits from
slow optimization, run a fixed-small model longer and at alternate learning rates
within that reserve, using new output directories:

```bash
python -m growlab.train --config configs/neuron_tinystories.json --set policy=fixed --set steps=4800 --set max_hours=0.5 --out runs/neuron-followup/long-small
python -m growlab.train --config configs/neuron_tinystories.json --set policy=fixed --set lr=0.0003 --set max_hours=0.5 --out runs/neuron-followup/lr-low
```

Optional narrow start: `--set width=8`. If selected after pilot, copy the chosen
config to a new frozen config and pass `--config` to every core run. The shipped
width-32 recipe is a starting point, not a claim that TinyStories saturates it.
Do not call a flat short loss curve proof of a capacity bottleneck.

## Controls and hypotheses

| ID | Question | Evidence / control |
|---|---|---|
| N0 | Did only the selected neuron split correctly? | Edge identity, parent retirement, exact birth, unrelated rows/Adam unchanged, repeated descendants, CPU resume, GPU BF16 tests |
| N1 | Does growth help compared with remaining small? | Adaptive vs `small`, paired seeds and equal training tokens; report extra compute |
| N2 | Does pressure choose useful neurons? | `random_replay`: same birth steps/counts, random eligible neuron IDs; equal parameter-token budget |
| N3 | Do independent children help? | `symmetric_replay`: exact adaptive parent IDs and birth times, zero perturbation |
| N4 | Is growing preferable to starting with the eventual graph? | `final_static`: same final edge topology, random fresh weights, full training; report loss vs tokens and actual seconds |
| N5 | Does the trigger mistake noise for capacity pressure? | Noise task, growth counts/caps, predictive loss and sibling divergence |
| N6 | Is behavior robust to design choices? | Exploratory threshold .65/.9, cadence 5/50, noise 0/.01, two splits/check, dense support |

Core also includes scheduled oldest-neuron splitting and exact replay. Exact replay
tests the reproducibility of the event mechanism; it is not an independent positive
control. Scheduled growth may use a different budget; never equate it with the
matched-birth random control. No-birth adaptive runs are a real negative outcome.
If random replay cannot match the eligible budget, it fails explicitly instead of
silently changing events. The sparse arrays use constant fan-in/out, so matched
birth times/counts imply matched trainable parameter-token totals, but do not prove
equal measured FLOPs or identical monitoring overhead.

`final_static` imports graph metadata from adaptive `topology.json`, never trained
weights. Each seed has its own topology. It is a post-hoc architecture control and
not part of adaptive training. Root support inheritance means descendants duplicate
edge *locations* while learning independent edge *weights*.

## Freeze, evaluate, report

Create `PREREGISTRATION_NEURONS.md` before the primary run. Record exact commit,
data manifest, chosen config, seeds, hypotheses, 0.02-nats/token practical threshold,
12-hour allocation, multiple-comparison limitations, and test-reuse disclosure.
Do not overwrite the old preregistration or reports. Freeze configuration before
opening test results. The suite intentionally runs validation only.

After all completed primary arms are frozen, run:

```bash
python -m growlab.neuron_finalize --root runs/neuron-core --device cuda
python -m growlab.neuron_report --root runs/neuron-noise
```

Finalization explicitly evaluates completed lineage checkpoints on the test split
and regenerates the report. It skips partial runs and verifies checkpoint/data
consistency through `growlab.evaluate`. It does not resume training or select arms.
Keep `NEURON_REPORT.md`, `neuron_hypotheses.json`, `results.csv`, curves, configs,
manifests, environment records, events, specialization logs, metrics, topology,
and last checkpoints. Legacy `REPORT.md` supplies general plots; its H labels
exclude lineage runs. N0/N4–N6 require written interpretation; they are not silently
declared supported by a p-value.

N1–N3 require five independent paired seeds, completed equal-token runs, matching
recipes/manifests, and final test results. Replay contrasts additionally require
equal parameter-tokens and birth steps/counts. Report paired bootstrap 95% intervals
and practical effects. The automatic threshold is provisional and does not correct
multiple comparisons or turn a reused test set into an independent confirmation.
Report useful specialization only if held-out prediction improves against controls;
weights diverging, more neurons, or lower training loss alone are insufficient.

Events include persistent parent/child IDs, layer, connection lists, widths, score,
parameter count and birth logit drift. Checkpoints include live topology, ancestry,
pending specialization, optimizer, controller, RNG and counters. A birth at the final
step can remain pending and has not trained; report it rather than calling it a
specialized child. VRAM limits are checked after steps, not an allocation guarantee;
OOM failures must be reported and resumed only from a valid prior checkpoint.

## Implementation verification

`tests/test_lineage.py` exercises a 10→11 split, inherited sparse edges, unchanged
unrelated parameters and Adam state, descendants, delayed specialization, symmetric
twins, per-neuron selection, cooldown/caps, real backward probes, exact CPU resume
across a pending birth, exact replay, random budget replay, final-graph import,
suite planning/reporting and a conditional CUDA BF16 training test. The original
dense harness tests remain in place for regression coverage.

See [NEURON_VALIDATION.md](NEURON_VALIDATION.md) for what was actually run during
implementation. GPU results must come from the 5090 host, not this developer smoke.
