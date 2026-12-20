# Growing Transformer

## Current experiment: individual neurons inherit and split

**Start here:** [Individual-neuron experiment and commands](docs/NEURON_SPLITTING.md).
Branch: `feature/neuron-lineage-splitting`, based on the existing TinyStories campaign.

The new `architecture=lineage` transformer stores explicit sparse connections and
persistent neuron identities. During training, a per-neuron pressure rule chooses
one parent. Two children inherit its connections and share its output weights;
the other neurons and layers remain unchanged at that split. Training continues
with migrated Adam state. Children subsequently specialize on those same edges.

- [Full design, TinyStories reuse, hypotheses N0–N6, bounded 5090 commands](docs/NEURON_SPLITTING.md)
- [Prompt to give the other AI](examples/NEURON_COORDINATOR_PROMPT.md)
- [Implementation validation and GPU work remaining](docs/NEURON_VALIDATION.md)
- [Default experiment config](configs/neuron_tinystories.json)

```bash
python -m growlab.doctor --device cuda --architecture lineage
python -m pytest -q
python -m growlab.neuron_suite --tier smoke --out runs/neuron-smoke --hours 0.1 --execute
```

Use `growlab.neuron_suite` for the new pilot/core/screen and `NEURON_REPORT.md`
for its results. Reuse the same prepared TinyStories data. The sections below
document the original dense expansion harness and remain for reproducibility;
its zero-add primary mechanism and H-series results do not test neuron-lineage
splitting. No GPU quality improvement is established for the new mechanism yet.

## Original dense expansion harness (v1)

A single-GPU research kit for **online, locally triggered transformer growth**.
Start with small feed-forward blocks. During the existing training run, measure
local training signals, add internal dimensions to a selected block, and continue
on the next batch with the accumulated weights and Adam state.

This repository contains runnable training, synthetic tasks, TinyStories preparation,
growth controls, recovery tests, bounded experiment campaigns, and evidence reports.
**No successful research result is assumed.** A rule that grows aggressively on
random labels may be detecting noise rather than useful capacity pressure.

The intended machine has an **RTX 5090 for training**. The coordinating LLM can
run on the RTX 3090; it invokes this harness on the machine containing the 5090.
The harness uses one selected local GPU. There is no distributed training, remote
GPU routing, or dependency on the coordinating LLM's inference server.

Read [AGENTS.md](AGENTS.md) for the autonomous execution contract. All commands
below run from the repository root. `AGENTS.md` is uppercase, exactly as named.

## What is implemented

| Capability | Status |
|---|---|
| Causal decoder-only transformer, tied embeddings, SDPA, GELU FFNs | Implemented |
| Physical growth of an individual FFN's hidden dimension between optimizer steps | Implemented |
| Local gradient-disagreement statistic, EMA, threshold, patience, cooldown, width/parameter caps | Implemented; heuristic under test |
| Zero-output expansion, perturbed neuron splitting, random expansion | Implemented |
| Preserve existing Adam moments; initialize/map expanded state | Implemented and tested |
| Fixed, scheduled, random, exact replay, random-location replay, final-static controls | Implemented |
| TinyStories and four generated diagnostic tasks | Implemented |
| BF16 GPU training, CPU tests, atomic checkpoints, resume, telemetry | Implemented; verify CUDA on the target machine |
| Automatic evidence report, CSV, curves, conservative H1/H3 verdicts | Implemented |
| Attention-head growth, residual-width growth, new layers, grow/prune cycles | Future experiments; **not implemented** |
| Guaranteed capacity detector, biological fidelity, superiority over fixed models | **Not established** |

## Quick start on the RTX 5090

Linux or WSL2 with a working NVIDIA driver is the primary path. Native Windows
also works for the Python commands; `examples/run_smoke.bat` is provided.
Use Python 3.11 or 3.12 and an isolated environment. Do not upgrade the LLM's
inference environment to install this project.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CUDA 12.8 wheels support Blackwell; verify the current supported wheel/driver
# combination at https://pytorch.org/get-started/locally/ if this fails.
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[test,data]'
nvidia-smi
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1`; in Command Prompt use
`.venv\Scripts\activate.bat`. Do not install a CPU-only torch wheel for the GPU run.
The package does not force a CUDA wheel version: save `pip freeze`, driver version,
GPU name, and the actual CUDA runtime from the doctor check for reproducibility.
Dataset/tokenizer dependencies are bounded to the APIs used here.

If multiple GPUs are visible, select the **5090's UUID** from `nvidia-smi -L`:

```bash
export CUDA_VISIBLE_DEVICES=GPU-REPLACE-WITH-5090-UUID
python -m growlab.doctor --device cuda
python -m pytest -q
python -m growlab.suite --tier smoke --tasks recall --device cuda --out runs/smoke --hours 0.1 --execute
```

Set the environment variable using `$env:CUDA_VISIBLE_DEVICES='GPU-...'` on
PowerShell or `set CUDA_VISIBLE_DEVICES=GPU-...` in Command Prompt. A remote
coordinator must run these commands **on the training host**, not its own 3090 host.
The doctor rejects a non-5090 by default and tests actual forward/backward/growth
kernels; recognizing a GPU name alone does not prove wheel compatibility.

CPU smoke is also available: add `--device cpu`. GPU-specific pytest coverage is
skipped when CUDA is unavailable. CPU results establish software correctness, not
RTX 5090 performance or the scientific hypotheses.

## Data and leakage controls

### TinyStories: primary language-model benchmark

- Source: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
- Paper: [TinyStories](https://arxiv.org/abs/2305.07759).
- Dataset card currently lists `cdla-sharing-1.0`; retain attribution and consult
  the source license before redistribution. Raw data and checkpoints stay local.
- Preparation resolves the current dataset commit SHA and records it. Pass
  `--revision EXACT_SHA` to reproduce a previous preparation.
- Defaults: first 50,000 unique training stories; 2,000 validation and 2,000 test
  stories drawn from the official validation split, assigned by normalized-text hash.
- Exact normalized-whitespace duplicates are excluded across all three splits.
  This is not semantic or near-duplicate detection.
- A 2,048-token byte-level BPE tokenizer is trained **only on training stories**.
  The actual vocabulary size, tokenizer hash, split hashes, and token counts are saved.
- `uint16` memory-mapped tokens keep repeated runs independent of download speed.
  An EOS token separates stories; windows may span boundaries, identically in all arms.

```bash
python -m growlab.prepare --out data/tinystories --train-stories 50000 --heldout-stories 2000 --vocab 2048
```

Internet is needed only for installation and preparation. Once prepared, all
training/evaluation works offline. Preparation refuses to overwrite a directory.
If a download fails partway, use a fresh output path and retain the failure details.
The source subset is intentionally modest; prefix sampling may have ordering bias.
For a confirmation study, preregister another pinned subset and keep it unchanged.

Preparation writes `manifest.json`, `tokenizer.json`, `train.bin`,
`validation.bin`, `test.bin`, and split identity lists. Direct training requires
`vocab` to match the manifest; suite commands read it automatically.

### Generated diagnostic tasks: no download

| Task | Input/target example | Purpose and limitation |
|---|---|---|
| `recall` | `A:7 B:3 C:9 ... B ? A ?` predicts `3,7` at query positions | Multi-query key/value recall; changes pairs every example. A simplified local task, **not the official Zoology MQAR protocol**. |
| `copy` | `8 4 2 SEP` predicts `8 4 2` autoregressively | Easy learnability and causal-mask check. |
| `reverse` | `8 4 2 SEP` predicts `2 4 8` autoregressively | Sequence manipulation and position sensitivity. |
| `noise` | Independent random inputs and random targets | Negative control: extra dimensions should not improve unseen random-label prediction. |

Recall labels are scored only at query positions. Copy/reverse labels are scored
only in the answer region. Noise and TinyStories score every target token. Report
both processed tokens and supervised target tokens; do not compare their losses
as if these were the same task. Generated splits use separate deterministic random
streams. Incidental sequence overlap is possible in small finite domains; this is
not a guarantee of exhaustive disjointness. No test stream feeds the controller.

The canonical [Zoology implementation](https://github.com/HazyResearch/zoology)
and [paper](https://arxiv.org/abs/2312.04927) are useful later external benchmarks.
This kit does not import their code or claim to reproduce their results.

## Growth rule and what it means

For an FFN `GELU(X W_up + b) W_down`, a probe captures a bounded sample of token
activations and backward gradients on one microbatch every `check_every` optimizer
steps. For incoming neuron `j`, its per-token weight-gradient contribution is
`g_tj = (dL/dz_tj) * x_t`. The statistic is:

```text
disagreement_j = 1 - ||mean_t(g_tj)|| / sqrt(mean_t(||g_tj||^2) + epsilon)
block_score   = EMA(mean(disagreement_j over neurons above min_gradient))
```

This measures dispersion/cancellation, including magnitude variation. It is **not
entropy, information density, literal saturation, or proof that more dimensions
are needed**. Noise can score highly. Scores across layers need calibration.
There is no claim that this implements GradMax, Firefly, or INCRT.

When an eligible block stays above threshold for `patience` checks, the highest
scoring eligible block grows by `increment`, subject to global cooldown and caps.
Growth happens after `optimizer.step()` and gradient clearing, before the next
batch. No candidate retraining, validation-based acceptance, or restart is involved.
The score is computed from the just-completed backward pass and its EMA; there is
no need to wait for an epoch or a plateau. Only one block grows per event.

Defaults are **pilot values**, not validated settings: width 32; maximum 256;
increment 16; check every 50 updates; warmup 100; cooldown 100; two consecutive
checks; threshold 0.8; EMA decay 0.8; 64 sampled tokens. `probe_tokens` refers to
positions across the last accumulation microbatch, not 64 separate examples.

### Expansion and splitting

| Initializer | Behavior | Interpretation |
|---|---|---|
| `zero` (primary) | New incoming weights are random; new outgoing columns are zero | Mathematically preserves logits initially. New outgoing gradients appear immediately; new incoming gradients appear after the outgoing weights update. |
| `split` | Duplicate selected high-disagreement neurons, halve outgoing weights, add opposite small incoming perturbations | Exact preservation when noise is zero; small nonzero drift when perturbed; symmetry can then break. |
| `random` | Add random incoming and outgoing weights | Deliberately disruptive initialization ablation. |

BF16 kernel shape changes can produce numerical differences even for an
algebraically preserving transformation. Every growth event logs measured maximum
logit drift on a training example; this diagnostic does not gate growth.

Existing AdamW moments remain intact for zero/random additions. New slices get
zero moments and inherit the containing parameter's scalar step age. For splitting,
incoming first/second moments are divided by two/four, with outgoing moments copied.
This mapping is a heuristic; neither split moment mapping nor scalar age inheritance
guarantees identical training dynamics. An independent-age optimizer is a future ablation.

## The experiment campaign

Inspect a plan by omitting `--execute`. Jobs run **sequentially**, in fresh Python
processes, with campaign and per-run wall-time limits. No unbounded Cartesian sweep.
These limits are caps, not runtime estimates. Reports include deferred jobs.
Suite presets are defined in `growlab/suite.py`; they do not read `configs/*.json`.
For a tuned recipe, use `growlab.train --config ...` for each matched arm, or commit
an explicit change to the suite presets before confirmation. Editing a single-run
config does not silently change a suite.

### 1. Correctness and throughput calibration

Run the quick start tests. Then run the eight-step CUDA smoke. Inspect GPU memory,
growth events, finite losses, and checkpoints before spending hours on a campaign.
Default FP32 parameters + BF16 autocast + PyTorch SDPA avoid custom CUDA extensions.
No `torch.compile` initially: changing parameter shapes can cause recompilation.
The tiny model may be launch-bound rather than GPU-compute-bound.

### 2. Capacity pilot

```bash
python -m growlab.suite --tier pilot --tasks tinystories --seeds 17 29 43 --out runs/pilot --hours 4 --run-hours 0.25 --execute
```

The pilot tests fixed widths 32/64/128/256/512. Inspect the full learning curves.
If width 32 is still improving, extend its budget. If every width fails, debug the
task, optimizer, labels and tokenizer before claiming capacity saturation. Compare
learning rates `0.0003`, `0.0006`, `0.0012` using separate directories. Keep all
failed pilots. Lock the chosen recipe in a committed preregistration before core runs.

An example extra-training control (same data, longer run, no growth):

```bash
python -m growlab.train --config configs/tinystories.json --set policy=fixed --set steps=4800 --out runs/pilot-extra-small
```

The pilot is finite-budget evidence, not proof of an asymptotic capacity limit.

### 3. Main controlled comparison

```bash
python -m growlab.suite --tier core --tasks tinystories recall --seeds 17 29 43 --out runs/core --hours 12 --run-hours 0.5 --execute
```

Each task/seed includes small fixed, adaptive, scheduled, random scheduled,
large fixed, exact growth-event replay, random-location event replay, and the
adaptive run's final architecture trained from scratch. Dependent controls wait
for a completed adaptive run. No-growth adaptive runs are valid outcomes, with an
empty replay, not automatically failures.

- **Small fixed** asks if adding dimensions helped at all.
- **Large fixed** is an upper-cap reference; it has more compute from the start.
- **Scheduled/random scheduled** are simple competitors; they are not guaranteed
  to match the adaptive parameter-time budget. Use measured-time curves.
- **Exact replay** tests reproducibility and removes online monitoring overhead;
  it uses the adaptive run's event schedule, so it is an oracle/replay control.
- **Random-location replay** uses identical event times and amounts with random
  eligible locations, matching parameter counts at every step for zero additions.
- **Final static** tests whether the discovered allocation needed to be grown at all.

Use `initializer=zero` for the main location comparison. A split cannot add more
neurons than its chosen parent block contains; arbitrary split replays can lose
budget equivalence and must be checked/excluded.

To resume a campaign, repeat the identical command with `--resume`. Completed
matching runs are skipped; partial runs resume `last.pt`. Each invocation grants
another explicit wall-time budget. Never silently change recipes under an existing
output directory. If a run repeatedly exceeds the cap, increase `--run-hours`.

### 4. Negative controls and exploratory ablations

```bash
python -m growlab.suite --tier core --tasks noise copy reverse --seeds 17 --out runs/controls --hours 3 --run-hours 0.15 --execute
python -m growlab.suite --tier extended --tasks tinystories recall --seeds 17 --out runs/extended --hours 8 --run-hours 0.25 --execute
```

The extended suite explores thresholds 0.65/0.8/0.9, probe cadences 10/50/100,
increments 8/16/32, zero/split/random initialization, EMA removal, patience removal,
and a recall complexity shift (8 to 16 pairs halfway through training). It is a
one-factor-at-a-time screen, not a full factorial experiment. See
[the detailed matrix](docs/EXPERIMENTS.md) for hypotheses, additional examples,
decision criteria, follow-ups, and what each test can actually establish.

### 5. Confirmation and locked test evaluation

Use at least five independent seeds for the primary preregistered comparison:

```bash
python -m growlab.suite --tier core --tasks tinystories --seeds 17 29 43 71 101 --out runs/confirm --hours 12 --run-hours 0.5 --execute
```

Do not use test results to tune thresholds. Once the recipe is frozen, evaluate
completed primary arms and their matched controls with:

```bash
python -m growlab.evaluate --run runs/confirm/tinystories/s17/adaptive --split test
python -m growlab.evaluate --run runs/confirm/tinystories/s17/small --split test
python -m growlab.evaluate --run runs/confirm/tinystories/s17/random_replay --split test
python -m growlab.report --root runs/confirm
```

Repeat those evaluations for every confirmation seed/control. The coordinator
should automate that enumeration; it must not choose only favorable seeds.
The report won't mark H1/H3 supported from validation-only data or fewer than five
paired seeds. The primary minimum meaningful improvement is **0.02 nats/token**;
changing it after seeing results requires a new exploratory study declaration.

## Single-run examples

```bash
# Actual neuron splitting during an ongoing training loop
python -m growlab.train --config configs/tinystories.json --set initializer=split --out runs/split
# Conservative trigger; all omitted fields retain their recorded defaults
python -m growlab.train --config configs/tinystories.json --set threshold=0.9 --set patience=3 --out runs/conservative
# Test how often pressure is measured
python -m growlab.train --config configs/recall.json --set check_every=10 --out runs/fast-probes
# Save after 100 updates, then continue the identical run
python -m growlab.train --config configs/recall.json --out runs/recovery --stop-after 100
python -m growlab.train --config configs/recall.json --out runs/recovery --resume
```

For memory pressure, use `--set batch=16 --set accumulation=2` to retain 32
sequences per optimizer update. Change all comparison arms consistently. The probe
uses only the last microbatch, so accumulation also changes its sampling; record it.
Do not silently lower context length or switch precision midway through a comparison.

## Results and telemetry

Each run writes:

| File | Contents |
|---|---|
| `config.json`, `environment.json` | Resolved config, code revision/dirty status, package versions, GPU/runtime |
| `data_manifest.json` | Copy of pinned TinyStories data identity |
| `metrics.jsonl` | Loss, accuracy, token counts, widths, parameters, gradient norm, time, throughput, peak allocated VRAM |
| `decisions.jsonl` | Per-block pressure scores, streaks, selected block |
| `events.jsonl` | Accepted growth: step, block, sizes, initializer, measured logit drift |
| `last.pt` | Atomic full training state, shapes, optimizer, controller, data RNG and torch RNG |
| `summary.json` | Final or partial run status and validation result |
| `test.json` | Explicit frozen-checkpoint test result, only after finalization |
| `failure.json` | Error category and recovery guidance if a training exception occurs |

Each campaign writes `campaign.json`, `results.csv`, `hypotheses.json`, `REPORT.md`
and plots by task. H1/H3 are automatically assessed conservatively; H0/H2/H4–H8
require the coordinator to interpret the supplied evidence and comparisons. Use
[FINAL_REPORT_TEMPLATE.md](docs/FINAL_REPORT_TEMPLATE.md) for the final narrative.

`parameter_tokens` sums active trainable parameters times processed tokens at each
training step. It is an explicitly labeled **proxy**, not FLOPs. Wall time includes
probe/growth/evaluation overhead. Record external `nvidia-smi` telemetry for power,
GPU utilization, temperature and system memory. A growth step's logit diagnostic
cost is included. Step-only ETA excludes future evaluations and possible growth.

## Resource and recovery rules

- One training job at a time on the 5090. Keep the coordinator on the 3090.
- Initial defaults: 32 sequences/microbatch, 256-token TinyStories context, 4 layers,
  128 residual dimensions, 4 heads, FFN width 32, maximum 256 per block.
- Cap at 5 million parameters and 28 GiB **allocated** VRAM; driver-reserved memory
  is additional. These are guardrails, not guaranteed-fit predictions.
- No automatic job killing, driver updates, whole-disk cleanup, or multi-GPU work.
- OOM/non-finite failures stop with a diagnostic. Resume only a complete `last.pt`.
- Checks happen between steps. A single oversized allocation can OOM before the
  soft VRAM check; lower batch in a new run and rerun the matched controls.
- Interruptions are not hypothesis failures. Budget-exhausted runs are incomplete.
- Native checkpoints use PyTorch serialization; load only trusted local artifacts.
- Do not commit raw corpora, model binaries, access tokens, or multi-GB run folders.
  Commit configs, small reports, selected plots, tests, and source changes.

## Software checks

```bash
python -m pytest -q
python -m growlab.doctor --device cuda
python -m growlab.suite --tier smoke --tasks recall --device cuda --out runs/cuda-smoke --hours 0.1 --execute
```

Tests cover causal masking, preservation at growth, real parameter registration,
new-neuron gradients, Adam moments, splitting symmetry, controller rules/caps,
data labels, deterministic streams, tokenizer/split preparation, checkpoint resume,
replay cost matching, and reports that do not turn missing data into success.
The CUDA-specific test exercises BF16 backward across multiple growth events.

## Background

- [GradMax](https://arxiv.org/abs/2201.05125): gradient-informed neuron addition.
- [Splitting Steepest Descent](https://arxiv.org/abs/1910.02366): neuron splitting.
- [Firefly Neural Architecture Descent](https://arxiv.org/abs/2102.08574): growing networks.
- [Staged transformer training](https://github.com/allenai/staged-training): transformer
  growth with carried-forward training state; different growth scheduling.
- [INCRT](https://arxiv.org/abs/2604.10703): a research preprint on online transformer
  growth; not the implementation or a validated dependency of this project.

The contribution being tested here is a specific local trigger and execution
recipe. Success on these benchmarks would support that bounded claim, not prove
that arbitrary models should grow forever or that all learning is structural growth.

