# Autonomous execution instructions

## Current priority: inherited-edge individual-neuron splitting

Ryan's current request supersedes the original zero-add primary experiment.
Use branch `feature/neuron-lineage-splitting`, based on `campaign/tinystories-growth`.
Read `docs/NEURON_SPLITTING.md`, `docs/NEURON_VALIDATION.md` and
`examples/NEURON_COORDINATOR_PROMPT.md` before execution. Use
`configs/neuron_tinystories.json`, `growlab.neuron_suite`, `growlab.neuron_finalize`
and `growlab.neuron_report`. Current hypotheses are **N0–N6**, not the original H set.

The treatment must split individual identified FFN neurons, inherit only their
existing incoming/outgoing edges, retire parent IDs, retain ancestry and pending
specialization across checkpoints, and leave unrelated neurons unchanged at birth.
Default one split per ten optimizer steps when the per-neuron rule qualifies;
`splits_per_check` permits a few. Do not replace this with whole-layer expansion,
new dense edges, post-training architecture search, or validation acceptance tests.
Dense GEMM execution of sparse edge parameters is intentional for this prototype;
do not claim sparse CUDA acceleration or that descendants acquire new neighbors.

The primary initializer is an exactly inherited split, followed by separately logged
symmetry breaking after the first child update. Zero-noise twins, matched random
births, exact replay, scheduled splitting, fixed small, and final-edge-graph static
controls are required. Keep legacy tests and results, but do not reinterpret them
as evidence for this treatment. Save new results in `runs/neuron-*` and use a new
`PREREGISTRATION_NEURONS.md`. Reuse the prior TinyStories tokenizer and manifest.
Disclose previous test-set inspection; new seeds do not make that holdout untouched.

Run `growlab.doctor --architecture lineage` and the CUDA lineage test on the 5090.
The CPU development results are not GPU verification. Continue the resource and
recovery rules below: at most 12 GPU wall-hours in total, sequential jobs, no
automatic killing of workloads, no repeated approval prompts for authorized runs.
Produce a measured N0–N6 final report even if the hypothesis fails or remains
inconclusive. Follow the v2 document wherever legacy instructions below conflict.

## Goal

Test whether local online FFN growth helps a small transformer learn more effectively.
Deliver measured results for the hypotheses in README.md and docs/EXPERIMENTS.md.
You are the executing/coordinating LLM. Your inference may run on an RTX 3090;
the training subprocesses must run on the **local RTX 5090 training host**.
Read this file, README.md, docs/EXPERIMENTS.md, and the report template first.

This repository already has a working experimental harness. Extend or fix it only
when required, preserve the initial controls, and record all experimental changes.
Do not claim it is a reproduction of INCRT/GradMax/Firefly.

## Authorized scope and execution order

1. Inspect git status and preserve uncommitted user work. Record the commit and any
   dirty diff before the campaign. Create a research branch for substantive changes.
2. Inspect `nvidia-smi -L` and running workloads; select the 5090 UUID using
   `CUDA_VISIBLE_DEVICES`. Do not use the 3090 for training and do not kill workloads.
3. Create `.venv`, install the README's CUDA PyTorch and project extras. Run the
   doctor, all unit tests and CUDA smoke. Save doctor output and driver information.
4. Prepare TinyStories once, retaining its exact revision/manifest. No validation
   or test stories may train the tokenizer or trigger growth.
5. Run the bounded pilot; inspect finite losses, correct targets, loss curves and
   evidence of a useful width-dependent quality gap. Try the fixed-small extra-time
   and learning-rate controls. If none learn, debug instead of widening blindly.
6. Commit a preregistration: exact recipe, threshold, patience, cadence, seed list,
   training budget, comparison arms, practical effect, test procedure and stop rules.
7. Run core comparisons and negative controls sequentially. Use `--resume` for
   interrupted jobs. Inspect reports and logs after each stage.
8. Spend only the remaining budget on the one-factor extended screen. Mark it
   exploratory; never silently retune the primary comparison using test results.
9. Confirm the primary comparison with five independent seeds when the budget
   permits. If it does not, return an inconclusive result with exact missing work.
10. Freeze the recipe, evaluate every completed primary seed/control on held-out
    test data, generate reports, and write the final narrative. Include negative results.

Do not ask for repeated permission for installation into the project venv, downloads,
read-only checks, tests, local training or ordinary fixes within this scope. A missing
5090, unavailable datasets, or insufficient disk must be reported concretely. Do not
invent access, substitute another machine silently, or claim unexecuted jobs passed.

## Resource budget

- Initial entire investigation: **12 GPU wall-hours total** unless Ryan supplies
  another budget. This includes pilots, experiments and evaluation; the example
  README commands show alternative allocations, not cumulative automatic authorization.
- Suggested split: 0.5h setup/smoke, 2h pilot, 6h core/confirmation, 1h negative
  controls, 1.5h optional ablations, 1h final checks/report. Adjust from measured speed.
- Track remaining total time across suite invocations; each invocation's `--hours`
  cap is not permission to restart a fresh 12-hour allowance.
- Start with 0.5h maximum per run, one job at a time, 28 GiB allocated VRAM cap,
  5M-parameter cap, and 50k TinyStories training stories.
- Reserve about 10 GB free disk before preparation; check actual use. Avoid downloading
  a full general-web corpus. Stop/report disk pressure rather than deleting user data.
- No DDP, DeepSpeed, flash-attn source builds, `torch.compile`, or distributed tuning
  until the plain eager SDPA implementation and comparisons are correct.
- BF16 autocast, FP32 parameters/Adam, no loss scaler needed for the BF16 path.
- Tune batch only from measured memory and throughput; preserve effective batch and
  the exact probe sampling convention in matched controls. Do not pretend CPU smoke
  timings predict 5090 runtime. Record thermal/power limitations and competing jobs.

## Scientific invariants

- Growth occurs inside the ongoing training loop between optimizer steps. Do not
  replace this with post-training search, train-from-scratch candidates, or validation
  accepting/rejecting architecture edits.
- The residual width remains fixed; actual individual FFN tensors grow. A masked
  preallocated maximum model would be a different implementation and must be labeled.
- Preserve existing weights and Adam state. For parameter replacement, verify no
  stale parameter remains in the optimizer and every new parameter is registered.
- Checkpoint topology, optimizer, controller streaks/EMA/cooldown, data-generator
  state, CPU/CUDA RNG, token counters, and resource counters together.
- The current disagreement score is an unvalidated dispersion heuristic. It can
  respond to label noise and does not establish information density or true saturation.
- Current primary mechanism is inherited-edge neuron splitting, with separate delayed
  specialization. Zero-output addition remains the legacy v1 mechanism only.
  Do not claim exact preservation for perturbed splits or BF16 rounding.
- Report zero growth, growth to the cap, divergence, slowdowns and negative results.
- Primary comparison: 0.02 nats/token minimum practical loss reduction, paired by
  seed, at least five seeds for confirmation; 95% paired bootstrap intervals.
- Never compare unmatched token budgets as if compute were matched. Parameter-tokens
  are a proxy; wall time and time-to-preregistered-quality are separate outcomes.
- H3 requires matched event times/amounts and parameter-token counts. Exclude a
  truncated split replay from that claim and explain why.
- Do not count checkpoints/minibatches as independent seeds. Do not pick the best
  seed or exclude failed seeds because they hurt the result. Report failure rates.
- Three-seed pilots and the ablation screen are exploratory. If selection used these
  seeds, confirmation should preferably use fresh seeds (e.g. 109, 127, 149, 163, 181).
- The test split stays unopened until recipe freeze. Source hashes and data files
  must remain identical within a comparison. Do not tune against generated test RNGs.

## What to test

Run `python -m pytest -q` after implementation changes. Expand tests only for real
new failure modes, not to inflate a test count. CUDA doctor plus CUDA pytest are
required before the main GPU campaign. Maintain coverage for:

- zero-add and zero-noise split output preservation;
- nonzero gradients on newly added dimensions over subsequent steps;
- Adam moment migration, step handling, and unaffected blocks;
- topology after serialization and deterministic CPU resume;
- controller thresholds, patience, cooldown, caps and no-gradient cases;
- causal masks, answer masks, synthetic labels, and split isolation;
- replay identity and cost accounting;
- genuine interrupted/failed statuses and conservative report verdicts.

GPU bitwise determinism is not guaranteed. Investigate differences larger than
expected numerical tolerances; do not hide nondeterminism by removing checks.
If changing kernels/precision, rerun the hardware smoke and matched baselines.

## Logging and recovery

Save a campaign ledger with every command, start/end time, run ID, config identity,
exit code and reason for any skipped job. Preserve JSONL and source configs.
Use `nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv -l 5`
in a separately managed monitor process if supported; stop only that process afterward.

`--stop-after` is a clean interruption tool. For an external kill, resume the last
atomic checkpoint; post-checkpoint log rows are truncated by the runner. Do not
load an untrusted checkpoint. On OOM, use a new run/config with a smaller microbatch,
rerun equivalent controls, and explain that it is a changed experimental condition.
Never rewrite old measurements to make a new configuration look comparable.

## Deliverables

Produce `reports/<campaign>/FINAL_REPORT.md` using the template, plus small CSV/JSON
tables and relevant plots. Keep large runs under ignored `runs/` and datasets under
ignored `data/`. If committing results, stage explicit small paths only.

The final answer to Ryan must include:

1. Hypothesis-by-hypothesis verdict: supported, not supported, inconclusive,
   untested, or blocked, with numbers and evidence paths.
2. Which exact growth rule/config ran, datasets/revisions, seeds, token/time budgets,
   initial/final architecture, total growth events and peak VRAM.
3. Quality and efficiency comparisons against small, scheduled/random, replay and
   final-static controls; distinguish token-matched from time/compute-matched evidence.
4. Software tests passed/skipped, CUDA verification, failures/recovery, data limitations.
5. Actual total wall/GPU time, unfinished runs, and one next experiment justified
   by the observations. No invented result or claimed GPU execution without logs.

Automatic REPORT.md covers only part of the interpretation. Read the actual curves,
events and campaign statuses, and finish the narrative. If the growth mechanism
doesn't help, that is a valid and useful outcome.

