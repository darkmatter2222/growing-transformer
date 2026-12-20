# Individual inherited-edge neuron splitting on TinyStories: final report

> Measured evidence only. Verdicts follow `PREREGISTRATION_NEURONS.md` (commit `1d520f1`),
> frozen before any core comparison ran. Prior dense block-expansion results
> (`runs/core`, `reports/tinystories-growth/`) are preserved and are **not** evidence
> for this mechanism.

## Outcome

Individual FFN neurons were split online during training on TinyStories (5 paired seeds,
2400 steps, 19.66M tokens/run, RTX 5090). The mechanism is implemented correctly:
inherit-only topology, exact FP32 birth, parent retirement, ancestry, delayed
specialization, and checkpoint persistence all verified by tests and run diagnostics (N0).
The primary hypothesis (N1: adaptive splitting beats the fixed width-32 baseline by
≥ 0.02 nats/token on held-out test) is **NOT SUPPORTED**: the measured effect is
+0.0054 nats/token [95% CI +0.0036, +0.0071] — consistently positive but ~4× below the
preregistered practical-effect threshold. The two mechanistic controls are null:
score-based neuron selection is no better than random selection at matched birth times
(N2: −0.0006 [−0.0038, +0.0015]), and delayed symmetry breaking shows no measurable
benefit (N3: −0.0004 [−0.0046, +0.0028]). A post-hoc fixed-width control trained on the
final graph from scratch is *better* on test and faster in wall time (N4, descriptive —
not parameter-token matched). The noise negative control shows the pressure trigger fires
31 times on pure noise with no learnable signal, confirming the trigger is a non-specific
dispersion heuristic rather than a detector of useful neurons (N5). An exploratory screen
(N6) finds the only large effect is **edge density**, not neuron count: a 4× denser
connectivity variant improves validation by −0.123 nats (~25× the N1 effect), while more
splits and symmetry-breaking magnitude do nothing. Central finding: at this scale, online
inherited-edge **neuron-count** splitting adds capacity and complexity without a
practically meaningful quality gain, does not beat simply training the final architecture
directly, and the promising axis it surfaces (connectivity density) is not what the
current mechanism grows online.

## Reproduction

| Item | Measured value |
|---|---|
| Commit / dirty diff | `f8685a0` (base) → `1d520f1` (preregistration) → `18b1335` (analysis); runs recorded git_commit `1d520f1…`; tree clean at freeze; `analysis/plot_lineage.py` added after |
| Training GPU / driver / CUDA / torch | RTX 5090 (UUID `GPU-96e3943d-aded-e090-96f6-a84656f33ddd`), driver 610.88, CUDA runtime 12.8, torch 2.11.0+cu128, capability 12.0 (sm_120) |
| Dataset revision / tokenizer hash / split hashes | `data/tinystories` unchanged: manifest revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, tokenizer sha256 `993b44c4…66c89080`, vocab 2048; train 50,000 stories / 12,405,872 tok; val 2,000 / 455,280 tok; test 2,000 / 457,067 tok |
| Seed list / excluded or failed runs | Core: 211, 223, 227, 229, 233 (5 fresh paired seeds). Pilot/noise/screen: 17 (exploratory). **0 failed runs** (35/35 core + 7/7 noise completed) |
| Config and preregistration paths | `configs/neuron_tinystories.json` (shipped default, unchanged); `PREREGISTRATION_NEURONS.md` @ `1d520f1` |
| Training tokens / target tokens / elapsed time | 19,660,800 processed = target per run (2400 × 32 × 256); core 1518.8 s GPU for 35 runs; finalize ≈60 s; noise 60.3 s |
| Precision / microbatch / accumulation / sequence length | bf16 autocast, FP32 params/Adam; batch 32, accumulation 1, seq_len 256 |
| Initial and final per-block widths / growth count | Start [32,32,32,32]; adaptive final widths seed-dependent (e.g. s211 [111,109,76,63], s227 [93,118,81,67]); **231 splits/seed**, 359 live neurons, 22,976 live edges; no cap blocks (max width 118 < 128) |
| Peak allocated and externally observed VRAM | Run's own peak allocation 0.343 GiB; externally observed 27,544 MiB total — shared host with ~40 competing processes (~26–27 GiB theirs); disclosed below |
| Total campaign wall time / budget remaining | ≈1.87 GPU-hours of the 12-hour budget used (≈10.1 h unused); see Budget |

**Test-reuse disclosure.** The previous dense campaign already inspected this test split;
the new seeds do not create a never-seen holdout. The test split was opened exactly once
(`growlab.neuron_finalize`, after recipe freeze) for all 35 completed runs. All conclusions
are follow-up evidence on a reused benchmark; independent confirmation requires a
separately frozen holdout.

**Shared-host condition.** `nvidia-smi` telemetry during the campaign (355 rows) shows
peak observed VRAM 27,544 MiB, max utilization 36%, max power draw 140.6 W, max temperature
38 °C. The runs' own allocation is 0.343 GiB; the remaining ~27 GiB belongs to ~40
competing workloads on the same host. No workload was killed; all runs completed
sequentially. Wall-clock timings on this host include that contention.

## Hypotheses

| ID | Verdict | Effect / interval / seeds | Evidence | Limitation |
|---|---|---|---|---|
| N0 correctness (inherit-only split, exact birth, parent retirement, ancestry, delayed specialization, checkpoint persistence) | **SUPPORTED** | not a p-value | `pytest -q` 37 passed / 0 skipped; `pytest -m cuda` 2 passed (executed); GPU smoke replay identity diff 0.0; `symmetric_replay` sibling distance exactly 0.0 on all 5 seeds + noise; replay birth-step/param-token match 5/5; pending final birth logged | BF16 forward at birth shows logit drift 0.048–0.075 mean (max 0.41): parameter-level exactness holds, but exactness is not preserved under BF16 rounding — diagnostic only |
| N1 adaptive − small (primary) | **NOT SUPPORTED at the preregistered practical-effect threshold** | +0.0054 nats [CI +0.0036, +0.0071], n=5 test, paired | `runs/neuron-core/NEURON_REPORT.md`; `runs/neuron-core-analysis/neuron_campaign_analysis.json` (independent reimplementation agrees to full precision) | CI excludes zero (small consistent gain) but is ~4× below the 0.02 gate; reused test split |
| N2 adaptive − random_replay (selection vs random at matched births) | **NOT SUPPORTED (null)** | −0.0006 [−0.0038, +0.0015], n=5 | Birth steps/counts matched 5/5; parent overlap 0.00–0.01; selected parent always rank-1 (percentile 1.000) yet outcome identical to random | Null at this scale; a larger effect could exist below resolution |
| N3 adaptive − symmetric_replay (symmetry breaking) | **NOT SUPPORTED (null)** | −0.0004 [−0.0046, +0.0028], n=5 | Twins verified: sibling distance exactly 0, specialization entries 0; matched births 5/5 | Same resolution caveat |
| N4 adaptive vs final_static (equal final graph) | **NOT SUPPORTED for adaptive (descriptive)** | final_static better on test on 5/5 seeds (mean ≈ −0.06 nats) and ~10–20% faster | `runs/neuron-core-analysis/NEURON_ANALYSIS.md` N4 table | Not parameter-token matched (11.51e12 vs 11.35e12): not a compute-matched comparison; descriptive only |
| N5 noise specificity (negative control) | **Trigger fires on noise — evidence against specificity** | 31 splits on pure noise; selection rate 0.775; selected score 0.92 (all above threshold, rank-1); val stays at chance floor 5.531 nats, acc 0.004 | `runs/neuron-noise/`; `runs/neuron-noise-analysis/` | Single seed (17), exploratory; shows trigger is non-specific, not that splits are harmful per se |
| N6 exploratory screen (threshold/cadence/noise/two-splits/dense-support) | Exploratory — split count/cadence/symmetry null; **edge density the only large effect** | seed 17, validation only: dense_support −0.123 nats vs base; all other variants within ±0.008 | `runs/neuron-screen/` | One seed; validation only; no fixed-density control; never folded into primary |

## Comparisons

### Token-matched (all core arms, 19,660,800 tokens/run)

Per-seed held-out **test** loss (opened once, after freeze; positive effect = adaptive better):

| Arm | s211 | s223 | s227 | s229 | s233 |
|---|---:|---:|---:|---:|---:|
| small | 2.9021 | 2.9287 | 2.9158 | 2.8704 | 2.9427 |
| adaptive | 2.9000 | 2.9230 | 2.9107 | 2.8622 | 2.9367 |
| scheduled | 2.8935 | 2.9254 | 2.9086 | 2.8640 | 2.9351 |
| replay | 2.8953 | 2.9236 | 2.9112 | 2.8646 | 2.9378 |
| random_replay | 2.8931 | 2.9225 | 2.9116 | 2.8636 | 2.9386 |
| symmetric_replay | 2.8916 | 2.9246 | 2.9130 | 2.8607 | 2.9406 |
| final_static | 2.8730 | 2.8392 | 2.8175 | 2.8451 | 2.8449 |

Paired contrasts (baseline − adaptive; 95% paired bootstrap, 10,000 resamples, RNG seed
20261220; gate 0.02 nats/token; 5-seed requirement met):

| Contrast | n | Mean | 95% CI | Verdict |
|---|---:|---:|---|---|
| N1 small | 5 | **+0.0054** | [+0.0036, +0.0071] | NOT SUPPORTED at threshold |
| N2 random_replay | 5 | −0.0006 | [−0.0038, +0.0015] | NOT SUPPORTED (null) |
| N3 symmetric_replay | 5 | −0.0004 | [−0.0046, +0.0028] | NOT SUPPORTED (null) |
| replay (exactness sanity) | 5 | +0.0000 | [−0.0025, +0.0017] | identity holds |
| scheduled | 5 | −0.0012 | [−0.0040, +0.0014] | NOT SUPPORTED (null) |

The automatic report (`growlab.report`) and the independent analysis
(`analysis/neuron_campaign.py`, commit `18b1335`) agree to full precision on every
contrast — verdicts are cross-validated.

Time-to-target: no preregistered quality target was set for this campaign, so no
time-to-target comparison is reported; wall time is reported separately below rather
than cherry-picked after the fact.

### Parameter-token-matched

Matched birth counts imply matched trainable parameter-tokens within the replay family
(11.353e12 for adaptive/replay/random_replay/symmetric_replay; verified 5/5 by the
analysis script). This is a proxy, **not measured FLOPs**: sparse edge parameters are
executed as assembled dense matrices, and monitoring/split overhead is not captured.

### Time / wall-clock (not compute-matched; shared host)

| Seed | adaptive test | final_static test | adaptive s | final_static s | param-tokens ad / fs |
|---|---:|---:|---:|---:|---|
| 211 | 2.9000 | 2.8730 | 36.9 | 35.6 | 11.35e12 / 11.51e12 |
| 223 | 2.9230 | 2.8392 | 42.7 | 40.5 | 11.35e12 / 11.51e12 |
| 227 | 2.9107 | 2.8175 | 42.6 | 38.1 | 11.35e12 / 11.51e12 |
| 229 | 2.8622 | 2.8451 | 42.3 | 37.5 | 11.35e12 / 11.51e12 |
| 233 | 2.9367 | 2.8449 | 40.8 | 31.3 | 11.35e12 / 11.51e12 |

`final_static` (fixed at adaptive's final topology, fresh weights, trained from step 0)
is better on test on 5/5 seeds and faster on 5/5 seeds, while carrying more
parameter-tokens. Because the budgets are not matched, this is **descriptive only**: at
this scale the online procedure neither saved time nor achieved better quality than
training the final architecture directly.

### N5 noise negative control (seed 17, vocab 256, seq_len 128, 400 steps)

All 7 arms completed (60.3 s). The task is iid uniform random tokens over 252 values
(vocab 256, ids 4–255): chance floor ln(252) = 5.529 nats. Validation loss stays at the
floor (5.5311 nats, accuracy 0.004 ≈ 1/252) for every arm, and all arms agree to ~1e-6
(adaptive −1.4e-06 vs small; adaptive vs random_replay +1.0e-06;
adaptive vs symmetric_replay +4.8e-07). Despite this, the **adaptive trigger fired 31
splits** (selection rate 0.775 over 40 checks; selected scores 0.85–0.94, all above the
0.8 threshold, always rank-1). Replay family matched birth steps/counts exactly;
symmetric_replay sibling distance exactly 0. A pending final birth at step 400 was left
unspecialized, as in the core runs.

Interpretation (per preregistration §6): noise-driven splits are evidence **against
trigger specificity**. The dispersion score responds to training dynamics even when the
data carries no signal, so on TinyStories its rank-1 selection cannot be interpreted as
finding "useful" neurons. This is consistent with N2's null: selection quality did not
change the outcome.

### N6 exploratory screen (seed 17, validation only) — completed

9/9 runs completed (376 s), 0 failures. Validation loss vs the seed-17 adaptive baseline
(2.9251); **exploratory, single seed, never folded into the primary comparison**:

| Variant | Splits | Final widths | Val loss | Δ vs base |
|---|---:|---|---:|---:|
| adaptive (base) | 231 | [109,118,79,53] | 2.9251 | — |
| threshold 0.65 | 231 | [98,128,78,55] | 2.9247 | −0.0004 |
| threshold 0.9 | 28 | [40,48,35,33] | 2.9296 | +0.0045 |
| cadence 5 | 384 | [128,128,128,128] (cap) | 2.9253 | +0.0002 |
| cadence 50 | 38 | [44,41,39,42] | 2.9328 | +0.0077 |
| noise 0.0 | 231 | [101,128,74,56] | 2.9263 | +0.0012 |
| noise 0.01 | 231 | [107,127,73,52] | 2.9241 | −0.0011 |
| two_splits | 384 | [128,128,128,128] (cap) | 2.9235 | −0.0016 |
| **dense_support** (fan 128) | 231 | [86,112,92,69] | **2.8018** | **−0.1233** |

Findings:

1. **Split count is not the lever.** Checking more often (cadence 5) or splitting twice
   per check (two_splits) both saturate the width cap (all blocks reach 128 — the first
   cap saturation observed in this campaign) yet give no meaningful gain (≤0.002 nats).
   Fewer splits (threshold 0.9 → 28, cadence 50 → 38) are slightly worse. This is
   consistent with N1/N2: adding neurons does not buy quality here.
2. **Symmetry-breaking magnitude is irrelevant.** noise 0.0 / 0.002 / 0.01 all land within
   ±0.0012 of baseline — corroborates the N3 null.
3. **Edge density is the only large effect.** `dense_support` (fan_in/fan_out 128 instead
   of 32 → 4× inherited edges, 91,904 vs 22,976 live edges, +12% parameters) improves
   validation by **−0.123 nats**, ~25× the N1 effect. Caveats: single seed, validation
   only, and the screen has **no fixed-fan-128 control**, so density cannot be cleanly
   separated from the extra parameters/parameter-tokens (12.25e12 vs 11.35e12). It also
   densifies connectivity statically rather than growing edges online. Treat as a lead to
   confirm, not a result.

## Figures

Generated by `analysis/plot_lineage.py` into `reports/neuron-lineage/figures/`:

1. `fig1_val_vs_tokens.png` — held-out validation loss vs processed tokens (thin = per seed, thick = arm mean).
2. `fig2_val_vs_time.png` — validation loss vs elapsed wall time (includes split/specialization overhead).
3. `fig3_growth_vs_steps.png` — parameter count with split markers; per-block widths with cap line (seed 211).
4. `fig4a_pressure_core.png` — per-neuron max dispersion scores, threshold line, split decisions (seed 211): trigger fires on nearly every check after warmup.
5. `fig4b_pressure_noise.png` — same on the noise task: scores still cross the threshold although nothing is learnable.
6. `fig5_birth_effects.png` — delayed-specialization delta norms and BF16 birth logit drift.

## Reliability and failures

- **Software verification:** lineage doctor passed on the 5090 (capability 12.0, sm_120,
  BF16, growth kernels); `pytest -q` 37 passed / 0 skipped; `pytest -v -m cuda` 2 passed
  (executed, not skipped); GPU smoke (`runs/neuron-smoke`): exact replay diff 0.0,
  N4 topology-equality check passed, pending final birth logged.
- **Run failures:** none. 35/35 core runs and 7/7 noise runs completed; no OOM, no
  non-finite losses, no resumes needed. Failure rate 0%.
- **Growth facts (all 5 seeds identical pattern):** 231 splits, first at step 100, last at
  step 2400; the final birth is left **pending/unused** (specialization would occur one
  step after the last update, which never happens); 230/231 children specialized; no cap
  blocks (max final width 118 < 128); final widths uneven across blocks (e.g.
  [111,109,76,63]).
- **BF16 caveat:** exact splitting holds at the FP32 parameter level, but the BF16
  forward pass at birth introduces logit drift (mean 0.048–0.075, max 0.41 across seeds).
  This is disclosed, not hidden; it does not affect verdicts, which are outcome-based.
- **Data limitations:** reused test split (disclosed above); TinyStories is a small
  synthetic-story benchmark; results may not generalize.
- **No post-hoc retuning:** recipe, seeds, thresholds and gates frozen at `1d520f1`;
  the pilot (section 3 of the preregistration) informed only the width choice, which kept
  the shipped width-32 start. The N6 screen is exploratory and ran after freeze.
- **Budget:** 12 GPU-wall-hour cap for the whole investigation (preregistration §7).
  Used: 1.28 h prior dense campaign (counted in the same ledger) + ≈0.03 h lineage
  setup/smoke/pilot + 0.422 h core + 0.017 h finalize + 0.017 h noise + screen ≈0.1 h
  ⇒ ≈1.87 h total, ≈10.1 h unused. Sequential jobs only; no workload killed; no silent
  3090 training (coordinator runs on the 3090; all training on the 5090 via
  `CUDA_VISIBLE_DEVICES`).

## Interpretation and next experiment

**What the data supports.** The splitting machinery works as specified (N0). Capacity was
added (128 → ~359 neurons) and the model learned, but the quality gain over the fixed
width-32 baseline is real yet tiny (+0.0054 nats, CI excludes zero, far below the 0.02
practical gate). The mechanistic controls all come back null or negative:

1. **Did extra parameters help?** Marginally yes vs `small` (statistically consistent,
   practically negligible at this scale), and no better than the post-hoc fixed
   architecture (N4 descriptive).
2. **Did the local trigger help?** No evidence it selected useful neurons: its rank-1
   choices performed identically to random choices at matched births (N2), and it fires
   on pure noise (N5). The dispersion score is an unvalidated heuristic, as documented.
3. **Did the procedure save actual time?** No — `final_static` was both better and faster
   on 5/5 seeds (descriptive; not compute-matched).
4. **What did help (exploratory)?** Edge density, not neuron count: the N6 `dense_support`
   variant (4× inherited edges) improved validation by −0.123 nats, ~25× the N1 effect,
   while more splits/cadence (cap-saturating) and symmetry-breaking magnitude did nothing.

**Narrow conclusion.** At 0.6M parameters and 19.7M tokens on TinyStories, online
inherited-edge **neuron** splitting is correctly implemented but does not produce a
practically meaningful improvement, and its location-selection and symmetry-breaking
components show no measurable effect. The one exploratory signal points at a different
axis — connectivity **density** — which the current mechanism does not grow online. This
is a valid negative result for neuron-count growth: the bottleneck at this scale is not
FFN width placement.

**Next experiment (one, discriminating).** Confirm the edge-density lead before any
further neuron-splitting work: re-run `dense_support` (fan_in/fan_out = dim) against the
base recipe **and a fixed-fan-128 no-splitting control** across independent seeds on a
**freshly frozen holdout**. The fixed-density control is the missing piece that separates
"denser connectivity helps" from "more parameters help," and testing whether *online*
density growth reproduces the static gain decides whether the growth mechanism itself is
worth keeping. If the density effect does not survive multi-seed confirmation, the
neuron-splitting mechanism should be abandoned at this scale rather than tuned further.
(The width-8 capacity-binding test remains a reasonable alternative, but the density
signal is stronger and more specific to this campaign's data.)