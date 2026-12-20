# Preregistration — individual inherited-edge neuron splitting on TinyStories (RTX 5090)

Committed before any core comparison run of the lineage campaign. Recipe frozen at this
commit; no arm, threshold, seed list or budget is retuned afterwards using validation or
test results. This preregistration supersedes nothing: the earlier dense block-expansion
preregistration (`PREREGISTRATION.md`) and its results are preserved and are **not**
evidence for this mechanism.

## 1. Code and data provenance

- Commit `f8685a0` (branch `feature/neuron-lineage-splitting`, clean tree at freeze).
- Reuse of `data/tinystories` **unchanged**: manifest revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`,
  vocab 2048 (tokenizer sha256 `993b44c4…66c89080`), 50,000 train stories / 12,405,872 tokens,
  2,000 validation / 455,280 tokens, 2,000 test / 457,067 tokens. No re-preparation.
- **Test-reuse disclosure:** the previous dense campaign already inspected this test split.
  New seeds do not create a never-seen holdout. All conclusions here are follow-up evidence
  on a reused benchmark; independent confirmation requires a separately frozen holdout later.
- Test split is opened exactly once, after recipe freeze, via `growlab.neuron_finalize`.

## 2. Frozen recipe (identical for every TinyStories arm)

Source: `configs/neuron_tinystories.json` (shipped default, unchanged).

| Field | Value | Field | Value |
|---|---|---|---|
| architecture | lineage (sparse inherited-edge FFN) | layers | 4 |
| dim | 128 | heads | 4 |
| seed width | 32 neurons/block | fan_in / fan_out | 32 / 32 |
| max_width | 128 neurons/block | seq_len | 256 |
| batch | 32, accumulation 1 | steps | 2400 |
| lr | 0.0006, warmup 50 | weight_decay | 0.01, clip 1.0 |
| precision | bf16 autocast, FP32 params/Adam | policy (treatment) | adaptive |
| check_every | 10 | grow_after | 100 |
| cooldown | 100 steps (per neuron) | patience | 2 checks |
| threshold | 0.8 | ema | 0.8 |
| probe_tokens | 64 | min_gradient | 1e-12 |
| initializer | inherited split (exact, out halved) | specialization_noise | 0.002 (delayed, first update after birth) |
| splits_per_check | 1 | eval_every | 100 (16 batches, validation) |
| checkpoint_every | 200 | max_parameters | 5,000,000 |
| max_vram_gb | 28.0 | device | cuda, RTX 5090 (UUID GPU-96e3943d-aded-e090-96f6-a84656f33ddd), one job at a time |

Width decision: the shipped width-32 start is kept. The bounded pilot (section 3) showed
no materially different width ordering that would justify switching; the documented optional
width-8 start is **not** selected.

## 3. Bounded pilot evidence (seed 17, 600 steps, validation only)

Fixed widths 8/16/32/64/128 all learn with finite, decreasing losses:
val loss 3.858 / 3.852 / 3.835 / 3.754 / 3.787. Gaps are small and non-monotonic
(w64 < w128); curves were still improving steeply at 600 steps, so no saturation or
capacity-bottleneck claim is made. Throughput ≈ 10.2 ms/step (~800k tokens/s), peak
VRAM 0.34 GiB. A 300-step adaptive trigger check (scratch dir, not a campaign arm)
showed the per-neuron rule fires on essentially every check after warmup (21 events by
step 300, first at step 100), BF16 birth logit drift 0.03–0.06 (diagnostic only), and
delayed specialization applied one step after each birth except a final-step birth.

## 4. Seeds

- Core/confirmation seeds: **211, 223, 227, 229, 233** (five fresh paired seeds).
- Pilot and noise negative control use seed 17 only (exploratory context).
- No seed is dropped for failing to help; failed/diverged seeds count in the failure rate.

## 5. Comparison arms (growlab.neuron_suite tier `core`, 7 per seed = 35 runs)

| Arm | Policy | Role |
|---|---|---|
| small | fixed w32 | seed-architecture baseline (N1 comparison) |
| adaptive | adaptive inherited-edge splitting | treatment |
| scheduled | split oldest eligible neuron, same cadence | location control (budget may differ in spirit; never equated with matched-birth controls) |
| replay | replay adaptive's birth steps/parents exactly | reproducibility control, not an independent positive control |
| random_replay | same birth steps/counts, random eligible parent | **N2** location control; fails explicitly if budget cannot match |
| symmetric_replay | adaptive's exact parents/times, specialization_noise=0 | **N3** zero-noise twins control |
| final_static | fixed at adaptive's final topology (graph metadata only), fresh weights | **N4** post-hoc architecture control |

Dependencies: replay/random_replay/symmetric_replay need the seed's completed adaptive
`events.jsonl`; final_static needs its `topology.json`. A no-birth adaptive run is a
valid negative outcome (empty replay), reported as such.

Token budget: 2400 × 32 × 256 = 19,660,800 processed tokens per run, identical for all
arms (token-matched by construction). Sparse arrays have constant fan-in/out, so matched
birth counts imply matched trainable parameter-tokens; this does not prove equal FLOPs or
identical monitoring overhead. Wall time and time-to-quality are separate outcomes.

## 6. Hypotheses and gates

- **N1 (primary):** adaptive − small on frozen **test** loss, paired by seed.
  SUPPORTED iff improvement > 0.02 nats/token with the 95% paired bootstrap interval
  (10,000 resamples) wholly above 0.02, across all five completed seeds. Otherwise
  NOT SUPPORTED / INCONCLUSIVE with the interval reported.
- **N2:** adaptive − random_replay, same 0.02 gate and seed gate, plus verified equal
  birth steps/counts and equal parameter-tokens per pair.
- **N3:** adaptive − symmetric_replay, same gate; zero-perturbation twins must be verified
  (identical incoming weights at matched births).
- **N4:** adaptive vs final_static at equal final graph; report loss vs tokens and real
  seconds. A denser final graph is not an equivalent control.
- **N0:** correctness verdict from `tests/test_lineage.py` (11 tests incl. CUDA BF16),
  event diagnostics (edge inheritance, parent retirement, birth drift) and checkpoint
  resume; not a p-value.
- **N5:** noise-task negative control (seed 17, vocab 256, seq_len 128, 400 steps):
  growth counts, predictive loss at chance floor, sibling divergence. Noise-driven splits
  are evidence against trigger specificity, not against learnable signal.
- **N6:** exploratory one-seed screen (threshold .65/.9, cadence 5/50, noise 0/.01,
  two splits/check, dense support) only if budget remains; never folded into primary.
- Multiple comparisons: N1–N6 are not corrected for multiplicity; the 0.02-nat threshold
  is provisional and carried over from the previous campaign's convention.

## 7. Budgets and accounting

- Whole investigation: 12 GPU wall-hours. Prior dense campaign used 1.28 h
  (`runs/campaign-ledger.jsonl` closeout + quarter-width follow-up). This lineage
  investigation has used ≈0.03 h (doctor, CUDA pytest, lineage smoke, 58 s pilot,
  300-step trigger check). **Remaining ≈ 10.69 h**, tracked across invocations.
- Per-run cap 0.5 h; core invocation cap 6 h (`--hours 6`); noise cap 1 h; screen cap 1 h.
- Expected core spend ≈ 0.5 h (35 runs × ~50 s measured), noise ≈ 0.1 h, finalize ≈ 0.1 h.

## 8. Procedure and stop rules

1. Freeze this file (commit) before core runs; no further tuning.
2. Core sequential with `--resume` for interrupted jobs; inspect campaign.json, summaries,
   curves and events after the stage. One resume per failure; a second failure marks the
   run failed and it stays in the failure-rate report.
3. Noise negative control after core, sequential.
4. Optional screen only with clearly remaining budget; exploratory labels preserved.
5. After all completed primary arms are frozen, `growlab.neuron_finalize --device cuda`
   opens the test split once for every completed lineage run, then reports regenerate.
6. OOM → new run directory, smaller microbatch, equivalent controls rerun, changed
   condition stated; old measurements never rewritten. No workload killed; no silent
   3090 training; no evaluation-driven acceptance of edits; no training restart at a split.
7. Zero splits, cap saturation, divergence, unused final births and negative outcomes are
   reported as results.

## 9. Software verification completed before this commit

- `growlab.doctor --device cuda --architecture lineage`: passed (RTX 5090, capability
  12.0, sm_120, forward/backward/growth kernels, 25.7 GiB free).
- `pytest -q`: 37 passed, 0 skipped; `pytest -v -m cuda`: 2 passed
  (`test_lineage_cuda_bf16`, `test_bf16_growth_backward`) — executed, not skipped.
- GPU lineage smoke (`runs/neuron-smoke`): 4 arms completed 8 steps; 4 splits with
  max_logit_drift 0.0; exact replay sibling-distance identity; random_replay matched
  birth count; final-step birth left pending specialization.