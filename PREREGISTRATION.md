# Preregistration — online FFN growth on TinyStories (RTX 5090)

Committed before any core comparison run. Recipe is frozen at this commit; no arm,
threshold, seed list or budget is retuned afterwards using validation or test results.
Exploratory screens are labeled as such and never feed back into the primary comparison.

## 1. Dataset (prepared once, identity pinned)

- TinyStories (Ronen & Elisha, CDLA-Sharing-1.0), revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`.
- Tokenizer vocab 2048, sha256 `993b44c419e0f25a43d433537b90df981c4565fac8444ea0ecdac09966c89080`.
- Train: 50,000 stories / 12,405,872 tokens. Validation: 2,000 stories / 455,280 tokens.
- Test: 2,000 stories / 457,067 tokens — **unopened until recipe freeze** (section 7).
- Manifest and source files identical across all arms; hashes recorded in `runs/campaign-ledger.jsonl`.

## 2. Frozen recipe (identical for every TinyStories arm)

| Field | Value | Field | Value |
|---|---|---|---|
| layers | 4 | dim | 128 |
| heads | 4 | seed width | 32 |
| max_width | 256 | increment | 16 |
| seq_len | 256 | batch | 32 |
| accumulation | 1 | steps | 2400 |
| lr | 0.0006 | lr_warmup | 50 |
| weight_decay | 0.01 | clip | 1.0 |
| precision | bf16 autocast, FP32 params/Adam | policy params (adaptive arm) | check_every=50, grow_after=100, cooldown=100, patience=2, threshold=0.8, ema=0.8, probe_tokens=64, split_noise=0.01, initializer=zero |
| eval_every | 100 (16 batches, validation split) | checkpoint_every | 200 |
| max_parameters | 5,000,000 | max_vram_gb | 28.0 |
| device | cuda, RTX 5090 (UUID GPU-96e3943d-aded-e090-96f6-a84656f33ddd), one job at a time | | |

LR rationale: the pilot LR sweep (fixed w32, seed 17, validation) showed 0.0003→3.177,
0.0006→2.800, 0.0012→2.609 nats. The project default 0.0006 is kept for all arms; the
sweep is reported as optimization context, not used to retune the primary comparison.

## 3. Seeds

- Core/confirmation seeds: **109, 127, 149, 163, 181** (five fresh seeds).
- Pilot seeds 17/29/43 were used only for the capacity sweep (widths 32–512, 600 steps)
  and extra-time/LR controls; they are not reused for the primary comparison.
- No seed is dropped for failing to help. Failed/diverged seeds count in the failure rate.

## 4. Comparison arms (growlab suite tier `core`, 8 per seed)

| Arm | Policy | Role |
|---|---|---|
| small | fixed w32 | seed-architecture baseline (H1 comparison) |
| adaptive | adaptive growth (zero-add split) | treatment |
| scheduled | fixed round-robin schedule | H2 control |
| random | random-location growth schedule | H2 control |
| large | fixed w256 | capacity reference |
| replay | replays adaptive's growth events (times+amounts), same locations | H3 control |
| random_replay | replays adaptive's event times/counts at random locations | H3 control |
| final_static | fixed at adaptive's final widths, from scratch, same budget | H4 control |

Dependencies: replay/random_replay/final_static require the seed's adaptive run to
complete; an empty events.jsonl is a legitimate no-growth outcome and is reported as such.

## 5. Budgets and accounting

- Whole investigation: 12 GPU wall-hours. Used before this commit: ≈0.15 h
  (sanity 30 steps, 15-run capacity pilot 155 s, four fixed-w32 controls 164 s,
  CUDA smoke, doctor, telemetry). Remaining tracked in `runs/campaign-ledger.jsonl`.
- Per-run cap: 0.5 h (`--run-hours 0.5`); core campaign cap 3 h (`--hours 3`).
- Token budget per TinyStories run: 2400 × 32 × 256 = 19,660,800 processed tokens,
  identical for all arms (token-matched by construction).
- Parameter-tokens are a proxy only; wall time and time-to-target are separate outcomes.

## 6. Primary comparisons and gates

- **H1 (primary):** adaptive − small on **frozen test loss**, paired by seed.
  Supported iff improvement > 0.02 nats/token with 95% paired bootstrap interval
  (10,000 resamples) wholly above 0.02, across all five seeds completed.
  Otherwise: not supported / inconclusive, with the interval reported.
- **H3:** adaptive − random_replay, same 0.02 gate and seed gate; additionally verify
  matched event times/counts and equal parameter-token counts between the pair.
  Truncated-split replay is excluded from the claim and explained.
- **H2 (secondary, exploratory):** adaptive vs scheduled/random at matched tokens;
  report time-to-target curves and growth-monitoring overhead; no automatic verdict.
- **H4 (secondary):** preregistered target = validation loss **2.60 nats/token**
  (derived only from pre-growth controls: fixed w32 reached 2.80 @2400 steps and
  2.56 @4800 steps). Adaptive must reach the target within 2400 steps (eval_every=100)
  and match final_static's final validation within 0.02 nats, at equal final allocation.
- **H0:** verdict limited to "finite-budget capacity evidence"; pilot showed w32→w256
  ≈0.20 nats at 600 steps but the small model was still improving (2.56 @4800 steps),
  so no saturation claim is made.
- **H6 (negative controls):** noise task (random labels) plus copy/reverse controls,
  8 arms, initially 1 seed each, exploratory. No predictive gain expected on noise;
  persistent noise-driven growth would be evidence against specificity.

## 7. Test procedure and freeze

1. Run core tier sequentially with `--resume` for interrupted jobs; inspect
   campaign.json, per-run summaries, curves and growth events after each stage.
2. Negative controls (noise, copy, reverse) after core, sequential.
3. Optional extended one-factor screen (threshold/cadence/increment/initializer/ema/
   patience) — exploratory only, never silently folded into the primary comparison.
4. **Freeze:** declare the recipe frozen (this file unchanged); no further tuning.
5. Evaluate every completed primary-seed run and control on the full 2,000-story test
   split; write `reports/<campaign>/FINAL_REPORT.md` from `docs/FINAL_REPORT_TEMPLATE.md`.

## 8. Stop rules and failure handling

- Campaign budget exhausted → remaining jobs deferred, reported as such.
- Run failure → one `--resume` from last atomic checkpoint; post-checkpoint rows are
  truncated by the runner. A second failure marks the run failed; it is kept in the
  failure-rate report and never silently excluded.
- OOM → new run directory with smaller microbatch, equivalent controls rerun, and the
  changed condition is stated; old measurements are never rewritten.
- NaN/divergent loss → recorded as divergence; no seed cherry-picking.
- Zero growth events, growth-to-cap, and slowdowns are reported as results.
- Telemetry monitor and GPU selection verified per AGENTS.md; no workload killed.

## 9. Software verification already completed (before this commit)

- CUDA doctor on 5090: capability 12.0/sm_120, BF16 ok, growth kernels ok
  (`runs/gpu-verification/doctor.json`).
- pytest: 25 passed / 0 skipped, including CUDA BF16 growth backward
  (`runs/gpu-verification/pytest-cuda.log`).
- CUDA smoke: 8 steps, 4 zero-init growth events, max logit drift 0.0
  (`runs/cuda-smoke/`). 30-step TinyStories sanity: loss 7.57→6.83
  (`runs/tinystories-sanity/`).