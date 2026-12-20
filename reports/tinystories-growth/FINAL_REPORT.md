# Online local transformer growth: final experiment report

> Campaign: TinyStories online FFN growth on a local RTX 5090.
> Preregistration: `PREREGISTRATION.md` (commit 67816a1). Recipe frozen there; no arm,
> threshold, seed list or budget was retuned afterwards using validation or test results.

## Outcome

Online disagreement-triggered FFN growth **does help a small transformer learn better
than the fixed small architecture** on held-out TinyStories test data: +0.041 nats/token
mean improvement over five paired seeds (95% paired bootstrap CI95 [0.036, 0.044], every
seed positive, lower bound above the preregistered 0.02-nat practical-effect gate) —
**H1 SUPPORTED**. However, the growth *mechanism* added no value beyond simpler
alternatives at this budget: fixed schedules that grew twice as much beat adaptive growth
(test −0.024 vs scheduled, −0.032 vs random), trigger-chosen locations were
indistinguishable from random locations (H3 test −0.003, CI [−0.009, +0.002] —
**NOT SUPPORTED**), a final-static model trained from scratch at the same final
allocation beat online growth (test −0.036), and the fixed-w256 arm was best of all
(test −0.127 vs adaptive). The trigger also fires on pure noise (harmless there — all
arms sit at the chance floor — but not specific to predictive gain). No run reached the
preregistered 2.60-nat validation target; time-to-target is censored everywhere.
Stability was perfect: 0.0 max logit drift on every growth event, 78/78 GPU runs
completed, 0 failures. The honest reading: at this budget the win over the small model
is a width/capacity effect that any schedule could have delivered, and the adaptive
controller's *when/where/how-much* decisions were the weak link — it under-grew
(+192–208 width units, first event at step 600) relative to schedules (+384 units,
first event at step 100), and the exploratory screen shows quality tracking total
growth rather than localization.

## Reproduction

| Item | Measured value |
|---|---|
| Commit / dirty diff | Branch `campaign/tinystories-growth` from `main`@3ac74aa; campaign commits 67816a1 (prereg), 7ce6597 (tooling), 04c5bd5 (plots), plus final fix/report commits (see ledger); tree clean at start |
| Training GPU / driver / CUDA / torch | NVIDIA GeForce RTX 5090 (32607 MiB, UUID GPU-96e3943d-aded-e090-96f6-a84656f33ddd), driver 610.88, CUDA 12.8, torch 2.11.0+cu128 |
| Dataset revision / tokenizer hash / split hashes | TinyStories roneneldan/TinyStories rev `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, CDLA-Sharing-1.0; tokenizer sha256 `993b44c4…c89080`; train sha256 `ea31aae9…c929` (50,000 stories / 12,405,872 tok), val `e8125594…ec904c` (2,000 / 455,280), test `6b8bba9c…8d9b9` (2,000 / 457,067); vocab 2048 |
| Seed list / excluded or failed runs | Core/confirmation seeds 109, 127, 149, 163, 181 (fresh); pilot seeds 17/29/43 used only for capacity/LR controls. 0 failed runs, 0 seeds excluded, 0 divergences, 0 OOM |
| Config and preregistration paths | `configs/tinystories.json` (+ synthetic configs), `PREREGISTRATION.md` |
| Training tokens / target tokens / elapsed time | 19,660,800 processed tokens per TinyStories run (2400×32×256), identical for all arms; core stage 40 runs in 1300 s GPU; see budget accounting below |
| Precision / microbatch / accumulation / sequence length | bf16 autocast, FP32 params/Adam; batch 32, accumulation 1, seq_len 256 |
| Initial and final per-block widths / growth count | Initial [32,32,32,32]; adaptive final +192–208 width units over 12–13 events (first at step 600, last ≤2400); scheduled/random +384 (24 events); 0 cap hits; max parameter cap 5M never approached (≈0.6–0.8M peak) |
| Peak allocated and externally observed VRAM | In-run peak 0.363 GB (w256 arm); externally the 5090 carried ~25 GB of competing desktop/Python workloads (~7 GB free) — not killed per AGENTS.md; runs never approached the 28 GiB cap |
| Total campaign wall time / budget remaining | ≈0.85 GPU-hours of the 12-hour budget (ledger close-out, `runs/campaign-ledger.jsonl`); ~11.15 h unused |

## Hypotheses

| ID | Verdict | Effect / interval / seeds | Evidence | Limitation |
|---|---|---|---|---|
| H0 capacity gap | Finite-budget capacity evidence only | w32→w256 ≈0.20 nats @600 steps (pilot, saturating by 512); but w32@4800 steps = 2.559 beats w256@2400 ≈2.80 | `runs/pilot/`, `runs/lr/small-long` | Small model still improving at pilot budget; no saturation claim |
| H1 growth vs small | **SUPPORTED on test** (preregistered gate) | test mean +0.0406 nats, CI95 [0.0362, 0.0439], n=5, all seeds positive (+0.032…+0.045); independent cross-check (different RNG stream) [0.0360, 0.0438] | `runs/core/hypotheses.json`, `analysis/test_verdict.json`, `runs/core/*/test.json` | Single benchmark/budget; effect is width-driven (w256 arm far larger) |
| H2 growth vs schedules | NOT SUPPORTED | test: adaptive−scheduled −0.024, adaptive−random −0.032 (all 5 seeds negative in both); validation agreed (−0.022/−0.031) | `runs/core/results.csv` (test_loss), `analysis/test_contrasts.py` | Adaptive grew +192–208 units vs schedules' +384; trigger fired late (first event step 600 vs 100) |
| H3 useful location selection | **NOT SUPPORTED** (preregistered gate) | test mean −0.0034, CI95 [−0.0092, +0.0019], n=5; replay identity exact (event times/amounts/parameter-tokens matched all seeds) | `runs/core/hypotheses.json`, `runs/core/secondary.json` h3_replay_identity | Null is about location choice, not schedule mismatch |
| H4 efficiency vs final-static | NOT SUPPORTED | test: adaptive−final_static −0.036 (4/5 seeds negative); target 2.60 val nats reached by NO run (all censored; best arm w256 at 2.607–2.641) | `runs/core/secondary.targets.csv`, test table below | Time-to-target censored everywhere; no run reached preregistered target |
| H5 stable state-preserving growth | SUPPORTED (software + empirical stability) | 0.0 max logit drift on all growth events (incl. 5-event shift run); 26/26 pytest incl. CUDA BF16 growth backward; no post-event loss/grad-norm spikes; 0 failures in 78 GPU runs | `runs/gpu-verification/`, `runs/core/*/events.jsonl`, fig5 | Exact preservation only for zero-add; split/random are labeled ablations |
| H6 noise specificity | Not specific, but harmless (exploratory, 1 seed) | Trigger fires on pure noise: adaptive 6 events/+96 units; noise val identical across ALL arms at 5.5305 ≈ ln 252 (chance floor, no leakage, no divergence); copy/reverse: adaptive beats small (0.0031 vs 0.0035; 0.0033 vs 0.0035) but loses to schedules (0.0030/0.0032) | `runs/negative-controls/results.csv`, fig4b | Exploratory single seed; dispersion heuristic unvalidated as a density measure |
| H7 shift/retention | INCONCLUSIVE (exploratory, 1 seed) | Shifted task: adaptive 3.3655 vs fixed 3.3708 (−0.0053); original-task retention: 2.6060 vs 2.6128 (−0.0068); 5 growth events, drift 0.0 | `runs/extended-recall/recall/s17/shift_*/` | Margins ~0.005–0.007 nats, single seed, no CI |
| H8 robustness screen | Exploratory sensitivity (1 seed TinyStories + 1 seed recall) | Quality tracks TOTAL growth, not localization: interval10 −0.026 (+45k params), increment32 −0.024 (+58k), no_ema −0.021 (+49k) vs default adaptive (+192 units); threshold0.9 → 0 events → small level (594,816 params, 2.7795 ≈ small 2.7817); init_split worst (+0.046 at identical param count) | `runs/extended-tinystories/results.csv` | Never folded into primary comparison; exploratory only |

## Comparisons

All TinyStories arms are token-matched by construction: identical 19.66M-token stream,
identical batch/accumulation/seq_len, 2400 steps. Primary H1/H3 verdicts are gated on
the frozen test split (opened only after recipe freeze; `runs/core/*/test.json`).

Per-seed **validation** improvements (nats/token, positive = treatment better):

| Contrast | 109 | 127 | 149 | 163 | 181 | Mean |
|---|---|---|---|---|---|---|
| H1 adaptive − small | +0.042 | +0.029 | +0.041 | +0.053 | +0.041 | **+0.041** |
| H2 adaptive − scheduled | −0.010 | −0.032 | −0.030 | −0.008 | −0.034 | **−0.022** |
| H2 adaptive − random | −0.023 | −0.044 | −0.030 | −0.029 | −0.029 | **−0.031** |
| H3 adaptive − replay | −0.002 | −0.002 | +0.000 | +0.015 | +0.000 | **+0.002** |
| H3 adaptive − random_replay | −0.015 | −0.007 | +0.004 | +0.009 | −0.003 | **−0.002** |
| H4 adaptive − final_static | −0.003 | −0.077 | −0.023 | +0.003 | −0.062 | **−0.033** |
| capacity adaptive − large(w256) | −0.116 | −0.142 | −0.128 | −0.093 | −0.149 | **−0.126** |

Per-seed **test** improvements (same contrasts, frozen split; `analysis/test_contrasts.py`):

| Contrast | 109 | 127 | 149 | 163 | 181 | Mean |
|---|---|---|---|---|---|---|
| H1 adaptive − small | +0.043 | +0.032 | +0.041 | +0.045 | +0.042 | **+0.041** |
| H2 adaptive − scheduled | −0.012 | −0.030 | −0.030 | −0.013 | −0.035 | **−0.024** |
| H2 adaptive − random | −0.024 | −0.043 | −0.030 | −0.030 | −0.031 | **−0.032** |
| H3 adaptive − replay | −0.003 | +0.000 | +0.001 | +0.010 | −0.002 | **+0.001** |
| H3 adaptive − random_replay | −0.014 | −0.004 | +0.002 | +0.004 | −0.005 | **−0.003** |
| H4 adaptive − final_static | −0.005 | −0.078 | −0.023 | −0.007 | −0.066 | **−0.036** |
| capacity adaptive − large(w256) | −0.115 | −0.141 | −0.128 | −0.099 | −0.152 | **−0.127** |

Per-seed test losses (nats/token):

| seed | small | adaptive | scheduled | random | replay | random_replay | final_static | large(w256) |
|---|---|---|---|---|---|---|---|---|
| 109 | 2.7818 | 2.7388 | 2.7269 | 2.7150 | 2.7355 | 2.7243 | 2.7336 | 2.6233 |
| 127 | 2.7713 | 2.7392 | 2.7093 | 2.6963 | 2.7395 | 2.7352 | 2.6607 | 2.5977 |
| 149 | 2.7945 | 2.7537 | 2.7239 | 2.7234 | 2.7545 | 2.7556 | 2.7309 | 2.6258 |
| 163 | 2.7864 | 2.7412 | 2.7281 | 2.7108 | 2.7512 | 2.7451 | 2.7338 | 2.6419 |
| 181 | 2.8005 | 2.7587 | 2.7235 | 2.7282 | 2.7569 | 2.7542 | 2.6930 | 2.6063 |

- **Validation→test agreement:** every contrast reproduces within 0.003 nats — the
  validation rankings were not test-split artifacts, and the test split was opened
  exactly once, after freeze.
- **Token-matched:** all contrasts above are token-matched. Parameter-tokens differ
  (adaptive ≈12.1T vs scheduled/random ≈12.5T vs small ≈11.9T proxy counts) — a proxy,
  not measured FLOPs.
- **Time/compute-matched:** wall time reported separately (fig2); growth monitoring/
  probe/resize overhead is included in elapsed_seconds.
- **H3 identity:** replay and random_replay matched adaptive's event times and amounts
  exactly on all 5 seeds with equal parameter-token counts — the H3 null is about
  location choice, not schedule mismatch.
- **H1 test gate (preregistered):** 95% paired bootstrap, 10,000 resamples, fixed RNG
  seed, ≥5 seeds, supported iff interval wholly > 0.02 nats. Result: **SUPPORTED** —
  CI95 [0.0362, 0.0439] (preregistered code, `runs/core/hypotheses.json`); independent
  cross-check with a different RNG stream: [0.0360, 0.0438] (`analysis/test_verdict.json`).
- **Time-to-target (2.60 val nats, preregistered):** not reached by any run — all
  censored and reported as such; closest arm fixed-w256 (2.607–2.641 @2400 steps).

## Figures

1. `figures/fig1_val_vs_tokens.png` — held-out (validation) loss vs processed tokens.
2. `figures/fig2_val_vs_time.png` — held-out loss vs elapsed GPU wall time (growth overhead included).
3. `figures/fig3_growth_vs_steps.png` — parameters and per-block widths vs steps, growth-event markers.
4. `figures/fig4a_pressure_core.png`, `figures/fig4b_pressure_noise.png` — pressure scores, threshold, growth decisions (core + noise control).
5. `figures/fig5_post_growth.png` — gradient norm and validation loss around growth events (drift 0.0).
6. `figures/fig6_recall_shift.png` — H7 shifted-task retention (extended-recall stage).

## Reliability and failures

- Software: pytest **26 passed / 0 skipped** incl. CUDA BF16 growth backward
  (`runs/gpu-verification/pytest-cuda.log`); CUDA doctor ok (capability 12.0/sm_120);
  CUDA smoke 8 steps, 4 zero-init events, drift 0.0; 30-step TinyStories sanity 7.57→6.83.
- **Reporting-code bug found and fixed (preregistered verdict code):** after the freeze
  stage, `growlab/report.py` reported n=0 pairs for H1/H3 because `Path.relative_to`
  yields backslashes on Windows, so the literal `"/adaptive"` suffix check silently
  matched nothing. Fixed by normalizing path separators (a no-op on Linux), regression
  test `test_report_pairs_adaptive_with_baseline` added, verdicts recomputed, and
  cross-checked against an independent script using a different bootstrap RNG stream —
  both agree (H1 [0.0362, 0.0439] vs [0.0360, 0.0438]; H3 [−0.0092, +0.0019] vs
  [−0.0092, +0.0019]). Exploratory-stage reports were regenerated with the fixed code.
  This is a reporting fix, not a recipe change; measurements and `test.json` files were
  untouched. The same bug class had already been fixed in `analysis/secondary.py`.
- 78/78 GPU runs completed (40 core + 24 negative-control + 11 extended-TinyStories +
  13 extended-recall + shift runs), exit 0; 0 OOM, 0 non-finite losses, 0 checkpoint
  resumes needed, 0 divergences.
- Data limitation: single corpus (TinyStories), single tokenizer (vocab 2048);
  synthetic tasks (noise/copy/reverse/recall) are validation-only (no test split).
- Contention: ~25 GB of the 5090 held by non-campaign processes throughout; telemetry
  recorded in `runs/gpu-verification/gpu-telemetry.csv`; nothing killed.
- No recipe modifications after preregistration. LR kept at project default 0.0006
  although the pilot sweep favored 0.0012 (sweep reported as context only).

## Interpretation and next experiment

**What the growth mechanism bought.** Online growth reliably beat the fixed small model
on both validation and test (+0.041 nats, all 5 seeds positive, gate cleared) — the
preregistered H1 question has a clean positive answer. But the size of the win is
proportionate to the width actually added: the fixed-w256 arm (4× the width, no
intelligence required) improved −0.127 vs adaptive, and the capacity pilot showed the
w32→w256 gap saturating by w512. The adaptive controller delivered only +192–208 width
units (12–13 events, first at step 600) versus schedules' +384 (24 events, first at
step 100), so it under-grew relative to what simpler policies achieved on the same
token budget.

**What the trigger did not buy.** Location selection added nothing measurable: chosen
locations ≈ random locations (H3 test −0.003, CI straddling 0, with exact replay
identity ruling out schedule mismatch). And online growth lost to a from-scratch
final-static model at the same final allocation (−0.036), i.e. committing width during
training was worse than knowing the final width in advance at this budget. The
dispersion-heuristic trigger also fires on pure noise (6 events on the noise control),
where it is harmless (all arms pinned at the 5.5305 ≈ ln 252 chance floor) — so the
trigger detects *unpredictability*, not *learnable structure*.

**Sensitivity (exploratory, never folded into the primary comparison).** Quality tracked
total growth amount, not localization: interval10/increment32/no_ema all beat default
adaptive while growing 37–58k more parameters; threshold0.9 suppressed growth entirely
and dropped the run to the fixed-small level; init_split was worst despite identical
parameter counts. The controller is the binding constraint: looser/faster triggering
monotonically helped in the screen, stricter triggering hurt.

**Stability.** Zero-add growth was exactly output-preserving everywhere (0.0 logit
drift on all events, including the 5-event shift run), Adam state migrated correctly,
and no run showed post-growth loss/grad-norm spikes — the mechanism is safe to run even
where it does not help.

**One justified next experiment (not a retune of the frozen primary comparison).** The
observations point at *when/how much* to grow, not *where*: the trigger fired late
(step 600) and under-grew (+192–208 units) while every looser variant in the screen did
better and the stricter one collapsed to small. Run a 5-seed matched-growth comparison:
adaptive trigger at threshold 0.65 (screened −0.018 vs default) or interval10
(screened −0.026) versus the scheduled +384-unit arm, with total growth and
parameter-tokens matched, on the frozen TinyStories recipe. If the earlier/looser
trigger still loses to schedules at matched growth, the disagreement trigger adds no
value over schedule design and the research question reduces to capacity allocation;
if it wins, trigger timing — not location selection — is the lever worth studying.

---

*Budget: ≈0.85 GPU-hours of 12 (ledger `runs/campaign-ledger.jsonl`); the campaign used
well under half the suggested split because each stage was bounded by `--hours` caps and
measured throughput. All commands, exit codes and run IDs are in the ledger.*