# Quarter-width follow-up: does online growth help more from a much smaller start?

**Status:** exploratory follow-up condition (not a retune of the frozen primary comparison).
**Date:** 2026-12-20 · **Branch:** `campaign/tinystories-growth` · **Base commit:** `6c1d7e6`
**Evidence:** `runs/quarter-width/` (40 runs), `runs/core/` (frozen width-32 primary, for contrast).

## Question

The frozen primary cut the baseline FFN width at 32 and found online growth beat the small model
by only +0.041 nats/token on test. Here we cut the baseline **by four** (`width` 32 → 8, the FFN
hidden width per block; `dim`=128 unchanged) to test the hypothesis that the capacity benefit of
growth should be **larger** when the starting model is much smaller.

## Method (changed condition, recorded in the ledger)

Identical to the frozen recipe except `width: 32 → 8`. Unchanged: `max_width=256`, `increment=16`,
`dim=128`, `layers=4`, `steps=2400`, `batch=32`, `lr=0.0006`, `threshold=0.8`, `patience=2`,
`cooldown=100`, `check_every=50`, `grow_after=100`, BF16 autocast, FP32 params/Adam, data manifest
`f54c09fd…` (vocab 2048, 50k/2k/2k), seeds 109/127/149/163/181. Eight arms × 5 seeds = 40 runs,
all `completed`, 0 failures, max 825,088 params (cap 5M). The test split was opened **once**, after
the recipe was declared in `runs/campaign-ledger.jsonl` (`followup-declare`). The 0.02-nat gate is
carried over as a reference threshold, not a fresh preregistration.

**Caveats.** `increment=16` is 2× the starting width, so the first event jumps 8→24 (recorded; the
zero-add mechanism still preserved logits exactly). `scheduled`/`random` still grow +384 total
(24 events × 16), so `scheduled` ends at [104×4], not [128×4]. `large` stays fixed w256 and is the
same reference arm as the primary. Harness change: `growlab/suite.py` gained an optional `--width`
flag (default `None` ⇒ unchanged behavior); pytest 26 passed.

## Results (test split, mean over 5 paired seeds; lower is better)

| Arm | Final widths (seed 109) | Params | width-8 test | width-32 test | Δ (w8 − w32) |
|---|---|---:|---:|---:|---:|
| large (w256) | [256,256,256,256] | 825,088 | **2.618** | 2.619 | −0.001 |
| final_static | [56,56,56,56] | 619,488 | 2.728 | 2.710 | +0.018 |
| scheduled | [104,104,104,104] | 668,832 | 2.761 | 2.722 | +0.039 |
| random | [120,24,104,168] | 668,832 | 2.764 | 2.715 | +0.049 |
| random_replay | [40,8,56,120] | 619,488 | 2.833 | 2.743 | +0.090 |
| adaptive | [56,56,56,56] | 619,488 | 2.834 | 2.746 | +0.088 |
| replay | [56,56,56,56] | 619,488 | 2.837 | 2.748 | +0.089 |
| small (baseline) | [8,8,8,8] | 570,144 | 2.912 | 2.787 | +0.125 |

### Within width-8 contrasts (positive = adaptive better)

| Contrast | 109 | 127 | 149 | 163 | 181 | Mean |
|---|---|---|---|---|---|---|
| **adaptive − small (H1)** | +0.077 | +0.079 | +0.079 | +0.078 | +0.075 | **+0.078** |
| adaptive − scheduled | −0.068 | −0.088 | −0.077 | −0.086 | −0.045 | −0.073 |
| adaptive − random | −0.067 | −0.105 | −0.078 | −0.054 | −0.048 | −0.071 |
| adaptive − replay | −0.002 | +0.013 | −0.001 | −0.001 | +0.004 | +0.003 |
| **adaptive − random_replay (H3)** | −0.017 | +0.003 | +0.002 | +0.005 | +0.002 | **−0.001** |
| adaptive − final_static | −0.104 | −0.150 | −0.109 | −0.111 | −0.054 | −0.106 |
| adaptive − large(w256) | −0.223 | −0.219 | −0.227 | −0.230 | −0.184 | −0.217 |

### Preregistered verdicts (width-8, test split, 0.02-nat reference gate)

| ID | Contrast | Verdict | Mean | CI95 | n |
|---|---|---|---:|---|---:|
| H1 | adaptive − small | **SUPPORTED** | **+0.0776** | [0.0762, 0.0789] | 5 |
| H3 | adaptive − random_replay | NOT SUPPORTED | −0.0011 | [−0.0095, +0.0040] | 5 |

Source: `runs/quarter-width/hypotheses.json` (auto) and `analysis/quarter_width.py`.

## Growth behavior at width 8

The disagreement trigger behaved almost identically to width 32: **first event at step 600, 12–13
events, +192–208 units, final [56,56,56,56]** (= 8 + 48/block, the same +48/block as width 32's
[80×4]). **Max logit drift 0.0 on every event** (H5 stability holds). `scheduled` grew +384 →
[104×4]; replay identity was exact on all 5 seeds. The trigger's *amount* of growth is largely
independent of the starting width — it under-grows by the same margin at both scales.

## Interpretation

1. **Growth helps more from a much smaller start — confirmed.** The adaptive-vs-small margin
   roughly **doubled** (test +0.041 at width 32 → **+0.078 at width 8**, all 5 seeds positive,
   tight CI). The capacity benefit of growing scales with how starved the baseline is. This is the
   strongest, cleanest result of the follow-up.

2. **But the adaptive mechanism is still the weak link, and the gap widened.** At width 8, adaptive
   loses to `scheduled` by 0.073 (vs 0.024 at width 32), to `random` by 0.071 (vs 0.032), and to
   `final_static` by 0.106 (vs 0.036). The reason is the same as in the primary: the trigger grows
   only +192–208 while schedules grow +384. From a smaller start, the value of growing *more* is
   higher, so under-growth is more costly.

3. **Location selection remains null.** H3 is −0.001 (CI straddles 0), exactly as at width 32
   (−0.003). The trigger's choice of *where* to grow adds nothing measurable, at either scale.

4. **Shrinking the baseline hurts, and growth/scale cushions it.** Cutting width 32→8 makes `small`
   worse by +0.125 and `adaptive` by +0.088, but `scheduled` only +0.039 and `large` is unchanged
   (−0.001). A bigger or already-grown model is more robust to a smaller starting width.

**Bottom line:** the follow-up sharpens the primary's conclusion. Growth is a capacity effect whose
benefit grows as the baseline shrinks — but the adaptive controller's when/how-much decisions are
the binding constraint at every scale, and its where-logic is indistinguishable from random. If you
know the target capacity, train at it (`final_static`/`large`); online growth only earns its keep
when the target is unknown, and even then it should grow more aggressively.

## Reproduce

```
$env:CUDA_VISIBLE_DEVICES='GPU-96e3943d-aded-e090-96f6-a84656f33ddd'
.venv\Scripts\python.exe -m growlab.suite --tier core --tasks tinystories \
  --seeds 109 127 149 163 181 --device cuda --data-dir data/tinystories \
  --out runs/quarter-width --width 8 --hours 3 --run-hours 0.5 --execute
powershell -File analysis/freeze-evaluate.ps1 -Root runs/quarter-width
.venv\Scripts\python.exe analysis/quarter_width.py runs/quarter-width runs/core
```