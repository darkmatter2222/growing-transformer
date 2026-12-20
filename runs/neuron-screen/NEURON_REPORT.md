# Individual-neuron fission report

These are inherited-edge neuron-splitting runs. Prior dense zero-add results do not test this mechanism.

| Run | Status | Neurons | Edges | Splits | Live sibling distance | Birth drift |
|---|---|---:|---:|---:|---:|---:|
| tinystories/s17/adaptive | completed | 359 | 22976 | 231 | 0.012908 | 0.125 |
| tinystories/s17/cadence5 | completed | 512 | 32768 | 384 | 0.00945786 | 0.0976562 |
| tinystories/s17/cadence50 | completed | 166 | 10624 | 38 | 0.00555407 | 0.25 |
| tinystories/s17/dense_support | completed | 359 | 91904 | 231 | 0.0523294 | 0.1875 |
| tinystories/s17/noise0.0 | completed | 359 | 22976 | 231 | 0 | 0.1875 |
| tinystories/s17/noise0.01 | completed | 359 | 22976 | 231 | 0.0427582 | 0.140625 |
| tinystories/s17/threshold0.65 | completed | 359 | 22976 | 231 | 0.0138317 | 0.15625 |
| tinystories/s17/threshold0.9 | completed | 156 | 9984 | 28 | 0.026809 | 0.140625 |
| tinystories/s17/two_splits | completed | 512 | 32768 | 384 | 0.0104316 | 0.125 |

## Frozen quality comparisons

Positive effect means lower loss for adaptive splitting. Test results and five paired seeds are required for support; 0.02 nats/token is the provisional practical threshold. A changed recipe requires a new preregistration.

- **N1/tinystories: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Does splitting beat remaining small? n=0, improvement=None, interval=None.
- **N2/tinystories: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Does neuron selection beat random selection at matched birth times/counts? n=0, improvement=None, interval=None.
- **N3/tinystories: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Does breaking child symmetry improve prediction at matched births? n=0, improvement=None, interval=None.

## Required interpretation

- **N0:** inherit-only topology, exact-birth FP32 tolerance, unchanged unrelated parameters/state, and descendant specialization require the correctness tests plus event diagnostics.
- **N4:** compare final_static with adaptive at equal final graph, and report real time/quality. A denser final graph is not an equivalent control.
- **N5:** noise-triggered splits are evidence against specificity. Diverging children alone do not demonstrate useful specialization.
- **N6:** threshold, edge density and split cadence screens are exploratory; confirm independently.

Edge parameters are sparse; execution assembles small dense matrices. No sparse-kernel speedup is claimed. Input/output support cannot expand beyond the parent lineage's original neighbors. Checkpoint/GPU execution and final test coverage must be stated explicitly.
