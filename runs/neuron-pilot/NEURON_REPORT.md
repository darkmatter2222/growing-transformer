# Individual-neuron fission report

These are inherited-edge neuron-splitting runs. Prior dense zero-add results do not test this mechanism.

| Run | Status | Neurons | Edges | Splits | Live sibling distance | Birth drift |
|---|---|---:|---:|---:|---:|---:|
| tinystories/s17/width128 | completed | 512 | 32768 | 0 | 0 | 0 |
| tinystories/s17/width16 | completed | 64 | 4096 | 0 | 0 | 0 |
| tinystories/s17/width32 | completed | 128 | 8192 | 0 | 0 | 0 |
| tinystories/s17/width64 | completed | 256 | 16384 | 0 | 0 | 0 |
| tinystories/s17/width8 | completed | 32 | 2048 | 0 | 0 | 0 |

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
