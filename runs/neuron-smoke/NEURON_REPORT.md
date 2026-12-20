# Individual-neuron fission report

These are inherited-edge neuron-splitting runs. Prior dense zero-add results do not test this mechanism.

| Run | Status | Neurons | Edges | Splits | Live sibling distance | Birth drift |
|---|---|---:|---:|---:|---:|---:|
| recall/s17/adaptive | completed | 24 | 192 | 4 | 0.00323088 | 0 |
| recall/s17/final_static | completed | 24 | 192 | 0 | 0.0363654 | 0 |
| recall/s17/random_replay | completed | 24 | 192 | 4 | 0.00257714 | 0 |
| recall/s17/replay | completed | 24 | 192 | 4 | 0.00323088 | 0 |

## Frozen quality comparisons

Positive effect means lower loss for adaptive splitting. Test results and five paired seeds are required for support; 0.02 nats/token is the provisional practical threshold. A changed recipe requires a new preregistration.

- **N1/recall: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Does splitting beat remaining small? n=0, improvement=None, interval=None.
- **N2/recall: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Does neuron selection beat random selection at matched birth times/counts? n=1, improvement=-2.86102294921875e-06, interval=None.
- **N3/recall: INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing.** Does breaking child symmetry improve prediction at matched births? n=0, improvement=None, interval=None.

## Required interpretation

- **N0:** inherit-only topology, exact-birth FP32 tolerance, unchanged unrelated parameters/state, and descendant specialization require the correctness tests plus event diagnostics.
- **N4:** compare final_static with adaptive at equal final graph, and report real time/quality. A denser final graph is not an equivalent control.
- **N5:** noise-triggered splits are evidence against specificity. Diverging children alone do not demonstrate useful specialization.
- **N6:** threshold, edge density and split cadence screens are exploratory; confirm independently.

Edge parameters are sparse; execution assembles small dense matrices. No sparse-kernel speedup is claimed. Input/output support cannot expand beyond the parent lineage's original neighbors. Checkpoint/GPU execution and final test coverage must be stated explicitly.
