# Individual-neuron fission report

These are inherited-edge neuron-splitting runs. Prior dense zero-add results do not test this mechanism.

| Run | Status | Neurons | Edges | Splits | Live sibling distance | Birth drift |
|---|---|---:|---:|---:|---:|---:|
| noise/s17/adaptive | completed | 159 | 10176 | 31 | 0.00395574 | 0.03125 |
| noise/s17/final_static | completed | 159 | 10176 | 0 | 0.161064 | 0 |
| noise/s17/random_replay | completed | 159 | 10176 | 31 | 0.00397074 | 0.03125 |
| noise/s17/replay | completed | 159 | 10176 | 31 | 0.00395574 | 0.03125 |
| noise/s17/scheduled | completed | 159 | 10176 | 31 | 0.00397343 | 0.03125 |
| noise/s17/small | completed | 128 | 8192 | 0 | 0 | 0 |
| noise/s17/symmetric_replay | completed | 159 | 10176 | 31 | 0 | 0.03125 |

## Frozen quality comparisons

Positive effect means lower loss for adaptive splitting. Test results and five paired seeds are required for support; 0.02 nats/token is the provisional practical threshold. A changed recipe requires a new preregistration.

- **N1/noise: NEGATIVE CONTROL; inspect specificity, do not claim learnable signal.** Does splitting beat remaining small? n=1, improvement=-1.3709068298339844e-06, interval=None.
- **N2/noise: NEGATIVE CONTROL; inspect specificity, do not claim learnable signal.** Does neuron selection beat random selection at matched birth times/counts? n=1, improvement=1.0132789611816406e-06, interval=None.
- **N3/noise: NEGATIVE CONTROL; inspect specificity, do not claim learnable signal.** Does breaking child symmetry improve prediction at matched births? n=1, improvement=4.76837158203125e-07, interval=None.

## Required interpretation

- **N0:** inherit-only topology, exact-birth FP32 tolerance, unchanged unrelated parameters/state, and descendant specialization require the correctness tests plus event diagnostics.
- **N4:** compare final_static with adaptive at equal final graph, and report real time/quality. A denser final graph is not an equivalent control.
- **N5:** noise-triggered splits are evidence against specificity. Diverging children alone do not demonstrate useful specialization.
- **N6:** threshold, edge density and split cadence screens are exploratory; confirm independently.

Edge parameters are sparse; execution assembles small dense matrices. No sparse-kernel speedup is claimed. Input/output support cannot expand beyond the parent lineage's original neighbors. Checkpoint/GPU execution and final test coverage must be stated explicitly.
