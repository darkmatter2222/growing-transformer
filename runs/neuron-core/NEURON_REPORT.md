# Individual-neuron fission report

These are inherited-edge neuron-splitting runs. Prior dense zero-add results do not test this mechanism.

| Run | Status | Neurons | Edges | Splits | Live sibling distance | Birth drift |
|---|---|---:|---:|---:|---:|---:|
| tinystories/s211/adaptive | completed | 359 | 22976 | 231 | 0.0131555 | 0.125 |
| tinystories/s211/final_static | completed | 359 | 22976 | 0 | 0.447976 | 0 |
| tinystories/s211/random_replay | completed | 359 | 22976 | 231 | 0.0106627 | 0.125 |
| tinystories/s211/replay | completed | 359 | 22976 | 231 | 0.0129224 | 0.125 |
| tinystories/s211/scheduled | completed | 359 | 22976 | 231 | 0.00729021 | 0.125 |
| tinystories/s211/small | completed | 128 | 8192 | 0 | 0 | 0 |
| tinystories/s211/symmetric_replay | completed | 359 | 22976 | 231 | 0 | 0.125 |
| tinystories/s223/adaptive | completed | 359 | 22976 | 231 | 0.0110384 | 0.15625 |
| tinystories/s223/final_static | completed | 359 | 22976 | 0 | 0.437604 | 0 |
| tinystories/s223/random_replay | completed | 359 | 22976 | 231 | 0.0103959 | 0.272461 |
| tinystories/s223/replay | completed | 359 | 22976 | 231 | 0.0107015 | 0.15625 |
| tinystories/s223/scheduled | completed | 359 | 22976 | 231 | 0.00607481 | 0.300781 |
| tinystories/s223/small | completed | 128 | 8192 | 0 | 0 | 0 |
| tinystories/s223/symmetric_replay | completed | 359 | 22976 | 231 | 0 | 0.40625 |
| tinystories/s227/adaptive | completed | 359 | 22976 | 231 | 0.0101217 | 0.15625 |
| tinystories/s227/final_static | completed | 359 | 22976 | 0 | 0.457748 | 0 |
| tinystories/s227/random_replay | completed | 359 | 22976 | 231 | 0.0118284 | 0.1875 |
| tinystories/s227/replay | completed | 359 | 22976 | 231 | 0.0108144 | 0.15625 |
| tinystories/s227/scheduled | completed | 359 | 22976 | 231 | 0.00767085 | 0.191406 |
| tinystories/s227/small | completed | 128 | 8192 | 0 | 0 | 0 |
| tinystories/s227/symmetric_replay | completed | 359 | 22976 | 231 | 0 | 0.1875 |
| tinystories/s229/adaptive | completed | 359 | 22976 | 231 | 0.0110635 | 0.125 |
| tinystories/s229/final_static | completed | 359 | 22976 | 0 | 0.457549 | 0 |
| tinystories/s229/random_replay | completed | 359 | 22976 | 231 | 0.0086544 | 0.15625 |
| tinystories/s229/replay | completed | 359 | 22976 | 231 | 0.010741 | 0.125 |
| tinystories/s229/scheduled | completed | 359 | 22976 | 231 | 0.00642248 | 0.125 |
| tinystories/s229/small | completed | 128 | 8192 | 0 | 0 | 0 |
| tinystories/s229/symmetric_replay | completed | 359 | 22976 | 231 | 0 | 0.130859 |
| tinystories/s233/adaptive | completed | 359 | 22976 | 231 | 0.0124138 | 0.359375 |
| tinystories/s233/final_static | completed | 359 | 22976 | 0 | 0.471899 | 0 |
| tinystories/s233/random_replay | completed | 359 | 22976 | 231 | 0.00741414 | 0.296875 |
| tinystories/s233/replay | completed | 359 | 22976 | 231 | 0.0124185 | 0.324219 |
| tinystories/s233/scheduled | completed | 359 | 22976 | 231 | 0.00597954 | 0.25 |
| tinystories/s233/small | completed | 128 | 8192 | 0 | 0 | 0 |
| tinystories/s233/symmetric_replay | completed | 359 | 22976 | 231 | 0 | 0.234375 |

## Frozen quality comparisons

Positive effect means lower loss for adaptive splitting. Test results and five paired seeds are required for support; 0.02 nats/token is the provisional practical threshold. A changed recipe requires a new preregistration.

- **N1/tinystories: NOT SUPPORTED at the preregistered practical-effect threshold.** Does splitting beat remaining small? n=5, improvement=0.005436304211616516, interval=[0.0035600513219833374, 0.0071150511503219604].
- **N2/tinystories: NOT SUPPORTED at the preregistered practical-effect threshold.** Does neuron selection beat random selection at matched birth times/counts? n=5, improvement=-0.0006298154592514038, interval=[-0.0038380295038223265, 0.0014953494071960449].
- **N3/tinystories: NOT SUPPORTED at the preregistered practical-effect threshold.** Does breaking child symmetry improve prediction at matched births? n=5, improvement=-0.0004123687744140625, interval=[-0.004553273320198059, 0.002780604362487793].

## Required interpretation

- **N0:** inherit-only topology, exact-birth FP32 tolerance, unchanged unrelated parameters/state, and descendant specialization require the correctness tests plus event diagnostics.
- **N4:** compare final_static with adaptive at equal final graph, and report real time/quality. A denser final graph is not an equivalent control.
- **N5:** noise-triggered splits are evidence against specificity. Diverging children alone do not demonstrate useful specialization.
- **N6:** threshold, edge density and split cadence screens are exploratory; confirm independently.

Edge parameters are sparse; execution assembles small dense matrices. No sparse-kernel speedup is claimed. Input/output support cannot expand beyond the parent lineage's original neighbors. Checkpoint/GPU execution and final test coverage must be stated explicitly.
