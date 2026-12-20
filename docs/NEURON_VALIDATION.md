# Implementation validation — 2026-12-20

Environment: Python 3.12.16, PyTorch 2.16.0+cpu, Linux development container.
No CUDA device was available here. This document records software verification,
not a successful TinyStories learning experiment.

| Check | Observed outcome |
|---|---|
| `python -m pytest -q` | 35 passed; 2 CUDA tests skipped |
| `python -m growlab.doctor --device cpu --architecture lineage` | Forward, backward, optimizer migration, specialization and repeated splitting passed |
| `growlab.neuron_suite --tier smoke --set device=cpu --set precision=fp32 --hours 0.1 --execute` | All four arms completed eight steps; adaptive, exact replay, random replay, final static |
| Adaptive smoke topology | Started [10,10], ended [11,13], four individual births |
| Random replay smoke topology | Ended [12,12], same total birth count and parameter-token budget |
| Final-static smoke | Trained fixed [11,13] with imported edge topology and fresh weights |
| `growlab.neuron_finalize --device cpu` on smoke | All four completed checkpoints evaluated; reports regenerated |
| Smoke suite `--resume` | Completed jobs skipped; artifacts retained |

The suite includes exact CPU model/state resume across a pending post-birth
specialization, deterministic exact event replay, two births/check, zero-noise
twins, sparse-edge preservation, per-neuron stress selection, final-graph controls,
and the existing dense-model regression checks. An offline local story fixture
also exercised the unchanged TinyStories tokenization/memmap/training path with
lineage growth. That fixture is not the real TinyStories dataset.

An unrelated installed pytest plugin emitted a deprecation warning; no test failed.
The two skipped tests require CUDA (legacy growth and new lineage BF16 growth).

Still required on the RTX 5090: CUDA doctor, unskipped GPU tests, actual TinyStories
pilot and paired campaigns, resource measurements, frozen final test evaluation,
and N0–N6 scientific interpretation. No quality, efficiency, biological-equivalence,
or novelty claim is established by these smoke results. Preserve the earlier
campaign's reports as evidence for its own mechanism only.
