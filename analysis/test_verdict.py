"""Independent cross-check of the preregistered H1/H3 test-split verdicts.

Reads runs/core/**/test.json produced by the freeze stage, rebuilds the paired
contrasts with the same comparability rules as growlab.report, and recomputes the
95% paired bootstrap with a DIFFERENT RNG stream to confirm the preregistered
interval is not an artifact of one seed. Does not overwrite report.py output.

Usage: python analysis/test_verdict.py --root runs/core --out analysis/test_verdict.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

MIN_EFFECT = 0.02
CROSSCHECK_SEED = 987654321  # deliberately different from report.py's 20261220


def paired_interval(differences, seed):
    d = np.asarray(differences, dtype=float)
    if len(d) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.choice(d, size=(10000, len(d)), replace=True).mean(1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def verdict(interval, n):
    if n < 5 or interval is None:
        return "INCONCLUSIVE"
    if interval[0] > MIN_EFFECT:
        return "SUPPORTED"
    if interval[1] < MIN_EFFECT:
        return "NOT SUPPORTED"
    return "INCONCLUSIVE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/core")
    ap.add_argument("--out", default="analysis/test_verdict.json")
    a = ap.parse_args()
    root = Path(a.root)

    records = {}
    for path in sorted(root.rglob("summary.json")):
        s = json.loads(path.read_text())
        c = json.loads((path.parent / "config.json").read_text())
        tj = path.parent / "test.json"
        test = json.loads(tj.read_text()) if tj.exists() else None
        if test and test.get("step") != s["step"]:
            test = None
        records[str(path.parent.relative_to(root)).replace("\\", "/")] = (s, c, test)

    out = {}
    for hid, baseline in [("H1", "small"), ("H3", "random_replay")]:
        diffs, seen, per_seed = [], set(), {}
        for name, (s, c, t) in records.items():
            if c["task"] != "tinystories" or not name.endswith("/adaptive"):
                continue
            other = name.rsplit("/", 1)[0] + "/" + baseline
            if other not in records:
                continue
            bs, bc, bt = records[other]
            keys = ["task", "seed", "seq_len", "vocab", "layers", "dim", "heads", "steps",
                    "lr", "lr_warmup", "batch", "accumulation", "precision", "data_dir", "shift_at"]
            ok = all(c[k] == bc[k] for k in keys)
            ok = ok and s["status"] == bs["status"] == "completed"
            ok = ok and s["processed_tokens"] == bs["processed_tokens"]
            if hid == "H3":
                ok = ok and s["parameter_tokens"] == bs["parameter_tokens"]
            if c["seed"] in seen:
                ok = False
            if not ok or t is None or bt is None:
                continue
            seen.add(c["seed"])
            d = bt["loss"] - t["loss"]  # baseline - treatment; positive = adaptive better
            diffs.append(d)
            per_seed[str(c["seed"])] = round(d, 4)
        interval = paired_interval(diffs, CROSSCHECK_SEED)
        out[hid] = {"baseline": baseline, "n_seeds": len(diffs),
                    "mean_test_improvement_nats": float(np.mean(diffs)) if diffs else None,
                    "per_seed_test_improvement": per_seed,
                    "ci95_crosscheck": interval, "verdict_crosscheck": verdict(interval, len(diffs)),
                    "gate": f"interval lower bound > {MIN_EFFECT} nats over >=5 seeds"}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()