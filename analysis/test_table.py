"""Extract per-seed test losses for the report comparison table."""
import csv
from pathlib import Path

arms = ["small", "adaptive", "scheduled", "random", "large", "replay", "random_replay", "final_static"]
rows = {}
with open("runs/core/results.csv") as f:
    for r in csv.DictReader(f):
        seed = r["seed"]
        arm = r["run"].rsplit("/", 1)[1]
        rows.setdefault(seed, {})[arm] = r

print("seed," + ",".join(arms))
for seed in sorted(rows):
    vals = []
    for arm in arms:
        v = rows[seed].get(arm, {}).get("test_loss", "")
        vals.append(f"{float(v):.4f}" if v else "")
    print(f"{seed}," + ",".join(vals))

print()
print("seed,adaptive_minus_small,val_diff,test_diff")
for seed in sorted(rows):
    a = rows[seed]["adaptive"]; s = rows[seed]["small"]
    va = float(a["validation_loss"]); vs = float(s["validation_loss"])
    ta = float(a["test_loss"]); ts = float(s["test_loss"])
    print(f"{seed},{ta:.4f},{vs:.4f},{vs-va:+.4f},{ts-ta:+.4f}")