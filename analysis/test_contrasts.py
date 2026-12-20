"""Per-seed TEST-split contrasts for all preregistered comparisons (positive = adaptive better)."""
import csv

arms = ["small", "adaptive", "scheduled", "random", "large", "replay", "random_replay", "final_static"]
rows = {}
with open("runs/core/results.csv") as f:
    for r in csv.DictReader(f):
        arm = r["run"].rsplit("/", 1)[1]
        rows.setdefault(r["seed"], {})[arm] = float(r["test_loss"])

seeds = sorted(rows)
contrasts = [
    ("H1 adaptive - small", "small"),
    ("H2 adaptive - scheduled", "scheduled"),
    ("H2 adaptive - random", "random"),
    ("H3 adaptive - replay", "replay"),
    ("H3 adaptive - random_replay", "random_replay"),
    ("H4 adaptive - final_static", "final_static"),
    ("capacity adaptive - large(w256)", "large"),
]
print("| Contrast | " + " | ".join(seeds) + " | Mean |")
print("|---" * (len(seeds) + 2) + "|")
for label, base in contrasts:
    vals = [rows[s][base] - rows[s]["adaptive"] for s in seeds]
    print(f"| {label} | " + " | ".join(f"{v:+.3f}" for v in vals) + f" | **{sum(vals)/len(vals):+.3f}** |")

print()
print("seed,adaptive,small,scheduled,random,replay,random_replay,final_static,large")
for s in seeds:
    print(f"{s}," + ",".join(f"{rows[s][a]:.4f}" for a in
          ["adaptive", "small", "scheduled", "random", "replay", "random_replay", "final_static", "large"]))