"""Quarter-width follow-up: compare width-8 arms against the frozen width-32 campaign.

Reads runs/quarter-width/results.csv (this follow-up) and runs/core/results.csv (frozen
primary). Prints per-arm mean loss, the adaptive-vs-baseline contrasts, and the
width-32 -> width-8 change. Uses test_loss once finalized, else validation_loss.
"""
import csv
import sys
from pathlib import Path

ARMS = ["small", "adaptive", "scheduled", "random", "large", "replay", "random_replay", "final_static"]
CONTRASTS = [
    ("adaptive - small (H1)", "small"),
    ("adaptive - scheduled", "scheduled"),
    ("adaptive - random", "random"),
    ("adaptive - replay", "replay"),
    ("adaptive - random_replay (H3)", "random_replay"),
    ("adaptive - final_static", "final_static"),
    ("adaptive - large(w256)", "large"),
]


def load(root, split):
    """Return {arm: {seed: loss}} and {arm: {seed: (widths, params)}} from a results.csv."""
    path = Path(root) / "results.csv"
    losses, meta = {}, {}
    with path.open() as f:
        for r in csv.DictReader(f):
            arm = r["run"].rsplit("/", 1)[1]
            loss = r.get(split) or r.get("validation_loss")
            if loss in (None, "", "None"):
                continue
            losses.setdefault(arm, {})[r["seed"]] = float(loss)
            meta.setdefault(arm, {})[r["seed"]] = (r["widths"], int(r["parameters"]))
    return losses, meta


def mean(d):
    return sum(d.values()) / len(d) if d else float("nan")


def main():
    follow_root = sys.argv[1] if len(sys.argv) > 1 else "runs/quarter-width"
    primary_root = sys.argv[2] if len(sys.argv) > 2 else "runs/core"
    split = "test_loss" if (Path(follow_root) / "results.csv").exists() else "validation_loss"

    f_loss, f_meta = load(follow_root, "test_loss")
    p_loss, p_meta = load(primary_root, "test_loss")
    # Fall back to validation where test is not yet finalized.
    for arm in f_loss:
        if not f_loss[arm]:
            f_loss[arm], _ = load(follow_root, "validation_loss")
    using = "test" if any(f_loss.get(a) for a in ARMS) else "validation"

    print(f"# Quarter-width follow-up ({follow_root}) vs frozen primary ({primary_root}) - {using} split\n")
    print("| Arm | width-8 mean | width-32 mean | delta (w8 - w32) | w8 widths (seed109) | w8 params (seed109) |")
    print("|---|---:|---:|---:|---|---:|")
    for arm in ARMS:
        w8 = mean(f_loss.get(arm, {}))
        w32 = mean(p_loss.get(arm, {}))
        widths = f_meta.get(arm, {}).get("109", ("?",))[0]
        params = f_meta.get(arm, {}).get("109", ("?", 0))[1]
        d = f"{w8 - w32:+.3f}" if (w8 == w8 and w32 == w32) else "-"
        print(f"| {arm} | {w8:.3f} | {w32:.3f} | {d} | {widths} | {params:,} |")

    print("\n## Within width-8 contrasts (positive = adaptive better; lower loss is better)\n")
    seeds = sorted(set(f_loss.get("adaptive", {})) & set(f_loss.get("small", {})))
    print("| Contrast | " + " | ".join(seeds) + " | Mean |")
    print("|---" * (len(seeds) + 2) + "|")
    for label, base in CONTRASTS:
        if base not in f_loss:
            continue
        common = sorted(set(f_loss["adaptive"]) & set(f_loss[base]))
        vals = [f_loss[base][s] - f_loss["adaptive"][s] for s in common]
        if vals:
            print(f"| {label} | " + " | ".join(f"{v:+.3f}" for v in vals) + f" | **{sum(vals)/len(vals):+.3f}** |")

    print("\n## Growth summary (width-8 adaptive)\n")
    for s in seeds:
        widths, params = f_meta.get("adaptive", {}).get(s, ("?", 0))
        small_w, small_p = f_meta.get("small", {}).get(s, ("?", 0))
        print(f"seed {s}: small {small_w} ({small_p:,}) -> adaptive {widths} ({params:,})")


if __name__ == "__main__":
    main()