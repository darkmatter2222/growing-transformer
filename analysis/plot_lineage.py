"""Figures for the neuron-lineage FINAL_REPORT.md. Read-only over run artifacts; never retrains.

Usage:
  python analysis/plot_lineage.py --core runs/neuron-core --noise runs/neuron-noise \
      --out reports/neuron-lineage/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ["small", "adaptive", "scheduled", "replay", "random_replay", "symmetric_replay", "final_static"]
COLORS = {"small": "#7f7f7f", "adaptive": "#d62728", "scheduled": "#17becf", "replay": "#9467bd",
          "random_replay": "#e377c2", "symmetric_replay": "#8c564b", "final_static": "#2ca02c"}


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_dirs(root, task):
    base = Path(root) / task
    if not base.exists():
        return {}
    out = {}
    for summary in sorted(base.rglob("summary.json")):
        d = summary.parent
        s = json.loads(summary.read_text())
        if s.get("status") != "completed":
            continue
        seed = d.parent.name
        out.setdefault(seed, {})[d.name] = d
    return out


def val_series(d):
    pts = []
    for m in load_jsonl(d / "metrics.jsonl"):
        if "validation" in m:
            pts.append((m["step"], m["processed_tokens"], m["elapsed_seconds"],
                        m["validation"]["loss"], m["parameters"], m["widths"]))
    return pts


def metric_series(d, key):
    return [(m["step"], m[key]) for m in load_jsonl(d / "metrics.jsonl") if key in m]


def arm_mean(series_by_seed):
    """Average validation loss across seeds by exact step."""
    steps = sorted({p[0] for pts in series_by_seed.values() for p in pts})
    mean = []
    for step in steps:
        vals = [pts[0] for pts in series_by_seed.values() if pts and pts[0][0] == step]
        if vals:
            mean.append((step, sum(v[3] for v in vals) / len(vals),
                         sum(v[1] for v in vals) / len(vals), sum(v[2] for v in vals) / len(vals)))
    return mean


def plot_val_curves(roots_by_task, out, xkey, fname, title, xlabel):
    fig, ax = plt.subplots(figsize=(8, 5))
    for task, root in roots_by_task.items():
        seeds = run_dirs(root, task)
        if not seeds:
            continue
        seed_ids = sorted(seeds)
        for arm in ARMS:
            per_seed = []
            for sid in seed_ids:
                d = seeds[sid].get(arm)
                if d is None:
                    continue
                pts = val_series(d)
                if pts:
                    per_seed.append(pts)
            if not per_seed:
                continue
            col = COLORS[arm]
            for pts in per_seed:
                xs = [p[1] / 1e6 if xkey == 1 else p[2] for p in pts]
                ys = [p[3] for p in pts]
                ax.plot(xs, ys, color=col, alpha=0.25, linewidth=0.8)
            mean = arm_mean({str(i): v for i, v in enumerate(per_seed)})
            xs = [p[1] / 1e6 if xkey == 1 else p[2] for p in mean]
            ys = [p[3] for p in mean]
            ax.plot(xs, ys, color=col, linewidth=2.2, label=f"{arm} (mean of {len(per_seed)})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("validation loss (nats/token)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def plot_growth(d_by_seed, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for sid, d in sorted(d_by_seed.items()):
        pts = metric_series(d, "parameters")
        if not pts:
            continue
        ax1.plot([p[0] for p in pts], [p[1] / 1e3 for p in pts], linewidth=1.2, label=f"seed {sid}")
        events = load_jsonl(d / "events.jsonl")
        for e in events:
            ax1.plot(e["step"], e["parameters"] / 1e3, "o", color="k", markersize=3)
    ax1.set_xlabel("step")
    ax1.set_ylabel("parameters (thousands)")
    ax1.set_title("Adaptive: parameter count (dots = neuron splits)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    sid = sorted(d_by_seed)[0]
    d = d_by_seed[sid]
    pts = metric_series(d, "widths")
    if pts:
        steps = [p[0] for p in pts]
        for block in range(len(pts[0][1])):
            ax2.step(steps, [p[1][block] for p in pts], where="post", linewidth=1.4, label=f"block {block}")
        events = load_jsonl(d / "events.jsonl")
        for e in events:
            ax2.axvline(e["step"], color="grey", alpha=0.35, linewidth=0.8)
            ax2.plot(e["step"], e["after"][e["layer"]], "v", color="k", markersize=5)
        ax2.axhline(128, color="red", linestyle="--", linewidth=1, label="cap 128")
    ax2.set_xlabel("step")
    ax2.set_ylabel("FFN width")
    ax2.set_title(f"Per-block widths, seed {sid} (dots = splits, dashed = cap)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig3_growth_vs_steps.png", dpi=150)
    plt.close(fig)


def plot_pressure(d, out, fname, title):
    """Per-layer max dispersion score vs step, with selected parents marked."""
    decisions = load_jsonl(d / "decisions.jsonl")
    events = load_jsonl(d / "events.jsonl")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if decisions:
        steps = [x["step"] for x in decisions]
        layers = sorted({int(k.split(":")[0]) for x in decisions for k in x["neurons"]})
        for layer in layers:
            vals = [max(x["neurons"][f"{layer}:{n}"]["score"] for n in range(32)
                        if f"{layer}:{n}" in x["neurons"]) if any(f"{layer}:{n}" in x["neurons"] for n in range(200)) else None
                    for x in decisions]
            # widths change over time; derive neuron count per layer from the record itself
            vals = []
            for x in decisions:
                keys = [k for k in x["neurons"] if k.startswith(f"{layer}:")]
                vals.append(max(x["neurons"][k]["score"] for k in keys) if keys else None)
            ax.plot(steps, vals, linewidth=1.2, label=f"block {layer} max")
        ax.axhline(0.8, color="red", linestyle="--", linewidth=1, label="threshold 0.8")
        for e in events:
            ax.axvline(e["step"], color="grey", alpha=0.4, linewidth=0.8)
            ax.plot(e["step"], e["score"], "o", color="k", markersize=5)
    ax.set_xlabel("step")
    ax.set_ylabel("pressure score (EMA dispersion, per-neuron max)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def plot_birth_effects(d, out):
    """Specialization delta norms and post-specialization logit drift around births."""
    specs = load_jsonl(d / "specialization.jsonl")
    events = load_jsonl(d / "events.jsonl")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    if specs:
        steps = [s["step"] for s in specs]
        deltas = [c["delta_norm"] for s in specs for c in s["changes"]]
        ax1.plot(steps, deltas, "o", markersize=3, color="#d62728")
        ax1.set_xlabel("step (specialization applied)")
        ax1.set_ylabel("specialization delta norm")
        ax1.set_title("Delayed symmetry breaking (one step after birth)")
        ax1.grid(alpha=0.3)
    drifts = [(e["step"], e.get("max_logit_drift", 0.0)) for e in events]
    if drifts:
        ax2.plot([p[0] for p in drifts], [p[1] for p in drifts], "o", markersize=3, color="#17becf")
        ax2.set_xlabel("step (split birth)")
        ax2.set_ylabel("max |logit drift| at birth (BF16)")
        ax2.set_title("Birth function preservation (BF16 diagnostic)")
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig5_birth_effects.png", dpi=150)
    plt.close(fig)


def plot_noise(noise_root, out):
    seeds = run_dirs(noise_root, "noise")
    if not seeds:
        return
    sid = sorted(seeds)[0]
    d = seeds[sid].get("adaptive")
    if d:
        plot_pressure(d, out, "fig4b_pressure_noise.png",
                      f"Pressure scores on noise task (seed {sid}): no predictive signal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="runs/neuron-core")
    ap.add_argument("--noise", default="runs/neuron-noise")
    ap.add_argument("--out", default="reports/neuron-lineage/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    plot_val_curves({"tinystories": a.core}, out, 1, "fig1_val_vs_tokens.png",
                    "Neuron-lineage core: validation loss vs processed tokens (thin = per seed)",
                    "processed tokens (millions)")
    plot_val_curves({"tinystories": a.core}, out, 2, "fig2_val_vs_time.png",
                    "Neuron-lineage core: validation loss vs wall time (includes split/specialization overhead)",
                    "elapsed seconds on RTX 5090")

    core = run_dirs(a.core, "tinystories")
    adaptive = {sid: seeds["adaptive"] for sid, seeds in core.items() if "adaptive" in seeds}
    if adaptive:
        plot_growth(adaptive, out)
        d_first = adaptive[sorted(adaptive)[0]]
        plot_pressure(d_first, out, "fig4a_pressure_core.png",
                      f"Pressure scores and split decisions (seed {sorted(adaptive)[0]}): trigger fires on nearly every check")
        plot_birth_effects(d_first, out)

    plot_noise(a.noise, out)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()