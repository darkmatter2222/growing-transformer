"""Campaign figures for FINAL_REPORT.md. Read-only over run artifacts; never retrains.

Usage:
  python analysis/plot_campaign.py --core runs/core --neg runs/negative-controls \
      --recall runs/extended-recall --out reports/tinystories-growth/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ["small", "adaptive", "scheduled", "random", "large", "replay", "random_replay", "final_static"]
COLORS = {"small": "#7f7f7f", "adaptive": "#d62728", "scheduled": "#17becf", "random": "#ff7f0e",
          "large": "#1f3a5f", "replay": "#9467bd", "random_replay": "#e377c2", "final_static": "#2ca02c"}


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
    """Average validation loss across seeds by nearest step grid."""
    steps = sorted({p[0] for pts in series_by_seed.values() for p in pts})
    mean = []
    for step in steps:
        vals = []
        for pts in series_by_seed.values():
            near = [p for p in pts if p[0] == step]
            if near:
                vals.append(near[0])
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
        ax1.plot([p[0] for p in pts], [p[1] / 1e6 for p in pts], linewidth=1.2, label=f"seed {sid}")
        events = load_jsonl(d / "events.jsonl")
        for e in events:
            ax1.plot(e["step"], e["parameters"] / 1e6, "o", color="k", markersize=3)
    ax1.set_xlabel("step")
    ax1.set_ylabel("parameters (millions)")
    ax1.set_title("Adaptive: parameter count (dots = growth events)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # Per-block widths for the first completed seed.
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
    ax2.set_xlabel("step")
    ax2.set_ylabel("FFN width")
    ax2.set_title(f"Per-block widths, seed {sid} (dots = growth events)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig3_growth_vs_steps.png", dpi=150)
    plt.close(fig)


def plot_pressure(d, out, fname, title):
    decisions = load_jsonl(d / "decisions.jsonl")
    events = load_jsonl(d / "events.jsonl")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if decisions:
        steps = [x["step"] for x in decisions]
        nb = len(decisions[0]["scores"])
        for block in range(nb):
            ax.plot(steps, [x["scores"][block] for x in decisions], linewidth=1.2, label=f"block {block}")
        ax.axhline(0.8, color="red", linestyle="--", linewidth=1, label="threshold 0.8")
        for e in events:
            ax.axvline(e["step"], color="grey", alpha=0.4, linewidth=0.8)
            ax.plot(e["step"], e["score"], "o", color="k", markersize=5)
    ax.set_xlabel("step")
    ax.set_ylabel("pressure score (EMA dispersion)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def plot_post_growth(d, out):
    grad = metric_series(d, "gradient_norm")
    val = val_series(d)
    events = load_jsonl(d / "events.jsonl")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    if grad:
        ax1.plot([p[0] for p in grad], [p[1] for p in grad], linewidth=1)
        for e in events:
            ax1.axvline(e["step"], color="red", alpha=0.4, linewidth=0.8)
    ax1.set_xlabel("step")
    ax1.set_ylabel("gradient norm (clipped at 1.0)")
    ax1.set_title("Gradient norm (red = growth events)")
    ax1.grid(alpha=0.3)
    if val:
        ax2.plot([p[0] for p in val], [p[3] for p in val], linewidth=1.4)
        for e in events:
            ax2.axvline(e["step"], color="red", alpha=0.4, linewidth=0.8)
    ax2.set_xlabel("step")
    ax2.set_ylabel("validation loss")
    drifts = [e["max_logit_drift"] for e in events]
    ax2.set_title(f"Validation loss around events (max logit drift = {max(drifts) if drifts else 'n/a'})")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig5_post_growth.png", dpi=150)
    plt.close(fig)


def plot_recall(out):
    base = Path("runs/extended-recall/recall/s17")
    if not base.exists():
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = False
    for arm, col, ls in [("adaptive", "#7f7f7f", "-"), ("shift_adaptive", "#d62728", "-"),
                         ("shift_fixed", "#1f3a5f", "--")]:
        d = base / arm
        if not (d / "metrics.jsonl").exists():
            continue
        pts = val_series(d)
        if pts:
            ax.plot([p[0] for p in pts], [p[3] for p in pts], color=col, linestyle=ls, linewidth=1.8, label=arm)
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.axvline(600, color="grey", linestyle=":", linewidth=1.2)
    ax.text(610, ax.get_ylim()[1] * 0.95, "distribution shift\n(8 → 16 pairs)", fontsize=8)
    ax.set_xlabel("step")
    ax.set_ylabel("validation loss (nats/token)")
    ax.set_title("H7: recall retention under distribution shift (seed 17)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig6_recall_shift.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="runs/core")
    ap.add_argument("--neg", default="runs/negative-controls")
    ap.add_argument("--recall", default="runs/extended-recall")
    ap.add_argument("--out", default="reports/tinystories-growth/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    plot_val_curves({"tinystories": a.core}, out, 1, "fig1_val_vs_tokens.png",
                    "TinyStories core: validation loss vs processed tokens (thin = per seed)",
                    "processed tokens (millions)")
    plot_val_curves({"tinystories": a.core}, out, 2, "fig2_val_vs_time.png",
                    "TinyStories core: validation loss vs wall time (includes growth overhead)",
                    "elapsed seconds on RTX 5090")

    core = run_dirs(a.core, "tinystories")
    adaptive = {sid: seeds["adaptive"] for sid, seeds in core.items() if "adaptive" in seeds}
    if adaptive:
        plot_growth(adaptive, out)
        d109 = adaptive[sorted(adaptive)[0]]
        plot_pressure(d109, out, "fig4a_pressure_core.png", "Pressure scores and growth decisions (TinyStories, seed 109)")
        plot_post_growth(d109, out)

    neg = run_dirs(a.neg, "noise")
    if neg:
        sid = sorted(neg)[0]
        d = neg[sid].get("adaptive")
        if d:
            plot_pressure(d, out, "fig4b_pressure_noise.png",
                          f"Pressure scores on noise task (seed {sid}): no predictive signal")

    plot_recall(out)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()