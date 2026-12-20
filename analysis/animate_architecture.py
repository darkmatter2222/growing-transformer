"""Animate the FFN architecture as it grows during a lineage (neuron-splitting) run.

Reads the *real* recorded split events (``events.jsonl``) and metrics from a core run
and renders a two-panel animation:

  * top panel  - a schematic of the transformer: a fixed-width residual trunk with the
                 four FFN blocks rising from it. Each block is drawn as a column whose
                 height is its live hidden width; the block that just split is highlighted.
  * bottom panel - FFN width vs training step for all four blocks, revealed progressively,
                 with a marker for every split event and a moving "now" line.

Every width, step, split count and parameter count comes from the run's own logs; nothing
is simulated. Output: a sequence of PNG frames, assembled into a GIF and an MP4.

Usage:
    python analysis/animate_architecture.py \
        --run runs/neuron-core/tinystories/s211/adaptive \
        --out reports/neuron-lineage/architecture_growth
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# ----------------------------------------------------------------------------- visuals
BG = "#0e1320"          # dark navy background
PANEL = "#141b2d"       # slightly lighter panel
TEXT = "#e8ecf5"        # near-white text
MUTED = "#8b93a7"       # muted grey text
GRID = "#2a3350"        # gridlines
BLOCK_COLORS = ["#4f83d1", "#e08a43", "#4fae7a", "#d15b5b"]
HIGHLIGHT = "#f2c14e"   # gold highlight for the block that just split
CAP_COLOR = "#6b7490"


def load_run(run: Path):
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads((run / "summary.json").read_text())
    config = json.loads((run / "config.json").read_text())
    metrics0 = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    return events, summary, config, metrics0


def build_frames(events, metrics0):
    init_widths = list(events[0]["before"])
    frames = [
        dict(step=0, widths=init_widths, splits=0,
             params=metrics0["parameters"], highlight=None)
    ]
    for i, ev in enumerate(events):
        frames.append(dict(step=ev["step"], widths=list(ev["after"]), splits=i + 1,
                           params=ev["parameters"], highlight=ev["layer"]))
    return frames


def block_progressive_points(events, init_widths, layer, upto_step):
    """(step, width) step-function points for one block, revealed up to `upto_step`."""
    pts = [(0, init_widths[layer])]
    for ev in events:
        if ev["layer"] == layer and ev["step"] <= upto_step:
            pts.append((ev["step"], ev["after"][layer]))
    if pts[-1][0] < upto_step:
        pts.append((upto_step, pts[-1][1]))
    return pts


def draw_frame(ax_net, ax_chart, state, events, init_widths, config, y_max):
    step = state["step"]
    widths = state["widths"]
    highlight = state["highlight"]
    ax_net.clear()
    ax_chart.clear()

    # ---------------- top panel: the growing network ----------------
    ax_net.set_facecolor(PANEL)
    ax_net.set_xlim(-0.7, 3.7)
    ax_net.set_ylim(-14, y_max)
    ax_net.set_xticks([])
    ax_net.set_yticks([])
    for spine in ax_net.spines.values():
        spine.set_visible(False)

    bar_w = 0.42
    tick_every = 8  # faint horizontal ticks ~ neurons
    BASE = -5.0     # top of the residual trunk: FFN blocks grow up from here

    # residual trunk (fixed width) - the network backbone the blocks attach to
    trunk = FancyBboxPatch((-0.55, BASE - 6), 4.1, 6,
                          boxstyle="round,pad=0.02,rounding_size=1.5",
                          linewidth=0, facecolor="#1d2740", edgecolor="none")
    ax_net.add_patch(trunk)
    ax_net.text(1.5, BASE - 3, "residual stream  (fixed width, does not grow)",
                ha="center", va="center", color=MUTED, fontsize=9)

    for b in range(4):
        x = b
        w = widths[b]
        is_hl = (highlight == b)
        face = BLOCK_COLORS[b]
        # subtle glow behind the highlighted block
        if is_hl:
            glow = Rectangle((x - bar_w / 2 - 0.05, BASE), bar_w + 0.10, w + 1.5,
                             linewidth=0, facecolor=HIGHLIGHT, alpha=0.18, zorder=1)
            ax_net.add_patch(glow)
        bar = Rectangle((x - bar_w / 2, BASE), bar_w, w,
                        linewidth=2.2 if is_hl else 0,
                        edgecolor=HIGHLIGHT if is_hl else "none",
                        facecolor=face, alpha=0.95, zorder=2)
        ax_net.add_patch(bar)
        # faint neuron ticks
        for t in range(tick_every, w, tick_every):
            ax_net.plot([x - bar_w / 2 + 0.03, x + bar_w / 2 - 0.03], [BASE + t, BASE + t],
                        color=BG, alpha=0.25, linewidth=0.7, zorder=3)
        # width label on top
        ax_net.text(x, BASE + w + 2, str(w), ha="center", va="bottom",
                    color=HIGHLIGHT if is_hl else TEXT,
                    fontsize=11 if is_hl else 10,
                    fontweight="bold" if is_hl else "normal", zorder=4)
        if is_hl:
            ax_net.text(x, BASE + w + 8, "+1 neuron", ha="center", va="bottom",
                        color=HIGHLIGHT, fontsize=8.5, zorder=4)
        # block label below the trunk, aligned under each bar
        ax_net.text(x, BASE - 7.5, f"block {b}", ha="center", va="top",
                    color=MUTED, fontsize=8.5, zorder=4)

    # live counters
    total = sum(widths)
    ax_net.text(0.5, y_max - 2,
                f"step {step:>4}/{config['steps']}    live neurons {total:>3}    "
                f"splits {state['splits']:>3}    params {state['params']:,}",
                ha="left", va="top", color=TEXT, fontsize=10.5, family="monospace",
                zorder=5)
    ax_net.text(0.5, y_max - 7.5, f"widths  [{', '.join(str(w) for w in widths)}]",
                ha="left", va="top", color=MUTED, fontsize=9.5, family="monospace", zorder=5)

    # ---------------- bottom panel: width vs training step ----------------
    ax_chart.set_facecolor(PANEL)
    ax_chart.set_xlim(0, config["steps"])
    ax_chart.set_ylim(0, y_max + 6)
    ax_chart.grid(True, color=GRID, linewidth=0.6, alpha=0.6)
    ax_chart.tick_params(colors=MUTED, labelcolor=MUTED)
    for spine in ax_chart.spines.values():
        spine.set_color(GRID)
    ax_chart.set_xlabel("training step", color=MUTED, fontsize=9)
    ax_chart.set_ylabel("FFN width (neurons)", color=MUTED, fontsize=9)

    # cap line
    cap = config.get("max_width")
    if cap:
        ax_chart.axhline(cap, color=CAP_COLOR, linestyle="--", linewidth=1, alpha=0.7)
        ax_chart.text(config["steps"] * 0.995, cap + 1.5, f"max_width cap {cap}",
                      ha="right", va="bottom", color=CAP_COLOR, fontsize=8)

    # progressive width curves
    for b in range(4):
        pts = block_progressive_points(events, init_widths, b, step)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax_chart.plot(xs, ys, drawstyle="steps-post", color=BLOCK_COLORS[b],
                      linewidth=1.8, label=f"block {b}", zorder=3)

    # split markers accumulated so far
    for ev in events:
        if ev["step"] <= step:
            ax_chart.plot(ev["step"], ev["after"][ev["layer"]], "o",
                          color=BLOCK_COLORS[ev["layer"]], markersize=3.2,
                          alpha=0.55, zorder=4)

    # moving "now" line
    ax_chart.axvline(step, color=TEXT, linewidth=1.2, alpha=0.75, zorder=5)
    ax_chart.text(step, y_max + 4.5, f"step {step}", ha="center", va="bottom",
                  color=TEXT, fontsize=8.5)

    ax_chart.legend(loc="upper left", fontsize=8, frameon=False,
                    labelcolor=TEXT, ncols=4)


def render(run: Path, out: Path, preview=None):
    events, summary, config, metrics0 = load_run(run)
    init_widths = list(events[0]["before"])
    frames = build_frames(events, metrics0)
    y_max = max(max(summary["widths"]), config.get("max_width", 0), 40) + 8

    if preview:
        targets = sorted(set(preview))
        out.mkdir(parents=True, exist_ok=True)
        for idx in targets:
            idx = min(idx, len(frames) - 1)
            fig = plt.figure(figsize=(11, 7.5), dpi=110, facecolor=BG)
            gs = fig.add_gridspec(2, 1, height_ratios=[3, 2], hspace=0.32,
                                  left=0.06, right=0.97, top=0.90, bottom=0.09)
            ax_net = fig.add_subplot(gs[0])
            ax_chart = fig.add_subplot(gs[1])
            fig.suptitle("Individual-neuron splitting grows the FFN blocks "
                         f"({run.parts[-3]}/{run.parts[-2]}/{run.parts[-1]})",
                         color=TEXT, fontsize=13)
            draw_frame(ax_net, ax_chart, frames[idx], events, init_widths, config, y_max)
            path = out / f"frame_{idx:04d}.png"
            fig.savefig(path, facecolor=BG)
            plt.close(fig)
            print(f"preview frame {idx} -> {path}")
        return

    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx, state in enumerate(frames):
        fig = plt.figure(figsize=(11, 7.5), dpi=110, facecolor=BG)
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 2], hspace=0.32,
                              left=0.06, right=0.97, top=0.90, bottom=0.09)
        ax_net = fig.add_subplot(gs[0])
        ax_chart = fig.add_subplot(gs[1])
        fig.suptitle("Individual-neuron splitting grows the FFN blocks "
                     f"({run.parts[-3]}/{run.parts[-2]}/{run.parts[-1]})",
                     color=TEXT, fontsize=13)
        draw_frame(ax_net, ax_chart, state, events, init_widths, config, y_max)
        fig.savefig(frames_dir / f"frame_{idx:04d}.png", facecolor=BG)
        plt.close(fig)
        if idx % 40 == 0:
            print(f"rendered {idx}/{len(frames)}")
    print(f"rendered {len(frames)} frames -> {frames_dir}")


def assemble(out: Path, fps=12):
    frames_dir = out / "frames"
    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        raise SystemExit("no frames found")

    # ---- GIF (per-frame durations: hold the start and the end) ----
    from PIL import Image
    imgs = [Image.open(p).convert("RGB") for p in frames]
    durations = []
    for i in range(len(imgs)):
        if i == 0:
            durations.append(1200)      # hold the initial architecture ~1.2 s
        elif i == len(imgs) - 1:
            durations.append(1500)      # hold the final architecture ~1.5 s
        else:
            durations.append(70)        # ~14 fps through the growth
    gif_path = out.with_suffix(".gif")
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, optimize=True)
    print(f"GIF -> {gif_path}  ({gif_path.stat().st_size/1e6:.1f} MB, {len(imgs)} frames)")

    # ---- MP4 (constant fps, crisp) - image2 pattern demuxer ----
    mp4_path = out.with_suffix(".mp4")
    cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-start_number", "0",
           "-i", str(frames_dir / "frame_%04d.png"),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
           "-c:v", "libx264", "-preset", "medium",
           "-crf", "20", str(mp4_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        raise SystemExit("ffmpeg failed")
    print(f"MP4 -> {mp4_path}  ({mp4_path.stat().st_size/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/neuron-core/tinystories/s211/adaptive")
    ap.add_argument("--out", default="reports/neuron-lineage/architecture_growth")
    ap.add_argument("--preview", nargs="*", type=int, default=None,
                    help="render only these frame indices (for inspection)")
    ap.add_argument("--assemble", action="store_true", help="build GIF+MP4 from existing frames")
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    if args.assemble:
        assemble(out, fps=args.fps)
        return
    render(Path(args.run), out, preview=args.preview)


if __name__ == "__main__":
    main()