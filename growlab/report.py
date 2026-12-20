"""Evidence tables, paired bootstrap intervals and conservative hypothesis verdicts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def paired_interval(differences):
    d = np.asarray(differences, dtype=float)
    if len(d) < 2:
        return None
    rng = np.random.default_rng(20261220)
    draws = rng.choice(d, size=(10000, len(d)), replace=True).mean(1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def verdict(differences, final_test, minimum_effect=0.02):
    interval = paired_interval(differences)
    if len(differences) < 5 or not final_test:
        return "INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing", interval
    if interval[0] > minimum_effect:
        return "SUPPORTED on this benchmark/budget", interval
    if interval[1] < minimum_effect:
        return "NOT SUPPORTED at the preregistered practical-effect threshold", interval
    return "INCONCLUSIVE: interval crosses practical-effect threshold", interval


def build(root):
    root = Path(root)
    rows, records = [], {}
    for path in sorted(root.rglob("summary.json")):
        s = json.loads(path.read_text())
        c = json.loads((path.parent / "config.json").read_text())
        test = json.loads((path.parent / "test.json").read_text()) if (path.parent / "test.json").exists() else None
        if test and test.get("step") != s["step"]:
            test = None  # stale finalization never supports a changed checkpoint
        name = str(path.parent.relative_to(root)).replace("\\", "/")
        row = {"run": name, "task": s["task"], "seed": s["seed"], "status": s["status"], "policy": s["policy"],
               "validation_loss": s["validation"]["loss"], "validation_accuracy": s["validation"]["accuracy"],
               "test_loss": test["loss"] if test else None, "parameters": s["parameters"],
               "processed_tokens": s["processed_tokens"], "parameter_tokens": s["parameter_tokens"],
               "elapsed_seconds": s["elapsed_seconds"], "widths": str(s["widths"])}
        rows.append(row)
        records[name] = (s, c, test)
    with (root / "results.csv").open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Growing-transformer experiment report", "", "Generated from measured run artifacts. Missing, interrupted and failed runs are not successes.", "",
             "| Run | Status | Validation loss | Test loss | Parameters | Seconds | Widths |", "|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        test_text = f"{r['test_loss']:.4f}" if r["test_loss"] is not None else "not evaluated"
        lines.append(f"| {r['run']} | {r['status']} | {r['validation_loss']:.4f} | {test_text} | {r['parameters']} | {r['elapsed_seconds']:.1f} | {r['widths']} |")
    lines += ["", "## Hypotheses", "", "Primary practical effect: 0.02 nats/token lower loss. Paired seed bootstrap, 10,000 resamples, 95% interval; at least five seeds and frozen test results for a supported verdict. These intervals do not correct exploratory multiple comparisons.", ""]
    hypotheses = []
    for task in sorted({r["task"] for r in rows}):
        for hid, baseline, description in [("H1", "small", "Online growth improves final quality over the fixed seed architecture"),
                                           ("H3", "random_replay", "Chosen growth locations improve quality over budget-matched random locations")]:
            diffs, final, excluded, seen_seeds = [], True, [], set()
            for name, (s, c, t) in records.items():
                if c["task"] != task or not name.endswith("/adaptive") or c.get("architecture", "dense") != "dense":
                    continue
                other = name.rsplit("/", 1)[0] + "/" + baseline
                if other not in records:
                    continue
                bs, bc, bt = records[other]
                if bc.get("architecture", "dense") != "dense":
                    continue
                keys = ["task", "seed", "seq_len", "vocab", "layers", "dim", "heads", "steps", "lr", "lr_warmup", "batch", "accumulation", "precision", "data_dir", "shift_at"]
                comparable = all(c[k] == bc[k] for k in keys) and s["status"] == bs["status"] == "completed" and s["processed_tokens"] == bs["processed_tokens"]
                if hid == "H3":
                    comparable = comparable and s["parameter_tokens"] == bs["parameter_tokens"]
                if task == "tinystories":
                    left, right = root / name / "data_manifest.json", root / other / "data_manifest.json"
                    comparable = comparable and left.exists() and right.exists() and json.loads(left.read_text()) == json.loads(right.read_text())
                if c["seed"] in seen_seeds:
                    comparable = False
                if not comparable:
                    excluded.append(name)
                    continue
                seen_seeds.add(c["seed"])
                final = final and t is not None and bt is not None
                # Never mix validation and test measurements within a contrast.
                diffs.append((bs["validation"]["loss"] - s["validation"]["loss"], bt["loss"] - t["loss"] if bt and t else None))
            values = [d[1] if final else d[0] for d in diffs]
            status, interval = verdict(values, final)
            if task == "noise":
                status = "NEGATIVE CONTROL: inspect H6; predictive growth gains are not expected"
            result = {"id": hid, "task": task, "description": description, "status": status, "n": len(values),
                      "mean_loss_improvement": float(np.mean(values)) if values else None,
                      "ci95": interval, "split": "test" if final and values else "validation", "excluded": excluded}
            hypotheses.append(result)
            lines += [f"- **{hid} / {task}: {status}.** {description}. Paired seeds={len(values)}, improvement={result['mean_loss_improvement']}, CI={interval}."]
    lines += ["", "- **H0 (capacity bottleneck): INCONCLUSIVE until pilot learning curves and learning-rate controls are reviewed.** A larger model winning at one budget does not prove saturation.",
              "- **H2 (adaptive vs scheduled growth efficiency): requires matching measured compute/time and reporting growth-monitor overhead.**",
              "- **H4 (grow vs final architecture from scratch): requires time-to-target/compute-matched curves; final token-matched loss is insufficient.**",
              "- **H5 (initialization/optimizer stability): use unit tests, logit drift, gradient and loss spikes, plus initializer ablations.**",
              "- **H6 (noise specificity): inspect noise runs for growth without predictive improvement; conflict may reflect irreducible noise.**",
              "- **H7 (distribution shift): compare original and shifted validation after shift, against fixed and scheduled baselines.**",
              "- **H8 (robustness): threshold, cadence, increment, seed and probe-budget sensitivity remain exploratory until independently confirmed.**", "",
              "## Interpretation limits", "", "Parameter-tokens are a cost proxy, NOT measured FLOPs. Throughput includes growth on event steps; total elapsed includes evaluation/checkpoint overhead. Compare the same device, precision, batch and data. No infinite-growth, biological-equivalence or general intelligence claim follows from these results.", "",
              "Finish the narrative with FINAL_REPORT_TEMPLATE.md. Explain every deferred/failed hypothesis, exact budgets, negative results, and next experiment."]
    (root / "hypotheses.json").write_text(json.dumps(hypotheses, indent=2) + "\n")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for task in sorted({r["task"] for r in rows}):
            fig, axes = plt.subplots(1, 3, figsize=(17, 5))
            for name, (s, c, _) in records.items():
                if s["task"] != task:
                    continue
                path = root / name / "metrics.jsonl"
                metrics = [json.loads(v) for v in path.read_text().splitlines()] if path.exists() else []
                val = [m for m in metrics if "validation" in m]
                axes[0].plot([m["processed_tokens"] for m in val], [m["validation"]["loss"] for m in val], label=name)
                axes[1].plot([m["elapsed_seconds"] for m in val], [m["validation"]["loss"] for m in val], label=name)
                axes[2].step([m["processed_tokens"] for m in metrics], [m["parameters"] for m in metrics], where="post", label=name)
            for ax, xlabel, ylabel in zip(axes, ["Processed tokens", "Elapsed seconds", "Processed tokens"], ["Validation loss", "Validation loss", "Parameters"]):
                ax.set(xlabel=xlabel, ylabel=ylabel)
                ax.grid(alpha=.2)
            axes[2].legend(fontsize=5, loc="upper left")
            fig.suptitle(task)
            fig.tight_layout()
            fig.savefig(root / f"{task}_curves.png", dpi=150)
            plt.close(fig)
    except ImportError:
        print("matplotlib unavailable; CSV/Markdown reports created, plots skipped")
    print(f"Report: {root / 'REPORT.md'}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    a = p.parse_args()
    build(a.root)


if __name__ == "__main__":
    main()

