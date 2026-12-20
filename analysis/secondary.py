"""Secondary campaign analysis: growth events, time-to-target, matched-token contrasts.

Read-only over run artifacts; never retrains or modifies runs. Complements
growlab.report (which owns the primary H1/H3 test-split verdicts).

Usage:
  python analysis/secondary.py --root runs/core --target 2.60 --out analysis/secondary.json
"""
import argparse
import csv
import json
from pathlib import Path


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def val_series(root):
    series = []
    for m in load_jsonl(root / "metrics.jsonl"):
        if "validation" in m:
            series.append({"step": m["step"], "processed_tokens": m["processed_tokens"],
                           "elapsed_seconds": m["elapsed_seconds"], "loss": m["validation"]["loss"],
                           "parameters": m["parameters"], "widths": m["widths"]})
    return series


def time_to_target(series, target):
    for point in series:
        if point["loss"] <= target:
            return point
    return None


def growth_stats(events, max_width, max_parameters):
    if not events:
        return {"events": 0, "first_step": None, "last_step": None, "cap_hits": 0,
                "max_logit_drift": None, "total_amount": 0, "params_at_cap": False}
    cap_hits = sum(1 for e in events if e["after"][e["layer"]] >= max_width)
    return {"events": len(events), "first_step": events[0]["step"], "last_step": events[-1]["step"],
            "cap_hits": cap_hits, "max_logit_drift": max(e["max_logit_drift"] for e in events),
            "total_amount": sum(e["amount"] for e in events),
            "params_at_cap": any(e["parameters"] >= max_parameters for e in events)}


def event_sequence(events):
    return [(e["step"], e["layer"], e["amount"]) for e in events]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--target", type=float, default=2.60, help="preregistered validation target (nats)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)

    runs = {}
    for summary_path in sorted(root.rglob("summary.json")):
        d = summary_path.parent
        runs[str(d.relative_to(root)).replace("\\", "/")] = {
            "summary": json.loads(summary_path.read_text()),
            "config": json.loads((d / "config.json").read_text()),
            "events": load_jsonl(d / "events.jsonl"),
            "val": val_series(d),
            "test": json.loads((d / "test.json").read_text()) if (d / "test.json").exists() else None,
        }

    growth_table, target_table = [], []
    for name, r in sorted(runs.items()):
        s, c = r["summary"], r["config"]
        gs = growth_stats(r["events"], c["max_width"], c["max_parameters"])
        growth_table.append({"run": name, "task": s["task"], "seed": s["seed"], "policy": s["policy"],
                             "status": s["status"], **gs})
        ttt = time_to_target(r["val"], a.target)
        target_table.append({"run": name, "task": s["task"], "seed": s["seed"], "policy": s["policy"],
                             "final_val_loss": r["val"][-1]["loss"] if r["val"] else None,
                             "reached_target": ttt is not None,
                             "target_step": ttt["step"] if ttt else None,
                             "target_elapsed_seconds": ttt["elapsed_seconds"] if ttt else None,
                             "target_processed_tokens": ttt["processed_tokens"] if ttt else None,
                             "test_loss": r["test"]["loss"] if r["test"] else None})

    # Per-seed paired contrasts (validation-based narrative; primary verdicts live in growlab.report).
    contrasts = {"H1_adaptive_minus_small": ("adaptive", "small"),
                 "H2_adaptive_minus_scheduled": ("adaptive", "scheduled"),
                 "H2_adaptive_minus_random": ("adaptive", "random"),
                 "H3_adaptive_minus_replay": ("adaptive", "replay"),
                 "H3_adaptive_minus_random_replay": ("adaptive", "random_replay"),
                 "H4_adaptive_minus_final_static": ("adaptive", "final_static"),
                 "capacity_adaptive_minus_large": ("adaptive", "large")}
    paired = {k: [] for k in contrasts}
    h3_match = []
    for name, r in sorted(runs.items()):
        s, c = r["summary"], r["config"]
        if s["task"] != "tinystories" or not name.endswith("/adaptive") or s["status"] != "completed":
            continue
        base = name.rsplit("/", 1)[0]
        for label, (treat, control) in contrasts.items():
            other = f"{base}/{control}"
            if other not in runs:
                continue
            o = runs[other]
            if o["summary"]["status"] != "completed":
                continue
            if r["val"] and o["val"] and r["val"][-1]["step"] == o["val"][-1]["step"]:
                paired[label].append({"seed": s["seed"], "run": name,
                                      "improvement_nats": o["val"][-1]["loss"] - r["val"][-1]["loss"],
                                      "control_val_loss": o["val"][-1]["loss"],
                                      "treatment_val_loss": r["val"][-1]["loss"],
                                      "elapsed_seconds": r["summary"]["elapsed_seconds"],
                                      "control_elapsed_seconds": o["summary"]["elapsed_seconds"]})
        # H3 replay identity: same event times/amounts (layers may differ for random_replay).
        for control in ("replay", "random_replay"):
            other = f"{base}/{control}"
            if other not in runs:
                continue
            o = runs[other]
            treat_seq = [(e["step"], e["amount"]) for e in r["events"]]
            other_seq = [(e["step"], e["amount"]) for e in o["events"]]
            h3_match.append({"seed": s["seed"], "control": control,
                             "same_times_amounts": treat_seq == other_seq,
                             "treat_events": len(treat_seq), "control_events": len(other_seq),
                             "treat_parameter_tokens": r["summary"]["parameter_tokens"],
                             "control_parameter_tokens": o["summary"]["parameter_tokens"],
                             "parameter_tokens_equal": r["summary"]["parameter_tokens"] == o["summary"]["parameter_tokens"]})

    summary_rows = []
    for label, values in paired.items():
        if values:
            diffs = [v["improvement_nats"] for v in values]
            summary_rows.append({"contrast": label, "n_seeds": len(diffs),
                                 "mean_improvement_nats": sum(diffs) / len(diffs),
                                 "min": min(diffs), "max": max(diffs),
                                 "per_seed": {str(v["seed"]): round(v["improvement_nats"], 4) for v in values}})

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"target": a.target, "growth": growth_table, "time_to_target": target_table,
                               "paired_validation": summary_rows, "h3_replay_identity": h3_match}, indent=2) + "\n")
    with (out.with_suffix(".growth.csv")).open("w", newline="") as f:
        if growth_table:
            w = csv.DictWriter(f, fieldnames=list(growth_table[0]))
            w.writeheader()
            w.writerows(growth_table)
    with (out.with_suffix(".targets.csv")).open("w", newline="") as f:
        if target_table:
            w = csv.DictWriter(f, fieldnames=list(target_table[0]))
            w.writeheader()
            w.writerows(target_table)
    print(f"Wrote {out} (+ growth/targets CSVs); {len(runs)} runs analyzed")


if __name__ == "__main__":
    main()