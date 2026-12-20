"""Independent post-campaign analysis for the individual-neuron lineage campaign.

Reads run artifacts only; never modifies them. Mirrors growlab.report conventions:
paired bootstrap RNG seed 20261220, 10,000 resamples, 0.02-nat/token practical gate,
test split required for a SUPPORTED/NOT SUPPORTED verdict.

Usage:
    python -m analysis.neuron_campaign --root runs/neuron-core [--out analysis/neuron-core]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["small", "adaptive", "scheduled", "replay", "random_replay", "symmetric_replay", "final_static"]
REPLAY_ARMS = ["replay", "random_replay", "symmetric_replay"]
BOOTSTRAP_SEED = 20261220
RESAMPLES = 10000
GATE = 0.02


def records(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def load_run(folder):
    folder = Path(folder)
    run = {
        "folder": folder,
        "summary": json.loads((folder / "summary.json").read_text()),
        "config": json.loads((folder / "config.json").read_text()),
        "test": json.loads((folder / "test.json").read_text()) if (folder / "test.json").exists() else None,
        "events": records(folder / "events.jsonl"),
        "specialization": records(folder / "specialization.jsonl"),
        "decisions": records(folder / "decisions.jsonl"),
        "manifest": json.loads((folder / "data_manifest.json").read_text()) if (folder / "data_manifest.json").exists() else None,
    }
    if run["test"] and run["test"].get("step") != run["summary"]["step"]:
        run["test"] = None  # stale finalization never supports a changed checkpoint
    return run


def paired_interval(differences):
    d = np.asarray(differences, dtype=float)
    if len(d) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.choice(d, size=(RESAMPLES, len(d)), replace=True).mean(1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def verdict(differences, final_test, gate=GATE):
    interval = paired_interval(differences)
    if len(differences) < 5 or not final_test:
        return "INCONCLUSIVE: exploratory/insufficient independent seeds or final test missing", interval
    if interval[0] > gate:
        return "SUPPORTED on this benchmark/budget", interval
    if interval[1] < gate:
        return "NOT SUPPORTED at the preregistered practical-effect threshold", interval
    return "INCONCLUSIVE: interval crosses practical-effect threshold", interval


def loss_of(run, use_test):
    if use_test and run["test"]:
        return run["test"]["loss"]
    return run["summary"]["validation"]["loss"]


def growth_stats(run):
    s, events = run["summary"], run["events"]
    c = run["config"]
    stats = dict(
        splits=len(events),
        first_split_step=events[0]["step"] if events else None,
        last_split_step=events[-1]["step"] if events else None,
        final_widths=s["widths"],
        cap_blocks=[i for i, w in enumerate(s["widths"]) if w >= c["max_width"]],
        pending_final_birth=bool(events) and events[-1]["step"] == s["step"],
        specialized_children=sum(len(entry["changes"]) for entry in run["specialization"]),
        max_birth_drift=max([e["max_logit_drift"] for e in events], default=0.0),
        mean_birth_drift=float(np.mean([e["max_logit_drift"] for e in events])) if events else 0.0,
        sibling_distance=s["lineage"]["mean_sibling_input_distance"],
        live_neurons=s["lineage"]["live_neurons"],
        parameters=s["parameters"],
        max_parameters_seen=max([e["parameters"] for e in events], default=s["parameters"]),
    )
    per_layer = defaultdict(int)
    for e in events:
        per_layer[e["layer"]] += 1
    stats["splits_per_layer"] = dict(per_layer)
    deltas = [ch["delta_norm"] for entry in run["specialization"] for ch in entry["changes"]]
    stats["delta_norm_mean"] = float(np.mean(deltas)) if deltas else None
    stats["delta_norm_max"] = float(np.max(deltas)) if deltas else None
    return stats


def reconstruct_born(run):
    """born[(layer, id)] = birth step; initial neurons default to 0."""
    born = {}
    for e in run["events"]:
        for child in e["children"]:
            born[(e["layer"], child)] = e["step"]
    return born


def trigger_quality(run):
    """Whether the adaptive trigger selects high-disagreement neurons.

    The selected parent is retired before decisions.jsonl is written, so its score
    comes from events.jsonl (matched by step/layer/parent). The eligible pool is the
    remaining live neurons passing width/cooldown filters; percentiles/ranks compare
    the selected score against that pool (selected parent excluded from the pool).
    """
    c, decisions, events = run["config"], run["decisions"], run["events"]
    born = reconstruct_born(run)
    by_parent = {(e["step"], e["layer"], e["parent_id"]): e["score"] for e in events}
    checked, selected_steps, skipped, missing = 0, 0, 0, 0
    ranks, percentiles, selected_scores, pool_scores = [], [], [], []
    for d in decisions:
        checked += 1
        step, widths = d["step"], d["widths"]
        nodes = d["neurons"]
        pool = []
        for key, node in nodes.items():
            layer, neuron = key.split(":")
            layer, neuron = int(layer), int(neuron)
            if widths[layer] >= c["max_width"]:
                continue
            birth = born.get((layer, neuron), 0)
            if birth != 0 and step - birth < c["cooldown"]:
                continue
            pool.append(node["score"])
        if not d["selected"]:
            skipped += 1
            continue
        selected_steps += 1
        for sel in d["selected"]:
            score = by_parent.get((step, sel["layer"], sel["parent_id"]))
            if score is None:
                missing += 1
                continue
            selected_scores.append(score)
            pool_scores.extend(pool)
            ranks.append(1 + sum(1 for s in pool if s > score))
            percentiles.append(sum(1 for s in pool if s < score) / max(1, len(pool)))
    return {
        "checks": checked,
        "checks_with_selection": selected_steps,
        "checks_skipped_no_qualifying_neuron": skipped,
        "selection_rate": selected_steps / checked if checked else None,
        "selected_events_missing_from_log": missing,
        "selected_score_mean": float(np.mean(selected_scores)) if selected_scores else None,
        "eligible_pool_score_mean": float(np.mean(pool_scores)) if pool_scores else None,
        "selected_rank_among_pool_mean": float(np.mean(ranks)) if ranks else None,
        "selected_score_percentile_mean": float(np.mean(percentiles)) if percentiles else None,
        "selected_above_threshold_fraction": float(np.mean([s >= c["threshold"] for s in selected_scores])) if selected_scores else None,
    }


def contrast(seeds_runs, baseline, adaptive, use_test, require_param_tokens=True, require_birth_steps=True):
    """Paired differences baseline - adaptive; positive means adaptive is better."""
    diffs, excluded, tested_pairs = [], [], 0
    for seed in sorted(seeds_runs):
        runs = seeds_runs[seed]
        if adaptive not in runs or baseline not in runs:
            excluded.append((seed, "missing arm"))
            continue
        a, b = runs[adaptive], runs[baseline]
        if a["summary"]["status"] != "completed" or b["summary"]["status"] != "completed":
            excluded.append((seed, "incomplete"))
            continue
        if a["summary"]["processed_tokens"] != b["summary"]["processed_tokens"]:
            excluded.append((seed, "processed_tokens mismatch"))
            continue
        if require_param_tokens and a["summary"]["parameter_tokens"] != b["summary"]["parameter_tokens"]:
            excluded.append((seed, "parameter_tokens mismatch"))
            continue
        if require_birth_steps and [e["step"] for e in a["events"]] != [e["step"] for e in b["events"]]:
            excluded.append((seed, "birth steps mismatch"))
            continue
        if a["manifest"] is not None and b["manifest"] is not None and a["manifest"] != b["manifest"]:
            excluded.append((seed, "data manifest mismatch"))
            continue
        both_tested = use_test and a["test"] is not None and b["test"] is not None
        tested_pairs += int(both_tested)
        diffs.append(loss_of(b, both_tested) - loss_of(a, both_tested))
    final_test = use_test and len(diffs) > 0 and tested_pairs == len(diffs)
    status, interval = verdict(diffs, final_test)
    return {"baseline": baseline, "n": len(diffs), "differences": diffs, "mean": float(np.mean(diffs)) if diffs else None,
            "ci95": interval, "verdict": status, "excluded": excluded, "split": "test" if final_test and diffs else "validation"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--no-test", action="store_true", help="force validation-based contrasts")
    a = p.parse_args()
    root = Path(a.root)

    # Discover runs: <root>/<task>/s<seed>/<arm>
    seeds_runs = defaultdict(dict)
    task = None
    for summary_path in sorted(root.rglob("summary.json")):
        folder = summary_path.parent
        rel = folder.relative_to(root)
        parts = rel.parts  # e.g. ("tinystories", "s211", "adaptive")
        if len(parts) != 3:
            continue
        task = task or parts[0]
        seed = int(parts[1][1:])
        arm = parts[2]
        seeds_runs[seed][arm] = load_run(folder)

    out = {"root": str(root), "task": task, "seeds": sorted(seeds_runs), "integrity": {}, "contrasts": {}, "growth": {}, "trigger_quality": {}}

    # ---- integrity ----
    integrity = out["integrity"]
    statuses = {arm: defaultdict(int) for arm in ARMS}
    token_mismatches, manifest_mismatches = [], []
    manifests = set()
    for seed, runs in seeds_runs.items():
        for arm, run in runs.items():
            statuses[arm][run["summary"]["status"]] += 1
            if run["manifest"] is not None:
                manifests.add(json.dumps(run["manifest"], sort_keys=True))
            if run["summary"]["processed_tokens"] != 19660800:
                token_mismatches.append((seed, arm, run["summary"]["processed_tokens"]))
    integrity["statuses"] = {arm: dict(st) for arm, st in statuses.items() if st}
    integrity["unique_data_manifests"] = len(manifests)
    integrity["processed_token_mismatches"] = token_mismatches

    # birth-step and parameter-token matching across replay-family arms
    match_report = {}
    for seed, runs in seeds_runs.items():
        if "adaptive" not in runs:
            continue
        ad = runs["adaptive"]
        steps_ad = [e["step"] for e in ad["events"]]
        row = {"adaptive_splits": len(steps_ad)}
        for arm in REPLAY_ARMS:
            if arm not in runs:
                continue
            r = runs[arm]
            steps_r = [e["step"] for e in r["events"]]
            row[arm] = {
                "splits": len(steps_r),
                "birth_steps_match": steps_r == steps_ad,
                "parameter_tokens_match": r["summary"]["parameter_tokens"] == ad["summary"]["parameter_tokens"],
                "specialization_entries": len(r["specialization"]),
                "sibling_distance": r["summary"]["lineage"]["mean_sibling_input_distance"],
            }
            if arm == "random_replay":
                ad_triples = [(e["step"], e["layer"], e["parent_id"]) for e in ad["events"]]
                r_triples = [(e["step"], e["layer"], e["parent_id"]) for e in r["events"]]
                matches = sum(1 for x, y in zip(ad_triples, r_triples) if x == y)
                row[arm]["parent_overlap_with_adaptive"] = matches / len(ad_triples) if ad_triples else None
        match_report[seed] = row
    integrity["replay_matching"] = match_report

    # ---- contrasts ----
    use_test = not a.no_test
    out["contrasts"] = {
        "N1_small": contrast(seeds_runs, "small", "adaptive", use_test, require_param_tokens=False, require_birth_steps=False),
        "N2_random_replay": contrast(seeds_runs, "random_replay", "adaptive", use_test),
        "N3_symmetric_replay": contrast(seeds_runs, "symmetric_replay", "adaptive", use_test),
        "replay_exact": contrast(seeds_runs, "replay", "adaptive", use_test),
        "scheduled": contrast(seeds_runs, "scheduled", "adaptive", use_test, require_param_tokens=False),
    }

    # ---- N4 descriptive: adaptive vs final_static at equal final graph ----
    n4 = []
    for seed, runs in seeds_runs.items():
        if "adaptive" not in runs or "final_static" not in runs:
            continue
        ad, fs = runs["adaptive"], runs["final_static"]
        topo_ad = json.loads((ad["folder"] / "topology.json").read_text()) if (ad["folder"] / "topology.json").exists() else None
        topo_fs = json.loads((fs["folder"] / "topology.json").read_text()) if (fs["folder"] / "topology.json").exists() else None
        n4.append({
            "seed": seed,
            "topology_equal": topo_ad == topo_fs,
            "adaptive_test": ad["test"]["loss"] if ad["test"] else None,
            "final_static_test": fs["test"]["loss"] if fs["test"] else None,
            "adaptive_val": ad["summary"]["validation"]["loss"],
            "final_static_val": fs["summary"]["validation"]["loss"],
            "adaptive_parameter_tokens": ad["summary"]["parameter_tokens"],
            "final_static_parameter_tokens": fs["summary"]["parameter_tokens"],
            "adaptive_seconds": ad["summary"]["elapsed_seconds"],
            "final_static_seconds": fs["summary"]["elapsed_seconds"],
        })
    out["contrasts"]["N4_final_static"] = {"pairs": n4, "note": "descriptive; not token-matched; denser final graph is not an equivalent control"}

    # ---- growth stats and trigger quality (adaptive arms) ----
    for seed, runs in seeds_runs.items():
        if "adaptive" not in runs:
            continue
        out["growth"][seed] = growth_stats(runs["adaptive"])
        out["trigger_quality"][seed] = trigger_quality(runs["adaptive"])

    # ---- write ----
    out_dir = Path(a.out) if a.out else Path("analysis") / root.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "neuron_campaign_analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    lines = [f"# Independent lineage campaign analysis — {root}", "", f"Task: {task}; seeds: {', '.join(map(str, out['seeds']))}; bootstrap seed {BOOTSTRAP_SEED}, {RESAMPLES} resamples, gate {GATE} nats/token.", "",
             "## Integrity", ""]
    lines.append(f"- Run statuses: {json.dumps(integrity['statuses'])}")
    lines.append(f"- Unique data manifests: {integrity['unique_data_manifests']}")
    lines.append(f"- processed_tokens mismatches vs 19,660,800: {integrity['processed_token_mismatches'] or 'none'}")
    lines.append("")
    lines.append("| Seed | adaptive splits | replay steps match | random_replay match | symmetric_replay match (specs/sibling-dist) |")
    lines.append("|---|---:|---|---|---|")
    for seed, row in match_report.items():
        rr, sr = row.get("random_replay", {}), row.get("symmetric_replay", {})
        overlap = rr.get("parent_overlap_with_adaptive")
        overlap_text = f"{overlap:.2f}" if overlap is not None else "—"
        lines.append(f"| {seed} | {row['adaptive_splits']} | {row.get('replay', {}).get('birth_steps_match')} | "
                     f"{rr.get('birth_steps_match')} / pt-ok={rr.get('parameter_tokens_match')} / parent-overlap={overlap_text} | "
                     f"{sr.get('birth_steps_match')} / specs={sr.get('specialization_entries')} / sib={sr.get('sibling_distance')} |")
    lines += ["", "## Paired contrasts (baseline − adaptive; positive = adaptive better)", ""]
    lines.append("| Contrast | Split | n | Mean | 95% CI | Verdict |")
    lines.append("|---|---|---:|---:|---|---|")
    for name, res in out["contrasts"].items():
        if name == "N4_final_static":
            continue
        mean = f"{res['mean']:+.4f}" if res["mean"] is not None else "—"
        ci = f"[{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}]" if res["ci95"] else "—"
        lines.append(f"| {name} | {res['split']} | {res['n']} | {mean} | {ci} | {res['verdict']} |")
    lines += ["", "## N4 descriptive (adaptive vs final_static, equal final graph)", ""]
    lines.append("| Seed | Topology equal | adaptive test | final_static test | adaptive val | final_static val | param-tokens (ad vs fs) | seconds (ad vs fs) |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|")
    for pair in n4:
        lines.append(f"| {pair['seed']} | {pair['topology_equal']} | {pair['adaptive_test']} | {pair['final_static_test']} | "
                     f"{pair['adaptive_val']:.4f} | {pair['final_static_val']:.4f} | {pair['adaptive_parameter_tokens']} vs {pair['final_static_parameter_tokens']} | "
                     f"{pair['adaptive_seconds']:.1f} vs {pair['final_static_seconds']:.1f} |")
    lines += ["", "## Growth and trigger quality (adaptive)", ""]

    def fmt(value, spec):
        return format(value, spec) if value is not None else "—"

    lines.append("| Seed | Splits | First/last step | Final widths | Cap blocks | Pending final birth | Specialized | Mean birth drift | Sibling distance | Selection rate | Selected score | Pool score | Selected percentile | Above threshold |")
    lines.append("|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for seed in sorted(out["growth"]):
        g, t = out["growth"][seed], out["trigger_quality"][seed]
        lines.append(f"| {seed} | {g['splits']} | {g['first_split_step']}/{g['last_split_step']} | {g['final_widths']} | {g['cap_blocks'] or 'none'} | "
                     f"{g['pending_final_birth']} | {g['specialized_children']} | {fmt(g['mean_birth_drift'], '.4f')} | {fmt(g['sibling_distance'], '.6f')} | "
                     f"{fmt(t['selection_rate'], '.2f')} | {fmt(t['selected_score_mean'], '.3f')} | {fmt(t['eligible_pool_score_mean'], '.3f')} | "
                     f"{fmt(t['selected_score_percentile_mean'], '.3f')} | {fmt(t['selected_above_threshold_fraction'], '.2f')} |")
    (out_dir / "NEURON_ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": [str(out_dir / "neuron_campaign_analysis.json"), str(out_dir / "NEURON_ANALYSIS.md")],
                      "contrasts": {k: {"n": v["n"], "mean": v["mean"], "verdict": v["verdict"]} for k, v in out["contrasts"].items() if k != "N4_final_static"}}, indent=2))


if __name__ == "__main__":
    main()