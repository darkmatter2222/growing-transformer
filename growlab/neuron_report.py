"""Report neuron fission independently of the earlier block-expansion campaign."""
import argparse
import json
from pathlib import Path
import numpy as np
from .report import build, verdict


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def summarize(root):
    root = Path(root)
    rows = build(root)  # retain general CSV and task loss/parameter charts
    lines = ["# Individual-neuron fission report", "", "These are inherited-edge neuron-splitting runs. Prior dense zero-add results do not test this mechanism.", "",
             "| Run | Status | Neurons | Edges | Splits | Live sibling distance | Birth drift |", "|---|---|---:|---:|---:|---:|---:|"]
    results, runs = [], {}
    for row in rows:
        folder = root / row["run"]
        c = json.loads((folder / "config.json").read_text())
        if c.get("architecture") != "lineage":
            continue
        s = json.loads((folder / "summary.json").read_text())
        events = records(folder / "events.jsonl")
        stats = s["lineage"]
        drift = max([e["max_logit_drift"] for e in events] or [0])
        lines.append(f"| {row['run']} | {s['status']} | {stats['live_neurons']} | {stats['live_edges']} | {len(events)} | {stats['mean_sibling_input_distance']:.6g} | {drift:.6g} |")
        runs[row["run"]] = (s, c, events)
    lines += ["", "## Frozen quality comparisons", "", "Positive effect means lower loss for adaptive splitting. Test results and five paired seeds are required for support; 0.02 nats/token is the provisional practical threshold. A changed recipe requires a new preregistration.", ""]
    for task in sorted({r[0]["task"] for r in runs.values()}):
        for hid, baseline, description in [("N1", "small", "Does splitting beat remaining small?"),
                                           ("N2", "random_replay", "Does neuron selection beat random selection at matched birth times/counts?"),
                                           ("N3", "symmetric_replay", "Does breaking child symmetry improve prediction at matched births?")]:
            pairs, final, excluded, seen = [], True, [], set()
            for name, (s, c, events) in runs.items():
                if s["task"] != task or not name.endswith("/adaptive"):
                    continue
                other = name.rsplit("/", 1)[0] + "/" + baseline
                if other not in runs:
                    continue
                bs, bc, be = runs[other]
                ignored = {"policy", "replay", "max_hours"}
                if baseline == "symmetric_replay":
                    ignored.add("specialization_noise")
                comparable = {k: v for k, v in c.items() if k not in ignored} == {k: v for k, v in bc.items() if k not in ignored}
                comparable &= s["status"] == bs["status"] == "completed" and s["processed_tokens"] == bs["processed_tokens"]
                if baseline != "small":
                    comparable &= s["parameter_tokens"] == bs["parameter_tokens"]
                    comparable &= [e["step"] for e in events] == [e["step"] for e in be]
                if task == "tinystories":
                    left, right = root / name / "data_manifest.json", root / other / "data_manifest.json"
                    comparable &= left.exists() and right.exists() and json.loads(left.read_text()) == json.loads(right.read_text())
                if not comparable or c["seed"] in seen:
                    excluded.append(name)
                    continue
                seen.add(c["seed"])
                files = [root / n / "test.json" for n in [name, other]]
                tests = [json.loads(p.read_text()) if p.exists() else None for p in files]
                tested = all(v and v["step"] == s["step"] for v in tests)
                final &= tested
                pairs.append((bs["validation"]["loss"] - s["validation"]["loss"], tests[1]["loss"] - tests[0]["loss"] if tested else None))
            values = [p[1] if final else p[0] for p in pairs]
            status, ci = verdict(values, final)
            if task == "noise":
                status = "NEGATIVE CONTROL; inspect specificity, do not claim learnable signal"
            result = dict(id=hid, task=task, status=status, n=len(values), split="test" if final and values else "validation",
                          mean_improvement=float(np.mean(values)) if values else None, ci95=ci, excluded=excluded)
            results.append(result)
            lines.append(f"- **{hid}/{task}: {status}.** {description} n={len(values)}, improvement={result['mean_improvement']}, interval={ci}.")
    lines += ["", "## Required interpretation", "", "- **N0:** inherit-only topology, exact-birth FP32 tolerance, unchanged unrelated parameters/state, and descendant specialization require the correctness tests plus event diagnostics.",
              "- **N4:** compare final_static with adaptive at equal final graph, and report real time/quality. A denser final graph is not an equivalent control.",
              "- **N5:** noise-triggered splits are evidence against specificity. Diverging children alone do not demonstrate useful specialization.",
              "- **N6:** threshold, edge density and split cadence screens are exploratory; confirm independently.",
              "", "Edge parameters are sparse; execution assembles small dense matrices. No sparse-kernel speedup is claimed. Input/output support cannot expand beyond the parent lineage's original neighbors. Checkpoint/GPU execution and final test coverage must be stated explicitly."]
    (root / "NEURON_REPORT.md").write_text("\n".join(lines) + "\n")
    (root / "neuron_hypotheses.json").write_text(json.dumps(results, indent=2) + "\n")
    print(root / "NEURON_REPORT.md")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    summarize(a.root)


if __name__ == "__main__":
    main()
