"""Bounded TinyStories campaigns for individual-neuron fission (separate from v1)."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time
import torch

from .config import load
from .train import append, write_json


def plan(c, tier, seeds):
    jobs = []
    for seed in seeds:
        base = replace(c, seed=seed)
        if tier == "smoke":
            base = replace(base, task="recall", vocab=32, layers=2, dim=16, heads=2, width=10, widths=None,
                           max_width=16, fan_in=4, fan_out=4, batch=2, seq_len=16, pairs=2, shift_at=0,
                           steps=8, check_every=2, grow_after=2, cooldown=2, patience=1, threshold=0.0,
                           ema=0.0, eval_every=4, eval_batches=1, checkpoint_every=4, log_every=2, threads=1)
            variants = [("adaptive", base, None), ("replay", replace(base, policy="replay"), "events"),
                        ("random_replay", replace(base, policy="random_replay"), "events"),
                        ("final_static", replace(base, policy="fixed"), "topology")]
        elif tier == "pilot":
            variants = [(f"width{width}", replace(base, policy="fixed", width=width, max_width=max(base.max_width, width), steps=600), None)
                        for width in [8, 16, 32, 64, 128]]
        elif tier == "core":
            variants = [("small", replace(base, policy="fixed"), None), ("adaptive", replace(base, policy="adaptive"), None),
                        ("scheduled", replace(base, policy="scheduled"), None),
                        ("replay", replace(base, policy="replay"), "events"),
                        ("random_replay", replace(base, policy="random_replay"), "events"),
                        ("symmetric_replay", replace(base, policy="replay", specialization_noise=0.0), "events"),
                        ("final_static", replace(base, policy="fixed"), "topology")]
        else:
            variants = [("adaptive", base, None)]
            variants += [(f"threshold{v}", replace(base, threshold=v), None) for v in [0.65, 0.9]]
            variants += [(f"cadence{v}", replace(base, check_every=v), None) for v in [5, 50]]
            variants += [(f"noise{v}", replace(base, specialization_noise=v), None) for v in [0.0, 0.01]]
            variants += [("two_splits", replace(base, splits_per_check=2), None),
                         ("dense_support", replace(base, fan_in=base.dim, fan_out=base.dim), None)]
        for name, variant, dependency in variants:
            jobs.append((f"{variant.task}/s{seed}/{name}", variant, dependency))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/neuron_tinystories.json")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--tier", choices=["smoke", "pilot", "core", "screen"], required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[17])
    p.add_argument("--out", required=True)
    p.add_argument("--hours", type=float, default=4)
    p.add_argument("--run-hours", type=float, default=0.5)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    c = load(a.config, a.set)
    if c.architecture != "lineage":
        raise ValueError("This suite requires architecture=lineage")
    if a.hours <= 0 or a.run_hours <= 0:
        raise ValueError("Positive time budgets required")
    jobs = plan(c, a.tier, a.seeds)
    print(json.dumps({"jobs": len(jobs), "hours": a.hours, "plan": [{"name": n, "dependency": d, "config": asdict(v)} for n, v, d in jobs]}, indent=2), flush=True)
    if not a.execute:
        return
    root = Path(a.out)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    began, outcomes = time.perf_counter(), []
    for name, variant, dependency in jobs:
        remaining = a.hours * 3600 - (time.perf_counter() - began)
        if remaining < 15:
            outcomes.append(dict(name=name, status="deferred_budget"))
            continue
        out = root / name
        if dependency:
            parent = out.parent / "adaptive"
            source = parent / "summary.json"
            if not source.exists() or json.loads(source.read_text())["status"] != "completed":
                outcomes.append(dict(name=name, status="deferred_adaptive_incomplete"))
                continue
            if dependency == "events":
                source = parent / "events.jsonl"
                if not source.exists():
                    source.touch()
                variant.replay = str(source.resolve())
            else:
                variant.topology = str((parent / "topology.json").resolve())
        old_config = out / "config.json"
        if old_config.exists():
            old = json.loads(old_config.read_text())
            if {k: v for k, v in old.items() if k != "max_hours"} != {k: v for k, v in asdict(variant).items() if k != "max_hours"}:
                raise ValueError(f"Changed recipe at {out}; use a new campaign directory")
            if a.resume and (out / "summary.json").exists() and json.loads((out / "summary.json").read_text())["status"] == "completed":
                outcomes.append(dict(name=name, status="already_completed"))
                continue
        resuming = a.resume and (out / "last.pt").exists()
        used = torch.load(out / "last.pt", map_location="cpu", weights_only=False)["elapsed"] if resuming else 0
        variant.max_hours = used / 3600 + min(a.run_hours, (remaining - 5) / 3600)
        path = root / "configs" / (name.replace("/", "_") + ".json")
        variant.validate().save(path)
        command = [sys.executable, "-m", "growlab.train", "--config", str(path), "--out", str(out)]
        if resuming:
            command.append("--resume")
        append(root / "ledger.jsonl", dict(kind="start", name=name, command=command, elapsed_seconds=time.perf_counter() - began))
        return_code = None
        try:
            result = subprocess.run(command, timeout=remaining)
            return_code = result.returncode
            status = json.loads((out / "summary.json").read_text())["status"] if result.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "timeout_resume_last_checkpoint"
        outcomes.append(dict(name=name, status=status))
        append(root / "ledger.jsonl", dict(kind="finish", name=name, status=status, exit_code=return_code, elapsed_seconds=time.perf_counter() - began))
        write_json(root / "campaign.json", dict(outcomes=outcomes, elapsed_seconds=time.perf_counter() - began))
        if status == "failed":
            break
    write_json(root / "campaign.json", dict(outcomes=outcomes, elapsed_seconds=time.perf_counter() - began))
    subprocess.run([sys.executable, "-m", "growlab.neuron_report", "--root", str(root)], check=True)


if __name__ == "__main__":
    main()
