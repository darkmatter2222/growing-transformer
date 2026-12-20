"""Bounded sequential campaign; --execute is required to start training."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time

from .config import Config
from .train import write_json


def base(task, seed, device, data_dir):
    c = Config(task=task, seed=seed, device=device, data_dir=data_dir)
    if task == "tinystories":
        c.vocab, c.seq_len, c.steps, c.batch = 2048, 256, 2400, 32
        manifest = Path(data_dir) / "manifest.json"
        if manifest.exists():
            c.vocab = json.loads(manifest.read_text())["vocab_size"]
    return c


def plan(tier, tasks, seeds, device, data_dir, width=None):
    jobs = []
    for task in tasks:
        for seed in seeds:
            c = base(task, seed, device, data_dir)
            if tier == "core" and width is not None:
                # Follow-up condition: rebuild every core arm from a smaller baseline FFN width.
                # The 'large' arm still pins width=max_width below, so it is unaffected.
                c = replace(c, width=width)
            if tier == "smoke":
                c = replace(c, layers=2, dim=32, heads=2, width=8, max_width=24, increment=4, batch=2,
                            steps=8, check_every=2, grow_after=2, cooldown=2, patience=1, ema=0.0,
                            threshold=0.0, eval_every=4, eval_batches=1, checkpoint_every=4, log_every=2,
                            seq_len=32, pairs=4, threads=1)
                jobs.append((f"{task}/s{seed}/adaptive", c, None))
                continue
            if tier == "pilot":
                for width in [32, 64, 128, 256, 512]:
                    jobs.append((f"{task}/s{seed}/width{width}", replace(c, policy="fixed", width=width, max_width=512, steps=600), None))
            elif tier == "core":
                for name, policy in [("small", "fixed"), ("adaptive", "adaptive"), ("scheduled", "scheduled"), ("random", "random")]:
                    jobs.append((f"{task}/s{seed}/{name}", replace(c, policy=policy), None))
                jobs.append((f"{task}/s{seed}/large", replace(c, policy="fixed", width=c.max_width), None))
                jobs.append((f"{task}/s{seed}/replay", replace(c, policy="replay"), "events"))
                jobs.append((f"{task}/s{seed}/random_replay", replace(c, policy="random_replay"), "events"))
                jobs.append((f"{task}/s{seed}/final_static", replace(c, policy="fixed"), "widths"))
            elif tier == "extended":
                variants = [("adaptive", c)]
                variants += [(f"threshold{t}", replace(c, threshold=t)) for t in [0.65, 0.9]]
                variants += [(f"interval{i}", replace(c, check_every=i)) for i in [10, 100]]
                variants += [(f"increment{i}", replace(c, increment=i)) for i in [8, 32]]
                variants += [(f"init_{init}", replace(c, initializer=init)) for init in ["split", "random"]]
                variants += [("no_ema", replace(c, ema=0.0)), ("no_patience", replace(c, patience=1))]
                if task == "recall":
                    variants += [("shift_adaptive", replace(c, shift_at=600)), ("shift_fixed", replace(c, policy="fixed", shift_at=600))]
                for name, variant in variants:
                    jobs.append((f"{task}/s{seed}/{name}", variant, None))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tier", choices=["smoke", "pilot", "core", "extended"], required=True)
    p.add_argument("--tasks", nargs="+", default=["recall"], choices=["recall", "copy", "reverse", "noise", "tinystories"])
    p.add_argument("--seeds", nargs="+", type=int, default=[17])
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-dir", default="data/tinystories")
    p.add_argument("--width", type=int, default=None, help="Override the baseline FFN width for the core tier (follow-up conditions only)")
    p.add_argument("--out", required=True)
    p.add_argument("--hours", type=float, default=4.0)
    p.add_argument("--run-hours", type=float, default=0.5)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    assert a.hours > 0 and a.run_hours > 0
    root = Path(a.out)
    jobs = plan(a.tier, a.tasks, a.seeds, a.device, a.data_dir, a.width)
    print(json.dumps({"jobs": len(jobs), "campaign_hours": a.hours, "run_hours": a.run_hours,
                      "plan": [{"name": n, "dependency": d, "config": asdict(c)} for n, c, d in jobs]}, indent=2))
    if not a.execute:
        return
    root.mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(exist_ok=True)
    began = time.perf_counter()
    outcomes = []
    for name, c, dependency in jobs:
        remaining = a.hours * 3600 - (time.perf_counter() - began)
        if remaining < 30:
            outcomes.append({"name": name, "status": "deferred_campaign_budget"})
            continue
        out = root / name
        if dependency:
            parent = out.parent / "adaptive"
            if not (parent / "summary.json").exists() or json.loads((parent / "summary.json").read_text())["status"] != "completed":
                outcomes.append({"name": name, "status": "deferred_incomplete_adaptive"})
                continue
            if dependency == "events":
                # Empty replay is a legitimate no-growth result.
                events = parent / "events.jsonl"
                if not events.exists():
                    events.touch()
                c.replay = str(events.resolve())
            else:
                c.widths = json.loads((parent / "summary.json").read_text())["widths"]
        c.max_hours = min(a.run_hours, max(0.001, (remaining - 10) / 3600))
        is_resume = a.resume and (out / "last.pt").exists()
        if (out / "summary.json").exists():
            prior = json.loads((out / "summary.json").read_text())
            prior_config = json.loads((out / "config.json").read_text())
            fields = {k: v for k, v in asdict(c).items() if k != "max_hours"}
            if fields != {k: v for k, v in prior_config.items() if k != "max_hours"}:
                raise ValueError(f"Configuration changed for existing run {out}; choose a fresh campaign directory")
            if a.resume and prior["status"] == "completed":
                outcomes.append({"name": name, "status": "already_completed"})
                continue
            if is_resume:
                c.max_hours += prior["elapsed_seconds"] / 3600
        cfg = root / "configs" / (name.replace("/", "_") + ".json")
        c.validate().save(cfg)
        command = [sys.executable, "-m", "growlab.train", "--config", str(cfg), "--out", str(out)]
        if is_resume:
            command.append("--resume")
        print(f"Launching {name}", flush=True)
        try:
            result = subprocess.run(command, timeout=max(1, remaining))
            status = json.loads((out / "summary.json").read_text())["status"] if result.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "campaign_timeout_resume_last_checkpoint"
        outcomes.append({"name": name, "status": status})
        write_json(root / "campaign.json", {"tier": a.tier, "outcomes": outcomes, "elapsed_seconds": time.perf_counter() - began})
        if status == "failed":
            break
    write_json(root / "campaign.json", {"tier": a.tier, "outcomes": outcomes, "elapsed_seconds": time.perf_counter() - began})
    subprocess.run([sys.executable, "-m", "growlab.report", "--root", str(root)], check=True)


if __name__ == "__main__":
    main()
