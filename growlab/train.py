import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from .config import load
from .controller import Controller
from .neuron_controller import NeuronController
from .lineage import export_topology
from .lineage_training import advance, diagnostics
from .data import Batches
from .model import Decoder, grow


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def append(path, record):
    with Path(path).open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def autocast(c):
    return torch.autocast("cuda", dtype=torch.bfloat16) if c.device.startswith("cuda") and c.precision == "bf16" else nullcontext()


@torch.no_grad()
def evaluate(model, c, split="validation", step=0):
    was_training = model.training
    model.eval()
    batches = Batches(c, split)  # identical fixed examples at every evaluation
    loss_sum = correct = tokens = 0
    for _ in range(c.eval_batches):
        x, y = batches.batch(step)
        x, y = x.to(c.device), y.to(c.device)
        with autocast(c):
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), ignore_index=-100, reduction="sum")
        mask = y != -100
        tokens += int(mask.sum())
        correct += int(((logits.argmax(-1) == y) & mask).sum())
        loss_sum += float(loss)
    model.train(was_training)
    return {"loss": loss_sum / tokens, "accuracy": correct / tokens, "target_tokens": tokens,
            "perplexity": math.exp(min(loss_sum / tokens, 50))}


def metadata(c):
    def command(args):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if c.device.startswith("cuda") else "CPU",
            "gpu_capability": torch.cuda.get_device_capability() if c.device.startswith("cuda") else None,
            "effective_precision": c.precision if c.device.startswith("cuda") else "fp32",
            "git_commit": command(["git", "rev-parse", "HEAD"]), "git_status": command(["git", "status", "--porcelain"]),
            "packages": command([os.sys.executable, "-m", "pip", "freeze"]), "config": asdict(c)}


def checkpoint(path, model, optimizer, control, batches, c, step, elapsed, processed, targets, parameter_tokens):
    state = {"model": model.state_dict(), "widths": model.widths, "optimizer": optimizer.state_dict(),
             "controller": control.state_dict(), "data_rng": batches.state_dict(), "cpu_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if c.device.startswith("cuda") else None,
             "config": asdict(c), "step": step, "elapsed": elapsed, "processed_tokens": processed,
             "target_tokens": targets, "parameter_tokens": parameter_tokens}
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def run(c, out, resume=False, stop_after=None):
    c.validate()
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError(f"Refusing to overwrite {out}; use --resume or a new output path")
    out.mkdir(parents=True, exist_ok=True)
    if c.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no silent CPU fallback. Run growlab.doctor.")
        if c.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unsupported")
        torch.cuda.set_device(torch.device(c.device).index or 0)
        free, _ = torch.cuda.mem_get_info()
        if free < 2 * 1024**3:
            raise RuntimeError("Less than 2 GiB free GPU memory; do not kill other jobs automatically")
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(c.threads)
    torch.manual_seed(c.seed)
    if c.device.startswith("cuda"):
        torch.cuda.manual_seed_all(c.seed)
    batches = Batches(c)
    control = NeuronController(c) if c.architecture == "lineage" else Controller(c)
    state = None
    if resume:
        # Load only checkpoints created by this trusted local harness.
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        allowed = {"max_hours", "steps", "device", "log_every", "checkpoint_every", "threads"}
        changes = [k for k, v in asdict(c).items() if k not in allowed and v != state["config"].get(k, getattr(type(c)(), k))]
        if changes:
            raise ValueError(f"Resume config mismatch: {changes}")
        if c.task == "tinystories" and json.loads((out / "data_manifest.json").read_text()) != batches.manifest:
            raise ValueError("Dataset changed since checkpoint")
    model = Decoder(c, state["widths"] if state else None).to(c.device)
    if model.parameter_count() > c.max_parameters:
        raise ValueError("Initial model exceeds parameter cap")
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=c.weight_decay, foreach=False)
    start = processed = targets = parameter_tokens = 0
    previous_elapsed = 0.0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        control.load_state_dict(state["controller"])
        batches.load_state_dict(state["data_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if state["cuda_rng"] is not None and c.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start, previous_elapsed = state["step"], state["elapsed"]
        processed, targets, parameter_tokens = state["processed_tokens"], state["target_tokens"], state["parameter_tokens"]
        if c.steps > start:
            for name in ["test.json", "validation.json"]:
                (out / name).unlink(missing_ok=True)
        for name in ["metrics.jsonl", "events.jsonl", "decisions.jsonl", "specialization.jsonl"]:
            path = out / name
            if path.exists():
                records = [json.loads(s) for s in path.read_text().splitlines() if s]
                path.write_text("".join(json.dumps(v) + "\n" for v in records if v["step"] <= start))
    else:
        write_json(out / "environment.json", metadata(c))
        if c.task == "tinystories":
            write_json(out / "data_manifest.json", batches.manifest)
    c.save(out / "config.json")
    replay = {}
    if c.replay:
        for line in Path(c.replay).read_text().splitlines():
            event = json.loads(line)
            if c.architecture == "lineage":
                replay.setdefault(event["step"], []).append(event)
            else:
                replay[event["step"]] = event
    sync(c.device)
    began = time.perf_counter()
    status, step = "completed", start
    model.train()
    try:
        for step in range(start + 1, c.steps + 1):
            step_started = time.perf_counter()
            probe = step % c.check_every == 0 and c.policy == "adaptive"
            model.set_probe(False, c.probe_tokens)
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            current_count = model.parameter_count()
            for micro in range(c.accumulation):
                # One probe microbatch per check, consistent across accumulation settings.
                model.set_probe(probe and micro == c.accumulation - 1, c.probe_tokens)
                x, y = batches.batch(step)
                x, y = x.to(c.device), y.to(c.device)
                with autocast(c):
                    logits = model(x)
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), ignore_index=-100)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                (loss / c.accumulation).backward()
                loss_value += float(loss.detach()) / c.accumulation
                processed += x.numel()
                targets += int((y != -100).sum())
                parameter_tokens += current_count * x.numel()
            if probe:
                control.observe(model if c.architecture == "lineage" else [b.ff.statistics for b in model.blocks])
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip, error_if_nonfinite=True)
            for group in optimizer.param_groups:
                group["lr"] = c.lr * min(1.0, step / max(c.lr_warmup, 1))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model.set_probe(False, c.probe_tokens)
            if c.architecture == "lineage":
                advance(model, optimizer, control, c, step, x, replay, out)
            else:
                layer, amount = None, c.increment
                if step in replay and "replay" in c.policy:
                    event = replay[step]
                    amount = event["amount"]
                    available = [i for i, w in enumerate(model.widths) if w + amount <= c.max_width]
                    if c.policy == "random_replay":
                        if not available:
                            raise RuntimeError("Replay cannot match growth budget")
                        layer = control.rng.choice(available)
                    else:
                        layer = event["layer"]
                elif step % c.check_every == 0:
                    layer = control.choose(step, model.widths)
                if step % c.check_every == 0:
                    append(out / "decisions.jsonl", {"step": step, "scores": control.scores[:], "streak": control.streak[:], "selected_layer": layer, "widths": model.widths})
                if layer is not None:
                    before = model.widths
                    amount = min(amount, c.max_width - before[layer])
                    if c.initializer == "split":
                        amount = min(amount, before[layer])
                    extra = amount * (2 * c.dim + 1)
                    if amount > 0 and model.parameter_count() + extra <= c.max_parameters:
                        # Diagnostic on training inputs; never used as an acceptance test.
                        with torch.no_grad(), autocast(c):
                            reference = model(x[:1]).float()
                        amount = grow(model, optimizer, layer, amount, c.initializer, c.split_noise)
                        with torch.no_grad(), autocast(c):
                            drift = float((model(x[:1]).float() - reference).abs().max())
                        append(out / "events.jsonl", {"step": step, "layer": layer, "amount": amount, "before": before,
                               "after": model.widths, "score": control.scores[layer], "initializer": c.initializer,
                               "max_logit_drift": drift, "parameters": model.parameter_count()})
                        control.accepted(step, layer)
                    elif "replay" in c.policy:
                        raise RuntimeError("Replay cannot match parameter budget")
            sync(c.device)
            step_seconds = time.perf_counter() - step_started
            elapsed = previous_elapsed + time.perf_counter() - began
            peak = torch.cuda.max_memory_allocated() / 1024**3 if c.device.startswith("cuda") else 0.0
            if peak > c.max_vram_gb:
                status = "memory_budget"
            if step % c.log_every == 0 or step % c.eval_every == 0 or step == c.steps:
                record = {"step": step, "elapsed_seconds": elapsed, "train_loss": loss_value,
                          "processed_tokens": processed, "target_tokens": targets, "parameter_tokens": parameter_tokens,
                          "parameters": model.parameter_count(), "widths": model.widths, "peak_vram_gb": peak,
                          "step_seconds": step_seconds, "tokens_per_second": c.batch * c.seq_len * c.accumulation / step_seconds,
                          "gradient_norm": float(norm)}
                if c.architecture == "lineage":
                    record["lineage"] = diagnostics(model)
                if step % c.eval_every == 0 or step == c.steps:
                    record["validation"] = evaluate(model, c, step=step)
                    if c.shift_at and step >= c.shift_at:
                        record["validation_original"] = evaluate(model, c, step=0)
                append(out / "metrics.jsonl", record)
                eta = (c.steps - step) * step_seconds
                print(f"step {step}/{c.steps} loss={loss_value:.4f} widths={model.widths} tok/s={record['tokens_per_second']:.0f} step-only ETA={eta/60:.1f}m", flush=True)
            elapsed = previous_elapsed + time.perf_counter() - began
            if elapsed >= c.max_hours * 3600:
                status = "time_budget"
            if stop_after and step >= stop_after:
                status = "interrupted"
            if step % c.checkpoint_every == 0 or status != "completed" or step == c.steps:
                checkpoint(out / "last.pt", model, optimizer, control, batches, c, step, elapsed, processed, targets, parameter_tokens)
            if status != "completed":
                break
    except Exception as exc:
        write_json(out / "failure.json", {"step": step, "type": type(exc).__name__, "message": str(exc), "resume_from": "last.pt only; partial optimizer steps are not resumable"})
        raise
    final_validation = evaluate(model, c, step=step)
    summary = {"status": status, "step": step, "widths": model.widths, "parameters": model.parameter_count(),
               "processed_tokens": processed, "target_tokens": targets, "parameter_tokens": parameter_tokens,
               "elapsed_seconds": previous_elapsed + time.perf_counter() - began,
               "validation": final_validation, "seed": c.seed, "task": c.task, "policy": c.policy}
    summary["architecture"] = c.architecture
    if c.architecture == "lineage":
        summary["lineage"] = diagnostics(model)
        write_json(out / "topology.json", export_topology(model))
    write_json(out / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, help="Orderly checkpoint interruption; useful for recovery tests")
    a = p.parse_args()
    run(load(a.config, a.set), a.out, a.resume, a.stop_after)


if __name__ == "__main__":
    main()

