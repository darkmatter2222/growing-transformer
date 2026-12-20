"""Online neuron events called by the ordinary transformer training loop."""
from contextlib import nullcontext
import json
from pathlib import Path
import torch


def append(path, record):
    with Path(path).open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


@torch.no_grad()
def logits(model, c, x):
    context = torch.autocast("cuda", dtype=torch.bfloat16) if c.device.startswith("cuda") and c.precision == "bf16" else nullcontext()
    with context:
        return model(x[:1]).float()


def advance(model, optimizer, control, c, step, x, replay, out):
    out = Path(out)
    due = any(b.ff.pending.numel() and bool((b.ff.pending[:, 2] <= step).any()) for b in model.blocks)
    if due:
        before = logits(model, c, x)
        changes = []
        for layer, block in enumerate(model.blocks):
            changes.extend(dict(event, layer=layer) for event in block.ff.specialize(step, c.specialization_noise))
        drift = float((logits(model, c, x) - before).abs().max())
        append(out / "specialization.jsonl", {"step": step, "changes": changes, "max_logit_drift": drift})
    checking = step % c.check_every == 0
    replaying = "replay" in c.policy
    targets = replay.get(step, []) if replaying else [None] * (c.splits_per_check if checking else 0)
    selected, reasons = [], []
    for event in targets:
        if replaying:
            if event.get("kind") != "neuron_split" or event["amount"] != 1:
                raise ValueError("Lineage replay requires individual-neuron split events")
            if c.policy == "random_replay":
                choice = control.choose(model, step, random_choice=True)
                if choice is None:
                    raise RuntimeError("No eligible neuron: cannot match replay budget")
            else:
                choice = (event["layer"], event["parent_id"])
                if choice not in control.eligible(model, step):
                    raise RuntimeError("Replayed parent is not eligible/live")
        else:
            choice = control.choose(model, step)
        if choice is None:
            break
        layer, parent = choice
        ff = model.blocks[layer].ff
        extra = ff.fan_in + ff.fan_out + 1
        if model.parameter_count() + extra > c.max_parameters:
            if replaying:
                raise RuntimeError("Parameter cap prevents matched neuron replay")
            reasons.append("parameter_cap")
            break
        score = control.nodes.get(f"{layer}:{parent}", {}).get("score")
        widths = model.widths
        reference = logits(model, c, x)
        birth = ff.split(optimizer, parent, step, c.specialization_noise)
        drift = float((logits(model, c, x) - reference).abs().max())
        birth.update(step=step, layer=layer, before=widths, after=model.widths, score=score,
                     initializer="inherited_split", max_logit_drift=drift, parameters=model.parameter_count())
        append(out / "events.jsonl", birth)
        selected.append({"layer": layer, "parent_id": parent, "children": birth["children"]})
        control.retired(layer, parent)
    if checking or targets:
        append(out / "decisions.jsonl", {"step": step, "neurons": control.nodes, "selected": selected,
                                         "widths": model.widths, "blocked": reasons})


@torch.no_grad()
def diagnostics(model):
    pairs, distances = 0, []
    for b in model.blocks:
        ff = b.ff
        slots = {neuron: i for i, neuron in enumerate(ff.ids.tolist())}
        for _, _, a, child_b, _ in ff.history.tolist():
            if a in slots and child_b in slots:
                pairs += 1
                distances.append(float((ff.incoming[slots[a]] - ff.incoming[slots[child_b]]).norm()))
    return {"live_neurons": sum(model.widths), "live_edges": sum(b.ff.width * (b.ff.fan_in + b.ff.fan_out) for b in model.blocks),
            "birth_events": sum(len(b.ff.history) for b in model.blocks), "live_sibling_pairs": pairs,
            "mean_sibling_input_distance": sum(distances) / max(1, pairs)}
