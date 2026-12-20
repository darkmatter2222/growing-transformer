"""Pressure, patience and birth cooldown belong to neuron IDs, not layer averages."""
import random


class NeuronController:
    def __init__(self, config):
        self.c = config
        self.nodes = {}
        self.rng = random.Random(config.seed + 7919)

    def observe(self, model):
        live = set()
        for layer, block in enumerate(model.blocks):
            ff = block.ff
            if ff.statistics is None:
                raise RuntimeError("Expected a backward probe for every lineage FFN")
            conflicts, norms = [v.tolist() for v in ff.statistics]
            for neuron, score, norm in zip(ff.ids.tolist(), conflicts, norms):
                key = f"{layer}:{neuron}"
                live.add(key)
                previous = self.nodes.get(key, dict(score=0.0, streak=0, active=False))
                active = norm > self.c.min_gradient
                value = self.c.ema * previous["score"] + (1 - self.c.ema) * (score if active else 0.0)
                self.nodes[key] = dict(score=value, streak=previous["streak"] + 1 if active and value >= self.c.threshold else 0, active=active)
        self.nodes = {k: v for k, v in self.nodes.items() if k in live}

    def eligible(self, model, step):
        candidates = []
        if step < self.c.grow_after:
            return candidates
        for layer, block in enumerate(model.blocks):
            ff = block.ff
            if ff.width >= self.c.max_width:
                continue
            pending = set(ff.pending[:, :2].flatten().tolist())
            for neuron, born in zip(ff.ids.tolist(), ff.born.tolist()):
                if neuron not in pending and (born == 0 or step - born >= self.c.cooldown):
                    candidates.append((layer, neuron))
        return candidates

    def choose(self, model, step, random_choice=False):
        candidates = self.eligible(model, step)
        if not candidates:
            return None
        if random_choice or self.c.policy == "random":
            return self.rng.choice(candidates)
        if self.c.policy == "scheduled":
            # Split the oldest eligible node, rotating pressure-free through the graph.
            return min(candidates, key=lambda v: (int(model.blocks[v[0]].ff.born[model.blocks[v[0]].ff.slot(v[1])]), v))
        if self.c.policy != "adaptive":
            return None
        candidates = [v for v in candidates if self.nodes.get(f"{v[0]}:{v[1]}", {}).get("streak", 0) >= self.c.patience]
        return max(candidates, key=lambda v: self.nodes[f"{v[0]}:{v[1]}"]["score"]) if candidates else None

    def retired(self, layer, parent):
        self.nodes.pop(f"{layer}:{parent}", None)

    def state_dict(self):
        return {"nodes": self.nodes, "rng": self.rng.getstate()}

    def load_state_dict(self, state):
        self.nodes = state["nodes"]
        self.rng.setstate(state["rng"])
