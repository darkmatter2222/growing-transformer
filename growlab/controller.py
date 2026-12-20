import random


class Controller:
    """Training-only gradient-disagreement heuristic. It is NOT information capacity."""
    def __init__(self, config):
        self.c = config
        self.scores = [0.0] * config.layers
        self.streak = [0] * config.layers
        self.last = -config.cooldown
        self.rng = random.Random(config.seed + 7919)

    def observe(self, statistics):
        for i, pair in enumerate(statistics):
            if pair is None:
                self.streak[i] = 0
                continue
            conflict, norms = pair
            active = norms > self.c.min_gradient
            score = float(conflict[active].mean()) if active.any() else 0.0
            self.scores[i] = self.c.ema * self.scores[i] + (1 - self.c.ema) * score
            self.streak[i] = self.streak[i] + 1 if self.scores[i] >= self.c.threshold else 0

    def choose(self, step, widths):
        if self.c.policy in {"fixed", "replay", "random_replay"}:
            return None
        if step < self.c.grow_after or step - self.last < self.c.cooldown:
            return None
        available = [i for i, w in enumerate(widths) if w < self.c.max_width]
        if self.c.policy == "adaptive":
            available = [i for i in available if self.streak[i] >= self.c.patience]
        if not available:
            return None
        if self.c.policy == "random":
            layer = self.rng.choice(available)
        elif self.c.policy == "scheduled":
            layer = min(available, key=lambda i: (widths[i], i))
        else:
            layer = max(available, key=lambda i: self.scores[i])
        return layer

    def accepted(self, step, layer):
        self.last = step
        self.streak[layer] = 0
        self.scores[layer] = 0.0

    def state_dict(self):
        return dict(scores=self.scores, streak=self.streak, last=self.last, rng=self.rng.getstate())

    def load_state_dict(self, state):
        self.scores, self.streak, self.last = state["scores"], state["streak"], state["last"]
        self.rng.setstate(state["rng"])
