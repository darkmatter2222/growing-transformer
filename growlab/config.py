from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class Config:
    task: str = "recall"
    data_dir: str = "data/tinystories"
    seed: int = 17
    device: str = "cuda"
    precision: str = "bf16"
    vocab: int = 256
    layers: int = 4
    dim: int = 128
    heads: int = 4
    width: int = 32
    widths: list[int] | None = None
    max_width: int = 256
    seq_len: int = 128
    pairs: int = 8
    batch: int = 32
    accumulation: int = 1
    steps: int = 1200
    lr: float = 0.0006
    lr_warmup: int = 50
    weight_decay: float = 0.01
    clip: float = 1.0
    policy: str = "adaptive"
    initializer: str = "zero"
    increment: int = 16
    check_every: int = 50
    grow_after: int = 100
    cooldown: int = 100
    patience: int = 2
    threshold: float = 0.8
    min_gradient: float = 1e-12
    ema: float = 0.8
    probe_tokens: int = 64
    split_noise: float = 0.01
    replay: str | None = None
    eval_every: int = 100
    eval_batches: int = 16
    log_every: int = 25
    checkpoint_every: int = 200
    max_hours: float = 1.0
    max_parameters: int = 5_000_000
    max_vram_gb: float = 28.0
    threads: int = 4
    shift_at: int = 0
    shift_pairs: int = 16
    architecture: str = "dense"
    fan_in: int = 32
    fan_out: int = 32
    splits_per_check: int = 1
    specialization_noise: float = 0.002
    topology: str | None = None

    def validate(self):
        assert self.task in {"recall", "noise", "copy", "reverse", "tinystories"}
        assert self.policy in {"fixed", "adaptive", "scheduled", "random", "replay", "random_replay"}
        assert self.initializer in {"zero", "split", "random"}
        assert self.precision in {"fp32", "bf16"}
        assert self.architecture in {"dense", "lineage"}
        if self.architecture == "lineage":
            assert 1 <= self.fan_in <= self.dim and 1 <= self.fan_out <= self.dim
            assert self.initializer == "split", "Lineage growth always splits a parent; zero-add is a different experiment"
            assert self.increment == 1, "Use splits_per_check for one or a few individual births"
            assert 1 <= self.splits_per_check <= 4
            assert self.specialization_noise >= 0
            if self.topology:
                assert self.policy == "fixed", "Imported final graphs are a fixed-from-scratch control"
        assert self.dim % self.heads == 0
        for key in ("layers", "heads", "width", "seq_len", "batch", "accumulation", "steps", "increment", "check_every", "cooldown", "patience", "probe_tokens", "eval_every", "eval_batches", "log_every", "checkpoint_every"):
            assert getattr(self, key) > 0, key
        assert 0 <= self.threshold <= 1 and 0 <= self.ema < 1
        assert self.lr > 0 and self.max_hours > 0 and self.max_parameters > 0
        assert self.max_width >= max(self.widths or [self.width])
        assert not self.widths or (len(self.widths) == self.layers and min(self.widths) > 0)
        if self.task != "tinystories":
            assert self.vocab >= 16
            assert 3 * max(self.pairs, self.shift_pairs if self.shift_at else 0) + 2 <= self.seq_len
            assert self.pairs <= (self.vocab - 4) // 2
        if "replay" in self.policy:
            assert self.replay, "Replay requires the adaptive run's events.jsonl"
        return self

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


def load(path, overrides=()):
    values = json.loads(Path(path).read_text()) if path else {}
    for assignment in overrides:
        key, value = assignment.split("=", 1)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        values[key] = value
    return Config(**values).validate()

