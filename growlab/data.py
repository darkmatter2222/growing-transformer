import json
from pathlib import Path
import numpy as np
import torch


class Batches:
    def __init__(self, config, split="train"):
        self.c, self.split = config, split
        # Independent streams prevent growth initialization from changing examples.
        offset = {"train": 0, "validation": 100000, "test": 200000}[split]
        self.rng = np.random.default_rng(config.seed + offset)
        self.tokens = None
        if config.task == "tinystories":
            root = Path(config.data_dir)
            self.manifest = json.loads((root / "manifest.json").read_text())
            if self.manifest["vocab_size"] != config.vocab:
                raise ValueError("Set vocab to manifest.json vocab_size")
            self.tokens = np.memmap(root / f"{split}.bin", dtype="uint16", mode="r")
            if len(self.tokens) <= config.seq_len:
                raise ValueError(f"Insufficient {split} tokens")

    def batch(self, step=0):
        c, r = self.c, self.rng
        if self.tokens is not None:
            starts = r.integers(0, len(self.tokens) - c.seq_len, c.batch)
            chunks = np.stack([self.tokens[s:s + c.seq_len + 1] for s in starts]).astype(np.int64)
            return torch.from_numpy(chunks[:, :-1].copy()), torch.from_numpy(chunks[:, 1:].copy())
        n = c.shift_pairs if c.shift_at and step >= c.shift_at else c.pairs
        x = np.zeros((c.batch, c.seq_len), dtype=np.int64)
        y = np.full_like(x, -100)
        half = (c.vocab - 4) // 2
        for b in range(c.batch):
            if c.task == "recall":
                keys = r.choice(np.arange(4, 4 + half), n, replace=False)
                values = r.integers(4 + half, c.vocab, n)
                x[b, :2*n:2], x[b, 1:2*n:2] = keys, values
                order = r.permutation(n)
                x[b, 2*n:3*n] = keys[order]
                y[b, 2*n:3*n] = values[order]
            elif c.task in {"copy", "reverse"}:
                values = r.integers(4, c.vocab, n)
                answer = values if c.task == "copy" else values[::-1]
                x[b, :n] = values
                x[b, n] = 1  # delimiter predicts first answer
                x[b, n + 1:2*n] = answer[:-1]
                y[b, n:2*n] = answer
            elif c.task == "noise":
                x[b] = r.integers(4, c.vocab, c.seq_len)
                y[b] = r.integers(4, c.vocab, c.seq_len)
            else:
                raise ValueError(c.task)
        return torch.from_numpy(x), torch.from_numpy(y)

    def state_dict(self):
        return self.rng.bit_generator.state

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state
