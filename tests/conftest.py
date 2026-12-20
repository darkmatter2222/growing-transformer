import pytest
import torch
from growlab.config import Config


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture
def tiny():
    return Config(device="cpu", precision="fp32", vocab=32, layers=2, dim=16, heads=2,
                  width=4, max_width=16, seq_len=16, pairs=2, batch=2, steps=8,
                  increment=2, check_every=2, grow_after=2, cooldown=2, patience=1,
                  threshold=0.0, ema=0.0, eval_every=4, eval_batches=1,
                  log_every=2, checkpoint_every=4, threads=1)
