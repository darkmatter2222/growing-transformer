"""A causal decoder with physically resized FFNs and AdamW state migration."""
import math
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class FeedForward(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.up = nn.Linear(dim, width)
        self.down = nn.Linear(width, dim)
        self.probe = False
        self.probe_tokens = 64
        self.statistics = None

    def forward(self, x):
        z = self.up(x)
        if self.probe and z.requires_grad:
            flat_x = x.detach().reshape(-1, x.shape[-1]).float()
            count = min(self.probe_tokens, len(flat_x))
            indices = torch.linspace(0, len(flat_x) - 1, count, device=x.device).long()
            sample = flat_x[indices]

            def observe(gradient):
                # Per-token incoming-weight gradient g_tj = dz_tj * x_t.
                q = gradient.detach().reshape(-1, gradient.shape[-1])[indices].float()
                mean = q.T @ sample / count
                second = (q.square() * sample.square().sum(-1, keepdim=True)).mean(0)
                norms = second.sqrt()
                conflict = (1 - mean.norm(dim=-1) / norms.clamp_min(1e-30)).clamp(0, 1)
                self.statistics = (conflict.detach(), norms.detach())
            z.register_hook(observe)
        return self.down(F.gelu(z))


class Block(nn.Module):
    def __init__(self, dim, heads, width, config=None, index=0):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        if config is not None and config.architecture == "lineage":
            from .lineage import LineageFFN
            self.ff = LineageFFN(dim, width, config.fan_in, config.fan_out, config.seed + 104729 * (index + 1))
        else:
            self.ff = FeedForward(dim, width)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, config, widths=None):
        super().__init__()
        topology = None
        if config.architecture == "lineage" and config.topology and widths is None:
            topology = json.loads(Path(config.topology).read_text())
            if topology.get("format") != "lineage-v1" or len(topology["layers"]) != config.layers:
                raise ValueError("Incompatible topology format or layer count")
            widths = [len(t["ids"]) for t in topology["layers"]]
        widths = widths or config.widths or [config.width] * config.layers
        self.token = nn.Embedding(config.vocab, config.dim)
        self.position = nn.Embedding(config.seq_len, config.dim)
        self.blocks = nn.ModuleList([Block(config.dim, config.heads, w, config, i) for i, w in enumerate(widths)])
        self.norm = nn.LayerNorm(config.dim)
        self.apply(self._initialize)
        if topology:
            for b, graph in zip(self.blocks, topology["layers"]):
                b.ff.import_topology(graph)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    @property
    def widths(self):
        return [b.ff.width if hasattr(b.ff, "width") else b.ff.up.out_features for b in self.blocks]

    def forward(self, tokens):
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            x = block(x)
        return F.linear(self.norm(x), self.token.weight)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def set_probe(self, enabled, count):
        for b in self.blocks:
            b.ff.probe = enabled
            b.ff.probe_tokens = count
            if enabled:
                b.ff.statistics = None


def _migrate(optimizer, old, new, transform):
    """Preserve scalar Adam step and transform moments to the new tensor shape."""
    for group in optimizer.param_groups:
        group["params"] = [new if p is old else p for p in group["params"]]
    previous = optimizer.state.pop(old, {})
    state = {}
    for name, value in previous.items():
        if torch.is_tensor(value) and value.shape == old.shape:
            state[name] = transform(value, 2 if name in {"exp_avg_sq", "max_exp_avg_sq"} else 1)
        else:
            state[name] = value.clone() if torch.is_tensor(value) else value
    if state:
        optimizer.state[new] = state


@torch.no_grad()
def grow(model, optimizer, layer, amount, initializer="zero", noise=0.01):
    """Grow only after backward/step/zero_grad. Exact function preservation for zero-add.

    Split preserves the function at noise=0. Nonzero paired perturbations break
    symmetry but introduce a small, measured output change. Adam moment splitting
    is a documented heuristic, not a guarantee of unchanged training dynamics.
    """
    ff = model.blocks[layer].ff
    old_up, old_down = ff.up, ff.down
    width, dim = old_up.weight.shape
    amount = min(amount, width) if initializer == "split" else amount
    assert amount > 0 and initializer in {"zero", "split", "random"}
    new_width = width + amount
    up = nn.Linear(dim, new_width, device=old_up.weight.device, dtype=old_up.weight.dtype)
    down = nn.Linear(new_width, dim, device=old_up.weight.device, dtype=old_up.weight.dtype)
    Decoder._initialize(up)
    Decoder._initialize(down)
    up.weight[:width].copy_(old_up.weight)
    up.bias[:width].copy_(old_up.bias)
    down.weight[:, :width].copy_(old_down.weight)
    down.bias.copy_(old_down.bias)
    parents = torch.arange(amount, device=old_up.weight.device)
    if initializer == "split":
        if ff.statistics is not None:
            parents = ff.statistics[0].topk(amount).indices
        delta = torch.randn_like(old_up.weight[parents]) * noise / math.sqrt(dim)
        up.weight[parents] = old_up.weight[parents] + delta
        up.weight[width:] = old_up.weight[parents] - delta
        up.bias[width:] = old_up.bias[parents]
        down.weight[:, parents] = old_down.weight[:, parents] / 2
        down.weight[:, width:] = old_down.weight[:, parents] / 2
    elif initializer == "zero":
        down.weight[:, width:].zero_()

    def extend(value, power, axis):
        shape = list(value.shape)
        shape[axis] = new_width
        result = value.new_zeros(shape)
        original = [slice(None)] * value.ndim
        original[axis] = slice(0, width)
        result[tuple(original)] = value
        if initializer == "split":
            tail = [slice(None)] * value.ndim
            tail[axis] = slice(width, None)
            result[tuple(tail)] = value.index_select(axis, parents)
            # Gradient to each cloned incoming parameter is approximately halved.
            if axis == 0:
                result[parents] /= 2 ** power
                result[width:] /= 2 ** power
        return result

    _migrate(optimizer, old_up.weight, up.weight, lambda v, p: extend(v, p, 0))
    _migrate(optimizer, old_up.bias, up.bias, lambda v, p: extend(v, p, 0))
    _migrate(optimizer, old_down.weight, down.weight, lambda v, p: extend(v, p, 1))
    _migrate(optimizer, old_down.bias, down.bias, lambda v, p: v.clone())
    ff.up, ff.down = up, down
    ff.statistics = None
    return amount

