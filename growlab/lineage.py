"""Individual neuron fission with inherited edge sets and persistent identities.

Only existing edges are parameters. Small sparse weight matrices are assembled for
dense GEMM execution; this is an edge-constrained graph, NOT a sparse CUDA kernel.
The number of neurons actually grows; no maximum-width model is preallocated.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import _migrate


class LineageFFN(nn.Module):
    def __init__(self, dim, width, fan_in, fan_out, seed):
        super().__init__()
        self.dim, self.fan_in, self.fan_out = dim, fan_in, fan_out
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("sources", torch.stack([torch.randperm(dim, generator=generator)[:fan_in] for _ in range(width)]))
        self.register_buffer("destinations", torch.stack([torch.randperm(dim, generator=generator)[:fan_out] for _ in range(width)]))
        self.incoming = nn.Parameter(torch.empty(width, fan_in))
        self.outgoing = nn.Parameter(torch.empty(width, fan_out))
        self.bias = nn.Parameter(torch.zeros(width))
        self.output_bias = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.incoming, std=0.02)
        nn.init.normal_(self.outgoing, std=0.02)
        self.register_buffer("ids", torch.arange(width))
        self.register_buffer("parents", torch.full((width,), -1, dtype=torch.long))
        self.register_buffer("generations", torch.zeros(width, dtype=torch.long))
        self.register_buffer("born", torch.zeros(width, dtype=torch.long))
        self.register_buffer("next_id", torch.tensor(width))
        # History columns: step, retired parent, child A, child B, parent's generation.
        self.register_buffer("history", torch.empty(0, 5, dtype=torch.long))
        # Pending columns: child A, child B, due optimizer step.
        self.register_buffer("pending", torch.empty(0, 3, dtype=torch.long))
        self.probe, self.probe_tokens, self.statistics = False, 64, None

    @property
    def width(self):
        return len(self.ids)

    def dense_weights(self):
        up = self.incoming.new_zeros(self.width, self.dim).scatter(1, self.sources, self.incoming)
        down = self.outgoing.new_zeros(self.width, self.dim).scatter(1, self.destinations, self.outgoing).T
        return up, down

    def forward(self, x):
        up, down = self.dense_weights()
        z = F.linear(x, up, self.bias)
        if self.probe and z.requires_grad:
            flat = x.detach().reshape(-1, self.dim).float()
            count = min(self.probe_tokens, len(flat))
            indices = torch.linspace(0, len(flat) - 1, count, device=x.device).long()
            sample = flat[indices][:, self.sources]

            def observe(gradient):
                q = gradient.detach().reshape(-1, self.width)[indices].float()
                mean = torch.einsum("pw,pwk->wk", q, sample) / count
                rms = (q.square() * sample.square().sum(-1)).mean(0).sqrt()
                disagreement = (1 - mean.norm(dim=-1) / rms.clamp_min(1e-30)).clamp(0, 1)
                self.statistics = (disagreement.detach(), rms.detach())
            z.register_hook(observe)
        return F.linear(F.gelu(z), down, self.output_bias)

    def slot(self, neuron_id):
        locations = (self.ids == neuron_id).nonzero().flatten()
        if len(locations) != 1:
            raise ValueError(f"Neuron {neuron_id} is not a live neuron")
        return int(locations[0])

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        # Topology is checkpoint data, including variable-length history/pending.
        for name in ["history", "pending"]:
            if prefix + name in state:
                setattr(self, name, torch.empty_like(state[prefix + name], device=self.ids.device))
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    @torch.no_grad()
    def split(self, optimizer, neuron_id, step, noise):
        p = self.slot(neuron_id)
        if self.pending.numel() and bool((self.pending[:, :2] == neuron_id).any()):
            raise ValueError("Cannot re-split before pending specialization is applied")
        a, b = int(self.next_id), int(self.next_id) + 1
        old_generation = int(self.generations[p])
        sources, destinations = self.sources[p].tolist(), self.destinations[p].tolist()

        def incoming_moment(value, power):
            result = torch.cat([value, value[p:p+1]], dim=0).clone()
            result[p] /= 2 ** power
            result[-1] /= 2 ** power
            return result

        def outgoing_moment(value, power):
            return torch.cat([value, value[p:p+1]], dim=0).clone()

        for name in ["incoming", "bias", "outgoing"]:
            old = getattr(self, name)
            values = torch.cat([old, old[p:p+1]], dim=0).clone()
            if name == "outgoing":
                values[p] /= 2
                values[-1] /= 2
            new = nn.Parameter(values)
            _migrate(optimizer, old, new, outgoing_moment if name == "outgoing" else incoming_moment)
            setattr(self, name, new)
        # Unrelated rows/edges and their optimizer states have not changed.
        for name in ["sources", "destinations", "parents", "generations", "born"]:
            value = getattr(self, name)
            setattr(self, name, torch.cat([value, value[p:p+1]], dim=0).clone())
        self.ids = torch.cat([self.ids, self.ids.new_tensor([b])])
        self.ids[p] = a
        for index in [p, self.width - 1]:
            self.parents[index] = neuron_id
            self.generations[index] = old_generation + 1
            self.born[index] = step
        self.next_id.add_(2)
        self.history = torch.cat([self.history, self.history.new_tensor([[step, neuron_id, a, b, old_generation]])])
        if noise > 0:
            self.pending = torch.cat([self.pending, self.pending.new_tensor([[a, b, step + 1]])])
        self.statistics = None
        return {"kind": "neuron_split", "parent_id": neuron_id, "children": [a, b],
                "parent_generation": old_generation, "sources": sources, "destinations": destinations,
                "amount": 1, "new_edges": self.fan_in + self.fan_out}

    @torch.no_grad()
    def specialize(self, step, noise):
        """After a child's first optimizer update, perturb inherited incoming edges only."""
        events, remaining = [], []
        for a, b, due in self.pending.tolist():
            if due > step:
                remaining.append([a, b, due])
                continue
            pa, pb = self.slot(a), self.slot(b)
            delta = torch.randn_like(self.incoming[pa]) * noise / math.sqrt(self.fan_in)
            self.incoming[pa].add_(delta)
            self.incoming[pb].sub_(delta)
            events.append({"children": [a, b], "noise": noise, "delta_norm": float(delta.norm())})
        self.pending = self.pending.new_tensor(remaining).reshape(-1, 3)
        return events

    def topology(self):
        return {name: getattr(self, name).tolist() for name in
                ["sources", "destinations", "ids", "parents", "generations", "born", "next_id", "history"]}

    @torch.no_grad()
    def import_topology(self, topology):
        """Fixed-from-scratch control imports graph/lineage metadata, never learned weights."""
        for name, values in topology.items():
            if name not in {"sources", "destinations", "ids", "parents", "generations", "born", "next_id", "history"}:
                raise ValueError(f"Not topology metadata: {name}")
            target = getattr(self, name)
            value = torch.tensor(values, dtype=target.dtype, device=target.device)
            if name == "history":
                value = value.reshape(-1, 5)
            setattr(self, name, value)
        if self.sources.shape != self.incoming.shape or self.destinations.shape != self.outgoing.shape:
            raise ValueError("Imported topology shape does not match edge parameter shapes")
        for endpoints in [self.sources, self.destinations]:
            if endpoints.min() < 0 or endpoints.max() >= self.dim:
                raise ValueError("Invalid residual-channel endpoint")
            if any(len(set(row)) != len(row) for row in endpoints.tolist()):
                raise ValueError("Duplicate edges are not allowed")


def export_topology(model):
    return {"format": "lineage-v1", "layers": [b.ff.topology() for b in model.blocks]}
