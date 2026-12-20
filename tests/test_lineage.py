from dataclasses import replace
import json
import pytest
import torch
from growlab.config import Config
from growlab.lineage import LineageFFN, export_topology
from growlab.model import Decoder
from growlab.neuron_controller import NeuronController
from growlab.neuron_suite import plan
from growlab.neuron_report import summarize
from growlab.train import run


def recipe(tiny, **changes):
    return replace(tiny, architecture="lineage", initializer="split", increment=1,
                   fan_in=4, fan_out=3, **changes)


def update(ff, optimizer, x):
    ff(x).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def test_single_parent_inherits_edges_output_and_adam():
    torch.manual_seed(9)
    ff = LineageFFN(16, 10, 4, 3, 23)
    opt = torch.optim.AdamW(ff.parameters(), foreach=False)
    x = torch.randn(2, 8, 16)
    update(ff, opt, x)
    before = ff(x).detach()
    weights = {n: p.detach().clone() for n, p in ff.named_parameters()}
    states = {n: {k: v.clone() for k, v in opt.state[p].items()} for n, p in ff.named_parameters()}
    originals = dict(ff.named_parameters())
    sources, destinations = ff.sources.clone(), ff.destinations.clone()
    event = ff.split(opt, 3, 2, 0.002)
    assert ff.width == 11 and event["children"] == [10, 11]
    assert ff.ids.tolist() == [0, 1, 2, 10, 4, 5, 6, 7, 8, 9, 11]
    torch.testing.assert_close(ff(x), before, atol=1e-8, rtol=1e-5)
    other = [0, 1, 2, 4, 5, 6, 7, 8, 9]
    for n in ["incoming", "bias", "outgoing"]:
        p = getattr(ff, n)
        assert originals[n] not in opt.state
        assert any(p is item for group in opt.param_groups for item in group["params"])
        torch.testing.assert_close(p[other], weights[n][other], atol=0, rtol=0)
        torch.testing.assert_close(p[3], p[-1], atol=0, rtol=0)
        torch.testing.assert_close(p[3], weights[n][3] / (2 if n == "outgoing" else 1), atol=0, rtol=0)
        for k in ["exp_avg", "exp_avg_sq"]:
            torch.testing.assert_close(opt.state[p][k][other], states[n][k][other], atol=0, rtol=0)
        assert opt.state[p]["step"] == states[n]["step"]
    assert ff.output_bias is originals["output_bias"]
    for endpoints, old in [(ff.sources, sources), (ff.destinations, destinations)]:
        assert torch.equal(endpoints[:10], old)
        assert torch.equal(endpoints[-1], old[3])
    assert sum(p.numel() for p in ff.parameters()) == 11 * (4 + 3 + 1) + 16
    with pytest.raises(ValueError, match="not a live"):
        ff.slot(3)


def test_delayed_specialization_descendants_and_absent_edges():
    torch.manual_seed(4)
    ff = LineageFFN(16, 10, 4, 3, 23)
    opt = torch.optim.AdamW(ff.parameters(), foreach=False)
    x = torch.randn(2, 8, 16)
    original_sources, original_destinations = ff.sources[3].clone(), ff.destinations[3].clone()
    ff.split(opt, 3, 2, 0.01)
    assert ff.specialize(2, 0.01) == []
    with pytest.raises(ValueError, match="pending"):
        ff.split(opt, 10, 2, 0.01)
    update(ff, opt, x)
    assert torch.equal(ff.incoming[3], ff.incoming[-1])
    assert len(ff.specialize(3, 0.01)) == 1
    assert not torch.equal(ff.incoming[3], ff.incoming[-1])
    assert ff.split(opt, 10, 4, 0)["children"] == [12, 13]
    assert ff.generations[ff.slot(12)] == 2
    for child in [11, 12, 13]:
        assert torch.equal(ff.sources[ff.slot(child)], original_sources)
        assert torch.equal(ff.destinations[ff.slot(child)], original_destinations)
    for _ in range(3):
        update(ff, opt, x)
    up, down = ff.dense_weights()
    allowed_up = torch.zeros_like(up, dtype=torch.bool).scatter(1, ff.sources, True)
    allowed_down = torch.zeros_like(down.T, dtype=torch.bool).scatter(1, ff.destinations, True).T
    assert torch.count_nonzero(up[~allowed_up]) == 0
    assert torch.count_nonzero(down[~allowed_down]) == 0


def test_zero_noise_twins_stay_symmetric():
    ff = LineageFFN(16, 10, 4, 3, 23)
    opt = torch.optim.AdamW(ff.parameters(), foreach=False)
    ff.split(opt, 3, 2, 0)
    for step in range(3, 7):
        update(ff, opt, torch.randn(2, 8, 16))
        assert ff.specialize(step, 0) == []
    for p in [ff.incoming, ff.outgoing, ff.bias]:
        torch.testing.assert_close(p[3], p[-1], atol=1e-8, rtol=1e-6)


def test_pressure_is_per_neuron_with_cooldown_and_cap(tiny):
    c = recipe(tiny, width=10, threshold=0.8, patience=2, cooldown=10)
    m, control = Decoder(c), NeuronController(c)
    for block in m.blocks:
        block.ff.statistics = (torch.zeros(10), torch.ones(10))
    m.blocks[1].ff.statistics[0][7] = 0.95
    control.observe(m)
    assert control.choose(m, 2) is None
    control.observe(m)
    assert control.choose(m, 4) == (1, 7)  # layer mean is only .095
    opt = torch.optim.AdamW(m.parameters())
    m.blocks[1].ff.split(opt, 7, 4, 0)
    control.retired(1, 7)
    assert (1, 7) not in control.eligible(m, 4)
    assert (1, 10) not in control.eligible(m, 12)
    assert (1, 10) in control.eligible(m, 14)
    c.max_width = 11
    assert all(layer != 1 for layer, _ in control.eligible(m, 14))
    for block in m.blocks:
        block.ff.statistics = (torch.ones(block.ff.width), torch.zeros(block.ff.width))
    control.observe(m)
    assert control.choose(m, 20) is None


def test_real_probe_backpropagates_per_neuron():
    ff = LineageFFN(16, 10, 4, 3, 23)
    ff.probe = True
    ff(torch.randn(2, 8, 16)).square().mean().backward()
    score, norm = ff.statistics
    assert score.shape == norm.shape == (10,)
    assert torch.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()
    assert (norm > 0).all()


def checkpoint(path):
    return torch.load(path / "last.pt", weights_only=False)


def test_checkpoint_pending_birth_exact_replay_and_budget(tiny, tmp_path):
    c = recipe(tiny)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    a = run(c, full)
    run(c, resumed, stop_after=2)
    assert any(v.numel() for k, v in checkpoint(resumed)["model"].items() if k.endswith("pending"))
    run(c, resumed, resume=True)
    left, right = checkpoint(full), checkpoint(resumed)
    for name in left["model"]:
        torch.testing.assert_close(left["model"][name], right["model"][name], rtol=0, atol=0)
    assert left["controller"] == right["controller"]
    assert left["data_rng"] == right["data_rng"]
    assert left["parameter_tokens"] == right["parameter_tokens"]
    for file in ["events.jsonl", "specialization.jsonl"]:
        assert (full / file).read_text() == (resumed / file).read_text()
    replay = tmp_path / "replay"
    run(replace(c, policy="replay", replay=str(full / "events.jsonl")), replay)
    for name, value in checkpoint(replay)["model"].items():
        torch.testing.assert_close(value, left["model"][name], rtol=0, atol=0)
    b = run(replace(c, policy="random_replay", replay=str(full / "events.jsonl")), tmp_path / "random")
    assert a["parameter_tokens"] == b["parameter_tokens"]
    assert a["parameters"] == b["parameters"]


def test_final_static_imports_graph_not_trained_weights(tiny, tmp_path):
    c = recipe(tiny)
    out = tmp_path / "adaptive"
    a = run(c, out)
    static = replace(c, policy="fixed", topology=str(out / "topology.json"))
    m = Decoder(static)
    assert export_topology(m) == json.loads((out / "topology.json").read_text())
    assert not torch.equal(m.blocks[0].ff.incoming, checkpoint(out)["model"]["blocks.0.ff.incoming"])
    result = run(static, tmp_path / "static")
    assert result["parameters"] == a["parameters"]
    assert not (tmp_path / "static/events.jsonl").exists()
    cap = replace(c, max_parameters=Decoder(c).parameter_count())
    assert run(cap, tmp_path / "cap")["widths"] == [4, 4]


def test_neuron_suite_plans_and_report(tiny, tmp_path):
    c = recipe(tiny)
    for tier in ["smoke", "pilot", "core", "screen"]:
        for name, variant, dependency in plan(c, tier, [17]):
            if dependency == "events":
                variant.replay = "events.jsonl"
            if dependency == "topology":
                variant.topology = "topology.json"
            variant.validate()
    run(c, tmp_path / "recall/s17/adaptive")
    run(replace(c, policy="fixed"), tmp_path / "recall/s17/small")
    results = summarize(tmp_path)
    result = next(r for r in results if r["id"] == "N1")
    assert result["n"] == 1 and result["status"].startswith("INCONCLUSIVE")
    legacy = json.loads((tmp_path / "hypotheses.json").read_text())
    assert all(row["n"] == 0 for row in legacy)


def test_multiple_births_per_check_and_symmetric_replay(tiny, tmp_path):
    c = recipe(tiny, splits_per_check=2)
    out = tmp_path / "adaptive"
    a = run(c, out)
    events = [json.loads(s) for s in (out / "events.jsonl").read_text().splitlines()]
    assert len(events) == 8
    b = run(replace(c, policy="replay", specialization_noise=0,
                    replay=str(out / "events.jsonl")), tmp_path / "symmetric")
    assert a["parameter_tokens"] == b["parameter_tokens"]
    assert a["lineage"]["mean_sibling_input_distance"] > 0
    assert b["lineage"]["mean_sibling_input_distance"] < 1e-7


def test_lineage_uses_same_tokenized_data_pipeline(tiny, tmp_path):
    from growlab.prepare import prepare
    source = tmp_path / "stories.jsonl"
    source.write_text("".join(json.dumps({"text": f"A child named person{i} played in town{i}."}) + "\n" for i in range(100)))
    data = tmp_path / "prepared"
    prepare(data, train_count=20, heldout_count=10, vocab=300, local=source)
    manifest = json.loads((data / "manifest.json").read_text())
    c = recipe(tiny, task="tinystories", data_dir=str(data), vocab=manifest["vocab_size"])
    result = run(c, tmp_path / "training")
    assert result["status"] == "completed"
    assert json.loads((tmp_path / "training/data_manifest.json").read_text()) == manifest
    assert result["lineage"]["birth_events"] > 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_lineage_cuda_bf16(tiny, tmp_path):
    c = recipe(tiny, device="cuda", precision="bf16")
    result = run(c, tmp_path / "cuda")
    assert result["status"] == "completed" and result["lineage"]["birth_events"] > 0
    events = [json.loads(s) for s in (tmp_path / "cuda/events.jsonl").read_text().splitlines()]
    assert max(e["max_logit_drift"] for e in events) < 0.02
