import pytest
import torch
from growlab.model import Decoder, grow
from growlab.train import autocast


def populated(c):
    model = Decoder(c)
    opt = torch.optim.AdamW(model.parameters())
    x = torch.randint(c.vocab, (2, c.seq_len))
    for _ in range(3):
        model(x).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return model, opt, x


@pytest.mark.parametrize("initializer", ["zero", "split"])
def test_function_preserving_growth(tiny, initializer):
    model, opt, x = populated(tiny)
    before = model(x).detach()
    count = model.parameter_count()
    grow(model, opt, 0, 2, initializer, noise=0)
    torch.testing.assert_close(model(x), before, atol=2e-5, rtol=2e-5)
    assert model.widths == [6, 4]
    assert model.parameter_count() == count + 2 * (2 * tiny.dim + 1)


def test_moments_and_parameter_registration(tiny):
    model, opt, x = populated(tiny)
    ff = model.blocks[0].ff
    old = ff.up.weight
    moments = {k: v.clone() for k, v in opt.state[old].items()}
    unaffected = model.blocks[1].ff.up.weight
    untouched = opt.state[unaffected]["exp_avg"].clone()
    grow(model, opt, 0, 2)
    new = ff.up.weight
    assert old not in opt.state
    assert all(p is not old for g in opt.param_groups for p in g["params"])
    assert set(model.parameters()) == {p for g in opt.param_groups for p in g["params"]}
    for k in ["exp_avg", "exp_avg_sq"]:
        torch.testing.assert_close(opt.state[new][k][:4], moments[k])
        assert torch.count_nonzero(opt.state[new][k][4:]) == 0
    torch.testing.assert_close(opt.state[new]["step"], moments["step"])
    torch.testing.assert_close(opt.state[unaffected]["exp_avg"], untouched)
    model(x).square().mean().backward()
    opt.step()
    assert torch.isfinite(model(x)).all()


def test_new_dimensions_receive_gradients(tiny):
    model, opt, x = populated(tiny)
    grow(model, opt, 0, 2)
    ff = model.blocks[0].ff
    model(x).square().mean().backward()
    assert ff.down.weight.grad[:, 4:].abs().sum() > 0
    # Zero outgoing weights delay new incoming gradients by one update.
    opt.step()
    opt.zero_grad(set_to_none=True)
    model(x).square().mean().backward()
    assert ff.up.weight.grad[4:].abs().sum() > 0


def test_causal_attention(tiny):
    model = Decoder(tiny).eval()
    x = torch.randint(tiny.vocab, (1, tiny.seq_len))
    y = x.clone()
    y[:, 8:] = (y[:, 8:] + 1) % tiny.vocab
    torch.testing.assert_close(model(x)[:, :8], model(y)[:, :8])


def test_probe_is_bounded_and_does_not_change_outputs(tiny):
    model = Decoder(tiny)
    x = torch.randint(tiny.vocab, (2, tiny.seq_len))
    reference = model(x).detach()
    model.set_probe(True, 8)
    logits = model(x)
    torch.testing.assert_close(logits, reference)
    logits.square().mean().backward()
    for block in model.blocks:
        conflict, norm = block.ff.statistics
        assert conflict.shape == (tiny.width,)
        assert torch.isfinite(conflict).all()
        assert ((conflict >= 0) & (conflict <= 1)).all()
        assert (norm >= 0).all()


def test_split_breaks_symmetry(tiny):
    model, opt, x = populated(tiny)
    before = model(x).detach()
    grow(model, opt, 0, 2, "split", noise=0.01)
    ff = model.blocks[0].ff
    assert not torch.equal(ff.up.weight[:2], ff.up.weight[4:])
    assert (model(x) - before).abs().max() < 0.01


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_bf16_growth_backward(tiny):
    tiny.device, tiny.precision = "cuda", "bf16"
    model = Decoder(tiny).cuda()
    opt = torch.optim.AdamW(model.parameters())
    x = torch.randint(tiny.vocab, (2, tiny.seq_len), device="cuda")
    for _ in range(3):
        with autocast(tiny):
            logits = model(x)
        logits.float().square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        grow(model, opt, 0, 2)
    assert torch.isfinite(model(x)).all()
