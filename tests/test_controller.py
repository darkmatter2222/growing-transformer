import torch
from growlab.controller import Controller


def test_threshold_patience_cooldown_and_cap(tiny):
    tiny.threshold, tiny.patience, tiny.cooldown = 0.5, 2, 5
    ctl = Controller(tiny)
    stats = [(torch.tensor([0.8]), torch.tensor([1.0])), (torch.tensor([0.1]), torch.tensor([1.0]))]
    ctl.observe(stats)
    assert ctl.choose(2, [4, 4]) is None
    ctl.observe(stats)
    assert ctl.choose(2, [4, 4]) == 0
    ctl.accepted(2, 0)
    ctl.observe(stats)
    ctl.observe(stats)
    assert ctl.choose(4, [4, 4]) is None
    assert ctl.choose(7, [16, 16]) is None
    assert ctl.choose(7, [6, 4]) == 0


def test_no_gradient_does_not_trigger(tiny):
    tiny.threshold = 0.5
    ctl = Controller(tiny)
    ctl.observe([(torch.ones(4), torch.zeros(4))] * 2)
    assert ctl.choose(2, [4, 4]) is None


def test_controller_resume_random_sequence(tiny):
    tiny.policy = "random"
    first, second = Controller(tiny), Controller(tiny)
    first.choose(2, [4, 4])
    second.load_state_dict(first.state_dict())
    assert [first.choose(4, [4, 4]) for _ in range(20)] == [second.choose(4, [4, 4]) for _ in range(20)]
