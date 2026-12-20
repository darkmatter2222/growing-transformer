from dataclasses import replace
import json
import pytest
import torch
from growlab.train import run
from growlab.report import build, verdict
from growlab.suite import plan


def read_checkpoint(path):
    return torch.load(path / "last.pt", weights_only=False)


def test_training_and_exact_cpu_resume(tiny, tmp_path):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    result = run(tiny, full)
    assert result["status"] == "completed"
    assert sum(result["widths"]) > 8
    partial = run(tiny, resumed, stop_after=4)
    assert partial["status"] == "interrupted"
    run(tiny, resumed, resume=True)
    a, b = read_checkpoint(full), read_checkpoint(resumed)
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
    assert a["widths"] == b["widths"]
    assert a["data_rng"] == b["data_rng"]
    assert a["parameter_tokens"] == b["parameter_tokens"]
    assert (full / "events.jsonl").read_text() == (resumed / "events.jsonl").read_text()
    with pytest.raises(FileExistsError):
        run(tiny, full)
    with pytest.raises(ValueError, match="Resume config mismatch"):
        run(replace(tiny, lr=0.05), full, resume=True)


def test_replay_matches_parameter_token_budget(tiny, tmp_path):
    adaptive = tmp_path / "adaptive"
    a = run(tiny, adaptive)
    c = replace(tiny, policy="random_replay", replay=str(adaptive / "events.jsonl"))
    b = run(c, tmp_path / "replay")
    assert a["parameter_tokens"] == b["parameter_tokens"]
    assert a["parameters"] == b["parameters"]


def test_parameter_cap_prevents_growth(tiny, tmp_path):
    from growlab.model import Decoder
    c = replace(tiny, max_parameters=Decoder(tiny).parameter_count())
    result = run(c, tmp_path / "cap")
    assert result["widths"] == [4, 4]


def test_partial_run_is_not_reported_as_success(tiny, tmp_path):
    run(tiny, tmp_path / "recall/s17/adaptive", stop_after=4)
    rows = build(tmp_path)
    assert rows[0]["status"] == "interrupted"
    hypotheses = json.loads((tmp_path / "hypotheses.json").read_text())
    assert all(h["n"] == 0 for h in hypotheses)
    assert "INCONCLUSIVE" in (tmp_path / "REPORT.md").read_text()


def test_report_pairs_adaptive_with_baseline(tiny, tmp_path):
    # Regression: report.py must recognize task/seed/adaptive names on every platform.
    # Path.relative_to yields backslashes on Windows, so a literal "/adaptive" suffix
    # check silently matched nothing and reported n=0 pairs despite valid runs.
    run(tiny, tmp_path / "recall" / "s17" / "adaptive")
    run(replace(tiny, policy="fixed"), tmp_path / "recall" / "s17" / "small")
    build(tmp_path)
    hypotheses = json.loads((tmp_path / "hypotheses.json").read_text())
    h1 = next(h for h in hypotheses if h["id"] == "H1" and h["task"] == "recall")
    assert h1["n"] == 1
    assert h1["mean_loss_improvement"] is not None


def test_verdict_requires_final_data_and_five_seeds():
    assert verdict([0.1] * 3, True)[0].startswith("INCONCLUSIVE")
    assert verdict([0.1] * 5, False)[0].startswith("INCONCLUSIVE")
    assert verdict([0.1] * 5, True)[0].startswith("SUPPORTED")
    assert verdict([-0.1] * 5, True)[0].startswith("NOT SUPPORTED")


def test_all_plans_validate_except_unresolved_replay():
    for tier in ["smoke", "pilot", "core", "extended"]:
        jobs = plan(tier, ["recall", "noise", "tinystories"], [17], "cpu", "data/missing")
        assert len(jobs) < 50
        for _, c, dependency in jobs:
            if dependency == "events":
                c.replay = "placeholder/events.jsonl"
            c.validate()


def test_resume_invalidates_old_test_result(tiny, tmp_path):
    out = tmp_path / "run"
    run(tiny, out, stop_after=4)
    (out / "test.json").write_text(json.dumps({"step": 4, "loss": 0.01}))
    run(tiny, out, resume=True)
    assert not (out / "test.json").exists()


def test_fixed_run_does_not_grow(tiny, tmp_path):
    out = tmp_path / "fixed"
    summary = run(replace(tiny, policy="fixed"), out)
    assert summary["widths"] == [4, 4]
    assert not (out / "events.jsonl").exists()
