import json
import pytest
import torch
from growlab.data import Batches
from growlab.prepare import prepare


@pytest.mark.parametrize("task", ["recall", "copy", "reverse", "noise"])
def test_data_stream_determinism_and_separation(tiny, task):
    tiny.task = task
    a, b = Batches(tiny), Batches(tiny)
    ax, ay = a.batch()
    bx, by = b.batch()
    assert torch.equal(ax, bx) and torch.equal(ay, by)
    vx, _ = Batches(tiny, "validation").batch()
    assert not torch.equal(ax, vx)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.batch()[0], b.batch()[0])


def test_recall_labels_are_correct_and_not_inserted_as_answers(tiny):
    x, y = Batches(tiny).batch()
    n = tiny.pairs
    for sample, labels in zip(x, y):
        mapping = dict(zip(sample[:2*n:2].tolist(), sample[1:2*n:2].tolist()))
        for i in range(2*n, 3*n):
            assert labels[i].item() == mapping[sample[i].item()]
        assert (labels[:2*n] == -100).all()
        assert (labels[3*n:] == -100).all()


def test_tokenization_and_split_manifest(tmp_path):
    source = tmp_path / "stories.jsonl"
    source.write_text("".join(json.dumps({"text": f"A child named person{i} played with a red ball in town{i}."}) + "\n" for i in range(100)))
    root = tmp_path / "prepared"
    prepare(root, train_count=20, heldout_count=10, vocab=300, local=source)
    sets = [set(json.loads((root / f"{s}.ids.json").read_text())) for s in ["train", "validation", "test"]]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["vocab_size"] <= 300
    assert all(v["tokens"] > 0 for v in manifest["splits"].values())
    from growlab.config import Config
    c = Config(task="tinystories", data_dir=str(root), vocab=manifest["vocab_size"], seq_len=16, batch=2)
    for split in ["train", "validation", "test"]:
        x, y = Batches(c, split).batch()
        assert x.shape == y.shape == (2, 16)
        assert torch.equal(x[:, 1:], y[:, :-1])
        assert x.max() < c.vocab
    with pytest.raises(FileExistsError):
        prepare(root, local=source)
