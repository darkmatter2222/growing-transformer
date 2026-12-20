"""Download a pinned TinyStories subset; tokenize using training stories only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def prepare(root, train_count=50000, heldout_count=2000, vocab=2048, revision=None, local=None):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    root = Path(root)
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite {root}; choose a new data directory")
    if local:
        texts = [json.loads(line)["text"] for line in Path(local).read_text().splitlines() if line.strip()]
        train_source = ({"text": t} for t in texts[:train_count])
        heldout_source = ({"text": t} for t in texts[train_count:])
        origin = {"source": str(local), "source_sha256": hashlib.sha256(Path(local).read_bytes()).hexdigest()}
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        repo = "roneneldan/TinyStories"
        revision = HfApi().dataset_info(repo, revision=revision or "main").sha
        train_source = load_dataset(repo, revision=revision, split="train", streaming=True)
        heldout_source = load_dataset(repo, revision=revision, split="validation", streaming=True)
        origin = {"source": repo, "revision": revision, "license": "cdla-sharing-1.0", "source_splits": ["train", "validation"]}
    seen, splits = set(), {"train": [], "validation": [], "test": []}
    for row in train_source:
        text = row["text"].strip()
        key = digest(text)
        if text and key not in seen:
            seen.add(key)
            splits["train"].append(text)
        if len(splits["train"]) >= train_count:
            break
    for row in heldout_source:
        text = row["text"].strip()
        key = digest(text)
        target = "validation" if int(key[:8], 16) % 2 == 0 else "test"
        if text and key not in seen and len(splits[target]) < heldout_count:
            seen.add(key)
            splits[target].append(text)
        if min(len(splits["validation"]), len(splits["test"])) >= heldout_count:
            break
    if len(splits["train"]) < train_count or min(len(splits["validation"]), len(splits["test"])) < heldout_count:
        raise ValueError("Source exhausted before requested unique split counts")
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(splits["train"], trainer=trainers.BpeTrainer(vocab_size=vocab, special_tokens=["[UNK]", "[EOS]"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    assert tokenizer.get_vocab_size() <= 65536
    root.mkdir(parents=True)
    tokenizer.save(str(root / "tokenizer.json"))
    manifest = dict(origin, vocab_size=tokenizer.get_vocab_size(), dtype="uint16", dedup="exact normalized-whitespace SHA256; no semantic dedup", splits={})
    eos = tokenizer.token_to_id("[EOS]")
    for split, stories in splits.items():
        count = 0
        path = root / f"{split}.bin"
        with path.open("wb") as f:
            for story in stories:
                ids = tokenizer.encode(story).ids + [eos]
                np.array(ids, dtype=np.uint16).tofile(f)
                count += len(ids)
        (root / f"{split}.ids.json").write_text(json.dumps([digest(t) for t in stories]))
        manifest["splits"][split] = {"stories": len(stories), "tokens": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest["tokenizer_sha256"] = hashlib.sha256((root / "tokenizer.json").read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/tinystories")
    p.add_argument("--train-stories", type=int, default=50000)
    p.add_argument("--heldout-stories", type=int, default=2000)
    p.add_argument("--vocab", type=int, default=2048)
    p.add_argument("--revision")
    p.add_argument("--local-jsonl", help="Offline test fixture: train stories first, heldout thereafter")
    a = p.parse_args()
    prepare(a.out, a.train_stories, a.heldout_stories, a.vocab, a.revision, a.local_jsonl)


if __name__ == "__main__":
    main()
