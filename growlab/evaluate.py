"""Evaluate a frozen completed checkpoint. Test evaluation is an explicit final stage."""
import argparse
import json
from pathlib import Path
import torch
from .config import Config
from .model import Decoder
from .data import Batches
from .train import evaluate, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    root = Path(a.run)
    summary = json.loads((root / "summary.json").read_text())
    if summary["status"] != "completed":
        raise SystemExit("Finalize only a completed run")
    c = Config(**json.loads((root / "config.json").read_text()))
    c.device = a.device
    if c.task == "tinystories" and Batches(c, a.split).manifest != json.loads((root / "data_manifest.json").read_text()):
        raise SystemExit("Dataset manifest changed since training")
    state = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
    if state["step"] != summary["step"]:
        raise SystemExit("Summary and checkpoint differ")
    if a.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(a.device).index or 0)
    torch.set_num_threads(c.threads)
    model = Decoder(c, state["widths"]).to(a.device)
    model.load_state_dict(state["model"])
    result = dict(evaluate(model, c, a.split, state["step"]), step=state["step"], split=a.split)
    write_json(root / f"{a.split}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
