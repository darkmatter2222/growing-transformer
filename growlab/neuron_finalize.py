"""Explicit final-test stage for a frozen lineage campaign; never trains or selects."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from .neuron_report import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    for file in sorted(Path(a.root).rglob("summary.json")):
        config = json.loads((file.parent / "config.json").read_text())
        summary = json.loads(file.read_text())
        if config.get("architecture") != "lineage" or summary["status"] != "completed":
            continue
        subprocess.run([sys.executable, "-m", "growlab.evaluate", "--run", str(file.parent),
                        "--split", "test", "--device", a.device], check=True)
    summarize(a.root)


if __name__ == "__main__":
    main()
