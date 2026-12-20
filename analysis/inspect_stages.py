"""One-off stage inspection for negative controls, extended screen, recall shift."""
import json
from pathlib import Path


def val_series(d):
    pts = []
    p = Path(d) / "metrics.jsonl"
    if p.exists():
        for line in open(p):
            m = json.loads(line)
            if "validation" in m:
                pts.append(m)
    return pts


def events(d):
    p = Path(d) / "events.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


print("=== H6 negative controls (seed 17) ===")
for task in ["noise", "copy", "reverse"]:
    for arm in ["small", "adaptive", "scheduled", "random", "large", "final_static"]:
        d = f"runs/negative-controls/{task}/s17/{arm}"
        if Path(d).exists():
            pts = val_series(d)
            ev = events(d)
            v = pts[-1]["validation"]["loss"] if pts else None
            print(f"{task:8s} {arm:13s} val={v:.4f} events={len(ev)} growth={sum(e['amount'] for e in ev)}")

print()
print("=== H7 recall shift (seed 17) ===")
for arm in ["adaptive", "shift_adaptive", "shift_fixed"]:
    d = f"runs/extended-recall/recall/s17/{arm}"
    if Path(d).exists():
        pts = val_series(d)
        ev = events(d)
        pre = [p["validation"]["loss"] for p in pts if p["step"] <= 600]
        post = [p["validation"]["loss"] for p in pts if p["step"] > 600]
        v0 = pts[-1]["validation"]["loss"]
        print(f"{arm:15s} final={v0:.4f} pre_shift_min={min(pre):.4f} "
              f"post_shift={post[0]:.4f}->{post[-1]:.4f} events={len(ev)} "
              f"growth={sum(e['amount'] for e in ev)}")
        keys = [k for k in pts[-1] if k != "validation"]
        if "validation_original" in pts[-1]:
            print(f"   validation_original at final: {pts[-1]['validation_original']}")

print()
print("=== H8 extended tinystories screen (seed 109) ===")
base = Path("runs/extended-tinystories/tinystories/s109")
rows = []
for d in sorted(base.iterdir()):
    if not (d / "metrics.jsonl").exists():
        continue
    pts = val_series(d)
    ev = events(d)
    rows.append((d.name, pts[-1]["validation"]["loss"] if pts else None,
                 len(ev), sum(e["amount"] for e in ev)))
ref = dict((name, v) for name, v, _, _ in rows).get("adaptive")
for name, v, n, g in rows:
    delta = f"{v - ref:+.4f}" if (v is not None and ref is not None) else ""
    print(f"{name:15s} val={v:.4f} ({delta:>8s} vs adaptive) events={n} growth={g}")