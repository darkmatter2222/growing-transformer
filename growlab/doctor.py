"""Verify the actual training GPU and execute BF16 forward/backward kernels."""
import argparse
import json
import platform
import torch
from .config import Config
from .model import Decoder, grow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-other-gpu", action="store_true")
    p.add_argument("--architecture", choices=["dense", "lineage"], default="dense")
    a = p.parse_args()
    report = {"python": platform.python_version(), "torch": torch.__version__, "runtime": torch.version.cuda, "device": a.device}
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. Install a Blackwell-capable PyTorch wheel; no CPU fallback.")
        torch.cuda.set_device(torch.device(a.device).index or 0)
        name = torch.cuda.get_device_name()
        if "5090" not in name and not a.allow_other_gpu:
            raise SystemExit(f"Expected RTX 5090, found {name}. Select CUDA_VISIBLE_DEVICES correctly.")
        report.update(gpu=name, capability=torch.cuda.get_device_capability(), architectures=torch.cuda.get_arch_list(),
                      free_gb=torch.cuda.mem_get_info()[0] / 1024**3)
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("BF16 unsupported")
    c = Config(device=a.device, dim=32, layers=2, heads=2, width=16, seq_len=32, pairs=4,
               architecture=a.architecture, initializer="split" if a.architecture == "lineage" else "zero",
               increment=1, fan_in=8, fan_out=8)
    model = Decoder(c).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters())
    from .train import autocast
    for step in range(1, 4):
        x = torch.randint(c.vocab, (2, 32), device=a.device)
        with autocast(c):
            loss = model(x).float().square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if c.architecture == "lineage":
            ff = model.blocks[0].ff
            ff.specialize(step, c.specialization_noise)
            ff.split(optimizer, int(ff.ids[0]), step, c.specialization_noise)
        else:
            grow(model, optimizer, 0, 4)
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    report["forward_backward_growth"] = "passed"
    report["architecture"] = c.architecture
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

