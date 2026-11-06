"""Measure training throughput (steps/s) on this machine, to size the M2 runs.

Usage: python scripts/benchmark.py            # auto device
       python scripts/benchmark.py --device cpu
"""

import argparse
import time

import torch

from correlated_pfn.data import sample_tasks
from correlated_pfn.model import CorrelatedPFN, ModelConfig, joint_nll
from correlated_pfn.train import pick_device


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


p = argparse.ArgumentParser()
p.add_argument("--device", default="auto")
p.add_argument("--steps", type=int, default=30)
args = p.parse_args()
device = pick_device(args.device)
print(f"device: {device}")

for batch in (64, 128, 256):
    model = CorrelatedPFN(ModelConfig()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    gen = torch.Generator(device=device).manual_seed(0)
    for i in range(args.steps + 5):
        if i == 5:  # skip warm-up steps
            sync(device)
            t0 = time.perf_counter()
        tb = sample_tasks(batch, 50, 64, generator=gen, device=device)  # N = 50: the slowest case
        loss = joint_nll(*model(tb.xc, tb.yc, tb.xt), tb.yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    sync(device)
    rate = args.steps / (time.perf_counter() - t0)
    print(f"batch {batch:>4}: {rate:6.1f} steps/s  ->  50k steps in {50_000 / rate / 60:5.0f} min")
