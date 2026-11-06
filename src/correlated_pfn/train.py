"""Train a CorrelatedPFN on freshly sampled GP tasks.

    python -m correlated_pfn.train --name full_r32_s0 --rank 32 --seed 0
    python -m correlated_pfn.train --name diag_s0 --rank 0 --seed 0

Writes runs/<name>/{config.json, log.csv, model.pt}.
"""

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .data import TaskBatch, sample_tasks
from .model import CorrelatedPFN, ModelConfig, joint_nll


@dataclass
class TrainConfig:
    name: str = "debug"
    seed: int = 0
    steps: int = 50_000
    batch: int = 256
    n_tgt: int = 64
    n_ctx_max: int = 50
    lr: float = 3e-4
    warmup: int = 1_000
    weight_decay: float = 0.01
    clip: float = 1.0
    log_every: int = 100
    eval_every: int = 1_000
    device: str = "auto"
    out_dir: str = "runs"


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup, then cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_val_set(cfg: TrainConfig, device: torch.device, n_tasks: int = 256) -> dict[int, TaskBatch]:
    """Fixed validation tasks at a few context sizes. Same seed for every run."""
    g = torch.Generator().manual_seed(12_345)
    sets = {}
    for n_ctx in (1, 10, cfg.n_ctx_max):
        tb = sample_tasks(n_tasks, n_ctx, cfg.n_tgt, generator=g)
        sets[n_ctx] = TaskBatch(**{k: v.to(device) for k, v in vars(tb).items()})
    return sets


@torch.no_grad()
def evaluate(model: CorrelatedPFN, val: dict[int, TaskBatch]) -> dict[int, float]:
    model.eval()
    res = {n: joint_nll(*model(tb.xc, tb.yc, tb.xt), tb.yt).item() for n, tb in val.items()}
    model.train()
    return res


def train(cfg: TrainConfig, model_cfg: ModelConfig) -> Path:
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)                                   # context sizes
    gen = torch.Generator(device=device).manual_seed(cfg.seed)      # task sampling

    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"train": asdict(cfg), "model": asdict(model_cfg), "device": str(device)}, indent=2))

    model = CorrelatedPFN(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, cfg.warmup, cfg.steps))
    val = make_val_set(cfg, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg.name}: {n_params / 1e6:.2f}M params on {device}")

    val_cols = [f"val_nll_n{n}" for n in val]
    with open(run_dir / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "lr", "train_nll", "grad_norm", "factor_norm", "steps_per_s"] + val_cols)
        running, t0 = 0.0, time.perf_counter()

        for step in range(cfg.steps):
            n_ctx = rng.randint(1, cfg.n_ctx_max)
            tb = sample_tasks(cfg.batch, n_ctx, cfg.n_tgt, generator=gen, device=device)
            mean, d, L = model(tb.xc, tb.yc, tb.xt)
            loss = joint_nll(mean, d, L, tb.yt)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step} (n_ctx={n_ctx})")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            sched.step()
            running += loss.item()

            last = step == cfg.steps - 1
            if (step + 1) % cfg.log_every == 0 or last:
                done = (step + 1) % cfg.log_every or cfg.log_every
                rate = done / (time.perf_counter() - t0)
                factor_norm = L.norm(dim=-1).mean().item() if L.shape[-1] else 0.0
                val_nll = evaluate(model, val) if (step + 1) % cfg.eval_every == 0 or last else {}
                log.writerow([step + 1, f"{sched.get_last_lr()[0]:.3e}", f"{running / done:.4f}",
                              f"{grad_norm.item():.3f}", f"{factor_norm:.3f}", f"{rate:.1f}"]
                             + [f"{val_nll[n]:.4f}" if n in val_nll else "" for n in val])
                f.flush()
                msg = f"step {step + 1:>6}  nll {running / done:7.4f}  {rate:5.1f} it/s"
                if val_nll:
                    msg += "  val " + " ".join(f"n{n}={v:.3f}" for n, v in val_nll.items())
                print(msg)
                running, t0 = 0.0, time.perf_counter()

    torch.save({"model": model.state_dict(), "model_cfg": asdict(model_cfg)}, run_dir / "model.pt")
    return run_dir


def main() -> None:
    p = argparse.ArgumentParser()
    for cfg_cls in (TrainConfig, ModelConfig):
        for k, v in asdict(cfg_cls()).items():
            p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    args = vars(p.parse_args())

    def pick(cls):
        return cls(**{k: args[k] for k in asdict(cls())})

    train(pick(TrainConfig), pick(ModelConfig))


if __name__ == "__main__":
    main()
