"""M3 evaluation: score every trained run and the oracles on fixed test sets.

    python -m correlated_pfn.evaluate                 # all runs in runs/
    python -m correlated_pfn.evaluate --quick         # small sets, to check the pipeline

Test sets (seed 2026, never seen in training):
    id             training prior, N in {1, 3, 10, 30, 50}                     (E1)
    short_ell      ell ~ LogU[0.03, 0.1], below the training range              (E3)
    long_ell       ell ~ LogU[1, 3], above it                                   (E3)
    matern12       rough Matern-1/2 functions, an unseen kernel                 (E3)
    periodic       periodic functions, an unseen kernel                         (E3)
    more_ctx       N = 100, twice the largest training context                  (E3)

Writes results/metrics.csv (mean per run/set/N), results/per_task.pt and
results/table1.md. Oracle results are cached in results/oracle/ (float64, CPU).
"""

import argparse
import csv
from pathlib import Path

import torch

from .data import SN_MAX, SN_MIN, TaskBatch, log_uniform, sample_hypers, sample_tasks
from .metrics import all_metrics, joint_nll
from .model import CorrelatedPFN, ModelConfig
from .oracle import bayes_oracle, gp_posterior, hyper_grid, mixture_log_prob, moment_match

M = 64
SEED = 2026


def build_test_sets(quick: bool = False) -> dict[str, dict[int, tuple[TaskBatch, str]]]:
    """{set name: {N: (tasks, kernel kind)}}. Deterministic given SEED."""
    g = torch.Generator().manual_seed(SEED)
    n_id, n_ood = (40, 20) if quick else (400, 200)
    D = torch.float64

    def tasks(B, n_ctx, kind="rbf", ell=None):
        sn = None
        if ell is not None:
            sn = log_uniform(B, SN_MIN, SN_MAX, g, dtype=D)
        return sample_tasks(B, n_ctx, M, generator=g, dtype=D, ell=ell, sn=sn, kind=kind), kind

    sets = {"id": {n: tasks(n_id, n) for n in (1, 3, 10, 30, 50)}}
    for name, kind, ell_fn in [
        ("short_ell", "rbf", lambda B: log_uniform(B, 0.03, 0.1, g, dtype=D)),
        ("long_ell", "rbf", lambda B: log_uniform(B, 1.0, 3.0, g, dtype=D)),
        ("matern12", "matern12", lambda B: sample_hypers(B, g, dtype=D)[0]),
        ("periodic", "periodic", lambda B: torch.ones(B, dtype=D)),
    ]:
        sets[name] = {n: tasks(n_ood, n, kind, ell_fn(n_ood)) for n in (10, 50)}
    sets["more_ctx"] = {100: tasks(n_ood, 100)}
    return sets


def oracle_predictions(tb: TaskBatch, kind: str, cache: Path, chunk: int = 4) -> dict:
    """True-hyperparameter GP (true kernel) and the RBF-prior Bayes oracle, cached on disk."""
    if cache.exists():
        return torch.load(cache)
    gp_mean, gp_cov, _ = gp_posterior(tb.xc, tb.yc, tb.xt, tb.ell, tb.sn, kind)
    ell_k, sn_k = hyper_grid()
    mm_mean, mm_cov, mix_nll = [], [], []
    for i in range(0, tb.xc.shape[0], chunk):
        s = slice(i, i + chunk)
        log_w, means, covs = bayes_oracle(tb.xc[s], tb.yc[s], tb.xt[s], ell_k, sn_k)
        mu, c = moment_match(log_w, means, covs)
        mm_mean.append(mu)
        mm_cov.append(c)
        mix_nll.append(-mixture_log_prob(tb.yt[s], log_w, means, covs) / M)
    out = {"gp_mean": gp_mean, "gp_cov": gp_cov, "mm_mean": torch.cat(mm_mean),
           "mm_cov": torch.cat(mm_cov), "mix_nll": torch.cat(mix_nll)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


def load_run(run_dir: Path) -> tuple[CorrelatedPFN, dict]:
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu")
    model = CorrelatedPFN(ModelConfig(**ckpt["model_cfg"])).eval()
    model.load_state_dict(ckpt["model"])
    return model, ckpt["model_cfg"]


@torch.no_grad()
def model_predictions(model: CorrelatedPFN, tb: TaskBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Model mean and dense covariance L L^T + diag(d), as float64 on CPU."""
    mean, d, L = model(tb.xc.float(), tb.yc.float(), tb.xt.float())
    mean, d, L = mean.double(), d.double(), L.double()
    return mean, L @ L.transpose(-1, -2) + torch.diag_embed(d)


def chunked_metrics(y, mean, cov, ref: dict, chunk: int = 25) -> dict:
    """all_metrics over task chunks: the sample-based scores are O(chunk * 100 * M^2) memory."""
    parts = []
    for i in range(0, y.shape[0], chunk):
        s = slice(i, i + chunk)
        parts.append(all_metrics(y[s], mean[s], cov[s], **{k: v[s] for k, v in ref.items()}))
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def mean_std(values: list[float]) -> str:
    t = torch.tensor(values)
    return f"{t.mean():.3f} ± {t.std():.3f}" if len(values) > 1 else f"{t.mean():.3f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    out = Path(args.out) / ("quick" if args.quick else "")
    run_dirs = sorted(d for d in Path(args.runs).iterdir() if (d / "model.pt").exists())
    if not run_dirs:
        raise SystemExit(f"no trained runs found in {args.runs}/")
    models = {d.name: load_run(d) for d in run_dirs}
    print("runs:", ", ".join(models))

    sets = build_test_sets(args.quick)
    rows, per_task = [], {}
    for set_name, by_n in sets.items():
        for n_ctx, (tb, kind) in by_n.items():
            print(f"{set_name:>10} N={n_ctx:<3} {tb.yt.shape[0]} tasks ...", flush=True)
            ora = oracle_predictions(tb, kind, out / "oracle" / f"{set_name}_n{n_ctx}.pt")
            y = tb.yt.double()
            ref = dict(mm_mean=ora["mm_mean"], mm_cov=ora["mm_cov"],
                       gp_mean=ora["gp_mean"], gp_cov=ora["gp_cov"])

            predictors = {"oracle_gp": (ora["gp_mean"], ora["gp_cov"], None, None),
                          "oracle_mm": (ora["mm_mean"], ora["mm_cov"], None, None)}
            for name, (model, cfg) in models.items():
                mean, cov = model_predictions(model, tb)
                predictors[name] = (mean, cov, cfg["rank"], name.rsplit("_s", 1)[-1])

            for name, (mean, cov, rank, seed) in predictors.items():
                m = chunked_metrics(y, mean, cov, ref)
                m["gap_to_mm"] = m["joint_nll"] - joint_nll(y, ora["mm_mean"], ora["mm_cov"])
                per_task[(set_name, n_ctx, name)] = {k: v.float() for k, v in m.items()}
                rows.append({"set": set_name, "n_ctx": n_ctx, "predictor": name,
                             "rank": "" if rank is None else rank, "seed": "" if seed is None else seed,
                             **{k: f"{v.mean().item():.5f}" for k, v in m.items() if k != "pit"}})
            rows.append({"set": set_name, "n_ctx": n_ctx, "predictor": "oracle_mixture",
                         "rank": "", "seed": "", "joint_nll": f"{ora['mix_nll'].mean().item():.5f}"})
            per_task[(set_name, n_ctx, "ell")] = tb.ell.float()

    out.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("set", "n_ctx", "predictor", "rank", "seed"), k))
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    torch.save(per_task, out / "per_task.pt")
    write_table(rows, out / "table1.md")
    print(f"wrote {out}/metrics.csv, per_task.pt, table1.md")


def write_table(rows: list[dict], path: Path) -> None:
    """Table 1: per test set (averaged over its N values), mean ± std over seeds."""
    cols = ["joint_nll", "gap_to_mm", "marginal_nll", "kl_from_mm", "cov90", "variogram", "energy"]
    groups = {"full (r=32)": lambda r: r["rank"] not in ("", 0) and int(r["rank"]) > 0,
              "diagonal (r=0)": lambda r: r["rank"] != "" and int(r["rank"]) == 0,
              "oracle: moment-matched": lambda r: r["predictor"] == "oracle_mm",
              "oracle: true-hyper GP": lambda r: r["predictor"] == "oracle_gp"}
    lines = []
    for set_name in dict.fromkeys(r["set"] for r in rows):
        lines += [f"\n### {set_name}\n", "| predictor | " + " | ".join(cols) + " |",
                  "|---" * (len(cols) + 1) + "|"]
        set_rows = [r for r in rows if r["set"] == set_name and r["predictor"] != "oracle_mixture"]
        for label, keep in groups.items():
            sel = [r for r in set_rows if keep(r)]
            if not sel:
                continue
            cells = []
            for c in cols:
                by_seed = {}
                for r in sel:  # average over N within each seed, then mean ± std across seeds
                    by_seed.setdefault(r["seed"], []).append(float(r[c]))
                cells.append(mean_std([sum(v) / len(v) for v in by_seed.values()]))
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        mix = [float(r["joint_nll"]) for r in rows if r["set"] == set_name and r["predictor"] == "oracle_mixture"]
        lines.append(f"| oracle: Bayes mixture | {sum(mix) / len(mix):.3f} |" + " |" * (len(cols) - 1))
    path.write_text("# Table 1\n\nPer target point; lower is better except coverage (nominal 0.90)."
                    "\nEach set averages its N values. ± is the std over seeds.\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
