"""M3 figures from the evaluation results. Run after `python -m correlated_pfn.evaluate`.

    F1  one task: oracle vs full vs diagonal (mean, +-2 sd band, sampled functions)
    F2  predictive covariance matrices on a grid, same task
    F3  joint and marginal NLL gap to the moment-matched oracle, by context size
    F4  calibration: marginal coverage and the chi^2 PIT histogram
    F5  joint NLL gap by lengthscale (where does correlation matter?)

Usage: python scripts/make_figures.py [--runs runs] [--results results]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap

from correlated_pfn.data import TaskBatch
from correlated_pfn.evaluate import build_test_sets, load_run, model_predictions
from correlated_pfn.oracle import bayes_oracle, hyper_grid, moment_match

FULL, DIAG, ORACLE, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#2a78d6", "#f0efec", "#e34948"])
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": MUTED, "axes.labelcolor": ORACLE, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "lines.linewidth": 2,
    "legend.frameon": False,
})


def runs_by_rank(runs: Path) -> dict[int, list[str]]:
    out = {}
    for d in sorted(runs.iterdir()):
        if (d / "model.pt").exists():
            out.setdefault(load_run(d)[1]["rank"], []).append(d.name)
    return out


def grid_task(set_name: str, n_ctx: int, index: int, n_grid: int = 120) -> TaskBatch:
    """One test task's context, with targets replaced by a dense grid for plotting."""
    tb, _ = build_test_sets()[set_name][n_ctx]
    s = slice(index, index + 1)
    xt = torch.linspace(-1, 1, n_grid, dtype=torch.float64).unsqueeze(0)
    return TaskBatch(xc=tb.xc[s], yc=tb.yc[s], xt=xt, yt=torch.zeros_like(xt), ell=tb.ell[s], sn=tb.sn[s])


def oracle_on_grid(tb: TaskBatch):
    ell_k, sn_k = hyper_grid()
    log_w, means, covs = bayes_oracle(tb.xc, tb.yc, tb.xt, ell_k, sn_k)
    return moment_match(log_w, means, covs)


def draw_samples(mean, cov, n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = torch.linalg.cholesky(cov + 1e-9 * torch.eye(cov.shape[-1], dtype=cov.dtype))
    return mean + (torch.randn(n, mean.shape[-1], generator=g, dtype=mean.dtype) @ L.T)


def fig1_fig2(runs: Path, ranks: dict, out: Path, n_ctx: int = 3) -> None:
    # the lowest-noise task at this N, so sampled functions show shape rather than noise
    index = int(build_test_sets()["id"][n_ctx][0].sn.argmin())
    tb = grid_task("id", n_ctx, index)
    preds = {"Bayes oracle (moment-matched)": (*[t[0] for t in oracle_on_grid(tb)], ORACLE)}
    for rank, label, colour in [(max(ranks), f"Full model (r = {max(ranks)})", FULL), (0, "Diagonal model (r = 0)", DIAG)]:
        if rank in ranks:
            mean, cov = model_predictions(load_run(runs / ranks[rank][0])[0], tb)
            preds[label] = (mean[0], cov[0], colour)
    x, xc, yc = tb.xt[0], tb.xc[0], tb.yc[0]

    fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 3.4), sharey=True)
    for ax, (label, (mean, cov, colour)) in zip(axes, preds.items()):
        sd = torch.diagonal(cov).sqrt()
        ax.fill_between(x, mean - 2 * sd, mean + 2 * sd, color=colour, alpha=0.12, linewidth=0)
        for s in draw_samples(mean, cov):
            ax.plot(x, s, color=colour, linewidth=1, alpha=0.55)
        ax.plot(x, mean, color=colour)
        ax.scatter(xc, yc, s=36, color=ORACLE, zorder=5, edgecolors="#fcfcfb", linewidths=1.5)
        ax.set_title(label, loc="left")
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.suptitle(f"One test task, N = {n_ctx} context points: mean, ±2 sd, and 5 sampled functions "
                 "(samples include observation noise)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "f1_predictions.png", dpi=160)
    plt.close(fig)

    vmax = max(c.abs().max().item() for _, c, _ in preds.values())
    fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 3.9), sharey=True)
    for ax, (label, (_, cov, _)) in zip(axes, preds.items()):
        im = ax.imshow(cov, cmap=DIVERGING, vmin=-vmax, vmax=vmax, extent=[-1, 1, 1, -1])
        ax.set_title(label, loc="left")
        ax.set_xlabel("x")
        ax.grid(False)
    axes[0].set_ylabel("x′")
    fig.colorbar(im, ax=axes, shrink=0.8, label="predictive covariance")
    fig.savefig(out / "f2_covariance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def by_seed(per_task: dict, set_name: str, n: int, names: list[str], metric: str) -> torch.Tensor:
    return torch.stack([per_task[(set_name, n, name)][metric].mean() for name in names])


def fig3(per_task: dict, ranks: dict, out: Path) -> None:
    ns = sorted({k[1] for k in per_task if k[0] == "id"})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, metric, title in [(axes[0], "joint", "Joint NLL gap to oracle"),
                              (axes[1], "marginal", "Marginal NLL gap to oracle")]:
        for rank, colour in [(max(ranks), FULL), (0, DIAG)]:
            names = ranks.get(rank, [])
            if not names:
                continue
            gaps = []
            for n in ns:
                model = by_seed(per_task, "id", n, names, f"{metric}_nll")
                ref = per_task[("id", n, "oracle_mm")][f"{metric}_nll"].mean()
                gaps.append(model - ref)
            g = torch.stack(gaps)  # (len(ns), seeds)
            ax.errorbar(ns, g.mean(1), yerr=g.std(1) if g.shape[1] > 1 else None, color=colour,
                        marker="o", markersize=6, capsize=3, label=f"r = {rank}")
        ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_xlabel("context points N")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("nats per target point (0 = oracle)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "f3_gap_by_n.png", dpi=160)
    plt.close(fig)


def fig4(per_task: dict, ranks: dict, out: Path) -> None:
    ns = sorted({k[1] for k in per_task if k[0] == "id"})
    preds = [("oracle_mm", ["oracle_mm"], ORACLE, "oracle")]
    preds += [(f"r = {r}", ranks[r], c, f"r = {r}") for r, c in [(max(ranks), FULL), (0, DIAG)] if r in ranks]
    fig, axes = plt.subplots(1, 1 + len(preds), figsize=(3.6 * (1 + len(preds)), 3.4))
    levels = [0.5, 0.9, 0.95]
    width = 0.8 / len(preds)
    for i, (_, names, colour, label) in enumerate(preds):
        vals = [torch.stack([per_task[("id", n, nm)][f"cov{int(l * 100)}"].mean() for n in ns for nm in names]).mean()
                for l in levels]
        axes[0].bar([j + (i - (len(preds) - 1) / 2) * width for j in range(3)], vals, width * 0.9,
                    color=colour, label=label)
    for j, l in enumerate(levels):
        axes[0].hlines(l, j - 0.45, j + 0.45, color=MUTED, linestyle="--", linewidth=1)
    axes[0].set_xticks(range(3), ["50%", "90%", "95%"])
    axes[0].set_ylim(0, 1.3)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_title("Marginal coverage (dashed = nominal)", loc="left")
    axes[0].legend(loc="upper left", ncol=3, handlelength=1)
    for ax, (_, names, colour, label) in zip(axes[1:], preds):
        pit = torch.cat([per_task[("id", n, nm)]["pit"] for n in ns for nm in names])
        ax.hist(pit, bins=10, range=(0, 1), density=True, color=colour, rwidth=0.92)
        ax.axhline(1, color=MUTED, linestyle="--", linewidth=1)
        ax.set_title(f"Joint χ² PIT: {label}", loc="left")
        ax.set_xlabel("PIT value")
    fig.tight_layout()
    fig.savefig(out / "f4_calibration.png", dpi=160)
    plt.close(fig)


def fig5(per_task: dict, ranks: dict, out: Path, n_bins: int = 6) -> None:
    ns = sorted({k[1] for k in per_task if k[0] == "id"})
    ell = torch.cat([per_task[("id", n, "ell")] for n in ns]).log()
    edges = torch.linspace(ell.min(), ell.max() + 1e-6, n_bins + 1)
    centres = (0.5 * (edges[:-1] + edges[1:])).exp()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for rank, colour in [(max(ranks), FULL), (0, DIAG)]:
        if rank not in ranks:
            continue
        per_seed = []
        for name in ranks[rank]:
            gap = torch.cat([per_task[("id", n, name)]["gap_to_mm"] for n in ns])
            per_seed.append(torch.stack([gap[(ell >= lo) & (ell < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]))
        g = torch.stack(per_seed)
        ax.errorbar(centres, g.mean(0), yerr=g.std(0) if g.shape[0] > 1 else None, color=colour,
                    marker="o", markersize=6, capsize=3, label=f"r = {rank}")
    ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ticks = [0.1, 0.2, 0.3, 0.5, 1.0]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("true lengthscale ℓ (log scale)")
    ax.set_ylabel("joint NLL gap to oracle")
    ax.set_title("Where correlation matters: gap by lengthscale", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "f5_gap_by_lengthscale.png", dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    runs, res = Path(args.runs), Path(args.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    ranks = runs_by_rank(runs)
    per_task = torch.load(res / "per_task.pt")
    fig1_fig2(runs, ranks, out)
    fig3(per_task, ranks, out)
    fig4(per_task, ranks, out)
    fig5(per_task, ranks, out)
    print(f"wrote figures to {out}/")


if __name__ == "__main__":
    main()
