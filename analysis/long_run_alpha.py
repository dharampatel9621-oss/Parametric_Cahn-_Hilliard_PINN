"""
long_run_alpha.py -- where does the growth exponent alpha approach the Lifshitz-Slyozov value 1/3?
(solver only, no network)

The PINN covers t <= 40 on a 64 x 64 box. This script runs the same Cahn-Hilliard solver on a larger box for much
longer, from several initial noises, and fits alpha in successive time windows. It shows that alpha is about 0.24 for
t = 20-40 and reaches about 1/3 only later, so alpha < 1/3 in the PINN window is expected physics, not a model error.

  python analysis/long_run_alpha.py                                   (phi_bar 0.47, kappa 1.6, 128 x 128, t = 1000)
  python analysis/long_run_alpha.py --phibar 0.43 --kappa 1.1 --seeds 3 --tend 500

Time step 0.02 (checked: R(40) changes by less than 0.1% against 0.01). About 1 min per seed on a CPU.
Output: alpha_vs_window_<phi_bar>_k<kappa>.png and a printed table.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_seed_spread import run, alpha   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Growth exponent against the fitting window, long solver runs")
    ap.add_argument("--phibar", type=float, default=0.47)
    ap.add_argument("--kappa", type=float, default=1.6)
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--tend", type=float, default=1000.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--windows", nargs="+", default=["20-40", "40-100", "100-300", "300-1000"])
    a = ap.parse_args()
    wins = [tuple(float(v) for v in w.split("-")) for w in a.windows]
    wins = [w for w in wins if w[0] < a.tend]

    runs = []
    for s in range(1, a.seeds + 1):
        t, r = run(a.phibar, a.kappa, s, n=a.grid, t_end=a.tend, dt=0.02, every=2.0)
        runs.append(r)
        print(f"seed {s} done", flush=True)
    runs = np.array(runs)
    al = np.array([[alpha(t, r, lo, hi) for lo, hi in wins] for r in runs])

    print(f"\nphi_bar={a.phibar:g} kappa={a.kappa:g} grid {a.grid} t <= {a.tend:g}, {a.seeds} noise seeds")
    for j, (lo, hi) in enumerate(wins):
        print(f"   alpha on t = {lo:g}-{hi:g}: {al[:, j].mean():.3f}  (seeds: " + ", ".join(f"{v:.3f}" for v in al[:, j]) + ")")

    plt.rcParams["font.family"] = "serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200, gridspec_kw=dict(width_ratios=[1.25, 1]))
    m = t >= 10
    ax1.fill_between(np.log10(t[m]), np.log10(np.nanmin(runs, 0)[m]), np.log10(np.nanmax(runs, 0)[m]),
                     color="#1f4e8c", alpha=0.18, lw=0, label=f"range of {a.seeds} initial noises")
    ax1.plot(np.log10(t[m]), np.log10(np.nanmean(runs, 0)[m]), color="#1f4e8c", lw=2, label="mean")
    ax1.axvspan(np.log10(20), np.log10(40), color="#d35400", alpha=0.12, label="PINN window t = 20-40")
    ax1.set_xlabel(r"$\log_{10} t$"); ax1.set_ylabel(r"$\log_{10} R$"); ax1.legend(frameon=False)
    x = np.arange(len(wins))
    for j in range(len(wins)):
        ax2.scatter(np.full(len(runs), j), al[:, j], color="0.55", s=30)
    ax2.plot(x, al.mean(0), "-o", color="#1f4e8c", lw=2, label="mean")
    ax2.axhline(1 / 3, color="#c0392b", ls="--", label="1/3")
    ax2.set_xticks(x); ax2.set_xticklabels([f"{lo:g}-{hi:g}" for lo, hi in wins])
    ax2.set_xlabel("fitting window"); ax2.set_ylabel(r"fitted $\alpha$"); ax2.legend(frameon=False)
    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(rf"Solver only, {a.grid} x {a.grid}: $\bar\phi$ = {a.phibar:g}, $\kappa$ = {a.kappa:g}")
    out = f"alpha_vs_window_{a.phibar:g}_k{a.kappa:g}.png"
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
