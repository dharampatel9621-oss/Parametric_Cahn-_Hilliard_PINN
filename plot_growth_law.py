"""
plot_growth_law.py -- paper-style Fig. 6: double-logarithmic plot of the average domain size R(t) against time,
for the reference and for the forward / backward / bidirectional (and multi) PINN predictions of ONE phi_bar.

R(t) = first zero of the radially averaged autocorrelation S(r,t)  (same definition as everywhere else).
Hollow circles = the frame(s) that were GIVEN to each model (t=40 backward, t=20 bidirectional; the forward
input t=0 is pure noise with no domain size, so it lies before the plotted range).
Axes: log10 R against log10 t on linear axes (as in the paper); top axis = frame t.
A power law R ~ t^alpha is fitted on the reference in the coarsening regime (default t >= 10) and drawn as a
guide; the fitted alpha of every curve is printed and written in the legend. Paper: alpha ~ 1/3 (Lifshitz-Slyozov).

Input: the *_results.npz files written by the training / predict scripts (keys pred_model, ref, phi_bar) or by
predict_compare.py (compare_*.npz). Give one file per model, all of the SAME phi_bar:

  python plot_growth_law.py predict_forward_snap_0.64_s0_results.npz predict_backward_snap_0.64_s0_results.npz \\
                            predict_bidirectional_snap_0.64_s0_results.npz
  python plot_growth_law.py forward.npz backward.npz bidirectional.npz --labels Forward Backward Bidirectional
  options: --tmin 10 (start of the power-law fit), --out name.png, --csv (also write R(t) of every curve)

Needs no GPU and no PINN script: only numpy + matplotlib. Output: growth_law_<phi_bar>.png (+ .csv)
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_GRID = 64
SERIES = ["blue", "red", "green", "purple", "orange"]   # used when a label is not forward/backward/bidirectional
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2dd"


def domain_size(f):
    g = f - f.mean()
    if g.std() < 1e-6:
        return np.nan
    c = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(np.fft.fft2(g)) ** 2)))
    ax = np.arange(N_GRID) - N_GRID // 2
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2).astype(int).ravel()
    S = np.bincount(r, c.ravel()) / np.bincount(r)
    S = S[: N_GRID // 2 + 1] / S[0]
    for i in range(1, len(S)):
        if S[i] <= 0 < S[i - 1]:
            return i - 1 + S[i - 1] / (S[i - 1] - S[i])
    return np.nan


def load(path):
    d = np.load(path)
    pred = d["pred_model"] if "pred_model" in d else d["pred"]
    ref = d["ref"]
    t = d["t"] if "t" in d else np.arange(len(ref))
    pb = float(d["phi_bar"]) if "phi_bar" in d else np.nan
    kap = float(d["kappa"]) if "kappa" in d else None
    if "known_t" in d:
        given = [int(v) for v in d["known_t"]]
    elif "anchor_t" in d:
        given = [int(d["anchor_t"])]
    else:
        given = []
    return np.asarray(t, dtype=float), pred, ref, pb, given, kap


def guess_label(path):
    name = os.path.basename(path).lower()
    for key in ("bidirectional", "backward", "forward", "multi"):
        if key in name:
            return key.capitalize()
    return os.path.splitext(os.path.basename(path))[0]


def fit_alpha(t, R, tmin):
    m = (t >= tmin) & np.isfinite(R) & (R > 0)
    if m.sum() < 3:
        return np.nan, np.nan
    a, b = np.polyfit(np.log(t[m]), np.log(R[m]), 1)
    return a, np.exp(b)


def main():
    ap = argparse.ArgumentParser(description="Paper-style Fig. 6: log R(t) vs log t for reference and PINN predictions")
    ap.add_argument("files", nargs="+", help="*_results.npz / compare_*.npz files of the SAME phi_bar, one per model")
    ap.add_argument("--labels", nargs="+", help="one legend label per file (default: guessed from the file name)")
    ap.add_argument("--tmin", type=float, default=10.0, help="first time shown in the plot")
    ap.add_argument("--tfit", type=float, default=None,
                    help="start of the power-law fit (default: --tmin). Use 20 when R(t) still dips before t = 20 "
                         "(large kappa): a straight line through a dip is not a coarsening exponent")
    ap.add_argument("--out", help="output image name (default growth_law_<phi_bar>.png)")
    ap.add_argument("--csv", action="store_true", help="also write the R(t) table of every curve")
    a = ap.parse_args()
    labels = a.labels or [guess_label(f) for f in a.files]
    if len(labels) != len(a.files):
        raise SystemExit("--labels needs one label per file")

    curves, ref_R, t, pb0, kap0 = [], None, None, None, None
    for i, (path, label) in enumerate(zip(a.files, labels)):
        tt, pred, ref, pb, given, kap = load(path)
        if i == 0:
            pb0, t, kap0 = pb, tt, kap
        elif np.isfinite(pb) and abs(pb - pb0) > 1e-6:
            raise SystemExit(f"{path} is phi_bar={pb}, the first file is phi_bar={pb0}: give files of ONE phi_bar")
        elif (kap is None) != (kap0 is None) or (kap is not None and abs(kap - kap0) > 1e-6):
            raise SystemExit(f"{path} is kappa={kap}, the first file is kappa={kap0}: give files of ONE kappa")
        R_ref = np.array([domain_size(f) for f in ref])
        if ref_R is None:
            ref_R = R_ref
        elif np.nanmax(np.abs(R_ref - ref_R)) > 1e-6:
            print(f"warning: the reference inside {path} differs from the first file's reference")
        curves.append((label, np.array([domain_size(f) for f in pred]), given))

    # fits on the coarsening regime t >= tmin (R(t)=0 / nan frames, i.e. no domains yet, are skipped)
    tfit = a.tmin if a.tfit is None else a.tfit
    alpha_ref, c_ref = fit_alpha(t, ref_R, tfit)
    ktxt = "" if kap0 is None else f", kappa={kap0:g}"
    print(f"phi_bar={pb0:g}{ktxt}   power-law fit R ~ t^alpha on t >= {tfit:g}")
    print(f"  {'reference':<16s} alpha = {alpha_ref:.3f}")
    alphas = []
    for label, R, given in curves:
        al, _ = fit_alpha(t, R, tfit)
        alphas.append(al)
        print(f"  {label:<16s} alpha = {al:.3f}   (given frame t = {','.join(map(str, given)) or '-'})")
    mfit = (t >= tfit) & np.isfinite(ref_R) & (ref_R > 0)
    if np.any(np.diff(ref_R[mfit]) < 0):
        print(f"  WARNING: the reference R(t) still decreases somewhere in t >= {tfit:g} (domains are still forming),"
              f" so this alpha is not a coarsening exponent. Fit from later, e.g. --tfit 20.")
    print("  paper (Lifshitz-Slyozov): alpha = 1/3 = 0.333")

    # ---- paper-style figure: log10 R against log10 t, linear axes with log values, lines, hollow input circles
    plt.rcParams["font.family"] = "serif"
    COL = {"reference": "black", "forward": "blue", "backward": "red", "bidirectional": "green", "multi": "purple"}
    fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=200)
    keep = (t >= a.tmin) & np.isfinite(ref_R) & (ref_R > 0)
    lt = np.log10(t[keep])
    ax.plot(lt, np.log10(ref_R[keep]), "-", color="black", lw=2.6,
            label=rf"Reference ($\alpha$ = {alpha_ref:.2f})", zorder=3)
    outside = []
    for i, (label, R, given) in enumerate(curves):
        col = COL.get(label.lower(), SERIES[i % len(SERIES)])
        mm = keep & np.isfinite(R) & (R > 0)
        ax.plot(np.log10(t[mm]), np.log10(R[mm]), "-", color=col, lw=2.2, label=rf"{label} prediction ($\alpha$ = {alphas[i]:.2f})", zorder=4)
        for g_ in given:
            if g_ >= a.tmin and g_ < len(R) and np.isfinite(R[g_]) and R[g_] > 0:
                ax.plot(np.log10(t[g_]), np.log10(R[g_]), "o", ms=12, mfc="none", mec=col, mew=2.2, zorder=5)
            else:
                outside.append((label, g_))
    # 1/3 guide: short dashed segment at the lower right, like the paper
    # (ends just below the reference's last point; label sits right under the segment's middle, in axes units,
    #  so it stays inside the frame whatever the y-range is)
    x0, x1 = lt[-1] - 0.10, lt[-1]
    yr = np.log10(ref_R[keep])
    gap = 0.04 * (yr.max() - yr.min() + 1e-9)
    y1 = yr[-1] - gap
    y0 = y1 - (x1 - x0) / 3.0
    ax.plot([x0, x1], [y0, y1], "--", color="red", lw=1.6, zorder=2)
    ax.annotate("1/3", xy=(x0, y0), xytext=(6, -2), textcoords="offset points",
                fontsize=12, weight="bold", ha="left", va="top", color="red")
    ax.set_xlabel(r"$\log\,T$", fontsize=13, weight="bold")
    ax.set_ylabel(r"$\log\,R(T)$", fontsize=13, weight="bold")
    for s_ in ax.spines.values():
        s_.set_linewidth(1.6)
    ax.tick_params(direction="in", width=1.4, labelsize=11, top=False)
    top = ax.secondary_xaxis("top", functions=(lambda x: 10 ** x, lambda v: np.log10(np.maximum(v, 1e-9))))
    tt = [v for v in (10, 20, 30, 40) if v >= a.tmin]
    top.set_xticks(tt); top.set_xlabel(r"$t$", fontsize=13, style="italic", weight="bold")
    top.tick_params(direction="in", width=1.4, labelsize=11)
    ax.legend(frameon=False, loc="upper left", prop={"weight": "bold", "family": "serif", "size": 9})
    ax.set_title(rf"$\bar\phi$ = {pb0:g}" + ("" if kap0 is None else rf", $\kappa$ = {kap0:g}"), fontsize=11,
                 weight="bold", pad=22)
    out = a.out or (f"growth_law_{pb0:g}.png" if kap0 is None else f"growth_law_{pb0:g}_k{kap0:g}.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"saved {out}")
    for label, g_ in outside:
        print(f"  note: the input frame of {label} (t = {g_}) lies before t = {a.tmin:g}, so no hollow circle is drawn "
              f"(R is undefined in the noise stage; use --tmin to change the plotted range)")
    if a.csv:
        csv = os.path.splitext(out)[0] + ".csv"
        with open(csv, "w") as f:
            f.write("t,R_reference," + ",".join(f"R_{l}" for l, _, _ in curves) + "\n")
            for i in range(len(t)):
                f.write(f"{t[i]:g},{ref_R[i]:.4f}," + ",".join(f"{R[i]:.4f}" for _, R, _ in curves) + "\n")
        print(f"saved {csv}")


if __name__ == "__main__":
    main()
