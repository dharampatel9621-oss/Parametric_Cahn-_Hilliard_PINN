"""
predict_compare_kappa.py -- predict ANY (phi_bar, kappa) with a trained two-parameter model (no retraining)
and compare with the reference. Same figures as predict_compare.py, with kappa as a second argument.

Figure 1  compare_<mode>_<phi_bar>_k<kappa>.png   (one column per chosen time)
  row 1  Reference              (numerical Cahn-Hilliard solution)
  row 2  Prediction             (title: relative L2 error at that time)
  row 3  |Prediction - Reference| in black and white (title: MAE at that time)

Figure 2  compare_<mode>_<phi_bar>_k<kappa>_Sr.png   (one panel per chosen time, like Fig. 3g of An et al. 2025)
  radial average autocorrelation S(r,t) vs r: reference (black) and PINN prediction (red).
     S(r,t) = < dphi(x,t) dphi(x+r,t) >  averaged over all x and all directions of r,
     dphi = phi - mean(phi).  S(0,t) = variance of phi.
  The domain size R(t) is where S first crosses zero (dotted vertical lines).
  --s-norm plots S(r,t)/S(0,t) instead (curve starts at 1, easier to compare shapes across times).

Tables: relative L2, MAE, uniform baseline and R_ref / R_pred at EVERY time step (printed and saved as CSV).
Frames that were GIVEN to the model (built-in t = 0, training snapshot) get a thick border, are marked * in
the table and are left out of the means.

If reference_frames_<phi_bar>_<kappa>.npz is not in the folder, it is simulated first with exactly the same
solver and initial noise as all other data, and saved for reuse.

  python predict_compare_kappa.py --ckpt ch_bidirectional_kappa_s0.pt --phibar 0.47 --kappa 1.6
  python predict_compare_kappa.py --ckpt ch_forward_kappa_s0.pt --phibar 0.52 --kappa 1.1 --times 0 5 10 20 30 40
  python predict_compare_kappa.py --ckpt ch_backward_kappa_s0.pt --phibar 0.36 --kappa 1.55 --final   (test pair)
  options: --times (default 0 10 20 30 40), --vmax for the error row (default: largest error shown),
           --s-norm (normalised S), --rmax (largest r on the S plot, default: whole box, ~45)

Needs parametric_pinn_kappa.py in the same folder (or name your copy: --module my_file_name).
CPU is fine (about a minute). The .npz it writes works with plot_growth_law.py.
"""
import argparse
import importlib
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODULES = ["parametric_pinn_kappa", "Parametric_pinn_kappa", "parametric_pinn_v5"]
if "--module" in sys.argv[:-1]:
    MODULES = [sys.argv[sys.argv.index("--module") + 1].replace(".py", "")]
P = None
for _name in MODULES:
    if os.path.exists(_name + ".py"):
        P = importlib.import_module(_name)
        break
if P is None:
    raise SystemExit("none of these files is in this folder: " + ", ".join(m + ".py" for m in MODULES)
                     + "  (use --module NAME for another file name)")
if not hasattr(P, "K_LO"):
    raise SystemExit(f"{P.__name__}.py is not the two-parameter (kappa) script. For the kappa = 1.3 models use "
                     f"predict_compare.py.")


def radial_autocorr(f):
    """S(r) = <dphi(x) dphi(x+r)>, radially averaged on the periodic grid (same binning as P.domain_size).
    Returns r = 0, 1, 2, ... (grid units) and S(r). S[0] is the variance of the field."""
    g = f - f.mean()
    n = f.shape[0]
    c = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(np.fft.fft2(g)) ** 2))) / g.size
    ax = np.arange(n) - n // 2
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2).astype(int).ravel()
    S = np.bincount(r, c.ravel()) / np.maximum(np.bincount(r), 1)
    return np.arange(len(S)), S


def main():
    ap = argparse.ArgumentParser(description="Predict any (phi_bar, kappa) and compare with the reference")
    ap.add_argument("--ckpt", required=True, help="trained model, e.g. ch_bidirectional_kappa_s0.pt")
    ap.add_argument("--phibar", type=float, required=True)
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--times", type=int, nargs="+", default=[0, 10, 20, 30, 40])
    ap.add_argument("--vmax", type=float, default=None, help="top of the black-and-white error scale")
    ap.add_argument("--s-norm", action="store_true", help="plot S(r,t)/S(0,t) instead of S(r,t)")
    ap.add_argument("--rmax", type=float, default=None, help="largest r on the S(r,t) plot (default: whole box)")
    ap.add_argument("--final", action="store_true", help="needed for a LOCKED pair (test pair or test kappa)")
    ap.add_argument("--module", help="PINN script to import (default: parametric_pinn_kappa)")
    a = ap.parse_args()
    pb, kap = a.phibar, a.kappa

    if P.is_locked(pb, kap) and not a.final:
        raise SystemExit(P.lock_message(pb, kap))
    model, ck = P.load_model(a.ckpt)
    model.eval()
    mode = ck["mode"]
    if not (ck["k_lo"] - 1e-9 <= kap <= ck["k_hi"] + 1e-9):
        print(f"  !! kappa={kap:g} is OUTSIDE the trained range [{ck['k_lo']:g}, {ck['k_hi']:g}]: extrapolation, "
              f"expect a poor prediction.")
    known, note = P.known_times(ck, pb, kap), P.given_note(ck, pb, kap)
    marked = known if len(known) <= 2 else []        # a training pair has 8 given frames: no borders, but no mean either

    ref = P.get_ref(pb, kap)                          # simulated with the data solver if the file is missing
    t0 = time.time()
    pred = P.predict_series(model, pb, kap)
    print(f"device {P.DEV} | mode={mode} | phi_bar={pb:g} kappa={kap:g} ({P.which_set(pb, kap)}) | {note} | "
          f"41 frames predicted in {time.time() - t0:.1f}s")

    T = P.TIMES
    rel = np.array([P.rel_l2(pred[t], ref[t]) * 100 for t in T])
    mae = np.array([np.abs(pred[t] - ref[t]).mean() for t in T])
    uni = np.array([P.rel_l2(np.full_like(ref[t], pb), ref[t]) * 100 for t in T])
    R_ref = np.array([P.domain_size(ref[t]) for t in T])
    R_pred = np.array([P.domain_size(pred[t]) for t in T])
    r_grid, _ = radial_autocorr(ref[0])
    S_ref = np.array([radial_autocorr(ref[t])[1] for t in T])          # shape (41, n_r)
    S_pred = np.array([radial_autocorr(pred[t])[1] for t in T])
    pred_t = [int(t) for t in T if t >= 1 and t not in known] or [int(t) for t in T if t >= 1]
    print(f"\n t   relL2(%)    MAE     uniform relL2(%)   R_ref    R_pred")
    for t in T:
        mark = "*" if t in known else " "
        print(f"{t:3d}{mark} {rel[t]:8.2f}  {mae[t]:8.4f}   {uni[t]:8.2f}         {R_ref[t]:6.3f}   {R_pred[t]:6.3f}")
    print(f"(* = frame given to the model, not counted)  mean over predicted times (t >= 1): relL2 "
          f"{rel[pred_t].mean():.2f}% | MAE {mae[pred_t].mean():.4f} | R(40) {R_pred[-1]:.3f} vs {R_ref[-1]:.3f}")

    stem = f"compare_{mode}_{pb:g}_k{kap:g}"
    with open(f"{stem}.csv", "w") as f:
        f.write("t,relL2_pct,MAE,uniform_relL2_pct,given_frame,R_ref,R_pred\n")
        for t in T:
            f.write(f"{t},{rel[t]:.4f},{mae[t]:.6f},{uni[t]:.4f},{int(t in known)},{R_ref[t]:.4f},{R_pred[t]:.4f}\n")
    with open(f"{stem}_Sr.csv", "w") as f:
        f.write("t,r,S_ref,S_pred\n")
        for t in T:
            for i, r in enumerate(r_grid):
                f.write(f"{t},{r},{S_ref[t, i]:.6e},{S_pred[t, i]:.6e}\n")
    np.savez_compressed(f"{stem}.npz", t=T, phi_bar=pb, kappa=kap, anchor_t=int(P.ANCHOR_T[mode]),
                        known_t=np.array(known, dtype=int), pred_model=pred.astype(np.float32),
                        ref=ref.astype(np.float32), r=r_grid, S_ref=S_ref, S_pred=S_pred, R_ref=R_ref, R_pred=R_pred)

    # ---------------- figure 1: reference / prediction / |error| ----------------
    times = [t for t in a.times if 0 <= t <= int(P.TAU_MAX)]
    err = {t: np.abs(pred[t] - ref[t]) for t in times}
    vmax = a.vmax if a.vmax else max(max(e.max() for e in err.values()), 1e-6)
    plt.rcParams["font.family"] = "serif"
    nc = len(times)
    fig, axs = plt.subplots(3, nc, figsize=(3.4 * nc + 1.2, 10.6), dpi=200, squeeze=False)
    for j, t in enumerate(times):
        im0 = axs[0, j].imshow(ref[t], cmap=P.CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
        axs[0, j].set_title(f"Reference t={t}", weight="bold", fontsize=11)
        axs[1, j].imshow(pred[t], cmap=P.CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
        axs[1, j].set_title(f"Prediction t={t}\nrel. L2 = {rel[t]:.2f}%", weight="bold", fontsize=11)
        im2 = axs[2, j].imshow(err[t], cmap="gray_r", vmin=0, vmax=vmax, origin="lower", interpolation="nearest")
        axs[2, j].set_title(f"|error| t={t}\nMAE = {mae[t]:.4f}", weight="bold", fontsize=11)
        for i in range(3):
            ax = axs[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(4 if t in marked else 0.8); sp.set_color("black")
    for i, lab in enumerate(("Reference", "Prediction", "Absolute error")):
        axs[i, 0].set_ylabel(lab, weight="bold", fontsize=12)
    cb1 = fig.colorbar(im0, ax=axs[:2, :], fraction=0.02, pad=0.02); cb1.set_label(r"$\phi$", weight="bold")
    cb2 = fig.colorbar(im2, ax=axs[2, :], fraction=0.02, pad=0.02)
    cb2.set_label(r"$|\phi_{pred}-\phi_{ref}|$", weight="bold")
    fig.suptitle(rf"{mode} model, $\bar\phi$ = {pb:g}, $\kappa$ = {kap:g} ({note}) | mean rel. L2 "
                 rf"{rel[pred_t].mean():.2f}%, mean MAE {mae[pred_t].mean():.4f}", weight="bold", fontsize=12)
    fig.savefig(f"{stem}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    # ---------------- figure 2: S(r,t) vs r, reference vs prediction (paper Fig. 3g style) ----------------
    rmax = a.rmax if a.rmax else r_grid[-1]
    keep = r_grid <= rmax
    fig, axs = plt.subplots(1, nc, figsize=(3.5 * nc, 3.5), dpi=200, squeeze=False)
    for j, t in enumerate(times):
        ax = axs[0, j]
        sr, sp_ = S_ref[t], S_pred[t]
        if a.s_norm:
            sr = sr / sr[0] if sr[0] > 0 else sr
            sp_ = sp_ / sp_[0] if sp_[0] > 0 else sp_
        ax.axhline(0, color="0.6", lw=0.8, ls="--", zorder=0)
        ax.plot(r_grid[keep], sp_[keep], color="red", lw=1.6, label=f"{mode.capitalize()} prediction")
        ax.plot(r_grid[keep], sr[keep], color="black", lw=1.6, label="Reference")
        if R_ref[t] > 0:
            ax.axvline(R_ref[t], color="black", lw=0.9, ls=":")
        if R_pred[t] > 0:
            ax.axvline(R_pred[t], color="red", lw=0.9, ls=":")
        fmtR = lambda v: f"{v:.2f}" if v > 0 else "none"
        ax.set_title(f"t = {t}{'  (given)' if t in marked else ''}\n"
                     f"R: ref {fmtR(R_ref[t])} | pred {fmtR(R_pred[t])}", weight="bold", fontsize=10)
        ax.set_xlabel(r"$r$", fontsize=12, style="italic")
        ax.set_xlim(0, rmax)
        ax.tick_params(direction="in", top=True, right=True, labelsize=9)
        for s in ax.spines.values():
            s.set_linewidth(2.5 if t in marked else 1.0)
    axs[0, 0].set_ylabel(r"$S(r,t)/S(0,t)$" if a.s_norm else r"$S(r,t)$", fontsize=12)
    axs[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(rf"Radial average autocorrelation, {mode} model, $\bar\phi$ = {pb:g}, $\kappa$ = {kap:g} ({note})"
                 + "  |  dotted lines: R = first zero of S", weight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{stem}_Sr.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    print(f"\nsaved {stem}.png (reference / prediction / |error|), {stem}_Sr.png (S(r,t) vs r), "
          f"{stem}.csv, {stem}_Sr.csv, {stem}.npz")


if __name__ == "__main__":
    main()
