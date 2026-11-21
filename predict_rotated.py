"""
predict_rotated.py -- predict a ROTATED / MIRRORED / SHIFTED pattern with an already trained kappa model,
WITHOUT retraining.

WHY THIS WORKS
  The Cahn-Hilliard equation has no preferred direction (the Laplacian is the same in every direction) and the
  box is a periodic square. So if the initial state is rotated by 90 degrees (or mirrored, or shifted
  periodically), the whole trajectory is the original trajectory rotated (mirrored, shifted) in the same way.
  (Checked with the reference solver: difference ~1e-13.)
  The network itself only knows the patterns of the noise it was trained on, in their original orientation.
  It does not take a snapshot as input. So this script:
    1. predicts the ORIGINAL trajectory with the network (same as predict_compare_kappa.py),
    2. compares the GIVEN snapshot with the network's frame at the same time under all 8 symmetries of the
       square (rotations 0/90/180/270 degrees, with and without mirroring) and every periodic shift
       (FFT cross-correlation), and picks the one that matches,
    3. applies that same rotation / mirror / shift to every predicted frame.
  If no symmetry matches, the snapshot is a genuinely new pattern: the script says so and stops, because the
  trained network cannot predict that without retraining (or fine-tuning).

TWO WAYS TO USE IT
  A) demo / check (default): the script builds the rotated case itself. It rotates the initial state of
     reference_frames_<phi_bar>_<kappa>.npz, SIMULATES the rotated trajectory with the same solver as the data
     (independent ground truth), takes its frame at the anchor time as the "given snapshot", and compares.
       python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6 --rot 90
       python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.58 --kappa 1.85 --rot 270 --mirror
       python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6 --rot 90 --shift 10 25
     It also saves the rotated snapshot as snapshot_<...>.npy so you can try way B with it.
  B) your own snapshot (a 64x64 frame, .npy or .npz; a 41-frame stack is also accepted, then --snap-t picks
     the frame):
       python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6 \
              --snapshot my_frame.npy --snap-t 20  [--truth my_rotated_reference.npz]
     The rotation is DETECTED from the snapshot; you do not need to say which one it is.
     With --truth (41 frames, key 'phi'), errors against it are computed as well.

OUTPUT  rotated_<mode>_<phi_bar>_k<kappa>_<transform>.png / .csv / .npz
  rows: reference of the rotated case | prediction (network + detected rotation) | |error| |
        network output WITHOUT rotation (shows what goes wrong if the symmetry is ignored)
  The .npz works with plot_growth_law.py (R(t) does not change under rotation, mirror or shift).

Needs parametric_pinn_kappa.py in the same folder (or --module NAME). CPU is fine (a few seconds).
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

MODULES = ["parametric_pinn_kappa", "Parametric_pinn_kappa"]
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


# ===================================================================== the 8 symmetries of the square + shifts
def transform(f, mirror, k, shift=(0, 0)):
    """mirror (transpose = reflection about the diagonal), then rotate by k x 90 degrees (np.rot90), then
    periodic shift. Works on one frame (n, n) or on a stack (T, n, n)."""
    ax = (-2, -1)
    g = np.swapaxes(f, -2, -1) if mirror else f
    g = np.rot90(g, k, axes=ax)
    if shift[0] or shift[1]:
        g = np.roll(g, shift, axis=ax)
    return g


def label(mirror, k, shift=(0, 0)):
    s = ("mirror + " if mirror else "") + f"rot {90 * k}"
    if shift[0] or shift[1]:
        s += f" + shift ({shift[0]},{shift[1]})"
    return s


def tag(mirror, k, shift=(0, 0)):
    s = ("mir_" if mirror else "") + f"rot{90 * k}"
    if shift[0] or shift[1]:
        s += f"_sh{shift[0]}-{shift[1]}"
    return s


def best_shift(a, b):
    """Periodic shift s that makes np.roll(b, s) closest to a (maximum of the circular cross-correlation)."""
    A = np.fft.fft2(a - a.mean())
    B = np.fft.fft2(b - b.mean())
    c = np.real(np.fft.ifft2(A * np.conj(B)))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = a.shape
    return (int(i) if i <= n0 // 2 else int(i) - n0, int(j) if j <= n1 // 2 else int(j) - n1)


def detect(snap, frame, allow_shift=True):
    """Try all 8 symmetries (and the best shift for each). Returns a list sorted by error:
    (relL2 %, mirror, k, shift)."""
    out = []
    for mirror in (False, True):
        for k in range(4):
            g = transform(frame, mirror, k)
            s = best_shift(snap, g) if allow_shift else (0, 0)
            g = transform(frame, mirror, k, s)
            out.append((P.rel_l2(g, snap) * 100, mirror, k, s))
    return sorted(out, key=lambda r: r[0])


def load_field(path, snap_t=None, stack_ok=True):
    if path.endswith(".npz"):
        d = np.load(path)
        key = next((k for k in ("phi", "frame", "snapshot", "ref") if k in d), d.files[0])
        arr = np.asarray(d[key], dtype=float)
    else:
        arr = np.asarray(np.load(path), dtype=float)
    if arr.ndim == 3 and stack_ok and snap_t is not None:
        arr = arr[int(snap_t)]
    return arr


def main():
    ap = argparse.ArgumentParser(description="Predict a rotated / mirrored / shifted pattern without retraining")
    ap.add_argument("--ckpt", required=True, help="trained model, e.g. ch_bidirectional_kappa_w384_s0.pt")
    ap.add_argument("--phibar", type=float, required=True)
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--rot", type=int, default=90, choices=[0, 90, 180, 270],
                    help="demo mode: rotation applied to the initial state (degrees, np.rot90 direction)")
    ap.add_argument("--mirror", action="store_true", help="demo mode: also mirror (transpose) the initial state")
    ap.add_argument("--shift", type=int, nargs=2, default=[0, 0], metavar=("DX", "DY"),
                    help="demo mode: also shift the initial state periodically by DX, DY grid points")
    ap.add_argument("--snapshot", help="your own given snapshot (64x64 .npy / .npz); default: demo mode")
    ap.add_argument("--truth", help="optional 41-frame reference of YOUR rotated case (.npz key 'phi' or .npy)")
    ap.add_argument("--snap-t", type=int, default=None,
                    help="time of the given snapshot (default: the model's anchor time, 20 for bidirectional)")
    ap.add_argument("--no-shift", action="store_true", help="only rotations / mirrors, no shift search")
    ap.add_argument("--match-tol", type=float, default=25.0,
                    help="largest snapshot mismatch (%%) still accepted as 'same pattern, transformed'")
    ap.add_argument("--force", action="store_true", help="make the figure even if no symmetry matches")
    ap.add_argument("--times", type=int, nargs="+", default=[0, 10, 20, 30, 40])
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
        print(f"  !! kappa={kap:g} is OUTSIDE the trained range [{ck['k_lo']:g}, {ck['k_hi']:g}]: extrapolation.")
    snap_t = a.snap_t if a.snap_t is not None else (int(P.ANCHOR_T[mode]) if P.ANCHOR_T[mode] > 0 else 20)
    T = P.TIMES

    # ---------------- the given snapshot and (if available) the true trajectory of the transformed case
    ref = P.get_ref(pb, kap)                               # original orientation (simulated if missing)
    truth, sym_err, demo_tr = None, None, None
    if a.snapshot:
        snap = load_field(a.snapshot, snap_t)
        if snap.shape != ref[0].shape:
            raise SystemExit(f"snapshot shape {snap.shape}, expected {ref[0].shape}")
        if a.truth:
            truth = load_field(a.truth, stack_ok=False)[: len(T)]
            if truth.shape != ref.shape:
                raise SystemExit(f"--truth has shape {truth.shape}, expected {ref.shape} (41 frames of 64x64)")
        src = f"snapshot from {a.snapshot} at t={snap_t}"
    else:
        demo_tr = (a.mirror, (a.rot // 90) % 4, tuple(a.shift))
        ic = transform(ref[0], *demo_tr)
        t0 = time.time()
        sol = P.ch_solve(ic, list(T), P.M, kap)            # independent ground truth, same solver as the data
        truth = np.array([sol[t] for t in T])
        sym_err = max(P.rel_l2(transform(ref[t], *demo_tr), truth[t]) for t in T) * 100
        snap = truth[snap_t]
        np.save(f"snapshot_{pb:g}_k{kap:g}_{tag(*demo_tr)}_t{snap_t}.npy", snap)
        src = (f"demo: initial state {label(*demo_tr)}, rotated case SIMULATED from it ({time.time() - t0:.1f}s), "
               f"its t={snap_t} frame used as the given snapshot")
        print(f"[symmetry check] rotate(original reference) vs simulated rotated case: max relL2 over t = "
              f"{sym_err:.1e} %  (should be ~1e-11: CH has no preferred direction)")

    # ---------------- network prediction (original orientation) and detection of the transform
    t0 = time.time()
    pred = P.predict_series(model, pb, kap)
    cands = detect(snap, pred[snap_t], allow_shift=not a.no_shift)
    err0, mir, k, sh = cands[0]
    second = cands[1][0]
    print(f"device {P.DEV} | mode={mode} | phi_bar={pb:g} kappa={kap:g} ({P.which_set(pb, kap)}) | {src}")
    print(f"network: 41 frames predicted in {time.time() - t0:.1f}s | matching the given snapshot with the "
          f"network's t={snap_t} frame under the 8 symmetries of the square"
          + ("" if a.no_shift else " (+ best periodic shift each)") + ":")
    for e, m_, k_, s_ in cands:
        print(f"   {label(m_, k_, s_):<34s} mismatch {e:6.2f} %" + ("   <- chosen" if (m_, k_, s_) == (mir, k, sh) else ""))
    ok = err0 <= a.match_tol and err0 <= 0.5 * second
    if demo_tr is not None:
        print(f"   applied in the demo: {label(*demo_tr)} -> detected "
              + ("CORRECTLY" if (mir, k, sh) == demo_tr or np.allclose(transform(pred[snap_t], mir, k, sh),
                                                                     transform(pred[snap_t], *demo_tr)) else "DIFFERENTLY"))
    if not ok:
        msg = (f"no symmetry of the square matches the snapshot well (best {err0:.1f} %, next {second:.1f} %). "
               f"The snapshot is not a rotated / mirrored / shifted version of a pattern this network knows, so "
               f"it cannot be predicted without retraining or fine-tuning on it.")
        if not a.force:
            raise SystemExit("!! " + msg + "  (--force makes the figure anyway)")
        print("!! " + msg)

    pred_tr = transform(pred, mir, k, sh)                  # the prediction of the transformed case
    known = sorted(set(P.known_times(ck, pb, kap)) | {snap_t})
    pt = [int(t) for t in T if t >= 1 and t not in known]
    R_pred = np.array([P.domain_size(pred_tr[t]) for t in T])
    stem = f"rotated_{mode}_{pb:g}_k{kap:g}_{tag(mir, k, sh)}"

    rows = []
    if truth is not None:
        rel = np.array([P.rel_l2(pred_tr[t], truth[t]) * 100 for t in T])
        raw = np.array([P.rel_l2(pred[t], truth[t]) * 100 for t in T])
        mae = np.array([np.abs(pred_tr[t] - truth[t]).mean() for t in T])
        R_ref = np.array([P.domain_size(truth[t]) for t in T])
        orig = np.array([P.rel_l2(pred[t], ref[t]) * 100 for t in T])
        print(f"\n t   relL2(%) with rotation   without rotation   [original case, same model]   R_ref   R_pred")
        for t in T:
            mark = "*" if t in known else " "
            print(f"{t:3d}{mark}       {rel[t]:7.2f}             {raw[t]:7.2f}               {orig[t]:7.2f}"
                  f"               {R_ref[t]:6.3f}  {R_pred[t]:6.3f}")
        print(f"(* = given / not counted)  mean over t = {pt[0]}..40 without given frames: WITH rotation "
              f"{rel[pt].mean():.2f} % | WITHOUT rotation {raw[pt].mean():.2f} % | original case {orig[pt].mean():.2f} % "
              f"| MAE {mae[pt].mean():.4f} | R(40) {R_pred[-1]:.3f} vs {R_ref[-1]:.3f}")
        print("   'with rotation' = 'original case' (up to round-off) whenever the snapshot is an exact rotation: "
              "rotating both fields does not change their distance.")
        with open(f"{stem}.csv", "w") as f:
            f.write("t,given,relL2_with_rotation_pct,relL2_without_rotation_pct,relL2_original_case_pct,MAE,R_ref,R_pred\n")
            for t in T:
                f.write(f"{t},{int(t in known)},{rel[t]:.4f},{raw[t]:.4f},{orig[t]:.4f},{mae[t]:.6f},"
                        f"{R_ref[t]:.4f},{R_pred[t]:.4f}\n")
        rows = ["ref", "pred", "err", "raw"]
    else:
        print("\n(no --truth given: predictions only, no errors)")
        with open(f"{stem}.csv", "w") as f:
            f.write("t,given,R_pred\n")
            for t in T:
                f.write(f"{t},{int(t in known)},{R_pred[t]:.4f}\n")
        rows = ["pred", "raw"]

    save = dict(t=T, phi_bar=pb, kappa=kap, anchor_t=int(snap_t), known_t=np.array(known, dtype=int),
                pred_model=pred_tr.astype(np.float32), snapshot=snap.astype(np.float32),
                transform=label(mir, k, sh), mirror=int(mir), rot_k=k, shift=np.array(sh))
    if truth is not None:
        save["ref"] = truth.astype(np.float32)
    np.savez_compressed(f"{stem}.npz", **save)

    # ---------------- figure
    times = [t for t in a.times if 0 <= t <= int(P.TAU_MAX)]
    nc, nr = len(times), len(rows)
    plt.rcParams["font.family"] = "serif"
    fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc + 1.2, 3.55 * nr), dpi=200, squeeze=False)
    vmax = max(max(np.abs(pred_tr[t] - truth[t]).max() for t in times), 1e-6) if truth is not None else 1
    names = {"ref": "Reference\n(rotated case)", "pred": "Prediction\n(network + rotation)",
             "err": "Absolute error", "raw": "Network output\nwithout rotation"}
    im_c = im_e = None
    for i, row in enumerate(rows):
        for j, t in enumerate(times):
            ax = axs[i, j]
            if row == "ref":
                im_c = ax.imshow(truth[t], cmap=P.CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
                ax.set_title(f"Reference t={t}" + (" (given)" if t == snap_t else ""), weight="bold", fontsize=11)
            elif row == "pred":
                show = snap if (truth is None and t == snap_t) else pred_tr[t]
                im_c = ax.imshow(show, cmap=P.CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
                ttl = f"Prediction t={t}"
                if truth is None and t == snap_t:
                    ttl = f"Given snapshot t={t}"
                elif truth is not None:
                    ttl += f"\nrel. L2 = {rel[t]:.2f}%"
                ax.set_title(ttl, weight="bold", fontsize=11)
            elif row == "err":
                im_e = ax.imshow(np.abs(pred_tr[t] - truth[t]), cmap="gray_r", vmin=0, vmax=vmax, origin="lower",
                                 interpolation="nearest")
                ax.set_title(f"|error| t={t}\nMAE = {mae[t]:.4f}", weight="bold", fontsize=11)
            else:
                ax.imshow(pred[t], cmap=P.CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
                ax.set_title(f"Not rotated t={t}" + (f"\nrel. L2 = {raw[t]:.2f}%" if truth is not None else ""),
                             weight="bold", fontsize=11, color="#7a1f1f")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(4 if t == snap_t and row != "raw" else 0.8); sp.set_color("black")
        axs[i, 0].set_ylabel(names[row], weight="bold", fontsize=12)
    if im_c is not None:                                   # phi colour bar beside the first two rows (same scale below)
        cb = fig.colorbar(im_c, ax=list(axs[:2, :].ravel()), fraction=0.02, pad=0.02)
        cb.set_label(r"$\phi$ (same scale in every $\phi$ row)", weight="bold")
    if im_e is not None:
        cb2 = fig.colorbar(im_e, ax=list(axs[rows.index("err"), :]), fraction=0.02, pad=0.02)
        cb2.set_label(r"$|\phi_{pred}-\phi_{ref}|$", weight="bold")
    if len(rows) > 2:                                      # own colour bar for the last row keeps the columns aligned
        cb3 = fig.colorbar(im_c, ax=list(axs[-1, :]), fraction=0.02, pad=0.02)
        cb3.set_label(r"$\phi$", weight="bold")
    head = (rf"{mode} model, $\bar\phi$ = {pb:g}, $\kappa$ = {kap:g} | given snapshot t={snap_t} | detected: "
            f"{label(mir, k, sh)} (mismatch {err0:.2f}%)")
    if truth is not None:
        head += f"\nmean rel. L2 with rotation {rel[pt].mean():.2f}%  |  without rotation {raw[pt].mean():.2f}%  |  no retraining"
    fig.suptitle(head, weight="bold", fontsize=12)
    fig.savefig(f"{stem}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"\nsaved {stem}.png, {stem}.csv, {stem}.npz"
          + ("" if a.snapshot else f", snapshot_{pb:g}_k{kap:g}_{tag(*demo_tr)}_t{snap_t}.npy (try it with --snapshot)"))


if __name__ == "__main__":
    main()
