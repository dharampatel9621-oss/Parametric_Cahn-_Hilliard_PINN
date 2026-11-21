"""
plot_kappa_effect.py -- does the two-parameter model get the EFFECT of kappa right?
One composition, several kappa values, reference vs prediction of the SAME trained network.

Figure  kappa_effect_<mode>_<phi_bar>.png
  left : average domain size R(t) for every kappa: reference (solid) and PINN (dashed, same colour)
  right: patterns at t = 40, reference (top row) and PINN (bottom row), one column per kappa
Table  printed and saved as kappa_effect_<mode>_<phi_bar>.csv: mean rel. L2, error at t = 40, R(40) pred / ref

Default: phi_bar = 0.47 and kappa = 1.1, 1.3, 1.6, 1.85. None of these pairs is in training and none is locked,
so every column is a genuine prediction of an unseen pair. Pairs with a test kappa (1.55) are refused unless
--final is given.

  python plot_kappa_effect.py --ckpt ch_bidirectional_kappa_w384_s0.pt
  python plot_kappa_effect.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.52 --kappas 1.0 1.2 1.4 1.7 2.0

Needs parametric_pinn_kappa.py in the same folder. CPU is fine (about a minute).
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import parametric_pinn_kappa as P

COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948", "#008300"]   # fixed order, one per kappa


def main():
    ap = argparse.ArgumentParser(description="Effect of kappa: reference vs PINN for one composition")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--phibar", type=float, default=0.47)
    ap.add_argument("--kappas", type=float, nargs="+", default=[1.1, 1.3, 1.6, 1.85])
    ap.add_argument("--tmin", type=float, default=5.0, help="first time on the R(t) plot (R is undefined in the noise)")
    ap.add_argument("--final", action="store_true", help="allow locked pairs (test kappa)")
    a = ap.parse_args()
    if len(a.kappas) > len(COLS):
        raise SystemExit(f"at most {len(COLS)} kappa values in one figure")
    for k in a.kappas:
        if P.is_locked(a.phibar, k) and not a.final:
            raise SystemExit(P.lock_message(a.phibar, k))
    model, ck = P.load_model(a.ckpt)
    model.eval()
    mode, pb, T = ck["mode"], a.phibar, P.TIMES

    rows = []
    for k in a.kappas:
        if not (ck["k_lo"] - 1e-9 <= k <= ck["k_hi"] + 1e-9):
            print(f"  !! kappa={k:g} is outside the trained range [{ck['k_lo']:g}, {ck['k_hi']:g}] (extrapolation)")
        ref, pred = P.get_ref(pb, k), P.predict_series(model, pb, k)
        known = P.known_times(ck, pb, k)
        pt = [int(t) for t in T if t >= 1 and t not in known]
        rel = np.array([P.rel_l2(pred[t], ref[t]) * 100 for t in T])
        rows.append(dict(k=k, ref=ref, pred=pred, set=P.which_set(pb, k), note=P.given_note(ck, pb, k),
                         Rr=np.array([P.domain_size(ref[t]) for t in T]),
                         Rp=np.array([P.domain_size(pred[t]) for t in T]),
                         mean=float(rel[pt].mean()), e40=float(rel[40])))

    print(f"\n{mode} model {a.ckpt}, phi_bar = {pb:g}")
    print("kappa   set      mean relL2(%)   relL2 t=40(%)   R(40) pred / ref")
    for r in rows:
        print(f"{r['k']:<6g}  {r['set']:<7s}  {r['mean']:10.2f}      {r['e40']:10.2f}      {r['Rp'][40]:.3f} / {r['Rr'][40]:.3f}")
    stem = f"kappa_effect_{mode}_{pb:g}"
    with open(f"{stem}.csv", "w") as f:
        f.write("kappa,set,mean_relL2_pct,relL2_t40_pct,R40_pred,R40_ref\n")
        for r in rows:
            f.write(f"{r['k']},{r['set']},{r['mean']:.4f},{r['e40']:.4f},{r['Rp'][40]:.4f},{r['Rr'][40]:.4f}\n")

    plt.rcParams["font.family"] = "serif"
    n = len(rows)
    fig = plt.figure(figsize=(5.4 + 2.5 * n, 5.4), dpi=200)
    gs = fig.add_gridspec(2, n + 2, width_ratios=[2.6, 0.35] + [1] * n, wspace=0.08, hspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    tt = T[T >= a.tmin]
    for i, r in enumerate(rows):
        ax.plot(tt, r["Rr"][tt], "-", color=COLS[i], lw=2.2, label=rf"$\kappa$ = {r['k']:g}")
        ax.plot(tt, r["Rp"][tt], "--", color=COLS[i], lw=1.6)
    ax.plot([], [], "-", color="0.35", lw=2.2, label="reference")
    ax.plot([], [], "--", color="0.35", lw=1.6, label="PINN")
    ax.set_xlabel("Time t", fontsize=11, weight="bold"); ax.set_ylabel("Average domain size R", fontsize=11, weight="bold")
    ax.set_title(rf"$\bar\phi$ = {pb:g}: domain size against time", fontsize=11, weight="bold")
    ax.grid(color="#e3e2dd", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    for i, r in enumerate(rows):
        for j, (data, lab) in enumerate(((r["ref"], "Reference"), (r["pred"], "PINN"))):
            axi = fig.add_subplot(gs[j, i + 2])
            axi.imshow(data[40], cmap=P.CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
            axi.set_xticks([]); axi.set_yticks([])
            for s in axi.spines.values():
                s.set_color(COLS[i]); s.set_linewidth(2.5)
            if j == 0:
                axi.set_title(rf"$\kappa$ = {r['k']:g}" + "\n" + rf"R = {r['Rr'][40]:.2f}", fontsize=10, weight="bold")
            else:
                axi.set_title(rf"R = {r['Rp'][40]:.2f}, L2 = {r['e40']:.1f}%", fontsize=9)
            if i == 0:
                axi.set_ylabel(f"{lab}\nt = 40", fontsize=10, weight="bold")
    fig.suptitle(rf"Effect of $\kappa$ at $\bar\phi$ = {pb:g}: one {mode} network, no snapshot of these pairs "
                 rf"(solid = reference, dashed = PINN)", fontsize=11, weight="bold")
    fig.savefig(f"{stem}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"\nsaved {stem}.png and {stem}.csv")


if __name__ == "__main__":
    main()
