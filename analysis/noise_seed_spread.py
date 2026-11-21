"""
noise_seed_spread.py -- how much do the growth exponent alpha and the domain size R(40) change when ONLY the random
initial noise changes? (solver only, no network)

This spread (sigma) is the tolerance used to judge a PINN growth law: if |alpha_PINN - alpha_ref| is below sigma, the
model is indistinguishable from the solver at this resolution.

For each (phi_bar, kappa) pair the reference solver (same scheme, time step and noise amplitude as the training data)
is run from --seeds different noise seeds. Seed 1 is the noise of all training data, so its R values match the
reference files exactly.

  python analysis/noise_seed_spread.py                                  (4 default pairs x 20 seeds, about 1 min)
  python analysis/noise_seed_spread.py --pairs 0.47,1.6 0.43,1.1 --seeds 10 --tfit 20
"""
import argparse
import numpy as np

N_GRID, M, NOISE_AMP, DT = 64, 2.0, 0.05, 0.01


def make_tools(n):
    k = 2 * np.pi * np.fft.fftfreq(n, d=1.0)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    ax = np.arange(n) - n // 2
    x, y = np.meshgrid(ax, ax, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2).astype(int).ravel()
    cnt = np.bincount(r)

    def domain_size(f):
        """First zero of the radially averaged autocorrelation S(r)."""
        g = f - f.mean()
        c = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(np.fft.fft2(g)) ** 2)))
        s = np.bincount(r, c.ravel()) / cnt
        s = s[: n // 2 + 1] / s[0]
        for i in range(1, len(s)):
            if s[i] <= 0 < s[i - 1]:
                return i - 1 + s[i - 1] / (s[i - 1] - s[i])
        return np.nan

    return k2, domain_size


def run(pb, kap, seed, n=N_GRID, t_end=40.0, dt=DT, every=1.0):
    """Semi-implicit spectral CH from pb + uniform noise (seed); returns times and R(t)."""
    k2, domain_size = make_tools(n)
    phi = pb + NOISE_AMP * (2 * np.random.default_rng(seed).random((n, n)) - 1)
    den = 1 + dt * M * kap * k2 ** 2
    per = int(round(every / dt))
    ts, rs = [], []
    for i in range(int(round(t_end / dt)) + 1):
        if i % per == 0:
            ts.append(i * dt)
            rs.append(domain_size(phi))
        fp = 2 * phi * (1 - phi) * (1 - 2 * phi)
        phi = np.real(np.fft.ifft2((np.fft.fft2(phi) - dt * M * k2 * np.fft.fft2(fp)) / den))
    return np.array(ts), np.array(rs)


def alpha(t, r, tmin, tmax=np.inf):
    """Least-squares slope of log R against log t on tmin <= t <= tmax."""
    m = (t >= tmin) & (t <= tmax) & np.isfinite(r) & (r > 0)
    return np.polyfit(np.log(t[m]), np.log(r[m]), 1)[0]


def main():
    ap = argparse.ArgumentParser(description="Spread of alpha and R(40) between initial noises (solver only)")
    ap.add_argument("--pairs", nargs="+", default=["0.36,1.55", "0.64,1.55", "0.43,1.1", "0.58,1.85"],
                    help="pairs phi_bar,kappa")
    ap.add_argument("--seeds", type=int, default=20, help="number of noise seeds (1 .. seeds)")
    ap.add_argument("--tfit", type=float, default=20.0, help="start of the power-law fit")
    a = ap.parse_args()
    print(f"alpha fitted on t >= {a.tfit:g}; {a.seeds} noise seeds per pair (seed 1 = the training-data noise)")
    print(f"{'phi_bar':>7s} {'kappa':>6s}   alpha mean +- sigma   [min, max]        R(40) mean +- sigma   seed-1 R(40)")
    for item in a.pairs:
        pb, kap = (float(v) for v in item.replace(":", ",").split(","))
        al, r40 = [], []
        for s in range(1, a.seeds + 1):
            t, r = run(pb, kap, s)
            al.append(alpha(t, r, a.tfit))
            r40.append(r[-1])
        al, r40 = np.array(al), np.array(r40)
        print(f"{pb:7.2f} {kap:6.2f}   {al.mean():.3f} +- {al.std():.3f}     [{al.min():.3f}, {al.max():.3f}]"
              f"     {r40.mean():.3f} +- {r40.std():.3f}      {r40[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
