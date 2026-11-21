"""
parametric_pinn_kappa.py -- TWO-parameter Cahn-Hilliard PINN: ONE network  phi(x, y, t; phi_bar, kappa).
=====================================================================================================
Same method as parametric_pinn_v4.py (snapshot of every target inside the one training run), with the
gradient-energy coefficient kappa as a second parameter input. After training, the network predicts any
composition phi_bar in 0.20..0.90 and any kappa in 1.0..2.0 without retraining.
64 x 64 periodic, t = 0..40, M = 2.0. Self-contained (numpy + torch).

WHY kappa = 1.0 ... 2.0  (measured with the reference solver before choosing)
  lower limit 1.0 : below it the reference solver itself needs a smaller time step (kappa = 0.8: 2% change
                    at t = 40 between dt = 0.01 and dt = 0.0025; kappa >= 1.0: 0.4% or less), and the
                    interface becomes thinner than about 3 grid points.
  upper limit 2.0 : the dynamics slow down as kappa grows; at kappa = 2.0 the compositions 0.30 and 0.70
                    have only just started to separate at t = 40 (std of phi = 0.05).
  kappa = 1.3 (all earlier work) lies inside the range and is deliberately NOT a training kappa.

WHAT IS TRAINED (single run)
  1. TRAIN grid: 10 compositions x 5 kappas (1.0, 1.2, 1.4, 1.7, 2.0) = 50 trajectories, snapshots phi and
     exact mu at t = 5, 10, ..., 40. Kappas are spaced by a constant ratio (~1.19) because patterns change
     faster with kappa at small kappa.
  2. TARGETS (phi_bar, kappa): validation (0.45, 1.3), (0.55, 1.3) and test (0.36, 1.55), (0.64, 1.55).
     ONLY their snapshot at the anchor time is used (bidirectional t = 20, backward t = 40).
     Their kappas (1.3 and 1.55) are in no training trajectory: new composition AND new kappa.
  3. Cahn-Hilliard residual + mass conservation over the whole (phi_bar, kappa) range; 30% of the
     collocation points sit exactly at the target pairs, spread over all times.
  Forward mode: t = 0 is built into the network for every (phi_bar, kappa), so no snapshot is added and
  the forward network is the plain two-parameter model.
  Missing reference files are simulated automatically with the same solver and the same noise as the
  existing kappa = 1.3 files (checked), and saved as reference_frames_<phi_bar>_<kappa>.npz.

CHANGES RELATIVE TO parametric_pinn_v4.py (everything else is identical)
  - kappa is sampled, embedded (5 terms, like t and phi_bar) and used in the residual, mu and mass terms
  - built-in initial condition keeps noise modes |n| <= 12 (was 10): needed for kappa = 1.0
  - target collocation points cover all times (v4: only within 5 time units of the anchor)
  - L-BFGS runs in rounds with NEW collocation points each round and prints a held-out PDE value;
    the saved model is the one with the lowest VALIDATION error among end-of-Adam and the L-BFGS rounds
  - 80,000 Adam epochs (50 trajectories instead of 10); data batch per epoch has the same size as in v4
  - `sweep`: one table + map over many (phi_bar, kappa) pairs, with a bilinear-interpolation baseline

VERSION 2 (after the first bidirectional run, 8 x 256 network: validation mean 3.79%, unseen pairs 3.37%)
  What that run showed, and what was changed because of it:
  1. The network did not fit the 50 training trajectories tightly: fit error 2.2-2.6% at kappa = 1.0,
     about 1% at kappa = 2.0 (v4 with 10 trajectories: 0.03-0.4%).   -> hidden width 256 -> 384.
  2. In L-BFGS the data term used the same 204 grid points of every frame during a whole round. A frame
     has about 300 active Fourier modes, so 204 points cannot pin it down: the data loss was 1.8e-4 on
     those points and 7.9e-4 on new points.   -> L-BFGS now uses 1024 points of every frame (as v4 did).
  3. The last L-BFGS round changed the validation mean by 0.06 points in more than an hour, and the
     held-out PDE value was worse than at the end of Adam.   -> 4 rounds x 1000 iterations (was 4 x 2000).
  Nothing else was changed (same data, same pairs, same loss weights), so the new validation numbers can be
  compared directly with 3.79%. Convenience: output names contain the width (ch_<mode>_kappa_w384_s0.pt, so
  the files of the first run are not overwritten), --auto-resume continues an interrupted job, an Adam time
  estimate is printed after 500 epochs, a [fit] line shows the training fit every 1000 epochs, and the chunk
  sizes are halved automatically if the GPU runs out of memory.

PROTOCOL
  val   (0.45, 1.3), (0.55, 1.3)     shown during training; decide every setting on these
  test  (0.36, 1.55), (0.64, 1.55)   locked, and so is every pair with kappa = 1.55: only with --final, once
  any other pair                      "unseen": nothing of it is in training (t = 0 is built in for forward)

COMMANDS
  python parametric_pinn_kappa.py data                                  (make all reference files, CPU, ~2 min)
  python parametric_pinn_kappa.py train --mode bidirectional --seed 0 --auto-resume
        (--auto-resume: start from the newest checkpoint of this run if there is one, else from scratch;
         submit the same line again after a time limit and it continues)
  python parametric_pinn_kappa.py train --mode backward --seed 0 --auto-resume
  python parametric_pinn_kappa.py train --mode forward --seed 0 --auto-resume
  python parametric_pinn_kappa.py train --mode bidirectional --width 256 --name lbfgsfix \
         --resume ckpt_bidirectional_kappa_s0_adam_final.pt --resume-ep 80000
        (2-hour check: only the new L-BFGS stage, started from the Adam weights of the first 8 x 256 run)
  python parametric_pinn_kappa.py predict --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6
  python parametric_pinn_kappa.py sweep --ckpt ch_bidirectional_kappa_w384_s0.pt ch_bidirectional_kappa_s0.pt
  python parametric_pinn_kappa.py sweep --ckpt ch_bidirectional_kappa_w384_s0.pt --final     (test pairs, ONCE)
  PINN_SMOKE=1 python parametric_pinn_kappa.py train --mode bidirectional                    (tiny CPU smoke test)
"""
import os
import sys
import csv
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

torch.set_default_dtype(torch.float64)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE = os.environ.get("PINN_SMOKE") == "1"
SCRIPT = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "parametric_pinn_kappa.py"

# ===================================================================== CONFIG
TRAIN_MODE = "bidirectional"               # "forward" | "backward" | "bidirectional"  (--mode overrides)
ANCHOR_T = {"forward": 0.0, "backward": 40.0, "bidirectional": 20.0}

N_GRID, X_LO, L, TAU_MAX = 64, 1.0, 64.0, 40.0
M = 2.0              # mobility in FRAME time units = sim M (2.0) x frame spacing (1.0). Checked at startup.
STRICT_CHECK = True  # abort if the data do not follow CH with this M
NOISE_AMP, NOISE_SEED, SIM_DT = 0.05, 1, 0.01      # reference generator: identical to the existing kappa = 1.3 files

K_LO, K_HI = 1.0, 2.0                      # kappa range of the model (see the header for the reasons)
FILE_PATTERN = "reference_frames_{pb:g}_{kappa:g}.npz"
TRAIN_PHIBARS = [0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90]
TRAIN_KAPPAS = [1.0, 1.2, 1.4, 1.7, 2.0]             # constant ratio ~1.19
VAL_TARGETS = [(0.45, 1.3), (0.55, 1.3)]             # (phi_bar, kappa): anchor snapshot in training, errors shown
TEST_TARGETS = [(0.36, 1.55), (0.64, 1.55)]          # anchor snapshot in training, errors LOCKED
TEST_KAPPAS = [1.55]                                  # every pair with this kappa is locked until --final
UNSEEN_PAIRS = [(0.43, 1.1), (0.58, 1.1),            # nothing in training: new phi_bar AND new kappa ...
                (0.33, 1.3), (0.47, 1.3), (0.52, 1.3), (0.67, 1.3),
                (0.43, 1.85), (0.58, 1.85),
                (0.47, 1.4), (0.52, 1.7)]            # ... and new phi_bar at a training kappa
DATA_TIMES = [5, 10, 15, 20, 25, 30, 35, 40]         # snapshot times used for the training grid (t=0 not used)

WIDTH, DEPTH, N_MODES = 384, 8, 16     # width 256 underfitted the 50 trajectories (see VERSION 2 in the header)
IC_CUT = 12          # forward hard IC: noise band-limited to radial |n| <= IC_CUT (unstable modes at kappa=1: |n| < 10.2)

W_DATA, W_MU, W_PDE, W_MASS = 100.0, 10.0, 1.0, 1000.0
W_SNAP = 100.0       # weight of the target-snapshot loss
TARGET_PDE_FRAC = 0.3  # share of PDE collocation points placed exactly at the target (phi_bar, kappa) pairs
SCALE_EVOL, SCALE_CONST = 0.01, 0.01
N_T_BINS = 20
EPS0, EPS1, W_FLOOR = 1e-3, 5e-2, 0.02    # causal weights (ordered by distance from the anchor time)

N_PDE, N_PDE_LBFGS, CHUNK = 20000, 100000, 20000   # CHUNK = Adam batch: same GPU memory in L-BFGS
N_HOLD = 20000       # held-out collocation points: never trained on, only printed
N_DATA_BATCH = 81920  # Adam: data points per epoch over ALL training frames, new points every epoch
N_DATA_LBFGS = 1024   # L-BFGS: grid points of EVERY frame, fixed within a round (must exceed the ~300 modes of a frame)
DATA_CHUNK = 40960    # data points per forward/backward pass (memory only; the loss value does not depend on it)
N_MASS, MASS_GRID = 32, 32
EARLY_WINDOW, EARLY_FRAC = 5.0, 0.3

# lbfgs = total iterations, split into lbfgs_rounds rounds; every round draws new collocation points
TRAIN_CFG = dict(adam=80000, lr=5e-4, lbfgs=4000, lbfgs_rounds=4, curriculum=20000)
LR_MIN = 1e-6
LOG_EVERY, DIAG_EVERY, CKPT_EVERY = 100, 1000, 5000

if SMOKE:
    WIDTH, DEPTH = 32, 3
    TRAIN_CFG = dict(adam=40, lr=5e-4, lbfgs=8, lbfgs_rounds=2, curriculum=20)
    N_PDE, N_PDE_LBFGS, CHUNK, N_DATA_BATCH, N_HOLD = 300, 600, 300, 4000, 300
    N_DATA_LBFGS, DATA_CHUNK = 96, 3000
    N_MASS, MASS_GRID = 4, 8
    LOG_EVERY, DIAG_EVERY, CKPT_EVERY = 10, 20, 20


# ===================================================================== SETS OF (phi_bar, kappa) PAIRS
def _r(v):
    return round(float(v), 6)


def _key(pb, kap):
    return (_r(pb), _r(kap))


TRAIN_PAIRS = [(pb, k) for k in TRAIN_KAPPAS for pb in TRAIN_PHIBARS]


def which_set(pb, kap):
    k = _key(pb, kap)
    if k in {_key(*p) for p in TEST_TARGETS}:
        return "test"
    if k in {_key(*p) for p in VAL_TARGETS}:
        return "val"
    if k in {_key(*p) for p in TRAIN_PAIRS}:
        return "train"
    return "unseen"


def is_locked(pb, kap):
    return which_set(pb, kap) == "test" or _r(kap) in {_r(k) for k in TEST_KAPPAS}


def lock_message(pb, kap):
    return (f"(phi_bar={pb:g}, kappa={kap:g}) is LOCKED (test pair or test kappa {TEST_KAPPAS}): add --final "
            f"(only once, after every setting has been decided on the validation pairs).")


def parse_pairs(items):
    out = []
    for s in items:
        try:
            pb, kap = s.replace(":", ",").split(",")
            out.append((float(pb), float(kap)))
        except ValueError:
            raise SystemExit(f"cannot read the pair '{s}': write phi_bar,kappa  e.g. 0.45,1.3")
    return out


# ===================================================================== NUMPY HELPERS
_k = 2.0 * np.pi * np.fft.fftfreq(N_GRID, d=1.0)
_K2 = _k[:, None] ** 2 + _k[None, :] ** 2
_n = np.rint(np.fft.fftfreq(N_GRID, d=1.0 / N_GRID)).astype(int)
TIMES = np.arange(int(TAU_MAX) + 1)


def lap_np(f):
    return np.real(np.fft.ifft2(-_K2 * np.fft.fft2(f)))


def fprime_np(p):
    return 2.0 * p * (1.0 - p) * (1.0 - 2.0 * p)


def mu_np(p, kappa):
    return fprime_np(p) - kappa * lap_np(p)


def bandlimit(f, cut):
    NI, NJ = np.meshgrid(_n, _n, indexing="ij")
    return np.real(np.fft.ifft2(np.fft.fft2(f) * (NI ** 2 + NJ ** 2 <= cut * cut)))


def ch_solve(phi0, times, m, kappa, dt=SIM_DT):
    """Same semi-implicit spectral scheme as the reference generator (time in frame units)."""
    phi = phi0.copy()
    steps = {int(round(t / dt)): t for t in times}
    denom = 1.0 + dt * m * kappa * _K2 ** 2
    out, n_end = {}, max(steps)
    for i in range(n_end + 1):
        if i in steps:
            out[steps[i]] = phi.copy()
        if i == n_end:
            break
        phi = np.real(np.fft.ifft2((np.fft.fft2(phi) - dt * m * _K2 * np.fft.fft2(fprime_np(phi))) / denom))
    return out


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def domain_size(f):
    g = f - f.mean()
    if g.std() < 1e-6:
        return 0.0
    c = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(np.fft.fft2(g)) ** 2)))
    ax = np.arange(N_GRID) - N_GRID // 2
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2).astype(int).ravel()
    S = np.bincount(r, c.ravel()) / np.bincount(r)
    S = S[: N_GRID // 2 + 1] / S[0]
    for i in range(1, len(S)):
        if S[i] <= 0 < S[i - 1]:
            return i - 1 + S[i - 1] / (S[i - 1] - S[i])
    return 0.0


# ===================================================================== REFERENCE FILES
def ref_path(pb, kap):
    return FILE_PATTERN.format(pb=pb, kappa=kap)


_ref_cache = {}


def load_ref(pb, kap):
    key = ref_path(pb, kap)
    if key not in _ref_cache:
        try:
            _ref_cache[key] = np.load(key)["phi"][: int(TAU_MAX) + 1]
        except FileNotFoundError:
            return None
    return _ref_cache[key]


def initial_noise():
    return NOISE_AMP * (2.0 * np.random.default_rng(NOISE_SEED).random((N_GRID, N_GRID)) - 1.0)


_noise_ok = None


def _legacy_noise_ok():
    """True if the files already in the folder (any phi_bar at kappa = 1.3) start from the noise this script
    generates. Simulating new files next to files with a different noise would silently mix two data sets."""
    global _noise_ok
    if _noise_ok is None:
        _noise_ok = True
        for pb in TRAIN_PHIBARS + [p for p, _ in VAL_TARGETS] + [p for p, _ in UNSEEN_PAIRS]:
            fr = load_ref(pb, 1.3)
            if fr is not None:
                _noise_ok = bool(np.allclose(fr[0] - pb, initial_noise(), atol=1e-8))
                break
    return _noise_ok


def make_reference(pb, kap, quiet=False):
    """Simulate a missing reference with the same solver and noise as the existing data, and save it."""
    if not _legacy_noise_ok():
        raise SystemExit(f"{ref_path(pb, kap)} is missing and cannot be simulated here: the kappa = 1.3 files in this "
                         f"folder do not start from noise seed {NOISE_SEED} / amplitude {NOISE_AMP}. Generate the file "
                         f"with your reference script (same noise for every file).")
    t0 = time.time()
    out = ch_solve(pb + initial_noise(), [int(t) for t in TIMES], M, kap)
    frames = np.array([out[int(t)] for t in TIMES])
    tmp = ref_path(pb, kap) + f".tmp{os.getpid()}.npz"          # atomic: several jobs may start together
    np.savez_compressed(tmp, phi=frames, T=TIMES.astype(float), t=TIMES, kappa=kap, M=M, M_frame=M, dt=SIM_DT,
                        frame_dt=1.0, phi_bar=pb, seed=NOISE_SEED, noise=NOISE_AMP)
    os.replace(tmp, ref_path(pb, kap))
    if not quiet:
        print(f"   simulated {ref_path(pb, kap)} ({time.time() - t0:.1f}s, same solver and noise as the data)", flush=True)
    return frames


def get_ref(pb, kap):
    ref = load_ref(pb, kap)
    return make_reference(pb, kap) if ref is None else ref


# ===================================================================== NETWORK
class FourierField(nn.Module):
    """Band-limited periodic field eta(x,y) and its exact Laplacian (buffers -> saved in the checkpoint)."""

    def __init__(self, K):
        super().__init__()
        for nm in ("KX", "KY", "A", "B"):
            self.register_buffer(nm, torch.zeros(1, K))

    @staticmethod
    def from_grid(field, cut):
        F = np.fft.fft2(field) / field.size
        I, J = np.meshgrid(np.arange(N_GRID), np.arange(N_GRID), indexing="ij")
        mask = (_n[I] ** 2 + _n[J] ** 2 <= cut * cut) & ((I + J) > 0)
        ff = FourierField(int(mask.sum()))
        c = F[mask]
        for nm, v in zip(("KX", "KY", "A", "B"), (_k[I[mask]], _k[J[mask]], c.real, -c.imag)):
            getattr(ff, nm).copy_(torch.tensor(v, dtype=torch.float64).view(1, -1))
        return ff

    def forward(self, x, y):
        ph = self.KX * (x - X_LO) + self.KY * (y - X_LO)
        w = self.A * torch.cos(ph) + self.B * torch.sin(ph)
        return w.sum(1, keepdim=True), (-(self.KX ** 2 + self.KY ** 2) * w).sum(1, keepdim=True)


def _emb(s):
    return torch.cat([s, torch.sin(np.pi * s), torch.cos(np.pi * s),
                      torch.sin(2 * np.pi * s), torch.cos(2 * np.pi * s)], 1)


class CoreNet(nn.Module):
    """MLP with exactly periodic Fourier features in x,y and 5-term embeddings of t, phi_bar and kappa.
    Inputs: 4 * 16 Fourier features + 3 * 5 = 79."""

    def __init__(self, width, depth, n_modes=N_MODES, k_lo=K_LO, k_hi=K_HI):
        super().__init__()
        self.register_buffer("n", torch.arange(1, n_modes + 1, dtype=torch.float64))
        self.register_buffer("krange", torch.tensor([float(k_lo), float(k_hi)]))   # saved with the weights
        d, layers = 4 * n_modes + 15, []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers += [nn.Linear(d, 2)]
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, t, pb, kap):
        k = 2 * np.pi * self.n / L
        sk = (kap - self.krange[0]) / (self.krange[1] - self.krange[0]) * 2 - 1      # kappa -> [-1, 1]
        h = torch.cat([torch.sin(x * k), torch.cos(x * k), torch.sin(y * k), torch.cos(y * k),
                       _emb(t / TAU_MAX * 2 - 1), _emb(pb * 2 - 1), _emb(sk)], 1)
        o = self.net(h)
        return o[:, 0:1], o[:, 1:2]


def fprime_t(p):
    return 2 * p * (1 - p) * (1 - 2 * p)


class CHNet(nn.Module):
    """forward       : phi = phi_bar + delta + eta + (t/T) NN_phi,  mu = f'(phi0) - kappa lap(eta) + (t/T) NN_mu
                       (IC exact for every phi_bar and every kappa)
       backward/bidir: phi = phi_bar + delta + NN_phi,  mu = f'(phi_bar + delta) + NN_mu  (anchor is a soft loss)
       delta = mean of the shared noise (~ -2e-4), so the IC and mass target match the data exactly."""

    def __init__(self, eta, mode, delta, width=WIDTH, depth=DEPTH):
        super().__init__()
        self.core = CoreNet(width, depth)
        self.eta = eta
        self.mode = mode
        self.register_buffer("delta", torch.tensor(float(delta)))

    def forward(self, x, y, t, pb, kap):
        a, b = self.core(x, y, t, pb, kap)
        if self.mode == "forward":
            e, le = self.eta(x, y)
            phi0 = pb + self.delta + e
            mu0 = fprime_t(phi0) - kap * le
            s = t / TAU_MAX
            return phi0 + s * a, mu0 + s * b
        base = pb + self.delta
        return base + a, fprime_t(base) + b


def save_ckpt(model, path, **meta):
    kr = model.core.krange.tolist()
    torch.save({"state": model.state_dict(), "mode": model.mode, "width": model.core.net[0].out_features,
                "depth": sum(isinstance(m, nn.Linear) for m in model.core.net) - 1, "M": M, "k_lo": kr[0],
                "k_hi": kr[1], "ic_cut": IC_CUT, **meta}, path)


def load_model(path):
    ck = torch.load(path, map_location=DEV)
    sd = ck["state"]
    if "core.krange" not in sd:
        raise SystemExit(f"{path} is not a two-parameter (kappa) checkpoint: use the script that trained it.")
    model = CHNet(FourierField(sd["eta.A"].shape[1]), ck["mode"], float(sd["delta"]), ck["width"], ck["depth"]).to(DEV)
    model.load_state_dict(sd)
    return model, ck


# ===================================================================== WHAT A MODEL WAS GIVEN
def _ck_train_pairs(ck):
    return {_key(p, k) for k in ck.get("train_kappas", TRAIN_KAPPAS) for p in ck.get("train_phibars", TRAIN_PHIBARS)}


def _ck_targets(ck):
    return {_key(p, k) for p, k in (ck.get("targets") or [])}


def known_times(ck, pb, kap):
    """Times at which the frame of this pair was GIVEN to the model (hard IC or training data).
    These frames are not predictions: they are marked with * and left out of every mean."""
    kn = {0} if ck["mode"] == "forward" else set()
    if _key(pb, kap) in _ck_train_pairs(ck):
        kn |= {int(t) for t in ck.get("data_times", DATA_TIMES)}
    if _key(pb, kap) in _ck_targets(ck):
        kn.add(int(ANCHOR_T[ck["mode"]]))
    return sorted(kn)


def given_note(ck, pb, kap):
    kn = known_times(ck, pb, kap)
    ic = "t=0 built in" if (0 in kn and ck["mode"] == "forward") else ""
    rest = [t for t in kn if not (t == 0 and ck["mode"] == "forward")]
    if rest:
        return (ic + "; " if ic else "") + "snapshot t=" + ",".join(map(str, rest)) + " used in training"
    return (ic + "; " if ic else "") + "NO snapshot of this pair"


def _bracket(v, grid):
    g, v = sorted({_r(x) for x in grid}), _r(v)
    if v in g:
        return [(v, 1.0)]
    lo, hi = [x for x in g if x < v], [x for x in g if x > v]
    if not lo or not hi:
        return None
    a, b = max(lo), min(hi)
    w = (v - a) / (b - a)
    return [(a, 1.0 - w), (b, w)]


def interp_baseline(ck, pb, kap, t):
    """No-physics reference: bilinear interpolation in (phi_bar, kappa) between the nearest TRAINING trajectories
    at a data time. None for training pairs, outside the training grid, or at times without training data."""
    if int(t) not in {int(v) for v in ck.get("data_times", DATA_TIMES)}:
        return None
    bp = _bracket(pb, ck.get("train_phibars", TRAIN_PHIBARS))
    bk = _bracket(kap, ck.get("train_kappas", TRAIN_KAPPAS))
    if bp is None or bk is None or (len(bp) == 1 and len(bk) == 1):
        return None
    out = 0.0
    for p, wp in bp:
        for k, wk in bk:
            fr = load_ref(p, k)
            if fr is None:
                return None
            out = out + wp * wk * fr[int(t)]
    return out


# ===================================================================== DATA + CHECKS
def check_split():
    tr = {_key(*p) for p in TRAIN_PAIRS}
    va, te = {_key(*p) for p in VAL_TARGETS}, {_key(*p) for p in TEST_TARGETS}
    if tr & va or tr & te or va & te:
        raise SystemExit("train / val / test pairs overlap: check TRAIN_PHIBARS, TRAIN_KAPPAS, VAL_TARGETS, TEST_TARGETS")
    bad = [k for k in TRAIN_KAPPAS + [k for _, k in VAL_TARGETS + TEST_TARGETS] if not (K_LO - 1e-9 <= k <= K_HI + 1e-9)]
    if bad:
        raise SystemExit(f"kappa values {bad} are outside the model range [{K_LO}, {K_HI}]")


def load_training_data():
    """All trajectories of the training grid (simulated if missing). Every file must share the frame-0 noise."""
    train, eta_full, made = [], None, 0
    for pb, kap in TRAIN_PAIRS:
        fr = load_ref(pb, kap)
        if fr is None:
            fr = make_reference(pb, kap, quiet=True)
            made += 1
        noise = fr[0] - pb
        if eta_full is None:
            eta_full = noise
        elif not np.allclose(noise, eta_full, atol=1e-8):
            raise SystemExit(f"{ref_path(pb, kap)}: frame-0 noise differs from the other files (every file needs "
                             f"T_START=0 and the same SEED).")
        train.append({"phi_bar": pb, "kappa": kap, "frames": fr})
    if eta_full.std() > 0.2:
        raise SystemExit("frame 0 already looks phase-separated (std > 0.2): regenerate data with T_START=0.")
    print(f"Training grid: {len(TRAIN_PHIBARS)} phi_bar x {len(TRAIN_KAPPAS)} kappa = {len(train)} trajectories"
          + (f" ({made} simulated now)" if made else "") + f" | frame0 noise std={eta_full.std():.4f}")
    for kap in TRAIN_KAPPAS:
        row = [d for d in train if _r(d["kappa"]) == _r(kap)]
        print(f"   kappa={kap:<4g}: std(phi) at t=40 for phi_bar " + " ".join(
            f"{d['phi_bar']:g}:{d['frames'][-1].std():.2f}" for d in row))
    return train, eta_full


def physics_check(train, eta_full):
    """Per training kappa: do the data follow CH with this M, and how accurate is the built-in initial state?"""
    for kap in TRAIN_KAPPAS:
        row = [d for d in train if _r(d["kappa"]) == _r(kap)]
        ds = max(row, key=lambda d: np.linalg.norm(d["frames"][-1] - d["frames"][0]))
        fr, pb = ds["frames"], ds["phi_bar"]
        times = [10, 20, 30, 40]
        ex = ch_solve(fr[0], times, M, kap)
        bl = ch_solve(pb + eta_full.mean() + bandlimit(eta_full - eta_full.mean(), IC_CUT), times, M, kap)
        e_ex = [rel_l2(ex[t], fr[t]) * 100 for t in times]
        e_bl = [rel_l2(bl[t], fr[t]) * 100 for t in times]
        num = den = 0.0
        for t in (10, 20, 30):
            fd, lm = (fr[t + 1] - fr[t - 1]) / 2.0, lap_np(mu_np(fr[t], kap))
            num += float(np.sum(fd * lm)); den += float(np.sum(lm * lm))
        m_eff = num / den if den > 0 else float("nan")
        print(f"[check] kappa={kap:<4g} phi_bar={pb:g}: CH from exact frame0, L2% t=10/20/30/40 = "
              + "/".join(f"{e:.2f}" for e in e_ex) + " (should be ~0) | from built-in IC |n|<=" + f"{IC_CUT}: "
              + "/".join(f"{e:.2f}" for e in e_bl) + f" (forward best case) | M_eff={m_eff:.2f}", flush=True)
        if e_ex[-1] > 5.0:
            msg = (f"kappa={kap}: data do not follow CH with M={M} in frame units ({e_ex[-1]:.1f}% at t=40). "
                   f"Fit suggests M ~ {m_eff:.2f} (= sim M x frame spacing).")
            if STRICT_CHECK:
                raise SystemExit(msg)
            print("  !! " + msg)


# ===================================================================== TRAINING MACHINERY
ax_ = X_LO + np.arange(N_GRID)
_gx, _gy = np.meshgrid(ax_, ax_, indexing="ij")
GX = torch.tensor(_gx.reshape(-1, 1), device=DEV)
GY = torch.tensor(_gy.reshape(-1, 1), device=DEV)
NG2 = N_GRID * N_GRID
g = lambda u, v: torch.autograd.grad(u, v, torch.ones_like(u), create_graph=True)[0]


class SnapBank:
    """Snapshots (phi and exact mu) on the 64x64 grid. items: list of (phi_bar, kappa, t, frame)."""

    def __init__(self, items, n_per_frame, var_phi=None, var_mu=None):
        T_ = lambda a: torch.tensor(np.array(a), device=DEV)
        self.phi = T_([f.reshape(-1) for _, _, _, f in items])
        self.mu = T_([mu_np(f, k).reshape(-1) for _, k, _, f in items])
        self.pb = T_([p for p, _, _, _ in items])
        self.kap = T_([k for _, k, _, _ in items])
        self.t = T_([float(t) for _, _, t, _ in items])
        self.nf, self.n = len(items), min(n_per_frame, NG2)
        self.var_phi = var_phi or max(float(self.phi.var(1).mean()), 1e-8)
        self.var_mu = var_mu or max(float(self.mu.var(1).mean()), 1e-8)

    def with_points(self, n):
        """The same snapshots (no copy of the data) with another number of grid points per frame."""
        other = SnapBank.__new__(SnapBank)
        other.__dict__.update(self.__dict__)
        other.n = min(int(n), NG2)
        return other

    def batch(self):
        idx = torch.randperm(NG2, device=DEV)[: self.n]
        rep = lambda v: v[:, None].expand(self.nf, self.n).reshape(-1, 1)
        return (GX[idx].repeat(self.nf, 1), GY[idx].repeat(self.nf, 1), rep(self.t), rep(self.pb), rep(self.kap),
                self.phi[:, idx].reshape(-1, 1), self.mu[:, idx].reshape(-1, 1))


class TimeSampler:
    """Collocation times that grow outwards from the anchor time (curriculum) and causal bins by distance."""

    def __init__(self, mode):
        self.mode, self.ta = mode, ANCHOR_T[mode]
        self.dmax = max(self.ta, TAU_MAX - self.ta)

    def sample(self, n, window):
        w = min(window, self.dmax)
        d = torch.rand(n, 1, device=DEV) * w
        ne = int(EARLY_FRAC * n)
        d[:ne] = torch.rand(ne, 1, device=DEV) * min(EARLY_WINDOW, w)
        if self.mode == "forward":
            sgn = torch.ones_like(d)
        elif self.mode == "backward":
            sgn = -torch.ones_like(d)
        else:
            sgn = torch.where(torch.rand_like(d) < 0.5, -1.0, 1.0)
        return (self.ta + sgn * d).clamp(0.0, TAU_MAX)

    def bins(self, t):
        return ((t.view(-1) - self.ta).abs() / self.dmax * N_T_BINS).long().clamp(0, N_T_BINS - 1)


def sample_pde(n, ts, window, pb_range, k_range, targets=None, frac=0.0):
    """Collocation points (x, y, t, phi_bar, kappa). A share `frac` sits exactly at the target pairs; those
    points are chosen at random among all points, so they cover every time."""
    u = torch.rand(n, 4, device=DEV)
    t = ts.sample(n, window)
    pb = pb_range[0] + u[:, 2:3] * (pb_range[1] - pb_range[0])
    kap = k_range[0] + u[:, 3:4] * (k_range[1] - k_range[0])
    if targets is not None and len(targets) and frac > 0:
        tg = torch.tensor([[p, k] for p, k in targets], device=DEV)
        pick = tg[torch.randint(len(targets), (n,), device=DEV)]
        sel = torch.rand(n, 1, device=DEV) < frac
        pb = torch.where(sel, pick[:, 0:1], pb)
        kap = torch.where(sel, pick[:, 1:2], kap)
    return X_LO + u[:, 0:1] * L, X_LO + u[:, 1:2] * L, t, pb, kap


def sample_mass(n, pb_range, k_range):
    return (pb_range[0] + torch.rand(n, 1, device=DEV) * (pb_range[1] - pb_range[0]),
            k_range[0] + torch.rand(n, 1, device=DEV) * (k_range[1] - k_range[0]),
            torch.rand(n, 1, device=DEV) * TAU_MAX, torch.rand(1, device=DEV))


def mass_loss(model, p, k, t, s):
    n, G = p.shape[0], MASS_GRID
    g1 = X_LO + (torch.arange(G, device=DEV) + s) / G * L
    gx, gy = torch.meshgrid(g1, g1, indexing="ij")
    ex = lambda v: v.expand(n, G * G).reshape(-1, 1)
    gx = gx.reshape(1, -1).expand(n, -1).reshape(-1, 1)
    gy = gy.reshape(1, -1).expand(n, -1).reshape(-1, 1)
    phi, _ = model(gx, gy, ex(t), ex(p), ex(k))
    return torch.mean((phi.reshape(n, G * G).mean(1) - (p[:, 0] + model.delta)) ** 2)


def pde_residuals(model, x, y, t, p, k):
    x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True); t = t.clone().requires_grad_(True)
    phi, mu = model(x, y, t, p, k)
    pt = g(phi, t)
    lp = g(g(phi, x), x) + g(g(phi, y), y)
    lm = g(g(mu, x), x) + g(g(mu, y), y)
    return pt - M * lm, mu - (fprime_t(phi) - k * lp), pt


def causal_mean(res2, t, eps, ts):
    idx = ts.bins(t)
    cnt = torch.bincount(idx, minlength=N_T_BINS)
    per = torch.zeros(N_T_BINS, device=DEV).index_add(0, idx, res2.view(-1)) / cnt.clamp(min=1)
    prior = torch.cat([per.new_zeros(1), torch.cumsum(per, 0)[:-1]])
    w = torch.exp(-eps * prior).clamp(min=W_FLOOR).detach()
    occ = (cnt > 0).to(per.dtype)
    return (w * per * occ).sum() / occ.sum().clamp(min=1), w


def pde_term(model, pde_pts, eps, ts, backward):
    """W_PDE * causal mean of the scaled residuals, accumulated over chunks of CHUNK points."""
    N, pde_sum, w = pde_pts[0].shape[0], 0.0, None
    for i in range(0, N, CHUNK):
        x, y, t, p, k = [a[i:i + CHUNK] for a in pde_pts]
        r1, r2, _ = pde_residuals(model, x, y, t, p, k)
        pm, w = causal_mean((r1 / SCALE_EVOL) ** 2 + (r2 / SCALE_CONST) ** 2, t, eps, ts)
        lp = W_PDE * pm * (x.shape[0] / N)
        if backward:
            lp.backward()
        pde_sum += lp.item()
    return pde_sum, w


def loss_and_backward(model, banks, pde_pts, mass_pts, eps, ts):
    """banks: list of (name, SnapBank, weight). Data loss per bank = weight * (phi misfit + 0.1 * mu misfit)."""
    c, total = {}, 0.0
    for name, bank, wgt in banks:
        x, y, t, pb, kap, phi_t, mu_t = bank.batch()
        N, l_d_sum = x.shape[0], 0.0
        for i in range(0, N, DATA_CHUNK):                       # mean over all N points, built chunk by chunk
            sl = slice(i, i + DATA_CHUNK)
            phi, mu = model(x[sl], y[sl], t[sl], pb[sl], kap[sl])
            l_d = torch.sum((phi - phi_t[sl]) ** 2) / (N * bank.var_phi)
            l_m = torch.sum((mu - mu_t[sl]) ** 2) / (N * bank.var_mu)
            ld = wgt * (l_d + (W_MU / W_DATA) * l_m)
            ld.backward()
            total += ld.item(); l_d_sum += l_d.item()
        c[name] = l_d_sum
    lm_ = mass_loss(model, *mass_pts)
    (W_MASS * lm_).backward()
    total += W_MASS * lm_.item(); c["mass"] = lm_.item()
    pde_sum, w = pde_term(model, pde_pts, eps, ts, backward=True)
    total += pde_sum
    c["pde"], c["w_mid"], c["w_end"] = pde_sum, w[N_T_BINS // 2].item(), w[-1].item()
    return total, c


@torch.no_grad()
def predict_frame(model, pb, kap, t):
    p, _ = model(GX, GY, torch.full_like(GX, float(t)), torch.full_like(GX, float(pb)), torch.full_like(GX, float(kap)))
    return p.cpu().numpy().reshape(N_GRID, N_GRID)


def predict_series(model, pb, kap):
    return np.array([predict_frame(model, pb, kap, t) for t in TIMES])


def diagnostics(model, tag, ts, window, pb_range, k_range, phit_rms):
    x, y, t, p, k = sample_pde(2000 if SMOKE else 5000, ts, window, pb_range, k_range)
    r1, r2, pt = pde_residuals(model, x, y, t, p, k)
    rms = lambda v: v.detach().pow(2).mean().sqrt().item()
    print(f"   [diag {tag}] rms(phi_t)={rms(pt):.2e} (data ~{phit_rms:.2e})  rms(r1)={rms(r1):.2e} "
          f"rel_r1={rms(r1) / (rms(pt) + 1e-14):.2f}  rms(r2)={rms(r2):.2e}", flush=True)


def validate(model, ck, tag, pairs):
    """Only ever called with VALIDATION pairs (locked pairs are never shown during training).
    Returns the average over the pairs of the mean prediction error (t = 1..40 without given frames)."""
    scores = []
    for pb, kap in pairs:
        ref = get_ref(pb, kap)
        known = known_times(ck, pb, kap)
        pr = predict_series(model, pb, kap)
        e = np.array([rel_l2(pr[t], ref[t]) * 100 for t in TIMES])
        pt = [int(t) for t in TIMES if t >= 1 and t not in known]
        u = rel_l2(np.full_like(ref[40], pb), ref[40]) * 100
        cells = "/".join(f"{e[t]:.1f}" + ("*" if t in known else "") for t in (0, 10, 20, 30, 40))
        print(f"   [{which_set(pb, kap)} {tag}] phi_bar={pb:g} kappa={kap:g}: mean {e[pt].mean():.2f}% | L2% t0/10/20/30/40 = "
              f"{cells} (uniform@40={u:.1f}) | mean@20={pr[20].mean():.4f} | R40 {domain_size(pr[40]):.2f} vs "
              f"{domain_size(ref[40]):.2f}", flush=True)
        scores.append(e[pt].mean())
    return float(np.mean(scores)) if scores else None


def fit_monitor(model, tag, fit_sets):
    """Training fit on ALL grid points at the data times, for the hardest and the easiest training kappa."""
    parts = []
    for d in fit_sets:
        e = np.mean([rel_l2(predict_frame(model, d["phi_bar"], d["kappa"], t), d["frames"][t]) for t in DATA_TIMES])
        parts.append(f"(phi_bar={d['phi_bar']:g}, kappa={d['kappa']:g}) {e * 100:.2f}%")
    print(f"   [fit {tag}] training pairs, all grid points at the data times: " + " | ".join(parts), flush=True)


def fit_memory(model, banks, ts, pb_range, k_range):
    """One trial evaluation of the loss. On a GPU out-of-memory error the chunk sizes are halved and it is tried
    again, so a wider network does not kill the job after hours. The loss value does not depend on the chunks
    (the causal PDE mean is taken per chunk, which changes it only in the noise)."""
    global CHUNK, DATA_CHUNK
    for _ in range(4):
        try:
            model.zero_grad(set_to_none=True)
            loss_and_backward(model, banks, sample_pde(N_PDE, ts, ts.dmax, pb_range, k_range),
                              sample_mass(N_MASS, pb_range, k_range), 0.0, ts)
            model.zero_grad(set_to_none=True)
            return
        except RuntimeError as err:
            if "out of memory" not in str(err).lower():
                raise
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            CHUNK, DATA_CHUNK = max(1000, CHUNK // 2), max(2000, DATA_CHUNK // 2)
            print(f"  !! GPU out of memory -> chunk sizes halved: PDE chunk {CHUNK}, data chunk {DATA_CHUNK}", flush=True)
    raise SystemExit("GPU memory is too small for this network even with 1/16 of the chunk size: use a smaller --width")


def find_resume(tag, cfg):
    """Newest checkpoint of this run: L-BFGS rounds > end of Adam > latest Adam epoch. Returns (path, adam_epoch)."""
    import glob
    import re
    for name in (f"ckpt_{tag}_lbfgs_latest.pt", f"ckpt_{tag}_adam_final.pt"):
        if os.path.exists(name):
            return name, cfg["adam"]
    eps = []
    for f in glob.glob(f"ckpt_{tag}_adam_ep*.pt"):
        m = re.search(r"_adam_ep(\d+)\.pt$", f)
        if m:
            eps.append((int(m.group(1)), f))
    return (max(eps)[1], max(eps)[0]) if eps else (None, 0)


class Best:
    """Keeps the weights with the lowest VALIDATION error among: end of Adam, end of every L-BFGS round.
    (L-BFGS lowers the loss on its own points; whether that also helps unseen pairs is checked here, on the
    validation pairs only.) Written to ckpt_<tag>_best.pt so that a resumed job still knows it."""

    def __init__(self, tag, meta, resume):
        self.path, self.meta = f"ckpt_{tag}_best.pt", meta
        self.score, self.where, self.state = float("inf"), "", None
        if resume and os.path.exists(self.path):
            ck = torch.load(self.path, map_location="cpu")
            self.score, self.where, self.state = float(ck["selected_score"]), ck["selected"], ck["state"]
            print(f"Best weights so far (from {self.path}): {self.where}, validation mean {self.score:.2f}%")

    def update(self, model, score, where):
        if score is not None and score < self.score:
            self.score, self.where = score, where
            self.state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_ckpt(model, self.path, selected=where, selected_score=score, **self.meta)


def train(model, cfg, banks, pb_range, k_range, targets, monitor, phit_rms, tag, mode, meta, fit_sets,
          start_ep=0, start_round=0):
    ts = TimeSampler(mode)
    frac = TARGET_PDE_FRAC if targets else 0.0
    ck = dict(meta, mode=mode)
    best = Best(tag, meta, resume=start_round > 0)
    # L-BFGS evaluates the same points again and again, so every frame needs enough of them (see header, VERSION 2)
    lbfgs_banks = [(n, b.with_points(N_DATA_LBFGS) if n == "data" else b, w) for n, b, w in banks]
    fit_memory(model, lbfgs_banks if start_ep >= cfg["adam"] else banks, ts, pb_range, k_range)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lr_at = lambda ep: LR_MIN + 0.5 * (cfg["lr"] - LR_MIN) * (1 + np.cos(np.pi * min(1.0, ep / cfg["adam"])))
    win_at = lambda ep: EARLY_WINDOW + (ts.dmax - EARLY_WINDOW) * min(1.0, ep / max(1, cfg["curriculum"]))

    def eps_at(ep):
        if ep <= cfg["curriculum"]:
            return EPS0
        return EPS0 * (EPS1 / EPS0) ** ((ep - cfg["curriculum"]) / max(1, cfg["adam"] - cfg["curriculum"]))

    hist, t0 = {"adam": [], "lbfgs": [], "rounds": []}, time.time()
    for ep in range(start_ep, cfg["adam"]):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(ep)
        win, eps = win_at(ep), eps_at(ep)
        opt.zero_grad()
        total, c = loss_and_backward(model, banks, sample_pde(N_PDE, ts, win, pb_range, k_range, targets, frac),
                                     sample_mass(N_MASS, pb_range, k_range), eps, ts)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        if ep % LOG_EVERY == 0:
            hist["adam"].append(total)
            dpart = " ".join(f"{n} {c[n]:.2e}" for n, _, _ in banks)
            print(f"[{tag} adam {ep:6d}] {total:.3e} | {dpart} mass {c['mass']:.1e} pde {c['pde']:.2e} | eps {eps:.1e} "
                  f"w_mid {c['w_mid']:.2f} w_end {c['w_end']:.2f} | window {win:.1f} | lr {lr_at(ep):.1e} | "
                  f"{time.time() - t0:.0f}s", flush=True)
        if ep == start_ep + 500 and not SMOKE:
            sec = (time.time() - t0) / 500
            print(f"   [time {tag}] {sec:.2f} s per Adam epoch -> about {(cfg['adam'] - ep) * sec / 3600:.1f} h of Adam "
                  f"still to go (L-BFGS afterwards: {cfg['lbfgs']} iterations, each several times an Adam epoch)", flush=True)
        if ep > start_ep and ep % DIAG_EVERY == 0:
            diagnostics(model, f"{tag} {ep}", ts, win, pb_range, k_range, phit_rms)
            fit_monitor(model, f"{tag} {ep}", fit_sets)
            validate(model, ck, f"{tag} {ep}", monitor)
        if ep > start_ep and ep % CKPT_EVERY == 0:
            save_ckpt(model, f"ckpt_{tag}_adam_ep{ep}.pt", epoch=ep, **meta)

    if start_ep < cfg["adam"]:
        save_ckpt(model, f"ckpt_{tag}_adam_final.pt", epoch=cfg["adam"], **meta)   # restart point before L-BFGS
        print(f"Saved ckpt_{tag}_adam_final.pt (Adam finished; starting L-BFGS)", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- L-BFGS in rounds. Every round gets NEW collocation points; a held-out set is only evaluated.
    rounds = max(1, int(cfg["lbfgs_rounds"]))
    per = max(1, cfg["lbfgs"] // rounds)
    hold = sample_pde(N_HOLD, ts, ts.dmax, pb_range, k_range, targets, frac)
    h0, _ = pde_term(model, hold, 0.0, ts, backward=False)
    here = f"L-BFGS round {start_round}" if start_round else "end of Adam"
    fit_monitor(model, f"{tag} {here}", fit_sets)
    best.update(model, validate(model, ck, f"{tag} {here}", monitor), here)
    nd = lbfgs_banks[0][1]
    print(f"[{tag} lbfgs] {rounds} rounds x {per} iterations | per round: {N_PDE_LBFGS} new collocation points and "
          f"{nd.n} grid points of each of the {nd.nf} training frames | held-out pde at {here} {h0:.3e}", flush=True)
    if torch.cuda.is_available():
        fit_memory(model, lbfgs_banks, ts, pb_range, k_range)
    it = [start_round * per]
    for r in range(start_round, rounds):
        pde_pts = sample_pde(N_PDE_LBFGS, ts, ts.dmax, pb_range, k_range, targets, frac)
        mass_pts = sample_mass(N_MASS, pb_range, k_range)
        opt2 = torch.optim.LBFGS(model.parameters(), max_iter=per, history_size=100, max_eval=int(per * 1.25),
                                 tolerance_grad=1e-11, tolerance_change=1e-13, line_search_fn="strong_wolfe")
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        last = {}

        def closure():
            torch.set_rng_state(cpu_state)             # same data subset every evaluation -> deterministic loss
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            opt2.zero_grad()
            total, c = loss_and_backward(model, lbfgs_banks, pde_pts, mass_pts, 0.0, ts)
            last.update(c)
            if it[0] % LOG_EVERY == 0:
                hist["lbfgs"].append(total)
                dpart = " ".join(f"{n} {c[n]:.2e}" for n, _, _ in banks)
                print(f"[{tag} lbfgs {it[0]:6d} r{r + 1:02d}] {total:.3e} | {dpart} pde {c['pde']:.2e} "
                      f"mass {c['mass']:.1e} | {time.time() - t0:.0f}s", flush=True)
            it[0] += 1
            return torch.tensor(total)

        opt2.step(closure)
        h, _ = pde_term(model, hold, 0.0, ts, backward=False)
        hist["rounds"].append((it[0], last.get("pde", float("nan")), h))
        print(f"[{tag} lbfgs round {r + 1}/{rounds} done] pde on this round's points {last.get('pde', float('nan')):.3e} | "
              f"HELD-OUT pde {h:.3e} (at {here}: {h0:.3e})   <- the held-out number is the honest one", flush=True)
        fit_monitor(model, f"{tag} lbfgs round {r + 1}", fit_sets)
        best.update(model, validate(model, ck, f"{tag} lbfgs round {r + 1}", monitor), f"L-BFGS round {r + 1}")
        save_ckpt(model, f"ckpt_{tag}_lbfgs_latest.pt", lbfgs_rounds_done=r + 1, **meta)
    diagnostics(model, f"{tag} final", ts, ts.dmax, pb_range, k_range, phit_rms)
    return hist, best


# ===================================================================== EVALUATION + REPORTING
CMAP = mcolors.LinearSegmentedColormap.from_list("paper", [
    (0.00, "#0000FF"), (0.25, "#00FFFF"), (0.50, "#00FF00"), (0.75, "#FFFF00"), (1.00, "#FF0000")], N=512)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2dd"


def evaluate(model, ck, pb, kap):
    """Everything about one (phi_bar, kappa) pair. Mean = over t = 1..40 without the frames that were given.
    (t = 0 is left out for every model: it is the given initial state, or noise that no model can know.)"""
    ref = get_ref(pb, kap)
    pred = predict_series(model, pb, kap)
    known = known_times(ck, pb, kap)
    pt = [int(t) for t in TIMES if t >= 1 and t not in known]
    rel = np.array([rel_l2(pred[t], ref[t]) * 100 for t in TIMES])
    mae = np.array([np.abs(pred[t] - ref[t]).mean() for t in TIMES])
    uni = np.array([rel_l2(np.full_like(ref[t], pb), ref[t]) * 100 for t in TIMES])
    base = {}
    for t in ck.get("data_times", DATA_TIMES):
        b = interp_baseline(ck, pb, kap, int(t))
        if b is not None and int(t) not in known:
            base[int(t)] = rel_l2(b, ref[int(t)]) * 100
    return dict(pb=pb, kap=kap, set=which_set(pb, kap), known=known, pred_t=pt, pred=pred, ref=ref, rel=rel, mae=mae,
                uni=uni, mean=float(rel[pt].mean()) if pt else float("nan"),
                mean_v4=float(np.mean([rel[t] for t in TIMES if t not in known])) if len(known) < len(TIMES) else float("nan"),
                mae_mean=float(mae[pt].mean()) if pt else float("nan"),
                R40p=domain_size(pred[-1]), R40r=domain_size(ref[-1]), base=base,
                base_mean=float(np.mean(list(base.values()))) if base else float("nan"),
                has_snap=any(t > 0 for t in known), note=given_note(ck, pb, kap))


def _cell(e, t, w=6):
    return f"{e['rel'][t]:{w}.2f}" + ("*" if t in e["known"] else " ")


def print_table(rows, title):
    print(f"\n===== {title}: relative L2 (%) =====")
    print("phi_bar kappa  set     given t   mean     MAE      t=10    t=20    t=30    t=40    R40 pred/ref")
    for e in rows:
        kn = ",".join(map(str, e["known"])) if len(e["known"]) <= 2 else "data"
        print(f"{e['pb']:<7g} {e['kap']:<5g}  {e['set']:<6s}  {kn or '-':<7s}  {e['mean']:6.2f}  {e['mae_mean']:7.4f}  "
              + " ".join(_cell(e, t) for t in (10, 20, 30, 40)) + f"   {e['R40p']:.2f}/{e['R40r']:.2f}")
        if e["base"]:
            cells = " ".join((f"{e['base'][t]:6.2f} " if t in e["base"] else "     - ") for t in (10, 20, 30, 40))
            print(f"{'':14s} {'interpolation baseline':<17s} {e['base_mean']:6.2f}  {'':7s}  {cells}")
    print("* = frame was GIVEN to the model (not a prediction, left out of the mean). mean / MAE = over t = 1..40 "
          "without given frames.")
    print("interpolation baseline = bilinear interpolation in (phi_bar, kappa) between the nearest training "
          "trajectories\n   (no physics); its mean is over the data times 5, 10, ..., 40.")
    for name in ("val", "unseen", "test"):
        grp = [e for e in rows if e["set"] == name]
        if len(grp) > 1:
            b40 = [e["base"][40] for e in grp if 40 in e["base"]]
            m40 = [e["rel"][40] for e in grp if 40 not in e["known"]]
            print(f"AVERAGE {name:<6s} ({len(grp)} pairs): mean {np.mean([e['mean'] for e in grp]):.2f}% | "
                  f"MAE {np.mean([e['mae_mean'] for e in grp]):.4f}"
                  + (f" | t=40 {np.mean(m40):.2f}%" if m40 else "")
                  + (f" (interpolation baseline at t=40: {np.mean(b40):.2f}%)" if b40 else ""))


def _style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def append_summary(row):
    path = "results_summary_kappa.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def final_report(model, ck, pb, kap, prefix, seed=0, stage="predict", times=(0, 10, 20, 30, 40)):
    """Figures and files for one pair. Returns the evaluate() dictionary."""
    plt.rcParams["font.family"] = "serif"
    e = evaluate(model, ck, pb, kap)
    mode, known, pred, ref, rel, mae = ck["mode"], e["known"], e["pred"], e["ref"], e["rel"], e["mae"]
    print(f"\n===== phi_bar={pb:g}, kappa={kap:g} ({e['set']}), {mode} model ({e['note']}): relative L2 (%) =====")
    print("t       model   uniform     MAE")
    for t in (0, 5, 10, 15, 20, 25, 30, 35, 40):
        print(f"{t:<4d}{'*' if t in known else ' '} {rel[t]:7.2f}   {e['uni'][t]:7.2f}   {mae[t]:.4f}")
    print(f"(* = given frame, not a prediction)  mean over predicted times (t >= 1): relL2 {e['mean']:.2f}% | "
          f"MAE {e['mae_mean']:.4f} | R(40) {e['R40p']:.3f} vs {e['R40r']:.3f}")
    if mode != "forward":
        print(f"   with t = 0 counted too, as parametric_pinn_v4.py printed its mean: {e['mean_v4']:.2f}%   "
              f"(use this one to compare with the kappa = 1.3 models)")
    append_summary({"mode": mode, "stage": stage, "seed": seed, "phi_bar": pb, "kappa": kap, "set": e["set"],
                    "given_t": "+".join(map(str, known)) if len(known) <= 2 else "data",
                    "mean_pred_L2_pct": round(e["mean"], 4), "mean_MAE": round(e["mae_mean"], 6),
                    "L2_t40_pct": round(float(rel[-1]), 4), "R40_pred": round(e["R40p"], 4),
                    "R40_ref": round(e["R40r"], 4), "time": time.strftime("%Y-%m-%d %H:%M")})

    fig, ax = plt.subplots(figsize=(7, 4.3), dpi=200)
    ax.plot(TIMES, rel, "-o", ms=3, lw=2, color="#2a78d6", label="PINN")
    if e["base"]:
        bt = sorted(e["base"])
        ax.plot(bt, [e["base"][t] for t in bt], "--s", ms=4, lw=1.5, color=INK2,
                label=r"bilinear interpolation in ($\bar\phi$, $\kappa$), no physics")
    for i, t in enumerate(known if len(known) <= 2 else []):
        ax.axvline(t, color=INK2, ls=":", lw=1.2, label="given frame" if i == 0 else None)
    ax.set_xlabel("Time (t)", weight="bold"); ax.set_ylabel(r"Relative $L_2$ error (%)", weight="bold")
    ax.set_title(rf"{mode} model, $\bar\phi$ = {pb:g}, $\kappa$ = {kap:g} ({e['note']})", weight="bold", fontsize=10)
    _style(ax); ax.legend(frameon=False, fontsize=9)
    fig.savefig(f"{prefix}_error_curve.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    times = [t for t in times if 0 <= t <= int(TAU_MAX)]
    err = {t: np.abs(pred[t] - ref[t]) for t in times}
    vmax = max(max(v.max() for v in err.values()), 1e-6)
    nc = len(times)
    fig, axs = plt.subplots(3, nc, figsize=(3.4 * nc + 1.2, 10.6), dpi=200, squeeze=False)
    for j, t in enumerate(times):
        im0 = axs[0, j].imshow(ref[t], cmap=CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
        axs[0, j].set_title(f"Reference t={t}", weight="bold", fontsize=11)
        axs[1, j].imshow(pred[t], cmap=CMAP, vmin=0, vmax=1, origin="lower", interpolation="bicubic")
        axs[1, j].set_title(f"Prediction t={t}\nrel. L2 = {rel[t]:.2f}%", weight="bold", fontsize=11)
        im2 = axs[2, j].imshow(err[t], cmap="gray_r", vmin=0, vmax=vmax, origin="lower", interpolation="nearest")
        axs[2, j].set_title(f"|error| t={t}\nMAE = {mae[t]:.4f}", weight="bold", fontsize=11)
        for i in range(3):
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            for sp in axs[i, j].spines.values():
                sp.set_linewidth(4 if t in known else 0.8); sp.set_color("black")
    for i, lab in enumerate(("Reference", "Prediction", "Absolute error")):
        axs[i, 0].set_ylabel(lab, weight="bold", fontsize=12)
    cb1 = fig.colorbar(im0, ax=axs[:2, :], fraction=0.02, pad=0.02); cb1.set_label(r"$\phi$", weight="bold")
    cb2 = fig.colorbar(im2, ax=axs[2, :], fraction=0.02, pad=0.02)
    cb2.set_label(r"$|\phi_{pred}-\phi_{ref}|$", weight="bold")
    fig.suptitle(rf"{mode} model, $\bar\phi$ = {pb:g}, $\kappa$ = {kap:g} ({e['note']}; thick border = given frame) | "
                 rf"mean rel. L2 {e['mean']:.2f}%, mean MAE {e['mae_mean']:.4f}", weight="bold", fontsize=12)
    fig.savefig(f"{prefix}_fields.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    np.savez_compressed(f"{prefix}_results.npz", t=TIMES, phi_bar=pb, kappa=kap, anchor_t=int(ANCHOR_T[mode]),
                        known_t=np.array(known, dtype=int), pred_model=pred.astype(np.float32),
                        ref=ref.astype(np.float32), err_model=rel, mae_model=mae)
    with open(f"{prefix}_metrics.json", "w") as f:
        json.dump({"phi_bar": pb, "kappa": kap, "set": e["set"], "mode": mode, "seed": seed, "stage": stage,
                   "given_t": known, "mean_pred_L2": e["mean"], "mean_pred_L2_with_t0": e["mean_v4"],
                   "mean_pred_MAE": e["mae_mean"],
                   "L2_t40": float(rel[-1]), "R40_pred": e["R40p"], "R40_ref": e["R40r"],
                   "interp_baseline": e["base"]}, f, indent=2)
    print(f"Saved {prefix}_fields.png, {prefix}_error_curve.png, {prefix}_results.npz, {prefix}_metrics.json")
    return e


def write_summary_csv(path, groups):
    """groups: list of (label, ckpt_name, mode, rows)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "ckpt", "mode", "phi_bar", "kappa", "set", "given_t", "mean_relL2_pct", "mean_MAE",
                    "relL2_t10", "relL2_t20", "relL2_t30", "relL2_t40", "MAE_t40", "R40_pred", "R40_ref",
                    "interp_mean", "interp_t10", "interp_t20", "interp_t30", "interp_t40"])
        for label, name, mode, rows in groups:
            for e in rows:
                b = lambda t: f"{e['base'][t]:.4f}" if t in e["base"] else ""
                w.writerow([label, name, mode, e["pb"], e["kap"], e["set"],
                            "+".join(map(str, e["known"])) if len(e["known"]) <= 2 else "data", f"{e['mean']:.4f}",
                            f"{e['mae_mean']:.6f}"] + [f"{e['rel'][t]:.4f}" for t in (10, 20, 30, 40)]
                           + [f"{e['mae'][40]:.6f}", f"{e['R40p']:.4f}", f"{e['R40r']:.4f}",
                              f"{e['base_mean']:.4f}" if e["base"] else "", b(10), b(20), b(30), b(40)])


def plot_map(groups, path):
    """Mean prediction error on the (phi_bar, kappa) plane. One panel per checkpoint.
    Small grey dots: training grid. Circle: pair without any snapshot. Square: pair whose snapshot was given."""
    plt.rcParams["font.family"] = "serif"
    vals = [e["mean"] for _, _, _, rows in groups for e in rows if np.isfinite(e["mean"])]
    vmax = max(vals) if vals else 1.0
    cmap = mcolors.LinearSegmentedColormap.from_list("seq", ["#dbe9fa", "#2a78d6", "#0b2f5e"])
    n = len(groups)
    fig, axs = plt.subplots(1, n, figsize=(6.2 * n + 0.8, 5.0), dpi=200, squeeze=False)
    sc = None
    pbs_all = [e["pb"] for _, _, _, rows in groups for e in rows] or [0.2, 0.9]
    for ax, (label, _, mode, rows) in zip(axs[0], groups):
        ax.plot([p for p, _ in TRAIN_PAIRS], [k for _, k in TRAIN_PAIRS], ".", color="#b9b8b2", ms=5, zorder=1)
        side = {}                                    # neighbours on one kappa row: value labels alternate above / below
        for e in sorted(rows, key=lambda e: (e["kap"], e["pb"])):
            if not np.isfinite(e["mean"]):
                continue
            up = side[_r(e["kap"])] = not side.get(_r(e["kap"]), False)
            sc = ax.scatter([e["pb"]], [e["kap"]], c=[e["mean"]], cmap=cmap, vmin=0, vmax=vmax, s=130,
                            marker="s" if e["has_snap"] and e["set"] != "train" else "o", edgecolors=INK, linewidths=1.0,
                            zorder=3)
            ax.annotate(f"{e['mean']:.1f}", (e["pb"], e["kap"]), xytext=(0, 10 if up else -10),
                        textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=8, color=INK,
                        zorder=4)
        ax.set_xlabel(r"$\bar\phi$", fontsize=12, color=INK)
        ax.set_title(f"{label} ({mode})", weight="bold", fontsize=11, color=INK)
        ax.set_xlim(min(pbs_all) - 0.06, max(pbs_all) + 0.06); ax.set_ylim(K_LO - 0.1, K_HI + 0.1); _style(ax)
    axs[0, 0].set_ylabel(r"$\kappa$", fontsize=12, color=INK)
    if sc is not None:
        cb = fig.colorbar(sc, ax=axs[0].tolist(), fraction=0.03, pad=0.02)
        cb.set_label("mean relative $L_2$ error over predicted times (%)", color=INK)
    fig.suptitle(r"Prediction error on the ($\bar\phi$, $\kappa$) plane.  Grey dots: training grid.  "
                 "Circle: no snapshot of this pair.  Square: its anchor snapshot was given.", fontsize=10, color=INK)
    fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close(fig)


def time_interp_report(model, train):
    """Training grid: error at the times between the training snapshots (not trained on). One row per kappa."""
    other = [t for t in range(1, int(TAU_MAX)) if t not in DATA_TIMES]
    print("\n===== training grid: fit at data times / at in-between times, relative L2 % (NOT a test) =====")
    print("kappa   " + "".join(f"{pb:>12g}" for pb in TRAIN_PHIBARS) + "   <- phi_bar")
    worst = 0.0
    for kap in TRAIN_KAPPAS:
        cells = []
        for d in [d for d in train if _r(d["kappa"]) == _r(kap)]:
            pr = predict_series(model, d["phi_bar"], kap)
            e_d = np.mean([rel_l2(pr[t], d["frames"][t]) for t in DATA_TIMES]) * 100
            e_o = np.mean([rel_l2(pr[t], d["frames"][t]) for t in other]) * 100
            worst = max(worst, e_d)
            cells.append(f"{e_d:5.2f}/{e_o:<5.2f}")
        print(f"{kap:<6g}  " + " ".join(f"{c:>11s}" for c in cells))
    print(f"largest fit error at data times: {worst:.2f}%"
          + ("   (above ~1%: the network is still too small or trained too short for these trajectories)"
             if worst > 1.0 else ""))


def snapshot_fit_report(model, mode, targets):
    """How well the given snapshots are reproduced (training data, not a result). Validation targets only."""
    ta = int(ANCHOR_T[mode])
    print(f"\n===== target snapshots at t={ta}: fit of the GIVEN frame (training data, NOT a result) =====")
    for pb, kap in targets:
        if is_locked(pb, kap):
            print(f"phi_bar={pb:g} kappa={kap:g}: locked target, not shown")
            continue
        print(f"phi_bar={pb:g} kappa={kap:g}: {rel_l2(predict_frame(model, pb, kap, ta), get_ref(pb, kap)[ta]) * 100:.2f}%")


def plot_loss(hist, cfg, prefix):
    plt.rcParams["font.family"] = "serif"
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.plot(np.arange(len(hist["adam"])) * LOG_EVERY, hist["adam"], "-", color="#2a78d6", lw=1.5, label="Adam: total loss")
    ax.plot(np.arange(len(hist["lbfgs"])) * LOG_EVERY + cfg["adam"], hist["lbfgs"], "-", color="#eb6834", lw=1.5,
            label="L-BFGS: total loss")
    if hist["rounds"]:
        rr = np.array(hist["rounds"])
        ax.plot(rr[:, 0] + cfg["adam"], rr[:, 2], "o", color="#1baf7a", ms=6, mec="white", mew=1,
                label="held-out PDE term (end of each round)")
    ax.set_yscale("log"); ax.set_xlabel("Adam epochs / L-BFGS evaluations"); ax.set_ylabel("Loss")
    _style(ax); ax.legend(frameon=False)
    fig.savefig(f"{prefix}_loss.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    np.savez(f"{prefix}_loss_history.npz", adam=np.array(hist["adam"]), lbfgs=np.array(hist["lbfgs"]),
             rounds=np.array(hist["rounds"], dtype=float).reshape(-1, 3), log_every=LOG_EVERY, adam_epochs=cfg["adam"])


# ===================================================================== STAGES
def stage_data(a):
    """Create every reference file the other stages need (CPU, about 1.5 s per file)."""
    pairs = TRAIN_PAIRS + VAL_TARGETS + TEST_TARGETS + UNSEEN_PAIRS
    made = 0
    for pb, kap in pairs:
        if load_ref(pb, kap) is None:
            make_reference(pb, kap)
            made += 1
    print(f"Reference files: {len(pairs)} pairs checked, {made} simulated now, {len(pairs) - made} already present.")
    print("(Simulating the test references shows nothing about the model: no error is computed here.)")


def stage_predict(a):
    if not a.ckpt or a.phibar is None or a.kappa is None:
        raise SystemExit("predict needs --ckpt, --phibar and --kappa")
    if is_locked(a.phibar, a.kappa) and not a.final:
        raise SystemExit(lock_message(a.phibar, a.kappa))
    model, ck = load_model(a.ckpt[0])
    model.eval()
    if not (ck["k_lo"] - 1e-9 <= a.kappa <= ck["k_hi"] + 1e-9):
        print(f"  !! kappa={a.kappa:g} is OUTSIDE the trained range [{ck['k_lo']:g}, {ck['k_hi']:g}]: this is "
              f"extrapolation, expect a poor prediction.")
    print(f"device: {DEV} | predict | {a.ckpt[0]} ({ck['mode']} model) | phi_bar={a.phibar:g} kappa={a.kappa:g} "
          f"({which_set(a.phibar, a.kappa)}) | {given_note(ck, a.phibar, a.kappa)}")
    final_report(model, ck, a.phibar, a.kappa,
                 f"predict_{ck['mode']}_kappa_{a.phibar:g}_k{a.kappa:g}_s{ck.get('seed', a.seed)}",
                 ck.get("seed", a.seed), "predict")


def stage_sweep(a):
    if not a.ckpt:
        raise SystemExit("sweep needs --ckpt (one or more checkpoints)")
    labels = a.labels or [os.path.splitext(os.path.basename(c))[0] for c in a.ckpt]
    if len(labels) != len(a.ckpt):
        raise SystemExit("--labels needs one label per checkpoint")
    pairs = parse_pairs(a.pairs) if a.pairs else (VAL_TARGETS + UNSEEN_PAIRS + (TEST_TARGETS if a.final else []))
    locked = [p for p in pairs if is_locked(*p)]
    if locked and not a.final:
        raise SystemExit(lock_message(*locked[0]))
    if a.final:
        print("!! --final: the LOCKED test pairs are evaluated now. Do this once, after all settings are frozen, "
              "and report these numbers as they are.")
    groups = []
    for path, label in zip(a.ckpt, labels):
        model, ck = load_model(path)
        model.eval()
        rows = [evaluate(model, ck, pb, kap) for pb, kap in sorted(pairs, key=lambda p: (p[1], p[0]))]
        print_table(rows, f"{label}  ({path}, {ck['mode']} model)")
        groups.append((label, path, ck["mode"], rows))
    out = a.out or ("sweep_kappa_final" if a.final else "sweep_kappa")
    write_summary_csv(f"{out}_summary.csv", groups)
    plot_map(groups, f"{out}_map.png")
    print(f"\nSaved {out}_summary.csv, {out}_map.png")


def stage_train(a):
    global TARGET_PDE_FRAC, WIDTH, DEPTH
    TARGET_PDE_FRAC = a.target_pde_frac
    WIDTH, DEPTH = a.width or WIDTH, a.depth or DEPTH
    cfg = dict(TRAIN_CFG)
    for key, val in (("adam", a.adam), ("lbfgs", a.lbfgs), ("lbfgs_rounds", a.lbfgs_rounds)):
        if val is not None:
            cfg[key] = val
    mode = a.mode
    targets = VAL_TARGETS + TEST_TARGETS if a.targets is None else parse_pairs(a.targets)
    if mode == "forward":
        print("Forward mode: t = 0 is built into the network for every (phi_bar, kappa) -> no snapshot loss, no targets.")
        targets = []
    bad = [p for p in targets if which_set(*p) == "train"]
    if bad:
        raise SystemExit(f"targets {bad} are pairs of the training grid; targets must be held-out pairs")
    bad = [p for p in targets if not (K_LO - 1e-9 <= p[1] <= K_HI + 1e-9)]
    if bad:
        raise SystemExit(f"targets {bad}: kappa outside the model range [{K_LO}, {K_HI}]")
    print(f"device: {DEV} | stage=train | mode={mode} (known snapshot t={ANCHOR_T[mode]:.0f}) | seed={a.seed} | "
          f"M={M} | kappa range [{K_LO}, {K_HI}] | network {DEPTH} x {WIDTH} | smoke={SMOKE}")
    train_sets, eta_full = load_training_data()
    physics_check(train_sets, eta_full)
    pbs = sorted({d["phi_bar"] for d in train_sets})
    pb_range = (min(pbs + [p for p, _ in targets]), max(pbs + [p for p, _ in targets]))
    k_range = (K_LO, K_HI)
    delta = float(eta_full.mean())
    eta_field = FourierField.from_grid(eta_full - delta, IC_CUT).to(DEV)
    fd = [(d["frames"][t + 1] - d["frames"][t - 1]) / 2 for d in train_sets for t in DATA_TIMES if t + 1 < len(d["frames"])]
    phit_rms = float(np.sqrt(np.mean(np.square(fd))))
    items = [(d["phi_bar"], d["kappa"], t, d["frames"][t]) for d in train_sets for t in DATA_TIMES]
    train_bank = SnapBank(items, max(32, N_DATA_BATCH // len(items)))
    banks = [("data", train_bank, W_DATA)]
    print(f"Training snapshots: {train_bank.nf} frames ({len(train_sets)} trajectories x {len(DATA_TIMES)} times), "
          f"{train_bank.n} random grid points of each per epoch = {train_bank.nf * train_bank.n} data points | "
          f"true rms(phi_t) ~ {phit_rms:.2e} | noise mean offset delta={delta:.2e}")

    ta = int(ANCHOR_T[mode])
    if targets:
        items = []
        for pb, kap in targets:
            ref = get_ref(pb, kap)
            if not np.allclose(ref[0] - pb, eta_full, atol=1e-8):
                raise SystemExit(f"target ({pb}, {kap}): its frame-0 noise differs from the training files")
            items.append((pb, kap, ta, ref[ta]))          # ONLY the anchor frame of a target is used
        banks.append(("snap", SnapBank(items, NG2, train_bank.var_phi, train_bank.var_mu), a.w_snap))
        print(f"Target snapshots in training: t={ta} of (phi_bar, kappa) "
              + ", ".join(f"({p:g}, {k:g}) [{which_set(p, k)}]" for p, k in targets)
              + f" | w_snap={a.w_snap} | {TARGET_PDE_FRAC:.0%} of PDE points at the target pairs, all times")
    monitor = [p for p in targets if which_set(*p) == "val"] or list(VAL_TARGETS)
    for pb, kap in monitor:
        get_ref(pb, kap)
    print(f"Monitored during training (never a locked pair): {monitor}")

    tag = (f"{mode}_kappa" + (f"_w{WIDTH}" if WIDTH != 256 else "") + (f"_d{DEPTH}" if DEPTH != 8 else "")
           + (f"_{a.name}" if a.name else "") + f"_s{a.seed}")
    print(f"Run name: {tag}   (all files of this run carry this name; the final model is ch_{tag}.pt)")
    meta = dict(stage="kappa", seed=a.seed, train_phibars=pbs, train_kappas=list(TRAIN_KAPPAS), data_times=DATA_TIMES,
                targets=[list(p) for p in targets], anchor_t=ta, w_snap=a.w_snap, target_pde_frac=TARGET_PDE_FRAC,
                cfg=cfg)
    model = CHNet(eta_field, mode, delta, WIDTH, DEPTH).to(DEV)
    print(f"Network: {sum(p.numel() for p in model.parameters()):,} parameters, 79 inputs "
          f"(64 Fourier features + 5 each for t, phi_bar, kappa)")
    start, start_round = 0, 0
    resume, resume_ep = a.resume, a.resume_ep
    if a.auto_resume and not resume:
        resume, resume_ep = find_resume(tag, cfg)
        print(f"--auto-resume: " + (f"continuing from {resume}" if resume else "no checkpoint of this run yet, "
                                                                                 "starting from scratch"))
    if resume:
        rk = torch.load(resume, map_location=DEV)
        if rk.get("mode") != mode:
            raise SystemExit(f"{resume} is a {rk.get('mode')} checkpoint, but --mode is {mode}")
        if (rk.get("width"), rk.get("depth")) != (WIDTH, DEPTH):
            raise SystemExit(f"{resume} is a {rk.get('depth')} x {rk.get('width')} network, this run is {DEPTH} x "
                             f"{WIDTH}: add --width {rk.get('width')} --depth {rk.get('depth')}")
        model.load_state_dict(rk["state"])
        start, start_round = int(rk.get("epoch", resume_ep)), int(rk.get("lbfgs_rounds_done", 0))
        if "lbfgs_rounds_done" in rk or "adam_final" in os.path.basename(resume):
            start = cfg["adam"]
        print(f"Resumed from {resume} at Adam epoch {start}" + (f", L-BFGS round {start_round} done" if start_round else ""))
    k_lo, k_hi = min(TRAIN_KAPPAS), max(TRAIN_KAPPAS)
    mid = min(pbs, key=lambda p: abs(p - 0.5))
    fit_sets = [d for d in train_sets if _r(d["phi_bar"]) == _r(mid) and _r(d["kappa"]) in (_r(k_lo), _r(k_hi))]
    hist, best = train(model, cfg, banks, pb_range, k_range, targets, monitor, phit_rms, tag, mode, meta, fit_sets,
                       start, start_round)

    ck = dict(meta, mode=mode)
    save_ckpt(model, f"ch_{tag}_last.pt", **meta)
    if best.state is not None:
        model.load_state_dict(best.state)
        print(f"\nModel selection on the validation pairs: best = {best.where} (validation mean {best.score:.2f}%) "
              f"-> saved as ch_{tag}.pt   (weights after the last L-BFGS round: ch_{tag}_last.pt)")
    save_ckpt(model, f"ch_{tag}.pt", selected=best.where, selected_score=best.score, **meta)
    model.eval()
    plot_loss(hist, cfg, tag)
    time_interp_report(model, train_sets)
    if targets:
        snapshot_fit_report(model, mode, targets)
    rows = [final_report(model, ck, pb, kap, f"{tag}_val_{pb:g}_k{kap:g}", a.seed, "kappa") for pb, kap in VAL_TARGETS]
    print_table(rows, f"{mode} two-parameter model, validation pairs (ch_{tag}.pt)")
    print(f"\nSaved final model: ch_{tag}.pt")
    print(f"Any pair without retraining : python {SCRIPT} predict --ckpt ch_{tag}.pt --phibar 0.47 --kappa 1.6")
    print(f"Table + map of unseen pairs : python {SCRIPT} sweep --ckpt ch_{tag}.pt")
    print(f"Test (once, after freezing) : python {SCRIPT} sweep --ckpt ch_{tag}.pt --final")


def main():
    ap = argparse.ArgumentParser(description="Two-parameter (phi_bar, kappa) Cahn-Hilliard PINN, snapshots in training")
    ap.add_argument("stage", choices=["data", "train", "predict", "sweep"])
    ap.add_argument("--mode", choices=list(ANCHOR_T), default=TRAIN_MODE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", nargs="*", default=None,
                    help="train: pairs phi_bar,kappa whose anchor snapshot is put into training (default: val + test)")
    ap.add_argument("--w-snap", type=float, default=W_SNAP, help="train: weight of the target-snapshot loss")
    ap.add_argument("--target-pde-frac", type=float, default=TARGET_PDE_FRAC,
                    help="train: share of PDE points placed exactly at the target pairs")
    ap.add_argument("--adam", type=int, default=None, help="train: Adam epochs")
    ap.add_argument("--lbfgs", type=int, default=None, help="train: total L-BFGS iterations")
    ap.add_argument("--lbfgs-rounds", type=int, default=None,
                    help="train: L-BFGS rounds, new collocation points each round (1 = one fixed set, as in v4)")
    ap.add_argument("--width", type=int, default=None, help="train: hidden width (default 384)")
    ap.add_argument("--name", help="train: extra word in the run name, so a trial does not overwrite another run")
    ap.add_argument("--auto-resume", action="store_true",
                    help="train: continue from the newest checkpoint of this run, or start from scratch if there is none")
    ap.add_argument("--depth", type=int, default=None, help="train: hidden layers (default 8)")
    ap.add_argument("--resume", help="train: resume from this checkpoint")
    ap.add_argument("--resume-ep", type=int, default=0, help="train: Adam epoch of the resume checkpoint")
    ap.add_argument("--ckpt", nargs="+", help="predict: one checkpoint | sweep: one or more checkpoints")
    ap.add_argument("--phibar", type=float, help="predict: phi_bar")
    ap.add_argument("--kappa", type=float, help="predict: kappa")
    ap.add_argument("--pairs", nargs="+", help="sweep: pairs phi_bar,kappa (default: validation + unseen pairs)")
    ap.add_argument("--labels", nargs="+", help="sweep: one label per checkpoint")
    ap.add_argument("--out", help="sweep: output name (default sweep_kappa)")
    ap.add_argument("--final", action="store_true", help="allow the LOCKED test pairs / test kappa (once)")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    check_split()
    {"data": stage_data, "train": stage_train, "predict": stage_predict, "sweep": stage_sweep}[a.stage](a)


if __name__ == "__main__":
    main()
