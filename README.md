# One network for many materials: a two-parameter PINN for Cahn–Hilliard phase separation

A physics-informed neural network (PINN) that learns the 2D Cahn–Hilliard dynamics as one function

**φ(x, y, t; φ̄, κ)**

of space, time, mean composition φ̄ and gradient-energy coefficient κ. After one training run it predicts the full
evolution (41 frames on a 64 × 64 periodic grid, t = 0–40) for **any φ̄ in 0.20–0.90 and any κ in 1.0–2.0 in about
one second, without retraining**. Three prediction tasks use the same code:

| Mode | Known frame of the new (φ̄, κ) | Predicted |
| --- | --- | --- |
| Forward | t = 0, built into the network | t = 1–40 |
| Backward | t = 40 | t = 0–39 |
| Bidirectional | t = 20 | t = 0–19 and 21–40 |

![Pipeline](docs/figures/pipeline.png)

Thesis project, IIT Gandhinagar.

---

## Contents

- [The problem](#the-problem)
- [Method in short](#method-in-short)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the thesis results](#reproducing-the-thesis-results)
- [Evaluation protocol](#evaluation-protocol)
- [Limitations](#limitations)
- [Citation](#citation) · [License](#license)

---

## The problem

Cahn–Hilliard equation in mixed form, on a 64 × 64 periodic box, mobility M = 2.0:

```
∂φ/∂t = M ∇²μ,      μ = f'(φ) − κ ∇²φ,      f(φ) = φ²(1 − φ)²
```

φ is the local composition (0 and 1 are the two pure phases), μ the chemical potential and κ sets the energy cost of
an interface. Larger κ gives wider interfaces, larger domains and slower separation:

![Reference simulations for kappa 1 and 2](docs/figures/reference_snapshots.png)

**Why κ = 1.0–2.0:** below 1.0 the reference solver itself needs a smaller time step (κ = 0.8: 2% change at t = 40
between dt = 0.01 and 0.0025) and interfaces become thinner than about 3 grid points; at κ = 2.0 the compositions 0.30
and 0.70 have only just started to separate by t = 40.

---

## Method in short

**Reference data.** Semi-implicit Fourier-spectral solver (dt = 0.01). Every trajectory starts from φ̄ plus the same
uniform noise in [−0.05, 0.05] (seed 1), so trajectories differ only through φ̄ and κ. Missing reference files are
simulated automatically (about 1–2 s each on a CPU).

**Data split on the (φ̄, κ) plane.**

![Data split](docs/figures/data_split.png)

| Set | Pairs | What the model gets |
| --- | --- | --- |
| Training | 10 φ̄ × 5 κ (1.0, 1.2, 1.4, 1.7, 2.0) = 50 trajectories | frames t = 5, 10, …, 40 |
| Validation | (0.45, 1.3), (0.55, 1.3) | one anchor frame (not in forward mode); all design decisions are taken here |
| Test, locked | (0.36, 1.55), (0.64, 1.55), and every pair with κ = 1.55 | one anchor frame; error shown only with `--final`, once |
| Unseen | 10 pairs, e.g. (0.43, 1.1), (0.47, 1.4), (0.58, 1.85) | nothing |

**Network.** 79 input features (sine/cosine of 16 Fourier modes in x and y, which makes the output exactly periodic,
plus 5-term embeddings of t, φ̄ and κ) → 8 hidden layers × 384 neurons, tanh → two outputs → a mode-specific output
wrapper → φ and μ. About 1.07 million parameters, double precision.

![Architecture](docs/figures/architecture.png)

In forward mode the wrapper is φ = φ̄ + δ + η(x, y) + (t/40)·a, where η is the shared initial noise kept for Fourier
modes |n| ≤ 12 (every linearly growing mode for κ ≥ 1). The initial state is therefore exact for every φ̄ and κ. In
backward and bidirectional mode φ = φ̄ + δ + a and the known frame enters through a loss.

![Prediction modes](docs/figures/prediction_modes.png)

**Loss.**

| Term | Enforces | Points per Adam epoch | Weight |
| --- | --- | --- | --- |
| Data | φ and exact μ of the 50 training trajectories | 204 per frame × 400 frames | 100 (μ part × 0.1) |
| Snapshot | anchor frame of the validation and test pairs | all 4,096 grid points | 100 |
| PDE residual | ∂φ/∂t − M∇²μ = 0 and μ − f'(φ) + κ∇²φ = 0 | 20,000 random (x, y, t, φ̄, κ); 30% on the target pairs | 1 |
| Mass | spatial mean of φ = φ̄ | 32 random (φ̄, κ, t) on a 32 × 32 grid | 1000 |

**Training.** Time curriculum (window grows from 5 to the full span over 20,000 epochs) and causal weighting in 20 time
bins measured from the anchor. Adam for 80,000 epochs (cosine learning rate 5e-4 → 1e-6, gradient clipping), then
L-BFGS in 4 rounds × 1,000 iterations with new collocation points each round. A held-out set of 20,000 collocation
points is never trained on and is printed as an honest physics check. The final weights are those with the lowest
**validation** error (end of Adam or after an L-BFGS round). One run takes about 19 h on one V100 GPU and restarts
automatically from the newest checkpoint after a cluster time limit.

Details: [docs/method.md](docs/method.md).

---

## Results

All numbers are for seed 0 and the 8 × 384 network. Relative L2 = ‖φ_pred − φ_ref‖ / ‖φ_ref‖ on the full grid; the
mean is over t = 1–40 and leaves out every frame that was given to the model.

### Bidirectional model (t = 20 frame known)

| Set | Pairs | Mean rel. L2 | Rel. L2 at t = 40 | No-physics interpolation at t = 40 |
| --- | --- | --- | --- | --- |
| Validation | 2 | 3.56% | 12.14% | 16.95% |
| Unseen (no frame of these pairs at all) | 10 | 3.12% | 8.44% | 12.27% |
| Test, locked, evaluated once | 2 | 2.13% | 6.65% | 16.07% |

Every unseen pair is predicted better than bilinear interpolation between the neighbouring training trajectories.

![Error map](docs/figures/sweep_map_bidirectional.png)

Locked test pair φ̄ = 0.64, κ = 1.55 (thick border = the given t = 20 frame):

![Test pair](docs/figures/test_pair_0.64_k1.55_fields.png)

### All three modes

| Model | Frame given for val / test pairs | Validation mean | Unseen mean (10 pairs) | Unseen, t = 40 | Test mean (locked, once) | Test, t = 40 |
| --- | --- | --- | --- | --- | --- | --- |
| Bidirectional | t = 20 | 3.56% | 3.12% | 8.44% | 2.13% | 6.65% |
| Backward | t = 40 | 1.45% | 3.19% | 7.19% | 4.18% | given |
| Forward | none (only the built-in t = 0) | 5.65% | 3.69% | 9.42% | 3.53% | 7.47% |
| No-physics interpolation | — | — | — | 12.27% | — | 16.07% |

- **Unseen pairs are the fair comparison**: no model was given any frame of them. All three modes stay within
  3.1–3.7%, and every unseen pair is predicted better than the interpolation baseline, in mean error and at t = 40.
- **The forward test is the cleanest test**: in forward mode nothing of the test pairs is used in training.
- **The backward test (4.18%) is higher than its validation (1.45%).** Both test pairs are off-critical
  (φ̄ = 0.36, 0.64) at κ = 1.55, and the error peaks at t = 20 (12.3% and 8.0%), while droplets are still forming,
  far from the given t = 40 frame. The validation pairs lie near φ̄ = 0.5. The unseen off-critical pair (0.33, 1.3)
  shows the same mid-time peak (8.6% at t = 20). The number is reported as it came out.
- The modes solve different tasks (final pattern given, middle frame given, only the initial noise), so their
  validation numbers are not a ranking.

<p float="left">
  <img src="docs/figures/sweep_map_forward.png" width="49%"/>
  <img src="docs/figures/sweep_map_backward.png" width="49%"/>
</p>

### Growth law

Domain size R(t) = first zero of the radial autocorrelation S(r, t). On the unseen pair φ̄ = 0.47, κ = 1.6, fitted
on t = 20–40:

| Curve | α | R(40) error |
| --- | --- | --- |
| Reference | 0.226 | — |
| Forward | 0.219 | −0.4% |
| Backward | 0.222 | −0.3% |
| Bidirectional | 0.220 | −0.5% |

|Δα| ≤ 0.007, below the spread of α between different initial noises (σ ≈ 0.02–0.03). α < 1/3 at t ≤ 40 is expected:
a long solver run (128 × 128, t = 1000) gives α ≈ 0.24 for t = 20–40 and about 1/3 only for t > 40.

<p float="left">
  <img src="docs/figures/growth_law_0.47_k1.6.png" width="38%"/>
  <img src="docs/figures/alpha_vs_window.png" width="60%"/>
</p>

### Rotated, mirrored or shifted snapshots without retraining

The CH equation has no preferred direction and the box is a periodic square, so a rotated initial state gives the
rotated trajectory (checked with the solver to ~1e-13). `predict_rotated.py` detects which of the 8 symmetries of the
square (plus a periodic shift) maps the network's frame onto a given snapshot and applies it to the whole prediction.

| Case | Detected | Error with symmetry | Original case | Without symmetry |
| --- | --- | --- | --- | --- |
| (0.47, 1.6), 90° | rot 90 | 2.42% | 2.40% | 53.6% |
| (0.47, 1.6), 90° + shift (10, 25) | rot 90 + shift (10, 25) | 2.42% | 2.40% | 53.6% |
| (0.58, 1.85), mirror | mirror + rot 270 | 1.69% | 1.70% | 42.0% |

![Rotation demo](docs/figures/rotation_demo_0.47_k1.6.png)

---

## Repository layout

```
├── parametric_pinn_kappa.py   main script: reference data, training, prediction, sweep
├── predict_compare_kappa.py   one (φ̄, κ) pair: fields, errors, S(r,t), R(t), CSV + NPZ
├── plot_growth_law.py         log R vs log t for reference and models, growth exponent α
├── plot_kappa_effect.py       one φ̄, several κ: R(t) and t = 40 patterns, reference vs PINN
├── predict_rotated.py         rotated / mirrored / shifted snapshots without retraining
├── analysis/
│   ├── noise_seed_spread.py   spread of α and R(40) between initial noises (sets the tolerance)
│   └── long_run_alpha.py      long solver runs: α against the fitting window
├── slurm/run_kappa_gpu.sh     SLURM job script (one GPU, auto-resume)
├── docs/
│   ├── method.md              method details
│   ├── usage.md               every command, option and output file
│   └── figures/               figures used in this README
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

Reference files (`reference_frames_*.npz`), checkpoints (`*.pt`) and run outputs are not stored in the repository:
they are regenerated by the scripts (see `.gitignore`). Trained checkpoints can be attached to a GitHub Release.

---

## Installation

Python ≥ 3.9 with NumPy, PyTorch and Matplotlib. A GPU is needed only for training; everything else runs on a CPU.

```bash
git clone https://github.com/dharampatel9621-oss/Parametric_Cahn-_Hilliard_PINN.git
cd Parametric_Cahn-_Hilliard_PINN
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # for a CUDA build of PyTorch, follow pytorch.org first
```

All scripts are run from the repository root (they import `parametric_pinn_kappa.py` from the working folder) and
write their outputs into the working folder.

---

## Quick start

```bash
# 1. reference simulations for every pair that is used (CPU, about 1 minute)
python parametric_pinn_kappa.py data

# 2. smoke test of the whole training pipeline (CPU, under a minute; writes a tiny, useless ch_bidirectional_kappa_w32_d3_s0.pt)
PINN_SMOKE=1 python parametric_pinn_kappa.py train --mode bidirectional

# 3. real training (GPU, about 19 h); repeat the same line after a time limit and it continues
python parametric_pinn_kappa.py train --mode bidirectional --seed 0 --auto-resume

# 4. any pair, no retraining
python predict_compare_kappa.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6

# 5. growth law from the comparison file(s)
python plot_growth_law.py compare_bidirectional_0.47_k1.6.npz --labels Bidirectional --tfit 20
```

On a SLURM cluster: edit the environment lines in `slurm/run_kappa_gpu.sh`, then `sbatch slurm/run_kappa_gpu.sh bidirectional`.

Full command reference: [docs/usage.md](docs/usage.md).

---

## Reproducing the thesis results

```bash
python parametric_pinn_kappa.py data
for MODE in bidirectional backward forward; do
    python parametric_pinn_kappa.py train --mode $MODE --seed 0 --auto-resume      # one GPU job per mode
done

# validation + 10 unseen pairs: table, CSV and error map
python parametric_pinn_kappa.py sweep --ckpt ch_bidirectional_kappa_w384_s0.pt --out sweep_bidirectional

# locked test pairs: ONCE, after every setting is frozen
python parametric_pinn_kappa.py sweep --ckpt ch_bidirectional_kappa_w384_s0.pt --final --out sweep_bidirectional_final

# figures for one pair and the growth law of all three modes
for MODE in forward backward bidirectional; do
    python predict_compare_kappa.py --ckpt ch_${MODE}_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6
done
python plot_growth_law.py compare_forward_0.47_k1.6.npz compare_backward_0.47_k1.6.npz \
       compare_bidirectional_0.47_k1.6.npz --labels Forward Backward Bidirectional --tfit 20

# tolerance for α and the long-time check (solver only, CPU)
python analysis/noise_seed_spread.py
python analysis/long_run_alpha.py
```

---

## Evaluation protocol

- Every design choice (network width, L-BFGS settings) was taken on the two **validation** pairs only.
- The **test** pairs and every pair with κ = 1.55 are locked in code: no command shows their error without `--final`,
  and the test was run once, after freezing the model.
- Frames given to a model (the built-in t = 0, the anchor frame of a target pair, or the data frames of a training
  pair) are marked `*` in every table and never counted as predictions. t = 0 is always left out of means: in backward
  and bidirectional mode the initial noise cannot be recovered.
- Two baselines are reported: a uniform field φ = φ̄, and bilinear interpolation in (φ̄, κ) between the nearest
  training trajectories (no physics).

---

## Limitations

- **One initial noise for all data.** The network generalises across φ̄ and κ, not across new initial patterns
  (except rotations, mirror images and periodic shifts, see above). Training on several noise seeds, or conditioning
  on the snapshot, is the next step.
- **One training seed per mode**; no run-to-run error bars yet.
- **Validation pairs sit near φ̄ = 0.5.** Off-critical compositions are harder in the domain-formation stage
  (t ≈ 20), which the backward test exposed; validation pairs at off-critical φ̄ would have shown this earlier.
- **Late-time error** comes mainly from the timing of droplet coalescence (bidirectional, unseen pairs: about 8% at
  t = 40), and is largest at small κ, where the dynamics are fastest.
- **L-BFGS** lowers the training loss and slightly improves validation, but raises the held-out PDE residual
  (about 0.07 → 0.11–0.14).
- **64 × 64 box and t ≤ 40**: the growth exponent is still pre-asymptotic.

---

## Citation

If you use this code, please cite it (see [CITATION.cff](CITATION.cff)):

```
D. Patel, "One network for many materials: a two-parameter physics-informed neural network for
Cahn–Hilliard phase separation", thesis project, IIT Gandhinagar, 2026.
```

## License

[MIT](LICENSE).

## Acknowledgements

Supervisor: Prof. Pratyush Dayal, IIT Gandhinagar. Computations were run on the IIT Gandhinagar HPC cluster.
