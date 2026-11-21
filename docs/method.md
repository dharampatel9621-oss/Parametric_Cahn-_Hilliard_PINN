# Method

## 1. Equations

Cahn–Hilliard in mixed form on a periodic 64 × 64 box (grid spacing 1), t = 0–40, mobility M = 2.0:

```
∂φ/∂t = M ∇²μ
μ     = f'(φ) − κ ∇²φ,        f(φ) = φ²(1 − φ)²,   f'(φ) = 2φ(1 − φ)(1 − 2φ)
```

The mean of φ is conserved (= φ̄). An equilibrium interface is φ = ½[1 + tanh(x/√(2κ))], so its width grows as √κ.
Linear stability around φ̄: a Fourier mode k grows with rate ω(k) = −M k² [f''(φ̄) + κk²], f''(φ) = 2(1 − 6φ + 6φ²);
at φ̄ = 0.5 and κ = 1 the growing modes have |n| < 10.2 (k = 2πn/64).

## 2. Reference solver

Semi-implicit Fourier-spectral scheme, time step 0.01, frames saved every 1 time unit:

```
φ̂ⁿ⁺¹(k) = [ φ̂ⁿ(k) − Δt M k² FFT(f'(φⁿ))(k) ] / (1 + Δt M κ k⁴)
```

Initial state: φ̄ + uniform noise in [−0.05, 0.05], seed 1, identical for every (φ̄, κ). Before training the script
checks that every file carries this noise, that frame 0 is still noise, and that re-solving from frame 0 reproduces the
file (it also estimates the mobility from the data).

## 3. Network

**Inputs (79):** for x and y, sin(kₙx), cos(kₙx), sin(kₙy), cos(kₙy) with kₙ = 2πn/64, n = 1…16 (64 features, exactly
periodic); for t, φ̄ and κ, each scaled to s ∈ [−1, 1] (t/20 − 1, 2φ̄ − 1, 2(κ − 1) − 1), the five terms
[s, sin πs, cos πs, sin 2πs, cos 2πs] (15 features).

**Body:** 8 fully connected hidden layers of 384 neurons, tanh, Xavier-normal initialisation, double precision;
2 outputs (a, b).

**Output wrapper** (δ = mean of the shared noise ≈ −2 × 10⁻⁴):

| Mode | φ | μ |
| --- | --- | --- |
| Forward | φ̄ + δ + η(x, y) + (t/40)·a | f'(φ₀) − κ∇²η + (t/40)·b |
| Backward, bidirectional | φ̄ + δ + a | f'(φ̄ + δ) + b |

η is the shared initial noise (mean removed) kept for Fourier modes with |n| ≤ 12, stored as cosine/sine coefficients,
so η and ∇²η are exact at any point. In forward mode the initial state is therefore satisfied exactly for every φ̄ and κ.

## 4. Loss

```
L = 100·L_data + 100·L_snap + 1·L_PDE + 1000·L_mass
```

- **Data:** squared error of φ and of the exact μ (computed spectrally from each frame) on the 50 training
  trajectories at t = 5, 10, …, 40, divided by the variance of φ (μ) over all training frames; μ part × 0.1.
  Each Adam epoch draws 204 new random grid points of each of the 400 frames.
- **Snapshot:** the same error for the anchor frame only (bidirectional t = 20, backward t = 40) of the validation and
  test pairs, on all 4,096 grid points. None of their other frames is used. Not used in forward mode.
- **PDE:** r₁ = ∂φ/∂t − M∇²μ and r₂ = μ − [f'(φ) − κ∇²φ] by automatic differentiation, each divided by 0.01 and
  squared, at 20,000 random points per epoch: x, y uniform; φ̄ uniform in 0.20–0.90; κ uniform in 1.0–2.0; 30% of the
  points exactly on the target pairs (not in forward mode); 30% of the times within 5 units of the anchor.
- **Mass:** (mean of φ on a 32 × 32 grid with random offset − φ̄ − δ)², for 32 random (φ̄, κ, t).

## 5. Curriculum and causal weighting

Collocation times are drawn as a distance d from the anchor time t_a: forward t = d, backward t = 40 − d,
bidirectional t = 20 ± d. The window for d grows linearly from 5 to the full span (40, or 20 for bidirectional) over
the first 20,000 epochs. The PDE residual is averaged in 20 bins by distance from the anchor, and bin b gets the weight

```
w_b = max(0.02, exp(−ε Σ_{j<b} L̄_j))
```

so far bins count only once the nearer ones are learnt. ε = 10⁻³ during the curriculum, then rising geometrically to
5 × 10⁻² at epoch 80,000.

## 6. Optimisation and model selection

- Adam, 80,000 epochs, cosine learning rate 5 × 10⁻⁴ → 10⁻⁶, gradient norm clipped at 1.
- L-BFGS, 4 rounds × 1,000 iterations (strong-Wolfe line search, history 100); each round draws 100,000 new collocation
  points and uses 1,024 grid points of every training frame.
- Held-out PDE check on 20,000 collocation points that are never trained on, printed at the end of Adam and after
  every round.
- The final weights are those with the lowest mean validation error among the end of Adam and the L-BFGS rounds.
- Checkpoints every 5,000 epochs and after every round; `--auto-resume` restarts from the newest one. On a GPU
  out-of-memory error the chunk sizes are halved and the step repeated.

## 7. Metrics

- Relative L2 at time t: ‖φ_pred(·, t) − φ_ref(·, t)‖₂ / ‖φ_ref(·, t)‖₂ on the full grid.
- Mean: over t = 1–40 without the frames given to the model; MAE likewise.
- Radial autocorrelation S(r, t) = ⟨δφ(x) δφ(x + r)⟩ over all x and all directions with |r| = r (δφ = φ − mean),
  computed as the inverse FFT of |FFT δφ|² and averaged over rings; R(t) = its first zero (domain size).
- Growth exponent α: least-squares slope of log R against log t on t ≥ t_fit.
- Baselines: uniform field φ = φ̄; bilinear interpolation in (φ̄, κ) between the nearest training trajectories.
