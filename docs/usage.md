# Usage: every command, option and output

Run every script from the repository root. Outputs are written to the working folder.
`<mode>` is `forward`, `backward` or `bidirectional`; trained models are named `ch_<mode>_kappa_w384_s0.pt`.

---

## 1. `parametric_pinn_kappa.py` — data, training, prediction, sweep

```bash
python parametric_pinn_kappa.py <stage> [options]      # stage = data | train | predict | sweep
```

### Stages

| Stage | What it does | Hardware, time |
| --- | --- | --- |
| `data` | Simulates every reference file the other stages need (training, validation, test, unseen pairs) | CPU, about 2 min |
| `train` | Trains one mode from scratch (or resumes) and selects the final weights on validation | 1 GPU, about 19 h |
| `predict` | One (φ̄, κ) pair: tables, error curve, field figure, NPZ, JSON | CPU or GPU, seconds |
| `sweep` | Validation + unseen pairs (+ test with `--final`) for one or more models: table, CSV, error map | CPU, minutes |

### Options

| Option | Stage | Meaning |
| --- | --- | --- |
| `--mode` | train | `forward`, `backward` or `bidirectional` (default `bidirectional`) |
| `--seed` | train | random seed (default 0) |
| `--auto-resume` | train | continue from the newest checkpoint of this run, or start from scratch |
| `--width`, `--depth` | train | hidden width (default 384) and number of hidden layers (default 8) |
| `--adam`, `--lbfgs`, `--lbfgs-rounds` | train | Adam epochs (80,000), total L-BFGS iterations (4,000), rounds (4) |
| `--targets` | train | pairs `phi_bar,kappa` whose anchor frame is trained on (default: validation + test) |
| `--w-snap`, `--target-pde-frac` | train | snapshot-loss weight (100), share of PDE points on the targets (0.3) |
| `--name` | train | extra word in the run name, so a trial does not overwrite another run |
| `--resume`, `--resume-ep` | train | resume from a given checkpoint at a given Adam epoch |
| `--ckpt` | predict, sweep | trained model(s); sweep accepts several and draws them side by side |
| `--phibar`, `--kappa` | predict | the pair to predict |
| `--pairs` | sweep | own list of pairs, e.g. `--pairs 0.45,1.3 0.52,1.7` |
| `--labels`, `--out` | sweep | panel labels, output name (default `sweep_kappa`) |
| `--final` | predict, sweep | allow the locked test pairs and κ = 1.55 (run once, after freezing) |

`PINN_SMOKE=1` in front of a `train` command shrinks the network and all sizes to a CPU smoke test.

### Files written by `train`

| File | Contents |
| --- | --- |
| `ch_<run>.pt` | selected model (lowest validation error) |
| `ch_<run>_last.pt` | weights after the last L-BFGS round |
| `ckpt_<run>_adam_ep*.pt`, `_adam_final.pt`, `_lbfgs_latest.pt`, `_best.pt` | restart points |
| `<run>_loss.png`, `<run>_loss_history.npz` | loss history with held-out PDE values |
| `<run>_val_<φ̄>_k<κ>_fields.png`, `_error_curve.png`, `_results.npz`, `_metrics.json` | per validation pair |
| `results_summary_kappa.csv` | one line per evaluated pair, appended |

The log also prints: data checks, a time estimate after 500 epochs, every 1,000 epochs the PDE diagnostics, training
fit and validation errors, and at the end a fit table for the whole training grid (data times and in-between times).

---

## 2. `predict_compare_kappa.py` — one pair in detail

```bash
python predict_compare_kappa.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6
python predict_compare_kappa.py --ckpt ch_forward_kappa_w384_s0.pt --phibar 0.52 --kappa 1.1 --times 0 5 10 20 30 40
python predict_compare_kappa.py --ckpt ch_backward_kappa_w384_s0.pt --phibar 0.36 --kappa 1.55 --final
```

| Option | Meaning |
| --- | --- |
| `--times` | columns of the figures (default 0 10 20 30 40) |
| `--vmax` | top of the grey error scale (default: largest error shown) |
| `--s-norm` | plot S(r,t)/S(0,t) instead of S(r,t) |
| `--rmax` | largest r on the S(r,t) plot |
| `--final` | needed for a locked pair |

| Output | Contents |
| --- | --- |
| `compare_<mode>_<φ̄>_k<κ>.png` | rows: reference, prediction (relative L2), \|error\| (MAE); thick border = given frame |
| `…_Sr.png` | radial autocorrelation S(r,t), reference black, prediction red, dotted lines at R |
| `….csv` | all 41 times: relative L2, MAE, uniform baseline, given flag, R_ref, R_pred |
| `…_Sr.csv` | S(r,t) of reference and prediction for every t and r |
| `….npz` | predicted and reference frames, S, R, given frames: input of `plot_growth_law.py` |

---

## 3. `plot_growth_law.py` — domain growth and exponent α

```bash
python plot_growth_law.py compare_bidirectional_0.64_k1.55.npz --labels Bidirectional --tfit 20
python plot_growth_law.py compare_forward_0.47_k1.6.npz compare_backward_0.47_k1.6.npz \
       compare_bidirectional_0.47_k1.6.npz --labels Forward Backward Bidirectional --tfit 20 --csv
```

| Option | Meaning |
| --- | --- |
| `files` | one NPZ per model, all of the same φ̄ and κ (the script stops otherwise) |
| `--labels` | legend label per file, in the same order as the files |
| `--tmin` | first time shown (default 10) |
| `--tfit` | start of the power-law fit (default `--tmin`); use 20 when R(t) still dips before t = 20 (large κ) |
| `--out`, `--csv` | output name; also write R(t) of every curve |

Output: `growth_law_<φ̄>_k<κ>.png` (log₁₀ R against log₁₀ t, top axis in t, hollow circles at given frames, dashed 1/3
guide, α of every curve in the legend). The script warns when the reference R(t) still decreases inside the fit
window, because the slope is then not a coarsening exponent.

---

## 4. `plot_kappa_effect.py` — one composition, several κ

```bash
python plot_kappa_effect.py --ckpt ch_bidirectional_kappa_w384_s0.pt
python plot_kappa_effect.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.52 --kappas 1.0 1.2 1.4 1.7 2.0
```

Options: `--phibar` (default 0.47), `--kappas` (default 1.1 1.3 1.6 1.85), `--tmin` (default 5), `--final`.
Output: `kappa_effect_<mode>_<φ̄>.png` (R(t) per κ, reference solid and PINN dashed; t = 40 patterns) and `.csv`.

---

## 5. `predict_rotated.py` — rotated, mirrored or shifted snapshots

```bash
# demo: rotates the initial state, simulates the rotated case with the solver and compares
python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6 --rot 90
python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.58 --kappa 1.85 --rot 270 --mirror
python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6 --rot 90 --shift 10 25

# your own snapshot (64 x 64 .npy or .npz); the transform is detected automatically
python predict_rotated.py --ckpt ch_bidirectional_kappa_w384_s0.pt --phibar 0.47 --kappa 1.6 \
       --snapshot my_frame.npy --snap-t 20 [--truth my_rotated_reference.npz]
```

| Option | Meaning |
| --- | --- |
| `--rot`, `--mirror`, `--shift DX DY` | demo mode: transform applied to the initial state (rotation in the `np.rot90` direction) |
| `--snapshot`, `--snap-t` | your own given frame and its time (default: the model's anchor, 20 for bidirectional) |
| `--truth` | optional 41-frame reference of your case, to compute errors |
| `--no-shift` | search rotations and mirrors only |
| `--match-tol`, `--force` | largest accepted mismatch (default 25%); draw the figure even without a match |

Output: `rotated_<mode>_<φ̄>_k<κ>_<transform>.png / .csv / .npz`. If no symmetry matches, the script stops and says that
the snapshot is a new pattern the network cannot predict without retraining.

Note on direction: `np.rot90` turns the array anticlockwise in the (x, y) index frame; the figures show x vertically
(`imshow`), where the same rotation looks clockwise.

---

## 6. `analysis/` — solver-only checks (CPU)

```bash
python analysis/noise_seed_spread.py                       # α and R(40) over 20 initial noises for 4 pairs
python analysis/noise_seed_spread.py --pairs 0.47,1.6 --seeds 10
python analysis/long_run_alpha.py                          # 128 x 128, t = 1000, α against the fit window
```

`noise_seed_spread.py` gives the natural spread (σ) of α and R(40) when only the random initial noise changes; a model
whose α differs from the reference by less than σ is indistinguishable from the solver. `long_run_alpha.py` shows how
the fitted α approaches 1/3 only at late times and writes `alpha_vs_window_<φ̄>_k<κ>.png`.

---

## 7. SLURM

```bash
sbatch slurm/run_kappa_gpu.sh bidirectional      # or backward / forward
```

Edit the `#SBATCH` lines and the two environment lines (virtual environment, working folder) first. If a job stops at
the time limit, submit the same line again; `--auto-resume` continues from the newest checkpoint.
