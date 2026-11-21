#!/bin/bash
#SBATCH --job-name=pinn_kappa
#SBATCH --output=kappa_%j.log
#SBATCH --partition=v100gpu          # change to your cluster's GPU partition
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00              # one mode needs about 19 h on a V100; resubmit if your limit is shorter

# Train one mode of the two-parameter (phi_bar, kappa) Cahn-Hilliard PINN.
#     sbatch slurm/run_kappa_gpu.sh bidirectional
#     sbatch slurm/run_kappa_gpu.sh backward
#     sbatch slurm/run_kappa_gpu.sh forward
# If a job stops at the time limit, submit exactly the same line again: --auto-resume continues from the newest
# checkpoint of that run (Adam epoch or L-BFGS round).
MODE=${1:-bidirectional}

# ---- edit these two lines for your account ----
source "$HOME/venvs/pinn/bin/activate"        # Python environment with numpy, torch, matplotlib
cd "${SLURM_SUBMIT_DIR:-$PWD}"                # repository root (reference files and outputs are written here)
# ------------------------------------------------

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
date; hostname; pwd; nvidia-smi -L 2>/dev/null

python parametric_pinn_kappa.py data                                   # makes missing reference files (seconds if present)
python parametric_pinn_kappa.py train --mode "$MODE" --seed 0 --auto-resume

# The locked test pairs (0.36, 1.55), (0.64, 1.55) are NOT evaluated here. After the validation numbers are final and
# nothing will be changed any more, run once (CPU is fine):
#   python parametric_pinn_kappa.py sweep --ckpt ch_${MODE}_kappa_w384_s0.pt --final
