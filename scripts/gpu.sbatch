#!/usr/bin/env bash
#SBATCH --job-name=deepimg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the DeepIMG repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLBACKEND=Agg
exec python -u "$@"
