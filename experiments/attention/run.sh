#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
export DAPS_ROOT="$repo/vendor/daps"
ROOT="$repo/runs/attention"
mkdir -p "$ROOT"
cd "$DAPS_ROOT"

run_case() {
  local attention="$1"
  local task="$2"
  local steps="$3"
  local name="$4"
  shift 4
  echo "===== ${name} attention=${attention} langevin=${steps} ====="
  DAPS_ATTENTION="$attention" \
  DAPS_ATTN_PARTICLES=4 \
  DAPS_ATTN_SWITCH=80 \
  python -u "$repo/experiments/attention/run_attention.py" \
    +data=test-ffhq \
    +model=ffhq256ddpm \
    +task="$task" \
    +sampler=edm_daps \
    task_group=pixel \
    wandb=false \
    gpu=0 \
    save_traj=false \
    batch_size=1 \
    num_runs=1 \
    data.start_id=0 \
    data.end_id=8 \
    "sampler.diffusion_scheduler_config.num_steps=5" \
    "sampler.annealing_scheduler_config.num_steps=200" \
    "task.pixel.mcmc_sampler_config.num_steps=${steps}" \
    "save_dir=${ROOT}/results" \
    "name=${name}" \
    "$@"
}

run_case 0 phase_retrieval 100 phase_baseline100
run_case 0 phase_retrieval 40 phase_baseline40
run_case 1 phase_retrieval 40 phase_attention
run_case 0 gaussian_blur 100 gaussian_baseline100
run_case 0 gaussian_blur 40 gaussian_baseline40
run_case 1 gaussian_blur 40 gaussian_attention
