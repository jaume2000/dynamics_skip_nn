#!/bin/bash
#SBATCH --job-name=pair_probes
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 1 GPU ≈ 1/4 Leonardo booster node → 8 cores.
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100000
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=logs/pair_probes_%j.out
#SBATCH --error=logs/pair_probes_%j.err

# Stage-3 probes of the paper for one checkpoint pair (see scripts/run_pair_probes.sh),
# single GPU. For the full-validation sweeps use jobs/run_cnx_sweep.sh instead
# (half node, one shard per GPU).
#
# Submit from the repo root (after rsyncing outputs/convnextv1_matched_seed*/weights):
#   source .env && PAIR=s0 STAGES=cnx sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/run_pair_probes.sh
#   source .env && PAIR=s1 STAGES=robust sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/run_pair_probes.sh
#
# Feature-map stages (n500, undo, ...) write GBs; keep them on $WORK by leaving WORK set
# (feature_map_explorer then uses $WORK/feature_maps/pair_<PAIR>) and rsync back, or run
# them locally.

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
else
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
PAIR_CLI="${PAIR:-s0}"
STAGES_CLI="${STAGES:-cnx}"
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi
export PAIR="${PAIR_CLI}"
STAGES="${STAGES_CLI}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  if [[ -z "${SLURM_ACCOUNT:-}" ]]; then
    echo "SLURM_ACCOUNT is not set. Add it to ${PROJECT_ROOT}/.env" >&2
    exit 1
  fi
  mkdir -p "${PROJECT_ROOT}/logs"
  exec sbatch --account="${SLURM_ACCOUNT}" --job-name="probes_${PAIR}" --export=ALL "${BASH_SOURCE[0]}" "$@"
fi

cd "${PROJECT_ROOT}"
mkdir -p logs

module purge
module load profile/deeplrn
module load cineca-ai

VENV_PATH="${VENV_PATH:-$HOME/venvs/convnext}"
VENV_PATH="${VENV_PATH/#\~/$HOME}"
PY_TAG="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
VENV_SITE="${VENV_PATH}/lib/python${PY_TAG}/site-packages"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${PROJECT_ROOT}:${VENV_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1

HF_HOME="${HF_HOME:-${WORK:+$WORK/huggingface}}"
export HF_HOME
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-8}"

echo "PAIR=${PAIR} STAGES=${STAGES} host=$(hostname) start=$(date)"
# shellcheck disable=SC2086
bash scripts/run_pair_probes.sh ${STAGES}
echo "end=$(date)"
