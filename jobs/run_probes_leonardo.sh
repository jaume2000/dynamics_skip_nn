#!/bin/bash
#SBATCH --job-name=probes
# Half booster node: 2 GPUs / 16 CPUs, two independent lanes (one per GPU).
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=250000
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=logs/probes_%j.out
#SBATCH --error=logs/probes_%j.err

# Stage-3 probes (scripts/run_pair_probes.sh) on Leonardo. Bulky outputs (feature maps,
# integer-time states) go to $WORK/probes/<pair>/ via PROBE_OUTPUTS_BASE.
#
#   MODE=s1    GPU0: PAIR=s1  n500 rho gstar undo transport kinematics
#              GPU1: PAIR=s1  prefix ablate
#   MODE=s0x   GPU0: PAIR=s0  eq
#              GPU1: PAIR=s0 ablate, then PAIR=legacy ablate (untied only)
#   MODE=top2  GPU0: PAIR=s0 top2, then PAIR=legacy top2
#              GPU1: PAIR=s1 top2            (submit with a dependency on MODE=s1)
#
# Every stage skips finished work, so a resubmission resumes. Submit from the repo root:
#   source .env
#   j1=$(MODE=s1  sbatch --parsable --account="$SLURM_ACCOUNT" --export=ALL jobs/run_probes_leonardo.sh)
#   j2=$(MODE=s0x sbatch --parsable --account="$SLURM_ACCOUNT" --export=ALL jobs/run_probes_leonardo.sh)
#   MODE=top2 sbatch --account="$SLURM_ACCOUNT" --dependency=afterok:$j1 --export=ALL jobs/run_probes_leonardo.sh

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
else
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
MODE_CLI="${MODE:-s1}"
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi
export MODE="${MODE_CLI}"
case "${MODE}" in s1|s0x|top2) ;; *) echo "MODE must be s1|s0x|top2 (got ${MODE})" >&2; exit 1 ;; esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  if [[ -z "${SLURM_ACCOUNT:-}" ]]; then
    echo "SLURM_ACCOUNT is not set. Add it to ${PROJECT_ROOT}/.env" >&2
    exit 1
  fi
  mkdir -p "${PROJECT_ROOT}/logs"
  exec sbatch --account="${SLURM_ACCOUNT}" --job-name="probes_${MODE}" --export=ALL \
    "${BASH_SOURCE[0]}" "$@"
fi

cd "${PROJECT_ROOT}"
mkdir -p logs

module purge
module load profile/deeplrn
module load cineca-ai
module load ffmpeg 2>/dev/null || true

VENV_PATH="${VENV_PATH:-$HOME/venvs/convnext}"
VENV_PATH="${VENV_PATH/#\~/$HOME}"
PY_TAG="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
VENV_SITE="${VENV_PATH}/lib/python${PY_TAG}/site-packages"
if [[ ! -d "${VENV_SITE}" ]]; then
  echo "Venv site-packages not found at '${VENV_SITE}'." >&2
  exit 1
fi
export PYTHONNOUSERSITE=1
export PYTHONPATH="${PROJECT_ROOT}:${VENV_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1

HF_HOME="${HF_HOME:-${WORK:+$WORK/huggingface}}"
HF_HOME="${HF_HOME:-${CINECA_SCRATCH:-$HOME}/hf}"
HF_HOME="${HF_HOME/#\~/$HOME}"
export HF_HOME
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME}"
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:-}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg

export PROBE_OUTPUTS_BASE="${PROBE_OUTPUTS_BASE:-${WORK:?WORK not set}/probes}"
export VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-7}"
export N500_BS="${N500_BS:-16}"   # A100 64 GB, 250 GB host RAM
LOGDIR="logs/probes_${MODE}_${SLURM_JOB_ID}"
mkdir -p "${LOGDIR}" "${PROBE_OUTPUTS_BASE}"
echo "MODE=${MODE} host=$(hostname) out=${PROBE_OUTPUTS_BASE} start=$(date)"

lane() {  # lane <gpu> <logname> <PAIR> <stages...>   (ABLATE_MODELS read from the caller)
  local gpu="$1" name="$2" pair="$3"; shift 3
  env CUDA_VISIBLE_DEVICES="${gpu}" PAIR="${pair}" ABLATE_MODELS="${ABLATE_MODELS:-untied tied}" \
    bash scripts/run_pair_probes.sh "$@" >> "${LOGDIR}/${name}.log" 2>&1
}

rc=0
case "${MODE}" in
  s1)
    lane 0 gpu0 s1 n500 rho gstar undo transport kinematics &
    p0=$!
    ( lane 1 gpu1 s1 prefix && lane 1 gpu1 s1 ablate ) &
    p1=$!
    ;;
  s0x)
    lane 0 gpu0 s0 eq &
    p0=$!
    ( lane 1 gpu1 s0 ablate && ABLATE_MODELS="untied" lane 1 gpu1 legacy ablate ) &
    p1=$!
    ;;
  top2)
    ( lane 0 gpu0 s0 top2 && lane 0 gpu0 legacy top2 ) &
    p0=$!
    lane 1 gpu1 s1 top2 &
    p1=$!
    ;;
esac
wait "${p0}" || rc=$?
wait "${p1}" || rc=$?
echo "end=$(date) rc=${rc}"
exit "${rc}"
