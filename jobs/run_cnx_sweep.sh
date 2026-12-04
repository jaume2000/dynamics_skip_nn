#!/bin/bash
#SBATCH --job-name=cnx_sweep
# Half booster node: 2 GPUs / 16 CPUs, one independent process per GPU.
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=250000
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --output=logs/cnx_sweep_%j.out
#SBATCH --error=logs/cnx_sweep_%j.err

# Full-validation refinement sweeps of the paper (ImageNet val, 50k images, fp32).
#
#   MODE=s0  (default) untied seed 0, CNX_SET=paper: Tab. r-ablation, App. B (Euler/Mid/RK4
#            up to R=128), App. E block ops, App. F bilinear, horizon collapse.
#            Two cost-balanced shards, one per GPU, then merged into results.csv.
#            -> outputs/pair_s0/convnext_interpolation/results.csv
#   MODE=s1  second pair, refinement curves for App. seeds:
#            GPU0: untied seed 1, Euler + RK4 at R in {1,2,4,10,32,128}
#                  -> outputs/pair_s1/convnext_interpolation/results.csv
#            GPU1: tied seed 1, Euler + RK4 at D in {9,18,32,64,128,1024} (T=9)
#                  -> outputs/pair_s1/sharedConvnextAblation/results.csv
#   MODE=s1tied  only the tied seed-1 lane (one GPU is enough):
#     MODE=s1tied sbatch --account="$SLURM_ACCOUNT" --gres=gpu:1 --cpus-per-task=8 --mem=120000 \
#       --export=ALL jobs/run_cnx_sweep.sh
#
# Every sweep is resumable (finished rows are skipped): after a timeout resubmit the
# same command. Submit from the repo root:
#   source .env && MODE=s0 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/run_cnx_sweep.sh
#   source .env && MODE=s1 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/run_cnx_sweep.sh
#
# Needs outputs/convnextv1_matched_seed{0,1}/weights/last.pth and
# outputs/shared_convnextv1_matched_seed1/weights/last.pth (MODE=s1) on Leonardo.
# Bring the results back with:
#   rsync -avz leonardo:<repo>/outputs/pair_s0/convnext_interpolation outputs/pair_s0/
#   rsync -avz leonardo:<repo>/outputs/pair_s1/{convnext_interpolation,sharedConvnextAblation} outputs/pair_s1/

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
else
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
MODE_CLI="${MODE:-s0}"
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi
export MODE="${MODE_CLI}"
if [[ "${MODE}" != "s0" && "${MODE}" != "s1" && "${MODE}" != "s1tied" ]]; then
  echo "MODE must be s0|s1|s1tied (got ${MODE})" >&2
  exit 1
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  if [[ -z "${SLURM_ACCOUNT:-}" ]]; then
    echo "SLURM_ACCOUNT is not set. Add it to ${PROJECT_ROOT}/.env" >&2
    exit 1
  fi
  mkdir -p "${PROJECT_ROOT}/logs"
  exec sbatch --account="${SLURM_ACCOUNT}" --job-name="cnx_${MODE}" --export=ALL \
    "${BASH_SOURCE[0]}" "$@"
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
if [[ ! -d "${HF_DATASETS_CACHE}/ILSVRC___imagenet-1k" ]]; then
  echo "ImageNet cache not found at ${HF_DATASETS_CACHE}/ILSVRC___imagenet-1k" >&2
  exit 1
fi

# 16 CPUs shared by two processes: 7 dataloader workers each.
export VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-7}"
LOGDIR="logs/cnx_${MODE}_${SLURM_JOB_ID}"
mkdir -p "${LOGDIR}"

echo "MODE=${MODE} host=$(hostname) GPUs=${CUDA_VISIBLE_DEVICES:-unset} start=$(date)"
python -c "import torch; print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

# Tied seed-1 subset: Euler and RK4 at T=9 with D = 9R shared applications.
TIED_S1_NAMES="D9_ES1_T9_RK1,D18_ES0.5_T9_RK1,D32_ES0.2812_T9_RK1,D64_ES0.1406_T9_RK1,D128_ES0.07031_T9_RK1,D1024_ES0.008789_T9_RK1,D9_ES1_T9_RK4,D18_ES0.5_T9_RK4,D32_ES0.2812_T9_RK4,D64_ES0.1406_T9_RK4,D128_ES0.07031_T9_RK4,D1024_ES0.008789_T9_RK4"

pids=()
if [[ "${MODE}" == "s0" ]]; then
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES="${i}" PAIR=s0 CNX_SET=paper CNX_SHARD="${i}/2" \
      python scripts/convnext_interpolation.py > "${LOGDIR}/shard${i}.log" 2>&1 &
    pids+=($!)
  done
else
  TIED_GPU=1
  if [[ "${MODE}" == "s1" ]]; then
    CUDA_VISIBLE_DEVICES=0 PAIR=s1 CNX_SET=seed \
      python scripts/convnext_interpolation.py > "${LOGDIR}/untied_s1.log" 2>&1 &
    pids+=($!)
  else
    TIED_GPU=0
  fi
  CUDA_VISIBLE_DEVICES="${TIED_GPU}" PAIR=s1 SHARED_NAMES="${TIED_S1_NAMES}" \
    python scripts/shared_convnext_ablation.py --batch-size 256 --num-workers "${VAL_NUM_WORKERS}" \
    > "${LOGDIR}/tied_s1.log" 2>&1 &
  pids+=($!)
fi

rc=0
for p in "${pids[@]}"; do
  wait "${p}" || rc=$?
done

if [[ "${MODE}" == "s0" ]]; then
  PAIR=s0 CNX_SET=paper CNX_MERGE=1 python scripts/convnext_interpolation.py
fi
echo "end=$(date) rc=${rc}"
exit "${rc}"
