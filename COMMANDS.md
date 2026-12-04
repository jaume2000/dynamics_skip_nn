# Matched tied/untied seeds (2 GPUs × 24h, global batch 1024 via accum×2)

# On Leonardo, from the repo root:
source .env

# Three parallel half-node jobs (existing tied D9 counts as the other tied replica):
MODEL=untied SEED=0 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_matched_recipe.sh
MODEL=untied SEED=1 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_matched_recipe.sh
MODEL=tied   SEED=1 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_matched_recipe.sh

# Outputs:
#   outputs/convnextv1_matched_seed0/
#   outputs/convnextv1_matched_seed1/
#   outputs/shared_convnextv1_matched_seed1/
# (+ existing outputs/shared_convnextv1_imagenet/ as unseeded tied replica)

# Resume after time limit (example):
MODEL=untied SEED=0 RETAKE=1 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_matched_recipe.sh
squeue -u $USER -o "%.18i %.9P %j %.8u %.2t %.10M %.6D %R"

# Attach to a running job:
# srun --jobid=<ID> --overlap --pty bash

# scratch_full (c≡1) with δ weight decay 0.20 (baseline used 0.05):
VARIANT=scratch_full DELTA_WEIGHT_DECAY=0.20 \
  DELTA_EXPERIMENT_NAME=delta_scratch_full_e300_dwd0p20 \
  sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_delta_experiment.sh
# Output: outputs/delta_scratch_full_e300_dwd0p20/
# Resume: same + RETAKE=1

# 3 shared (W,δ) blocks × 3 repeats each (block-local shared δ), scratch recipe:
#   LR 1e-3, warmup 10, global batch 1024, WD=δWD=0.05, half node (2 GPUs)
VARIANT=scratch_grouped3x3 source .env && \
  sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_delta_experiment.sh
# Output: outputs/delta_scratch_grouped3x3_e300/
# Resume: same + RETAKE=1

cd ~/Projects/ML_and_DL/DeltaNeuralODE
rsync -avz --progress --exclude 'weights/' \
  leonardo:~/convnext_v1/outputs/ \
  outputs/

rsync -avz --progress \
  leonardo:/leonardo_work/AIFAC_P02_1564/feature_maps/featureMaps_interpoled/delta_* \
  outputs/featureMaps_interpoled/





source .env

MODEL=untied SEED=0 RETAKE=1 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_matched_recipe.sh
MODEL=untied SEED=1 RETAKE=1 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_matched_recipe.sh
MODEL=tied   SEED=1 RETAKE=1 sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_matched_recipe.sh

VARIANT=scratch_full DELTA_WEIGHT_DECAY=0.20 \
  DELTA_EXPERIMENT_NAME=delta_scratch_full_e300_dwd0p20 RETAKE=1 \
  sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_delta_experiment.sh

VARIANT=scratch_grouped3x3 RETAKE=1 \
  sbatch --account="$SLURM_ACCOUNT" --export=ALL jobs/train_delta_experiment.sh





  python3 - <<'PY'
import csv
from pathlib import Path

root = Path("outputs")

def load(name):
    p = root / name / "results" / "val_top1acc_history.csv"
    rows = list(csv.DictReader(p.open()))
    return {int(r["Epoch"]): float(r["value"]) for r in rows}

cnx = load("convnextv1_imagenet")

runs = [
    ("Untied matched seed 0", "convnextv1_matched_seed0", 0),
    ("Untied matched seed 1", "convnextv1_matched_seed1", 0),
    ("Tied matched seed 1 (no δ)", "shared_convnextv1_matched_seed1", 0),
    ("δ scratch full, δWD 0.20", "delta_scratch_full_e300_dwd0p20", 0),
    ("δ scratch grouped 3×3", "delta_scratch_grouped3x3_e300", 0),
    ("ConvNeXt untied (original)", "convnextv1_imagenet", 1),
    ("Tied shared, no δ (base)", "shared_convnextv1_imagenet", 1),
    ("δ scratch plain (c=1, WD 0.05)", "delta_scratch_full_e300", 1),
    ("δ scratch ramp", "delta_scratch_ramp150to250_e300", 1),
    ("δ finetune plain (from D9, 1e-5)", "delta_from_D9_lr1e-5_e100", 1),
    ("δ finetune ramp (from D9)", "delta_from_D9_ramp0to1_e80", 1),
]

print(f"{'model':<40} {'epoch':>7} {'n':>5} {'top1':>8} {'cnx@ep':>8} {'gap':>8} {'best_ep':>7} {'best':>8}")
prev = 0
for label, name, group in runs:
    if group != prev:
        print("-" * 100)
        prev = group
    hist = load(name)
    ep = max(hist)
    acc = hist[ep]
    best_ep = max(hist, key=hist.get)
    cnx_acc = cnx.get(ep)
    gap = (acc - cnx_acc) if cnx_acc is not None else float("nan")
    cnx_s = f"{100*cnx_acc:7.2f}" if cnx_acc is not None else "    n/a"
    print(f"{label:<40} {ep:7d} {len(hist):5d} {100*acc:7.2f}% {cnx_s}% {100*gap:+7.2f} {best_ep:7d} {100*hist[best_ep]:7.2f}%")
PY