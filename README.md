# What Extra Euler Steps Reveal About Residual Networks

Code for the paper *What Extra Euler Steps Reveal About Residual Networks: Feature
Dynamics in Weight-Tied and Untied Stages* (Jaume Ivars Grimalt, 2026, arXiv preprint).

A residual block computes `x + f(x)`, which has the form of one explicit Euler step. We
probe trained networks at inference, with no retraining. Each block of a stage is applied
`R` times with step `1/R`. This keeps the integration horizon `T` and only refines the
resolution. The refined path is then used to measure how the stage transports its
features.

- **Refinement is usable.** On ConvNeXt-T, Swin-T and ResNet-50/101, 128-fold
  refinement costs less than one ImageNet top-1 point. Changing the horizon drops
  accuracy to about 1%.
- **One ODE per block.** Interpolating the weights of consecutive blocks costs 8 to 23
  points, so a trained stage is not one ODE with weights that vary smoothly in depth.
- **Untied ConvNeXt-T stage 3 is a staircase.** The nine blocks write nearly orthogonal
  directions (consecutive cosine 0.13) that no later block undoes. The path turns by
  about 82° at every block boundary.
- **Weight tying makes one smooth flow.** When the nine blocks share their weights, stage
  3 becomes a single autonomous flow (consecutive cosine 0.92). With 34% fewer
  parameters it loses 1.40 top-1 points. The frozen later layers already reach 72.2%
  top-1 after three of the nine blocks, against 32.5% for the untied model.

| Model (ImageNet-1k, 300 epochs) | Params | Top-1 (mean of 2 runs) |
|---|---:|---:|
| ConvNeXt-T, untied | 28.59M | 81.76 |
| ConvNeXt-T, weight-tied stage 3 | 18.97M | 80.36 |
| Weight-tied, 27 applications (1 run) | 18.97M | 80.26 |

## Repository layout

```
models/        ConvNeXt-T with configurable stage-3 schedules (refinement, RK solvers,
               weight tying), wrappers for torchvision Swin-T and ResNet-50/101
data/          ImageNet-1k loader (Hugging Face `ILSVRC/imagenet-1k`) and transforms
engine/        training and validation loops
optim/, metrics/  schedules, parameter groups and logged metrics
utils/         checkpoint pairs, output roots and probe protocol (utils/checkpoints.py)
scripts/       training, refinement sweeps and stage-3 probes
jobs/          SLURM jobs (CINECA Leonardo, A100)
paper/         LaTeX source, figures and plotting scripts (paper/scripts/)
```

Trained checkpoints are not in the repository. Every script expects them at
`outputs/<experiment>/weights/last.pth` and writes its results under `outputs/`.

## Setup

Python 3.11 and PyTorch 2.x with CUDA.

```bash
pip install -r requirements.txt
cp .env.example .env      # set HF_TOKEN, HF_HOME / HF_DATASETS_CACHE, SLURM_ACCOUNT
```

ImageNet-1k is read through Hugging Face `datasets`. Accept the dataset terms at
<https://huggingface.co/datasets/ILSVRC/imagenet-1k>, then download it once:

```bash
python scripts/download_imagenet.py
```

## Training

The paper uses one recipe for every ConvNeXt-T model: AdamW, peak LR 1e-3 after 10
warmup epochs, cosine decay to 1e-7, weight decay 0.05, 300 epochs and global batch
1024. Gradient accumulation keeps that batch size on 2 GPUs.

```bash
MODEL=untied SEED=0 torchrun --standalone --nproc_per_node=2 scripts/train_matched_recipe.py
MODEL=tied   SEED=1 torchrun --standalone --nproc_per_node=2 scripts/train_matched_recipe.py
```

On a SLURM cluster, use `jobs/train_matched_recipe.sh`. Set `RETAKE=1` to resume after a
time limit. The 27-application and all-stages tied variants are trained by
`scripts/train_shared_convnext_D27.py` and `scripts/train_shared_convnext_allstages.py`.

## Reproducing the paper

Probes act on a pair of checkpoints, one untied and one weight-tied. `PAIR` selects the
pair (see `utils/checkpoints.py`):

| `PAIR` | Untied | Tied | Outputs |
|---|---|---|---|
| `s0` (default) | `convnextv1_matched_seed0` | `shared_convnextv1_imagenet` | `outputs/pair_s0/` |
| `s1` | `convnextv1_matched_seed1` | `shared_convnextv1_matched_seed1` | `outputs/pair_s1/` |

The main-text protocol removes the two dominant stage-3 channels from every geometric
statistic (`IGNORE_TOP_K=2`; see Sec. 4.2 and App. B and H of the paper). Run
`PAIR=s0 python scripts/late_channel_ablation.py --rank-only` once per pair first. It
ranks the channels and writes `dominant_channels.json`, which every probe then reads.
Without `--rank-only` it also runs the exit-ablation table of App. H.

**Refinement sweeps** (full ImageNet validation, Tab. 1 and App. C, F, G):

```bash
CNX_SET=paper PAIR=s0 python scripts/convnext_interpolation.py   # untied ConvNeXt-T
python scripts/shared_convnext_interpolation.py                  # weight-tied
python scripts/swin_interpolation.py
python scripts/resnet_interpolation.py
python scripts/resnet101_interpolation.py
```

The ConvNeXt sweep takes about 40 GPU-hours. `jobs/run_cnx_sweep.sh` splits it into
resumable shards (`CNX_SHARD=i/n`, then `CNX_MERGE=1`).

**Stage-3 probes** (500 fixed validation images; Sec. 4 and 5, App. D, E, H, I):

```bash
PAIR=s0 IGNORE_TOP_K=2 bash scripts/run_pair_probes.sh                # every stage
PAIR=s0 IGNORE_TOP_K=2 bash scripts/run_pair_probes.sh undo transport # selected stages
```

The header of `scripts/run_pair_probes.sh` lists each stage, the table or figure it
produces and its cost. On a workstation without SLURM, every stage runs under a memory
cap (`MEM_MAX`, default 9G). `python scripts/transport_coherence_arch.py` gives the
Swin and ResNet transport statistics (App. J).

**Figures and PDF**:

```bash
PAIR=s0 IGNORE_TOP_K=2 python paper/scripts/plot_transport_coherence.py   # etc.
cd paper && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

Each script in `paper/scripts/` writes one figure to `paper/figures/`. Every number in
the text is defined in `paper/numbers.tex`, with a comment giving its source file.

## Citation

```bibtex
@article{ivars2026eulersteps,
  title   = {What Extra Euler Steps Reveal About Residual Networks: Feature Dynamics
             in Weight-Tied and Untied Stages},
  author  = {Ivars Grimalt, Jaume},
  journal = {arXiv preprint},
  year    = {2026}
}
```
