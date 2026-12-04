# What Extra Euler Steps Reveal About Residual Networks

Code for the paper *What Extra Euler Steps Reveal About Residual Networks: Feature
Dynamics in Weight-Tied and Untied Stages* (Jaume Ivars Grimalt, 2026, arXiv preprint).

![Stage-3 trajectories of a weight-tied and an untied ConvNeXt](paper/figures/hero_trajectories.png)

*Stage-3 feature trajectories of 200 ImageNet validation images over the trained horizon
`T = 9`, integrated with Euler. Left: weight-tied ConvNeXt, 100 applications of the shared
block. Right: standard ConvNeXt-T, each of its nine blocks applied 100 times. Top:
projection on two principal components, coloured by depth `t`. Bottom: speed
`‖f(x(t))‖`.*

## Why loop the blocks?

A residual block computes `x + f(x)`, which has the form of one explicit Euler step of an
ODE. We take a trained network and, at inference, apply each block of a stage `R` times
with step `1/R`. The horizon `T` stays the same and only the resolution changes, so
nothing is retrained.

The extra steps are not meant to improve accuracy. They let us follow the features
between blocks instead of only at the block outputs, and so compare the dynamics of a
weight-tied stage (one shared block, applied repeatedly) and an untied stage (nine
independent blocks) at much higher resolution. The same probe applies to any residual
stream, so looped transformers, which also apply one block repeatedly, are its natural
extension. This repository is focused on vision.

## Main results

**Refinement costs little accuracy.** Going from the native network (`R = 1`) to its ODE
limit (RK4, `R = 128`) costs less than one ImageNet top-1 point on every architecture:

| Model (stage 3) | Native top-1 | ODE limit (RK4, `R = 128`) | Change |
|---|---:|---:|---:|
| ConvNeXt-T, untied | 81.91 | 80.99 | −0.92 |
| ConvNeXt-T, weight-tied | 80.34 | 80.12 | −0.22 |
| Swin-T | 81.08 | 80.32 | −0.76 |
| ResNet-50 | 80.34 | 79.43 | −0.91 |
| ResNet-101 | 81.67 | 81.05 | −0.62 |

The weight-tied limit uses 1024 applications of the shared block (`R ≈ 114`).
Changing the horizon `T`, by contrast, drops every network to about 1% top-1. The horizon
matters; the step size does not. Interpolating the weights of consecutive blocks costs 8
to 23 points, so a trained stage is one ODE per block, not one ODE with weights that vary
smoothly in depth.

![Top-1 under refinement and residual update norm along stage 3](paper/figures/teaser.png)

*Left: top-1 against `R` (Euler RK1, solid; RK4, dashed). Right: residual update norm
`‖f(x)‖` along stage 3, refined (`R = 100`) and native (`R = 1`).*

**The untied stage is a sawtooth; the tied stage is one smooth arc.** On the refined path
we measure the speed `‖v‖`, the angular velocity `ω` of the heading, the tangential and
normal acceleration, and the curvature `κ`.

- In the untied ConvNeXt-T, every block boundary switches the field. The speed and `ω`
  jump at each integer and decay inside the block, which draws a sawtooth. The heading
  turns by about 82° (77° to 87°) in a single step at every boundary, and the speed
  envelope climbs from 31 in the first block to 173 in the last.
- In the weight-tied stage there are no boundaries. One shared field traces a single
  arc in three phases. It first searches (high `ω` and `κ`, moderate speed), then
  expands (positive tangential acceleration, speed peaks at 74 near `t = 3.9`), then
  refines (it brakes, and the speed falls to 41 at `t = 9`).

![Stage-3 kinematics of the weight-tied and untied ConvNeXt](paper/figures/kinematics_compare.png)

*Speed, angular velocity, acceleration (norm, tangential `a_t`, normal `a_n`) and
curvature `κ` along stage 3 (`R = 100`, mean and P5–P95 over 500 validation images). Top:
weight-tied. Bottom: untied.*

**Straightness.** The straightness of a path is `‖x_T − x_0‖` divided by its arc length;
1 is a straight line. Nine orthogonal steps of equal length give `1/√9 = 0.33`.

| Stage 3 | Straightness | Consecutive block cosine |
|---|---:|---:|
| Random blocks, matched strength | 0.33 | 0.00 |
| ConvNeXt-T, untied | 0.47 | 0.13 |
| ConvNeXt-T, weight-tied | 0.77 | 0.92 |

The untied blocks write nearly orthogonal directions that no later block undoes. The
path is a staircase, and its detour is made between blocks: within a block, the arc is
only 2% longer than the chord. The weight-tied stage moves along one coherent direction.

**Weight tying: earlier, cheaper, slightly worse.** With 34% fewer parameters, the
weight-tied model loses 1.40 top-1 points (mean of two runs per model, one training
recipe). Applying the shared block 27 times instead of 9 recovers none of the gap.
The frozen later layers of the network (stage 4 and the head) already classify the
weight-tied state at 72.2% top-1 after three of the nine blocks, against 32.5% for the
untied model.

![Frozen-decoder accuracy along stage 3](paper/figures/prefix_s4_head_acc.png)

*Top-1 and cross-entropy when the stage-3 state at depth `t` is passed through the
frozen stage 4 and head. Solid: refined path (`R = 20`). Open markers: native prefixes.*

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
