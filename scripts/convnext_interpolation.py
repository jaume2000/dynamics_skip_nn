"""ImageNet val of pretrained ConvNeXt-T with interpolated stage-3 blocks.

Each experiment repeats every residual 0..8, R times, with ES=1/R, integrated
with RK1/RK2/RK4 for R in {1,2,4,8,16,32,64,128}. Weight schedule is either
``plain`` (θ=θ_⌊t⌋) or ``bilinear`` (θ=(1-α)θ_k+αθ_{k+1}). The downsample
tail (9, 10) always runs once. Edit EXPERIMENTS and run:

  python scripts/convnext_interpolation.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.backbones.interpoled_convnext import InterpoledConvNextV1
from scripts.validate import validate
from utils.checkpoints import outputs_root, tied_checkpoint, untied_checkpoint
from utils.env import load_dotenv

load_dotenv()

CHECKPOINT = untied_checkpoint()  # PAIR / CONVNEXT_CHECKPOINT, see utils/checkpoints.py
OUTPUT_PATH = Path(
    os.environ.get(
        "CONVNEXT_INTERP_OUT",
        str(outputs_root() / "convnext_interpolation"),
    )
)
BATCH_SIZE = 128

# Previous Euler / block-schedule sweeps (kept for reference; not run).
OLD_EXPERIMENTS = [
    # Single residual, one giant Euler step (integrate the whole stage-3 interval).
    {"name": "B0_ES9", "blocks": [0], "euler_step": 9},
    {"name": "B1_ES9", "blocks": [1], "euler_step": 9},
    {"name": "B2_ES9", "blocks": [2], "euler_step": 9},
    {"name": "B3_ES9", "blocks": [3], "euler_step": 9},
    {"name": "B4_ES9", "blocks": [4], "euler_step": 9},
    {"name": "B5_ES9", "blocks": [5], "euler_step": 9},
    {"name": "B6_ES9", "blocks": [6], "euler_step": 9},
    {"name": "B7_ES9", "blocks": [7], "euler_step": 9},
    {"name": "B8_ES9", "blocks": [8], "euler_step": 9},
    # Single residual, unit step.
    {"name": "B0_ES1", "blocks": [0], "euler_step": 1},
    {"name": "B1_ES1", "blocks": [1], "euler_step": 1},
    {"name": "B2_ES1", "blocks": [2], "euler_step": 1},
    {"name": "B3_ES1", "blocks": [3], "euler_step": 1},
    {"name": "B4_ES1", "blocks": [4], "euler_step": 1},
    {"name": "B5_ES1", "blocks": [5], "euler_step": 1},
    {"name": "B6_ES1", "blocks": [6], "euler_step": 1},
    {"name": "B7_ES1", "blocks": [7], "euler_step": 1},
    {"name": "B8_ES1", "blocks": [8], "euler_step": 1},


    # Two residuals, half the original depth each.
    {"name": "B0-8_ES4.5", "blocks": [0, 8], "euler_step": 9 / 2},
    {"name": "B1-7_ES4.5", "blocks": [1, 7], "euler_step": 9 / 2},
    {"name": "B2-6_ES4.5", "blocks": [2, 6], "euler_step": 9 / 2},
    {"name": "B3-5_ES4.5", "blocks": [3, 5], "euler_step": 9 / 2},
    {"name": "B4-4_ES4.5", "blocks": [4, 4], "euler_step": 9 / 2},
    {"name": "B5-3_ES4.5", "blocks": [5, 3], "euler_step": 9 / 2},
    {"name": "B6-2_ES4.5", "blocks": [6, 2], "euler_step": 9 / 2},
    {"name": "B7-1_ES4.5", "blocks": [7, 1], "euler_step": 9 / 2},
    {"name": "B8-0_ES4.5", "blocks": [8, 0], "euler_step": 9 / 2},
    # Two residuals, ES= 1
    {"name": "B0-8_ES1", "blocks": [0, 8], "euler_step": 1},
    {"name": "B1-7_ES1", "blocks": [1, 7], "euler_step": 1},
    {"name": "B2-6_ES1", "blocks": [2, 6], "euler_step": 1},
    {"name": "B3-5_ES1", "blocks": [3, 5], "euler_step": 1},
    {"name": "B4-4_ES1", "blocks": [4, 4], "euler_step": 1},
    {"name": "B5-3_ES1", "blocks": [5, 3], "euler_step": 1},
    {"name": "B6-2_ES1", "blocks": [6, 2], "euler_step": 1},
    {"name": "B7-1_ES1", "blocks": [7, 1], "euler_step": 1},
    {"name": "B8-0_ES1", "blocks": [8, 0], "euler_step": 1},
    # Ends + middle, varying step.
    {"name": "B0-4-8_ES4.5", "blocks": [0, 4, 8], "euler_step": 9 / 2},
    {"name": "B0-4-8_ES3", "blocks": [0, 4, 8], "euler_step": 9 / 3},
    {"name": "B0-4-8_ES2.25", "blocks": [0, 4, 8], "euler_step": 9 / 4},
    # Length-9 schedules at unit step.
    {"name": "B0-4-8x3_ES1", "blocks": [0, 4, 8, 0, 4, 8, 0, 4, 8], "euler_step": 1},
    {"name": "B0x2-2x2-4x2-6x2-8_ES1", "blocks": [0, 0, 2, 2, 4, 4, 6, 6, 8], "euler_step": 1},
    {"name": "B0x3-3x3-6x3_ES1", "blocks": [0, 0, 0, 3, 3, 3, 6, 6, 6], "euler_step": 1},
    {"name": "B0x4-4-8x4_ES1", "blocks": [0, 0, 0, 0, 4, 8, 8, 8, 8], "euler_step": 1},
    # All 9 residuals, refined Euler grid.
    {"name": "R2_ES0.5", "repeats": 2, "euler_step": 0.5},
    {"name": "R4_ES0.25", "repeats": 4, "euler_step": 0.25},
    {"name": "R10_ES0.1", "repeats": 10, "euler_step": 0.1},
    {"name": "R100_ES0.01", "repeats": 100, "euler_step": 0.01},
    # All 9 residuals, unit step.
    {"name": "R2_ES1", "repeats": 2, "euler_step": 1},
    {"name": "R4_ES1", "repeats": 4, "euler_step": 1},
    {"name": "R10_ES1", "repeats": 10, "euler_step": 1},
    {"name": "R100_ES1", "repeats": 100, "euler_step": 1},
]

# Active RK grid (what __main__ runs).
REPEATS = [1, 2, 4, 8, 16, 32, 64, 128]
METHODS = ["RK1", "RK2", "RK4"]
# "plain": θ(t)=θ_⌊t⌋; "bilinear": θ(t)=(1-α)θ_k + α θ_{k+1}; both with EU=1/R.
WEIGHT_INTERPOLATIONS = ["plain", "bilinear"]
EXPERIMENTS = [
    {
        "name": f"R{r}_ES{1 / r:g}_{m}_{wi}",
        "repeats": r,
        "euler_step": 1 / r,
        "method": m,
        "weight_interpolation": wi,
    }
    for r in REPEATS
    for m in METHODS
    for wi in WEIGHT_INTERPOLATIONS
]
# Extra: R10 ES=0.1 with all RKs; R10/R100 ES=1 Euler-only (no RK sweep).
EXPERIMENTS += [
    {
        "name": f"R10_ES0.1_{m}_{wi}",
        "repeats": 10,
        "euler_step": 0.1,
        "method": m,
        "weight_interpolation": wi,
    }
    for m in METHODS
    for wi in WEIGHT_INTERPOLATIONS
]
EXPERIMENTS += [
    {
        "name": f"R10_ES1_RK1_{wi}",
        "repeats": 10,
        "euler_step": 1,
        "method": "RK1",
        "weight_interpolation": wi,
    }
    for wi in WEIGHT_INTERPOLATIONS
]
EXPERIMENTS += [
    {
        "name": f"R100_ES1_RK1_{wi}",
        "repeats": 100,
        "euler_step": 1,
        "method": "RK1",
        "weight_interpolation": wi,
    }
    for wi in WEIGHT_INTERPOLATIONS
]


# CNX_SET=paper: only the cells the paper reports (Tab. r-ablation, App. B/E/F, the
# horizon-collapse numbers of Sec. 3.2), cheapest first. Resumable: one row per
# experiment is appended to results.csv as soon as it finishes.
_PAPER_R = [1, 2, 4, 10, 32, 128]
_BLOCK_OPS = (
    [{"name": f"B{b}_ES9", "blocks": [b], "euler_step": 9} for b in range(9)]
    + [{"name": f"B{b}_ES1", "blocks": [b], "euler_step": 1} for b in range(9)]
    + [{"name": f"B{a}-{b}_ES4.5", "blocks": [a, b], "euler_step": 4.5}
       for a, b in [(0, 8), (8, 0), (1, 7), (7, 1), (2, 6), (6, 2), (3, 5), (5, 3), (4, 4)]]
    + [e for e in OLD_EXPERIMENTS if e["name"].startswith("B0-4-8") or e["name"].startswith("B0x")]
)
PAPER_EXPERIMENTS = (
    _BLOCK_OPS
    + [{"name": f"R{r}_ES{1 / r:g}_{m}_plain", "repeats": r, "euler_step": 1 / r, "method": m,
        "weight_interpolation": "plain"} for m in ("RK1", "RK2", "RK4") for r in _PAPER_R if r <= 4]
    + [{"name": f"R{r}_ES{1 / r:g}_RK1_bilinear", "repeats": r, "euler_step": 1 / r, "method": "RK1",
        "weight_interpolation": "bilinear"} for r in (2, 4, 10)]
    + [{"name": f"R{r}_ES1_RK1_plain", "repeats": r, "euler_step": 1, "method": "RK1",
        "weight_interpolation": "plain"} for r in (3, 10)]
    + [{"name": f"R{r}_ES{1 / r:g}_RK1_plain", "repeats": r, "euler_step": 1 / r, "method": "RK1",
        "weight_interpolation": "plain"} for r in (10, 32)]
    + [{"name": f"R{r}_ES{1 / r:g}_{m}_plain", "repeats": r, "euler_step": 1 / r, "method": m,
        "weight_interpolation": "plain"} for m in ("RK2", "RK4") for r in (10, 32)]
    + [{"name": "R128_ES0.0078125_RK1_plain", "repeats": 128, "euler_step": 1 / 128, "method": "RK1",
        "weight_interpolation": "plain"},
       {"name": "R128_ES0.0078125_RK1_bilinear", "repeats": 128, "euler_step": 1 / 128, "method": "RK1",
        "weight_interpolation": "bilinear"},
       {"name": "R100_ES1_RK1_plain", "repeats": 100, "euler_step": 1, "method": "RK1",
        "weight_interpolation": "plain"},
       {"name": "R128_ES0.0078125_RK2_plain", "repeats": 128, "euler_step": 1 / 128, "method": "RK2",
        "weight_interpolation": "plain"},
       {"name": "R128_ES0.0078125_RK4_plain", "repeats": 128, "euler_step": 1 / 128, "method": "RK4",
        "weight_interpolation": "plain"}]
)


# CNX_SET=seed: refinement curves only (Euler and RK4, plain), for the second checkpoint
# pair of the robustness appendix.
SEED_EXPERIMENTS = [
    {"name": f"R{r}_ES{1 / r:g}_{m}_plain", "repeats": r, "euler_step": 1 / r, "method": m,
     "weight_interpolation": "plain"} for m in ("RK1", "RK4") for r in _PAPER_R
]
EXPERIMENT_SETS = {"paper": PAPER_EXPERIMENTS, "seed": SEED_EXPERIMENTS}
_STAGES = {"RK1": 1, "RK2": 2, "RK4": 4}


def experiment_cost(spec: dict) -> float:
    """Relative GPU cost: stage-3 block evaluations plus ~0.7 for the rest of the net."""
    n = len(spec["blocks"]) if "blocks" in spec else 9 * spec.get("repeats", 1)
    return 0.7 + n * _STAGES[spec.get("method", "RK1")] / 9


def shard(todo: list[dict], index: int, count: int) -> list[dict]:
    """Greedy longest-first split so that every shard has about the same total cost."""
    loads = [0.0] * count
    mine = []
    for spec in sorted(todo, key=experiment_cost, reverse=True):
        k = min(range(count), key=loads.__getitem__)
        loads[k] += experiment_cost(spec)
        if k == index:
            mine.append(spec)
    return sorted(mine, key=experiment_cost)  # cheap first inside a shard


def resolve_blocks(spec: dict, n_blocks: int) -> list[int]:
    if "blocks" in spec and "repeats" in spec:
        raise ValueError("Specify either blocks or repeats, not both")
    if "blocks" in spec:
        return list(spec["blocks"])
    repeats = spec.get("repeats", 1)
    return [i for i in range(n_blocks) for _ in range(repeats)]


def experiment_name(spec: dict, blocks: list[int]) -> str:
    if spec.get("name"):
        return spec["name"]
    es = spec["euler_step"]
    method = spec.get("method", "RK1")
    wi = spec.get("weight_interpolation", "plain")
    if "repeats" in spec:
        return f"R{spec['repeats']}_ES{es:g}_{method}_{wi}"
    return f"B{'-'.join(map(str, blocks))}_ES{es:g}_{method}_{wi}".replace("/", "div")


def load_interpoled_convnext(checkpoint: Path) -> InterpoledConvNextV1:
    model = InterpoledConvNextV1()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
    print(f"Loaded {checkpoint}" + (f" (epoch {epoch})" if epoch is not None else ""))
    return model


def apply_experiment(model: InterpoledConvNextV1, spec: dict) -> tuple[list[int], str]:
    n_blocks = model.depths[2]
    blocks = resolve_blocks(spec, n_blocks)
    euler_step = spec["euler_step"]
    method = spec.get("method", "RK1")
    wi = spec.get("weight_interpolation", "plain")
    model.set_schedule(blocks, euler_step, method=method, weight_interpolation=wi)
    name = experiment_name(spec, blocks)
    print(
        f"\n=== {name} ===\n"
        f"stage3 schedule: {','.join(map(str, blocks))},{n_blocks},{n_blocks + 1}  "
        f"(euler_step={euler_step:g}, method={method}, weight_interpolation={wi})"
    )
    return blocks, name


def last_metric(history, name: str) -> float:
    return float(history.get(name).compute_last())


def next_results_csv(output_path: Path) -> Path:
    candidate = output_path / "results.csv"
    if not candidate.exists():
        return candidate
    n = 2
    while True:
        candidate = output_path / f"results{n}.csv"
        if not candidate.exists():
            return candidate
        n += 1


def merge_shards() -> Path:
    """Fold results_shard*.csv into results.csv (one row per experiment name)."""
    csv_path = OUTPUT_PATH / "results.csv"
    parts = [csv_path] + sorted(OUTPUT_PATH.glob("results_shard*.csv"))
    frames = [pd.read_csv(p) for p in parts if p.is_file()]
    if frames:
        df = pd.concat(frames).drop_duplicates("name", keep="last")
        df.to_csv(csv_path, index=False)
        print(f"merged {len(df)} rows -> {csv_path}")
    return csv_path


def run_paper_set() -> None:
    """Resumable CNX_SET=paper|seed sweep.

    ``CNX_ONLY=name1,name2`` restricts it; ``CNX_SHARD=i/n`` runs the i-th of n
    cost-balanced shards (one per GPU) and writes results_shard{i}.csv, folded into
    results.csv by ``CNX_MERGE=1``.
    """
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CNX_MERGE") == "1":
        merge_shards()
        return
    experiments = EXPERIMENT_SETS[os.environ.get("CNX_SET", "paper")]
    done = set()
    for p in [OUTPUT_PATH / "results.csv", *OUTPUT_PATH.glob("results_shard*.csv")]:
        if p.is_file():
            done |= set(pd.read_csv(p)["name"])
    only = {n for n in os.environ.get("CNX_ONLY", "").split(",") if n}
    todo = [e for e in experiments if e["name"] not in done and (not only or e["name"] in only)]
    csv_path = OUTPUT_PATH / "results.csv"
    spec_shard = os.environ.get("CNX_SHARD")
    if spec_shard:
        i, n = map(int, spec_shard.split("/"))
        todo = shard(todo, i, n)
        csv_path = OUTPUT_PATH / f"results_shard{i}.csv"
    cost = sum(map(experiment_cost, todo))
    print(f"checkpoint={CHECKPOINT}\nout={csv_path}\n{len(done)} done, {len(todo)} to run, "
          f"cost {cost:.0f} (R=1 Euler = {experiment_cost({'repeats': 1}):.1f})")
    model = load_interpoled_convnext(CHECKPOINT)
    for spec in todo:
        blocks, name = apply_experiment(model, spec)
        history = validate(model=model, batch_size=BATCH_SIZE, output_path=OUTPUT_PATH / name)
        row = {
            "name": name,
            "repeats": spec.get("repeats"),
            "blocks": ",".join(map(str, blocks)),
            "euler_step": spec["euler_step"],
            "method": spec.get("method", "RK1"),
            "weight_interpolation": spec.get("weight_interpolation", "plain"),
            "top1acc": last_metric(history, "top1acc"),
            "loss": last_metric(history, "loss"),
        }
        pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not csv_path.is_file(), index=False)
        print(f"[done] {name}: top1={row['top1acc']:.5f}", flush=True)


if __name__ == "__main__" and os.environ.get("CNX_SET") in EXPERIMENT_SETS:
    run_paper_set()
    sys.exit(0)

if __name__ == "__main__":
    results2 = OUTPUT_PATH / "results2.csv"
    if results2.exists():
        print(f"Skip: {results2} already exists")
        sys.exit(0)

    model = load_interpoled_convnext(CHECKPOINT)
    results = []
    for spec in EXPERIMENTS:
        blocks, name = apply_experiment(model, spec)
        history = validate(
            model=model,
            batch_size=BATCH_SIZE,
            output_path=OUTPUT_PATH / name,
        )
        results.append({
            "name": name,
            "repeats": spec.get("repeats"),
            "blocks": ",".join(map(str, blocks)),
            "euler_step": spec["euler_step"],
            "method": spec.get("method", "RK1"),
            "weight_interpolation": spec.get("weight_interpolation", "plain"),
            "top1acc": last_metric(history, "top1acc"),
            "loss": last_metric(history, "loss"),
        })

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    csv_path = next_results_csv(OUTPUT_PATH)
    pd.DataFrame(results).to_csv(csv_path, index=False)

    print("\n=== summary ===")
    print(f"{'name':<36} {'wi':<10} {'method':<6} {'euler':>8} {'top1':>10} {'loss':>10}")
    for row in results:
        print(
            f"{row['name']:<36} {row['weight_interpolation']:<10} {row['method']:<6} "
            f"{row['euler_step']:>8g} {row['top1acc']:>10.5f} {row['loss']:>10.6f}"
        )
    print(f"\nSaved {len(results)} rows to {csv_path}")
