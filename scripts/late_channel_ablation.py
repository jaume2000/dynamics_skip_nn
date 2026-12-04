#!/usr/bin/env python3
"""Ablate the dominant stage-3 channels at the stage-3 exit (full ImageNet validation).

For each model of the current PAIR (utils/checkpoints.py), channels are ranked on the 500
images of the N500 suite (seed 0) by their mean per-image energy sum_{H,W} x_c^2 at the
stage-3 exit (after the last residual, before the LayerNorm + downsample). Then the
validation top-1 / loss are measured with one channel replaced, at that point only, by
  * zero, or
  * its per-position mean over the 500 images (keeps the LayerNorm statistics roughly),
for the main massive channel (rank 1), the second channel (rank 2, e.g. the late
channel 11 of untied seed 0) and N random channels (zero only, controls).

Writes <pair root>/late_channel_ablation/{ranking.csv, results.csv} (resumable) and the
four top-ranked channels of each model to <pair root>/dominant_channels.json, the list
that every probe removes (utils/checkpoints.py).

    PAIR=s0 python scripts/late_channel_ablation.py
    PAIR=s0 python scripts/late_channel_ablation.py --rank-only   # json only, no validation
    PAIR=legacy python scripts/late_channel_ablation.py --models untied
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.feature_map_explorer as fme  # noqa: E402
from data.imagenet import ImageNetDataset  # noqa: E402
from data.transforms.transforms import build_val_transforms  # noqa: E402
from scripts.convnext_interpolation import last_metric  # noqa: E402
from scripts.validate import validate  # noqa: E402
from utils.checkpoints import outputs_root  # noqa: E402

KEYS = {"untied": "convnext", "tied": "convnext_shared"}


def exit_module(kind: str, model: torch.nn.Module) -> torch.nn.Module:
    """LayerNorm that opens the stage-3 tail; its input is the stage-3 exit state."""
    if kind == "tied":
        return model.tail[0]
    return model.stage3[model.depths[2]]


class Patch:
    """Forward pre-hook replacing one channel of the stage-3 exit."""

    def __init__(self) -> None:
        self.channel: int | None = None
        self.value: torch.Tensor | None = None  # (H, W) or None for zero

    def __call__(self, module, args):
        if self.channel is None:
            return None
        x = args[0].clone()
        x[:, self.channel] = 0.0 if self.value is None else self.value.to(x)
        return (x,)


@torch.no_grad()
def rank_channels(kind: str, model, ds, idx, device, bs: int = 32):
    seen = []
    hook = exit_module(kind, model).register_forward_pre_hook(lambda m, a: seen.append(a[0].detach()))
    energy, total, s = None, None, None
    for i in range(0, len(idx), bs):
        x = torch.stack([ds[int(j)][0] for j in idx[i : i + bs]]).to(device)
        seen.clear()
        model(x)
        z = seen[0].double()
        e = z.pow(2).sum(dim=(2, 3))  # (B, C)
        energy = e.sum(0) if energy is None else energy + e.sum(0)
        total = z.sum(0) if total is None else total + z.sum(0)
    hook.remove()
    n = len(idx)
    mean_e = (energy / n).cpu()
    order = torch.argsort(mean_e, descending=True)
    share = mean_e / mean_e.sum()
    share_wo_main = mean_e / (mean_e.sum() - mean_e[order[0]])
    return order.tolist(), share, share_wo_main, (total / n).float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["untied", "tied"], choices=list(KEYS))
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank-only", action="store_true",
                    help="only rank the channels and write dominant_channels.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = outputs_root() / "late_channel_ablation"
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "results.csv"
    done = set()
    if csv.is_file():
        d = pd.read_csv(csv)
        done = set(zip(d["model"], d["condition"], d["channel"]))
    ds = ImageNetDataset(split="validation", transforms=build_val_transforms())
    labels = ds.ds.data.column("label").to_pylist()
    idx = fme.sample_one_per_class(labels, 500, 0)

    for kind in args.models:
        model = fme.load_interpoled_model(KEYS[kind]).to(device).eval()
        order, share, share_wo, mean_map = rank_channels(kind, model, ds, idx, device)
        main_c, second = order[0], order[1]
        rank_rows = [{"model": kind, "rank": r + 1, "channel": c, "share": float(share[c]),
                      "share_without_main": float(share_wo[c]) if r else float("nan")}
                     for r, c in enumerate(order[:10])]
        rank_csv = out / "ranking.csv"
        prev = pd.read_csv(rank_csv) if rank_csv.is_file() else pd.DataFrame()
        if len(prev):
            prev = prev[prev["model"] != kind]
        pd.concat([prev, pd.DataFrame(rank_rows)]).to_csv(rank_csv, index=False)
        print(f"{kind}: main ch {main_c}, second ch {second} "
              f"({float(share_wo[second]):.1%} of exit energy without the main channel)")
        # The fixed channel list every probe removes (utils.checkpoints.dominant_channels).
        dom_json = outputs_root() / "dominant_channels.json"
        dom = json.loads(dom_json.read_text()) if dom_json.is_file() else {}
        dom[KEYS[kind]] = [int(c) for c in order[:4]]
        dom_json.write_text(json.dumps(dom, indent=1))
        if args.rank_only:
            del model
            continue

        rng = np.random.default_rng(args.seed)
        pool = [c for c in range(len(order)) if c not in (main_c, second)]
        randoms = sorted(int(c) for c in rng.choice(pool, size=args.n_random, replace=False))
        conds = [("baseline", -1, None), ("zero_main", main_c, None), ("mean_main", main_c, "mean"),
                 ("zero_second", second, None), ("mean_second", second, "mean")]
        conds += [("zero_random", c, None) for c in randoms]

        patch = Patch()
        handle = exit_module(kind, model).register_forward_pre_hook(patch)
        for cond, ch, mode in conds:
            if (kind, cond, ch) in done:
                continue
            patch.channel = None if ch < 0 else ch
            patch.value = mean_map[ch] if mode == "mean" else None
            hist = validate(model, batch_size=args.batch_size, output_path=out / f"{kind}_{cond}_{ch}")
            row = {"model": kind, "condition": cond, "channel": ch,
                   "rank": order.index(ch) + 1 if ch >= 0 else 0,
                   "top1": 100 * last_metric(hist, "top1acc"), "loss": last_metric(hist, "loss")}
            pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.is_file(), index=False)
            print(f"[{kind}] {cond} ch{ch}: top1 {row['top1']:.2f} loss {row['loss']:.4f}", flush=True)
        handle.remove()
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
