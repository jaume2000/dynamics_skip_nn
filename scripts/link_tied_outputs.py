#!/usr/bin/env python3
"""Reuse the weight-tied probe outputs of outputs/ inside outputs/pair_s0/.

PAIR=s0 analyses the same tied checkpoint as the legacy results
(outputs/shared_convnextv1_imagenet), so its tied integrations are identical and need
not be recomputed. This script only creates symlinks (never overwrites or deletes):

    outputs/pair_s0/featureMaps                     -> ../featureMaps (tied runs only)
    outputs/pair_s0/undo_audit/{states,micro}_{shared,rand}_*   (random stages: no checkpoint)
    outputs/pair_s0/transport_coherence/progress_{shared,rand}_*
    outputs/pair_s0/pooled_dynamics/shared_*
    outputs/pair_s0/trajectory_pca/convnext_shared_*
    outputs/pair_s0/prefix_s4_head_acc_shared_R20
    outputs/pair_s0/featureMaps_interpoled/<swin|resnet50|resnet101>_*  (torchvision)

Usage (from repo root):
    python scripts/link_tied_outputs.py
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs"
DST = SRC / "pair_s0"

PATTERNS = {
    ".": ["featureMaps", "prefix_s4_head_acc_shared_R20", "sharedConvnextAblation"],
    "undo_audit": ["states_shared_*", "micro_shared_*", "states_rand_*", "micro_rand_*"],
    "transport_coherence": ["progress_shared_*", "progress_rand_*"],
    "pooled_dynamics": ["shared_*"],
    "trajectory_pca": ["convnext_shared_*"],
    "featureMaps_interpoled": ["swin_*", "resnet50_*", "resnet101_*"],
}


def link(src: Path, dst: Path) -> str:
    if dst.is_symlink() or dst.exists():
        return "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(os.path.relpath(src, dst.parent))
    return "linked"


def main() -> None:
    for sub, globs in PATTERNS.items():
        for g in globs:
            for src in sorted((SRC / sub).glob(g)):
                print(f"{link(src, DST / sub / src.name):7s} {DST / sub / src.name}")


if __name__ == "__main__":
    main()
