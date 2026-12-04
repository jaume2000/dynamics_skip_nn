"""Which trained ConvNeXt pair the stage-3 probes analyse.

Every probe script resolves its untied / weight-tied checkpoints and its output root
through this module, so one environment variable switches the whole pipeline:

    PAIR=s0      (default) untied convnextv1_matched_seed0  + tied shared_convnextv1_imagenet
                 outputs under outputs/pair_s0/
    PAIR=s1      untied convnextv1_matched_seed1  + tied shared_convnextv1_matched_seed1
                 outputs under outputs/pair_s1/
    PAIR=legacy  untied convnextv1_imagenet (LR 5e-4)  + tied shared_convnextv1_imagenet
                 outputs under outputs/ (the pre-November-2026 results, left untouched)

The s0 tied checkpoint is the same as the legacy one, so outputs/pair_s0/ reuses its
tied results through symlinks (scripts/link_tied_outputs.py).

All untied and tied runs of s0 / s1 share the matched recipe (peak LR 1e-3,
warmup 10, cosine to 1e-7, batch 1024); see paper App. A.

Explicit overrides still win: CONVNEXT_CHECKPOINT, SHARED_CONVNEXT_CHECKPOINT and
FEATURE_MAP_ROOT keep their old meaning. PROBE_OUTPUTS_BASE moves the whole output tree
(e.g. $WORK/probes on Leonardo, where $HOME is small).

IGNORE_TOP_K (default 1) is the number of dominant stage-3 channels removed from the
geometry metrics. The paper's main-text protocol is k=2 (the massive channel and the
second-largest one), written under <pair root>/top2/ (probe_root()); k=1 removes only
the massive channel and is the comparison in the appendix on second runs (app:seeds).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PAIRS: dict[str, dict[str, str]] = {
    "s0": {
        "untied": "convnextv1_matched_seed0",
        "tied": "shared_convnextv1_imagenet",
        "out": "pair_s0",
    },
    "s1": {
        "untied": "convnextv1_matched_seed1",
        "tied": "shared_convnextv1_matched_seed1",
        "out": "pair_s1",
    },
    "legacy": {
        "untied": "convnextv1_imagenet",
        "tied": "shared_convnextv1_imagenet",
        "out": "",
    },
}


def pair_name() -> str:
    name = os.environ.get("PAIR", "s0").strip() or "s0"
    if name not in PAIRS:
        raise ValueError(f"PAIR must be one of {sorted(PAIRS)} (got {name!r})")
    return name


def _ckpt(experiment: str) -> Path:
    return REPO_ROOT / "outputs" / experiment / "weights" / "last.pth"


def untied_checkpoint() -> Path:
    override = os.environ.get("CONVNEXT_CHECKPOINT")
    return Path(override) if override else _ckpt(PAIRS[pair_name()]["untied"])


def tied_checkpoint() -> Path:
    override = os.environ.get("SHARED_CONVNEXT_CHECKPOINT")
    return Path(override) if override else _ckpt(PAIRS[pair_name()]["tied"])


# Xavier gain whose mean relative step rho matches the trained untied stage (App. D),
# measured with scripts/random_init_convergence.py. Override with G_STAR_UNTIED.
G_STAR_UNTIED = {
    # rho with only the massive channel removed (IGNORE_TOP_K=1, appendix numbers)
    1: {"s0": 1.55, "s1": 1.55, "legacy": 1.35},
    # paper protocol, two dominant channels removed: trained rho(s0)=0.54 -> g*=1.35 (rho 0.56)
    2: {"s0": 1.35, "s1": 1.35, "legacy": 1.35},
}


def g_star_untied() -> float:
    """Env G_STAR_UNTIED > <probe root>/random_init_convergence/gstar.json > table above."""
    override = os.environ.get("G_STAR_UNTIED")
    if override:
        return float(override)
    path = probe_root() / "random_init_convergence" / "gstar.json"
    if path.is_file():
        import json

        return float(json.loads(path.read_text())["g_star"])
    return G_STAR_UNTIED[min(ignore_top_k(), 2)][pair_name()]


def rand_tag() -> str:
    """Run-name stem of the matched-strength random untied stage, e.g. ``rand_g1.35``."""
    return f"rand_g{g_star_untied():g}"


def outputs_base() -> Path:
    base = os.environ.get("PROBE_OUTPUTS_BASE")
    return Path(base).expanduser() if base else REPO_ROOT / "outputs"


def outputs_root() -> Path:
    """Root for probe outputs of the current pair (outputs/ itself for legacy)."""
    sub = PAIRS[pair_name()]["out"]
    return outputs_base() / sub if sub else outputs_base()


def ignore_top_k() -> int:
    return int(os.environ.get("IGNORE_TOP_K", "1"))


def dominant_channels(model_key: str) -> list[int] | None:
    """The IGNORE_TOP_K dominant stage-3 channels of ``model_key`` ("convnext" untied,
    "convnext_shared" tied), ranked once per checkpoint by mean per-image energy at the
    stage-3 exit (scripts/late_channel_ablation.py -> <pair root>/dominant_channels.json).
    Every probe removes the same channels; None means "detect" (random stages, old runs)."""
    import json

    path = outputs_root() / "dominant_channels.json"
    if not path.is_file():
        return None
    ranked = json.loads(path.read_text()).get(model_key)
    return ranked[: ignore_top_k()] if ranked else None


def probe_root() -> Path:
    """Root of the Gram / transport / kinematics outputs for the current IGNORE_TOP_K."""
    k = ignore_top_k()
    return outputs_root() if k == 1 else outputs_root() / f"top{k}"


def describe() -> str:
    return (
        f"PAIR={pair_name()} untied={untied_checkpoint()} tied={tied_checkpoint()} "
        f"out={outputs_root()} ignore_top_k={ignore_top_k()}"
    )
