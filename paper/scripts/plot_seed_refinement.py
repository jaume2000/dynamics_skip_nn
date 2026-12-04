#!/usr/bin/env python3
"""Refinement curves of both runs per arm, as the change from the native network.

Delta top-1(R) = top-1(Euler, R) - top-1(R=1), full ImageNet validation, horizon kept
(Delta t = 1/R; weight-tied: 9R applications of the shared block). One panel per arm, so
arm identity never depends on colour; runs differ by line style and marker.

Sources:
  untied run 1  outputs/pair_s0/convnext_interpolation/results.csv
  untied run 2  outputs/pair_s1/convnext_interpolation/results.csv
  tied run 1    outputs/sharedConvnextAblation/results.csv
  tied run 2    outputs/pair_s1/sharedConvnextAblation/results.csv

    python paper/scripts/plot_seed_refinement.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
FIG = ROOT / "paper" / "figures" / "seed_refinement"
UNTIED, TIED = "#2F5FA6", "#7B2D8E"
R_GRID = [1, 2, 4, 10, 32, 128]
TIED_D = {9: 1, 18: 2, 32: 32 / 9, 64: 64 / 9, 128: 128 / 9, 1024: 1024 / 9}


def untied_curve(csv: Path, method: str) -> pd.Series:
    d = pd.read_csv(csv)
    d = d[(d["method"] == method) & (d.get("weight_interpolation", "plain") == "plain")]
    d = d[(d["repeats"] * d["euler_step"] - 1).abs() < 1e-9]
    d = d[d["repeats"].isin(R_GRID)]
    return d.set_index("repeats")["top1acc"].sort_index() * 100


def tied_curve(csv: Path, method: str) -> pd.Series:
    d = pd.read_csv(csv)
    d = d[(d["method"] == method) & ((d["T"] - 9).abs() < 1e-6) & d["depth"].isin(TIED_D)]
    s = d.set_index("depth")["top1acc"].sort_index() * 100
    s.index = [TIED_D[int(k)] for k in s.index]
    return s


def main() -> None:
    runs = {
        "untied": [("run 1", untied_curve(OUT / "pair_s0/convnext_interpolation/results.csv", "RK1")),
                   ("run 2", untied_curve(OUT / "pair_s1/convnext_interpolation/results.csv", "RK1"))],
        "tied": [("run 1", tied_curve(OUT / "sharedConvnextAblation/results.csv", "RK1")),
                 ("run 2", tied_curve(OUT / "pair_s1/sharedConvnextAblation/results.csv", "RK1"))],
    }
    styles = [dict(ls="-", marker="o"), dict(ls="--", marker="s")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for ax, (arm, color, title) in zip(
        axes, [("untied", UNTIED, "Untied ConvNeXt-T"), ("tied", TIED, "Weight-tied stage 3")]
    ):
        for (label, s), st in zip(runs[arm], styles):
            delta = s - s.iloc[0]
            ax.plot(delta.index, delta.values, color=color, lw=2, ms=4.5, label=label,
                    mec="white", mew=0.8, **st)
            print(f"{arm} {label}: R=1 {s.iloc[0]:.2f}, Delta at R=128 {delta.iloc[-1]:+.2f}")
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks(R_GRID)
        ax.set_xticklabels([str(r) for r in R_GRID])
        ax.set_xlabel(r"$R$ (repetitions; $\Delta t{=}1/R$)", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="0.92", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    axes[0].set_ylabel(r"$\Delta$ top-1 vs. $R{=}1$ (pp)", fontsize=8)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIG.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {FIG}.pdf/.png")


if __name__ == "__main__":
    main()
