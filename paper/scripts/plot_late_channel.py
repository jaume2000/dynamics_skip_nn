#!/usr/bin/env python3
"""Phase portraits of stage-3 channels without the main massive channel.

For each model, every channel is one trajectory over T=9 (R=100, Δt=0.01, mean over the
500 images of the N500 suite): x-axis its value, y-axis its velocity h = f(x).
  Top row:    spatial means (mean_{H,W} x_c, mean_{H,W} h_c), as in App. G.
  Bottom row: spatial RMS   (rms_{H,W} x_c,  rms_{H,W} h_c), which does not cancel when a
              channel changes sign across positions.
The main massive channel (largest RMS at t=9) is removed from both rows; the largest
remaining channel at t=9 is highlighted, with its block-8 segment (t in [8, 9]) in red.

Columns: weight-tied, untied ConvNeXt-T (earlier LR-5e-4 run), untied seed 0, untied
seed 1 (when outputs/pair_s1 exists).

    python paper/scripts/plot_late_channel.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
FIG = ROOT / "paper" / "figures" / "late_channel_phase"

RUNS = [
    ("Weight-tied", OUT / "featureMaps/convnext_shared_D900_ES0.01_N500"),
    ("Untied, earlier run (LR $5{\\times}10^{-4}$)", OUT / "featureMaps_interpoled/convnext_R100_ES0.01_N500"),
    ("Untied, seed 0", OUT / "pair_s0/featureMaps_interpoled/convnext_R100_ES0.01_N500"),
    ("Untied, seed 1", OUT / "pair_s1/featureMaps_interpoled/convnext_R100_ES0.01_N500"),
]
TIED_S1 = ("Weight-tied, seed 1", OUT / "pair_s1/featureMaps/convnext_shared_D900_ES0.01_N500")


def load(run_dir: Path) -> dict[str, np.ndarray]:
    m = torch.load(run_dir / "mean_maps.pt", weights_only=False, mmap=True)
    x = m["mean_x"].float().flatten(2)  # (D+1, C, HW)
    h = m["mean_h"].float().flatten(2)
    return {
        "mx": x.mean(-1).numpy(), "mh": h.mean(-1).numpy(),
        "rx": x.pow(2).mean(-1).sqrt().numpy(), "rh": h.pow(2).mean(-1).sqrt().numpy(),
    }


def panel(ax, vx, vh, main: int, late: int, t: np.ndarray, title: str | None, xlabel: str, ylabel: str):
    keep = [c for c in range(vx.shape[1]) if c not in (main, late)]
    for c in keep:
        ax.plot(vx[:, c], vh[:, c], color="0.75", lw=0.4, alpha=0.6, zorder=1)
    blk8 = t >= 8.0
    ax.plot(vx[~blk8, late], vh[~blk8, late], color="#E69F00", lw=1.6, zorder=3,
            label=f"ch {late}, $t<8$")
    ax.plot(vx[blk8, late], vh[blk8, late], color="#C0392B", lw=2.0, zorder=4,
            label=f"ch {late}, block 8 ($t\\in[8,9]$)")
    ax.scatter(vx[-1, late], vh[-1, late], color="#C0392B", s=18, zorder=5)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.axvline(0, color="0.5", lw=0.5)
    if title:
        ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="best", frameon=False)


def main() -> None:
    runs = [(n, p) for n, p in RUNS if (p / "mean_maps.pt").is_file()]
    if (TIED_S1[1] / "mean_maps.pt").is_file():
        runs.insert(1, TIED_S1)
    fig, axes = plt.subplots(2, len(runs), figsize=(3.3 * len(runs), 6.2), squeeze=False)
    for j, (name, path) in enumerate(runs):
        d = load(path)
        t = np.linspace(0.0, 9.0, d["rx"].shape[0])
        main_ch = int(d["rx"][-1].argmax())
        rest = d["rx"][-1].copy()
        rest[main_ch] = -np.inf
        late = int(rest.argmax())
        med = float(np.median(d["rx"][-1]))
        ratio8 = d["rx"][800, late] / np.median(d["rx"][800])
        print(f"{name}: main ch {main_ch}; largest other ch {late} = "
              f"{d['rx'][-1, late] / med:.1f}x median at t=9, {ratio8:.1f}x at t=8")
        panel(axes[0, j], d["mx"], d["mh"], main_ch, late, t,
              f"{name}\n(main massive ch {main_ch} removed)",
              r"mean$_{H,W}(x_c)$", r"mean$_{H,W}(h_c)$")
        panel(axes[1, j], d["rx"], d["rh"], main_ch, late, t, None,
              r"rms$_{H,W}(x_c)$", r"rms$_{H,W}(h_c)$")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIG.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {FIG}.pdf/.png")


if __name__ == "__main__":
    main()


def massive_phase(run_dir: Path, title: str, out: Path) -> None:
    """App. G portrait: all channels (mean_{H,W} x, mean_{H,W} h), main channel in red."""
    d = load(run_dir)
    main_ch = int(d["rx"][-1].argmax())
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for c in range(d["mx"].shape[1]):
        if c != main_ch:
            ax.plot(d["mx"][:, c], d["mh"][:, c], color="0.7", lw=0.4, alpha=0.6)
    ax.plot(d["mx"][:, main_ch], d["mh"][:, main_ch], color="#C0392B", lw=1.4, label=f"ch {main_ch}")
    ax.scatter(d["mx"][-1, main_ch], d["mh"][-1, main_ch], color="#C0392B", s=14, zorder=5)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.axvline(0, color="0.5", lw=0.5)
    ax.set_xlabel(r"mean$_{H,W}(x_c)$", fontsize=8)
    ax.set_ylabel(r"mean$_{H,W}(h_c)$", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    massive_phase(RUNS[2][1], "Untied ConvNeXt-T (first run), $R{=}100$",
                  ROOT / "paper" / "figures" / "massive_phase_convnext.png")
