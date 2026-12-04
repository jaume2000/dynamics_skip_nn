#!/usr/bin/env python3
"""Pick the Xavier gain g* whose random untied stage matches the trained rho (App. D).

Reads the trained untied mean relative step rho from
<pair root>/random_init_convergence/trained_rho.csv (stage ``rho`` of
scripts/run_pair_probes.sh), scans random untied stages over a gain grid with
scripts/random_init_convergence.py, interpolates rho(g) linearly and writes
<pair root>/random_init_convergence/gstar.json. utils.checkpoints.g_star_untied() then
uses that value (rounded to 0.05, as in the paper) for every later stage.

    PAIR=s1 python scripts/select_gstar.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.checkpoints import outputs_root  # noqa: E402

GAINS = [round(g, 2) for g in np.arange(1.20, 2.01, 0.05)]


def main() -> None:
    out = outputs_root() / "random_init_convergence"
    trained = pd.read_csv(out / "trained_rho.csv")
    rho_t = float(trained.loc[trained["model"] == "blocks", "step_ratio"].iloc[0])
    scan = out / "gstar_scan.csv"
    if not scan.is_file():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/random_init_convergence.py"), "--models", "blocks",
             "--no-trained", "--gains", *map(str, GAINS), "--out", str(scan)],
            check=True,
        )
    df = pd.read_csv(scan)
    rows = df[(df["solver"] == "Euler") & (df["R"] == 1)].sort_values("gain")
    g, rho = rows["gain"].to_numpy(float), rows["step_ratio"].to_numpy(float)
    g_star = float(np.interp(rho_t, rho, g))
    g_round = round(round(g_star / 0.05) * 0.05, 2)
    res = {"rho_trained": rho_t, "g_star_interp": g_star, "g_star": g_round,
           "rho_at_g_star": float(np.interp(g_round, g, rho))}
    (out / "gstar.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
