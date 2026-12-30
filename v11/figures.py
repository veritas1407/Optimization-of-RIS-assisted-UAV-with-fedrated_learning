"""Charts for the documentation: python -m v11.figures"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                      # noqa: E402

ROOT = Path(__file__).parent.parent
INK, SOFT, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"
ROWS = [("panel 1 m", "Panel, 1 m"), ("panel 2 m", "Panel, 2 m"), ("box, 1 antenna", "Storage box, 1 antenna"),
        ("box, 64 antennas", "Storage box, 64 antennas"), ("one more drone", "One more drone"), ("wired receiver", "Wired receiver"),
        None, ("panels only", "Panels only"), ("boxes only", "Storage boxes only"), ("best mix", "Best mix")]


def installations():
    R = json.loads((ROOT / "results_v11/installations.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True, facecolor="white")
    y = np.arange(len(ROWS))[::-1]
    for ax, band in zip(axs, ("3.5 GHz", "28 GHz")):
        T = R[band]["ray traced"]
        for j, r in zip(y, ROWS):
            if r is None:
                continue
            m, lo, hi = T[r[0]]["more_collected_points"]
            ax.barh(j, m, height=.52, color=BLUE)
            ax.plot([lo, hi], [j, j], color=INK, lw=1.2)
            ax.text(max(hi, m) + .5, j, f"+{m:.1f}", va="center", color=INK, fontsize=9)
        ax.set_title(f"{band} (without: {T['nothing']['collected_percent']:.0f} % collected)", loc="left", color=INK, fontsize=10)
        ax.set_yticks([j for j, r in zip(y, ROWS) if r], [r[1] for r in ROWS if r], color=INK, fontsize=9)
        ax.set_xlabel("More data collected, percentage points", color=SOFT, fontsize=9)
        ax.set_xlim(0, 28)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=SOFT)
        ax.tick_params(axis="y", labelcolor=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].text(-.02, y[6], "for a budget of 8:", transform=axs[0].get_yaxis_transform(), ha="right", va="center", color=SOFT, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "media/v11/installations.png", dpi=180)


if __name__ == "__main__":
    installations()
