"""Fig 3 — Core dU-migration coupling evaluation.

This figure replaces the old linear regression scatter plots with the
new multi-scalar diagnostic framework:
(a) DCI (AUC) indicating lack of directional predictability at pixel scale.
(b) SCI (Median) indicating preserved spatial coherence at bend scale.

Usage:
    python publication_figures/plot_fig3_coupling.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from publication_figures.figure_utils import setup_style, COLORS, save_fig, DOUBLE_COL_WIDTH

setup_style()

REACHES = ["Yellowstone", "Ucayali", "Gaocun-Sunkou"]
REACH_LABELS = {
    "Yellowstone": "Yellowstone\n(Natural, Gravel)",
    "Ucayali": "Ucayali\n(Natural, Free)",
    "Gaocun-Sunkou": "Yellow River\n(Engineered)"
}
REACH_COLORS = {
    "Yellowstone": COLORS["blue"],
    "Ucayali": COLORS["vermilion"],
    "Gaocun-Sunkou": COLORS["green"],
}

def plot_panel_a_dci(ax: plt.Axes, df: pd.DataFrame) -> None:
    x = np.arange(len(REACHES))
    width = 0.45
    dci_vals = []
    
    for r in REACHES:
        row = df[df["reach"] == r].iloc[0]
        dci_vals.append(row["auc_dci"])

    ax.bar(x, dci_vals, width, label="DCI (AUC)", 
           color=[REACH_COLORS[r] for r in REACHES], edgecolor="black", linewidth=1.0, alpha=0.85)

    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2, alpha=0.7, zorder=0)
    ax.text(-0.3, 0.519, "Random guess\n(AUC=0.5)", color="red", fontsize=8, alpha=0.8, ha="left", va="top")
    ax.set_xticks(x)
    ax.set_xticklabels([REACH_LABELS[r] for r in REACHES], fontsize=9)
    ax.set_ylabel("Directional Consistency Index (DCI)")
    ax.set_title("(a) Pixel-scale predictability", loc="left", fontsize=10)
    ax.set_ylim(0.40, 0.60)

def plot_panel_b_sci(ax: plt.Axes, df: pd.DataFrame) -> None:
    x = np.arange(len(REACHES))
    width = 0.45
    sci_vals = []
    
    for r in REACHES:
        row = df[df["reach"] == r].iloc[0]
        sci_vals.append(row["sci_median"])

    ax.bar(x, sci_vals, width, label="SCI (Median)", 
           color=[REACH_COLORS[r] for r in REACHES], edgecolor="black", hatch="////", linewidth=1.0, alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([REACH_LABELS[r] for r in REACHES], fontsize=9)
    ax.set_ylabel("Spatial Coherence Index (SCI)")
    ax.set_title("(b) Bend-scale spatial coherence", loc="left", fontsize=10)
    ax.set_ylim(0, 0.5)

def main() -> None:
    metrics_file = _PROJECT_ROOT / "results" / "EDA" / "cross_reach" / "coupling_v2_metrics.csv"
    if not metrics_file.exists():
        print(f"Error: {metrics_file} not found.")
        sys.exit(1)
        
    df = pd.read_csv(metrics_file)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 0.45))
    
    plot_panel_a_dci(axes[0], df)
    plot_panel_b_sci(axes[1], df)
    
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig03_coupling")
    plt.close(fig)
    print("Done: fig03_coupling")

if __name__ == "__main__":
    main()