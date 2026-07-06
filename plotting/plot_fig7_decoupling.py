"""Fig 7 — Quantile Sensitivity and Correlation.

(a) Quantile Sensitivity (Beta_q) for 50th, 75th, and 90th percentiles.
(b) Quantile Correlation (Rho_q) for the same percentiles.

This replaces the old DI_k and temporal k plots.
Usage:
    python publication_figures/plot_fig7_decoupling.py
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
    "Yellowstone": "Yellowstone",
    "Ucayali": "Ucayali",
    "Gaocun-Sunkou": "Yellow River"
}
REACH_COLORS = {
    "Yellowstone": COLORS["blue"],
    "Ucayali": COLORS["vermilion"],
    "Gaocun-Sunkou": COLORS["green"],
}

QUANTILES = ["q50", "q75", "q90"]
QUANTILE_LABELS = ["Median (50th)", "High (75th)", "Extreme (90th)"]

def _plot_grouped_bars(ax: plt.Axes, df: pd.DataFrame, metric_suffix: str, ylabel: str, title: str) -> None:
    x = np.arange(len(QUANTILES))
    width = 0.25
    multiplier = 0
    
    for reach in REACHES:
        row = df[df["reach"] == reach].iloc[0]
        vals = [row[f"{q}_{metric_suffix}"] for q in QUANTILES]
        
        offset = width * multiplier - width
        ax.bar(x + offset, vals, width, label=REACH_LABELS[reach],
               color=REACH_COLORS[reach], edgecolor="black", linewidth=0.8, alpha=0.85)
        multiplier += 1
        
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(QUANTILE_LABELS, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="best", frameon=False)

def main() -> None:
    metrics_file = _PROJECT_ROOT / "results" / "EDA" / "cross_reach" / "coupling_v2_metrics.csv"
    if not metrics_file.exists():
        print(f"Error: {metrics_file} not found.")
        sys.exit(1)
        
    df = pd.read_csv(metrics_file)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 0.45))
    
    _plot_grouped_bars(axes[0], df, "beta", r"Quantile sensitivity ($\beta_q$)", "(a) Sensitivity to forcing")
    _plot_grouped_bars(axes[1], df, "rho", r"Quantile correlation ($\rho_q$)", "(b) Correlation strength")
    
    # Adjust y-limits for beta to handle Ucayali's extreme -2.5 value better, maybe symlog or just let it scale
    # But let's just let matplotlib scale it.
    
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig07_decoupling")
    plt.close(fig)
    print("Done: fig07_decoupling")

if __name__ == "__main__":
    main()