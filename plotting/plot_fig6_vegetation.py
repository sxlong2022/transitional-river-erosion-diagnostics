"""Fig 6 — Vegetation modulation of bank erosion.

(a) Riparian NDVI time series comparison across three reaches.
(b) Median bankline migration rate by NDVI bins, revealing how vegetation 
    suppresses or alters the magnitude of erosion.

Usage:
    python publication_figures/plot_fig6_vegetation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from publication_figures.figure_utils import setup_style, COLORS, save_fig, DOUBLE_COL_WIDTH
from src.bank_erosion.ndvi_vegetation import compute_ndvi_points

setup_style()

# ── Reach configuration ──────────────────────────────────────
REACHES = ["Yellowstone", "Ucayali", "Gaocun-Sunkou"]
REACH_LABELS_SHORT = {
    "Yellowstone": "Yellowstone",
    "Ucayali": "Ucayali",
    "Gaocun-Sunkou": "Yellow River",
}
REACH_COLORS = {
    "Yellowstone": COLORS["blue"],
    "Ucayali": COLORS["vermilion"],
    "Gaocun-Sunkou": COLORS["green"],
}
REACH_MARKERS = {
    "Yellowstone": "o",
    "Ucayali": "s",
    "Gaocun-Sunkou": "^",
}


def _panel_a_timeseries(ax: plt.Axes) -> None:
    """Panel (a): Riparian NDVI time series from summary CSV."""
    csv_path = _PROJECT_ROOT / "results" / "EDA" / "cross_reach" / "ext4_ndvi_reach_summary.csv"
    df = pd.read_csv(csv_path)

    for site in REACHES:
        sub = df[df["reach"] == site].sort_values("year")
        if sub.empty:
            continue
        ax.plot(sub["year"], sub["ndvi_riparian"],
                marker=REACH_MARKERS[site], ms=3, linewidth=1.2,
                color=REACH_COLORS[site], label=REACH_LABELS_SHORT[site])
        ax.fill_between(
            sub["year"],
            sub["ndvi_riparian"] - sub["ndvi_std"],
            sub["ndvi_riparian"] + sub["ndvi_std"],
            alpha=0.10, color=REACH_COLORS[site],
        )

    ax.set_xlabel("Year")
    ax.set_ylabel("Riparian NDVI")
    ax.set_title("(a) NDVI time series", loc="left", fontsize=10)
    ax.set_xlim(1999, 2026)
    
    # Pad y-axis to make room for legend at the top
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + (ymax - ymin) * 0.25)
    
    import matplotlib.patheffects as pe
    leg = ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    for text in leg.get_texts():
        text.set_path_effects([pe.withStroke(linewidth=2.5, foreground='white')])


def _panel_b_migration_modulation(ax: plt.Axes) -> None:
    """Panel (b): Median migration rate by NDVI bins (outer banks)."""
    ndvi_bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    bin_labels = [f"{lo:.1f}\u2013{hi:.1f}" for lo, hi in ndvi_bins]

    for site in REACHES:
        csv_path = (_PROJECT_ROOT / "results" / "banklines" / site
                    / f"{site}_subchannel_dynamics.csv")
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)

        # Sample NDVI
        ndvi_dir = _PROJECT_ROOT / "data" / "GEOTIFFS" / site
        if ndvi_dir.exists() and list(ndvi_dir.glob("*_NDVI.tif")):
            df = compute_ndvi_points(df, ndvi_dir, site)
        else:
            continue

        # Filter: C>0, valid columns
        mask = (
            (df["link_C"] > 0)
            & df["ndvi_val"].notna()
            & df["migration_rate"].notna()
        )
        sub = df.loc[mask]
        if len(sub) < 30:
            continue

        med_values = []
        for lo, hi in ndvi_bins:
            bin_mask = (sub["ndvi_val"] >= lo) & (sub["ndvi_val"] < hi)
            bin_data = sub.loc[bin_mask]
            if len(bin_data) < 10:
                med_values.append(np.nan)
                continue
            
            med_m = bin_data["migration_rate"].abs().median()
            med_values.append(med_m)

        print(f"{site} medians by bin: {med_values}")
        ax.plot(range(len(ndvi_bins)), med_values,
                marker=REACH_MARKERS[site], color=REACH_COLORS[site],
                markersize=5, linewidth=1.5, label=REACH_LABELS_SHORT[site])

    ax.set_xticks(range(len(ndvi_bins)))
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("NDVI range")
    ax.set_ylabel("Median migration rate (m/yr)")
    ax.set_title("(b) Migration suppression by NDVI", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 0.36))

    _panel_a_timeseries(axes[0])
    _panel_b_migration_modulation(axes[1])

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig06_vegetation")
    plt.close(fig)
    print("Done: fig06_vegetation")


if __name__ == "__main__":
    main()