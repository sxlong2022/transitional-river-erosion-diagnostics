"""Fig 5 — Geomorphic amplification: BER and NDVI effects.

Bar-chart of mean Bar Exposure Ratio (BER) across three reaches.

Usage:
    python publication_figures/plot_fig5_amplification.py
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

from publication_figures.figure_utils import setup_style, COLORS, save_fig, SINGLE_COL_WIDTH
from src.bank_erosion.bend_aggregation import segment_bends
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

# ── BER values (from analysis, verified in PROGRESS.md) ──────
BER_MEAN = {
    "Yellowstone": 0.50,
    "Ucayali": 0.167,
    "Gaocun-Sunkou": 0.756,
}


def _load_dynamics_with_ndvi(site: str) -> pd.DataFrame:
    """Load subchannel dynamics + sample NDVI values."""
    csv_path = _PROJECT_ROOT / "results" / "banklines" / site / f"{site}_subchannel_dynamics.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    ndvi_dir = _PROJECT_ROOT / "data" / "GEOTIFFS" / site
    if ndvi_dir.exists() and list(ndvi_dir.glob("*_NDVI.tif")):
        df = compute_ndvi_points(df, ndvi_dir, site)
    else:
        df["ndvi_val"] = np.nan
    return df


def _panel_a_ber(ax: plt.Axes) -> None:
    """Panel (a): Bar chart of mean BER across reaches."""
    x = np.arange(len(REACHES))
    bars_vals = [BER_MEAN[s] for s in REACHES]
    bar_colors = [REACH_COLORS[s] for s in REACHES]

    bars = ax.bar(x, bars_vals, width=0.55, color=bar_colors,
                  edgecolor="black", linewidth=0.6, alpha=0.85)
    for i, v in enumerate(bars_vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([REACH_LABELS_SHORT[s] for s in REACHES], fontsize=9)
    ax.set_ylabel("Bar Exposure Ratio (BER)")
    ax.set_ylim(0, 1.0)
    # ax.set_title("Bar exposure", loc="left", fontsize=10)  # Removed per user request
    ax.axhline(0.5, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)


def _panel_b_ndvi(ax: plt.Axes) -> None:
    """Panel (b): NDVI vs |migration rate| binned medians per reach."""
    bins = np.linspace(0, 0.8, 9)

    for site in REACHES:
        df = _load_dynamics_with_ndvi(site)
        if df.empty:
            continue
        mask = df["ndvi_val"].notna() & df["migration_rate"].notna() & (df["ndvi_val"] > 0)
        sub = df.loc[mask].copy()
        if len(sub) < 30:
            continue

        # Scatter (faint background)
        ax.scatter(sub["ndvi_val"], sub["migration_rate"].abs(),
                   s=2, alpha=0.06, color=REACH_COLORS[site], rasterized=True)

        # Binned medians
        sub["ndvi_bin"] = pd.cut(sub["ndvi_val"], bins=bins)
        medians = sub.groupby("ndvi_bin", observed=True)["migration_rate"].apply(
            lambda x: x.abs().median()
        )
        bin_centers = [(iv.left + iv.right) / 2 for iv in medians.index]
        ax.plot(bin_centers, medians.values,
                marker=REACH_MARKERS[site], color=REACH_COLORS[site],
                markersize=5, linewidth=1.5, label=REACH_LABELS_SHORT[site])

    ax.set_xlabel("NDVI")
    ax.set_ylabel("|Migration rate| (m yr$^{-1}$)")
    ax.set_title("(b) NDVI vs. migration", loc="left", fontsize=10)
    ax.set_xlim(-0.02, 0.85)
    import matplotlib.patheffects as pe
    leg = ax.legend(fontsize=8, frameon=False, loc="upper right")
    for text in leg.get_texts():
        text.set_path_effects([pe.withStroke(linewidth=2.5, foreground='white')])


def main() -> None:
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH * 0.8, SINGLE_COL_WIDTH * 0.7))

    _panel_a_ber(ax)

    fig.tight_layout()
    save_fig(fig, "fig05_amplification")
    plt.close(fig)
    print("Done: fig05_amplification")


if __name__ == "__main__":
    main()
