"""Fig 4 — Spatial phase lag: violin + box plots across three reaches.

Main panel: centroid-based normalized phase lag (total_lag_cen_s)
for all bends and outer-bank bends.

Usage:
    python publication_figures/plot_fig4_phase_lag.py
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

from publication_figures.figure_utils import setup_style, COLORS, save_fig, DOUBLE_COL_WIDTH
from src.bank_erosion.bend_aggregation import segment_bends, aggregate_bend_metrics, compute_phase_lag_robust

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


def _load_bend_with_lag(site: str, min_pts: int = 4) -> pd.DataFrame:
    """Load dynamics, segment, aggregate, compute phase lag, merge."""
    csv_path = _PROJECT_ROOT / "results" / "banklines" / site / f"{site}_subchannel_dynamics.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df_seg = segment_bends(df, min_pts=2)
    df_bend = aggregate_bend_metrics(df_seg)
    df_lag = compute_phase_lag_robust(df_seg)

    lag_cols = [c for c in ["bend_id", "total_lag_cen_s", "total_lag_s", "is_outer_bank"]
                if c in df_lag.columns]
    if len(df_lag) > 0 and "bend_id" in lag_cols:
        df_bend = df_bend.merge(df_lag[lag_cols], on="bend_id", how="left")

    df_bend = df_bend[df_bend["n_pts"] >= min_pts].copy()
    return df_bend


def main() -> None:
    # Load all reach data
    all_data: dict[str, pd.DataFrame] = {}
    for site in REACHES:
        print(f"Loading {site}...")
        all_data[site] = _load_bend_with_lag(site)

    lag_col = "total_lag_cen_s"
    fallback = "total_lag_s"

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 0.38),
                              sharey=True)

    panel_configs = [
        ("All bends", lambda df: df),
        ("Outer-bank bends", lambda df: df[df["is_outer_bank"] == True] if "is_outer_bank" in df.columns else df),
    ]

    for ax_idx, (panel_title, filter_fn) in enumerate(panel_configs):
        ax = axes[ax_idx]
        data_list = []
        labels = []
        colors = []

        for site in REACHES:
            df = all_data.get(site, pd.DataFrame())
            if df.empty:
                continue
            df_f = filter_fn(df)
            col = lag_col if lag_col in df_f.columns else fallback
            if col not in df_f.columns:
                continue
            vals = df_f[col].dropna().values
            if len(vals) < 5:
                continue
            data_list.append(vals)
            labels.append(f"{REACH_LABELS_SHORT[site]}\n($n$={len(vals)})")
            colors.append(REACH_COLORS[site])

        if not data_list:
            ax.set_title(f"({chr(97 + ax_idx)}) {panel_title}", loc="left")
            continue

        positions = np.arange(1, len(data_list) + 1)

        # Violin
        parts = ax.violinplot(data_list, positions=positions,
                              showmeans=False, showmedians=False, showextrema=False)
        for pc, color in zip(parts["bodies"], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.25)

        # Box
        bp = ax.boxplot(data_list, positions=positions, widths=0.18, patch_artist=True,
                        showfliers=False,
                        medianprops=dict(color="black", linewidth=1.5))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        # Annotate median + mean
        for i, vals in enumerate(data_list):
            med = float(np.median(vals))
            mn = float(np.mean(vals))
            ax.plot(positions[i], mn, marker="D", color=colors[i], ms=5, zorder=5,
                    markeredgecolor="black", markeredgewidth=0.5)
            
            # Use a combined text box to prevent overlap between mean and median values
            text_str = f"Med: {med:.3f}\n$\\mu$: {mn:.3f}"
            y_pos = max(med, mn)
            ax.text(positions[i] + 0.25, y_pos, text_str, va="center", ha="left",
                    fontsize=7.5, color=colors[i],
                    bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', pad=1.5))
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"({chr(97 + ax_idx)}) {panel_title}", loc="left", fontsize=10)
        if ax_idx == 0:
            ax.set_ylabel("Normalized phase lag ($\\tilde{\\ell}_{\\mathrm{lag}}$)")
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig04_phase_lag")
    plt.close(fig)
    print("Done: fig04_phase_lag")


if __name__ == "__main__":
    main()
