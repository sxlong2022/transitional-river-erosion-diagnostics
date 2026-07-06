"""Fig 8 — Representative remote-sensing examples of reach-scale morphodynamic regimes.

Three rows showing Landsat-derived geomorphic maps (Water, Sandbar, and Riparian NDVI)
for characteristic geomorphic events in each study reach:
  (a) Yellowstone River: gradual lateral migration (2005 vs 2020)
  (b) Ucayali River: neck cutoff event (2010 vs 2013)
  (c) Yellow River (Gaocun-Sunkou): engineering suppression (2005) vs threshold breach (2013)

Usage:
    conda activate riverpiv
    python publication_figures/plot_fig8_channel_imagery.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_figures.figure_utils import setup_style, COLORS, save_fig, DOUBLE_COL_WIDTH

setup_style()

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = Path(__file__).resolve().parents[1] / "data" / "GEOTIFFS"

# ── Panel definitions ─────────────────────────────────────────────────────────
PANELS = {
    # Row 1: Yellowstone migration (2005 vs 2020)
    "yellowstone_2005": {
        "reach": "Yellowstone", "year": 2005, "bbox": [-106.35, 46.25, -106.27, 46.31],
        "col_label": "Yellowstone River: 2005", "row_label": "Natural Transitional\n(Yellowstone)",
        "panel_letter": "(a)"
    },
    "yellowstone_2020": {
        "reach": "Yellowstone", "year": 2020, "bbox": [-106.35, 46.25, -106.27, 46.31],
        "col_label": "Yellowstone River: 2020", "row_label": "",
        "panel_letter": ""
    },
    # Row 2: Ucayali cutoff (2010 vs 2013)
    "ucayali_2010": {
        "reach": "Ucayali", "year": 2010, "bbox": [-74.565, -8.29, -74.525, -8.25],
        "col_label": "Ucayali River: 2010 (Pre-cutoff)", "row_label": "Actively Meandering\n(Ucayali)",
        "panel_letter": "(b)"
    },
    "ucayali_2013": {
        "reach": "Ucayali", "year": 2013, "bbox": [-74.565, -8.29, -74.525, -8.25],
        "col_label": "Ucayali River: 2013 (Post-cutoff)", "row_label": "",
        "panel_letter": ""
    },
    # Row 3: Gaocun breach (2005 vs 2013)
    "gaocun_2005": {
        "reach": "Gaocun-Sunkou", "year": 2005, "bbox": [115.65, 35.75, 115.75, 35.85],
        "col_label": "Yellow River: 2005 (Suppressed)", "row_label": "Engineered Transitional\n(Yellow River)",
        "panel_letter": "(c)"
    },
    "gaocun_2013": {
        "reach": "Gaocun-Sunkou", "year": 2013, "bbox": [115.65, 35.75, 115.75, 35.85],
        "col_label": "Yellow River: 2013 (Threshold breach)", "row_label": "",
        "panel_letter": ""
    }
}

ORDER = [
    ("yellowstone_2005", "yellowstone_2020"),
    ("ucayali_2010", "ucayali_2013"),
    ("gaocun_2005", "gaocun_2013")
]

# ── Load and construct map array ──────────────────────────────────────────────

def build_thematic_map(reach: str, year: int, bbox: list[float]) -> tuple[np.ndarray, list[float]]:
    """Load water, active channel and NDVI to construct a high-contrast RGB geomorphic map."""
    west, south, east, north = bbox
    tif_w = DATA_DIR / reach / f"{reach}_{year}_water.tif"
    tif_a = DATA_DIR / reach / f"{reach}_{year}_active_channel.tif"
    tif_n = DATA_DIR / reach / f"{reach}_{year}_NDVI.tif"
    
    with rasterio.open(tif_w) as w_src, rasterio.open(tif_a) as a_src, rasterio.open(tif_n) as n_src:
        window = from_bounds(west, south, east, north, w_src.transform)
        w = w_src.read(1, window=window)
        a = a_src.read(1, window=window)
        n = n_src.read(1, window=window)
        
    # Reconstruct RGB
    # Map NDVI to a soft Greens colormap for the background (floodplain)
    # Clip NDVI to [0.1, 0.8] and normalize to [0, 1]
    ndvi_clip = np.clip(n, 0.1, 0.8)
    ndvi_norm = (ndvi_clip - 0.1) / (0.8 - 0.1)
    ndvi_norm[np.isnan(ndvi_norm)] = 0.0
    
    # Use YlGn colormap for vegetation cover
    cmap = plt.cm.YlGn
    rgb = cmap(ndvi_norm)[:, :, :3]
    
    # Overwrite active channel sandbar (active_channel == 1 and water == 0)
    # Sandy gold color: RGB (235, 209, 153) -> [0.92, 0.82, 0.60]
    is_bar = (a == 1) & (w == 0)
    rgb[is_bar] = [0.92, 0.82, 0.60]
    
    # Overwrite water channel (water == 1)
    # Channel blue: RGB (46, 125, 184) -> [0.18, 0.49, 0.72]
    is_water = (w == 1)
    rgb[is_water] = [0.18, 0.49, 0.72]
    
    return rgb, a

def add_scalebar(ax, lon0: float, lat0: float, km: float, color: str = "black", fontsize: float = 8) -> None:
    """Draw a clean black scale bar on data coordinates."""
    deg_per_km = 1.0 / (111.32 * np.cos(np.radians(lat0)))
    bar_deg = km * deg_per_km
    extent_y = ax.get_ylim()[1] - ax.get_ylim()[0]
    tick_h = 0.012 * extent_y
    
    # Draw horizontal bar
    ax.plot([lon0, lon0 + bar_deg], [lat0, lat0], color=color, lw=2.0, solid_capstyle="butt", zorder=15)
    # Draw vertical ticks
    for x in [lon0, lon0 + bar_deg]:
        ax.plot([x, x], [lat0 - tick_h, lat0 + tick_h], color=color, lw=1.2, zorder=15)
    # Text label
    ax.text(lon0 + bar_deg / 2, lat0 + tick_h * 1.8, f"{km} km", ha="center", va="bottom",
            color=color, fontsize=fontsize, fontweight="bold", zorder=16,
            path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")])

# ── Plot Figure ───────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 1.15))
gs = GridSpec(3, 2, figure=fig, wspace=0.10, hspace=0.18,
             width_ratios=[1, 1], height_ratios=[1, 1, 1])

# Scale bar configurations for each row [km, lon_offset, lat_offset from bottom-left]
SCALE_BARS = {
    "ucayali": (1.0, 0.003, 0.003),
    "yellowstone": (2.0, 0.005, 0.004),
    "gaocun": (3.0, 0.005, 0.006)
}

for row_idx, (k1, k2) in enumerate(ORDER):
    for col_idx, key in enumerate([k1, k2]):
        info = PANELS[key]
        ax = fig.add_subplot(gs[row_idx, col_idx])
        bbox = info["bbox"]
        west, south, east, north = bbox
        
        # Load and build geomorphic classified map
        rgb, a = build_thematic_map(info["reach"], info["year"], bbox)
        
        # Plot RGB array
        ax.imshow(rgb, extent=[west, east, south, north], origin="upper", aspect="auto", zorder=1)
        
        # Overlay active channel boundary contour
        ax.contour(a, levels=[0.5], colors=["#333333"], linewidths=[1.2], linestyles=["--"],
                   extent=[west, east, south, north], origin="upper", zorder=5)
        
        # Title/Column Label
        ax.set_title(info["col_label"], fontsize=9, pad=5)
        if col_idx == 0 and info["panel_letter"]:
            ax.text(-0.15, 1.02, info["panel_letter"], transform=ax.transAxes,
                    fontsize=12, color="black", ha="right", va="bottom", zorder=12)
        
        # Row Label (only on first column)
        if col_idx == 0:
            ax.set_ylabel(info["row_label"], fontsize=10, labelpad=15)
        # Add scale bar
        row_key = "ucayali" if "ucayali" in key else ("yellowstone" if "yellowstone" in key else "gaocun")
        sb_km, dx, dy = SCALE_BARS[row_key]
        if row_key == "gaocun":
            deg_per_km = 1.0 / (111.32 * np.cos(np.radians(south + dy)))
            bar_deg = sb_km * deg_per_km
            lon0 = east - dx - bar_deg
            add_scalebar(ax, lon0, south + dy, sb_km)
        else:
            add_scalebar(ax, west + dx, south + dy, sb_km)
        
        # Format axes
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("black")

# ── Draw horizontal dashed lines between rows ─────────────────────────────────
# The GridSpec rows are spaced out. We can draw horizontal lines in figure space.
# Line 1 is between Row 1 and Row 2. Line 2 is between Row 2 and Row 3.
fig.add_artist(plt.Line2D([0.05, 0.95], [0.63, 0.63], color="gray", linestyle="--", linewidth=0.8, zorder=10))
fig.add_artist(plt.Line2D([0.05, 0.95], [0.36, 0.36], color="gray", linestyle="--", linewidth=0.8, zorder=10))

# ── Add a unified Legend at the bottom ────────────────────────────────────────
# Create a dummy axis at the bottom for the legend
ax_leg = fig.add_axes([0.1, 0.05, 0.8, 0.03])
ax_leg.axis("off")

leg_handles = [
    mpatches.Patch(facecolor="#2e7db8", edgecolor="none", label="Water Channel"),
    mpatches.Patch(facecolor="#ebd199", edgecolor="none", label="Exposed Sandbar"),
    mpatches.Patch(facecolor=plt.cm.YlGn(0.85), edgecolor="none", label="Dense Forest (High NDVI)"),
    mpatches.Patch(facecolor=plt.cm.YlGn(0.15), edgecolor="none", label="Low Vegetation / Bare Soil (Low NDVI)"),
    mpatches.Patch(facecolor="none", edgecolor="#333333", linestyle="--", linewidth=1.2, label="Active Channel Boundary")
]

ax_leg.legend(
    handles=leg_handles, loc="center", ncol=3, fontsize=9,
    frameon=True, edgecolor="black", facecolor="white", framealpha=1.0
)

fig.subplots_adjust(bottom=0.10)

# ── Save ──────────────────────────────────────────────────────────────────────
save_fig(fig, "fig08_channel_imagery")
print("Saved fig08_channel_imagery.pdf and .png")
plt.close(fig)
