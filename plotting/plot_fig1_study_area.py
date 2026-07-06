"""Fig 1 — Study area map: global overview + three reach panels.

Layout (2 rows):
    Row 1: (a) Global Robinson overview — full width, prominent
    Row 2: (b) Yellowstone  |  (c) Ucayali  |  (d) Yellow River

Each reach panel has:
    - ESRI World Imagery satellite basemap
    - Colored border matching global-map star
    - Scale bar (bottom-right), north arrow (top-right), flow arrow
    - Gridlines with labels

Run:
    conda activate riverpiv
    python publication_figures/plot_fig1_study_area.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── project imports ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_figures.figure_utils import setup_style, COLORS, save_fig, DOUBLE_COL_WIDTH
from src.config import REACHES

setup_style()

# ══════════════════════════════════════════════════════════════
#  REACH DEFINITIONS
# ══════════════════════════════════════════════════════════════

reach_info = {
    "Yellowstone": {
        "bbox": REACHES["Yellowstone"]["bbox"],
        "label": "Yellowstone River, USA",
        "panel_label": "(b)",
        "color": COLORS["blue"],
        "center": (-106.26, 46.34),
        "scalebar_km": 20,
        "display_bbox": [-106.7, 46.15, -105.8, 46.5],  # match new bbox
        "xticks": [-106.6, -106.2, -105.8],
        "yticks": [46.2, 46.3, 46.4, 46.5],
        "enhance": {"brightness": 1.20, "contrast": 1.45},
        "endpoints": REACHES["Yellowstone"]["endpoints"],
    },
    "Ucayali": {
        "bbox": REACHES["Ucayali"]["bbox"],  # use config bbox = tif download extent
        "label": "Ucayali River, Peru",
        "panel_label": "(c)",
        "color": COLORS["vermilion"],
        "center": (-74.5, -8.575),
        "scalebar_km": 20,
        "display_bbox": [-74.85, -8.90, -74.20, -8.25],
        "xticks": [-74.8, -74.6, -74.4, -74.2],
        "yticks": [-8.8, -8.6, -8.4],
        "endpoints": REACHES["Ucayali"]["endpoints"],
    },
    "Gaocun-Sunkou": {
        "bbox": REACHES["Gaocun-Sunkou"]["bbox"],
        "label": "Yellow River, China",
        "panel_label": "(d)",
        "color": COLORS["green"],
        "center": (115.5, 35.65),
        "scalebar_km": 50,
        "xticks": [115.0, 115.5, 116.0],
        "yticks": [35.4, 35.6, 35.8, 36.0],
        "enhance": {"brightness": 1.1, "contrast": 1.25},
        "endpoints": REACHES["Gaocun-Sunkou"]["endpoints"],
    },
}

PANEL_ORDER = ["Yellowstone", "Ucayali", "Gaocun-Sunkou"]
ESRI_CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "cache" / "esri_world_imagery"



# ══════════════════════════════════════════════════════════════
#  HELPER: scale bar
# ══════════════════════════════════════════════════════════════

def add_scalebar(ax, lon0: float, lat0: float, km: float, color: str = "k"):
    """Draw a simple scale bar on a PlateCarree axis.

    Parameters
    ----------
    ax : GeoAxes
    lon0, lat0 : bottom-left corner of bar (in degrees)
    km : length of bar in km
    color : bar color
    """
    deg_per_km = 1.0 / (111.32 * np.cos(np.radians(lat0)))
    bar_deg = km * deg_per_km
    proj = ccrs.PlateCarree()
    ax.plot([lon0, lon0 + bar_deg], [lat0, lat0],
            color=color, linewidth=2.0, transform=proj, zorder=10,
            solid_capstyle="butt")
    # end ticks
    tick_h = 0.012 * (ax.get_extent()[3] - ax.get_extent()[2])
    for x in [lon0, lon0 + bar_deg]:
        ax.plot([x, x], [lat0 - tick_h, lat0 + tick_h],
                color=color, linewidth=1.2, transform=proj, zorder=10)
    ax.text(lon0 + bar_deg / 2, lat0 + tick_h * 1.8,
            f"{km} km", transform=proj, fontsize=6.5,
            ha="center", va="bottom", color=color, zorder=10)


def _fetch_esri_tile(ax, cache_dir: Path, fetch_bbox: list | None = None,
                     brightness: float = 1.0, contrast: float = 1.0) -> None:
    """Download & show ESRI World Imagery tile. Optionally enhance brightness/contrast."""
    if fetch_bbox is not None:
        xmin, xmax = fetch_bbox[0], fetch_bbox[2]
        ymin, ymax = fetch_bbox[1], fetch_bbox[3]
    else:
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
    width_px = 3000
    aspect = (xmax - xmin) / max(ymax - ymin, 1e-6)
    height_px = int(np.clip(round(width_px / max(aspect, 1e-6)), 800, 3800))
    url = (
        "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
        f"?bbox={xmin},{ymin},{xmax},{ymax}"
        f"&bboxSR=4326&imageSR=4326"
        f"&size={width_px},{height_px}"
        "&format=png32&f=image"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(url.encode()).hexdigest()
    cache_path = cache_dir / f"{key}.png"
    if not cache_path.exists():
        for _attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36",
                    "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
                    "Referer": "https://services.arcgisonline.com/"
                })
                with urllib.request.urlopen(req, timeout=60) as resp:
                    cache_path.write_bytes(resp.read())
                break
            except Exception as e:
                print(f"Warning: Failed to fetch tile (attempt {_attempt+1}/3): {e}")
                if _attempt == 2:
                    raise
                import time; time.sleep(5)
    img = mpimg.imread(str(cache_path))
    # Image enhancement: adjust brightness and contrast
    if contrast != 1.0 or brightness != 1.0:
        img = img.astype(np.float32)
        if img.max() > 1.0:
            img /= 255.0
        img = 0.5 + contrast * (img - 0.5) + (brightness - 1.0) * 0.3
        img = np.clip(img, 0.0, 1.0)
    ax.imshow(img, extent=(xmin, xmax, ymin, ymax), origin="upper", zorder=1)


# ══════════════════════════════════════════════════════════════
#  FIGURE
# ══════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 1.1))
gs = GridSpec(3, 2, figure=fig,
             height_ratios=[0.32, 0.28, 0.40],
             wspace=0.18, hspace=0.18)

# ── (a) Global overview (Robinson) ────────────────────────────
ax_globe = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
ax_globe.set_global()
ax_globe.add_feature(cfeature.LAND, facecolor="#EDEDED", edgecolor="none")
ax_globe.add_feature(cfeature.OCEAN, facecolor="#DAE8F5", edgecolor="none")
ax_globe.add_feature(cfeature.COASTLINE, linewidth=0.35, color="#555555")
ax_globe.add_feature(cfeature.BORDERS, linewidth=0.15, color="#AAAAAA", linestyle=":")
ax_globe.spines["geo"].set_linewidth(0.5)

proj_pc = ccrs.PlateCarree()

# Plot reach locations with stars + text labels
label_offsets = {
    "Yellowstone": (-6, -14),     # offset in points
    "Ucayali":     (-6, -14),
    "Gaocun-Sunkou": (8, 18),
}
for key in PANEL_ORDER:
    info = reach_info[key]
    lon, lat = info["center"]
    ax_globe.plot(lon, lat, marker="*", markersize=13, color=info["color"],
                  transform=proj_pc, zorder=5,
                  markeredgecolor="white", markeredgewidth=0.6)
    dx, dy = label_offsets[key]
    ax_globe.annotate(
        info["label"], xy=(lon, lat), xycoords=proj_pc._as_mpl_transform(ax_globe),
        xytext=(dx, dy), textcoords="offset points",
        fontsize=7, fontweight="bold", color=info["color"],
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                  edgecolor="none", alpha=0.85),
    )

ax_globe.text(0.01, 0.98, "(a)", transform=ax_globe.transAxes,
              fontsize=8, va="top", ha="left")

# ── (b)(c)(d) Reach panels ────────────────────────────────────
for col_idx, key in enumerate(PANEL_ORDER):
    info = reach_info[key]
    bbox = info["bbox"]
    # Use display_bbox if cropping requested, otherwise full bbox
    dbbox = info.get("display_bbox", bbox)
    extent = [dbbox[0], dbbox[2], dbbox[1], dbbox[3]]
    if key == "Yellowstone":
        ax = fig.add_subplot(gs[1, :], projection=proj_pc)
    elif key == "Ucayali":
        ax = fig.add_subplot(gs[2, 0], projection=proj_pc)
    else:
        ax = fig.add_subplot(gs[2, 1], projection=proj_pc)
    ax.set_extent(extent, crs=proj_pc)
    enh = info.get("enhance", {})
    _fetch_esri_tile(ax, ESRI_CACHE_DIR, fetch_bbox=bbox,
                     brightness=enh.get("brightness", 1.0),
                     contrast=enh.get("contrast", 1.0))

    # Colored border on the axes to match the global-map star
    for spine in ax.spines.values():
        spine.set_edgecolor(info["color"])
        spine.set_linewidth(1.6)

    # Gridlines — only leftmost panel gets y-labels
    gl = ax.gridlines(draw_labels=True, linewidth=0.25, color="grey",
                      alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = True  # show latitude on all panels
    
    def lat_fmt(v, pos):
        hemi = 'N' if v >= 0 else 'S'
        return f"{abs(v):.1f}°{hemi}"
        
    def lon_fmt(v, pos):
        hemi = 'E' if v >= 0 else 'W'
        return f"{abs(v):.1f}°{hemi}"
        
    gl.xformatter = mticker.FuncFormatter(lon_fmt)
    gl.yformatter = mticker.FuncFormatter(lat_fmt)
    
    gl.xlabel_style = {"size": 6.5, "color": "black"}
    gl.ylabel_style = {"size": 6.5, "color": "black"}
    
    # Move labels closer to axis
    gl.xpadding = 2
    gl.ypadding = 2

    # Explicit tick locations to avoid duplicates
    if "xticks" in info:
        gl.xlocator = mticker.FixedLocator(info["xticks"])
    if "yticks" in info:
        gl.ylocator = mticker.FixedLocator(info["yticks"])

    # Panel label + reach name
    ax.set_title(f"{info['panel_label']} {info['label']}", 
                 fontsize=7, loc="left", pad=4)

    # Scale bar — bottom-right position
    sb_km = info["scalebar_km"]
    deg_per_km = 1.0 / (111.32 * np.cos(np.radians((extent[2] + extent[3]) / 2)))
    bar_deg = sb_km * deg_per_km
    sb_lon_right = extent[1] - 0.08 * (extent[1] - extent[0])
    sb_lon_left = sb_lon_right - bar_deg
    sb_lat_bot  = extent[2] + 0.08 * (extent[3] - extent[2])
    add_scalebar(ax, sb_lon_left, sb_lat_bot, sb_km, color="white")
    for line in ax.lines[-3:]:
        line.set_path_effects([patheffects.withStroke(linewidth=3.0, foreground="black", alpha=0.85)])
    for text in ax.texts[-1:]:
        text.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground="black", alpha=0.85)])

    # North arrow — middle-right corner
    ax.text(0.93, 0.55, "N", transform=ax.transAxes, fontsize=7, fontweight="bold",
            ha="center", va="top", color="white", zorder=12,
            path_effects=[patheffects.withStroke(linewidth=2.0, foreground="black")])
    ax.annotate("", xy=(0.93, 0.53), xytext=(0.93, 0.38),
               xycoords=ax.transAxes, textcoords=ax.transAxes,
               arrowprops=dict(arrowstyle="->", color="white", lw=1.8,
                               mutation_scale=12),
        zorder=12)

    # Plot reach endpoints
    if "endpoints" in info:
        for pt_lon, pt_lat in info["endpoints"]:
            ax.plot(pt_lon, pt_lat, marker="o", markersize=4, color="white",
                    markeredgecolor="black", markeredgewidth=0.8,
                    transform=proj_pc, zorder=8)

# ── Flow direction arrows (small, in bottom-left corner) ─────
# angle in degrees: 0=E, 90=N, etc.
flow_angles = {
    "Yellowstone":   45,   # SW → NE
    "Ucayali":       90,   # S → N
    "Gaocun-Sunkou": 45,   # SW → NE
}
for col_idx, key in enumerate(PANEL_ORDER):
    ax = fig.axes[col_idx + 1]
    angle = flow_angles.get(key, 0)
    # Small arrow in axes coordinates, bottom-left area
    if key == "Gaocun-Sunkou":
        cx, cy = 0.15, 0.06  # move just below Gaocun station dot
    else:
        cx, cy = 0.12, 0.18  # center of arrow in bottom-left
    length = 0.06
    import math
    dx = length * math.cos(math.radians(angle))
    dy = length * math.sin(math.radians(angle))
    _pe = [patheffects.withStroke(linewidth=2.5, foreground="black", alpha=0.8)]
    ax.annotate(
        "", xy=(cx + dx, cy + dy), xytext=(cx - dx, cy - dy),
        xycoords=ax.transAxes, textcoords=ax.transAxes,
        arrowprops=dict(arrowstyle="->", color="cyan", lw=1.5, mutation_scale=10,
                        path_effects=_pe),
        zorder=12,
    )
# ── Save ──────────────────────────────────────────────────────
save_fig(fig, "fig01_study_area")
plt.close(fig)
print("Done: fig01_study_area (redesigned)")
