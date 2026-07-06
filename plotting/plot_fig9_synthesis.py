"""Fig 9 — Four-quadrant conceptual model of Erosion Realization Regimes.

This script generates a 2D conceptual diagram with four regimes:
1. Direct Realization (Bottom-Left)
2. Naturally Filtered (Bottom-Right)
3. Anthropogenically Suppressed (Top-Right)
4. Externally Fixed Limit (Top-Left)

Points represent the three study reaches positioned based on their diagnostic metrics.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from publication_figures.figure_utils import setup_style, COLORS, save_fig, DOUBLE_COL_WIDTH

setup_style()

# ── Reach configuration ──────────────────────────────────────
REACHES = {
    "Yellowstone": {
        "label": "Yellowstone River\n(Direct Realization)",
        "x": 0.25,   # Low to medium natural resistance
        "y": 0.15,   # Low decoupling
        "color": COLORS["blue"],
        "marker": "o"
    },
    "Ucayali": {
        "label": "Ucayali River\n(Naturally Filtered)",
        "x": 0.75,   # High natural modulation (vegetation/bars)
        "y": 0.10,   # Low decoupling
        "color": COLORS["vermilion"],
        "marker": "s"
    },
    "Gaocun-Sunkou": {
        "label": "Lower Yellow River\n(Anthropogenically Suppressed)",
        "x": 0.85,   # High natural modulation (bars) + high decoupling
        "y": 0.90,   # High decoupling
        "color": COLORS["green"],
        "marker": "^"
    }
}


def main() -> None:
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH * 0.8, DOUBLE_COL_WIDTH * 0.6))

    # Define quadrant boundaries
    mid_x, mid_y = 0.5, 0.5
    
    # Add colored background patches for quadrants
    kwargs = dict(alpha=0.1, edgecolor="none", zorder=0)
    # Bottom-Left: Strong Coupling
    ax.add_patch(patches.Rectangle((0, 0), mid_x, mid_y, facecolor=COLORS["skyblue"], **kwargs))
    # Bottom-Right: Naturally Modulated
    ax.add_patch(patches.Rectangle((mid_x, 0), 1-mid_x, mid_y, facecolor=COLORS["yellow"], **kwargs))
    # Top-Right: Engineered Decoupling
    ax.add_patch(patches.Rectangle((mid_x, mid_y), 1-mid_x, 1-mid_y, facecolor=COLORS["purple"], **kwargs))
    # Top-Left: Fully Canalized
    ax.add_patch(patches.Rectangle((0, mid_y), mid_x, 1-mid_y, facecolor="grey", **kwargs))

    # Add dividing lines
    ax.axhline(mid_y, color="black", linestyle="--", linewidth=1.5, alpha=0.6, zorder=1)
    ax.axvline(mid_x, color="black", linestyle="--", linewidth=1.5, alpha=0.6, zorder=1)

    # Plot the reaches
    for site, data in REACHES.items():
        ax.scatter(data["x"], data["y"], color=data["color"], marker=data["marker"], 
                   s=150, edgecolor="black", linewidth=1.2, zorder=3, label=data["label"])

    # Annotate quadrants
    font_kw = dict(fontsize=10, alpha=0.8, ha="center", va="center", zorder=2)
    ax.text(0.25, 0.25, "Direct Realization\n(Unbuffered coupling)", color=COLORS["blue"], **font_kw)
    ax.text(0.75, 0.25, "Naturally Filtered\n(Bar/vegetation)", color=COLORS["orange"], **font_kw)
    ax.text(0.75, 0.75, "Anthropogenically Suppressed\n(Revetments/groins)", color=COLORS["purple"], **font_kw)
    ax.text(0.25, 0.75, "Externally Fixed Limit\n(Concrete-lined)", color="grey", **font_kw)

    # Axis styling
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Add arrows to axes
    ax.annotate('', xy=(1.05, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color='black', lw=1.5), annotation_clip=False)
    ax.annotate('', xy=(0, 1.05), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color='black', lw=1.5), annotation_clip=False)

    # Labels
    ax.set_xlabel("Intensity of natural modulation\n(bar & vegetation) $\\rightarrow$", fontsize=10, labelpad=10)
    ax.set_ylabel("Intensity of anthropogenic suppression\n(engineering constraints) $\\rightarrow$", fontsize=10, labelpad=10)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)

    # Legend
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3, 
        borderaxespad=0., fontsize=9, title="Study Reaches", title_fontsize=10,
        frameon=True, edgecolor="black", facecolor="white", framealpha=1
    )
    fig.subplots_adjust(bottom=0.15, right=0.95, left=0.05, top=0.80)

    save_fig(fig, "fig09_synthesis")
    plt.close(fig)
    print("Done: fig09_synthesis")


if __name__ == "__main__":
    main()
