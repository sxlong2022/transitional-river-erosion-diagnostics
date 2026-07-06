"""Fig 2 — Conceptual-methodology framework diagram.

Hybrid concept + workflow diagram showing the complete processing
pipeline from GEE data to multi-dimensional diagnostics.

Layout: flowchart with three vertical tracks
  Left track   : Remote sensing data + geometry extraction
  Center track : Physics-based computation (OS framework)
  Right track  : Diagnostic outputs

Run:
    conda activate riverpiv
    python publication_figures/plot_fig2_methodology.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_figures.figure_utils import setup_style, COLORS, save_fig, DOUBLE_COL_WIDTH

setup_style()

# ══════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════

def add_box(ax, xy, w, h, text, color="#FFFFFF", edgecolor="#333333",
            fontsize=7.0, lw=1.0, style="round,pad=0.1", alpha=1.0,
            textcolor="black", fontstyle="normal"):
    """Add a rounded box with centered text."""
    box = FancyBboxPatch(
        (xy[0] - w / 2, xy[1] - h / 2), w, h,
        boxstyle=style, facecolor=color, edgecolor=edgecolor,
        linewidth=lw, alpha=alpha, zorder=2,
    )
    ax.add_patch(box)
    ax.text(xy[0], xy[1], text, ha="center", va="center",
            fontsize=fontsize, color=textcolor, zorder=3,
            fontstyle=fontstyle, linespacing=1.3)


def add_arrow(ax, start, end, color="#555555", lw=1.2, style="->",
              connectionstyle="arc3,rad=0"):
    """Add a directed arrow between two points."""
    arrow = FancyArrowPatch(
        start, end, arrowstyle=style, color=color, linewidth=lw,
        connectionstyle=connectionstyle, zorder=1,
        mutation_scale=8,
    )
    ax.add_patch(arrow)


# ══════════════════════════════════════════════════════════════
#  FIGURE
# ══════════════════════════════════════════════════════════════

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(DOUBLE_COL_WIDTH * 0.72, DOUBLE_COL_WIDTH * 0.72 * 1.35))
fig.subplots_adjust(hspace=0.20, left=0.02, right=0.98, top=0.98, bottom=0.02)

# --- Subplot (a) Flowchart ---
ax.set_xlim(-1.5, 11.5)
ax.set_ylim(-0.5, 8.5)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("(a)", loc="left", fontsize=11)

# ── Column headers ───────────────────────────────────────────
hdr_y = 8.0
ax.text(1.5, hdr_y, "Data & Geometry", fontsize=9.0, fontweight="bold",
        ha="center", va="center", color=COLORS["blue"])
ax.text(5.5, hdr_y, "Physics-Based\nComputation", fontsize=9.0,
        fontweight="bold", ha="center", va="center", color=COLORS["vermilion"])
ax.text(9.5, hdr_y, "Diagnostic\nFramework", fontsize=9.0, fontweight="bold",
        ha="center", va="center", color=COLORS["green"])

# ── Track 1: Data & Geometry (left) ──────────────────────────
clr1 = "#D6EAF8"  # light blue
ec1 = COLORS["blue"]

add_box(ax, (1.5, 7.0), 3.5, 0.6,
        "GEE Landsat 5/7/8/9\n(water + active channel masks)",
        color=clr1, edgecolor=ec1)

add_box(ax, (1.5, 5.6), 3.5, 0.6,
        "RivGraph: sub-channel\nnetwork + centerline",
        color=clr1, edgecolor=ec1)

add_box(ax, (1.5, 4.2), 3.5, 0.6,
        "Active link topology\n& centerline smoothing",
        color=clr1, edgecolor=ec1)

add_box(ax, (1.5, 2.8), 3.5, 0.6,
        r"Along-channel profiles" + "\n" + r"$s^*, B^*(s^*), C^*(s^*), \nu(s^*)$",
        color=clr1, edgecolor=ec1)

add_box(ax, (1.5, 1.4), 3.5, 0.6,
        "Multi-temporal banklines\n-> polygon area migration rate",
        color=clr1, edgecolor=ec1)

# Arrows (left track) — 1.4 spacing, 0.6 box height → gap = 0.8 → arrow 0.3
for y1, y2 in [(6.55, 6.05), (5.15, 4.65), (3.75, 3.25), (2.35, 1.85)]:
    add_arrow(ax, (1.5, y1), (1.5, y2), color=ec1)

# ── Track 2: Physics (center) ────────────────────────────────
clr2 = "#FDEDEC"  # light red
ec2 = COLORS["vermilion"]

add_box(ax, (5.5, 7.0), 2.5, 0.6,
        r"OS eigenvalue solver" + "\n" + r"($\alpha, C_f, \mathrm{Fr}, \nu$)",
        color=clr2, edgecolor=ec2)

add_box(ax, (5.5, 5.6), 2.5, 0.6,
        r"Near-bank excess" + "\n" + r"velocity $\Delta U(s)$",
        color=clr2, edgecolor=ec2)

add_box(ax, (5.5, 4.2), 2.5, 0.6,
        "Spatial co-registration\n(KD-Tree join)",
        color=clr2, edgecolor=ec2)

# Arrows (center track)
for y1, y2 in [(6.55, 6.05), (5.15, 4.65)]:
    add_arrow(ax, (5.5, y1), (5.5, y2), color=ec2)

# Cross-track arrows: geometry → OS (horizontal)
add_arrow(ax, (3.35, 7.0), (4.15, 7.0), color="#888888",
          connectionstyle="arc3,rad=0")
add_arrow(ax, (3.35, 5.6), (4.15, 5.6), color="#888888",
          connectionstyle="arc3,rad=0")

# Cross-track arrows: banklines → co-registration (diagonal)
add_arrow(ax, (3.35, 1.4), (4.4, 3.85), color="#888888",
          connectionstyle="arc3,rad=-0.2")

# ── Track 3: Diagnostics (right) ─────────────────────────────
clr3 = "#E8F8F5"  # light green
ec3 = COLORS["green"]

add_box(ax, (9.5, 7.0), 3.5, 0.6,
        "Bend-scale aggregation\n(curvature zero-crossing)",
        color=clr3, edgecolor=ec3)

add_box(ax, (9.5, 5.6), 3.5, 0.6,
        "Directional Consistency (DCI)\n" + r"Spatial Coherence (SCI) | $\tilde{\ell}_{\mathrm{lag}}$",
        color=clr3, edgecolor=ec3)

add_box(ax, (9.5, 4.2), 3.5, 0.6,
        r"Quantile Sensitivity ($\beta_q$)" + "\n" + "BER modulation",
        color=clr3, edgecolor=ec3)

add_box(ax, (9.5, 2.0), 3.5, 0.7,
        "Multi-reach diagnostic\nsynthesis (Fig. 9)",
        color="#D5F5E3", edgecolor=ec3, lw=2.0)

# Arrows (right track)
for y1, y2 in [(6.55, 6.05), (5.15, 4.65)]:
    add_arrow(ax, (9.5, y1), (9.5, y2), color=ec3)
add_arrow(ax, (9.5, 3.75), (9.5, 2.50), color=ec3)

# Cross-track: co-registration → bend aggregation (horizontal)
add_arrow(ax, (6.85, 4.2), (7.65, 4.2), color="#888888",
          connectionstyle="arc3,rad=0")

# Cross-track: co-registration → bend aggregation (diagonal)
add_arrow(ax, (6.85, 4.5), (7.65, 6.65), color="#888888",
          connectionstyle="arc3,rad=-0.2")

# ── Supplementary labels ─────────────────────────────────────
ax.text(0.0, 0.5, "NDVI (vegetation)\nmodulation", fontsize=5.8,
        ha="center", va="center", color="#888888")
add_arrow(ax, (0.8, 0.5), (7.65, 1.95), color="#CCCCCC", lw=0.8,
          connectionstyle="arc3,rad=0.15", style="-|>")

# ══════════════════════════════════════════════════════════════
#  SUBPLOT (b): SCHEMATIC
# ══════════════════════════════════════════════════════════════

# --- Subplot (b) Schematic ---
ax2.set_xlim(-1.5, 11.5)
ax2.set_ylim(-0.5, 8.5)
ax2.set_aspect("equal")
ax2.axis("off")
ax2.set_title("(b)", loc="left", fontsize=11)

# Draw Landsat background grid
for x_val in np.arange(-1, 11):
    ax2.plot([x_val, x_val], [-0.5, 8.0], color="#F2F4F4", zorder=-10, linewidth=0.5)
for y_val in np.arange(0, 8):
    ax2.plot([-1.5, 11.0], [y_val, y_val], color="#F2F4F4", zorder=-10, linewidth=0.5)

t = np.linspace(0.0, np.pi, 100)
cx = 5.0 + 3.0 * np.cos(t)
cy = 1.0 + 5.0 * np.sin(t)

# Derivatives for normal vectors
dx = -3.0 * np.sin(t)
dy = 5.0 * np.cos(t)
ds = np.sqrt(dx**2 + dy**2)
nx = -dy / ds
ny = dx / ds

# Left bank: centerline + W/2 * normal
lx = cx + 0.8 * nx
ly = cy + 0.8 * ny

# Right bank: centerline - W/2 * normal
rx = cx - 0.8 * nx
ry = cy - 0.8 * ny

# Eroded outer bank at t + dt
erosion_rate = 0.5 * np.sin(t)**2
rx_eroded = cx - (0.8 + erosion_rate) * nx
ry_eroded = cy - (0.8 + erosion_rate) * ny

# Plot centerline and banks
ax2.plot(cx, cy, color="#5D6D7E", linestyle="-.", linewidth=1.2, label="Centerline")
ax2.plot(lx, ly, color="#1F618D", linewidth=1.5, label="Left Bank (t)")
ax2.plot(rx, ry, color="#1F618D", linewidth=1.5, label="Right Bank (t)")
ax2.plot(rx_eroded, ry_eroded, color="#A93226", linestyle="--", linewidth=1.2, label="Right Bank (t+dt)")

# Define segment for migration measurement
t_seg = np.linspace(0.4 * np.pi, 0.6 * np.pi, 20)
cx_seg = 5.0 + 3.0 * np.cos(t_seg)
cy_seg = 1.0 + 5.0 * np.sin(t_seg)
dx_seg = -3.0 * np.sin(t_seg)
dy_seg = 5.0 * np.cos(t_seg)
ds_seg = np.sqrt(dx_seg**2 + dy_seg**2)
nx_seg = -dy_seg / ds_seg
ny_seg = dx_seg / ds_seg

rx_seg = cx_seg - 0.8 * nx_seg
ry_seg = cy_seg - 0.8 * ny_seg
rx_eroded_seg = cx_seg - (0.8 + 0.5 * np.sin(t_seg)**2) * nx_seg
ry_eroded_seg = cy_seg - (0.8 + 0.5 * np.sin(t_seg)**2) * ny_seg

# Shaded erosion area (A_poly)
poly_x = np.concatenate([rx_seg, rx_eroded_seg[::-1]])
poly_y = np.concatenate([ry_seg, ry_eroded_seg[::-1]])
ax2.fill(poly_x, poly_y, facecolor="#FADBD8", edgecolor="#E74C3C", alpha=0.6, hatch="//")

# Segment boundaries (normal projections)
ax2.plot([cx_seg[0], rx_eroded_seg[0]], [cy_seg[0], ry_eroded_seg[0]], color="#7F8C8D", linestyle=":", linewidth=1.0)
ax2.plot([cx_seg[-1], rx_eroded_seg[-1]], [cy_seg[-1], ry_eroded_seg[-1]], color="#7F8C8D", linestyle=":", linewidth=1.0)

# Labels (font sizes matched to 5.8/6.0 range for consistency)
ax2.text(rx_seg[15]+0.15, ry_seg[15]-0.35, r"$L_{\mathrm{bank}}$", color="#1F618D", fontsize=7.2, ha="center")
ax2.text(5.0, 7.05, r"$A_{\mathrm{poly}}$", color="#A93226", fontsize=7.2, ha="center", fontweight="bold")
ax2.text(5.0, 3.8, r"$M = \frac{A_{\mathrm{poly}}}{L_{\mathrm{bank}} \Delta t}$", color="black", fontsize=7.8, ha="center",
         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#BDC3C7", alpha=0.9))

# Inflection points
ax2.plot([2.0, 8.0], [1.0, 1.0], 'ko', markersize=4)
ax2.text(8.2, 1.0, "Inflection Point\n(Curvature $C^*=0$)", fontsize=7.0, va="center", color="#34495E")
ax2.text(1.8, 1.0, "Inflection Point\n(Curvature $C^*=0$)", fontsize=7.0, va="center", ha="right", color="#34495E")

# Flow direction indicator
ax2.annotate("", xy=(3.0, 2.5), xytext=(2.2, 1.3),
             arrowprops=dict(arrowstyle="->", color="#34495E", lw=1.0, connectionstyle="arc3,rad=-0.1"))
ax2.text(2.3, 2.2, "Flow", fontsize=7.0, color="#34495E", rotation=45)

# Normal vector indicator
ax2.annotate("", xy=(cx_seg[5] - 0.75 * nx_seg[5], cy_seg[5] - 0.75 * ny_seg[5]),
             xytext=(cx_seg[5], cy_seg[5]),
             arrowprops=dict(arrowstyle="->", color="#7F8C8D", lw=0.8))
ax2.text(cx_seg[5] - 0.3 * nx_seg[5] + 0.15, cy_seg[5] - 0.3 * ny_seg[5] + 0.1, r"$\vec{n}$", color="#7F8C8D", fontsize=7.0)

save_fig(fig, "fig02_methodology_framework")
plt.close(fig)
print("Done: fig02_methodology_framework")
