"""Subproject-3.5 Path Constants and Global Configuration.

Multi-reach comparative study: concave-bank stability diagnostics and bank erosion mechanisms。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

# ── Directory Structure ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "src" / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# ── Sibling Project References ──────────────────────────────────────────
THEORY_ROOT = PROJECT_ROOT.parent                       # 【3】Transitional meander theory
SUB1_ROOT = THEORY_ROOT / "Subproject-1"
SUB2_ROOT = THEORY_ROOT / "Subproject-2"
SUB3_ROOT = THEORY_ROOT / "Subproject-3"
CG_ROOT = THEORY_ROOT.parent / "【1】Remote sensing on transitional meander geometry"

# ── Physical Constants ────────────────────────────────────────────
G = 9.80665          # Gravitational acceleration (m/s²)
RHO_W = 1000.0       # Water density (kg/m³)
RHO_S = 2650.0       # Quartz sand density (kg/m³)
DELTA = (RHO_S - RHO_W) / RHO_W  # Relative density difference = 1.65

# ── Multi-Reach Definitions ────────────────────────────────────────
# Each reach is defined by a dict of key parameters; extend as needed.
REACHES: Dict[str, dict] = {
REACHES: Dict[str, dict] = {
    "Gaocun-Sunkou": {
        "name": "Yellow River (Gaocun–Sunkou)",
        "character": "High sediment load, engineered, highly constrained",
        "bbox": [114.95, 35.25, 116.05, 36.05],  # [lon_min, lat_min, lon_max, lat_max]
        "crs": "EPSG:4326",
        "years": list(range(2000, 2026)),
        "source": "Sub3 remote sensing + Literature",
        "hydro_params": {
            # Literature: Chen et al. (2022) Sci Rep 12:19981; Zhong et al. (2020)
            # J Geogr Sci 30:468; Kong et al. (2020) Geomorphology 350:106931
            # Post-Xiaolangdi (2002+) channel narrowing & incision regime
            # Manning check: n=0.016, R~H=5.0m -> U=R^(2/3)*S^(1/2)/n
            #   5.0^(2/3)*0.00015^(0.5)/0.016 = 2.924*0.01225/0.016 = 2.24 m/s
            #   Q_check = U*B*H = 2.24*320*5.0 = 3584 ~ Qbf=3500 OK
            "Qbf": 3500.0,    # Bankfull discharge (m^3/s) — Xia et al. (2020); Chen et al. (2022)
            "B": 320.0,       # Bankfull width (m) — Zhong et al. (2020): 280-380 m post-Xiaolangdi
            "H": 5.0,         # Mean depth (m) — Kong et al. (2020): 4.5-6.0 m post-incision
            "S": 0.00015,     # Channel slope — Chen et al. (2022): 0.00012-0.00020
            "D50": 0.07,      # Bed material grain size (mm) — Ching et al. (2021): 0.05-0.10
            "Cf": 0.003,      # Friction coeff — Chien & Wan (1983): 0.002-0.004
            "Fr": 0.31,       # Froude number — U=Q/(BH)=2.19 m/s, Fr=U/sqrt(gH)=0.31
        },
        "endpoints": [(115.0759, 35.3641), (115.9052, 35.9340)]  # (lon, lat) upstream, downstream
    },
    "Yellowstone": {
        "name": "Yellowstone River (Forsyth–Miles City)",
        "character": "Natural transitional, coarse bed, frequent width oscillations",
        "bbox": [-106.79, 46.14, -105.74, 46.54],  # Forsyth to Miles City, ~110 km
        "crs": "EPSG:4326",
        "years": list(range(2000, 2026)),
        "source": "GEE Landsat/Sentinel active channel masks",
        # Hydrological parameters (from USGS Geomorphic Reconnaissance 2004 & Stream Ecology)
        "hydro_params": {
            "Qbf": 1500.0,    # Estimated bankfull discharge (m^3/s)
            "B": 150.0,       # Bankfull width (m) (wider in transition zone)
            "H": 4.5,         # Mean depth (m) (W:D approx 33 for gravel/sand plain)
            "S": 0.0012,      # Channel slope (0.12%)
            "D50": 35.0,      # Bed material grain size (mm) (coarser than downstream)
            "Cf": 0.005,      # Friction coefficient
            "Fr": 0.33,       # Froude number
        },
        "endpoints": [(-106.677, 46.265), (-105.822, 46.408)]  # Forsyth to Miles City
    },
    "Ucayali": {
        "name": "Ucayali River (Pucallpa–Tiruntan)",
        "character": "High sinuosity, unconfined, extreme migration rates",
        "bbox": [-74.85, -8.95, -74.20, -8.20],  # Pucallpa to Tiruntan (expanded east to include all meanders), ~130 km
        "crs": "EPSG:4326",
        "years": list(range(2000, 2026)),
        "source": "GEE Landsat/Sentinel active channel masks",
        # Hydrological parameters (Ettmer 2010; Abizaid 2017)
        "hydro_params": {
            "Qbf": 10000.0,   # Bankfull discharge (m^3/s)
            "B": 600.0,       # Bankfull width (m) (avg from Ettmer 2010)
            "H": 10.0,        # Mean depth (m)
            "S": 0.000054,    # Channel slope (0.054 ‰)
            "D50": 0.25,      # Bed material grain size (mm)
            "Cf": 0.004,      # Friction coeff
            "Fr": 0.17,       # Froude number
        },
        "endpoints": [(-74.72, -8.85), (-74.52, -8.26)]  # South (upstream) to North (downstream)
    },
}

# ── Yellow River reach information (inherited from Sub3)────────────────────────────
GAOCUN_DAM_KM = 303.0    # Gaocun station dam-distance mileage (km)
SUNKOU_DAM_KM = 421.0    # Sunkou station dam-distance mileage (km)
REACH_LENGTH_KM = SUNKOU_DAM_KM - GAOCUN_DAM_KM  # ≈ 118 km

# Station geographic coordinates (WGS84)
GAOCUN_LON = 115.0759    # Gaocun station longitude (°E)
GAOCUN_LAT = 35.3641     # Gaocun station latitude (°N)
SUNKOU_LON = 115.9052    # Sunkou station longitude (°E)
SUNKOU_LAT = 35.9340     # Sunkou station latitude (°N)


if __name__ == "__main__":
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"SUB1_ROOT    = {SUB1_ROOT}  (exists={SUB1_ROOT.exists()})")
    print(f"SUB3_ROOT    = {SUB3_ROOT}  (exists={SUB3_ROOT.exists()})")
    print(f"CG_ROOT      = {CG_ROOT}  (exists={CG_ROOT.exists()})")
    print(f"Reaches defined: {list(REACHES.keys())}")
