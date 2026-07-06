"""Riparian NDVI Vegetation Index Analysis Module.

Sample the GEE-exported annual median NDVI raster at bankline-adjacent points,
quantify riparian vegetation density per bend, and reveal vegetation's regulatory effect on bank erosion.

Core metrics:
    ndvi_mean    = mean of all bankline points within the bend NDVI
    ndvi_outer   = outer bank of the bend（concave bank）side mean NDVI
    ndvi_riparian = riparian NDVI (excluding water-body points with NDVI<0)

Reference: Subproject-3.5 Implementation Plan, Extension 4.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


def _resolve_ndvi_path(
    ndvi_dir: Path,
    reach_name: str,
    year: int,
) -> Path:
    """construct NDVI GeoTIFF file path。

    Parameters
    ------
    ndvi_dir : Path
        NDVI data directory (e.g. data/GEOTIFFS/Yellowstone/)
    reach_name : str
        Reach name
    year : int
        Year

    Returns
    ------
    Path
        NDVI file path
    """
    fname = f"{reach_name}_{year}_NDVI.tif"
    return ndvi_dir / fname


def sample_ndvi_at_points(
    raster_path: Path,
    coords: np.ndarray,
) -> np.ndarray:
    """sample a set of coordinate points on the NDVI raster.

    Parameters
    ------
    raster_path : Path
        NDVI GeoTIFF file path
    coords : np.ndarray, shape (N, 2)
        Coordinate array, [x, y] (lon/lat)

    Returns
    ------
    np.ndarray, shape (N,)
        NDVI sample values (range -1 to +1, nodata returns NaN)
    """
    with rasterio.open(raster_path) as src:
        vals = np.array(
            [v[0] for v in src.sample(coords)],
            dtype=np.float32,
        )
    # nodata -> NaN (NDVI is float; do not cast to int)
    nodata_mask = (vals < -1.0) | (vals > 1.0)
    vals[nodata_mask] = np.nan
    return vals


def compute_ndvi_points(
    df: pd.DataFrame,
    ndvi_dir: Path | str,
    reach_name: str,
    x_col: str = "bx",
    y_col: str = "by",
    year_col: str = "year",
) -> pd.DataFrame:
    """Sample NDVI for each bankline point in the DataFrame.

    Parameters
    ------
    df : pd.DataFrame
        Point data containing bx, by, year columns（from subchannel_dynamics CSV）
    ndvi_dir : Path or str
        NDVI GeoTIFF directory
    reach_name : str
        Reach name

    Returns
    ------
    pd.DataFrame
        Original df with added ndvi_val column
    """
    ndvi_dir = Path(ndvi_dir)
    result = df.copy()
    result["ndvi_val"] = np.nan

    years_found = 0
    years_missing = 0

    for year, grp in df.groupby(year_col):
        idx = grp.index
        coords = grp[[x_col, y_col]].values

        ndvi_path = _resolve_ndvi_path(ndvi_dir, reach_name, int(year))
        if not ndvi_path.exists():
            years_missing += 1
            continue

        years_found += 1
        ndvi_vals = sample_ndvi_at_points(ndvi_path, coords)
        result.loc[idx, "ndvi_val"] = ndvi_vals

    print(f"  NDVI sampling: {years_found} years found, {years_missing} missing")
    return result


def compute_bend_ndvi(
    df: pd.DataFrame,
    bend_id_col: str = "bend_id",
) -> pd.DataFrame:
    """Aggregate NDVI statistics by bend.

    Parameters
    ------
    df : pd.DataFrame
        Columns: bend_id, ndvi_val (output from compute_ndvi_points)
    bend_id_col : str
        Bend ID column name

    Returns
    ------
    pd.DataFrame
        One row per bend, columns include:
        - ndvi_mean: mean NDVI over all points
        - ndvi_median: median NDVI over all points
        - ndvi_std: NDVI standard deviation
        - ndvi_riparian: mean NDVI for NDVI>0 points only (excludes water/bare ground)
        - ndvi_valid_frac: fraction of valid NDVI points
        - n_ndvi_points: number of valid NDVI points
    """
    valid = df[df[bend_id_col] != -1].copy()

    def _agg_ndvi(grp):
        vals = grp["ndvi_val"].dropna()
        n_total = len(grp)
        n_valid = len(vals)
        if n_valid == 0:
            return pd.Series({
                "ndvi_mean": np.nan,
                "ndvi_median": np.nan,
                "ndvi_std": np.nan,
                "ndvi_riparian": np.nan,
                "ndvi_valid_frac": 0.0,
                "n_ndvi_points": 0,
            })

        riparian = vals[vals > 0]
        return pd.Series({
            "ndvi_mean": float(vals.mean()),
            "ndvi_median": float(vals.median()),
            "ndvi_std": float(vals.std()),
            "ndvi_riparian": float(riparian.mean()) if len(riparian) > 0 else np.nan,
            "ndvi_valid_frac": n_valid / n_total,
            "n_ndvi_points": n_valid,
        })

    agg = valid.groupby(bend_id_col).apply(_agg_ndvi).reset_index()
    return agg


def compute_reach_ndvi_summary(
    ndvi_dir: Path | str,
    reach_name: str,
    years: list[int] | None = None,
) -> pd.DataFrame:
    """Compute annual global NDVI statistics for the entire reach.

    Parameters
    ------
    ndvi_dir : Path or str
        NDVI numberaccording todirectory
    reach_name : str
        Reach name
    years : list[int], optional
        Yearcolumntable。if not specified，auto-search directory for NDVI files。

    Returns
    ------
    pd.DataFrame
        one row per year: year, ndvi_mean, ndvi_median, ndvi_std,
                   ndvi_riparian (>0), pct_veg (NDVI>0.2fraction)
    """
    ndvi_dir = Path(ndvi_dir)

    if years is None:
        ndvi_files = sorted(ndvi_dir.glob(f"{reach_name}_*_NDVI.tif"))
        years = []
        for f in ndvi_files:
            parts = f.stem.split("_")
            for p in parts:
                if p.isdigit() and len(p) == 4:
                    years.append(int(p))
                    break

    records = []
    for yr in years:
        ndvi_path = _resolve_ndvi_path(ndvi_dir, reach_name, yr)
        if not ndvi_path.exists():
            continue

        with rasterio.open(ndvi_path) as src:
            data = src.read(1).astype(np.float32)

        # Exclude nodata
        valid = data[(data >= -1.0) & (data <= 1.0)]
        if len(valid) == 0:
            continue

        riparian = valid[valid > 0]
        veg_pixels = valid[valid > 0.2]

        records.append({
            "year": yr,
            "ndvi_mean": float(np.mean(valid)),
            "ndvi_median": float(np.median(valid)),
            "ndvi_std": float(np.std(valid)),
            "ndvi_riparian": float(np.mean(riparian)) if len(riparian) > 0 else np.nan,
            "pct_veg": float(len(veg_pixels) / len(valid)),
            "n_valid_pixels": int(len(valid)),
        })

    return pd.DataFrame(records)
