"""Bar Exposure Ratio (BER) Computation Module.

Extract exposed bar regions from the difference between Active Channel mask and Water mask,
quantify the bar exposure ratio near each concave bank, and reveal the spatial coupling
between bar sedimentation and concave-bank erosion.

Core metrics:
    bar_fraction  = near-bank points on exposed bar (AC=1 & Water=0) fraction
    water_fraction = fraction of near-bank points on water surface (Water=1)
    ac_fraction   = near-bank points inside the active channel (AC=1) fraction

Reference: Subproject-3.5 Implementation Plan, Extension 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


def _resolve_mask_path(
    mask_dir: Path,
    reach_name: str,
    year: int,
    mask_type: str,
) -> Path:
    """Construct mask file path.

    Parameters
    ------
    mask_dir : Path
        Mask data root directory (e.g. data/GEOTIFFS/Yellowstone/)
    reach_name : str
        Reach name (e.g. 'Yellowstone')
    year : int
        Year
    mask_type : str
        mask type: 'active_channel' or 'water'

    Returns
    ------
    Path
        Full path to the mask file
    """
    fname = f"{reach_name}_{year}_{mask_type}.tif"
    return mask_dir / fname


def sample_raster_at_points(
    raster_path: Path,
    coords: np.ndarray,
) -> np.ndarray:
    """Sample raster values at a set of coordinate points.

    Parameters
    ------
    raster_path : Path
        GeoTIFF file path
    coords : np.ndarray, shape (N, 2)
        Coordinate array, each row [x, y] (consistent with raster CRS)

    Returns
    ------
    np.ndarray, shape (N,)
        sample values (nodata locationsReturns 0)
    """
    with rasterio.open(raster_path) as src:
        vals = np.array(
            [v[0] for v in src.sample(coords)],
            dtype=np.float32,
        )
    # nodata -> 0
    vals = np.nan_to_num(vals, nan=0.0)
    return vals.astype(np.int8)


def compute_bar_exposure_points(
    df: pd.DataFrame,
    mask_dir: Path | str,
    reach_name: str,
    x_col: str = "bx",
    y_col: str = "by",
    year_col: str = "year",
) -> pd.DataFrame:
    """Compute AC/Water/Bar sampled values for each point in the DataFrame.

    for each unique year, load the corresponding AC and Water mask at (x, y)
    sample to obtain ac_val, water_val, bar_val three columns.

    Parameters
    ------
    df : pd.DataFrame
        Point data containing bx, by, year columns
    mask_dir : Path or str
        Mask data directory
    reach_name : str
        Reach name
    x_col, y_col : str
        Coordinate column names
    year_col : str
        Year column names

    Returns
    ------
    pd.DataFrame
        Original df with added ac_val, water_val, bar_val columns
    """
    mask_dir = Path(mask_dir)
    result = df.copy()
    result["ac_val"] = np.int8(0)
    result["water_val"] = np.int8(0)
    result["bar_val"] = np.int8(0)

    for year, grp in df.groupby(year_col):
        idx = grp.index
        coords = grp[[x_col, y_col]].values

        ac_path = _resolve_mask_path(mask_dir, reach_name, int(year), "active_channel")
        wa_path = _resolve_mask_path(mask_dir, reach_name, int(year), "water")

        if not ac_path.exists():
            continue
        if not wa_path.exists():
            continue

        ac_vals = sample_raster_at_points(ac_path, coords)
        wa_vals = sample_raster_at_points(wa_path, coords)
        bar_vals = ((ac_vals == 1) & (wa_vals == 0)).astype(np.int8)

        result.loc[idx, "ac_val"] = ac_vals
        result.loc[idx, "water_val"] = wa_vals
        result.loc[idx, "bar_val"] = bar_vals

    return result


def compute_bend_bar_exposure(
    df: pd.DataFrame,
    bend_id_col: str = "bend_id",
) -> pd.DataFrame:
    """Aggregate bar exposure statistics by bend.

    Parameters
    ------
    df : pd.DataFrame
        contains bend_id, ac_val, water_val, bar_val columns (produced by
        compute_bar_exposure_points()）
    bend_id_col : str
        Bend ID column name

    Returns
    ------
    pd.DataFrame
        One row per bend, columns include:
        - n_total: total sample count
        - n_ac: AC=1 point count
        - n_water: Water=1 point count
        - n_bar: Bar=1 point count
        - ac_fraction: AC=1 points as fraction of total
        - water_fraction: Water=1 points as fraction of total
        - bar_fraction: Bar=1 points as fraction of total
        - bar_ratio_in_ac: AC within zone bar fraction = n_bar / n_ac
    """
    valid = df[df[bend_id_col] != -1].copy()

    agg = valid.groupby(bend_id_col).agg(
        n_total=("ac_val", "count"),
        n_ac=("ac_val", "sum"),
        n_water=("water_val", "sum"),
        n_bar=("bar_val", "sum"),
    ).reset_index()

    agg["ac_fraction"] = agg["n_ac"] / agg["n_total"]
    agg["water_fraction"] = agg["n_water"] / agg["n_total"]
    agg["bar_fraction"] = agg["n_bar"] / agg["n_total"]
    # bar_ratio_in_ac: bar fraction within AC zone only
    agg["bar_ratio_in_ac"] = np.where(
        agg["n_ac"] > 0,
        agg["n_bar"] / agg["n_ac"],
        np.nan,
    )

    return agg


def compute_reach_bar_summary(
    mask_dir: Path | str,
    reach_name: str,
    years: list[int] | None = None,
) -> pd.DataFrame:
    """Compute annual global bar ratio for the entire reach.

    Parameters
    ------
    mask_dir : Path or str
        Mask data directory
    reach_name : str
        Reach name
    years : list[int], optional
        Year column. If not specified, auto-search the directory for AC files.

    Returns
    ------
    pd.DataFrame
        One row per year: year, ac_pixels, water_pixels, bar_pixels, bar_ratio
    """
    mask_dir = Path(mask_dir)

    if years is None:
        ac_files = sorted(mask_dir.glob(f"{reach_name}_*_active_channel.tif"))
        years = []
        for f in ac_files:
            parts = f.stem.split("_")
            for p in parts:
                if p.isdigit() and len(p) == 4:
                    years.append(int(p))
                    break

    records = []
    for yr in years:
        ac_path = _resolve_mask_path(mask_dir, reach_name, yr, "active_channel")
        wa_path = _resolve_mask_path(mask_dir, reach_name, yr, "water")
        if not ac_path.exists() or not wa_path.exists():
            continue

        with rasterio.open(ac_path) as src:
            ac = src.read(1)
        with rasterio.open(wa_path) as src:
            wa = src.read(1)

        n_ac = int((ac == 1).sum())
        n_wa = int((wa == 1).sum())
        n_bar = int(((ac == 1) & (wa == 0)).sum())
        ratio = n_bar / n_ac if n_ac > 0 else np.nan

        records.append({
            "year": yr,
            "ac_pixels": n_ac,
            "water_pixels": n_wa,
            "bar_pixels": n_bar,
            "bar_ratio": ratio,
        })

    return pd.DataFrame(records)
