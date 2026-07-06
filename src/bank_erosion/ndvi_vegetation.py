"""ndvi_vegetation — 河岸带 NDVI 植被指数分析模块。

在 GEE 导出的年度中值 NDVI 栅格上，对岸线邻近点进行采样，
量化每个弯道的河岸带植被密度，揭示植被对河岸侵蚀的调控作用。

核心指标：
    ndvi_mean    = 弯道内所有岸线点的平均 NDVI
    ndvi_outer   = 弯道外岸（凹岸）侧的平均 NDVI
    ndvi_riparian = 河岸带 NDVI（排除水体 NDVI<0 的点）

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
    """构造 NDVI GeoTIFF 文件路径。

    参数
    ------
    ndvi_dir : Path
        NDVI 数据目录 (e.g. data/GEOTIFFS/Yellowstone/)
    reach_name : str
        河段名称
    year : int
        年份

    返回
    ------
    Path
        NDVI 文件路径
    """
    fname = f"{reach_name}_{year}_NDVI.tif"
    return ndvi_dir / fname


def sample_ndvi_at_points(
    raster_path: Path,
    coords: np.ndarray,
) -> np.ndarray:
    """在 NDVI 栅格上对一组坐标点进行采样。

    参数
    ------
    raster_path : Path
        NDVI GeoTIFF 文件路径
    coords : np.ndarray, shape (N, 2)
        坐标数组，[x, y] (经纬度)

    返回
    ------
    np.ndarray, shape (N,)
        NDVI 采样值（范围 -1~+1，nodata 位置返回 NaN）
    """
    with rasterio.open(raster_path) as src:
        vals = np.array(
            [v[0] for v in src.sample(coords)],
            dtype=np.float32,
        )
    # nodata -> NaN (NDVI 为 float，不应转 int)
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
    """为 DataFrame 中每个岸线点采样 NDVI。

    参数
    ------
    df : pd.DataFrame
        含 bx, by, year 列的点数据（来自 subchannel_dynamics CSV）
    ndvi_dir : Path or str
        NDVI GeoTIFF 目录
    reach_name : str
        河段名称

    返回
    ------
    pd.DataFrame
        原始 df 加上 ndvi_val 列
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
    """按弯道聚合 NDVI 统计。

    参数
    ------
    df : pd.DataFrame
        含 bend_id, ndvi_val 列（由 compute_ndvi_points 产出）
    bend_id_col : str
        弯道 ID 列名

    返回
    ------
    pd.DataFrame
        每行一个弯道，列包括：
        - ndvi_mean: 全部点平均 NDVI
        - ndvi_median: 全部点中位 NDVI
        - ndvi_std: NDVI 标准差
        - ndvi_riparian: 仅 NDVI>0 的点（排除水体/裸地）平均值
        - ndvi_valid_frac: 有效 NDVI 点占比
        - n_ndvi_points: 有效 NDVI 点数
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
    """计算整个河段每年的全局 NDVI 统计。

    参数
    ------
    ndvi_dir : Path or str
        NDVI 数据目录
    reach_name : str
        河段名称
    years : list[int], optional
        年份列表。若未指定，自动搜索目录中的 NDVI 文件。

    返回
    ------
    pd.DataFrame
        每行一年: year, ndvi_mean, ndvi_median, ndvi_std,
                   ndvi_riparian (>0), pct_veg (NDVI>0.2的比例)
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

        # 排除 nodata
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
