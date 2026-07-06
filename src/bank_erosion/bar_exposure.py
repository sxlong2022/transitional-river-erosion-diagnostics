"""bar_exposure — 沙坝暴露率 (Bar Exposure Ratio) 计算模块。

在活动河道掩膜 (Active Channel) 与水面掩膜 (Water) 的差值中提取
裸露沙坝区域，量化每个弯道近岸处的沙坝暴露比例，揭示沙坝沉积
与凹岸侵蚀的空间耦合关系。

核心指标：
    bar_fraction  = 近岸点落在裸露沙坝 (AC=1 & Water=0) 上的比例
    water_fraction = 近岸点落在水面 (Water=1) 上的比例
    ac_fraction   = 近岸点落在活动河道内 (AC=1) 的比例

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
    """构造掩膜文件路径。

    参数
    ------
    mask_dir : Path
        掩膜数据根目录 (e.g. data/GEOTIFFS/Yellowstone/)
    reach_name : str
        河段名称 (e.g. 'Yellowstone')
    year : int
        年份
    mask_type : str
        掩膜类型: 'active_channel' 或 'water'

    返回
    ------
    Path
        掩膜文件完整路径
    """
    fname = f"{reach_name}_{year}_{mask_type}.tif"
    return mask_dir / fname


def sample_raster_at_points(
    raster_path: Path,
    coords: np.ndarray,
) -> np.ndarray:
    """在 raster 上对一组坐标点进行采样。

    参数
    ------
    raster_path : Path
        GeoTIFF 文件路径
    coords : np.ndarray, shape (N, 2)
        坐标数组，每行 [x, y] (与 raster CRS 一致)

    返回
    ------
    np.ndarray, shape (N,)
        采样值 (nodata 位置返回 0)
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
    """为 DataFrame 中每个点计算 AC/Water/Bar 采样值。

    对每个唯一年份，加载对应的 AC 和 Water mask，在 (x, y)
    处采样，得到 ac_val, water_val, bar_val 三列。

    参数
    ------
    df : pd.DataFrame
        含 bx, by, year 列的点数据
    mask_dir : Path or str
        掩膜数据目录
    reach_name : str
        河段名称
    x_col, y_col : str
        坐标列名
    year_col : str
        年份列名

    返回
    ------
    pd.DataFrame
        原始 df 加上 ac_val, water_val, bar_val 三列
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
    """按弯道聚合沙坝暴露统计。

    参数
    ------
    df : pd.DataFrame
        含 bend_id, ac_val, water_val, bar_val 列（由
        compute_bar_exposure_points 产出）
    bend_id_col : str
        弯道 ID 列名

    返回
    ------
    pd.DataFrame
        每行一个弯道，列包括：
        - n_total: 总采样点数
        - n_ac: AC=1 的点数
        - n_water: Water=1 的点数
        - n_bar: Bar=1 的点数
        - ac_fraction: AC=1 点占总数的比例
        - water_fraction: Water=1 点占总数的比例
        - bar_fraction: Bar=1 点占总数的比例
        - bar_ratio_in_ac: AC 区域内的 bar 比例 = n_bar / n_ac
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
    # bar_ratio_in_ac: 仅在 AC 区域内的 bar 比例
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
    """计算整个河段每年的全局 bar ratio。

    参数
    ------
    mask_dir : Path or str
        掩膜数据目录
    reach_name : str
        河段名称
    years : list[int], optional
        年份列表。若未指定，自动搜索目录中的 AC 文件。

    返回
    ------
    pd.DataFrame
        每行一年: year, ac_pixels, water_pixels, bar_pixels, bar_ratio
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
