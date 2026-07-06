"""弯道尺度聚合模块。

基于曲率零交叉 (curvature zero-crossing) 将子通道数据分割为独立弯道，
并聚合每个弯道的水动力与侵蚀指标，用于 bend-scale 相关性分析。
"""
from __future__ import annotations


import numpy as np
import pandas as pd


def segment_bends(
    df: pd.DataFrame,
    curvature_col: str = "link_C",
    group_cols: tuple[str, ...] = ("year", "bank", "nearest_link_id"),
    s_col: str = "link_s",
    min_pts: int = 2,
) -> pd.DataFrame:
    """基于曲率零交叉将点数据分割为弯道。

    在每个 (year, bank, link_id) 组内，沿 s 排序后检测曲率符号翻转，
    将连续同号的点段标记为同一个弯道 (bend)。

    参数
    ------
    df : pd.DataFrame
        包含 curvature_col, s_col 和 group_cols 的点级数据。
    curvature_col : str
        曲率列名。
    group_cols : tuple[str, ...]
        分组列名 (year, bank, link_id)。
    s_col : str
        沿程坐标列名，用于组内排序。
    min_pts : int
        弯道最少点数，不足此数的弯道被标记为 -1 (待过滤)。

    返回
    ------
    pd.DataFrame
        原始 DataFrame 附加 'bend_id' 列 (全局唯一整数)。
        bend_id == -1 表示该点所在弯道点数不足 min_pts。
    """
    df = df.copy()
    df["bend_id"] = -1

    bend_counter = 0

    for _, grp_idx in df.groupby(list(group_cols), sort=False).groups.items():
        grp = df.loc[grp_idx].sort_values(s_col)
        idx_sorted = grp.index.values
        c_vals = grp[curvature_col].values

        if len(c_vals) < min_pts:
            # 整个 link 点数不够，标记为 -1
            continue

        # 将 C=0 的点归入前一段的符号（避免零值孤岛）
        signs = np.sign(c_vals)
        # 前向填充零值：如果 sign==0，取前一个非零符号
        for k in range(1, len(signs)):
            if signs[k] == 0:
                signs[k] = signs[k - 1]
        # 反向填充：处理开头为零的情况
        for k in range(len(signs) - 2, -1, -1):
            if signs[k] == 0:
                signs[k] = signs[k + 1]

        # 检测符号变化点
        change_pts = np.where(np.diff(signs) != 0)[0] + 1  # 变化发生在 index change_pts[i]
        # 分割为连续段
        split_indices = np.split(np.arange(len(c_vals)), change_pts)

        for seg_local_idx in split_indices:
            if len(seg_local_idx) < min_pts:
                continue
            global_idx = idx_sorted[seg_local_idx]
            df.loc[global_idx, "bend_id"] = bend_counter
            bend_counter += 1

    return df


def aggregate_bend_metrics(
    df: pd.DataFrame,
    bend_id_col: str = "bend_id",
    dU_col: str = "dU_outer",
    migration_col: str = "migration_rate",
    curvature_col: str = "link_C",
    width_col: str = "link_B",
    s_col: str = "link_s",
    year_col: str = "year",
    bank_col: str = "bank",
    link_col: str = "nearest_link_id",
) -> pd.DataFrame:
    """聚合每个弯道的水动力与侵蚀指标。

    参数
    ------
    df : pd.DataFrame
        包含 bend_id 列的点级数据 (来自 segment_bends 输出)。
    其余参数 : str
        各列名。

    返回
    ------
    pd.DataFrame
        每行一个弯道，包含聚合指标。
    """
    # 过滤无效 bend
    valid = df[df[bend_id_col] >= 0].copy()
    if valid.empty:
        return pd.DataFrame()

    agg = valid.groupby(bend_id_col).agg(
        # 归属信息
        year=(year_col, "first"),
        bank=(bank_col, "first"),
        link_id=(link_col, "first"),
        n_pts=(dU_col, "count"),
        # 沿程范围
        s_min=(s_col, "min"),
        s_max=(s_col, "max"),
        # 水动力指标
        dU_mean=(dU_col, "mean"),
        dU_max=(dU_col, "max"),
        dU_median=(dU_col, "median"),
        # 迁移率指标
        mig_mean=(migration_col, "mean"),
        mig_abs_mean=(migration_col, lambda x: np.abs(x).mean()),
        mig_max=(migration_col, "max"),
        # 曲率
        C_mean=(curvature_col, "mean"),
        C_abs_mean=(curvature_col, lambda x: np.abs(x).mean()),
        C_max_abs=(curvature_col, lambda x: np.abs(x).max()),
        # 宽度
        B_mean=(width_col, "mean"),
        B_std=(width_col, "std"),
    ).reset_index()

    # 弯道沿程长度
    agg["s_length"] = agg["s_max"] - agg["s_min"]

    # 无量纲迁移率：migration / B
    agg["mig_dimless"] = agg["mig_mean"] / agg["B_mean"].replace(0, np.nan)
    agg["mig_abs_dimless"] = agg["mig_abs_mean"] / agg["B_mean"].replace(0, np.nan)

    # 弯道主曲率符号（正=左转，负=右转）
    agg["C_sign"] = np.sign(agg["C_mean"])

    return agg


def add_dimensionless_migration(
    df: pd.DataFrame,
    migration_col: str = "migration_rate",
    width_col: str = "link_B",
    output_col: str = "mig_dimless",
) -> pd.DataFrame:
    """在点级数据中添加无量纲迁移率列。

    参数
    ------
    df : pd.DataFrame
        包含 migration_rate 和 link_B 列的数据。
    migration_col, width_col : str
        输入列名。
    output_col : str
        输出列名。

    返回
    ------
    pd.DataFrame
        附加了 output_col 列的 DataFrame。
    """
    df = df.copy()
    B = df[width_col].replace(0, np.nan)
    df[output_col] = df[migration_col] / B
    return df


def compute_bend_correlation(
    bend_df: pd.DataFrame,
    dU_col: str = "dU_mean",
    mig_col: str = "mig_mean",
    curvature_sign_col: str = "C_sign",
    min_bends: int = 10,
    exclude_zero_mig: bool = True,
) -> dict[str, dict]:
    """计算弯道尺度的 dU-migration 相关性。

    按曲率符号 (C>0 / C<0) 分组计算 Pearson 相关系数。
    对 C>0 弯道预期 r>0 (凹岸冲刷)，C<0 预期 r<0。

    参数
    ------
    bend_df : pd.DataFrame
        弯道聚合数据 (来自 aggregate_bend_metrics)。
    dU_col, mig_col : str
        dU 和 migration 列名。
    curvature_sign_col : str
        曲率符号列。
    min_bends : int
        最少弯道数，不足则返回 NaN。
    exclude_zero_mig : bool
        是否排除零迁移率弯道。

    返回
    ------
    dict
        {'C_pos': {'r': float, 'p': float, 'n': int},
         'C_neg': {'r': float, 'p': float, 'n': int},
         'all':   {'r': float, 'p': float, 'n': int}}
    """
    from scipy import stats as sp_stats

    results = {}

    for label, condition in [
        ("C_pos", bend_df[curvature_sign_col] > 0),
        ("C_neg", bend_df[curvature_sign_col] < 0),
        ("all", pd.Series(True, index=bend_df.index)),
    ]:
        sub = bend_df[condition].copy()
        if exclude_zero_mig:
            sub = sub[sub[mig_col] != 0]

        sub = sub.dropna(subset=[dU_col, mig_col])

        if len(sub) < min_bends:
            results[label] = {"r": np.nan, "p": np.nan, "n": len(sub)}
            continue

        r_val, p_val = sp_stats.pearsonr(sub[dU_col], sub[mig_col])
        results[label] = {"r": round(float(r_val), 4), "p": round(float(p_val), 6), "n": len(sub)}

    return results


def compute_phase_lag(
    df: pd.DataFrame,
    bend_id_col: str = "bend_id",
    s_col: str = "link_s",
    dU_col: str = "dU_outer",
    migration_col: str = "migration_rate",
    curvature_col: str = "link_C",
    width_col: str = "link_B",
    min_pts: int = 4,
) -> pd.DataFrame:
    """计算每个弯道内 dU 峰值与侵蚀峰值的空间相位延迟。

    在每个弯道 (bend_id) 内沿 s 排序，分别定位：
    - s_C_peak: |C| 最大的位置（曲率峰值）
    - s_dU_peak: |dU| 最大的位置（水动力峰值）
    - s_mig_peak: |migration| 最大的位置（侵蚀峰值）

    三段相位分解：
    - hydraulic_lag: s_dU_peak - s_C_peak（水力延迟）
    - geomorphic_lag: s_mig_peak - s_dU_peak（地貌延迟）
    - total_lag: s_mig_peak - s_C_peak（总延迟）

    正值表示下游方向延迟，负值表示上游超前。

    参数
    ------
    df : pd.DataFrame
        包含 bend_id 列的点级数据 (来自 segment_bends 输出)。
    s_col : str
        沿程坐标列名。
    dU_col : str
        过剩流速列名。
    migration_col : str
        迁移率列名。
    curvature_col : str
        曲率列名。
    width_col : str
        河宽列名。
    min_pts : int
        弯道最少点数，不足则跳过。

    返回
    ------
    pd.DataFrame
        每行一个弯道，包含 bend_id, n_pts, B_mean, s_C_peak, s_dU_peak,
        s_mig_peak, hydraulic_lag, geomorphic_lag, total_lag 及其无量纲版本。
    """
    valid = df[df[bend_id_col] >= 0].copy()
    if valid.empty:
        return pd.DataFrame()

    records = []
    for bid, grp in valid.groupby(bend_id_col, sort=False):
        if len(grp) < min_pts:
            continue
        grp_s = grp.sort_values(s_col)
        s_vals = grp_s[s_col].values
        c_vals = grp_s[curvature_col].values
        dU_vals = grp_s[dU_col].values
        mig_vals = grp_s[migration_col].values
        B_vals = grp_s[width_col].values

        B_mean = float(np.nanmean(B_vals))
        C_mean = float(np.nanmean(c_vals))

        # 定位三个峰值的 s 坐标
        idx_C = int(np.nanargmax(np.abs(c_vals)))
        idx_dU = int(np.nanargmax(np.abs(dU_vals)))
        idx_mig = int(np.nanargmax(np.abs(mig_vals)))

        s_C_peak = float(s_vals[idx_C])
        s_dU_peak = float(s_vals[idx_dU])
        s_mig_peak = float(s_vals[idx_mig])

        # 三段相位差 (m)
        hydraulic_lag = s_dU_peak - s_C_peak
        geomorphic_lag = s_mig_peak - s_dU_peak
        total_lag = s_mig_peak - s_C_peak

        # 无量纲化 (以 B 为尺度)
        if B_mean > 0:
            hydraulic_lag_B = hydraulic_lag / B_mean
            geomorphic_lag_B = geomorphic_lag / B_mean
            total_lag_B = total_lag / B_mean
        else:
            hydraulic_lag_B = np.nan
            geomorphic_lag_B = np.nan
            total_lag_B = np.nan

        records.append({
            "bend_id": bid,
            "n_pts": len(grp),
            "B_mean": B_mean,
            "C_mean": C_mean,
            "C_sign": int(np.sign(C_mean)),
            "s_C_peak": s_C_peak,
            "s_dU_peak": s_dU_peak,
            "s_mig_peak": s_mig_peak,
            "hydraulic_lag": hydraulic_lag,
            "geomorphic_lag": geomorphic_lag,
            "total_lag": total_lag,
            "hydraulic_lag_B": hydraulic_lag_B,
            "geomorphic_lag_B": geomorphic_lag_B,
            "total_lag_B": total_lag_B,
        })

    return pd.DataFrame(records)


def _weighted_centroid(values: np.ndarray, s_vals: np.ndarray) -> float:
    """计算加权质心的 s 坐标。权重 = |values|。"""
    weights = np.abs(values)
    total_w = np.nansum(weights)
    if total_w == 0 or np.isnan(total_w):
        return float(np.nanmean(s_vals))
    return float(np.nansum(weights * s_vals) / total_w)


def compute_phase_lag_robust(
    df: pd.DataFrame,
    bend_id_col: str = "bend_id",
    s_col: str = "link_s",
    dU_col: str = "dU_outer",
    migration_col: str = "migration_rate",
    curvature_col: str = "link_C",
    width_col: str = "link_B",
    bank_col: str = "bank",
    min_pts: int = 4,
) -> pd.DataFrame:
    """增强版相位延迟计算——含外岸过滤标记、加权质心法、多归一化输出。

    在 compute_phase_lag() 基础上增加：
    1. 外岸标记 (is_outer_bank)：C>0 → right bank 为外岸，C<0 → left bank。
       仅标记，不过滤；调用方可据此筛选。
    2. 加权质心法 (centroid)：s_centroid = Σ(|x|·s) / Σ(|x|)，
       比单点 argmax 更稳健。输出 *_centroid 系列列。
    3. s_length / s_length_B 输出，便于质量过滤。
    4. lag/s_length 归一化，便于多尺度鲁棒性检验。

    参数
    ------
    df : pd.DataFrame
        含 bend_id、bank 列的点级数据。
    bank_col : str
        岸线标识列 ('left' 或 'right')。
    其余参数同 compute_phase_lag。

    返回
    ------
    pd.DataFrame
        每行一个弯道。比 compute_phase_lag 多出：
        - is_outer_bank: bool
        - s_length, s_length_B: 弯道沿程长度及其 B 归一化
        - *_centroid 系列: 质心法 lag
        - *_lag_s: lag/s_length 归一化
    """
    valid = df[df[bend_id_col] >= 0].copy()
    if valid.empty:
        return pd.DataFrame()

    records = []
    for bid, grp in valid.groupby(bend_id_col, sort=False):
        if len(grp) < min_pts:
            continue
        grp_s = grp.sort_values(s_col)
        s_vals = grp_s[s_col].values
        c_vals = grp_s[curvature_col].values
        dU_vals = grp_s[dU_col].values
        mig_vals = grp_s[migration_col].values
        B_vals = grp_s[width_col].values

        B_mean = float(np.nanmean(B_vals))
        C_mean = float(np.nanmean(c_vals))
        C_sign = int(np.sign(C_mean))
        n_pts = len(grp)

        # 外岸标记：C>0 右岸为外岸，C<0 左岸为外岸
        bank_val = grp_s[bank_col].iloc[0].strip().lower() if bank_col in grp_s.columns else ""
        if C_sign > 0:
            is_outer = (bank_val == "right")
        elif C_sign < 0:
            is_outer = (bank_val == "left")
        else:
            is_outer = False  # C_sign==0 无外岸定义

        # 沿程长度
        s_length = float(s_vals[-1] - s_vals[0])
        s_length_B = s_length / B_mean if B_mean > 0 else np.nan

        # --- 峰值法 (argmax) ---
        idx_C = int(np.nanargmax(np.abs(c_vals)))
        idx_dU = int(np.nanargmax(np.abs(dU_vals)))
        idx_mig = int(np.nanargmax(np.abs(mig_vals)))

        s_C_peak = float(s_vals[idx_C])
        s_dU_peak = float(s_vals[idx_dU])
        s_mig_peak = float(s_vals[idx_mig])

        hydraulic_lag = s_dU_peak - s_C_peak
        geomorphic_lag = s_mig_peak - s_dU_peak
        total_lag = s_mig_peak - s_C_peak

        # --- 加权质心法 ---
        s_C_centroid = _weighted_centroid(c_vals, s_vals)
        s_dU_centroid = _weighted_centroid(dU_vals, s_vals)
        s_mig_centroid = _weighted_centroid(mig_vals, s_vals)

        hydraulic_lag_cen = s_dU_centroid - s_C_centroid
        geomorphic_lag_cen = s_mig_centroid - s_dU_centroid
        total_lag_cen = s_mig_centroid - s_C_centroid

        # --- 多归一化 ---
        def _norm(lag_m, scale):
            return lag_m / scale if scale > 0 else np.nan

        rec = {
            "bend_id": bid,
            "n_pts": n_pts,
            "B_mean": B_mean,
            "C_mean": C_mean,
            "C_sign": C_sign,
            "bank": bank_val,
            "is_outer_bank": is_outer,
            "s_length": s_length,
            "s_length_B": s_length_B,
            # 峰值法 — 原始 (m)
            "s_C_peak": s_C_peak,
            "s_dU_peak": s_dU_peak,
            "s_mig_peak": s_mig_peak,
            "hydraulic_lag": hydraulic_lag,
            "geomorphic_lag": geomorphic_lag,
            "total_lag": total_lag,
            # 峰值法 — lag/B
            "hydraulic_lag_B": _norm(hydraulic_lag, B_mean),
            "geomorphic_lag_B": _norm(geomorphic_lag, B_mean),
            "total_lag_B": _norm(total_lag, B_mean),
            # 峰值法 — lag/s_length
            "hydraulic_lag_s": _norm(hydraulic_lag, s_length),
            "geomorphic_lag_s": _norm(geomorphic_lag, s_length),
            "total_lag_s": _norm(total_lag, s_length),
            # 质心法 — 原始 (m)
            "s_C_centroid": s_C_centroid,
            "s_dU_centroid": s_dU_centroid,
            "s_mig_centroid": s_mig_centroid,
            "hydraulic_lag_cen": hydraulic_lag_cen,
            "geomorphic_lag_cen": geomorphic_lag_cen,
            "total_lag_cen": total_lag_cen,
            # 质心法 — lag/B
            "hydraulic_lag_cen_B": _norm(hydraulic_lag_cen, B_mean),
            "geomorphic_lag_cen_B": _norm(geomorphic_lag_cen, B_mean),
            "total_lag_cen_B": _norm(total_lag_cen, B_mean),
            # 质心法 — lag/s_length
            "hydraulic_lag_cen_s": _norm(hydraulic_lag_cen, s_length),
            "geomorphic_lag_cen_s": _norm(geomorphic_lag_cen, s_length),
            "total_lag_cen_s": _norm(total_lag_cen, s_length),
        }
        records.append(rec)

    return pd.DataFrame(records)
