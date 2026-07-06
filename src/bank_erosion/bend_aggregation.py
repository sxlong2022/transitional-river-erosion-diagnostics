"""Bend-Scale Aggregation Module.

Segment subchannel data into independent bends using curvature zero-crossing,
then aggregate hydrodynamic and erosion metrics per bend for bend-scale correlation analysis.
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
    """Segment point data into bends based on curvature zero-crossing.

    for each (year, bank, link_id) group: sort along s, then detect curvature sign reversals,
    label contiguous same-sign segments as one bend.

    Parameters
    ------
    df : pd.DataFrame
        Point-level data with curvature_col, s_col, and group_cols.
    curvature_col : str
        Curvature column name.
    group_cols : tuple[str, ...]
        Grouping column names (year, bank, link_id).
    s_col : str
        along-channel coordinate column for within-group sorting.
    min_pts : int
        Minimum number of points per bend; segments with fewer points are labeled -1 (to be filtered).

    Returns
    ------
    pd.DataFrame
        raw DataFrame with appended 'bend_id' column (globally unique integer).
        bend_id == -1 indicates the bend containing that point has fewer than min_pts points.
    """
    df = df.copy()
    df["bend_id"] = -1

    bend_counter = 0

    for _, grp_idx in df.groupby(list(group_cols), sort=False).groups.items():
        grp = df.loc[grp_idx].sort_values(s_col)
        idx_sorted = grp.index.values
        c_vals = grp[curvature_col].values

        if len(c_vals) < min_pts:
            # entire link has insufficient points, marked as -1
            continue

        # Assign zero-value curvature points to the preceding segment (avoid zero-value islands)
        signs = np.sign(c_vals)
        # Forward-fill zeros: if sign==0, take the preceding non-zero sign
        for k in range(1, len(signs)):
            if signs[k] == 0:
                signs[k] = signs[k - 1]
        # Backward-fill: handle zeros at the start
        for k in range(len(signs) - 2, -1, -1):
            if signs[k] == 0:
                signs[k] = signs[k + 1]

        # detect sign-change points
        change_pts = np.where(np.diff(signs) != 0)[0] + 1  # changenormalizationoccursat index change_pts[i]
        # split into contiguous segments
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
    """Aggregate hydrodynamic and erosion metrics for each bend.

    Parameters
    ------
    df : pd.DataFrame
        Point-level data with bend_id column (from segment_bends output).
    remainingParameters : str
        Column names.

    Returns
    ------
    pd.DataFrame
        One row per bend with aggregated metrics.
    """
    # Filter invalid bend IDs
    valid = df[df[bend_id_col] >= 0].copy()
    if valid.empty:
        return pd.DataFrame()

    agg = valid.groupby(bend_id_col).agg(
        # Attribution info
        year=(year_col, "first"),
        bank=(bank_col, "first"),
        link_id=(link_col, "first"),
        n_pts=(dU_col, "count"),
        # Along-stream extent
        s_min=(s_col, "min"),
        s_max=(s_col, "max"),
        # Hydrodynamic metrics
        dU_mean=(dU_col, "mean"),
        dU_max=(dU_col, "max"),
        dU_median=(dU_col, "median"),
        # Migration rate metrics
        mig_mean=(migration_col, "mean"),
        mig_abs_mean=(migration_col, lambda x: np.abs(x).mean()),
        mig_max=(migration_col, "max"),
        # curvature
        C_mean=(curvature_col, "mean"),
        C_abs_mean=(curvature_col, lambda x: np.abs(x).mean()),
        C_max_abs=(curvature_col, lambda x: np.abs(x).max()),
        # widthdegrees
        B_mean=(width_col, "mean"),
        B_std=(width_col, "std"),
    ).reset_index()

    # Bend along-stream length
    agg["s_length"] = agg["s_max"] - agg["s_min"]

    # Dimensionless migration rate: migration / B
    agg["mig_dimless"] = agg["mig_mean"] / agg["B_mean"].replace(0, np.nan)
    agg["mig_abs_dimless"] = agg["mig_abs_mean"] / agg["B_mean"].replace(0, np.nan)

    # Dominant bend curvature sign (positive = left turn, negative = right turn)
    agg["C_sign"] = np.sign(agg["C_mean"])

    return agg


def add_dimensionless_migration(
    df: pd.DataFrame,
    migration_col: str = "migration_rate",
    width_col: str = "link_B",
    output_col: str = "mig_dimless",
) -> pd.DataFrame:
    """Add dimensionless migration rate column to point-level data.

    Parameters
    ------
    df : pd.DataFrame
        Data with migration_rate and link_B columns.
    migration_col, width_col : str
        Input column names.
    output_col : str
        Output column name.

    Returns
    ------
    pd.DataFrame
        DataFrame with output_col column appended.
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
    """Compute bend-scale dU-migration correlation.

    bycurvaturesign (C>0 / C<0) compute per group Pearson correlation coefficient。
    for C>0 bend expectation r>0 (concave-bank scour)，C<0 expected r<0。

    Parameters
    ------
    bend_df : pd.DataFrame
        Bend-aggregated data (from aggregate_bend_metrics).
    dU_col, mig_col : str
        dU and migration column names.
    curvature_sign_col : str
        Curvature sign column.
    min_bends : int
        minimum bend count，if insufficientReturns NaN。
    exclude_zero_mig : bool
        Whether to exclude zero-migration-rate bends.

    Returns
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
    """Compute spatial phase lag between dU peak and erosion peak within each bend.

    Within each bend (bend_id), sort along s and locate:
    - s_C_peak: location of maximum |C| (curvature peak)
    - s_dU_peak: location of maximum |dU| (hydrodynamic peak)
    - s_mig_peak: location of maximum |migration| (erosion peak)

    Three-segment phase decomposition:
    - hydraulic_lag: s_dU_peak - s_C_peak (hydraulic lag)
    - geomorphic_lag: s_mig_peak - s_dU_peak (geomorphic lag)
    - total_lag: s_mig_peak - s_C_peak (total lag)

    Positive values indicate downstream lag; negative values indicate upstream lead.

    Parameters
    ------
    df : pd.DataFrame
        Point-level data with bend_id column (from segment_bends output).
    s_col : str
        sorted alongchannelCoordinate column names。
    dU_col : str
        excess velocitycolumn names。
    migration_col : str
        migration ratecolumn names。
    curvature_col : str
        Curvature column name.
    width_col : str
        reachwidthcolumn names。
    min_pts : int
        minimum points per bend，if insufficientskip。

    Returns
    ------
    pd.DataFrame
        one row per bend，containscontains bend_id, n_pts, B_mean, s_C_peak, s_dU_peak,
        s_mig_peak, hydraulic_lag, geomorphic_lag, total_lag and its dimensionless version。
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

        # locate three peaks of s coordinates
        idx_C = int(np.nanargmax(np.abs(c_vals)))
        idx_dU = int(np.nanargmax(np.abs(dU_vals)))
        idx_mig = int(np.nanargmax(np.abs(mig_vals)))

        s_C_peak = float(s_vals[idx_C])
        s_dU_peak = float(s_vals[idx_dU])
        s_mig_peak = float(s_vals[idx_mig])

        # three-segment phase lag (m)
        hydraulic_lag = s_dU_peak - s_C_peak
        geomorphic_lag = s_mig_peak - s_dU_peak
        total_lag = s_mig_peak - s_C_peak

        # dimensionless (scaled by B asscaledegrees)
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
    """Compute s-coordinate of weighted centroid. Weight = |values|."""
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
    """Enhanced phase lag computation with outer-bank flag, weighted centroid method, and multi-normalization outputs.

    Based on compute_phase_lag(), adds:
    1. outer-bank flag (is_outer_bank)：C>0 → right bank is outer bank，C<0 → left bank。
       only flag，do not filter；caller can filter subsequently。
    2. weighted centroid method (centroid)：s_centroid = Σ(|x|·s) / Σ(|x|)，
       more robust than single-point argmax more robust。Outputs *_centroid systemcolumncolumn。
    3. s_length / s_length_B output, for quality filtering.
    4. lag/s_length normalization for multi-scale robustness tests.

    Parameters
    ------
    df : pd.DataFrame
        contains bend_id、bank columnpointslevelnumberaccording to。
    bank_col : str
        bankline IDcolumn ('left' or 'right')。
    remainingParameterssame as compute_phase_lag。

    Returns
    ------
    pd.DataFrame
        One row per bend. Compared to compute_phase_lag, this adds:
        - is_outer_bank: bool
        - s_length, s_length_B: Bend along-stream lengthand its B normalized
        - *_centroid series: centroid-method lag
        - *_lag_s: lag/s_length normalization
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

        # Outer-bank flag: C>0 → right bank is outer; C<0 → left bank is outer
        bank_val = grp_s[bank_col].iloc[0].strip().lower() if bank_col in grp_s.columns else ""
        if C_sign > 0:
            is_outer = (bank_val == "right")
        elif C_sign < 0:
            is_outer = (bank_val == "left")
        else:
            is_outer = False  # C_sign==0 no outer-bank definition

        # sorted alongchannellengthdegrees
        s_length = float(s_vals[-1] - s_vals[0])
        s_length_B = s_length / B_mean if B_mean > 0 else np.nan

        # --- Peak method (argmax) ---
        idx_C = int(np.nanargmax(np.abs(c_vals)))
        idx_dU = int(np.nanargmax(np.abs(dU_vals)))
        idx_mig = int(np.nanargmax(np.abs(mig_vals)))

        s_C_peak = float(s_vals[idx_C])
        s_dU_peak = float(s_vals[idx_dU])
        s_mig_peak = float(s_vals[idx_mig])

        hydraulic_lag = s_dU_peak - s_C_peak
        geomorphic_lag = s_mig_peak - s_dU_peak
        total_lag = s_mig_peak - s_C_peak

        # --- Weighted centroid method ---
        s_C_centroid = _weighted_centroid(c_vals, s_vals)
        s_dU_centroid = _weighted_centroid(dU_vals, s_vals)
        s_mig_centroid = _weighted_centroid(mig_vals, s_vals)

        hydraulic_lag_cen = s_dU_centroid - s_C_centroid
        geomorphic_lag_cen = s_mig_centroid - s_dU_centroid
        total_lag_cen = s_mig_centroid - s_C_centroid

        # --- Multi-normalization ---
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
            # Peak method — raw (m)
            "s_C_peak": s_C_peak,
            "s_dU_peak": s_dU_peak,
            "s_mig_peak": s_mig_peak,
            "hydraulic_lag": hydraulic_lag,
            "geomorphic_lag": geomorphic_lag,
            "total_lag": total_lag,
            # Peak method — lag/B
            "hydraulic_lag_B": _norm(hydraulic_lag, B_mean),
            "geomorphic_lag_B": _norm(geomorphic_lag, B_mean),
            "total_lag_B": _norm(total_lag, B_mean),
            # Peak method — lag/s_length
            "hydraulic_lag_s": _norm(hydraulic_lag, s_length),
            "geomorphic_lag_s": _norm(geomorphic_lag, s_length),
            "total_lag_s": _norm(total_lag, s_length),
            # Centroid method — raw (m)
            "s_C_centroid": s_C_centroid,
            "s_dU_centroid": s_dU_centroid,
            "s_mig_centroid": s_mig_centroid,
            "hydraulic_lag_cen": hydraulic_lag_cen,
            "geomorphic_lag_cen": geomorphic_lag_cen,
            "total_lag_cen": total_lag_cen,
            # Centroid method — lag/B
            "hydraulic_lag_cen_B": _norm(hydraulic_lag_cen, B_mean),
            "geomorphic_lag_cen_B": _norm(geomorphic_lag_cen, B_mean),
            "total_lag_cen_B": _norm(total_lag_cen, B_mean),
            # Centroid method — lag/s_length
            "hydraulic_lag_cen_s": _norm(hydraulic_lag_cen, s_length),
            "geomorphic_lag_cen_s": _norm(geomorphic_lag_cen, s_length),
            "total_lag_cen_s": _norm(total_lag_cen, s_length),
        }
        records.append(rec)

    return pd.DataFrame(records)
