"""Beta sweep experiment: running OS stability analysis across field-scale β=5-300.

Purpose
----
from Step 2.1 waterhydraulicParameterstableinread 2011-2021 recentmeanvalueasreference condition
(β≈132, Fr≈0.257, Cf≈0.00176)，execute two experiment types：
  1. α-sweep: scan wavenumber α at fixed β, find the most unstable mode
  2. β-sweep: run α-sweep at each β value, summarize growth-rate scaling with β

Outputs
----
  results/beta_sweep/alpha_sweep_field.csv
  results/beta_sweep/beta_sweep_summary.csv
  results/beta_sweep/convergence_N.csv

Run
----
  python src/stability/run_beta_sweep.py
"""
from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Dict

# ── UTF-8 stdout (Windows GBK workaround) ───────────────────────────
import locale
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass  # Python < 3.7

# ── sys.path hack for standalone execution ───────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import csv

from src.stability.solve_os import solve_os
from src.stability.os_operator_curved import solve_os_curved


# =====================================================================
# Utility functions
# =====================================================================

def find_most_unstable(eigvals: np.ndarray, c_mag_max: float = 50.0) -> dict:
    """Find the physical mode with largest growth rate from eigenvalue array (filter spurious eigenvalues).

    generalized eigenvalue problem A*x = c*B*x in B singularitywhenwillproducenumbervaluenoinfinite spurious
    eigenvalues。here via |c| < c_mag_max threshold filter。

    Parameters
    ----------
    eigvals : 1-D complex array
        eigenvalues c = c_r + i*c_i，wherein c_i > 0 indicatingnotstableconvention。
    c_mag_max : float
        eigenvaluesmodevalueonlimit，|c| exceeds this treated as spurious mode。default 50。

    Returns
    -------
    dict with keys: omega_i_max, omega_r, c_r, c_i, idx, n_spurious
    """
    # Filter out NaN and Inf
    finite_mask = np.isfinite(eigvals)
    if not np.any(finite_mask):
        return {"omega_i_max": np.nan, "omega_r": np.nan,
                "c_r": np.nan, "c_i": np.nan, "idx": -1, "n_spurious": 0}

    # Further filter spurious eigenvalues: |c| < c_mag_max
    physical_mask = finite_mask & (np.abs(eigvals) < c_mag_max)
    n_spurious = int(np.sum(finite_mask) - np.sum(physical_mask))

    if not np.any(physical_mask):
        # All finite eigenvalues are spurious
        return {"omega_i_max": np.nan, "omega_r": np.nan,
                "c_r": np.nan, "c_i": np.nan, "idx": -1,
                "n_spurious": n_spurious}

    ci = eigvals[physical_mask].imag
    idx_local = int(np.argmax(ci))
    idx_global = int(np.where(physical_mask)[0][idx_local])
    c_best = eigvals[idx_global]
    return {
        "omega_i_max": float(c_best.imag),
        "omega_r": float(c_best.real),
        "c_r": float(c_best.real),
        "c_i": float(c_best.imag),
        "idx": idx_global,
        "n_spurious": n_spurious,
    }


def run_single(
    alpha: float,
    beta_val: float,
    Fr: float,
    Cf: float,
    N: int = 80,
    profile_mode: str = "zs_turbulent",
) -> dict:
    """forsinglecount (alpha, beta, Fr, Cf) combinationRun OS solve。

    use open_free_surface boundary condition。
    s, c, B setaslengthdegrees 1 dummynumbergroup（local parallel assumption）。
    """
    Re = 6.0 / Cf  # open channel estimate

    s_arr = np.array([0.0])
    c_arr = np.array([0.0])  # curvatureas 0（straight reach）
    B_arr = np.array([1.0])  # widthdegreesnormalized

    params = {
        "alpha": alpha,
        "Re": Re,
        "N": N,
        "bc_type": "open_free_surface",
        "Fr": Fr,
        "profile_mode": profile_mode,
    }

    eigvals, eigvecs = solve_os(s_arr, c_arr, B_arr,
                                np.array([beta_val]),
                                np.array([Cf]),
                                {}, params)
    info = find_most_unstable(eigvals)
    info["alpha"] = alpha
    info["beta"] = beta_val
    info["Fr"] = Fr
    info["Cf"] = Cf
    info["Re"] = Re
    info["N"] = N
    info["profile_mode"] = profile_mode
    return info


def run_single_curved(
    alpha: float,
    beta_val: float,
    Fr: float,
    Cf: float,
    nu_curvature: float,
    N: int = 80,
    profile_mode: str = "zs_turbulent",
    U1_mode: str = "polynomial_zs",
    A_scour: float = 4.0,
) -> dict:
    """forsinglecount (alpha, beta, Fr, Cf, nu) combinationRuncontainscurvaturecorrection OS solve。

    via solve_os_curved(geometry_mode='curvature_only') introduce first-ordercurvature
    correction，cause growth rate to have beta dependence。key physical pathway：
      nu_curvature -> factor -> U1(y) S_amp = (beta/2)(A_scour + Fr^2) -> delta_A_c
    """
    Re = 6.0 / Cf  # open channel estimate

    s_arr = np.array([0.0])
    c_arr = np.array([0.0])  # meanuniformcurvaturespuriousset（curvaturevia nu_curvature Parametersnormalization）
    B_arr = np.array([1.0])  # widthdegreesnormalized

    params = {
        "alpha": alpha,
        "Re": Re,
        "N": N,
        "bc_type": "open_free_surface",
        "Fr": Fr,
        "profile_mode": profile_mode,
        # curved OS parameters
        "geometry_mode": "curvature_only",
        "U1_mode": U1_mode,
        "A_scour": A_scour,
        "nu_curvature": nu_curvature,
        "nu_curvature_fs": nu_curvature,
        "nu_width": 0.0,
        "beta": beta_val,
        "Cf": Cf,
    }

    eigvals, eigvecs = solve_os_curved(
        s_arr, c_arr, B_arr,
        np.array([beta_val]),
        np.array([Cf]),
        {}, params,
    )
    info = find_most_unstable(eigvals)
    info["alpha"] = alpha
    info["beta"] = beta_val
    info["Fr"] = Fr
    info["Cf"] = Cf
    info["Re"] = Re
    info["N"] = N
    info["nu_curvature"] = nu_curvature
    info["profile_mode"] = profile_mode
    info["U1_mode"] = U1_mode
    info["A_scour"] = A_scour
    return info


def alpha_sweep_curved(
    beta_val: float,
    Fr: float,
    Cf: float,
    alpha_arr: np.ndarray,
    nu_curvature: float,
    N: int = 80,
    profile_mode: str = "zs_turbulent",
    U1_mode: str = "polynomial_zs",
    A_scour: float = 4.0,
) -> list[dict]:
    """Scan wavenumber alpha at fixed (beta, Fr, Cf, nu) with curvature correction."""
    results = []
    for alpha in alpha_arr:
        info = run_single_curved(
            alpha, beta_val, Fr, Cf, nu_curvature, N,
            profile_mode, U1_mode, A_scour,
        )
        results.append(info)
    return results


def beta_nu_sweep(
    beta_arr: np.ndarray,
    nu_arr: np.ndarray,
    Fr: float,
    Cf: float,
    alpha_arr: np.ndarray,
    N: int = 80,
    profile_mode: str = "zs_turbulent",
    U1_mode: str = "polynomial_zs",
    A_scour: float = 4.0,
) -> list[dict]:
    """Joint scan over (beta, nu) grid; run alpha-sweep for each combination to find the most unstable mode."""
    summary = []
    n_total = len(beta_arr) * len(nu_arr)
    count = 0
    for nu_val in nu_arr:
        for beta_val in beta_arr:
            count += 1
            results = alpha_sweep_curved(
                beta_val, Fr, Cf, alpha_arr, nu_val, N,
                profile_mode, U1_mode, A_scour,
            )
            best_idx = -1
            best_oi = -np.inf
            for i, r in enumerate(results):
                oi = r["omega_i_max"]
                if np.isfinite(oi) and oi > best_oi:
                    best_oi = oi
                    best_idx = i
            if best_idx >= 0:
                row = results[best_idx].copy()
                row["alpha_crit"] = row["alpha"]
                summary.append(row)
                print(f"  [{count:3d}/{n_total}]  nu={nu_val:.4f}  beta={beta_val:7.1f}"
                      f"  alpha_crit={row['alpha_crit']:.3f}"
                      f"  omega_i_max={row['omega_i_max']:.6e}"
                      f"  n_spurious={row.get('n_spurious', 0)}")
            else:
                print(f"  [{count:3d}/{n_total}]  nu={nu_val:.4f}  beta={beta_val:7.1f}"
                      f"  WARNING: no physical eigenvalues found")
    return summary


def alpha_sweep(
    beta_val: float,
    Fr: float,
    Cf: float,
    alpha_arr: np.ndarray,
    N: int = 80,
    profile_mode: str = "zs_turbulent",
) -> list[dict]:
    """atsolidconvention (beta, Fr, Cf) underscanwavenumbernumber alpha，Returnseach alpha resultif。"""
    results = []
    for alpha in alpha_arr:
        info = run_single(alpha, beta_val, Fr, Cf, N, profile_mode)
        results.append(info)
    return results


def beta_sweep(
    beta_arr: np.ndarray,
    Fr: float,
    Cf: float,
    alpha_arr: np.ndarray,
    N: int = 80,
    profile_mode: str = "zs_turbulent",
) -> list[dict]:
    """Apply alpha-sweep for each beta and return a summary of the most unstable conventional mode."""
    summary = []
    for beta_val in beta_arr:
        results = alpha_sweep(beta_val, Fr, Cf, alpha_arr, N, profile_mode)
        # Find the largest growth rate across the alpha-sweep (ignoring NaN)
        best_idx = -1
        best_oi = -np.inf
        for i, r in enumerate(results):
            oi = r["omega_i_max"]
            if np.isfinite(oi) and oi > best_oi:
                best_oi = oi
                best_idx = i
        if best_idx >= 0:
            row = results[best_idx].copy()
            row["alpha_crit"] = row["alpha"]
            summary.append(row)
            print(f"  beta={beta_val:7.1f}  alpha_crit={row['alpha_crit']:.3f}"
                  f"  omega_i_max={row['omega_i_max']:.6e}"
                  f"  n_spurious={row.get('n_spurious', 0)}")
        else:
            print(f"  beta={beta_val:7.1f}  WARNING: no physical eigenvalues found")
    return summary


def convergence_test(
    alpha: float,
    beta_val: float,
    Fr: float,
    Cf: float,
    N_list: list[int],
    profile_mode: str = "zs_turbulent",
) -> list[dict]:
    """Convergence test for different Chebyshev orders N."""
    results = []
    for N in N_list:
        info = run_single(alpha, beta_val, Fr, Cf, N, profile_mode)
        results.append(info)
        print(f"  N={N:4d}  omega_i_max={info['omega_i_max']:.8e}  n_spurious={info.get('n_spurious', 0)}")
    return results


def save_csv(rows: list[dict], path: Path, fieldnames: list[str] | None = None):
    """Write list of results to CSV."""
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"[SAVED] {path}")


def load_field_params(csv_path: Path) -> dict:
    """Read 2011-2021 recent-period mean from hydraulic_params_timeseries.csv."""
    import csv as _csv
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            try:
                year = int(row["year"])
            except (KeyError, ValueError):
                continue
            if 2011 <= year <= 2021:
                rows.append(row)

    if not rows:
        raise ValueError(f"No rows found for 2011-2021 in {csv_path}")

    def safe_mean(key):
        vals = []
        for r in rows:
            try:
                v = float(r[key])
                if np.isfinite(v):
                    vals.append(v)
            except (KeyError, ValueError):
                pass
        return float(np.mean(vals)) if vals else np.nan

    return {
        "beta": safe_mean("beta"),
        "Fr": safe_mean("Fr"),
        "Cf": safe_mean("Cf_energy"),
    }


# =====================================================================
# Main entry point
# =====================================================================

def main():
    out_dir = _PROJECT_ROOT / "results" / "beta_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── read fieldParameters ─────────────────────────────────────────────────
    ts_csv = _PROJECT_ROOT / "results" / "hydraulic_params_timeseries.csv"
    if ts_csv.exists():
        fp = load_field_params(ts_csv)
        beta_field = fp["beta"]
        Fr_field = fp["Fr"]
        Cf_field = fp["Cf"]
        print(f"Field params from CSV (2011-2021 mean):")
        print(f"  beta={beta_field:.1f}  Fr={Fr_field:.4f}  Cf={Cf_field:.6f}")
    else:
        # fallback hardcoded value
        beta_field = 132.0
        Fr_field = 0.257
        Cf_field = 0.00176
        print(f"Using fallback field params: beta={beta_field}, Fr={Fr_field}, Cf={Cf_field}")

    Re_field = 6.0 / Cf_field
    print(f"  Re={Re_field:.0f}")
    print()

    # ── Parametersconfig ───────────────────────────────────────────────────
    alpha_arr = np.linspace(0.05, 10.0, 50)
    beta_values = np.array([5, 10, 15, 20, 30, 50, 80, 100, 130, 150, 200, 250, 300],
                           dtype=float)
    N_values = [40, 60, 80, 100, 120, 160]
    profile_mode = "zs_turbulent"

    # ── Experiment 1: Chebyshev convergence test ──────────────────────────────
    print("=" * 60)
    print("Experiment 1: Chebyshev convergence test")
    print(f"  alpha=1.0  beta={beta_field:.1f}  profile={profile_mode}")
    print("=" * 60)
    conv_results = convergence_test(
        alpha=1.0,
        beta_val=beta_field,
        Fr=Fr_field,
        Cf=Cf_field,
        N_list=N_values,
        profile_mode=profile_mode,
    )
    save_csv(conv_results, out_dir / "convergence_N.csv")
    print()

    # ── Experiment 2: Alpha sweep at field conditions ────────────────────────────
    print("=" * 60)
    print("Experiment 2: Alpha sweep at field conditions")
    print(f"  beta={beta_field:.1f}  Fr={Fr_field:.4f}  Cf={Cf_field:.6f}  N=80")
    print("=" * 60)
    alpha_results = alpha_sweep(
        beta_val=beta_field,
        Fr=Fr_field,
        Cf=Cf_field,
        alpha_arr=alpha_arr,
        N=80,
        profile_mode=profile_mode,
    )
    save_csv(alpha_results, out_dir / "alpha_sweep_field.csv")
    # Find the most unstable conventional physical mode (skip NaN)
    oi_arr = np.array([r["omega_i_max"] for r in alpha_results])
    valid = np.isfinite(oi_arr)
    if np.any(valid):
        best_idx = int(np.where(valid)[0][np.argmax(oi_arr[valid])])
        print(f"  Most unstable: alpha={alpha_results[best_idx]['alpha']:.3f}"
              f"  omega_i={alpha_results[best_idx]['omega_i_max']:.6e}")
    else:
        print("  WARNING: no physical eigenvalues found")
    print()

    # ── Experiment 3: Profile mode comparison (laminar_ref vs zs_turbulent) ────────
    print("=" * 60)
    print("Experiment 3: Profile mode comparison (laminar_ref vs zs_turbulent)")
    print("=" * 60)
    comparison = []
    for pm in ["laminar_ref", "zs_turbulent"]:
        res = alpha_sweep(
            beta_val=beta_field,
            Fr=Fr_field,
            Cf=Cf_field,
            alpha_arr=alpha_arr,
            N=80,
            profile_mode=pm,
        )
        oi_arr_pm = np.array([r["omega_i_max"] for r in res])
        valid_pm = np.isfinite(oi_arr_pm)
        if np.any(valid_pm):
            bi = int(np.where(valid_pm)[0][np.argmax(oi_arr_pm[valid_pm])])
            row = res[bi].copy()
            row["alpha_crit"] = row["alpha"]
            comparison.append(row)
            print(f"  {pm:20s}  alpha_crit={row['alpha']:.3f}"
                  f"  omega_i_max={row['omega_i_max']:.6e}")
        else:
            print(f"  {pm:20s}  WARNING: no physical eigenvalues")
    print()

    # ── experiment 4: Beta sweep ────────────────────────────────────────
    print("=" * 60)
    print("Experiment 4: Beta sweep (lab -> field scale)")
    print(f"  beta = {list(beta_values)}")
    print(f"  Fr={Fr_field:.4f}  Cf={Cf_field:.6f}  N=80  profile={profile_mode}")
    print("=" * 60)
    beta_results = beta_sweep(
        beta_arr=beta_values,
        Fr=Fr_field,
        Cf=Cf_field,
        alpha_arr=alpha_arr,
        N=80,
        profile_mode=profile_mode,
    )
    fieldnames = ["beta", "alpha_crit", "omega_i_max", "omega_r",
                  "c_r", "c_i", "Fr", "Cf", "Re", "N", "profile_mode", "n_spurious"]
    save_csv(beta_results, out_dir / "beta_sweep_summary.csv", fieldnames)
    print()

    # ── experiment 5: earlyParametersforcompare (2000-2003) ──────────────────────────
    print("=" * 60)
    print("Experiment 5: Early period (2000-2003) comparison")
    print("=" * 60)
    # Hard-coded early values (from Step 2.1 results)
    beta_early = 253.0
    Fr_early = 0.448
    Cf_early = 0.00070
    print(f"  beta={beta_early}  Fr={Fr_early}  Cf={Cf_early}")

    early_results = alpha_sweep(
        beta_val=beta_early,
        Fr=Fr_early,
        Cf=Cf_early,
        alpha_arr=alpha_arr,
        N=80,
        profile_mode=profile_mode,
    )
    save_csv(early_results, out_dir / "alpha_sweep_early.csv")
    oi_early = np.array([r["omega_i_max"] for r in early_results])
    valid_early = np.isfinite(oi_early)
    if np.any(valid_early):
        bi_early = int(np.where(valid_early)[0][np.argmax(oi_early[valid_early])])
        print(f"  Most unstable: alpha={early_results[bi_early]['alpha']:.3f}"
              f"  omega_i={early_results[bi_early]['omega_i_max']:.6e}")
    else:
        print("  WARNING: no physical eigenvalues found")
    print()

    # == Experiment 6: Curved OS beta × nu joint sweep ==============
    print("=" * 60)
    print("Experiment 6: Curved OS beta × nu joint sweep")
    print("  geometry_mode=curvature_only  U1_mode=polynomial_zs  A_scour=4.0")
    print("=" * 60)

    alpha_curved = np.linspace(0.05, 10.0, 30)
    beta_curved = np.array([5, 10, 20, 50, 80, 130, 200, 300], dtype=float)
    nu_curved = np.array([0.001, 0.005, 0.01, 0.02, 0.05], dtype=float)

    print(f"  beta = {list(beta_curved)}")
    print(f"  nu   = {list(nu_curved)}")
    print(f"  alpha: {len(alpha_curved)} points in [{alpha_curved[0]:.2f}, {alpha_curved[-1]:.2f}]")
    print(f"  Fr={Fr_field:.4f}  Cf={Cf_field:.6f}  N=80  profile={profile_mode}")
    print(f"  Total combinations: {len(beta_curved) * len(nu_curved)}")
    print()

    curved_results = beta_nu_sweep(
        beta_arr=beta_curved,
        nu_arr=nu_curved,
        Fr=Fr_field,
        Cf=Cf_field,
        alpha_arr=alpha_curved,
        N=80,
        profile_mode=profile_mode,
    )
    curved_fieldnames = [
        "beta", "nu_curvature", "alpha_crit", "omega_i_max", "omega_r",
        "c_r", "c_i", "Fr", "Cf", "Re", "N",
        "profile_mode", "U1_mode", "A_scour", "n_spurious",
    ]
    save_csv(curved_results, out_dir / "curved_beta_nu_sweep.csv", curved_fieldnames)
    print()

    # == Experiment 6b: Field-condition curved alpha sweep =========
    nu_field = 0.004  # recommended H/R for recent period
    print("=" * 60)
    print(f"Experiment 6b: Curved alpha sweep at field conditions (nu={nu_field})")
    print(f"  beta={beta_field:.1f}  Fr={Fr_field:.4f}  Cf={Cf_field:.6f}")
    print("=" * 60)
    alpha_fine = np.linspace(0.05, 10.0, 50)
    curved_field_results = alpha_sweep_curved(
        beta_val=beta_field,
        Fr=Fr_field,
        Cf=Cf_field,
        alpha_arr=alpha_fine,
        nu_curvature=nu_field,
        N=80,
        profile_mode=profile_mode,
    )
    save_csv(curved_field_results, out_dir / "curved_alpha_sweep_field.csv")
    oi_curved = np.array([r["omega_i_max"] for r in curved_field_results])
    valid_c = np.isfinite(oi_curved)
    if np.any(valid_c):
        bi_c = int(np.where(valid_c)[0][np.argmax(oi_curved[valid_c])])
        print(f"  Most unstable: alpha={curved_field_results[bi_c]['alpha']:.3f}"
              f"  omega_i={curved_field_results[bi_c]['omega_i_max']:.6e}")
    else:
        print("  WARNING: no physical eigenvalues found")
    print()

    print("=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print(f"Results saved to: {out_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
