"""Cf-Fr parameter space sweep: generating stability phase diagram data.

at (Cf, Fr) 2D grid call OS solvesolver，foreachpointstake α-sweep
maximum growth rate ω_i,max，Outputsas CSV forplottinguse。

Since Pure OS ω_i is β-independent (β enters only via curvature correction),
this script fixes β to a representative value (default 100).

Usage::

    python -m src.stability.run_phase_diagram
    # orindexconventiongridresolution
    python -m src.stability.run_phase_diagram --n-cf 40 --n-fr 40

Outputs::

    results/phase_diagram/phase_diagram_omega_i.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# ── sys.path hack ─────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── UTF-8 stdout ──────────────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

from src.diagnostics.diagnose_stability import diagnose_stability


def run_phase_diagram(
    cf_range: tuple[float, float] = (0.0003, 0.015),
    fr_range: tuple[float, float] = (0.08, 1.0),
    n_cf: int = 30,
    n_fr: int = 30,
    beta_fixed: float = 100.0,
    alpha_range: tuple[float, float] = (0.05, 10.0),
    n_alpha: int = 50,
    output_csv: Path | None = None,
) -> dict:
    """Sweep (Cf, Fr) parameter space and compute omega_i_max at each point.

    Parameters
    ----------
    cf_range : tuple
        (Cf_min, Cf_max) for the sweep, log-spaced.
    fr_range : tuple
        (Fr_min, Fr_max) for the sweep, linearly spaced.
    n_cf, n_fr : int
        Grid resolution in each dimension.
    beta_fixed : float
        Fixed aspect ratio (Pure OS is beta-independent).
    alpha_range : tuple
        Wavenumber sweep range.
    n_alpha : int
        Number of wavenumber points.
    output_csv : Path or None
        If provided, save results to CSV.

    Returns
    -------
    dict with keys: cf_arr, fr_arr, omega_i_grid (2D array [n_cf, n_fr])
    """
    cf_arr = np.logspace(np.log10(cf_range[0]), np.log10(cf_range[1]), n_cf)
    fr_arr = np.linspace(fr_range[0], fr_range[1], n_fr)
    omega_i_grid = np.full((n_cf, n_fr), np.nan)
    alpha_crit_grid = np.full((n_cf, n_fr), np.nan)

    total = n_cf * n_fr
    print(f"Phase diagram sweep: {n_cf} x {n_fr} = {total} points")
    print(f"  Cf range: [{cf_range[0]:.4f}, {cf_range[1]:.4f}] (log-spaced)")
    print(f"  Fr range: [{fr_range[0]:.2f}, {fr_range[1]:.2f}] (linear)")
    print(f"  beta (fixed): {beta_fixed}")
    print(f"  alpha range: {alpha_range}, n_alpha={n_alpha}")

    t0 = time.time()
    count = 0
    for i, cf in enumerate(cf_arr):
        for j, fr in enumerate(fr_arr):
            count += 1
            try:
                result = diagnose_stability(
                    beta=beta_fixed,
                    Fr=fr,
                    Cf=cf,
                    nu_curvature=0.0,
                    alpha_range=alpha_range,
                    n_alpha=n_alpha,
                    N_cheb=80,
                )
                omega_i_grid[i, j] = result.omega_i_max
                alpha_crit_grid[i, j] = result.alpha_crit
            except Exception as e:
                # Some parameter combinations may fail (e.g., very low Fr)
                omega_i_grid[i, j] = np.nan
                alpha_crit_grid[i, j] = np.nan

            if count % 50 == 0 or count == total:
                elapsed = time.time() - t0
                rate = count / elapsed if elapsed > 0 else 0
                eta = (total - count) / rate if rate > 0 else 0
                print(
                    f"  [{count}/{total}] "
                    f"Cf={cf:.5f}, Fr={fr:.3f} -> "
                    f"omega_i={omega_i_grid[i,j]:.3f}  "
                    f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)"
                )

    elapsed = time.time() - t0
    print(f"\nSweep complete in {elapsed:.1f}s")

    # Summary statistics
    valid = omega_i_grid[np.isfinite(omega_i_grid)]
    if len(valid) > 0:
        print(f"  omega_i range: [{valid.min():.3f}, {valid.max():.3f}]")
        print(f"  Fraction unstable (omega_i > 0): {(valid > 0).sum()}/{len(valid)}")
    print(f"  NaN count: {np.isnan(omega_i_grid).sum()}")

    # Save to CSV
    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)

        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Cf", "Fr", "omega_i_max", "alpha_crit"])
            for i, cf in enumerate(cf_arr):
                for j, fr in enumerate(fr_arr):
                    writer.writerow([
                        f"{cf:.6f}",
                        f"{fr:.4f}",
                        f"{omega_i_grid[i,j]:.6f}",
                        f"{alpha_crit_grid[i,j]:.6f}",
                    ])
        print(f"  Saved to {output_csv}")

    return {
        "cf_arr": cf_arr,
        "fr_arr": fr_arr,
        "omega_i_grid": omega_i_grid,
        "alpha_crit_grid": alpha_crit_grid,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate OS stability phase diagram on (Cf, Fr) grid"
    )
    parser.add_argument("--n-cf", type=int, default=30, help="Cf grid points")
    parser.add_argument("--n-fr", type=int, default=30, help="Fr grid points")
    parser.add_argument("--beta", type=float, default=100.0, help="Fixed beta")
    parser.add_argument(
        "--output",
        type=str,
        default=str(_PROJECT_ROOT / "results" / "phase_diagram" / "phase_diagram_omega_i.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()

    run_phase_diagram(
        n_cf=args.n_cf,
        n_fr=args.n_fr,
        beta_fixed=args.beta,
        output_csv=args.output,
    )


if __name__ == "__main__":
    main()
