# -*- coding: utf-8 -*-
"""Step 2.3: Batch-run RivGraph channel network extraction from DSWE annual water masks.

For each annual DSWE mask:
1. RivGraph river() -> compute_network() -> to_geovectors("network", "shp")
   Outputs links.shp / nodes.shp
2. Call rivgraph_link_profiles.compute_link_profiles() to compute s, B(s), C(s)
3. Export annual link_sBC profile CSVs

Usage:
  # Single-year test
  python -m src.morphodynamics.run_rivgraph_batch --years 2016

  # allYear
  python -m src.morphodynamics.run_rivgraph_batch

  # Custom exit_sides
  python -m src.morphodynamics.run_rivgraph_batch --exit-sides WN
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Force UTF-8 stdout
sys.stdout.reconfigure(encoding="utf-8")

# ── paths ──────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def run_rivgraph_for_year(
    year: int,
    site: str = "Gaocun-Sunkou",
    mask_type: str = "active_channel",
    exit_sides: str = "WE",
    step_m: float = 100.0,
    normal_search_halfwidth_m: float | None = None,
    skip_if_exists: bool = True,
) -> Path | None:
    """Run RivGraph + profile extraction for a single year.

    Returns path to exported CSV, or None on failure.
    """
    MASK_DIR = _PROJECT_ROOT / "data" / "GEOTIFFS" / site
    RIVGRAPH_DIR = _PROJECT_ROOT / "results" / "RivGraph" / site
    PROFILE_DIR = _PROJECT_ROOT / "results" / "profiles" / site

    # Find mask file (supports old mask2 format and new active_channel format)
    pattern1 = f"{site}_{year}_{mask_type}.tif"
    pattern2 = f"{site}_{year}_*_mask2.tif"
    masks = sorted(MASK_DIR.glob(pattern1)) + sorted(MASK_DIR.glob(pattern2))
    
    if not masks:
        print(f"[SKIP] {year}: no mask file matching {pattern1} or {pattern2} in {MASK_DIR}")
        return None
    mask_path = masks[0]

    # Output directories
    year_dir = RIVGRAPH_DIR / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)

    links_shp = year_dir / f"{site}_{year}_links.shp"
    csv_path = PROFILE_DIR / f"{site}_{year}_link_sBC.csv"
    # Step 0: Clean mask to avoid 70k+ links and OOM from noise
    cleaned_mask_path = year_dir / f"{mask_path.stem}_cleaned.tif"
    if not (skip_if_exists and links_shp.exists() and cleaned_mask_path.exists()):
        try:
            import rasterio
            import numpy as np
            from skimage.morphology import remove_small_holes, remove_small_objects, disk, binary_closing
            with rasterio.open(mask_path) as src:
                profile = src.profile
                arr = src.read(1) > 0
            
            # Remove small holes (islands inside the river) and small objects (isolated puddles)
            # threshold = 2000 pixels = ~1.8 km^2 at 30m resolution
            clean_arr = remove_small_holes(arr, area_threshold=2000)
            clean_arr = remove_small_objects(clean_arr, min_size=2000)
            if site not in ("Yellowstone",):  # disk(2)=60m bridges too wide for 150m channel
                clean_arr = binary_closing(clean_arr, disk(2))  # bridge 1-2 pixel gaps (~60m at 30m res)
            
            with rasterio.open(cleaned_mask_path, 'w', **profile) as dst:
                dst.write((clean_arr.astype(np.uint8)), 1)
        except Exception as exc:
            print(f"[ERROR] {year}: Mask cleaning failed: {exc}")
            return None

    # Step 1: RivGraph network extraction
    if skip_if_exists and links_shp.exists():
        print(f"[SKIP] {year}: links.shp already exists")
    else:
        print(f"[{year}] Running RivGraph on {cleaned_mask_path.name} ...")
        t0 = time.time()
        try:
            from rivgraph.classes import river

            net = river(
                name=f"{site}_{year}",
                path_to_mask=str(cleaned_mask_path),
                results_folder=str(year_dir),
                exit_sides=exit_sides,
                verbose=False,
            )
            net.compute_network()
            net.to_geovectors(export="network", ftype="shp")
            dt = time.time() - t0
            print(f"[{year}] RivGraph done in {dt:.1f}s")

            # Find actual links shapefile (RivGraph names it <name>_links.shp)
            found_links = list(year_dir.glob("*links*.shp"))
            if found_links:
                # Rename to our standard name if different
                actual = found_links[0]
                if actual != links_shp:
                    actual.rename(links_shp)
                    # Also rename companion files
                    for ext in [".shx", ".dbf", ".prj", ".cpg"]:
                        companion = actual.with_suffix(ext)
                        if companion.exists():
                            companion.rename(links_shp.with_suffix(ext))
                print(f"[{year}] Links: {links_shp}")
            else:
                print(f"[WARN] {year}: no links shapefile found in {year_dir}")
                return None
        except Exception as exc:
            print(f"[ERROR] {year}: RivGraph failed: {exc}")
            import traceback
            traceback.print_exc()
            return None

    # Step 2: Profile extraction (s, B, C)
    if not links_shp.exists():
        # Try to find any links shp in the directory
        found_links = list(year_dir.glob("*links*.shp"))
        if found_links:
            links_shp = found_links[0]
        else:
            print(f"[SKIP] {year}: no links shapefile for profile extraction")
            return None

    if skip_if_exists and csv_path.exists():
        print(f"[SKIP] {year}: profile CSV already exists")
        return csv_path

    print(f"[{year}] Computing B(s), C(s) profiles ...")
    t0 = time.time()
    try:
        from src.morphodynamics.rivgraph_link_profiles import compute_link_profiles

        profiles = compute_link_profiles(
            mask_raster_path=str(cleaned_mask_path),
            links_vector_path=str(links_shp),
            step_m=step_m,
            normal_search_halfwidth_m=normal_search_halfwidth_m,
        )

        if not profiles:
            print(f"[WARN] {year}: no profiles computed")
            return None

        # Export CSV
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        _export_profiles_csv(profiles, year, csv_path)
        dt = time.time() - t0
        print(f"[{year}] Profiles done in {dt:.1f}s -> {csv_path}")
        return csv_path
    except Exception as exc:
        print(f"[ERROR] {year}: profile extraction failed: {exc}")
        import traceback
        traceback.print_exc()
        return None


def _export_profiles_csv(
    profiles: dict,
    year: int,
    out_path: Path,
) -> None:
    """Export link profiles to flat CSV."""
    import csv

    fieldnames = ["year", "link_id", "sample_idx", "s_m", "lon", "lat", "B_m", "C_1m"]
    link_ids = sorted(profiles.keys())

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for link_id in link_ids:
            prof = profiles[link_id]
            s = np.asarray(prof["s"])
            x = np.asarray(prof["x"])
            y = np.asarray(prof["y"])
            B = np.asarray(prof["B"])
            C = np.asarray(prof["C"])
            for i in range(s.size):
                writer.writerow({
                    "year": year,
                    "link_id": link_id,
                    "sample_idx": i,
                    "s_m": f"{s[i]:.2f}",
                    "lon": f"{x[i]:.6f}",
                    "lat": f"{y[i]:.6f}",
                    "B_m": f"{B[i]:.2f}" if np.isfinite(B[i]) else "",
                    "C_1m": f"{C[i]:.8f}" if np.isfinite(C[i]) else "",
                })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch RivGraph + B(s)/C(s) profile extraction.",
    )
    parser.add_argument(
        "--site", default="Gaocun-Sunkou",
        help="Site name (default: Gaocun-Sunkou)"
    )
    parser.add_argument(
        "--mask-type", default="active_channel",
        help="Mask type (default: active_channel)"
    )
    parser.add_argument(
        "--years", nargs="*", type=int, default=None,
        help="Year(s) to process (default: all 2000-2025)",
    )
    parser.add_argument(
        "--exit-sides", default="WE",
        help="RivGraph exit_sides: upstream side first (default: WE)",
    )
    parser.add_argument(
        "--step-m", type=float, default=100.0,
        help="Profile sampling interval in meters (default: 100)",
    )
    parser.add_argument(
        "--search-halfwidth", type=float, default=None,
        help="Normal search halfwidth in meters (default: auto ~30 pixels)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-run even if outputs exist",
    )
    args = parser.parse_args()

    if args.years is None:
        years = list(range(2000, 2026))
    else:
        years = args.years

    print(f"Processing {args.site} for {len(years)} year(s): {years[0]}-{years[-1]}")
    print(f"Exit sides: {args.exit_sides}")
    print(f"Step: {args.step_m}m")
    print(f"Force: {args.force}")
    print()

    results = {}
    for year in years:
        csv_path = run_rivgraph_for_year(
            year=year,
            site=args.site,
            mask_type=args.mask_type,
            exit_sides=args.exit_sides,
            step_m=args.step_m,
            normal_search_halfwidth_m=args.search_halfwidth,
            skip_if_exists=not args.force,
        )
        results[year] = csv_path
        print()

    # Summary
    ok = sum(1 for v in results.values() if v is not None)
    print("=" * 60)
    print(f"Done: {ok}/{len(results)} years processed successfully.")
    failed = [y for y, v in results.items() if v is None]
    if failed:
        print(f"Failed/skipped: {failed}")


if __name__ == "__main__":
    main()
