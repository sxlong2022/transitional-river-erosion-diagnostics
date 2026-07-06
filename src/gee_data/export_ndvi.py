"""
Multi-reach annual NDVI raster export to Google Drive

Export annual median NDVI for Extension 4 (Vegetation Control via NDVI).
Uses the same Landsat C2 L2 data source and cloud-masking pipeline as export_multireach_masks.py.

Export products:
- Annual median NDVI (Float32, range -1 to +1)
- Resolution 30 m, EPSG:4326
- Based on growing season (configurable month range) to reduce winter bare soil/snow interference

Usage:
    python -m src.gee_data.export_ndvi --site Yellowstone
    python -m src.gee_data.export_ndvi --site Ucayali --month-start 1 --month-end 12
    python -m src.gee_data.export_ndvi --site Gaocun-Sunkou --month-start 5 --month-end 9
"""
from __future__ import annotations

import argparse
import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
import time

import ee

from src.gee_data.export_multireach_masks import (
    get_landsat_collection,
    get_roi,
    initialize_gee,
    mask_clouds,
    scale_landsat,
)


def compute_ndvi(image):
    """Compute NDVI from Landsat C2 L2 images.

    Band names follow the OLI convention (SR_B4=Red, SR_B5=NIR).

    Returns
    ------
    ee.Image : singleband NDVI image，bandname 'NDVI'
    """
    image = ee.Image(image)
    nir = image.select("SR_B5")
    red = image.select("SR_B4")
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")
    return ndvi.copyProperties(image, ["system:time_start"])


# Default growing season month ranges by reach
# Yellowstone: temperate high-latitude, growing season May–September
# Ucayali: tropical, vegetation year-round but dry season May–October is clearer
# Gaocun-Sunkou: temperate monsoon, growing season May–September
SEASON_DEFAULTS = {
    "Yellowstone": (5, 9),
    "Ucayali": (1, 12),
    "Gaocun-Sunkou": (5, 9),
}


def export_annual_ndvi(
    site: str = "Yellowstone",
    start_year: int = 2000,
    end_year: int = 2025,
    month_start: int | None = None,
    month_end: int | None = None,
    drive_folder: str = "River_NDVI",
):
    """exportyearsdegreesinvalue NDVI raster to Google Drive。

    Parameters
    ------
    site : str
        sitepointsnamename。
    start_year, end_year : int
        Yearrange。
    month_start, month_end : int or None
        growinglengthseason monthsrange（1-12）。None whenusesitepointsdefaultvalue。
    drive_folder : str
        Google Drive target folder name.
    """
    roi = get_roi(site)

    # Determine growing season months
    if month_start is None or month_end is None:
        default_start, default_end = SEASON_DEFAULTS.get(site, (1, 12))
        month_start = month_start or default_start
        month_end = month_end or default_end

    print(f"\n{'=' * 60}")
    print(f"Export {site} annual median NDVI to Google Drive")
    print(f"Time range: {start_year} - {end_year}")
    print(f"Growing season: month {month_start} - {month_end}")
    print(f"Drive folder: {drive_folder}")
    print(f"{'=' * 60}\n")

    tasks = []

    for year in range(start_year, end_year + 1):
        # Use growing season date range
        start_date = f"{year}-{month_start:02d}-01"
        # End-of-month date: simple approach, use 1st of next month
        if month_end == 12:
            end_date = f"{year}-12-31"
        else:
            end_date = f"{year}-{month_end + 1:02d}-01"

        print(f"Processing {year}...")

        try:
            collection, sensor = get_landsat_collection(
                year, roi, start_date, end_date
            )

            count = collection.size().getInfo()
            if count == 0:
                print(f"  WARNING: No images for {year} ({sensor}), skipping.")
                continue

            print(f"  Found {count} {sensor} images")

            # Cloud mask → radiometric scaling → compute NDVI → annual median
            ndvi_collection = (
                collection
                .map(mask_clouds)
                .map(scale_landsat)
                .map(compute_ndvi)
            )
            ndvi_median = ndvi_collection.median().clip(roi)

            task_name = f"{site}_{year}_NDVI"

            task = ee.batch.Export.image.toDrive(
                image=ndvi_median.toFloat(),
                description=task_name,
                folder=drive_folder,
                fileNamePrefix=task_name,
                scale=30,
                region=roi,
                maxPixels=1e13,
                crs="EPSG:4326",
            )
            task.start()
            tasks.append((year, task_name, task))

            print(f"  Submitted: {task_name}")
            time.sleep(1)

        except Exception as e:
            print(f"  ERROR processing {year}: {e}")
            continue

    print(f"\n{'=' * 60}")
    print(f"Submitted {len(tasks)} NDVI export tasks to Google Drive")
    print(f"Check status: https://code.earthengine.google.com/tasks")
    print(f"Download from Drive folder: '{drive_folder}'")
    print(f"{'=' * 60}")

    return tasks


def main():
    parser = argparse.ArgumentParser(
        description="Export annual median NDVI rasters to Google Drive",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m src.gee_data.export_ndvi --site Yellowstone
    python -m src.gee_data.export_ndvi --site Ucayali --month-start 1 --month-end 12
    python -m src.gee_data.export_ndvi --site Gaocun-Sunkou --month-start 5 --month-end 9
    python -m src.gee_data.export_ndvi --site all
        """,
    )
    parser.add_argument(
        "--site", default="all",
        help="Site name or 'all' for all reaches (default: all)",
    )
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--month-start", type=int, default=None,
                        help="Growing season start month (1-12)")
    parser.add_argument("--month-end", type=int, default=None,
                        help="Growing season end month (1-12)")
    parser.add_argument("--drive-folder", default="River_NDVI",
                        help="Google Drive target folder (default: River_NDVI)")

    args = parser.parse_args()

    if not initialize_gee():
        return

    if args.site.lower() == "all":
        sites = ["Yellowstone", "Ucayali", "Gaocun-Sunkou"]
    else:
        sites = [args.site]

    total_tasks = []
    for site in sites:
        tasks = export_annual_ndvi(
            site=site,
            start_year=args.start_year,
            end_year=args.end_year,
            month_start=args.month_start,
            month_end=args.month_end,
            drive_folder=args.drive_folder,
        )
        total_tasks.extend(tasks)

    print(f"\n*** Total: {len(total_tasks)} tasks submitted for {len(sites)} reaches ***")


if __name__ == "__main__":
    main()
