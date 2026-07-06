"""Export tight boundary for the Gaocun-Sunkou reach from JRC Global Surface Water occurrence data.

use JRC/GSW1_4/GlobalSurfaceWater occurrence band (1984-2021, 0-100%),
atcoarse bbox bbox extract historically inundated area, outward buffer then export as GeoJSON,
as subsequent DSWE yearsdegreeswaterwater maskexport tight ROI。

Export products:
    - Google Drive GeoJSON: GaocunSunkou_boundary.geojson
    - Google Drive Shapefile: GaocunSunkou_boundary.shp
    - Google Drive GeoTIFF: GaocunSunkou_JRC_occurrence.tif (visualization reference)

Complete workflow:
    Step 1: python -m src.gee_data.export_jrc_boundary
    Step 2: from Google Drive download to data/GIS/Gaocun-Sunkou/
    Step 3: python -m src.gee_data.filter_boundary  (remove scattered small patches)
    Step 4: python -m src.gee_data.export_gaocun_sunkou_masks (autouse filtered boundary)

Dependencies:
    - earthengine-api

Authenticate GEE before first use:
    earthengine authenticate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import ee


# =====================================================================================
# === GEE initialization ======================================================================
# =====================================================================================

GEE_PROJECT = "hip-apricot-453400-m1"


def initialize_gee() -> bool:
    """Initialize Google Earth Engine."""
    try:
        ee.Initialize(project=GEE_PROJECT)
        print("Google Earth Engine initialized successfully.")
        return True
    except Exception as e:
        print(f"Error initializing Google Earth Engine: {e}")
        print("Please run 'earthengine authenticate' first.")
        return False


# =====================================================================================
# === Rough bbox definition ==================================================================
# =====================================================================================

# Gaocun–Sunkou reach rough ROI bounding box (WGS84 lon/lat)
# Source: User prior research PyGEE-SWToolbox-exported TIF boundary [115.076, 35.395, 115.914, 35.935]
# Station coordinates (decimal degrees): Gaocun (115.0759, 35.3641), Sunkou (115.9052, 35.9340)
# Southern boundary set to 35.34 to include Gaocun station (35.3641°N) with buffer
_ROUGH_BBOX_COORDS = [115.07, 35.34, 115.92, 35.94]


# =====================================================================================
# === JRC occurrence boundary extraction ====================================================
# =====================================================================================

def build_occurrence_boundary(
    occurrence_threshold: int = 5,
    buffer_m: int = 1000,
) -> tuple[ee.FeatureCollection, ee.Image]:
    """Build a tight boundary polygon from JRC occurrence data.

    Parameters
    ------
    occurrence_threshold : int
        Minimum occurrence threshold (%), below which treated as noise. Default 5%.
    buffer_m : int
        Outward buffer distance (meters). Default 1000 m.

    Returns
    ------
    boundary_fc : ee.FeatureCollection
        Buffered boundary polygon (single Feature).
    occurrence : ee.Image
        Raw JRC occurrence image (0–100), for visualization export.
    """
    rough_bbox = ee.Geometry.Rectangle(_ROUGH_BBOX_COORDS)

    # Load JRC Global Surface Water occurrence band
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    occurrence = gsw.select("occurrence").clip(rough_bbox)
    # Threshold: occurrence >= threshold → binary mask
    water_ever = occurrence.gte(occurrence_threshold).selfMask()

    # connected-component denoising：remove smaller than 10 pixels（~9000 m²）isolated patches
    # connectedPixelCount computeconnectedpixelsnumber，filter small fragments
    connected = water_ever.connectedPixelCount(maxSize=50)
    water_clean = water_ever.updateMask(connected.gte(10))

    # Vectorization
    vectors = water_clean.reduceToVectors(
        geometry=rough_bbox,
        scale=30,
        geometryType="polygon",
        eightConnected=True,
        labelProperty="water",
        maxPixels=1e8,
        bestEffort=True,
    )

    # Merge all polygons into a single geometry, then buffer
    merged = vectors.union(maxError=30)
    buffered = merged.geometry().buffer(buffer_m, maxError=30)

    # Wrap into FeatureCollection
    boundary_fc = ee.FeatureCollection([ee.Feature(buffered, {
        "site": "Gaocun-Sunkou",
        "source": "JRC/GSW1_4/GlobalSurfaceWater",
        "occurrence_threshold_pct": occurrence_threshold,
        "buffer_m": buffer_m,
        "description": "Tight boundary from JRC water occurrence (1984-2021)",
    })])

    return boundary_fc, occurrence


# =====================================================================================
# === Export functions ========================================================================
# =====================================================================================

def export_boundary_and_occurrence(
    occurrence_threshold: int = 5,
    buffer_m: int = 1000,
    drive_folder: str = "GaocunSunkou_WaterMasks",
) -> list:
    """Export boundary GeoJSON and occurrence GeoTIFF to Google Drive.

    Parameters
    ------
    occurrence_threshold : int
        Minimum occurrence threshold (%).
    buffer_m : int
        Outward buffer distance (m).
    drive_folder : str
        Google Drive target folder name.

    Returns
    ------
    tasks : list[tuple[str, ee.batch.Task]]
        List of submitted export tasks.
    """
    print(f"\n{'=' * 60}")
    print("Export JRC occurrence boundary for Gaocun-Sunkou")
    print(f"  Occurrence threshold: >= {occurrence_threshold}%")
    print(f"  Buffer: {buffer_m} m")
    print(f"  Drive folder: {drive_folder}")
    print(f"{'=' * 60}\n")

    boundary_fc, occurrence = build_occurrence_boundary(
        occurrence_threshold=occurrence_threshold,
        buffer_m=buffer_m,
    )

    tasks = []

    # --- export 1: boundary GeoJSON ---
    task_boundary = ee.batch.Export.table.toDrive(
        collection=boundary_fc,
        description="GaocunSunkou_JRC_boundary",
        folder=drive_folder,
        fileNamePrefix="GaocunSunkou_boundary",
        fileFormat="GeoJSON",
    )
    task_boundary.start()
    tasks.append(("boundary_geojson", task_boundary))
    print("Submitted: GaocunSunkou_boundary.geojson")

    time.sleep(1)

    rough_bbox = ee.Geometry.Rectangle(_ROUGH_BBOX_COORDS)

    # --- Export 2: occurrence GeoTIFF (visual reference)---
    task_occurrence = ee.batch.Export.image.toDrive(
        image=occurrence.toFloat(),
        description="GaocunSunkou_JRC_occurrence",
        folder=drive_folder,
        fileNamePrefix="GaocunSunkou_JRC_occurrence",
        scale=30,
        region=rough_bbox,
        maxPixels=1e9,
        crs="EPSG:4326",
    )
    task_occurrence.start()
    tasks.append(("occurrence_tif", task_occurrence))
    print("Submitted: GaocunSunkou_JRC_occurrence.tif")

    time.sleep(1)

    # --- Export 3: boundary also as SHP (for local GIS use)---
    task_shp = ee.batch.Export.table.toDrive(
        collection=boundary_fc,
        description="GaocunSunkou_JRC_boundary_shp",
        folder=drive_folder,
        fileNamePrefix="GaocunSunkou_boundary",
        fileFormat="SHP",
    )
    task_shp.start()
    tasks.append(("boundary_shp", task_shp))
    print("Submitted: GaocunSunkou_boundary.shp")

    print(f"\n{'=' * 60}")
    print(f"Submitted {len(tasks)} export tasks to Google Drive")
    print(f"Check status: https://code.earthengine.google.com/tasks")
    print(f"Download from Drive folder: '{drive_folder}'")
    print(f"{'=' * 60}")

    print("\n--- Next steps after download ---")
    print("1. Download GaocunSunkou_boundary.shp from Google Drive")
    print("2. Place in: data/GIS/Gaocun-Sunkou/Gaocun-Sunkou.shp")
    print("   (include .shx, .dbf, .prj sidecar files)")
    print("3. Run DSWE export: python -m src.gee_data.export_gaocun_sunkou_masks")
    print("   (will auto-detect Shapefile and use tight ROI)")

    return tasks


# =====================================================================================
# === Area statistics (optional, quick boundary sanity check) =========================================
# =====================================================================================

def print_area_stats(
    occurrence_threshold: int = 5,
    buffer_m: int = 1000,
):
    """Print boundary area statistics and compare with original bbox area."""
    boundary_fc, _ = build_occurrence_boundary(
        occurrence_threshold=occurrence_threshold,
        buffer_m=buffer_m,
    )

    rough_bbox = ee.Geometry.Rectangle(_ROUGH_BBOX_COORDS)
    boundary_area = boundary_fc.geometry().area(maxError=100).getInfo()
    bbox_area = rough_bbox.area(maxError=100).getInfo()
    boundary_km2 = boundary_area / 1e6
    bbox_km2 = bbox_area / 1e6
    ratio = boundary_km2 / bbox_km2 * 100

    print(f"\nArea statistics:")
    print(f"  Rough bbox:       {bbox_km2:8.1f} km^2")
    print(f"  Tight boundary:   {boundary_km2:8.1f} km^2")
    print(f"  Ratio:            {ratio:8.1f}%")
    print(f"  Reduction:        {100 - ratio:8.1f}%")


# =====================================================================================
# === CLI entry point ========================================================================
# =====================================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Export JRC occurrence-based tight boundary for Gaocun-Sunkou",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Default: occurrence >= 5%, buffer 1000m
    python -m src.gee_data.export_jrc_boundary

    # More conservative: only where water appeared > 10% of time
    python -m src.gee_data.export_jrc_boundary --occurrence-threshold 10

    # Tighter buffer
    python -m src.gee_data.export_jrc_boundary --buffer-m 500

    # Just check area stats (no export)
    python -m src.gee_data.export_jrc_boundary --stats-only
        """,
    )
    parser.add_argument(
        "--occurrence-threshold", type=int, default=5,
        help="Minimum water occurrence (%%) to include (default: 5)",
    )
    parser.add_argument(
        "--buffer-m", type=int, default=1000,
        help="Buffer distance in meters (default: 1000)",
    )
    parser.add_argument(
        "--drive-folder", default="GaocunSunkou_WaterMasks",
        help="Google Drive target folder name",
    )
    parser.add_argument(
        "--stats-only", action="store_true",
        help="Only print area statistics, do not export",
    )

    args = parser.parse_args()

    if not initialize_gee():
        return

    if args.stats_only:
        print_area_stats(
            occurrence_threshold=args.occurrence_threshold,
            buffer_m=args.buffer_m,
        )
    else:
        export_boundary_and_occurrence(
            occurrence_threshold=args.occurrence_threshold,
            buffer_m=args.buffer_m,
            drive_folder=args.drive_folder,
        )


if __name__ == "__main__":
    main()
