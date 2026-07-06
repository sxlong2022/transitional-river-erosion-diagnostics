"""
Multi-reach annual mask export to Google Drive (water mask or active channel mask)

Supports exporting pure water masks (DSWE) or active channel masks (Active Channel = Water + Bare Sand).
Compute water using the Jones DSWE method from Landsat Collection 2, with NDVI-assisted bare sand extraction.

Usage:
    python -m src.gee_data.export_multireach_masks --site Gaocun-Sunkou --mask-type active_channel
    python -m src.gee_data.export_multireach_masks --site Yellowstone --mask-type water
"""
from __future__ import annotations

import argparse
import sys
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
import time
from pathlib import Path

import ee


# =====================================================================================
# === GEE initialization ======================================================================
# =====================================================================================

def initialize_gee():
    """Initialize Google Earth Engine."""
    try:
        ee.Initialize(project="hip-apricot-453400-m1")
        print("Google Earth Engine initialized successfully.")
        return True
    except Exception as e:
        print(f"Error initializing Google Earth Engine: {e}")
        print("Please run 'earthengine authenticate' first.")
        return False


# =====================================================================================
# === Boundary polygon definition ==================================================================
# =====================================================================================

from src.config import REACHES

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data"

def get_roi(site: str = "Gaocun-Sunkou") -> ee.Geometry:
    """fromlocal Shapefile or GeoJSON read sitepointsboundary convertas EE Geometry。

    Search order (prefer filtered version):
        1. data/GIS/{site}/{site_compact}_boundary_filtered.shp
        ...
        7. Fallback lat/lon hard-coded bbox (from config.py)
    """
    gis_dir = DATA_ROOT / "GIS"

    # --- Try Shapefile ---
    site_compact = site.replace("-", "")
    shp_candidates = [
        gis_dir / site / f"{site_compact}_boundary_filtered.shp",
        gis_dir / site / f"{site_compact}_boundary.shp",
        gis_dir / site / f"{site}.shp",
        gis_dir / f"{site}.shp",
    ]
    for shp_path in shp_candidates:
        if shp_path.exists():
            return _load_shp_roi(shp_path)

    # --- Try GeoJSON ---
    geojson_candidates = [
        gis_dir / site / f"{site_compact}_boundary_filtered.geojson",
        gis_dir / site / f"{site_compact}_boundary.geojson",
        gis_dir / site / f"{site}.geojson",
        gis_dir / f"{site}.geojson",
    ]
    for geojson_path in geojson_candidates:
        if geojson_path.exists():
            return _load_geojson_roi(geojson_path)

    # --- Fallback bbox (from config.py) ---
    print(f"WARNING: No boundary file found in {gis_dir}")
    print(f"  Searched: {', '.join(str(p.name) for p in shp_candidates + geojson_candidates)}")
    
    if site in REACHES and "bbox" in REACHES[site]:
        bbox = REACHES[site]["bbox"] # [lon_min, lat_min, lon_max, lat_max]
        lon_min, lat_min, lon_max, lat_max = bbox
        fallback_coords = [
            [lon_min, lat_min],
            [lon_max, lat_min],
            [lon_max, lat_max],
            [lon_min, lat_max],
            [lon_min, lat_min],
        ]
        print(f"  Using fallback bounding box from config.py: {bbox}.")
        return ee.Geometry.Polygon([fallback_coords])
    else:
        raise ValueError(f"Site '{site}' boundary not found, and no fallback bbox in config.py")


def _load_shp_roi(shp_path: Path) -> ee.Geometry:
    """Read ROI polygon from Shapefile."""
    try:
        import fiona
    except ImportError:
        print("Warning: fiona not available, falling back to hardcoded bbox.")
        return ee.Geometry.Polygon([_GAOCUN_SUNKOU_FALLBACK_BBOX])

    print(f"Using Shapefile ROI: {shp_path}")

    with fiona.open(shp_path) as src:
        if len(src) == 0:
            raise ValueError(f"Shapefile has no features: {shp_path}")

        feat = next(iter(src))
        geom = feat["geometry"]
        if geom is None:
            raise ValueError(f"Feature geometry is null: {shp_path}")

        return _geom_dict_to_ee(geom, str(shp_path))


def _load_geojson_roi(geojson_path: Path) -> ee.Geometry:
    """Read ROI polygon from GeoJSON file."""
    import json

    print(f"Using GeoJSON ROI: {geojson_path}")

    with open(geojson_path, encoding="utf-8") as f:
        data = json.load(f)

    # GeoJSON may be FeatureCollection or Feature orbare Geometry
    if data.get("type") == "FeatureCollection":
        features = data.get("features", [])
        if not features:
            raise ValueError(f"GeoJSON has no features: {geojson_path}")
        geom = features[0].get("geometry")
    elif data.get("type") == "Feature":
        geom = data.get("geometry")
    else:
        geom = data  # bare Geometry

    if geom is None:
        raise ValueError(f"GeoJSON geometry is null: {geojson_path}")

    return _geom_dict_to_ee(geom, str(geojson_path))


def _geom_dict_to_ee(geom: dict, source: str) -> ee.Geometry:
    """Convert GeoJSON-style geometry dict to ee.Geometry.Polygon."""
    gtype = geom.get("type")
    coords = geom.get("coordinates")

    if gtype == "Polygon":
        outer = coords[0]
    elif gtype == "MultiPolygon":
        # Take largest polygon (outer ring with largest area)
        outer = max(coords, key=lambda poly: len(poly[0]))[0]
    else:
        raise ValueError(f"Unsupported geometry type '{gtype}' in {source}")

    coords_2d = [[x, y] for (x, y, *_) in outer]
    return ee.Geometry.Polygon([coords_2d])


# =====================================================================================
# === Jones DSWE and active channel mask computation ===================================================
# =====================================================================================

def compute_mask(image, water_level: int = 2, mask_type: str = "water"):
    """
    Compute mask (water mask or active channel mask).

    Parameters:
    mask_type: "water" (water only) or "active_channel" (water + exposed sand bars)
    water_level: DSWE water confidence level (1-4)
    """
    image = ee.Image(image)

    blue = image.select("SR_B2")
    green = image.select("SR_B3")
    red = image.select("SR_B4")
    nir = image.select("SR_B5")
    swir1 = image.select("SR_B6")
    swir2 = image.select("SR_B7")

    # Water indices
    mndwi = green.subtract(swir1).divide(green.add(swir1))
    mbsrv = green.add(red)
    mbsrn = nir.add(swir1)
    ndvi = nir.subtract(red).divide(nir.add(red))
    awesh = (blue.add(green.multiply(2.5))
             .subtract(mbsrn.multiply(1.5))
             .subtract(swir2.multiply(0.25)))

    # DSWE 5 tests (Jones et al. 2019)
    t1 = mndwi.gt(0.124).toInt()
    t2 = mbsrv.gt(mbsrn).toInt()
    t3 = awesh.gt(0).toInt()
    t4 = (mndwi.gt(-0.44).And(swir1.lt(0.09))
          .And(nir.lt(0.15)).And(ndvi.lt(0.7)).toInt())
    t5 = (mndwi.gt(-0.5).And(blue.lt(0.1)).And(swir1.lt(0.3))
          .And(swir2.lt(0.1)).And(nir.lt(0.25)).toInt())

    # 5-digit decimal encoding
    t_code = (t1.add(t2.multiply(10)).add(t3.multiply(100))
              .add(t4.multiply(1000)).add(t5.multiply(10000)))

    dswe = ee.Image(0).toInt()

    # High confidence water (class 1)
    high_conf = (t_code.eq(1111).Or(t_code.eq(10111))
                 .Or(t_code.eq(11101)).Or(t_code.eq(11110))
                 .Or(t_code.eq(11111)))
    dswe = dswe.where(high_conf, 1)

    # Moderate confidence water (class 2)
    mod_conf = (
        t_code.eq(111).Or(t_code.eq(1011)).Or(t_code.eq(1101)).Or(t_code.eq(1110))
        .Or(t_code.eq(10011)).Or(t_code.eq(10101)).Or(t_code.eq(10110))
        .Or(t_code.eq(11001)).Or(t_code.eq(11010)).Or(t_code.eq(11100))
    )
    dswe = dswe.where(mod_conf, 2)

    # Potential wetland (class 3)
    dswe = dswe.where(t_code.eq(11000), 3)

    # Low confidence water (class 4)
    low_conf = (
        t_code.eq(11).Or(t_code.eq(101)).Or(t_code.eq(110))
        .Or(t_code.eq(1001)).Or(t_code.eq(1010)).Or(t_code.eq(1100))
        .Or(t_code.eq(10000)).Or(t_code.eq(10001))
        .Or(t_code.eq(10010)).Or(t_code.eq(10100))
    )
    dswe = dswe.where(low_conf, 4)

    water_mask = dswe.gte(1).And(dswe.lte(water_level))
    
    if mask_type == "active_channel":
        # Extract bare sand: pixels with NDVI < 0.2 and not classified as water
        bare_sand = ndvi.lt(0.2).And(water_mask.Not())
        final_mask = water_mask.Or(bare_sand)
        return final_mask.rename("active_channel_mask")
    else:
        return water_mask.rename("water_mask")


def get_landsat_collection(year: int, roi: ee.Geometry,
                           start_date: str, end_date: str):
    """get specifiedYear Landsat Collection 2 Level-2 numberaccording to。"""

    if year <= 1984:
        collection_id = "LANDSAT/LT04/C02/T1_L2"
        sensor = "L4"
    elif year <= 2012:
        if year <= 1999:
            collection_id = "LANDSAT/LT05/C02/T1_L2"
            sensor = "L5"
        else:
            collection_id = "LANDSAT/LE07/C02/T1_L2"
            sensor = "L7"
    elif year <= 2021:
        collection_id = "LANDSAT/LC08/C02/T1_L2"
        sensor = "L8"
    else:
        collection_id = "LANDSAT/LC09/C02/T1_L2"
        sensor = "L9"

    if sensor in ["L4", "L5", "L7"]:
        def rename_bands(img):
            img = ee.Image(img)
            spec = img.select(
                ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"],
                ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
            )
            band_names = img.bandNames()
            qa_exists = band_names.contains("QA_PIXEL")

            def _with_qa():
                return spec.addBands(img.select("QA_PIXEL"))

            def _no_qa():
                return spec

            out = ee.Image(ee.Algorithms.If(qa_exists, _with_qa(), _no_qa()))
            return out.copyProperties(img, ["system:time_start"])

        collection = (ee.ImageCollection(collection_id)
                      .filterBounds(roi)
                      .filterDate(start_date, end_date)
                      .map(rename_bands))
    else:
        collection = (ee.ImageCollection(collection_id)
                      .filterBounds(roi)
                      .filterDate(start_date, end_date))

    return collection, sensor


def scale_landsat(image):
    """Apply Landsat C2 L2 scaling factors."""
    optical = image.select("SR_B.").multiply(0.0000275).add(-0.2)
    return optical.copyProperties(image, ["system:time_start"])


def mask_clouds(image):
    """use QA_PIXEL for cloud masking；ifimagenotcontains QA_PIXEL return as-isReturns。"""
    image = ee.Image(image)
    band_names = image.bandNames()
    qa_exists = band_names.contains("QA_PIXEL")

    def _apply_mask(img):
        qa = img.select("QA_PIXEL")
        cloud_mask = (qa.bitwiseAnd(1 << 3).eq(0)
                      .And(qa.bitwiseAnd(1 << 4).eq(0)))
        return img.updateMask(cloud_mask)

    def _no_mask(img):
        return img

    return ee.Image(
        ee.Algorithms.If(qa_exists, _apply_mask(image), _no_mask(image))
    )


# =====================================================================================
# === Main export function ======================================================================
# =====================================================================================

def export_annual_masks(
    site: str = "Gaocun-Sunkou",
    start_year: int = 2000,
    end_year: int = 2025,
    water_level: int = 2,
    mask_type: str = "water",
    drive_folder: str = "River_Masks",
):
    """
    Export annual water/active channel masks to Google Drive.

    Parameters
    ------
    site : str
        Site name, default "Gaocun-Sunkou".
    start_year : int
        startYear。
    end_year : int
        endYear。
    water_level : int
        DSWE water confidence level (1-4).
    mask_type : str
        "water" or "active_channel".
    drive_folder : str
        Google Drive target folder name.
    """
    roi = get_roi(site)

    print(f"\n{'=' * 60}")
    print(f"Export {site} {mask_type} masks to Google Drive")
    print(f"Time range: {start_year} - {end_year}")
    print(f"Water Level: {water_level}, Mask Type: {mask_type}")
    print(f"Drive folder: {drive_folder}")
    print(f"{'=' * 60}\n")

    tasks = []

    for year in range(start_year, end_year + 1):
        start_date = f"{year}-01-01"
        end_date = f"{year}-12-31"

        print(f"Processing {year}...")

        try:
            collection, sensor = get_landsat_collection(
                year, roi, start_date, end_date
            )

            count = collection.size().getInfo()
            if count == 0:
                print(f"  WARNING: No images available for {year}, skipping.")
                continue

            print(f"  Found {count} {sensor} images")

            collection = collection.map(mask_clouds).map(scale_landsat)
            composite = collection.median()
            export_mask = compute_mask(composite, water_level=water_level, mask_type=mask_type)
            export_mask = export_mask.clip(roi).toUint8()

            task_name = f"{site}_{year}_{mask_type}"

            task = ee.batch.Export.image.toDrive(
                image=export_mask,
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

            print(f"  Submitted export task: {task_name}")

            # Avoid API rate limiting
            time.sleep(1)

        except Exception as e:
            print(f"  ERROR processing {year}: {e}")
            continue

    print(f"\n{'=' * 60}")
    print(f"Submitted {len(tasks)} export tasks to Google Drive")
    print(f"Check status: https://code.earthengine.google.com/tasks")
    print(f"Download from Drive folder: '{drive_folder}'")
    print(f"{'=' * 60}")

    return tasks


# =====================================================================================
# === CLI entry point ========================================================================
# =====================================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Export multi-reach masks to Google Drive",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m src.gee_data.export_multireach_masks --site Gaocun-Sunkou --mask-type active_channel
    python -m src.gee_data.export_multireach_masks --site Yellowstone --mask-type water
        """,
    )
    parser.add_argument("--site", default="Gaocun-Sunkou",
                        help="Site name (default: Gaocun-Sunkou)")
    parser.add_argument("--start-year", type=int, default=2000,
                        help="Start year (default: 2000)")
    parser.add_argument("--end-year", type=int, default=2025,
                        help="End year (default: 2025)")
    parser.add_argument("--water-level", type=int, default=2,
                        choices=[1, 2, 3, 4],
                        help="DSWE confidence level (1=high, 2=moderate, 3=wetland, 4=low)")
    parser.add_argument("--mask-type", default="active_channel",
                        choices=["water", "active_channel"],
                        help="Type of mask to export: 'water' or 'active_channel'")
    parser.add_argument("--drive-folder", default="River_Masks",
                        help="Google Drive target folder name")

    args = parser.parse_args()

    if not initialize_gee():
        return

    export_annual_masks(
        site=args.site,
        start_year=args.start_year,
        end_year=args.end_year,
        water_level=args.water_level,
        mask_type=args.mask_type,
        drive_folder=args.drive_folder,
    )


if __name__ == "__main__":
    main()
