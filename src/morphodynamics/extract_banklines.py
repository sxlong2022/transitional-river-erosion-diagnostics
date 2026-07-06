"""Extract left and right bankline boundaries as polylines and polygons from water masks.

Extract outeroutline of the annual Active Channel mask,
to support area-based bankline migration rate computation.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

try:
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import Polygon, MultiPolygon, LineString, Point
    from shapely.ops import unary_union, linemerge
except ImportError:
    rasterio = None
    Polygon = None


def extract_active_channel_polygon(mask_path: str | Path) -> Polygon | MultiPolygon | None:
    """Extract polygon boundary of the largest connected water body/active channel from a binary raster.

    Parameters
    ------
    mask_path : str | Path
        Mask file path. Pixels with value >0 are treated as active channel.

    Returns
    ------
    geom : Polygon | MultiPolygon
        Geographic polygon representing the outer boundary of the main river channel (in raster geographic coordinates).
    """
    if rasterio is None:
        raise ImportError("rasterio and shapely libraries are required for extracting bankline polygons.")
        
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
        transform = src.transform
        
    # Extract connected-component polygons
    # Treat values > 0 as foreground
    mask_binary = (mask > 0).astype("uint8")
    
    if np.sum(mask_binary) == 0:
        return None

    # generate polygon collection
    geoms = []
    for geom_dict, val in shapes(mask_binary, mask=(mask_binary==1), transform=transform):
        # Ignore very small-area fragments (e.g., fewer than 10 pixels)
        poly = Polygon(geom_dict["coordinates"][0])
        if poly.area > (10 * transform[0] * -transform[4]):
            # Construct polygon with holes
            if len(geom_dict["coordinates"]) > 1:
                interiors = geom_dict["coordinates"][1:]
                poly = Polygon(geom_dict["coordinates"][0], interiors)
            geoms.append(poly)
            
    if not geoms:
        return None
        
    # Merge all overlapping polygons
    merged = unary_union(geoms)
    
    # Extract the largest main polygon (filter out isolated small puddles)
    if isinstance(merged, MultiPolygon):
        main_poly = max(merged.geoms, key=lambda p: p.area)
    else:
        main_poly = merged
        
    return main_poly


def extract_left_right_banklines(
    river_poly: Polygon,
    inlet_pt: tuple[float, float],
    outlet_pt: tuple[float, float]
) -> tuple[LineString, LineString]:
    """Split the closed river-polygon boundary into left and right banklines.

    Topologically robust determination method:
    1. Force polygon to counter-clockwise (CCW) orientation.
    2. For a CCW polygon, the interior is always on the left when traversing the boundary.
    3. therefore，from inlet sorted along CCW boundary walk to outlet path，its left side is the channel interior，this is exactly“left bank”conventiondefinition（downstream direction，channelatleft）。
    4. Similarly, from outlet to inlet along the CCW boundary is the right bank.

    Parameters
    ------
    river_poly : Polygon
    inlet_pt : tuple[float, float]
    outlet_pt : tuple[float, float]

    Returns
    ------
    left_bank, right_bank : LineString
    """
    from shapely.geometry.polygon import orient
    from shapely.geometry import Point
    from shapely.ops import substring, linemerge

    if Polygon is None:
        raise ImportError("requires shapely。")

    # Force outer ring to be counter-clockwise (CCW)
    ccw_poly = orient(river_poly, sign=1.0)
    boundary = ccw_poly.exterior
    
    p_in = Point(inlet_pt)
    p_out = Point(outlet_pt)
    
    d_in = boundary.project(p_in)
    d_out = boundary.project(p_out)
    
    # Topological rule:
    # For a CCW polygon boundary, the interior (water) is always on the left when moving forward.
    # Flow direction is from inlet to outlet.
    # - Moving downstream along the right bank, water is on the left, matching the CCW direction. Thus inlet→outlet along CCW gives the right bank.
    # - Moving downstream along the left bank, water is on the right, opposite to CCW direction. Thus outlet→inlet along CCW gives the left bank.
    
    if d_in < d_out:
        # d_in to d_out (not crossing0points) isright bank
        right_bank = substring(boundary, d_in, d_out)
        
        # d_out to d_in (crossing0points) isleft bank (CCWdirectionfromoutlettoinlet)
        left_part1 = substring(boundary, d_out, boundary.length)
        left_part2 = substring(boundary, 0, d_in)
        left_bank_ccw = LineString(list(left_part1.coords) + list(left_part2.coords)[1:])
    else:
        # d_in > d_out
        # d_in to d_out (crossing0points) isright bank
        right_part1 = substring(boundary, d_in, boundary.length)
        right_part2 = substring(boundary, 0, d_out)
        right_bank = LineString(list(right_part1.coords) + list(right_part2.coords)[1:])
        
        # d_out to d_in (not crossing0points) isleft bank
        left_bank_ccw = substring(boundary, d_out, d_in)
        
    # Left-bank extraction runs from outlet to inlet; reverse to flow direction (inlet to outlet).
    left_bank = LineString(list(left_bank_ccw.coords)[::-1])
        
    return left_bank, right_bank