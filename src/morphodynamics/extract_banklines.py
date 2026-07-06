"""从水体掩膜提取左右岸线边界的多边形与折线。

提取每年 Active Channel 掩膜的外部轮廓，
用于支持基于面积法 (Area-based) 的岸线迁移率计算。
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
    """从二值栅格中提取最大连通水体/活动槽的多边形边界。

    参数
    ------
    mask_path : str | Path
        掩膜文件路径。掩膜中 >0 的像元被视为活动河槽。

    返回
    ------
    geom : Polygon | MultiPolygon
        代表河流主槽外部边界的地理多边形（采用栅格地理坐标）。
    """
    if rasterio is None:
        raise ImportError("需要安装 rasterio 和 shapely 库才能提取岸线多边形。")
        
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
        transform = src.transform
        
    # 提取连通域多边形
    # 将大于 0 的值作为前景
    mask_binary = (mask > 0).astype("uint8")
    
    if np.sum(mask_binary) == 0:
        return None

    # 生成多边形集合
    geoms = []
    for geom_dict, val in shapes(mask_binary, mask=(mask_binary==1), transform=transform):
        # 忽略极小面积的碎片（例如小于 10 个像元）
        poly = Polygon(geom_dict["coordinates"][0])
        if poly.area > (10 * transform[0] * -transform[4]):
            # 构建带孔洞的多边形
            if len(geom_dict["coordinates"]) > 1:
                interiors = geom_dict["coordinates"][1:]
                poly = Polygon(geom_dict["coordinates"][0], interiors)
            geoms.append(poly)
            
    if not geoms:
        return None
        
    # 融合所有重叠多边形
    merged = unary_union(geoms)
    
    # 提取最大的主多边形（过滤掉孤立小水洼）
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
    """将闭合的河道多边形边界拆分为左岸和右岸线。

    拓扑学鲁棒判定法：
    1. 将多边形强制转换为逆时针 (CCW) 方向。
    2. 对于 CCW 多边形，沿边界行进时内部始终在左侧。
    3. 因此，从 inlet 沿 CCW 边界走到 outlet 的路径，其左侧是河道内部，这正是“左岸”的定义（顺水流方向，河道在左）。
    4. 同理，从 outlet 沿 CCW 边界走回 inlet 的路径是右岸。

    参数
    ------
    river_poly : Polygon
    inlet_pt : tuple[float, float]
    outlet_pt : tuple[float, float]

    返回
    ------
    left_bank, right_bank : LineString
    """
    from shapely.geometry.polygon import orient
    from shapely.geometry import Point
    from shapely.ops import substring, linemerge

    if Polygon is None:
        raise ImportError("需要安装 shapely。")

    # 强制外环为逆时针 (CCW)
    ccw_poly = orient(river_poly, sign=1.0)
    boundary = ccw_poly.exterior
    
    p_in = Point(inlet_pt)
    p_out = Point(outlet_pt)
    
    d_in = boundary.project(p_in)
    d_out = boundary.project(p_out)
    
    # 拓扑规律：
    # CCW 多边形边界的内侧（水体）始终在前进方向的左侧。
    # 顺水流方向是从 inlet 到 outlet。
    # - 沿着右岸顺流而下时，水体在左侧，这与 CCW 路径方向一致。因此，从 d_in 沿 CCW 走向 d_out 的路径是右岸。
    # - 沿着左岸顺流而下时，水体在右侧，这与 CCW 路径方向相反。因此，从 d_out 沿 CCW 走向 d_in 的路径是左岸。
    
    if d_in < d_out:
        # d_in 到 d_out (不跨越0点) 是右岸
        right_bank = substring(boundary, d_in, d_out)
        
        # d_out 到 d_in (跨越0点) 是左岸 (CCW方向从outlet到inlet)
        left_part1 = substring(boundary, d_out, boundary.length)
        left_part2 = substring(boundary, 0, d_in)
        left_bank_ccw = LineString(list(left_part1.coords) + list(left_part2.coords)[1:])
    else:
        # d_in > d_out
        # d_in 到 d_out (跨越0点) 是右岸
        right_part1 = substring(boundary, d_in, boundary.length)
        right_part2 = substring(boundary, 0, d_out)
        right_bank = LineString(list(right_part1.coords) + list(right_part2.coords)[1:])
        
        # d_out 到 d_in (不跨越0点) 是左岸
        left_bank_ccw = substring(boundary, d_out, d_in)
        
    # 左岸提取出来是从 outlet 到 inlet 的方向，需要反转为顺流方向 (inlet 到 outlet)
    left_bank = LineString(list(left_bank_ccw.coords)[::-1])
        
    return left_bank, right_bank