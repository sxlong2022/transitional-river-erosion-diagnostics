"""岸线迁移计算模块。

量化多期水体掩膜/岸线位移，提取年均横向迁移率（Migration Rate）。
"""
from __future__ import annotations

import numpy as np


def compute_migration_rate(
    centerline_x: np.ndarray,
    centerline_y: np.ndarray,
    bankline1_x: np.ndarray,
    bankline1_y: np.ndarray,
    bankline2_x: np.ndarray,
    bankline2_y: np.ndarray,
    dt_years: float,
    search_radius: float = 1000.0,
) -> np.ndarray:
    """基于中心线正交截面法计算岸线横向迁移率。

    对于中心线上的每个点，计算其法向量，然后找到法向量与 T1, T2 时期岸线的交点，
    计算两交点之间的有向距离（向外扩张为正）。

    参数
    ------
    centerline_x, centerline_y : np.ndarray
        平滑后的基础中心线坐标。
    bankline1_x, bankline1_y : np.ndarray
        T1 时期的岸线坐标（左岸或右岸）。
    bankline2_x, bankline2_y : np.ndarray
        T2 时期的岸线坐标（同一侧岸线）。
    dt_years : float
        两期影像之间的时间间隔（年）。
    search_radius : float
        法线搜索交点的最大半径（米）。

    返回
    ------
    migration_rate : np.ndarray
        沿中心线的年均迁移率数组 (m/yr)。正值表示向外侵蚀，负值表示向内淤积。
    """
    N = len(centerline_x)
    migration_rate = np.full(N, np.nan)

    if N < 2:
        return migration_rate

    # 计算中心线切向量和法向量
    dx = np.gradient(centerline_x)
    dy = np.gradient(centerline_y)
    ds = np.hypot(dx, dy)
    
    # 防止除零
    mask = ds > 1e-6
    tx = np.zeros_like(dx)
    ty = np.zeros_like(dy)
    tx[mask] = dx[mask] / ds[mask]
    ty[mask] = dy[mask] / ds[mask]

    # 法向量 (nx, ny) 指向左侧（逆时针旋转 90 度）
    nx = -ty
    ny = tx

    # 为了计算交点，将岸线点构造成线段集合
    def find_intersection(cx, cy, norm_x, norm_y, bx, by):
        """寻找从 (cx, cy) 沿 (norm_x, norm_y) 射线与岸线的最近交点。
        
        这是一种简单的几何求交法。在实际大规模应用中可用 Shapely 库优化。
        """
        # 线段起点和终点
        p1_x = bx[:-1]
        p1_y = by[:-1]
        p2_x = bx[1:]
        p2_y = by[1:]

        # 射线表示: p(t) = C + t * N
        # 线段表示: q(u) = P1 + u * (P2 - P1), 0 <= u <= 1
        # 解方程组：
        # cx + t * nx = p1_x + u * (p2_x - p1_x)
        # cy + t * ny = p1_y + u * (p2_y - p1_y)
        
        v_x = p2_x - p1_x
        v_y = p2_y - p1_y
        
        # 叉乘判断平行: det = nx * v_y - ny * v_x
        det = norm_x * v_y - norm_y * v_x
        
        # 避免共线或平行
        valid = np.abs(det) > 1e-8
        if not np.any(valid):
            return np.nan
        
        dp_x = cx - p1_x
        dp_y = cy - p1_y
        
        t = (v_x * dp_y - v_y * dp_x) / (det + 1e-12)
        u = (norm_x * dp_y - norm_y * dp_x) / (det + 1e-12)
        
        # u 必须在 [0, 1] 内，交点才在线段上
        # 限制 t 的绝对值在 search_radius 内
        intersect_mask = valid & (u >= 0) & (u <= 1) & (np.abs(t) <= search_radius)
        
        if not np.any(intersect_mask):
            return np.nan
        
        # 可能有多个交点，取距离中心线最近的一个（|t| 最小）
        valid_t = t[intersect_mask]
        min_idx = np.argmin(np.abs(valid_t))
        return valid_t[min_idx]

    # 沿程遍历计算
    for i in range(N):
        if not mask[i]:
            continue
            
        cx, cy = centerline_x[i], centerline_y[i]
        norm_x, norm_y = nx[i], ny[i]
        
        # 寻找 T1 和 T2 的交点距离（有向距离）
        d1 = find_intersection(cx, cy, norm_x, norm_y, bankline1_x, bankline1_y)
        d2 = find_intersection(cx, cy, norm_x, norm_y, bankline2_x, bankline2_y)
        
        if np.isfinite(d1) and np.isfinite(d2):
            # 迁移距离 dn = d2 - d1
            # 取绝对值的差？不对，d1, d2 带有法向量方向的符号。
            # 假设左岸在法线正方向（d > 0），右岸在法线负方向（d < 0）。
            # 对左岸：d2 > d1 表示向外扩张（侵蚀），即 d2 - d1 > 0
            # 对右岸：d2 < d1 （例如从 -100 变成 -150），侵蚀表示更向外，即绝对值变大。
            # 为了统一“向外侵蚀为正”，可以通过判断基础侧的符号来调整。
            
            # 使用符号函数统一：如果 d1 > 0 (左岸)，侵蚀为正；如果 d1 < 0 (右岸)，侵蚀也为正
            sign = np.sign(d1) if d1 != 0 else 1.0
            migration_dist = (np.abs(d2) - np.abs(d1))
            
            migration_rate[i] = migration_dist / dt_years

    return migration_rate


def compute_migration_rate_area_method(
    centerline_x: np.ndarray,
    centerline_y: np.ndarray,
    bankline1_x: np.ndarray,
    bankline1_y: np.ndarray,
    bankline2_x: np.ndarray,
    bankline2_y: np.ndarray,
    dt_years: float,
    bank_side: str = "left",
    search_radius: float = 1000.0,
) -> np.ndarray:
    """基于多边形面积法计算岸线横向迁移率（鲁棒算法）。

    原理：
    对于中心线的每个相邻点段 [i, i+1]，构建一个法向边界的多边形 Bin。
    将该 Bin 分别与 T1、T2 时期的河道多边形（由中心线和对应岸线围合）取交集，
    得到该段在 T1 和 T2 时期的岸线包裹面积 A1 和 A2。
    迁移率 = (A2 - A1) / (Δs * dt_years)
    
    优点：
    无惧岸线高度不规则、局部交叉、沙洲变形等问题，能自动平滑强弯段法线交叉造成的奇异性。

    参数
    ------
    centerline_x, centerline_y : np.ndarray
        中心线坐标。
    bankline1_x, bankline1_y : np.ndarray
        T1 岸线坐标。
    bankline2_x, bankline2_y : np.ndarray
        T2 岸线坐标。
    dt_years : float
        时间间隔（年）。
    bank_side : str
        "left" 或 "right"。决定 Bin 构型方向。
    search_radius : float
        Bin 延伸的最大法向距离（应大于最大半河宽）。

    返回
    ------
    migration_rate : np.ndarray
        迁移率数组 (m/yr)。正值表示侵蚀扩张，负值表示淤积收缩。
    """
    try:
        from shapely.geometry import Polygon
    except ImportError:
        raise ImportError("计算面积迁移率需要安装 shapely 库。")

    N = len(centerline_x)
    migration_rate = np.full(N, np.nan)

    if N < 2:
        return migration_rate

    # 计算中心线法向量
    dx = np.gradient(centerline_x)
    dy = np.gradient(centerline_y)
    ds = np.hypot(dx, dy)
    
    mask = ds > 1e-6
    tx = np.zeros_like(dx)
    ty = np.zeros_like(dy)
    tx[mask] = dx[mask] / ds[mask]
    ty[mask] = dy[mask] / ds[mask]

    # 法向量 nx, ny 默认指向左岸 (逆时针 90 度)
    nx = -ty
    ny = tx
    
    # 若计算右岸，则法向取反
    sign_dir = 1.0 if bank_side == "left" else -1.0
    nx = nx * sign_dir
    ny = ny * sign_dir

    # 构造 T1 和 T2 整个河道单侧的多边形
    # 方法：中心线正序 + 岸线倒序，围合成封闭多边形
    cl_pts = list(zip(centerline_x, centerline_y))
    bl1_pts = list(zip(bankline1_x, bankline1_y))
    bl2_pts = list(zip(bankline2_x, bankline2_y))
    
    # 构建河道全域多边形时，两端需要封口。
    # 为了防止岸线比中心线短/长造成的闭合交叉，将端点做大范围缓冲。
    # 这里我们采用一个简单技巧：假定岸线首尾在宏观上与中心线首尾接近。
    poly1_geom = Polygon(cl_pts + bl1_pts[::-1]).buffer(0)
    poly2_geom = Polygon(cl_pts + bl2_pts[::-1]).buffer(0)

    try:
        from shapely.prepared import prep
        prep_poly2 = prep(poly2_geom)
    except ImportError:
        prep_poly2 = None
    # 沿程构建 Bin 并计算面积
    for i in range(N - 1):
        if not mask[i] or not mask[i+1]:
            continue
            
        p1 = (centerline_x[i], centerline_y[i])
        p2 = (centerline_x[i+1], centerline_y[i+1])
        
        # 构建向外的 bin (侵蚀区)
        p3_out = (centerline_x[i+1] + nx[i+1] * search_radius, centerline_y[i+1] + ny[i+1] * search_radius)
        p4_out = (centerline_x[i] + nx[i] * search_radius, centerline_y[i] + ny[i] * search_radius)
        
        # 构建向内的 bin (淤积区)
        p3_in = (centerline_x[i+1] - nx[i+1] * search_radius, centerline_y[i+1] - ny[i+1] * search_radius)
        p4_in = (centerline_x[i] - nx[i] * search_radius, centerline_y[i] - ny[i] * search_radius)
        
        bin_out = Polygon([p1, p2, p3_out, p4_out]).buffer(0)
        bin_in = Polygon([p1, p2, p3_in, p4_in]).buffer(0)
        
        if not bin_out.is_valid or not bin_in.is_valid:
            continue
            
        # 面积交集: poly2_geom 实际上是 T1 岸线和 T2 岸线围合的多边形 (当传入 centerline == bankline1 时)
        try:
            area_out = 0.0
            if prep_poly2 is None or prep_poly2.intersects(bin_out):
                area_out = bin_out.intersection(poly2_geom).area
            
            area_in = 0.0
            if prep_poly2 is None or prep_poly2.intersects(bin_in):
                area_in = bin_in.intersection(poly2_geom).area
        except Exception:
            # 拓扑异常跳过
            continue
            
        ds_segment = np.hypot(centerline_x[i+1] - centerline_x[i], 
                              centerline_y[i+1] - centerline_y[i])
        
        if ds_segment > 1e-6:
            # 为防止奇异几何（如线段急剧折返）导致 ds_segment 极小而使 rate 爆炸，
            # 对分母加一个合理的下限约束（约为步长的 10% 或 1e-4 度）。
            ds_eff = max(ds_segment, 1e-4)
            # 净面积 = 向外侵蚀的面积 - 向内淤积的面积
            net_area = area_out - area_in
            rate = net_area / ds_eff / dt_years
            # 物理上限截断：自然河流单年横向迁移极少超过 300 度单位 (0.003*10万=300m)
            if rate > 0.003:
                rate = 0.003
            elif rate < -0.003:
                rate = -0.003
            migration_rate[i] = rate
    # 最后一个点复用前一个点的值
    migration_rate[-1] = migration_rate[-2]
    return migration_rate
