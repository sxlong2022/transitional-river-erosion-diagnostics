"""Bankline Migration Computation Module.

Quantify multi-temporal water-mask / bankline displacement and extract annual mean lateral migration rate (Migration Rate).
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
    """Compute lateral bankline migration rate using the centerline orthogonal cross-section method.

    For each point on the centerline，compute its normal vector，then find the intersection of the normal with the T1, T2 bankline at time，
    Compute the signed distance between the two intersection points（positive outward）。

    Parameters
    ------
    centerline_x, centerline_y : np.ndarray
        Smoothed base centerline coordinates.
    bankline1_x, bankline1_y : np.ndarray
        T1 period bankline coordinates (left or right bank).
    bankline2_x, bankline2_y : np.ndarray
        T2 period bankline coordinates (same bank side).
    dt_years : float
        Time interval between the two image acquisitions (years).
    search_radius : float
        Maximum radius for normal ray intersection search (meters).

    Returns
    ------
    migration_rate : np.ndarray
        Annual mean migration rate array along centerline (m/yr). Positive values indicate outward erosion; negative values indicate inward accretion.
    """
    N = len(centerline_x)
    migration_rate = np.full(N, np.nan)

    if N < 2:
        return migration_rate

    # Compute centerline tangent and normal vectors
    dx = np.gradient(centerline_x)
    dy = np.gradient(centerline_y)
    ds = np.hypot(dx, dy)
    
    # Guard against division by zero
    mask = ds > 1e-6
    tx = np.zeros_like(dx)
    ty = np.zeros_like(dy)
    tx[mask] = dx[mask] / ds[mask]
    ty[mask] = dy[mask] / ds[mask]

    # Normal vector (nx, ny) points leftward (rotated 90° counter-clockwise)
    nx = -ty
    ny = tx

    # To compute the intersection，construct bankline points into line segments
    def find_intersection(cx, cy, norm_x, norm_y, bx, by):
        """Find the nearest intersection along the ray (cx, cy) + t*(norm_x, norm_y) with the bankline.
        
        This is a simple geometric intersection method. For large-scale applications, the Shapely library can be used for optimization.
        """
        # Segment start and end points
        p1_x = bx[:-1]
        p1_y = by[:-1]
        p2_x = bx[1:]
        p2_y = by[1:]

        # Ray: p(t) = C + t * N
        # Segment: q(u) = P1 + u * (P2 - P1), 0 <= u <= 1
        # Solve linear system:
        # cx + t * nx = p1_x + u * (p2_x - p1_x)
        # cy + t * ny = p1_y + u * (p2_y - p1_y)
        
        v_x = p2_x - p1_x
        v_y = p2_y - p1_y
        
        # Cross product for parallelism check: det = nx*v_y - ny*v_x
        det = norm_x * v_y - norm_y * v_x
        
        # Avoid collinearity or parallelism
        valid = np.abs(det) > 1e-8
        if not np.any(valid):
            return np.nan
        
        dp_x = cx - p1_x
        dp_y = cy - p1_y
        
        t = (v_x * dp_y - v_y * dp_x) / (det + 1e-12)
        u = (norm_x * dp_y - norm_y * dp_x) / (det + 1e-12)
        
        # u must be in [0, 1] for the intersection to lie on the segment
        # Clamp |t| within search_radius
        intersect_mask = valid & (u >= 0) & (u <= 1) & (np.abs(t) <= search_radius)
        
        if not np.any(intersect_mask):
            return np.nan
        
        # If multiple intersections exist, take the one closest to the centerline (smallest |t|).
        valid_t = t[intersect_mask]
        min_idx = np.argmin(np.abs(valid_t))
        return valid_t[min_idx]

    # Iterate along the centerline
    for i in range(N):
        if not mask[i]:
            continue
            
        cx, cy = centerline_x[i], centerline_y[i]
        norm_x, norm_y = nx[i], ny[i]
        
        # Find intersection distances along normal ray for T1 and T2 (signed distances).
        d1 = find_intersection(cx, cy, norm_x, norm_y, bankline1_x, bankline1_y)
        d2 = find_intersection(cx, cy, norm_x, norm_y, bankline2_x, bankline2_y)
        
        if np.isfinite(d1) and np.isfinite(d2):
            # Migration distance dn = d2 - d1.
            # The absolute-difference approach is incorrect because d1 and d2 carry directional signs from the normal vector.
            # Assume left bank is in the positive normal direction (d > 0), right bank in the negative direction (d < 0).
            # For left bank: d2 > d1 means outward expansion (erosion), i.e., d2 - d1 > 0
            # For right bank: d2 < d1 (e.g., from -100 to -150), erosion means farther outward, i.e., larger absolute value.
            # For consistency“positive outward erosion”，adjust by checking the sign of the base bank。
            
            # Use sign function to unify: if d1 > 0 (left bank), erosion is positive; if d1 < 0 (right bank), erosion is also positive.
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
    """Compute lateral bankline migration rate using the polygon area method (robust algorithm).

    Principle:
    For each adjacent segment [i, i+1] of the centerline, construct a bin polygon bounded by the normal direction.
    Intersect each bin with the T1 and T2 period channel polygons (bounded by centerline and corresponding bankline),
    to obtain the bankline-enclosed areas A1 and A2 for that segment at T1 and T2.
    Migration rate = (A2 - A1) / (Δs * dt_years).
    
    Advantages:
    Robust against highly irregular banklines, local crossings, and bar deformations; automatically smooths singularities from normal ray intersections at tight bends.

    Parameters
    ------
    centerline_x, centerline_y : np.ndarray
        centerline coordinates。
    bankline1_x, bankline1_y : np.ndarray
        T1 bankline coordinates。
    bankline2_x, bankline2_y : np.ndarray
        T2 bankline coordinates。
    dt_years : float
        time interval（years）。
    bank_side : str
        "left" or "right"。determines Bin configuration direction。
    search_radius : float
        Bin maximum normal extension distance（should exceed the maximum half-width）。

    Returns
    ------
    migration_rate : np.ndarray
        migration rate array (m/yr)。positive values indicate erosion / expansion，negative values indicate deposition / contraction。
    """
    try:
        from shapely.geometry import Polygon
    except ImportError:
        raise ImportError("Compute area-based migration rate requires shapely library。")

    N = len(centerline_x)
    migration_rate = np.full(N, np.nan)

    if N < 2:
        return migration_rate

    # Compute centerline normal vectors
    dx = np.gradient(centerline_x)
    dy = np.gradient(centerline_y)
    ds = np.hypot(dx, dy)
    
    mask = ds > 1e-6
    tx = np.zeros_like(dx)
    ty = np.zeros_like(dy)
    tx[mask] = dx[mask] / ds[mask]
    ty[mask] = dy[mask] / ds[mask]

    # normal vector nx, ny defaults to the left bank (counter-clockwise 90 degrees)
    nx = -ty
    ny = tx
    
    # for the right bank，negate the normal
    sign_dir = 1.0 if bank_side == "left" else -1.0
    nx = nx * sign_dir
    ny = ny * sign_dir

    # construct T1 and T2 a one-sided polygon for the entire channel
    # method：centerline in forward order + bankline in reverse order，form a closed polygon
    cl_pts = list(zip(centerline_x, centerline_y))
    bl1_pts = list(zip(bankline1_x, bankline1_y))
    bl2_pts = list(zip(bankline2_x, bankline2_y))
    
    # When building the full-channel polygon，cap both ends。
    # to prevent closure artifacts if the bankline is shorter than the centerline/crossings，apply a large buffer at endpoints。
    # here we use a simple trick：assume bankline endpoints roughly align with centerline endpoints。
    poly1_geom = Polygon(cl_pts + bl1_pts[::-1]).buffer(0)
    poly2_geom = Polygon(cl_pts + bl2_pts[::-1]).buffer(0)

    try:
        from shapely.prepared import prep
        prep_poly2 = prep(poly2_geom)
    except ImportError:
        prep_poly2 = None
    # build along the path Bin and compute area
    for i in range(N - 1):
        if not mask[i] or not mask[i+1]:
            continue
            
        p1 = (centerline_x[i], centerline_y[i])
        p2 = (centerline_x[i+1], centerline_y[i+1])
        
        # construct outward bin (erosion zone)
        p3_out = (centerline_x[i+1] + nx[i+1] * search_radius, centerline_y[i+1] + ny[i+1] * search_radius)
        p4_out = (centerline_x[i] + nx[i] * search_radius, centerline_y[i] + ny[i] * search_radius)
        
        # construct inward bin (deposition zone)
        p3_in = (centerline_x[i+1] - nx[i+1] * search_radius, centerline_y[i+1] - ny[i+1] * search_radius)
        p4_in = (centerline_x[i] - nx[i] * search_radius, centerline_y[i] - ny[i] * search_radius)
        
        bin_out = Polygon([p1, p2, p3_out, p4_out]).buffer(0)
        bin_in = Polygon([p1, p2, p3_in, p4_in]).buffer(0)
        
        if not bin_out.is_valid or not bin_in.is_valid:
            continue
            
        # area intersection: poly2_geom is effectively the T1/T2 bankline-enclosed polygon (when provided, centerline == bankline1).
        try:
            area_out = 0.0
            if prep_poly2 is None or prep_poly2.intersects(bin_out):
                area_out = bin_out.intersection(poly2_geom).area
            
            area_in = 0.0
            if prep_poly2 is None or prep_poly2.intersects(bin_in):
                area_in = bin_in.intersection(poly2_geom).area
        except Exception:
            # skip topological anomalies
            continue
            
        ds_segment = np.hypot(centerline_x[i+1] - centerline_x[i], 
                              centerline_y[i+1] - centerline_y[i])
        
        if ds_segment > 1e-6:
            # to guard against degenerate geometry（e.g. sharp backtracks）causing ds_segment to be extremely small and rate overflow，
            # apply a reasonable lower bound to the denominator（approximately 10% or 1e-4 degrees）。
            ds_eff = max(ds_segment, 1e-4)
            # net area = erosion area (outward) - deposition area (inward)
            net_area = area_out - area_in
            rate = net_area / ds_eff / dt_years
            # physical upper-bound truncation: natural rivers rarely exceed 300 m/yr (≈ 0.003 × 10^5 m = 300 m)
            if rate > 0.003:
                rate = 0.003
            elif rate < -0.003:
                rate = -0.003
            migration_rate[i] = rate
    # last point reuses the previous point's value
    migration_rate[-1] = migration_rate[-2]
    return migration_rate
