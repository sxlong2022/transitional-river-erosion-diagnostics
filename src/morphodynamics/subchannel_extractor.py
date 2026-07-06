"""Sub-channel Network Feature Extraction Module.

For transitional rivers (with mid-channel bars and braiding), break from the traditional single-trunk limit
by matching each bankline point to the spatially nearest sub-channel centerline (Sub-channel link).
Extract local curvature c(s) and local width B(s) of bank-adjacent sub-channels
to provide physically meaningful geometric inputs for near-bank hydrodynamics and bank erosion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def map_bankline_to_subchannels(
    bankline_x: np.ndarray,
    bankline_y: np.ndarray,
    links_data: list[dict],
    search_radius: float = 2000.0,
) -> pd.DataFrame:
    """Map continuous bankline points to the nearest sub-channel centerline and extract corresponding sub-channel geometric features.

    Parameters
    ------
    bankline_x, bankline_y : np.ndarray
        Sequence of bankline node coordinates.
    links_data : list[dict]
        List of all sub-channel (Links) attribute records, extracted by RivGraph.
        each dict shouldcontainscontains: 
        {"link_id": int, "s": np.ndarray, "x": np.ndarray, "y": np.ndarray, 
         "B": np.ndarray, "C": np.ndarray}
    search_radius : float
        Maximum search radius (meters). Assign NaN if no sub-channel is found within this range.

    Returns
    ------
    pd.DataFrame
        Sub-channel features matched to each bankline node:
        ['bx', 'by', 'nearest_link_id', 'link_s', 'link_B', 'link_C', 'dist']
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        raise ImportError("Sub-channel matching requires scipy library。")

    N_bank = len(bankline_x)
    
    # Collect all sub-channel nodes and build a KDTree to accelerate spatial nearest-neighbor search
    all_link_x = []
    all_link_y = []
    all_link_id = []
    all_link_s = []
    all_link_B = []
    all_link_C = []
    
    for link in links_data:
        lid = link.get("link_id", -1)
        lx = np.asarray(link["x"])
        ly = np.asarray(link["y"])
        ls = np.asarray(link["s"])
        # Width and curvature may have different names in some simplified dicts; provide compatible tolerance
        lB = np.asarray(link.get("B", np.full_like(lx, np.nan)))
        lC = np.asarray(link.get("C", np.full_like(lx, np.nan)))
        
        n_pts = len(lx)
        all_link_x.extend(lx)
        all_link_y.extend(ly)
        all_link_id.extend([lid] * n_pts)
        all_link_s.extend(ls)
        all_link_B.extend(lB)
        all_link_C.extend(lC)
        
    if not all_link_x:
        raise ValueError("pass in links_data inno validcoordinatespoints。")
        
    tree_pts = np.column_stack((all_link_x, all_link_y))
    kdtree = cKDTree(tree_pts)
    
    bank_pts = np.column_stack((bankline_x, bankline_y))
    distances, indices = kdtree.query(bank_pts, k=1, distance_upper_bound=search_radius)
    
    # build results DataFrame
    results = []
    for i in range(N_bank):
        idx = indices[i]
        dist = distances[i]
        
        if idx == kdtree.n:
            # No neighbor found within search_radius
            results.append({
                "bx": bankline_x[i], "by": bankline_y[i],
                "nearest_link_id": -1, "link_s": np.nan,
                "link_B": np.nan, "link_C": np.nan, "dist": np.nan
            })
        else:
            results.append({
                "bx": bankline_x[i],
                "by": bankline_y[i],
                "nearest_link_id": all_link_id[idx],
                "link_s": all_link_s[idx],
                "link_B": all_link_B[idx],
                "link_C": all_link_C[idx],
                "dist": dist
            })
            
    return pd.DataFrame(results)

