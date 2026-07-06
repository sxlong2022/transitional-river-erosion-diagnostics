"""子槽（Sub-channel）网络特征提取模块。

针对过渡型河流（包含心滩、分汊），打破传统单一主干（Trunk）的局限，
将河岸线上的每一个点匹配到空间上最接近的子槽中心线（Sub-channel link）。
通过提取贴岸子槽的局部曲率 c(s) 和局部宽度 B(s)，为近岸水动力和岸线侵蚀
提供真正具有物理意义的几何输入。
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
    """将连续的岸线点映射到最近的子槽中心线上，并提取对应的子槽几何特征。

    参数
    ------
    bankline_x, bankline_y : np.ndarray
        岸线的节点坐标序列。
    links_data : list[dict]
        所有子槽（Links）的属性列表，由 RivGraph 提取。
        每个 dict 应包含: 
        {"link_id": int, "s": np.ndarray, "x": np.ndarray, "y": np.ndarray, 
         "B": np.ndarray, "C": np.ndarray}
    search_radius : float
        最大搜索半径（米）。如果在此范围内没有找到子槽，则赋 NaN。

    返回
    ------
    pd.DataFrame
        包含岸线每个节点匹配到的子槽特征：
        ['bx', 'by', 'nearest_link_id', 'link_s', 'link_B', 'link_C', 'dist']
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        raise ImportError("Sub-channel 匹配需要 scipy 库。")

    N_bank = len(bankline_x)
    
    # 收集所有的子槽节点，构建 KDTree 以加速空间最近邻搜索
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
        # 宽深比和曲率可能在某些简化的 dict 里叫其他名字，提供兼容容错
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
        raise ValueError("传入的 links_data 中没有有效的坐标点。")
        
    tree_pts = np.column_stack((all_link_x, all_link_y))
    kdtree = cKDTree(tree_pts)
    
    bank_pts = np.column_stack((bankline_x, bankline_y))
    distances, indices = kdtree.query(bank_pts, k=1, distance_upper_bound=search_radius)
    
    # 构建结果 DataFrame
    results = []
    for i in range(N_bank):
        idx = indices[i]
        dist = distances[i]
        
        if idx == kdtree.n:
            # 未找到 search_radius 内的近邻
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

