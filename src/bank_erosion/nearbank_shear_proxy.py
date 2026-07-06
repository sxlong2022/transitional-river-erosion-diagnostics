"""近岸水动力指标提取模块。

从 OS 流场框架提取变宽变曲率条件下的近岸无量纲过剩流速 dU，
作为凹岸/凸岸岸线侵蚀势的代理指标。
"""
from __future__ import annotations

import numpy as np

from src.stability.solve_os import make_openchannel_profile
from src.stability.u1_shape import make_u1_shape_function


def _cheb(N: int) -> tuple[np.ndarray, np.ndarray]:
    """生成 Chebyshev 伪谱配点和微分矩阵。"""
    if N <= 0:
        return np.array([[0.0]]), np.array([1.0])
    k = np.arange(0, N + 1)
    x = np.cos(np.pi * k / N)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[-1] = 2.0
    c = c * ((-1.0) ** k)
    X = np.tile(x, (N + 1, 1))
    dX = X - X.T
    D = (c[:, None] / c[None, :]) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))
    return D, x


def compute_cross_section_dU(
    beta: float,
    nu: float,
    Cf: float,
    curvature: float = 0.0,
    Fr: float = 0.7,
    N_cheb: int = 50,
    profile_mode: str = "zs_turbulent",
    A_scour: float = 4.0,
) -> dict[str, float]:
    """计算单个横截面的近岸过剩流速 dU。

    参数
    ------
    beta : float
        宽深比 B / H。
    nu : float
        无量纲宽度变化异常 (B(s) - B_mean) / B_mean（控制纵向流速响应）。
    Cf : float
        摩阻系数。
    curvature : float
        无量纲曲率 c(s)。
    Fr : float
        Froude 数，默认 0.7。
    N_cheb : int
        Chebyshev 配点数。
    profile_mode : str
        基流流速剖面类型，默认 zs_turbulent。
    A_scour : float
        冲刷因子。

    返回
    ------
    dict
        包含 "dU_inner", "dU_outer", "dU_w" 等水动力指标。
    """
    if beta <= 0 or Cf <= 0:
        return {
            "dU_inner": np.nan,
            "dU_outer": np.nan,
            "dU_w": np.nan,
            "dU_c": np.nan,
        }

    D, y = _cheb(N_cheb)
    D2 = D @ D

    # 1. 基础纵向流速剖面 U0(y)
    try:
        U0, U0_y, U0_yy = make_openchannel_profile(
            y, D, D2, mode=profile_mode, Cf_scalar=Cf, Fr_scalar=Fr
        )
    except Exception:
        # Fallback to simple laminar if ZS fails
        U0, U0_y, U0_yy = make_openchannel_profile(
            y, D, D2, mode="laminar_ref", Cf_scalar=Cf, Fr_scalar=Fr
        )

    # 近似垂向平均（简单的离散平均）
    U0_mean = np.mean(U0)

    # 2. 曲率引起的二次流纵向速度畸变形状函数 U1(y)
    u1_params = {
        "u1_shape_mode": "polynomial_zs",
        "beta": beta,
        "Fr": Fr,
        "Cf": Cf,
        "A_scour": A_scour,
    }
    U1, _, _ = make_u1_shape_function(y, D, D2, u1_params, U0, U0_y, U0_yy)
    U1_mean = np.mean(U1)

    # 3. 合成过剩流速
    # 曲率引起的凹岸侧流速增量（保留曲率符号）
    # 注意曲率约定：C = dtheta/ds
    #   C > 0 (向左拐弯) → 右岸为凹岸(outer)
    #   C < 0 (向右拐弯) → 左岸为凹岸(outer)
    dU_c_signed = curvature * U1_mean  # 带符号的曲率贡献
    dU_c_abs = abs(curvature) * U1_mean  # 凹岸增量幅值
    
    # 宽度变化引起的流速增量（简化为 -nu * U0_mean）
    # 当 nu > 0 (河道变宽)，流速减小；nu < 0 (河道变窄)，流速增加
    dU_w = -nu * U0_mean

    # 通用凹岸/凸岸（不区分左右）— 向后兼容
    dU_outer = dU_c_abs + dU_w
    dU_inner = -dU_c_abs + dU_w

    # 岸线特异性 dU（带符号）：正值=该岸受冲，负值=该岸受淤
    # 左岸：C<0 时为凹岸（受冲），C>0 时为凸岸
    dU_left = -dU_c_signed + dU_w
    # 右岸：C>0 时为凹岸（受冲），C<0 时为凸岸
    dU_right = dU_c_signed + dU_w

    return {
        "dU_inner": float(dU_inner),
        "dU_outer": float(dU_outer),
        "dU_left": float(dU_left),
        "dU_right": float(dU_right),
        "dU_w": float(dU_w),
        "dU_c": float(dU_c_abs),
        "dU_c_signed": float(dU_c_signed),
    }


def extract_nearbank_shear_series(
    beta_s: np.ndarray,
    nu_s: np.ndarray,
    Cf_s: np.ndarray,
    curvature_s: np.ndarray,
    Fr_s: np.ndarray | float = 0.7,
) -> dict[str, np.ndarray]:
    """对沿程参数序列批量提取近岸无量纲过剩流速。

    参数
    ------
    beta_s : np.ndarray
        沿程宽深比序列。
    nu_s : np.ndarray
        沿程无量纲宽度异常序列 (B(s) - B_mean) / B_mean。
    Cf_s : np.ndarray
        沿程摩阻系数序列。
    curvature_s : np.ndarray
        沿程无量纲曲率序列。
    Fr_s : np.ndarray or float
        沿程 Froude 数序列或常数。

    返回
    ------
    dict[str, np.ndarray]
        包含 dU_inner, dU_outer 等沿程序列。
    """
    N_pts = len(beta_s)
    dU_inner = np.zeros(N_pts)
    dU_outer = np.zeros(N_pts)
    dU_left = np.zeros(N_pts)
    dU_right = np.zeros(N_pts)
    dU_w = np.zeros(N_pts)
    dU_c = np.zeros(N_pts)
    dU_c_signed = np.zeros(N_pts)
    
    # 将 Fr_s 标准化为数组
    if isinstance(Fr_s, (float, int)):
        Fr_arr = np.full(N_pts, Fr_s)
    else:
        Fr_arr = np.asarray(Fr_s)

    for i in range(N_pts):
        res = compute_cross_section_dU(
            beta=beta_s[i],
            nu=nu_s[i],
            Cf=Cf_s[i],
            curvature=curvature_s[i],
            Fr=Fr_arr[i],
        )
        dU_inner[i] = res["dU_inner"]
        dU_outer[i] = res["dU_outer"]
        dU_left[i] = res["dU_left"]
        dU_right[i] = res["dU_right"]
        dU_w[i] = res["dU_w"]
        dU_c[i] = res["dU_c"]
        dU_c_signed[i] = res["dU_c_signed"]

    return {
        "dU_inner": dU_inner,
        "dU_outer": dU_outer,
        "dU_left": dU_left,
        "dU_right": dU_right,
        "dU_w": dU_w,
        "dU_c": dU_c,
        "dU_c_signed": dU_c_signed,
    }
