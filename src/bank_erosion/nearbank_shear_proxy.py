"""Near-Bank Hydrodynamic Proxy Extraction Module.

Extract dimensionless near-bank excess velocity dU under variable-width and variable-curvature conditions
from the OS flow-field framework, as a proxy for concave/convex bank erosion potential.
"""
from __future__ import annotations

import numpy as np

from src.stability.solve_os import make_openchannel_profile
from src.stability.u1_shape import make_u1_shape_function


def _cheb(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate Chebyshev pseudo-spectral collocation points and differentiation matrices."""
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
    """Compute near-bank excess velocity dU for a single cross-section.

    Parameters
    ------
    beta : float
        Width-to-depth ratio B / H.
    nu : float
        Dimensionless width anomaly (B(s) - B_mean) / B_mean (controls longitudinal velocity response).
    Cf : float
        Friction coefficient.
    curvature : float
        Dimensionless curvature c(s).
    Fr : float
        Froude number, default 0.7.
    N_cheb : int
        Number of Chebyshev collocation points.
    profile_mode : str
        Base-flow velocity profile type, default zs_turbulent.
    A_scour : float
        Scour factor.

    Returns
    ------
    dict
        containscontains "dU_inner", "dU_outer", "dU_w" etc.Hydrodynamic metrics。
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

    # 1. Base longitudinal velocity profile U0(y)
    try:
        U0, U0_y, U0_yy = make_openchannel_profile(
            y, D, D2, mode=profile_mode, Cf_scalar=Cf, Fr_scalar=Fr
        )
    except Exception:
        # Fallback to simple laminar if ZS fails
        U0, U0_y, U0_yy = make_openchannel_profile(
            y, D, D2, mode="laminar_ref", Cf_scalar=Cf, Fr_scalar=Fr
        )

    # Approximate vertical average (simple discrete average)
    U0_mean = np.mean(U0)

    # 2. Secondary-flow longitudinal velocity distortion shape function U1(y) due to curvature
    u1_params = {
        "u1_shape_mode": "polynomial_zs",
        "beta": beta,
        "Fr": Fr,
        "Cf": Cf,
        "A_scour": A_scour,
    }
    U1, _, _ = make_u1_shape_function(y, D, D2, u1_params, U0, U0_y, U0_yy)
    U1_mean = np.mean(U1)

    # 3. composite excess velocity
    # Curvature-induced concave-bank velocity increment (preserving curvature sign)
    # note curvature convention: C = dtheta/ds
    #   C > 0 (left turn) -> right bank is concave (outer)
    #   C < 0 (right turn) -> left bank is concave (outer)
    dU_c_signed = curvature * U1_mean  # signed curvature contribution
    dU_c_abs = abs(curvature) * U1_mean  # concave bank increment magnitude
    
    # widthdegreeschangenormalizationvelocity increment（simplified to -nu * U0_mean）
    # when nu > 0 (channel widens), velocity decreases; nu < 0 (channel narrows), velocity increases
    dU_w = -nu * U0_mean

    # Generic outer/inner bank (no left/right distinction) — backward compatible
    dU_outer = dU_c_abs + dU_w
    dU_inner = -dU_c_abs + dU_w

    # bank-specific dU (signed): positive = this bank is eroded, negative = this bank is deposited
    # left bank: C<0 is concave (eroded), C>0 is convex when
    dU_left = -dU_c_signed + dU_w
    # right bank：C>0 whenasconcave bank（eroded），C<0 is convex when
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
    """forsorted alongchannelParametersprofilecolumnbatchextractnear-banknodimensionalexcess velocity。

    Parameters
    ------
    beta_s : np.ndarray
        Along-stream width-to-depth ratio sequence.
    nu_s : np.ndarray
        Along-stream dimensionless width anomaly sequence (B(s) - B_mean) / B_mean.
    Cf_s : np.ndarray
        Along-stream friction coefficient sequence.
    curvature_s : np.ndarray
        Along-stream dimensionless curvature sequence.
    Fr_s : np.ndarray or float
        Along-stream Froude number sequence or constant.

    Returns
    ------
    dict[str, np.ndarray]
        Contains along-stream sequences like dU_inner, dU_outer.
    """
    N_pts = len(beta_s)
    dU_inner = np.zeros(N_pts)
    dU_outer = np.zeros(N_pts)
    dU_left = np.zeros(N_pts)
    dU_right = np.zeros(N_pts)
    dU_w = np.zeros(N_pts)
    dU_c = np.zeros(N_pts)
    dU_c_signed = np.zeros(N_pts)
    
    # Normalize Fr_s to array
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
