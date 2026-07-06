"""Curvature Shape Function U1(y) Factory Module.

Based on Gemini derivation Sections 3–4, implementing two U1(y) shape functions:
1. self_similar: U1 ∝ U0 (curvature correction preserves same vertical shape as base flow)
2. polynomial_zs: cubic polynomial satisfying Ψ(0)=0, Ψ(1)=1, Ψ'(1)=0

References:
- Zolezzi & Seminara (2001)
- Ikeda, Parker & Sawai (1981)
- Johannesson & Parker (1989)
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Dict


def compute_u1_amplitude(
    beta: float,
    Fr: float,
    Cf: float | None = None,
    A_scour: float = 4.0,
) -> float:
    """Compute U1 amplitude scale factor S_amp (O(1) magnitude).

    Based on IPS equilibrium scaling, fixing the beta scaling error:
        S_amp = A_scour + Fr^2
    note：produced byforpass in curvature alreadyisnodimensionalwidthdegreescurvature (B*/R)，
    e.g.ifagainmultiplyscaled by beta willcausingdimensionalerrorandnumbervalueoverflow。

    Parameters
    ----------
    beta : float
        Width-to-depth ratio B/H
    Fr : float
        Froude number
    Cf : float, optional
        Friction coefficient, currently unused (reserved for finer scaling)
    A_scour : float
        Scour factor, typical value 4.0 (IPS model)

    Returns
    -------
    float
        Amplitude scale factor S_amp
    """
    return float(A_scour + Fr ** 2)

def make_u1_self_similar(
    y: np.ndarray,
    U0: np.ndarray,
    U0_y: np.ndarray,
    U0_yy: np.ndarray,
    beta: float,
    Fr: float,
    Cf: float | None = None,
    A_scour: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Self-Similar shape function: U1 ∝ U0.
"""Self-similar shape function: U1 proportional to base flow U0.
    Physical assumption: curvature-induced velocity increment scales with depth,
    i.e. the high-speed core shifts toward the outer bank while retaining
"""

    the same relative vertical distribution.

"""

    U1(y) = S_amp * U0(y) / mean(U0)

    Parameters
    ----------
    y : np.ndarray
        Chebyshev grid y ∈ [-1, 1]
    U0, U0_y, U0_yy : np.ndarray
        Base flow and its first and second derivatives
    beta : float
        Width-to-depth ratio B/H
    Fr : float
        Froude number
    Cf : float, optional
        frictionsystemnumber
    A_scour : float
        scour factor

    Returns
    -------
    U1, U1_y, U1_yy : np.ndarray
        Curvature shape function and its derivatives
    """
    S_amp = compute_u1_amplitude(beta, Fr, Cf, A_scour)

    # Depth average (using simple mean as Clenshaw-Curtis approximation)
    U0_mean = np.mean(U0)
    if np.abs(U0_mean) < 1e-12:
        U0_mean = 1.0  # Guard against division by zero

    scale = S_amp / U0_mean
    U1 = scale * U0
    U1_y = scale * U0_y
    U1_yy = scale * U0_yy

    return U1, U1_y, U1_yy


def make_u1_polynomial_zs(
    y: np.ndarray,
    beta: float,
    Fr: float,
    Cf: float | None = None,
    z0: float | None = None,
    A_scour: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Corrected cubic polynomial shape function (Gemini derivation 4).

    Satisfying boundary conditions:
    - Ψ(0) = 0 (no-slip at bed)
    - Ψ(1) = 1 (normalization)
    - Ψ'(1) = 0 (zero shear perturbation at surface)

    Shape function:
        Ψ(ζ) = (3/2)ζ - (1/2)ζ³
        where ζ = (y + 1) / 2 ∈ [0, 1]

    Physical interpretation: near the bed surface, this profile exhibits linear growth.
    mimic secondary flowmapmomentum totablesurface/outer-bank transportequivalentshould。

    Parameters
    ----------
    y : np.ndarray
        Chebyshev grid y ∈ [-1, 1]
    beta : float
        Width-to-depth ratio B/H
    Fr : float
        Froude number
    Cf : float, optional
        frictionsystemnumber
    z0 : float, optional
        Roughness height (ZS model), simplified in current implementation to map into ζ ∈ [0, 1]
    A_scour : float
        scour factor

    Returns
    -------
    U1, U1_y, U1_yy : np.ndarray
        Curvature shape function and its derivatives
    """
    S_amp = compute_u1_amplitude(beta, Fr, Cf, A_scour)

    # normalizedcoordinates：y ∈ [-1, 1] → ζ ∈ [0, 1]
    # simplifiednormalizationattreatment：ignore z0，direct linear mapping
    # ζ = (y + 1) / 2, dζ/dy = 0.5
    zeta = 0.5 * (y + 1.0)
    zeta = np.clip(zeta, 0.0, 1.0)

    # shapefunctionnumber Ψ(ζ) = 1.5ζ - 0.5ζ³
    Psi = 1.5 * zeta - 0.5 * zeta ** 3
    dPsi_dzeta = 1.5 - 1.5 * zeta ** 2
    d2Psi_dzeta2 = -3.0 * zeta

    # chain rule：d/dy = (dζ/dy) * d/dζ = 0.5 * d/dζ
    # d²/dy² = 0.5² * d²/dζ²
    dzeta_dy = 0.5

    U1 = S_amp * Psi
    U1_y = S_amp * dPsi_dzeta * dzeta_dy
    U1_yy = S_amp * d2Psi_dzeta2 * dzeta_dy ** 2

    return U1, U1_y, U1_yy


def make_u1_shape_function(
    y: np.ndarray,
    D: np.ndarray,
    D2: np.ndarray,
    params: Dict,
    U0: np.ndarray | None = None,
    U0_y: np.ndarray | None = None,
    U0_yy: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """U1 shape function factory (unified entry point).

    Parameters
    ----------
    y : np.ndarray
        Chebyshev grid
    D, D2 : np.ndarray
        First and second derivative matrices
    params : Dict
        Parametersdictionary，needcontainscontains：
        - u1_shape_mode: "self_similar" | "polynomial_zs" | "analytic"
        - beta: width-depth ratio
        - Fr: Froude number
        - Cf: frictionsystemnumber（optional）
        - A_scour: scour factor（optional，default 4.0）
    U0, U0_y, U0_yy : np.ndarray, optional
        Base flow and derivatives (needed for self_similar mode)

    Returns
    -------
    U1, U1_y, U1_yy : np.ndarray
        Curvature shape function and its derivatives
    """
    mode = str(params.get("u1_shape_mode", "analytic"))
    beta = float(params.get("beta", 10.0))
    Fr = float(params.get("Fr", 0.7))
    Cf = params.get("Cf", None)
    if Cf is not None:
        Cf = float(Cf)
    A_scour = float(params.get("A_scour", 4.0))

    if mode == "self_similar":
        if U0 is None or U0_y is None or U0_yy is None:
            raise ValueError(
                "u1_shape_mode='self_similar' requires U0, U0_y, U0_yy"
            )
        return make_u1_self_similar(y, U0, U0_y, U0_yy, beta, Fr, Cf, A_scour)

    if mode == "polynomial_zs":
        z0 = params.get("z0", None)
        return make_u1_polynomial_zs(y, beta, Fr, Cf, z0, A_scour)

    # default：simplifiedsingleanalytical form U1(y) = y * (1 - y²)
    # thisisoriginal analytic mode，amplitudevalueas O(1)
    U1 = y * (1.0 - y ** 2)
    U1_y = D @ U1
    U1_yy = D2 @ U1
    return U1, U1_y, U1_yy
