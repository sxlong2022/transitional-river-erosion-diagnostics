"""Orr-Sommerfeld Stability Analysis Solver (ported from Subproject-1, adapted for Subproject-3).

This module defines the interface and basic data flow: given 1D base-flow profiles
(s, c(s), B(s), beta(s), Cf(s)), solve the Orr–Sommerfeld-type eigenvalue problem
and output the growth-rate spectrum and modal structure.

Note: MCMM Fortran interface dependency removed; pure Python solver core retained.
"""

from __future__ import annotations

from typing import Dict, Tuple
from pathlib import Path

import numpy as np


def _estimate_re_from_cf(Cf: float) -> float:
    if Cf <= 0.0:
        raise ValueError(f"Cf must be positive to estimate Re, got {Cf}")
    return 12.0 / Cf


def _estimate_re_from_cf_open(Cf: float) -> float:
    if Cf <= 0.0:
        raise ValueError(f"Cf must be positive to estimate Re, got {Cf}")
    return 6.0 / Cf


def make_openchannel_profile(
    y: np.ndarray,
    D: np.ndarray,
    D2: np.ndarray,
    beta_scalar: float | None = None,
    Cf_scalar: float | None = None,
    Fr_scalar: float | None = None,
    Re_scalar: float | None = None,
    curvature: float | None = None,
    width: float | None = None,
    mode: str = "laminar_ref",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct open-channel base flow U(y) and its first and second derivatives (Stage 2: base-flow factory prototype).

    Current implementation:
    - mode="laminar_ref"：forshould solve_os inoriginal open-channel laminarprofile
      U(y) = -0.25*y**2 + 0.5*y + 0.75；
    - mode="empirical_power"：onecountsimplifiedsingleempiricalprofilefamily，use Re_scalar control
      profile“top-flatchanneldegrees”（Re larger，closer to top-flat），satisfy U(-1)=0, U'(1)=0, U(1)=1。
    - mode="zs_turbulent"：based on Zolezzi & Seminara (2001) turbulent analyticalprofile
      U0(z; Cf)（via Cf or Re estimate），andat y∈[-1,1] onnormalizedso U(-1)≈0, U(1)=1。
    - mode="laminar_curved"：forshould solve_os inoriginal open-channel laminarprofile
      U(y) = (1.0 + gamma) * (-0.25*y**2 + 0.5*y + 0.75)，wherein gamma ascurvatureParameters。

    other physicalParametersandmodefirstasplaceholder，atsubsequent workinperaccording to 3.1.3 outlineandliteraturederive
    then concretewateruse。
    """

    if mode == "laminar_ref":
        U = -0.25 * y ** 2 + 0.5 * y + 0.75
        U_y = D @ U
        U_yy = D2 @ U
        return U, U_y, U_yy

    if mode == "laminar_curved":
        U_base = -0.25 * y ** 2 + 0.5 * y + 0.75
        if curvature is None:
            gamma = 0.0
        else:
            gamma = float(curvature)
        f_c = y * (1.0 - y ** 2)
        U = U_base + gamma * f_c
        U_y = D @ U
        U_yy = D2 @ U
        return U, U_y, U_yy

    if mode == "empirical_power":
        # useonecountsimplifiedsingleoneParametersfamily U(z) = z^p * ((1+p) - p z), z \in [0,1]
        # satisfy U(0)=0, U(1)=1, U'(1)=0。Parameters p varying with Re_scalar singlemapchangenormalization：
        # Re small value near“parabola”，Re large value more top-flat。
        if Re_scalar is None or Re_scalar <= 0.0:
            p = 2.0
        else:
            Re0 = 500.0
            Re1 = 5000.0
            logR = np.log10(Re_scalar)
            t = (logR - np.log10(Re0)) / (np.log10(Re1) - np.log10(Re0))
            t = float(max(0.0, min(1.0, t)))
            p = 2.0 + 3.0 * t

        z = 0.5 * (y + 1.0)
        z_clipped = np.clip(z, 0.0, 1.0)
        U = z_clipped ** p * ((1.0 + p) - p * z_clipped)
        U_y = D @ U
        U_yy = D2 @ U
        return U, U_y, U_yy

    if mode == "zs_turbulent":
        # Zolezzi & Seminara (2001) turbulent analyticalprofile U0(z; Cf)
        # requires Cf_scalar or Re_scalar forconstruct Cf。
        Cf_eff: float | None = None
        if Cf_scalar is not None and Cf_scalar > 0.0:
            Cf_eff = float(Cf_scalar)
        elif Re_scalar is not None and Re_scalar > 0.0:
            # Consistent with _estimate_re_from_cf_open: Re ≈ 6 / Cf
            Cf_eff = 6.0 / float(Re_scalar)

        if Cf_eff is None or Cf_eff <= 0.0:
            raise ValueError(
                "make_openchannel_profile(mode='zs_turbulent') requirespositive Cf_scalar or Re_scalar。"
            )

        kappa = 0.41
        A_zs = 1.84
        B_zs = -1.56
        z0 = np.exp(-kappa / np.sqrt(Cf_eff) - 0.777)

        # map y ∈ [-1,1] linearmappingto z ∈ [z0, 1]
        z = 0.5 * (y + 1.0)
        z = z0 + (1.0 - z0) * np.clip(z, 0.0, 1.0)

        aux1 = np.log(z / z0)
        aux2 = A_zs * (z**2 - z0**2)
        aux3 = B_zs * (z**3 - z0**3)
        U0 = (np.sqrt(Cf_eff) / kappa) * (aux1 + aux2 + aux3)

        # linear shift + normalized，so U(-1)≈0, U(1)=1，ensureandwhereother profile_mode comparable
        U0_min = float(np.min(U0))
        U0_max = float(np.max(U0))
        if U0_max > U0_min:
            U = (U0 - U0_min) / (U0_max - U0_min)
        else:
            U = np.zeros_like(U0)

        U_y = D @ U
        U_yy = D2 @ U
        return U, U_y, U_yy

    if mode == "mcmm_profile":
        # from MCMM vertical profilefilesread U(y)，andinterpolatevaluetowhenfirst Chebyshev grid
        # requiresat params inpass in mcmm_profile_path or mcmm_profile_data
        # here implement a placeholder first：ifnonumberaccording tothenfallbackto laminar_ref
        #
        # Future full implementation:
        # 1. Read (y_mcmm, U_mcmm) from load_os_profile_from_mcmm
        # 2. Interpolate to Chebyshev grid y using scipy.interpolate
        # 3. Compute U_y, U_yy using D, D2
        #
        # Current placeholder: directly use laminar_ref
        U = -0.25 * y ** 2 + 0.5 * y + 0.75
        U_y = D @ U
        U_yy = D2 @ U
        return U, U_y, U_yy

    raise ValueError(f"make_openchannel_profile: Unimplemented mode={mode!r}")


def assemble_open_free_surface_matrices(
    D: np.ndarray,
    D2: np.ndarray,
    D3: np.ndarray,
    y: np.ndarray,
    alpha: float,
    Re: float,
    Fr: float,
    profile_mode: str,
    curvature_param: float | None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    N = D.shape[0] - 1
    n_v = N + 1
    I_v = np.eye(n_v)
    k = alpha

    U, U_y, U_yy = make_openchannel_profile(
        y,
        D,
        D2,
        beta_scalar=None,
        Cf_scalar=None,
        Fr_scalar=float(Fr),
        Re_scalar=float(Re),
        curvature=curvature_param,
        width=None,
        mode=profile_mode,
    )

    U_surf = U[0]
    U_y_surf = U_y[0]
    U_yy_surf = U_yy[0]

    L = D2 - (k ** 2) * I_v
    A_full = L @ L - 1j * alpha * Re * (np.diag(U) @ L - np.diag(U_yy))
    B_full = -1j * alpha * Re * L

    n_tot = n_v + 1
    A_ext = np.zeros((n_tot, n_tot), dtype=complex)
    B_ext = np.zeros((n_tot, n_tot), dtype=complex)

    A_ext[:n_v, :n_v] = A_full
    B_ext[:n_v, :n_v] = B_full

    v_slice = slice(0, n_v)
    eta_col = n_v

    A_ext[0, :] = 0.0
    B_ext[0, :] = 0.0
    A_ext[0, v_slice] = D2[0, :] + (alpha ** 2) * I_v[0, :]
    A_ext[0, eta_col] = 0.0

    A_ext[1, :] = 0.0
    B_ext[1, :] = 0.0
    term_viscous = (1j / (alpha * Re)) * (D3[0, :] - 3.0 * (alpha ** 2) * D[0, :])
    term_conv = U_surf * D[0, :] - U_y_surf * I_v[0, :]
    A_ext[1, v_slice] = term_viscous + term_conv
    A_ext[1, eta_col] = -1j * alpha / (Fr ** 2)
    B_ext[1, v_slice] = D[0, :]

    bottom = n_v - 1
    bottom2 = n_v - 2

    A_ext[bottom2, :] = 0.0
    B_ext[bottom2, :] = 0.0
    A_ext[bottom2, v_slice] = D[bottom, :]

    A_ext[bottom, :] = 0.0
    B_ext[bottom, :] = 0.0
    A_ext[bottom, v_slice] = I_v[bottom, :]

    rowK = n_tot - 1
    A_ext[rowK, :] = 0.0
    B_ext[rowK, :] = 0.0
    A_ext[rowK, v_slice] = I_v[0, :]
    A_ext[rowK, eta_col] = -1j * alpha * U_surf
    B_ext[rowK, eta_col] = -1j * alpha

    aux = {
        "y": y,
        "D": D,
        "D2": D2,
        "D3": D3,
        "U": U,
        "U_y": U_y,
        "U_yy": U_yy,
        "L": L,
        "alpha": alpha,
        "Re": Re,
        "Fr": Fr,
        "B_ext": B_ext,
    }

    return A_ext, B_ext, aux


def solve_os(
    s: np.ndarray,
    c: np.ndarray,
    B: np.ndarray,
    beta: np.ndarray,
    Cf: np.ndarray,
    bc: Dict,
    params: Dict | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the Orr–Sommerfeld-type eigenvalue problem for a given base flow (interface draft).

    Parameters
    ----------
    s : array_like
        1-D array of arc-length coordinate s.
    c : array_like
        1-D array of curvature c(s).
    B : array_like
        1-D array of channel width B(s).
    beta : array_like
        1-D array of width-to-depth ratio β(s).
    Cf : array_like
        1-D array of friction coefficient Cf(s).
    bc : dict
        Boundary condition settings，e.g. {"type": "periodic"} etc.。
    params : dict, optional
        other physical/numbervalueParameters（e.g. Re, Fr, wavenumbernumberrange、discretizationpointsnumberetc.）。

    Returns
    -------
    eigvals : np.ndarray
        Eigenvalue array (corresponding to growth rate σ or complex frequency).
    eigvecs : np.ndarray
        Eigenvector matrix; each column corresponds to a mode.

    Notes
    -----
    - whenfirstfunctionnumberonlyas“interface definition”，stillUnimplementedconcretewaterdiscretizationandsolve；
    - implementationwhencanatfunctionnumberinternalbyneedimport scipy.sparse / scipy.sparse.linalg；
    - Refer to Section 3.1.3 and Section 4.3 for the O-S eigenvalue analysis outline
    """
    if params is None:
        params = {}

    alpha = float(params.get("alpha", 1.0))
    Re = float(params.get("Re", 10000.0))
    N = int(params.get("N", 80))

    bc_type = str(params.get("bc_type", "rigid"))
    Fr = params.get("Fr", None)
    profile_mode = str(params.get("profile_mode", "laminar_ref"))
    curvature_param = params.get("curvature", None)
    delta_Ac_assembler = params.get("_delta_Ac_assembler", None)

    if bc_type not in {"rigid", "open_rigid_lid", "open_free_surface"}:
        raise ValueError(
            f"Unknown bc_type={bc_type!r}，must be 'rigid'、'open_rigid_lid' or 'open_free_surface'。"
        )

    def _cheb(N: int) -> tuple[np.ndarray, np.ndarray]:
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

    try:
        import scipy.linalg as la
    except ImportError as exc:
        raise ImportError("SciPy (scipy.linalg) is required for solve_os; please install it first.") from exc

    D, y = _cheb(N)
    D2 = D @ D
    D3 = D2 @ D

    if bc_type == "open_free_surface":
        if Fr is None:
            raise ValueError("bc_type='open_free_surface' requiresat params inprovidefor Fr。")
        A_ext, B_ext, aux = assemble_open_free_surface_matrices(
            D,
            D2,
            D3,
            y,
            alpha,
            Re,
            float(Fr),
            profile_mode,
            curvature_param,
        )

        if callable(delta_Ac_assembler):
            delta_A = delta_Ac_assembler(aux, params)
            if delta_A is not None:
                if delta_A.shape != A_ext.shape:
                    raise ValueError(
                        f"_delta_Ac_assembler returned matrix shape {delta_A.shape} and A_ext shape {A_ext.shape} inconsistent."
                    )
                A_ext = A_ext + delta_A

        eigvals, eigvecs = la.eig(A_ext, B_ext)
        return eigvals, eigvecs

    k = alpha
    D2i = D2[1:-1, 1:-1]
    U = 1.0 - y[1:-1] ** 2
    Up2 = -2.0 * np.ones_like(U)
    I = np.eye(N - 1)
    A0 = D2i - (k ** 2) * I
    A = A0 @ A0 - 1j * alpha * Re * (np.diag(U) @ A0 - np.diag(Up2))
    B = A0
    w, v = la.eig(A, B)
    return w, v
