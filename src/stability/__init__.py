"""Subproject-3 OS Stability Analysis Subpackage.

Ported from Subproject-1 theory/os/, adapted for field-scale β=100–200.
Removed MCMM Fortran interface dependency; retained pure Python solver core.

Modules:
- solve_os: OS eigenvalue solver (Chebyshev collocation method)
- os_operator_curved: Curvature/width correction operator
- u1_shape: Curvature shape function U1(y) factory
"""

from .solve_os import solve_os  # noqa: F401
