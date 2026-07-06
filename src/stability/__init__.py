"""Subproject-3 OS 稳定性分析子包.

移植自 Subproject-1 theory/os/，适配场尺度 β=100-200。
移除了 MCMM Fortran 接口依赖，保留纯 Python 求解器核心。

模块：
- solve_os: OS 本征值求解器（Chebyshev 配点法）
- os_operator_curved: 曲率/宽度修正算子
- u1_shape: 曲率形状函数 U1(y) 工厂
"""

from .solve_os import solve_os  # noqa: F401
