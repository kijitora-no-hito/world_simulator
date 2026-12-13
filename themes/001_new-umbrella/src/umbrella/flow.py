"""傘と人のまわりの気流(2次元格子ボルツマン法, D2Q9 BGK)。

目的は「傘まわりの気流で雨粒の軌道がどれだけ曲がるか」を確かめること。
2次元・低レイノルズ数(数百)なので定性的な流れ場であり、抗力係数などの定量値には使わない。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from . import drops

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])


def _equilibrium(rho, ux, uy):
    usq = 1.5 * (ux**2 + uy**2)
    feq = np.empty((9,) + rho.shape)
    for i in range(9):
        cu = 3.0 * (CX[i] * ux + CY[i] * uy)
        feq[i] = W[i] * rho * (1 + cu + 0.5 * cu**2 - usq)
    return feq


def solid_mask(nx, ny, dx, x_origin, umbrella=True):
    """地面・人体・傘の固体セル。格子 (i, j) の物理座標は x = i*dx - x_origin, z = j*dx。"""
    x = (np.arange(nx) * dx - x_origin)[:, None]
    z = (np.arange(ny) * dx)[None, :]
    solid = np.zeros((nx, ny), dtype=bool)
    solid[:, 0] = True
    solid |= (np.abs(x) <= -drops.BODY_FRONT_X) & (z <= drops.BODY_HEIGHT)
    if umbrella:
        cz = drops.canopy_z(x)
        solid |= np.isfinite(cz) & (np.abs(z - cz) <= dx)
    return solid


def simulate(nx, ny, height_m, x_origin_m, u_lattice, tau, steps, average_from, umbrella=True, progress=None):
    """流れ場を計算し、時間平均した無次元速度 (u/U, w/U) を返す。"""
    dx = height_m / ny
    solid = solid_mask(nx, ny, dx, x_origin_m, umbrella)
    ones = np.ones((nx, ny))
    f = _equilibrium(ones, u_lattice * ones, 0 * ones)
    inlet = _equilibrium(np.ones(ny), np.full(ny, u_lattice), np.zeros(ny))
    top = _equilibrium(np.ones(nx), np.full(nx, u_lattice), np.zeros(nx))
    sum_u = np.zeros((nx, ny))
    sum_w = np.zeros((nx, ny))
    count = 0
    for step in range(steps):
        rho = f.sum(0)
        ux = np.tensordot(CX, f, axes=1) / rho
        uy = np.tensordot(CY, f, axes=1) / rho
        if step >= average_from:
            sum_u += np.where(solid, 0.0, ux)
            sum_w += np.where(solid, 0.0, uy)
            count += 1
        fout = f - (f - _equilibrium(rho, ux, uy)) / tau
        fout[:, solid] = f[OPP][:, solid]  # 固体セルは跳ね返り(no-slip)
        for i in range(9):
            f[i] = np.roll(fout[i], (CX[i], CY[i]), axis=(0, 1))
        f[:, 0, :] = inlet
        f[:, -1, :] = f[:, -2, :]
        f[:, :, -1] = top
        if progress and step % 500 == 0:
            progress(step, steps)
    if not np.isfinite(f).all():
        raise FloatingPointError("格子ボルツマン計算が発散した")
    reynolds = u_lattice * (2 * drops.CANOPY_R / dx) / ((tau - 0.5) / 3)
    return {
        "u": sum_u / count / u_lattice,
        "w": sum_w / count / u_lattice,
        "solid": solid,
        "dx": dx,
        "x_origin": x_origin_m,
        "reynolds": reynolds,
    }


def field_air_fn(field, wind):
    """計算した無次元流れ場を風速 wind に拡大した速度場関数を返す。範囲外は一様流。"""
    u, w, dx, x0 = field["u"], field["w"], field["dx"], field["x_origin"]
    nx, ny = u.shape

    def fn(x, z):
        i = (x + x0) / dx
        j = z / dx
        inside = (i >= 0) & (i <= nx - 1) & (j >= 0) & (j <= ny - 1)
        coords = np.vstack([np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)])
        uu = map_coordinates(u, coords, order=1)
        ww = map_coordinates(w, coords, order=1)
        return np.where(inside, uu, 1.0) * wind, np.where(inside, ww, 0.0) * wind

    return fn
