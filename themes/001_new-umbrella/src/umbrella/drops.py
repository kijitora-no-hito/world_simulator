"""雨粒の軌道計算(2次元 x–z 断面)。

抗力は終端速度で重力と釣り合う2乗則: a = g * |v_rel| * v_rel / vt^2。
気流の速度場 air_fn(x, z) -> (ux, uz) を与えて軌道を積分する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rain import G

# 2次元断面での形状(geometry.py の標準傘・人体と対応)
CANOPY_XC = -0.15
CANOPY_R = 0.50
CANOPY_RIM_Z = 1.75
CANOPY_H = 0.25
BODY_FRONT_X = -0.12
BODY_HEIGHT = 1.71
WAIST_Z = 0.85


def canopy_z(x):
    """傘の断面曲線の高さ。傘の外では -inf。"""
    s = (np.asarray(x, dtype=float) - CANOPY_XC) / CANOPY_R
    return np.where(np.abs(s) <= 1.0, CANOPY_RIM_Z + CANOPY_H * (1 - s**2), -np.inf)


@dataclass
class TraceResult:
    status: np.ndarray  # 0=飛行中/通過, 1=地面, 2=傘, 3=下半身, 4=上半身
    paths: list | None  # 記録した軌道 [(x, z), ...]

    GROUND, CANOPY, LOWER, UPPER = 1, 2, 3, 4


def trace(x0, z0, vx0, vz0, vt, air_fn, dt=5e-4, t_max=6.0, x_end=1.0, umbrella=True, record_every=0):
    """雨粒群を積分し、どこに当たったかを返す。vt は粒ごとの終端速度。"""
    x = np.array(x0, dtype=float)
    z = np.array(z0, dtype=float)
    vx = np.array(vx0, dtype=float)
    vz = np.array(vz0, dtype=float)
    vt = np.broadcast_to(np.asarray(vt, dtype=float), x.shape)
    status = np.zeros(x.shape, dtype=int)
    paths = [(x.copy(), z.copy())] if record_every else None
    k = G / vt**2
    for step in range(int(t_max / dt)):
        act = status == 0
        if not act.any():
            break
        ux, uz = air_fn(x, z)
        rx, rz = ux - vx, uz - vz
        rel = np.hypot(rx, rz)
        # 抗力は速度に強く依存するので半陰的に解く(安定のため)
        damp = 1.0 / (1.0 + k * rel * dt)
        vx_new = (vx + k * rel * ux * dt) * damp
        vz_new = (vz + (k * rel * uz - G) * dt) * damp
        xn = x + vx_new * dt
        zn = z + vz_new * dt

        if umbrella:
            cz_prev = canopy_z(x)
            cz_prev = np.where(np.isfinite(cz_prev), cz_prev, CANOPY_RIM_Z)  # 傘の外では縁の高さで判定
            cz_new = canopy_z(xn)
            hit_canopy = act & (z > cz_prev) & (zn <= cz_new) & np.isfinite(cz_new)
            status[hit_canopy] = TraceResult.CANOPY
            act = status == 0
        cross = act & (x < BODY_FRONT_X) & (xn >= BODY_FRONT_X)
        frac = np.where(cross, (BODY_FRONT_X - x) / np.where(cross, xn - x, 1.0), 0.0)
        zc = z + frac * (zn - z)
        status[cross & (zc >= 0) & (zc < WAIST_Z)] = TraceResult.LOWER
        status[cross & (zc >= WAIST_Z) & (zc <= BODY_HEIGHT)] = TraceResult.UPPER
        act = status == 0
        status[act & (zn <= 0)] = TraceResult.GROUND

        upd = status == 0
        x = np.where(upd, xn, x)
        z = np.where(upd, zn, z)
        vx = np.where(upd, vx_new, vx)
        vz = np.where(upd, vz_new, vz)
        status[(status == 0) & (x > x_end)] = -1
        if record_every and step % record_every == 0:
            paths.append((x.copy(), z.copy()))
    status[status == -1] = 0
    return TraceResult(status, paths)


def release_line(wind, vts, fluxes, x0=-4.0, n=600):
    """風上の鉛直線から雨粒を放つ。各粒が代表する水平フラックス(単位奥行きあたり m^2/s)も返す。

    放つ高さの上限は粒径ごとに決める(直進したとき体の頭上を越える高さ + 余裕)。
    """
    X, Z, VT, W = [], [], [], []
    for vt, f in zip(vts, fluxes):
        z_top = (BODY_FRONT_X - x0) * vt / max(wind, 1e-9) + CANOPY_RIM_Z + CANOPY_H + 1.0
        dz = z_top / n
        X.append(np.full(n, x0))
        Z.append((np.arange(n) + 0.5) * dz)
        VT.append(np.full(n, vt))
        W.append(np.full(n, f * wind / vt * dz))
    return np.concatenate(X), np.concatenate(Z), np.concatenate(VT), np.concatenate(W)


def uniform_wind(wind):
    """一様な風の速度場。"""

    def fn(x, z):
        return np.full_like(x, wind), np.zeros_like(x)

    return fn


def lower_body_flux(wind, vts, fluxes, air_fn, umbrella=True, **kw):
    """下半身・上半身の正面に当たる水量(奥行き1mあたり m^2/s)。"""
    x, z, vt, w = release_line(wind, vts, fluxes)
    res = trace(x, z, np.full_like(x, wind), -vt, vt, air_fn, umbrella=umbrella, **kw)
    return float(w[res.status == TraceResult.LOWER].sum()), float(w[res.status == TraceResult.UPPER].sum())
