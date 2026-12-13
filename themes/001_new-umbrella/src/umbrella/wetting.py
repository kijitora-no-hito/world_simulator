"""濡れ方の3次元モデル。

一様な風の中では雨粒は「水平に風速、鉛直に終端速度」で直進する。
体表面の各三角形から雨の来る方向へ光線を飛ばし、傘や体に遮られなければ濡れるとする。
傘まわりの気流で雨粒が曲がる効果は無視(flow.py で影響の大きさを確認する)。
"""

from __future__ import annotations

import numpy as np

from .geometry import BodyMesh
from .rain import drop_bins


def occluded(origins: np.ndarray, direction: np.ndarray, tris: np.ndarray, chunk: int = 400) -> np.ndarray:
    """各 origin から direction へ伸ばした半直線が三角形に当たるか (Möller–Trumbore)。"""
    if len(origins) == 0 or len(tris) == 0:
        return np.zeros(len(origins), dtype=bool)
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    out = np.zeros(len(origins), dtype=bool)
    for s in range(0, len(origins), chunk):
        tv = origins[s : s + chunk, None, :] - v0[None]
        u = (tv * p[None]).sum(2) * inv
        q = np.cross(tv, e1[None])
        v = (q * direction).sum(2) * inv
        t = (q * e2[None]).sum(2) * inv
        hit = ok[None] & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        out[s : s + chunk] = hit.any(1)
    return out


def wetting_rates(
    body: BodyMesh,
    umbrella_tris: np.ndarray | None,
    wind_speed: float,
    rate_mm_h: float,
    d_min: float = 0.4,
    d_max: float = 5.0,
    n_bins: int = 8,
    return_facets: bool = False,
):
    """部位ごとの受水量 [mL/分] を返す。

    wind_speed: 人から見た相対風速(+x 向き)[m/s]。
    return_facets=True のとき、三角形ごとのフラックス [m/s] も返す。
    """
    _, vts, fluxes = drop_bins(rate_mm_h, d_min, d_max, n_bins)
    occluders = body.tris if umbrella_tris is None else np.concatenate([body.tris, umbrella_tris])
    facet_flux = np.zeros(len(body.tris))
    for vt, flux in zip(vts, fluxes):
        vel = np.array([wind_speed, 0.0, -vt])
        incidence = -(body.normals @ vel) / vt  # 単位鉛直フラックスあたりの入射量
        idx = np.nonzero(incidence > 0)[0]
        if len(idx) == 0:
            continue
        back = -vel / np.linalg.norm(vel)
        origins = body.centroids[idx] + 1e-4 * body.normals[idx]
        blocked = occluded(origins, back, occluders)
        facet_flux[idx] += np.where(blocked, 0.0, flux * incidence[idx])
    volume = facet_flux * body.areas  # m^3/s
    rates = {name: float(volume[body.part == name].sum() * 6e7) for name in body.PARTS}
    rates["下半身"] = sum(rates[n] for n in body.LOWER)
    rates["全身"] = rates["下半身"] + rates["上半身"]
    if return_facets:
        return rates, facet_flux
    return rates


def first_hit(origins: np.ndarray, direction: np.ndarray, tris: np.ndarray, chunk: int = 400) -> np.ndarray:
    """各 origin から direction へ進んだとき最初に三角形へ当たるまでの距離。当たらなければ inf。"""
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    out = np.full(len(origins), np.inf)
    for s in range(0, len(origins), chunk):
        tv = origins[s : s + chunk, None, :] - v0[None]
        u = (tv * p[None]).sum(2) * inv
        q = np.cross(tv, e1[None])
        v = (q * direction).sum(2) * inv
        t = (q * e2[None]).sum(2) * inv
        hit = ok[None] & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        out[s : s + chunk] = np.where(hit, t, np.inf).min(axis=1)
    return out
