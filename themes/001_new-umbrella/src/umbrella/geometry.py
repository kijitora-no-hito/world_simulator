"""人体と傘の三角形メッシュ。

座標系: 風は +x へ吹く。人は原点に立ち風上(-x)を向く。z が上。
メッシュは (M, 3, 3) の配列(三角形 M 枚 × 頂点 3 × xyz)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def grid_to_tris(P: np.ndarray, closed: bool = True) -> np.ndarray:
    """格子点 P (nt, nphi, 3) を三角形に分割する。closed なら phi 方向を周回させる。"""
    nt, nphi, _ = P.shape
    j = np.arange(nphi if closed else nphi - 1)
    jn = (j + 1) % nphi
    tris = []
    for i in range(nt - 1):
        a, b, c, d = P[i, j], P[i, jn], P[i + 1, j], P[i + 1, jn]
        tris.append(np.stack([a, b, c], axis=1))
        tris.append(np.stack([b, d, c], axis=1))
    return np.concatenate(tris, axis=0)


def tri_normals_areas(tris: np.ndarray):
    """三角形の単位法線と面積、重心を返す。面積ゼロの三角形の法線はゼロ。"""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(n, axis=1)
    area = 0.5 * norm
    unit = np.divide(n, norm[:, None], out=np.zeros_like(n), where=norm[:, None] > 1e-14)
    return unit, area, tris.mean(axis=1)


# ---------------------------------------------------------------- 人体

@dataclass
class BodyMesh:
    tris: np.ndarray      # (M,3,3)
    normals: np.ndarray   # 外向き単位法線
    areas: np.ndarray
    centroids: np.ndarray
    part: np.ndarray      # 部位名(文字列)の配列

    PARTS = ("上半身", "太もも", "すね", "足(靴)")
    LOWER = ("太もも", "すね", "足(靴)")


def _cylinder(cx, cy, a, b, z0, z1, nseg=16, nz=6, top=False):
    """楕円柱の側面(と上面)。外向き法線付きで返す。"""
    phi = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    z = np.linspace(z0, z1, nz)
    P = np.stack(
        [
            np.broadcast_to(cx + a * np.cos(phi), (nz, nseg)),
            np.broadcast_to(cy + b * np.sin(phi), (nz, nseg)),
            np.broadcast_to(z[:, None], (nz, nseg)),
        ],
        axis=2,
    )
    tris = grid_to_tris(P)
    n, _, c = tri_normals_areas(tris)
    outward = np.stack([(c[:, 0] - cx) / a**2, (c[:, 1] - cy) / b**2, np.zeros(len(c))], axis=1)
    flip = (n * outward).sum(1) < 0
    tris[flip] = tris[flip][:, ::-1]
    if top:
        ring = P[-1]
        center = np.array([cx, cy, z1])
        cap = np.stack([np.broadcast_to(center, ring.shape), ring, np.roll(ring, -1, axis=0)], axis=1)
        tris = np.concatenate([tris, cap], axis=0)  # 法線は +z(反時計回り)
    return tris


def _sphere(center, r, nseg=12, nlat=8):
    th = np.linspace(0, np.pi, nlat)
    phi = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    P = np.stack(
        [
            center[0] + r * np.sin(th)[:, None] * np.cos(phi)[None],
            center[1] + r * np.sin(th)[:, None] * np.sin(phi)[None],
            center[2] + r * np.cos(th)[:, None] * np.ones_like(phi)[None],
        ],
        axis=2,
    )
    tris = grid_to_tris(P)
    n, _, c = tri_normals_areas(tris)
    flip = (n * (c - np.asarray(center))).sum(1) < 0
    tris[flip] = tris[flip][:, ::-1]
    return tris


def make_body() -> BodyMesh:
    """身長約1.71mの簡易人体(頭・胴・太もも・すね・靴)。腕と荷物は省略。"""
    pieces = [
        ("上半身", _sphere((0.0, 0.0, 1.60), 0.11)),
        ("上半身", _cylinder(0.0, 0.0, 0.12, 0.21, 0.85, 1.47, nseg=20, nz=8, top=True)),
    ]
    for y in (-0.10, 0.10):
        pieces.append(("太もも", _cylinder(0.0, y, 0.08, 0.08, 0.47, 0.85, nz=6)))
        pieces.append(("すね", _cylinder(0.0, y, 0.06, 0.06, 0.10, 0.47, nz=6)))
        pieces.append(("足(靴)", _cylinder(-0.06, y, 0.13, 0.05, 0.0, 0.10, nz=3, top=True)))
    tris = np.concatenate([t for _, t in pieces], axis=0)
    part = np.concatenate([np.full(len(t), name) for name, t in pieces])
    n, a, c = tri_normals_areas(tris)
    keep = a > 1e-12
    return BodyMesh(tris[keep], n[keep], a[keep], c[keep], part[keep])


# ---------------------------------------------------------------- 傘

def make_umbrella(
    R: float,
    H: float,
    hand=(-0.15, 0.0, 1.15),
    shaft_length: float = 0.85,
    tilt_deg: float = 0.0,
    stretch: float = 0.0,
    skirt_length: float = 0.0,
    skirt_windward_only: bool = True,
    n_t: int = 8,
    n_phi: int = 32,
    **_ignored,
) -> np.ndarray:
    """傘のメッシュを作る。

    R, H: 縁の半径と深さ(球冠)。
    stretch: 風上側(-x)の張り出し率。0.2 なら風上側の半径が 1.2 倍。
    skirt_length: 縁から垂らすカーテンの長さ。windward_only なら風上側だけ。
    tilt_deg: 手を支点に風上へ傾ける角度。
    """
    rho = (R**2 + H**2) / (2 * H)
    a_max = np.arccos(1 - H / rho)
    alpha = np.linspace(0, a_max, n_t)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    windward = np.maximum(0.0, -np.cos(phi))  # 風上側で 1、風下側で 0
    r = rho * np.sin(alpha)[:, None] * (1 + stretch * windward)[None]
    x = r * np.cos(phi)[None]
    y = rho * np.sin(alpha)[:, None] * np.sin(phi)[None]
    z = -rho * (1 - np.cos(alpha))[:, None] * np.ones_like(phi)[None]
    P = np.stack([x, y, z], axis=2)

    if skirt_length > 0:
        length = skirt_length * (np.sqrt(windward) if skirt_windward_only else np.ones_like(phi))
        rows = []
        for f in np.linspace(0.25, 1.0, 4):
            row = P[-1].copy()
            row[:, 2] -= f * length
            rows.append(row)
        P = np.concatenate([P, np.stack(rows)], axis=0)

    # 手(支点)基準へ移し、y 軸まわりに風上へ傾ける
    P = P + np.array([0.0, 0.0, shaft_length])
    th = np.radians(tilt_deg)
    xr = P[..., 0] * np.cos(th) - P[..., 2] * np.sin(th)
    zr = P[..., 0] * np.sin(th) + P[..., 2] * np.cos(th)
    P = np.stack([xr, P[..., 1], zr], axis=2) + np.asarray(hand)
    tris = grid_to_tris(P)
    _, a, _ = tri_normals_areas(tris)
    return tris[a > 1e-12]
