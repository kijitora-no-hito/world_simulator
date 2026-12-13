"""構造・風荷重: 持つ手にかかる力、骨の曲げ応力、反転(おちょこ)風速。

骨はオイラー・ベルヌーイ梁の有限要素法で解く。上ろくろ側の端をピン、受け骨との接合点を
ローラー支持とし、先端は自由。生地の膜張力による荷重分担は無視しており、安全側(厳しめ)の評価。
"""

from __future__ import annotations

import numpy as np

from .rain import RHO_AIR


def dynamic_pressure(wind):
    return 0.5 * RHO_AIR * wind**2


def beam_fem(length, EI, supports, load_fn, n_el=60):
    """梁の有限要素解析。

    supports: たわみを拘束する位置 [m] のリスト。load_fn(s): 分布荷重 [N/m]。
    戻り値: 節点位置、たわみ、曲げモーメント(要素端)、支点反力。
    """
    n = n_el + 1
    s = np.linspace(0, length, n)
    h = length / n_el
    K = np.zeros((2 * n, 2 * n))
    F = np.zeros(2 * n)
    ke = EI / h**3 * np.array(
        [
            [12, 6 * h, -12, 6 * h],
            [6 * h, 4 * h**2, -6 * h, 2 * h**2],
            [-12, -6 * h, 12, -6 * h],
            [6 * h, 2 * h**2, -6 * h, 4 * h**2],
        ]
    )
    gp = np.array([-1, 1]) / np.sqrt(3) * 0.5 + 0.5  # 2点ガウス積分
    for e in range(n_el):
        dof = slice(2 * e, 2 * e + 4)
        K[dof, dof] += ke
        for xi in gp:
            q = load_fn(s[e] + xi * h)
            N = np.array([1 - 3 * xi**2 + 2 * xi**3, h * (xi - 2 * xi**2 + xi**3), 3 * xi**2 - 2 * xi**3, h * (-(xi**2) + xi**3)])
            F[dof] += q * N * h / 2
    fixed = [2 * int(round(p / h)) for p in supports]
    free = np.setdiff1d(np.arange(2 * n), fixed)
    u = np.zeros(2 * n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    reactions = (K @ u - F)[fixed]
    # 曲げモーメントは外力の釣り合いから求める(精度が良い)
    fine = np.linspace(0, length, 2001)
    q = load_fn(fine)
    moment = np.zeros(n)
    for i, si in enumerate(s):
        m = fine >= si
        moment[i] = np.trapezoid(q[m] * (fine[m] - si), fine[m])
        for p, r in zip(supports, reactions):
            if p >= si:
                moment[i] += r * (p - si)
    return s, u[0::2], moment, reactions


def rib_check(rib_length, pressure, n_ribs, joint_ratio, material):
    """骨1本の最大曲げ応力・先端たわみ・受け骨反力。pressure は生地にかかる正味圧力 [Pa]。"""
    d = material["d"]
    inertia = np.pi * d**4 / 64
    a = round(joint_ratio * 60) / 60 * rib_length
    load = lambda s: pressure * 2 * np.pi * np.asarray(s) / n_ribs  # 骨1本が受け持つ幅 = 2πs/n
    s, w, moment, reac = beam_fem(rib_length, material["E"] * inertia, [0.0, a], load)
    sigma = np.abs(moment).max() * (d / 2) / inertia
    return {"stress": sigma, "tip_deflection": abs(w[-1]), "joint_reaction": reac[1], "joint_pos": a}


def failure_wind(rib_length, n_ribs, joint_ratio, material, cp):
    """骨の曲げ応力が強度に達する風速 [m/s](応力は風速の2乗に比例)。"""
    ref = rib_check(rib_length, cp * dynamic_pressure(10.0), n_ribs, joint_ratio, material)
    return 10.0 * np.sqrt(material["strength"] / ref["stress"])


def rib_length_of(shape):
    """球冠の頂点から縁までの弧長(=骨の長さ)。風上張り出しがあればその分長い。"""
    R, H = shape["R"], shape["H"]
    rho = (R**2 + H**2) / (2 * H)
    return rho * np.arccos(1 - H / rho) * (1 + shape.get("stretch", 0.0))


def areas_of(shape):
    """(縁の円板面積, 横から見た傘の投影面積, カーテン部の正面投影面積) [m^2]。"""
    R, H = shape["R"], shape["H"]
    disc = np.pi * R**2
    side = 2 / 3 * 2 * R * H
    L = shape.get("skirt_length", 0.0)
    if L <= 0:
        skirt = 0.0
    elif shape.get("skirt_windward_only", True):
        # 長さ L*sqrt(-cos φ) を正面(y方向の幅)に投影して積分
        phi = np.linspace(np.pi / 2, 3 * np.pi / 2, 400)
        y = R * np.sin(phi)
        skirt = abs(np.trapezoid(L * np.sqrt(np.maximum(0, -np.cos(phi))), y))
    else:
        skirt = 2 * R * L
    return disc, side, skirt


def hold_force(shape, wind, tilt_deg, cfg):
    """通常時(凸面で風を受ける)に手にかかる風荷重 [N] の概算。"""
    disc, side, skirt = areas_of(shape)
    t = np.radians(tilt_deg)
    q = dynamic_pressure(wind)
    return q * (cfg["cd_side"] * side * np.cos(t) ** 2 + cfg["cd_convex"] * disc * np.sin(t) ** 2 + cfg["cd_skirt"] * skirt)


def gust_force(shape, wind, cfg):
    """突風で内側に風を受けたときの荷重 [N](最悪ケース)。"""
    disc, _, skirt = areas_of(shape)
    return dynamic_pressure(wind) * (cfg["cp_concave"] * disc + cfg["cd_skirt"] * skirt)
