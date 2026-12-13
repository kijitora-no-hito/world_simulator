"""下半身レインコートの展開シミュレーション(2次元、布を質点の鎖で表す)。

腰のベルトに巻いた布を解放し、重力と風で垂れ下がる様子を位置ベース(Verlet)で解く。
脚は鉛直の壁として扱い、布は脚にめり込まない。奥行き 1 m あたりで計算する。
"""

from __future__ import annotations

import numpy as np

from .rain import G, RHO_AIR

LEG_HALF = 0.08   # 脚の前後の厚みの半分 [m]
WAIST_Z = 0.85


def simulate(
    wind: float,
    side: str,
    hem_mass: float,
    length: float = 0.80,
    areal_density: float = 0.08,
    cd: float = 1.2,
    n: int = 24,
    dt: float = 5e-4,
    t_end: float = 3.0,
    wind_factor: float = 1.0,
    record_every: int = 40,
):
    """布の展開を計算する。

    side: "windward"(風上側=体の前)または "leeward"(風下側=体の後ろ)。
    hem_mass: 裾の錘 [kg/m](奥行き 1 m あたり)。areal_density: 布の面密度 [kg/m^2]。
    wind_factor: 布に当たる風速の倍率(体の陰を考えるとき 1 未満にする)。
    戻り値: 時刻、各時刻の節点座標 (T, n+1, 2)、展開時間 [s]、最終的な裾のめくれ角 [度]。
    """
    seg = length / n
    sign = -1.0 if side == "windward" else 1.0
    x_pin = sign * (LEG_HALF + 0.01)
    mass = np.full(n + 1, areal_density * seg)
    mass[-1] += hem_mass
    # 初期状態: ベルトに巻かれている(全節点が腰の近くに折りたたまれている)
    pos = np.stack([x_pin + sign * 0.002 * np.arange(n + 1), WAIST_Z - 0.001 * np.arange(n + 1)], axis=1)
    prev = pos.copy()
    u = wind * wind_factor
    times, frames = [], []
    deploy_time = None
    for step in range(int(t_end / dt)):
        vel = (pos - prev) / dt
        force = np.zeros_like(pos)
        force[:, 1] -= mass * G
        # 風の抗力: 各線分の法線方向の相対風速の2乗に比例
        d = pos[1:] - pos[:-1]
        ln = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        nx, nz = -d[:, 1] / ln, d[:, 0] / ln
        vmid = 0.5 * (vel[1:] + vel[:-1])
        rel_n = (u - vmid[:, 0]) * nx + (0.0 - vmid[:, 1]) * nz
        fn = 0.5 * RHO_AIR * cd * np.abs(rel_n) * rel_n * ln
        seg_force = np.stack([fn * nx, fn * nz], axis=1)
        force[1:] += 0.5 * seg_force
        force[:-1] += 0.5 * seg_force
        new = pos + (pos - prev) * 0.999 + force / mass[:, None] * dt**2
        prev = pos
        pos = new
        for _ in range(12):  # 長さ拘束と接触
            pos[0] = (x_pin, WAIST_Z)
            d = pos[1:] - pos[:-1]
            ln = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            excess = np.maximum(ln - seg, 0.0)  # 布は伸びないが、たるむことはできる
            corr = d * (excess / ln)[:, None]
            w0 = 1 / mass[:-1]
            w1 = 1 / mass[1:]
            w0[0] = 0.0
            tot = w0 + w1
            pos[:-1] += corr * (w0 / tot)[:, None]
            pos[1:] -= corr * (w1 / tot)[:, None]
            # 脚(|x| < LEG_HALF)と地面に入らない
            if side == "windward":
                pos[:, 0] = np.minimum(pos[:, 0], -LEG_HALF)
            else:
                pos[:, 0] = np.maximum(pos[:, 0], LEG_HALF)
            pos[:, 1] = np.maximum(pos[:, 1], 0.0)
        if deploy_time is None and WAIST_Z - pos[-1, 1] >= 0.95 * length:
            deploy_time = (step + 1) * dt
        if step % record_every == 0:
            times.append(step * dt)
            frames.append(pos.copy())
    hem = pos[-1] - pos[0]
    lift_deg = float(np.degrees(np.arctan2(abs(hem[0]), -hem[1])))
    covered = float(WAIST_Z - pos[:, 1].min())  # 腰から下に覆えている長さ
    return {"t": np.array(times), "frames": np.array(frames), "deploy_time": deploy_time, "lift_deg": lift_deg, "covered": covered}
