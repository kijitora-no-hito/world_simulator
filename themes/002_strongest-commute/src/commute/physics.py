"""通勤手段の物理モデル(速度・到達距離・加速度)。

どれも定常状態か質点の簡易モデル。前提は各関数の docstring に書く。
"""

from __future__ import annotations

import math

import numpy as np
from typing import Callable

G = 9.80665
RHO0 = 1.225          # 海面の空気密度 [kg/m3]
SCALE_HEIGHT = 8500.0  # 大気の密度が 1/e になる高さ [m](等温大気の近似)


# ---------------------------------------------------------------- 人力・動物・滑走

LEWIS = 16.5             # Lewis の関係 [K/kPa]
LATENT_J_PER_G = 2430.0  # 汗の蒸発熱 [J/g]


def tobler_walk_kmh(grade: float, flat_kmh: float = 4.8) -> float:
    """坂での歩行速度 [km/h]。Tobler のハイキング関数を、平地で flat_kmh になるよう縮尺したもの。

    grade は 高さ/水平距離(上りが正)。元の式は 6·exp(-3.5·|grade + 0.05|) で、5% の下りが最速。
    """
    return flat_kmh * math.exp(-3.5 * abs(grade + 0.05)) / math.exp(-3.5 * 0.05)


def resist_force(v: float, mass: float, grade: float, crr: float, cda: float, rho: float = RHO0) -> float:
    """速度 v [m/s] で進むときの抵抗力 [N]。転がり(滑り)抵抗 + 坂 + 空気抵抗。grade が負なら坂は推進力になる。"""
    return mass * G * (crr + grade) + 0.5 * rho * cda * v * v


def steady_speed(power: float | Callable[[float], float], mass: float, grade: float, crr: float, cda: float,
                 v_cap: float = 120.0) -> float:
    """出力 power [W](定数、または速度の関数)でつり合う定常速度 [m/s]。

    P(v) = v·抵抗力(v) を二分法で解く。出力 0 でも下りなら終端速度が出る。進めない場合は 0。
    小さい坂角の近似(sinθ≈grade, cosθ≈1)を使う。
    """
    p = power if callable(power) else (lambda v: power)

    def surplus(v):
        return p(v) - v * resist_force(v, mass, grade, crr, cda)

    lo, hi = 1e-3, v_cap
    if surplus(lo) <= 0:
        return 0.0
    if surplus(hi) > 0:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if surplus(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def power_from_flat_speed(v_flat: float, mass: float, crr: float, cda: float) -> float:
    """平地を v_flat [m/s] で進むのに要る出力 [W]。巡航速度の実測値から出力を逆算し、坂の速度を求めるのに使う。"""
    return v_flat * resist_force(v_flat, mass, 0.0, crr, cda)


def ebike_power(rider_w: float, motor_max_w: float = 250.0) -> Callable[[float], float]:
    """電動アシスト自転車の合計出力 [W] を速度の関数で返す。

    日本の基準: 時速 10 km 未満は人力の 2 倍まで、そこから時速 24 km で 0 になるよう直線的に減る。
    """
    def p(v):
        kmh = v * 3.6
        ratio = 2.0 if kmh < 10 else max(0.0, 2.0 * (24 - kmh) / 14)
        return rider_w + min(rider_w * ratio, motor_max_w)
    return p


# ---------------------------------------------------------------- 人間大砲

def air_density(z: float) -> float:
    """高さ z [m] の空気密度 [kg/m3](等温大気)。"""
    return RHO0 * math.exp(-max(z, 0.0) / SCALE_HEIGHT)


def cannon_shot(v0: float, angle_deg: float, mass: float = 70.0, cda: float = 0.15, dt: float | None = None) -> dict:
    """人を初速 v0 [m/s]・仰角 angle_deg で撃ち出したときの弾道(質点、速度の 2 乗に比例する空気抵抗)。

    戻り値: range_m(水平の飛距離), time_s, apex_m, v_land(着地の速さ)。
    抗力係数は速度によらず一定とする。音速を超える領域では実際の抵抗はもっと大きく、空力加熱も無視している。
    """
    th = math.radians(angle_deg)
    x, z, vx, vz, t = 0.0, 0.0, v0 * math.cos(th), v0 * math.sin(th), 0.0
    apex = 0.0

    def acc(z_, vx_, vz_):
        k = 0.5 * air_density(z_) * cda / mass
        sp = math.hypot(vx_, vz_)
        return -k * sp * vx_, -G - k * sp * vz_

    while True:
        sp = math.hypot(vx, vz)
        h = dt if dt else min(0.05, max(1e-4, 2.0 / max(sp, 1.0)))  # 1 歩で 2 m 以上進まない
        # 中点法
        ax, az = acc(z, vx, vz)
        mx, mz = vx + 0.5 * h * ax, vz + 0.5 * h * az
        ax2, az2 = acc(z + 0.5 * h * vz, mx, mz)
        nx, nz = x + h * mx, z + h * mz
        vx, vz = vx + h * ax2, vz + h * az2
        if nz < 0:
            f = z / (z - nz)
            return {"range_m": x + f * (nx - x), "time_s": t + f * h, "apex_m": apex, "v_land": math.hypot(vx, vz)}
        x, z, t = nx, nz, t + h
        apex = max(apex, z)


def cannon_best(v0: float, mass: float = 70.0, cda: float = 0.15) -> dict:
    """初速 v0 で最も遠くへ飛ぶ仰角を探し、そのときの弾道を返す(angle_deg を追加)。"""
    best = None
    for ang in range(10, 81, 2):
        r = cannon_shot(v0, ang, mass, cda)
        if best is None or r["range_m"] > best["range_m"]:
            best = {**r, "angle_deg": ang}
    return best


def cannon_required_v0(distance_m: float, mass: float = 70.0, cda: float = 0.15, v_max: float = 12000.0) -> float | None:
    """distance_m [m] を 1 発で飛ぶのに必要な初速 [m/s]。v_max でも届かなければ None。"""
    if cannon_best(v_max, mass, cda)["range_m"] < distance_m:
        return None
    lo, hi = 1.0, v_max
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if cannon_best(mid, mass, cda)["range_m"] < distance_m:
            lo = mid
        else:
            hi = mid
    return hi


def barrel_accel_g(v0: float, barrel_m: float) -> float:
    """砲身 barrel_m [m] の中で一定の加速度で v0 まで加速するときの加速度 [G]。"""
    return v0 * v0 / (2 * barrel_m) / G


def v0_from_accel(accel_g: float, barrel_m: float) -> float:
    """加速度 accel_g [G]・砲身 barrel_m [m] で出せる初速 [m/s]。"""
    return math.sqrt(2 * accel_g * G * barrel_m)


# ---------------------------------------------------------------- 滑空・降下

def glide_distance(drop_m: float, glide_ratio: float, airspeed: float, headwind: float = 0.0, reserve_m: float = 50.0) -> float:
    """高さ drop_m [m] を使って滑空で進める水平距離 [m]。

    静かな空気での滑空比 glide_ratio、対気速度 airspeed [m/s]、向かい風 headwind [m/s]。
    reserve_m は着陸の進入に残す高さ。上昇気流は使わない前提。
    """
    usable = max(drop_m - reserve_m, 0.0)
    return usable * glide_ratio * max(1.0 - headwind / airspeed, 0.0)


def required_drop(distance_m: float, glide_ratio: float, reserve_m: float = 50.0) -> float:
    """無風で distance_m [m] を滑空するのに必要な高さ [m]。"""
    return distance_m / glide_ratio + reserve_m


def parachute_descent(exit_m: float, open_m: float, v_free: float, sink: float, wind: float) -> dict:
    """航空機からの降下。自由落下は終端速度 v_free [m/s] 一定、開傘後は降下率 sink [m/s] 一定とする。

    戻り値: time_s(降下の合計時間), drift_m(開傘後に風 wind [m/s] で流される距離。操縦で打ち消せる分は含めない)。
    """
    t_free = (exit_m - open_m) / v_free
    t_canopy = open_m / sink
    return {"time_s": t_free + t_canopy, "free_s": t_free, "canopy_s": t_canopy, "drift_m": wind * t_canopy}


# ---------------------------------------------------------------- 川

def manning_velocity(n: float, hydraulic_radius: float, slope: float) -> float:
    """マニングの式による川の平均流速 [m/s]。n: 粗度係数、hydraulic_radius: 径深 [m](広い川では水深にほぼ等しい)、slope: 勾配。"""
    return hydraulic_radius ** (2.0 / 3.0) * math.sqrt(slope) / n


# ---------------------------------------------------------------- ジップライン

def zipline_span(span_m: float, drop_m: float, sag_ratio: float, mass: float = 85.0, mu: float = 0.015, cda: float = 0.6,
                 n: int = 4000) -> dict:
    """1 区間のジップラインを滑る。ワイヤーは放物線(両端の高低差 drop_m、中央のたるみ sag_ratio × span_m)。

    滑車の摩擦 mu と空気抵抗でエネルギーを失う。途中で止まったら arrived=False。
    戻り値: arrived, time_s, v_max, v_end, stop_at_m(止まった位置)。乗り手の重さでワイヤーの形が変わる効果は無視する。
    """
    dx = span_m / n
    sag = sag_ratio * span_m
    v, t, vmax = 1.0, 0.0, 0.0  # 軽く押し出して出発

    def slope(x):  # dz/dx(下りが負)
        return -drop_m / span_m - 4 * sag * (span_m - 2 * x) / span_m ** 2

    for i in range(n):
        s = slope((i + 0.5) * dx)
        ds = dx * math.sqrt(1 + s * s)
        cos = 1 / math.sqrt(1 + s * s)
        # エネルギー: d(v²/2) = [-g·dz - mu·g·cos·ds - (0.5ρCdA/m)v²·ds]
        e = 0.5 * v * v + (-G * s * dx) - mu * G * cos * ds - 0.5 * RHO0 * cda / mass * v * v * ds
        if e <= 0:
            return {"arrived": False, "time_s": None, "v_max": vmax, "v_end": 0.0, "stop_at_m": i * dx}
        v_new = math.sqrt(2 * e)
        t += ds / (0.5 * (v + v_new))
        v = v_new
        vmax = max(vmax, v)
    return {"arrived": True, "time_s": t, "v_max": vmax, "v_end": v, "stop_at_m": span_m}


# ---------------------------------------------------------------- ヒッチハイク

def hitch_wait_mean_min(flow_veh_h: float, pickup_prob: float) -> float:
    """車が 1 時間に flow_veh_h 台通り、1 台ごとに確率 pickup_prob で乗せてくれるときの平均待ち時間 [分](指数分布)。"""
    rate = flow_veh_h * pickup_prob
    return math.inf if rate <= 0 else 60.0 / rate


# ---------------------------------------------------------------- 汗(人体の熱収支)

def sat_vapor_kpa(temp_c):
    """飽和水蒸気圧 [kPa](Tetens の式)。"""
    return 0.6105 * np.exp(17.27 * np.asarray(temp_c, float) / (np.asarray(temp_c, float) + 237.3))


def clothing_clo(temp_c, cold_c: float = 5.0, hot_c: float = 25.0, clo_cold: float = 1.2, clo_hot: float = 0.5):
    """気温に合わせた服の断熱 [clo]。cold_c 以下で clo_cold、hot_c 以上で clo_hot、その間は直線。"""
    f = np.clip((np.asarray(temp_c, float) - cold_c) / (hot_c - cold_c), 0.0, 1.0)
    return clo_cold + (clo_hot - clo_cold) * f


def heat_balance(metabolic_w: float, work_w: float, temp_c, air_ms: float, rh, clo, area_m2: float = 1.8,
                 skin_c: float = 35.0, i_cl: float = 0.4) -> dict:
    """運動中の体の熱収支から、汗で捨てる必要のある熱と皮膚のぬれ率を出す(ASHRAE Handbook の定常 1 節点の式)。

    代謝 metabolic_w [W] から、外への仕事 work_w、呼吸で出る熱、服ごしの対流・放射で出る熱を引いた残り E_req を
    汗の蒸発でまかなう。E_max は皮膚が全面ぬれたときに蒸発で捨てられる上限。ぬれ率 = E_req / E_max。
    日射と、汗が流れ落ちる分は入れていない。temp_c・rh・clo は配列でもよい。
    """
    ta = np.asarray(temp_c, float)
    pa = np.asarray(rh, float) * sat_vapor_kpa(ta)
    clo = np.asarray(clo, float)
    v = max(air_ms, 0.1)
    h_c = max(3.1, 8.3 * v ** 0.6)            # 対流 [W/m²K]
    h = h_c + 4.7                             # + 放射
    r_cl = 0.155 * clo                        # 服の熱抵抗 [m²K/W]
    f_cl = 1.0 + 0.3 * clo                    # 服で増える表面積
    dry = area_m2 * (skin_c - ta) / (r_cl + 1.0 / (f_cl * h))
    resp = 0.0014 * metabolic_w * (34.0 - ta) + 0.0173 * metabolic_w * (5.87 - pa)
    e_req = np.clip(metabolic_w - work_w - resp - dry, 0.0, None)
    h_e = LEWIS * h_c                         # 蒸発 [W/m²kPa]
    e_max = area_m2 * (float(sat_vapor_kpa(skin_c)) - pa) / (r_cl / (LEWIS * i_cl) + 1.0 / (f_cl * h_e))
    e_max = np.clip(e_max, 1.0, None)
    wet = np.clip(e_req / e_max, 0.0, 1.0)
    sweat = np.minimum(e_req, e_max) * 3600.0 / LATENT_J_PER_G
    return {"e_req_w": e_req, "e_max_w": e_max, "wettedness": wet, "sweat_g_h": sweat}
