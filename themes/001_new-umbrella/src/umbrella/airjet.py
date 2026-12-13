"""空気噴射(エアカーテン)傘のモデル。

風上側の縁に沿ったスリットから平面噴流を出し、縁の下から吹き込む雨粒を逸らす。
噴流は自己相似な平面乱流噴流(中心速度 ∝ 距離^-1/2、半値幅 ≈ 0.1×距離)で近似し、
風との重ね合わせで速度場を作る。横風による噴流の曲がりは無視しており、噴射に有利な仮定。
"""

from __future__ import annotations

import numpy as np

from . import drops
from .rain import RHO_AIR

NOZZLE = (drops.CANOPY_XC - drops.CANOPY_R, drops.CANOPY_RIM_Z)


def jet_air_fn(wind, jet_speed, angle_deg, slot_width):
    """風 + 平面噴流の速度場。angle_deg: 0=真下、90=水平に風上向き。"""
    b = np.radians(angle_deg)
    ex, ez = -np.sin(b), -np.cos(b)

    def fn(x, z):
        dx, dz = x - NOZZLE[0], z - NOZZLE[1]
        s = dx * ex + dz * ez
        n = dx * ez - dz * ex
        s_pos = np.maximum(s, 1e-6)
        uc = jet_speed * np.minimum(1.0, 2.5 * np.sqrt(slot_width / s_pos))
        half = np.maximum(slot_width / 2, 0.1 * s_pos)
        u = np.where(s > 0, uc * np.exp(-np.log(2) * (n / half) ** 2), 0.0)
        return wind + u * ex, u * ez

    return fn


def jet_power(jet_speed, slot_width, slot_length, efficiency):
    """噴流を作るのに必要な電力 [W]。"""
    return 0.5 * RHO_AIR * slot_width * slot_length * jet_speed**3 / efficiency


def jet_thrust(jet_speed, slot_width, slot_length):
    """噴射の反力 [N]。"""
    return RHO_AIR * slot_width * slot_length * jet_speed**2


def weber_breakup_speed(d_mm, we_crit=12.0, sigma=0.072):
    """雨粒が分裂し始める相対風速 [m/s](ウェーバー数 We=12 の目安)。"""
    return np.sqrt(we_crit * sigma / (RHO_AIR * d_mm * 1e-3))


def scan(cfg, vts, fluxes):
    """スリット幅・噴射速度・角度を振って下半身の受水量の低減率を求める。"""
    rows = []
    for wind in cfg["wind_speeds"]:
        base, _ = drops.lower_body_flux(wind, vts, fluxes, drops.uniform_wind(wind))
        for width in cfg["slot_widths"]:
            for uj in cfg["jet_speeds"]:
                for ang in cfg["jet_angles_deg"] if uj > 0 else [0]:
                    low, _ = drops.lower_body_flux(wind, vts, fluxes, jet_air_fn(wind, uj, ang, width))
                    power = jet_power(uj, width, cfg["slot_length"], cfg["fan_efficiency"])
                    rows.append(
                        {
                            "wind": wind,
                            "slot_width": width,
                            "jet_speed": uj,
                            "angle": ang,
                            "lower_ratio": low / base if base > 0 else 0.0,
                            "power_w": power,
                            "thrust_n": jet_thrust(uj, width, cfg["slot_length"]),
                            "battery_kg": power * cfg["use_minutes"] / 60 / cfg["battery_wh_per_kg"],
                        }
                    )
    return rows
