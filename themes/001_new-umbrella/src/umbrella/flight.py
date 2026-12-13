"""飛ぶ傘: 推力で雲の上まで上昇して移動する場合の出力・電池・重量。

ローターの運動量理論 + 国際標準大気。機体重量は電池とモーターの重さを含めて反復で閉じる。
"""

from __future__ import annotations

import numpy as np

from .rain import G


def isa(h):
    """国際標準大気の (密度 [kg/m^3], 気温 [K])。対流圏(〜11km)とその上の等温層。"""
    h = float(h)
    if h <= 11000:
        T = 288.15 - 0.0065 * h
        p = 101325 * (T / 288.15) ** 5.2559
    else:
        T = 216.65
        p = 22632 * np.exp(-G * (h - 11000) / (287.05 * T))
    return p / (287.05 * T), T


def rotor_power(thrust, rho, area, v_climb, fom, eta):
    """推力 thrust を出しながら v_climb で上昇(負なら降下)するときの電力 [W]。"""
    vh = np.sqrt(thrust / (2 * rho * area))
    vc = max(v_climb, -1.5 * vh)  # 運動量理論が使える範囲に制限
    ideal = thrust * (vc / 2 + np.sqrt((vc / 2) ** 2 + vh**2))
    return ideal / (fom * eta)


def mission_energy(mass, area, top_m, cfg, dt=5.0):
    """上昇→巡航→降下の消費エネルギー [Wh]、最大電力 [W]、所要時間 [s]。"""
    thrust = mass * G
    fom, eta = cfg["figure_of_merit"], cfg["drive_efficiency"]
    energy = 0.0
    peak = 0.0
    time = 0.0
    h = 0.0
    while h < top_m:  # 上昇
        p = rotor_power(thrust, isa(h)[0], area, cfg["climb_rate"], fom, eta)
        step = min(dt, (top_m - h) / cfg["climb_rate"])
        energy += p * step
        peak = max(peak, p)
        h += cfg["climb_rate"] * step
        time += step
    # 巡航(前進飛行の利得は見込まず、その高度でのホバリング電力で保守的に見積もる)
    p = rotor_power(thrust, isa(top_m)[0], area, 0.0, fom, eta)
    t_cruise = cfg["cruise_distance_m"] / cfg["cruise_speed"]
    energy += p * t_cruise
    peak = max(peak, p)
    time += t_cruise
    while h > 0:  # 降下
        p = rotor_power(thrust, isa(h)[0], area, -cfg["descent_rate"], fom, eta)
        step = min(dt, h / cfg["descent_rate"])
        energy += p * step
        h -= cfg["descent_rate"] * step
        time += step
    return energy / 3600, peak, time


def size_vehicle(diameter, top_m, cfg, max_mass=5000.0):
    """電池・モーター重量を含めて機体を成立させる。成立しなければ feasible=False。"""
    area = np.pi * diameter**2 / 4
    mass = cfg["payload_kg"] + cfg["frame_kg"] + 20.0
    for _ in range(500):
        e_wh, peak, time = mission_energy(mass, area, top_m, cfg)
        battery = e_wh / (cfg["battery_wh_per_kg"] * (1 - cfg["reserve"]))
        motor = peak / 1000 / cfg["motor_kw_per_kg"]
        new = cfg["payload_kg"] + cfg["frame_kg"] + battery + motor
        if not np.isfinite(new) or new > max_mass:
            return {"feasible": False, "diameter": diameter, "top_m": top_m}
        if abs(new - mass) < 0.01:
            mass = new
            break
        mass = 0.5 * (mass + new)
    else:
        return {"feasible": False, "diameter": diameter, "top_m": top_m}
    rho0 = isa(0)[0]
    vh = np.sqrt(mass * G / (2 * rho0 * area))
    return {
        "feasible": True,
        "diameter": diameter,
        "top_m": top_m,
        "mass_kg": mass,
        "battery_kg": battery,
        "motor_kg": motor,
        "energy_kwh": e_wh / 1000,
        "peak_kw": peak / 1000,
        "hover_kw": rotor_power(mass * G, rho0, area, 0.0, cfg["figure_of_merit"], cfg["drive_efficiency"]) / 1000,
        "time_min": time / 60,
        "downwash_ms": 2 * vh,
        "disc_loading": mass * G / area,
        "c_rate": peak / (battery * cfg["battery_wh_per_kg"]),
        "top_temp_c": isa(top_m)[1] - 273.15,
        "top_density_ratio": isa(top_m)[0] / rho0,
    }
