"""1 台のロボットの 1 日の電力と、電池の大きさ。

歩く電力は「移動コスト × 重さ × 速さ」(移動コスト CoT = 電力 ÷ (質量 × 重力 × 速さ)。人は約 0.2)。
電池を大きくすると重くなり、歩く電力も増える。「充電なしで 24 時間」に要る電池は、このつり合いから求める。
"""

from __future__ import annotations

G = 9.8
KCAL_TO_KWH = 1.163e-3


def pick(v, key: str = "mid") -> float:
    return v[key] if isinstance(v, dict) else v


def powers(robot: dict, mass_kg: float, carry_kg: float = 0.0, key: str = "mid") -> dict:
    """状態ごとの電力 [W]。mass_kg は電池込みの質量。"""
    base = pick(robot["base_w"], key)
    walk = pick(robot["cot"], key) * (mass_kg + carry_kg) * G * robot["walk_speed_ms"]
    return {"walk": base + walk, "manip": base + robot["stand_w"] + robot["manip_w"], "stand": base + robot["stand_w"], "sleep": robot["sleep_w"]}


def daily_kwh(robot: dict, schedule: dict, mass_kg: float, key: str = "mid") -> dict:
    """1 日の電力量 [kWh] と、状態ごとの内訳。予定に無い時間は待機。"""
    p = powers(robot, mass_kg, schedule.get("carry_kg", 0.0), key)
    hours = {k: schedule.get(k, 0.0) for k in ("walk", "manip", "stand")}
    hours["sleep"] = 24.0 - sum(hours.values())
    parts = {k: p[k] * hours[k] / 1000.0 for k in hours}
    return {"total": sum(parts.values()), "parts": parts, "hours": hours, "power_w": p}


def battery_mass(robot: dict, kwh: float, key: str = "mid") -> float:
    return kwh * 1000.0 / pick(robot["pack_wh_per_kg"], key)


def standalone_battery(robot: dict, schedule: dict, key: str = "mid", hours: float = 24.0) -> dict:
    """充電なしで hours 時間ぶんの予定をこなすのに要る電池 [kWh] と、その質量。電池の重さで歩く電力が増えるぶんを、繰り返しで解く。"""
    kwh = robot["battery_kwh"]
    for _ in range(200):
        mass = robot["mass_dry_kg"] + battery_mass(robot, kwh, key)
        need = daily_kwh(robot, schedule, mass, key)["total"] * hours / 24.0 / robot["usable_fraction"]
        if abs(need - kwh) < 1e-9:
            break
        kwh = need
    mass = robot["mass_dry_kg"] + battery_mass(robot, kwh, key)
    return {"battery_kwh": kwh, "battery_kg": battery_mass(robot, kwh, key), "mass_kg": mass, "battery_share": battery_mass(robot, kwh, key) / mass}


def with_fixed_battery(robot: dict, schedule: dict, key: str = "mid") -> dict:
    """いまの大きさの電池(battery_kwh)で、1 日に何回の充電が要るか、充電に何時間かかるか。"""
    mass = robot["mass_dry_kg"] + battery_mass(robot, robot["battery_kwh"], key)
    day = daily_kwh(robot, schedule, mass, key)
    usable = robot["battery_kwh"] * robot["usable_fraction"]
    active_h = sum(day["hours"][k] for k in ("walk", "manip", "stand"))
    active_kwh = sum(day["parts"][k] for k in ("walk", "manip", "stand"))
    return {"mass_kg": mass, "daily_kwh": day["total"], "parts": day["parts"], "charges_per_day": day["total"] / usable,
            "charge_h_per_day": day["total"] / robot["charger_kw"], "active_runtime_h": usable / (active_kwh / active_h) if active_h else float("inf"),
            "walk_w": day["power_w"]["walk"], "manip_w": day["power_w"]["manip"]}


def human_daily(human: dict) -> dict:
    """人の 1 日のエネルギー(食事)と、歩くときの出力。"""
    return {"daily_kwh": human["food_kcal_per_day"] * KCAL_TO_KWH, "walk_w": human["cot"] * human["mass_kg"] * G * 1.0, "avg_w": human["food_kcal_per_day"] * KCAL_TO_KWH * 1000 / 24}
