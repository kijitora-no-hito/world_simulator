"""等身大の二足歩行ロボットを、形を変えずに大きくしたときの力学(2 乗 3 乗の法則)。

長さを k 倍にすると、質量は k³ 倍、足の裏の面積や骨の断面は k² 倍。地面や骨にかかる圧力は k 倍になる。
歩く速さは √k 倍(振り子としての脚の長さで決まる。フルード数を同じに保つ)。
"""

from __future__ import annotations

import math

G = 9.8


def scaled(g: dict, height_m: float, mass_kg: float | None = None) -> dict:
    k = height_m / g["ref_height_m"]
    mass = g["ref_mass_kg"] * k ** 3 if mass_kg is None else mass_kg
    foot = g["foot_area_ref_m2"] * k ** 2                     # 足の裏 1 つ
    speed = 1.0 * math.sqrt(k)                                 # 歩く速さ [m/s]
    power = g["cot"] * mass * G * speed                        # 歩く電力 [W]
    step_hz = g["step_hz_ref"] / math.sqrt(k)
    rise = g["step_rise_ratio"] * height_m                     # 体の上下動の幅 [m]
    accel = (rise / 2.0) * (2 * math.pi * step_hz) ** 2        # 上下の加速度の振れ [m/s²]
    return {"height_m": height_m, "scale": k, "mass_kg": mass, "foot_pressure_kpa": mass * G / foot / 1000.0,   # 片足で立つ瞬間
            "speed_kmh": speed * 3.6, "walk_kw": power / 1000.0, "kwh_per_km": power / speed / 3.6e6 * 1000.0,
            "battery_kg_per_hour": power / g["pack_wh_per_kg"], "battery_share_1h": power / g["pack_wh_per_kg"] / mass,
            "step_hz": step_hz, "rise_m": rise, "accel_g": accel / G, "stress_ratio": mass * G / k ** 2 / (g["ref_mass_kg"] * G)}


def in_town(g: dict, gt: dict) -> dict:
    """巨大な人型ロボットを、まちの道に歩かせたときの、道・電力・乗り心地の見積もり。"""
    r = scaled(g, gt["height_m"], gt["mass_kg"])
    weight_kn = gt["mass_kg"] * G / 1000.0
    foot_m2 = g["foot_area_ref_m2"] * r["scale"] ** 2
    step_m = gt["step_ratio"] * gt["height_m"]
    width_m = gt["shoulder_ratio"] * gt["height_m"]
    kwh_km = r["kwh_per_km"]
    rms = r["accel_g"] * G / math.sqrt(2.0)                       # 正弦波とみなした上下の加速度の実効値
    hour_kwh = r["walk_kw"]
    return {**r, "weight_kn": weight_kn, "foot_m2": foot_m2, "foot_static_kpa": r["foot_pressure_kpa"], "foot_dynamic_kpa": r["foot_pressure_kpa"] * gt["dynamic_factor"],
            "foot_dynamic_kn": weight_kn * gt["dynamic_factor"], "vs_design_vehicle": weight_kn * gt["dynamic_factor"] / gt["design_vehicle_kn"],
            "vs_design_wheel": weight_kn * gt["dynamic_factor"] / gt["design_wheel_kn"], "vs_truck_tire": r["foot_pressure_kpa"] * gt["dynamic_factor"] / gt["truck_tire_kpa"],
            "step_m": step_m, "width_m": width_m, "lanes": width_m / gt["lane_width_m"], "steps_per_km": 1000.0 / step_m,
            "kwh_per_person_km": kwh_km / gt["crew"], "bus_kwh_per_person_km": gt["bus_kwh_per_km"] / gt["bus_passengers"],
            "humanoid_kwh_per_km": gt["humanoid_kwh_per_km"], "human_kwh_per_km": gt["human_kcal_per_km"] * 1.163e-3,
            "households_equiv": r["walk_kw"] / gt["grid_kw_per_household"], "battery_1h_kg": hour_kwh * 1000.0 / g["pack_wh_per_kg"],
            "charge_h_for_1h_walk": hour_kwh / gt["charger_kw"], "accel_rms_ms2": rms, "vs_uncomfortable": rms / gt["motion_uncomfortable_ms2"]}


def upkeep(robot: dict, cost: dict, gt: dict, walk_kw: float) -> dict:
    """巨大な人型ロボットの、1 年の維持費と、置き場所(駐機)の広さの見積もり。

    値段は、等身大のロボットと同じ「質量あたりの値段」で作れたと置く(本体価格 ÷ 電池込みの質量)。
    保守の割合・使える年数・電気代・動かす日数も、等身大の中央の値をそのまま使う。実際の値は分からない。
    置き場所は、立たせたままの場合(高さが要る)と、寝かせた場合(広さが要る)の 2 通り。
    """
    small_kg = robot["mass_dry_kg"] + robot["battery_kwh"] * 1000.0 / robot["pack_wh_per_kg"]["mid"]
    yen_per_kg = cost["price_yen"]["mid"] / small_kg
    price = yen_per_kg * gt["mass_kg"]
    maintenance = price * cost["maintenance_per_year"]["mid"]
    depreciation = price / cost["life_years"]["mid"]
    kwh_year = walk_kw * gt["walk_h_per_day"] * cost["days_per_year"]
    electricity = kwh_year * cost["electricity_yen_per_kwh"]
    width, depth, c = gt["shoulder_ratio"] * gt["height_m"], gt["depth_ratio"] * gt["height_m"], gt["clearance_m"]
    stand = (width + 2 * c) * (depth + 2 * c)
    lie = (gt["height_m"] + 2 * c) * (width + 2 * c)
    return {"yen_per_kg": yen_per_kg, "price_yen": price, "maintenance_yen_year": maintenance, "depreciation_yen_year": depreciation,
            "electricity_yen_year": electricity, "kwh_year": kwh_year, "total_yen_year": maintenance + depreciation + electricity,
            "small_total_yen_year": cost["price_yen"]["mid"] * (cost["maintenance_per_year"]["mid"] + 1.0 / cost["life_years"]["mid"]),
            "stand_m2": stand, "stand_cars": stand / gt["car_space_m2"], "stand_floors": (gt["height_m"] + c) / gt["floor_height_m"],
            "lie_m2": lie, "lie_cars": lie / gt["car_space_m2"]}


def breakthroughs(g: dict, gt: dict) -> list[dict]:
    """巨大な人型ロボットを成り立たせるのに、いまの技術の何倍が要るか。"""
    same = scaled(g, gt["height_m"])                     # 等身大と同じ作りで大きくした場合
    light = in_town(g, gt)
    need_wh_kg = light["walk_kw"] * 1000.0 * gt["target_hours"] / (gt["target_battery_share"] * gt["mass_kg"])
    cancel = 1.0 - gt["design_wheel_kn"] / light["foot_dynamic_kn"]
    return [
        {"item": "骨組みの素材", "need": f"重さあたりの強さが {same['stress_ratio']:.1f} 倍", "factor": same["stress_ratio"],
         "why": f"等身大と同じ作りのまま {gt['height_m']:.0f} m にすると、骨にかかる力が {same['stress_ratio']:.1f} 倍になる(質量 {same['mass_kg'] / 1000:.0f} t)"},
        {"item": "電池", "need": f"{need_wh_kg:,.0f} Wh/kg(いまの {need_wh_kg / g['pack_wh_per_kg']:.1f} 倍)", "factor": need_wh_kg / g["pack_wh_per_kg"],
         "why": f"{gt['target_hours']:.0f} 時間歩く電池を、機体の {gt['target_battery_share'] * 100:.0f}% に収めるには"},
        {"item": "重さの打ち消し(反重力)", "need": f"重さの {cancel * 100:.0f}% を打ち消す", "factor": 1.0 / (1.0 - cancel),
         "why": f"足を着く瞬間の力({light['foot_dynamic_kn']:.0f} kN)を、道が想定する車輪 1 つぶん({gt['design_wheel_kn']:.0f} kN)まで下げるには"},
        {"item": "操縦席の揺れ止め", "need": f"上下の揺れを {light['accel_rms_ms2'] / gt['comfort_ms2']:.1f} 分の 1 に", "factor": light["accel_rms_ms2"] / gt["comfort_ms2"],
         "why": f"上下の加速度(実効値 {light['accel_rms_ms2']:.1f} m/s²)を、許せる値({gt['comfort_ms2']} m/s²)まで下げるには。上下 {light['rise_m']:.2f} m を吸収する仕掛けが要る"},
        {"item": "歩く効率", "need": f"移動コストを {g['cot'] / 0.2:.0f} 分の 1 に(人なみ)", "factor": g["cot"] / 0.2,
         "why": f"人なみの効率なら、歩く電力は {light['walk_kw'] * 0.2 / g['cot']:,.0f} kW で済む"},
    ]
