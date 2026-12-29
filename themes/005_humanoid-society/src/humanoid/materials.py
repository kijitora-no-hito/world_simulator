"""骨組みの管を、素材ごとに設計して比べる。

外径をそろえた中空の管を、片持ちの曲げで設計する。条件は 2 つ。
  たわみ: 先端のたわみ δ = M L² / (3 E I) を、長さ ÷ deflection_ratio までに抑える
  強さ:   曲げ応力 σ = M (D/2) / I を、強さ ÷ 安全率 までに抑える
両方を満たす最小の肉厚を求め、質量・費用・CO2 を出す。中実の棒でも足りなければ「作れない」。
竹は節・含水率・個体差があり、せん断(割れ)に弱い。つなぎ目の設計はここでは扱わない。
"""

from __future__ import annotations

import math


def tube_inertia(D: float, t: float) -> float:
    d = max(0.0, D - 2 * t)
    return math.pi / 64 * (D ** 4 - d ** 4)


def design_link(link: dict, m: dict) -> dict:
    L, D, M = link["length_m"], link["outer_diameter_m"], link["moment_nm"]
    need_stiff = M * L ** 2 / (3 * m["modulus"] * (L / link["deflection_ratio"]))       # たわみから要る断面二次モーメント
    need_strong = M * (D / 2) / (m["strength"] / m["safety"])                           # 強さから要る断面二次モーメント
    need = max(need_stiff, need_strong)
    solid = tube_inertia(D, D / 2)
    if need > solid:
        return {"feasible": False, "governing": "たわみ" if need_stiff >= need_strong else "強さ", "need_over_solid": need / solid}
    d4 = D ** 4 - need * 64 / math.pi
    t = max(link["min_wall_m"], (D - d4 ** 0.25) / 2)
    area = math.pi / 4 * (D ** 2 - (D - 2 * t) ** 2)
    mass = m["density"] * area * L
    inertia = tube_inertia(D, t)
    part = mass * m["yen_per_kg"] + m["process_yen"]
    per_year = (part + link["swap_labor_h"] * link["labor_yen_per_h"]) / m["life_years"]
    return {"feasible": True, "governing": "最小の肉厚" if t == link["min_wall_m"] else ("たわみ" if need_stiff >= need_strong else "強さ"),
            "wall_mm": t * 1000, "mass_kg": mass, "stress_mpa": M * (D / 2) / inertia / 1e6, "allow_mpa": m["strength"] / m["safety"] / 1e6,
            "deflection_mm": M * L ** 2 / (3 * m["modulus"] * inertia) * 1000, "part_yen": part, "yen_per_year": per_year,
            "co2_per_year": mass * m["co2_per_kg"] / m["life_years"], "swaps_per_year": 1.0 / m["life_years"]}
