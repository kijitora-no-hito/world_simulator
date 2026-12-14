"""1 年分の集計。手段が使えない日と、片道しか使えない手段の帰りは、代わりの手段で通う。"""

from __future__ import annotations

import numpy as np

from .modes import Trip


def _sum_acct(parts: list[tuple[float, dict]]) -> dict:
    out: dict = {}
    for n, a in parts:
        for k, v in a.items():
            out[k] = out.get(k, 0.0) + n * v
    return out


def _fare(trip: Trip, n_go: float, n_back: float) -> float:
    """変動費の年額。定期券があれば、回数払いと安い方。"""
    pay = n_go * trip.acct_go.get("yen", 0.0) + n_back * trip.acct_back.get("yen", 0.0)
    return min(pay, trip.pass_year) if trip.pass_year is not None and (n_go + n_back) > 0 else pay


def casualties(tot: dict, risk: dict) -> tuple[float, float, float]:
    """年間の死亡と負傷の期待値(人)と、負傷の費用 [円]。距離あたり・時間あたり・1 回あたりの率を、それぞれの量に掛けて足す。"""
    fatal = injury = medical = 0.0
    for prefix, table, scale in (("km_", risk["per_1e9_km"], 1e-9), ("h_", risk["per_hour"], 1.0), ("n_", risk["per_event"], 1.0)):
        for k, amount in tot.items():
            if k.startswith(prefix):
                r = table[k[len(prefix):]]
                fatal += amount * r["fatal"] * scale
                injury += amount * r["injury"] * scale
                medical += amount * r["injury"] * scale * r.get("injury_yen", risk["injury_yen"])
    return fatal, injury, medical


def health_reduction(tot: dict, health: dict) -> float:
    """運動による全死因死亡リスクの低下率。週あたりの時間に比例し、種類ごとに上限がある(WHO HEAT の方式)。"""
    keep = 1.0
    for key in ("walk", "cycle", "run"):
        h = health[key]
        per_week = tot.get(f"{key}_min", 0.0) / 52.0
        keep *= 1.0 - min(h["cap"], (1.0 - h["rr"]) * per_week / h["ref_min_week"])
    return 1.0 - keep


def annual(trip: Trip, fb: Trip | None, P: dict, work_days: int) -> dict:
    """手段 trip(代わりの手段 fb)で 1 年通ったときの集計。金額換算はしない(generalized で行う)。"""
    n = len(trip.avail)
    years = n / work_days
    use = trip.avail
    if fb is None and not use.all():
        raise ValueError("使えない日があるのに代わりの手段が無い")
    go = np.where(use, trip.t_go, fb.t_go if fb else 0.0)
    back_main = use & (not trip.one_way)
    back = np.where(back_main, trip.t_back if trip.t_back is not None else 0.0, fb.t_back if fb else 0.0)
    n_go, n_back = use.sum() / years, back_main.sum() / years
    f_go, f_back = (work_days - n_go), (work_days - n_back)
    parts = [(n_go, trip.acct_go), (n_back, trip.acct_back)]
    fb_used = fb is not None and (f_go + f_back) > 1e-9
    if fb_used:
        parts += [(f_go, fb.acct_go), (f_back, fb.acct_back)]
    tot = _sum_acct(parts)
    fixed = sum(trip.fixed.values()) + (sum(fb.fixed.values()) if fb_used else 0.0)
    variable = _fare(trip, n_go, n_back) + (_fare(fb, f_go, f_back) if fb_used else 0.0)
    fatal, injury, medical = casualties(tot, P["risk"])
    red = health_reduction(tot, P["health"])
    return {
        "go_mean": float(go.mean()), "go_p95": float(np.percentile(go, 95)), "go_sd": float(go.std()), "back_mean": float(back.mean()),
        "avail": float(use.mean()), "one_way": trip.one_way, "fb_share": float((f_go + f_back) / (2 * work_days)),
        "cost_fixed": fixed, "cost_variable": variable, "cost_fine": tot.get("fine_yen", 0.0),
        "cost_medical": medical, "cost_sweat": tot.get("laundry_yen", 0.0),
        "effort_met_h": tot.get("effort_met_min", 0.0) / 60.0, "sweaty_days": tot.get("sweaty_trips", 0.0), "sweat_l": tot.get("sweat_g", 0.0) / 1000.0,
        "fatal": fatal, "injury": injury, "health_reduction": red, "lives_saved": red * P["health"]["mortality_per_year"],
        "hours_travel": work_days * (float(np.percentile(go, 95)) + float(back.mean())) / 60.0,
        "hours_care": trip.care_min_day * 365.0 / 60.0, "hours_usable": tot.get("usable_min", 0.0) / 60.0,
        "co2_kg": tot.get("co2_g", 0.0) / 1000.0,
        "active_min_week": (tot.get("walk_min", 0.0) + tot.get("cycle_min", 0.0) + tot.get("run_min", 0.0)) / 52.0,
    }


def money(a: dict) -> float:
    """コストの合計 [円/年]: 固定費 + 変動費 + 罰金 + 医療費 + 汗をかいた服の洗濯。"""
    return a["cost_fixed"] + a["cost_variable"] + a["cost_fine"] + a["cost_medical"] + a.get("cost_sweat", 0.0)


def generalized(a: dict, time_yen_per_hour: float, vsl_yen: float, usable_discount: float, co2_yen_per_t: float,
                fatigue_per_met_hour: float = 0.0) -> dict:
    """金額換算した年間の合計(小さいほど良い)と内訳。

    時間は「遅刻しないための出発時刻(行きの 95% 値)+ 帰りの平均 + 世話」。移動中に使える時間は usable_discount の割合だけ差し引く。
    疲労は、体を動かす時間を「基準の強度を 1 MET 超えるごとに fatigue_per_met_hour 倍」だけ余計に重く数える。
    """
    parts = {
        "お金": money(a),
        "時間": time_yen_per_hour * (a["hours_travel"] + a["hours_care"] - usable_discount * a["hours_usable"]),
        "疲労": time_yen_per_hour * fatigue_per_met_hour * a.get("effort_met_h", 0.0),
        "死亡リスク": vsl_yen * a["fatal"],
        "運動の効果": -vsl_yen * a["lives_saved"],
        "CO2": co2_yen_per_t * a["co2_kg"] / 1000.0,
    }
    return {"total": sum(parts.values()), **parts}


def pick_fallback(trip: Trip, candidates: dict[str, Trip], P: dict, work_days: int, central: dict) -> str | None:
    """代わりの手段を、金額換算の合計が最小になるように選ぶ。必要が無ければ None。"""
    if trip.avail.all() and not trip.one_way:
        return None
    best = None
    for name, fb in candidates.items():
        g = generalized(annual(trip, fb, P, work_days), **central)["total"]
        if best is None or g < best[0]:
            best = (g, name)
    return best[1]
