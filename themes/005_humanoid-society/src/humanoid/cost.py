"""ロボット 1 台を使う費用を、「人が 1 時間でやる仕事ぶん」あたりの円に直す。"""

from __future__ import annotations

import numpy as np

KEYS = ("price_yen", "life_years", "maintenance_per_year", "work_h_per_day", "productivity", "supervision")


def per_human_hour(c: dict, daily_kwh: float, v: dict) -> dict:
    """v は KEYS の値(数または配列)。返すのは内訳つきの、人の 1 時間ぶんの仕事あたりの費用 [円]。"""
    hours = v["work_h_per_day"] * c["days_per_year"]                   # 1 年の作業時間
    body = v["price_yen"] / v["life_years"] / hours                    # 本体の償却
    maint = v["price_yen"] * v["maintenance_per_year"] / hours         # 保守
    power = daily_kwh * c["electricity_yen_per_kwh"] * 365.0 / hours   # 電気
    watch = v["supervision"] * c["supervisor_wage_yen"]                # 遠隔の見守り
    per_robot_hour = body + maint + power + watch
    return {"body": body / v["productivity"], "maintenance": maint / v["productivity"], "power": power / v["productivity"], "supervision": watch / v["productivity"],
            "total": per_robot_hour / v["productivity"], "per_robot_hour": per_robot_hour}


def sample(c: dict, n: int, rng: np.random.Generator) -> dict:
    """幅(low〜high)のある値を、中央が mid になる三角分布から引く。価格だけは桁で動くので対数で引く。"""
    out = {}
    for k in KEYS:
        lo, mid, hi = c[k]["low"], c[k]["mid"], c[k]["high"]
        if k == "price_yen":
            out[k] = np.exp(rng.triangular(np.log(lo), np.log(mid), np.log(hi), n))
        else:
            out[k] = rng.triangular(lo, mid, hi, n)
    return out


def break_even_price(c: dict, daily_kwh: float, target_yen: float, **over) -> float:
    """ほかを中央の値にしたとき、人の 1 時間ぶんが target_yen になる本体価格 [円]。届かなければ 0。"""
    v = {k: c[k]["mid"] for k in KEYS}
    v.update(over)
    hours = v["work_h_per_day"] * c["days_per_year"]
    rest = daily_kwh * c["electricity_yen_per_kwh"] * 365.0 / hours + v["supervision"] * c["supervisor_wage_yen"]
    per_price = (1.0 / v["life_years"] + v["maintenance_per_year"]) / hours
    return max(0.0, (target_yen * v["productivity"] - rest) / per_price)
