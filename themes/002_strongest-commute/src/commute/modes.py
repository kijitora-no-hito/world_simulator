"""通勤手段ごとのモデル。1 日ごとの所要時間と、片道あたりの費用・リスク・運動量などを返す。

入力: 地域の設定 R(config/default.yaml)、手段のパラメータ P(config/modes.yaml)、日ごとの条件 Days。
出力: Trip。年間の集計は evaluate.py が行う。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import physics as ph


@dataclass
class Days:
    """日ごとの条件(長さ n の配列)。すべての手段で同じ日を使い、条件をそろえて比べる。"""
    rain: np.ndarray        # 雨
    snow: np.ndarray        # 路面に雪
    wind: np.ndarray        # 朝の風速 [m/s]
    traffic: np.ndarray     # 道路の所要時間の倍率(平均 1 前後)
    rail_delay: np.ndarray  # 電車の遅れ [分]
    river_ok: np.ndarray    # 川を下れる水量
    temp_go: np.ndarray     # 朝の気温 [℃]
    temp_back: np.ndarray   # 夕方の気温 [℃]
    rh: np.ndarray          # 相対湿度(0〜1)

    @property
    def n(self) -> int:
        return len(self.rain)


def make_days(R: dict, n: int, rng: np.random.Generator) -> Days:
    """地域 R の条件で n 日分の天候・渋滞・遅延を作る。"""
    rain = rng.random(n) < R["rain_prob"]
    snow = rng.random(n) < R["snow_days_per_year"] / 365.0
    wind = R["wind_scale_ms"] * rng.weibull(2.0, n)
    sig = R["road_sigma"]
    traffic = rng.lognormal(-0.5 * sig * sig, sig, n) * np.where(rain, R["rain_slow"], 1.0) * np.where(snow, R["snow_slow"], 1.0)
    rail_delay = np.where(rng.random(n) < R.get("rail_delay_prob", 0.0), rng.exponential(R.get("rail_delay_mean_min", 1.0), n), 0.0)
    river_ok = rng.random(n) < R["river_ok_prob"]
    # 気温と湿度(汗の計算用)。これまでの乱数の列を変えないよう最後に引く。雪や雨の日とは連動させていない
    month = rng.integers(0, 12, n)
    dev = rng.normal(0.0, R["temp_sd_c"], n)
    mean, low = np.array(R["temp_mean_c"], float)[month], np.array(R["temp_min_c"], float)[month]
    temp_go = 0.5 * (mean + low) + dev      # 朝は日平均と最低の中間 [仮定]
    temp_back = mean + dev                  # 夕方は日平均 [仮定]
    rh = np.array(R["humidity_pct"], float)[month] / 100.0
    return Days(rain, snow, wind, traffic, rail_delay, river_ok, temp_go, temp_back, rh)


@dataclass
class Trip:
    """1 つの手段の結果。t_go/t_back は日ごとの片道所要時間 [分]。acct_* は片道 1 回あたりの平均の内訳。"""
    feasible: bool = True
    reason: str = ""
    t_go: np.ndarray | None = None
    t_back: np.ndarray | None = None
    avail: np.ndarray | None = None      # その日に使えるか
    one_way: bool = False                # 行きしか使えない
    acct_go: dict = field(default_factory=dict)
    acct_back: dict = field(default_factory=dict)
    fixed: dict = field(default_factory=dict)   # 年間の固定費 [円] の内訳
    pass_year: float | None = None       # 定期券の年額。あれば「回数 × 運賃」と安い方を使う
    care_min_day: float = 0.0            # 通勤以外に毎日かかる世話の時間 [分](365 日)
    changes_anyway: bool = False         # もともと着替える手段(汗をかいても着替えの時間を足さない)
    wet_go: np.ndarray | None = None     # 服がぬれるほどの汗の量 [g](日ごと、行き)
    wet_back: np.ndarray | None = None
    notes: list = field(default_factory=list)


def infeasible(reason: str) -> Trip:
    return Trip(feasible=False, reason=reason)


def add(a: dict, **kw) -> dict:
    """内訳の辞書に値を足し込む。"""
    for k, v in kw.items():
        a[k] = a.get(k, 0.0) + float(v)
    return a


# 内訳のキー:
#   km_<区分>   その区分で移動する距離(事故率の計算に使う): walk, bicycle, motorcycle, car, bus, rail, e_scooter
#   h_<区分>    時間あたりの事故率を使う手段の時間 [h]: horse, dog_sled, ski, raft, helicopter, kick_scooter, running
#   n_<区分>    1 回あたりの事故率を使う手段の回数: paraglider, parachute, cannon, zipline
#   walk_min / cycle_min / run_min   運動の時間 [分](健康効果)
#   usable_min  読書や睡眠に使える時間 [分]
#   co2_g       CO2 [g]
#   yen         運賃・燃料などの変動費 [円]
#   fine_yen    罰金の期待値 [円]
#   effort_met_min  疲労の量: 基準の強度(車の運転)を超えた分の MET × 分
#   sweat_g     汗の量 [g]
#   sweaty_trips    汗だくで着く割合(0〜1)
#   laundry_yen 汗をかいた服の洗濯 [円]


def effort(t: Trip, back: bool, P: dict, D: Days, minutes, air_ms: float, met: float | None = None,
           metabolic_w: float | None = None, work_w: float = 0.0) -> None:
    """体を動かす区間を 1 つ足す。疲労の量(強度 × 時間)と、その日の気温での汗を記録する。"""
    e = P["effort"]
    if not e["enabled"]:
        return
    body = e["body_kg"]
    m_w = metabolic_w if metabolic_w is not None else met * MET_W_PER_KG * body
    a = t.acct_back if back else t.acct_go
    mins = np.broadcast_to(np.asarray(minutes, float), (D.n,))
    add(a, effort_met_min=float(mins.mean()) * max(m_w / (MET_W_PER_KG * body) - e["ref_met"], 0.0))
    sw = e["sweat"]
    temp = D.temp_back if back else D.temp_go
    clo = ph.clothing_clo(temp, sw["clo_cold_c"], sw["clo_hot_c"], sw["clo_cold"], sw["clo_hot"])
    hb = ph.heat_balance(m_w, work_w, temp, air_ms, D.rh, clo, e["area_m2"], sw["skin_c"], sw["i_cl"])
    g = hb["sweat_g_h"] * mins / 60.0
    add(a, sweat_g=float(g.mean()))
    wet = np.where(hb["wettedness"] > sw["wet_threshold"], g, 0.0)
    key = "wet_back" if back else "wet_go"
    setattr(t, key, wet if getattr(t, key) is None else getattr(t, key) + wet)


def finish(t: Trip, P: dict) -> Trip:
    """汗だくで着いた日の着替えの時間と洗濯代を足す。職場に着いたときだけ着替え、帰りは洗濯だけ。"""
    sw = P["effort"]["sweat"]
    if not t.feasible or not P["effort"]["enabled"]:
        return t
    use = t.avail
    for back in (False, True):
        wet = t.wet_back if back else t.wet_go
        if wet is None or not use.any():
            continue
        sweaty = wet > sw["min_g"]
        frac = float(sweaty[use].mean())
        a = t.acct_back if back else t.acct_go
        add(a, laundry_yen=frac * sw["laundry_yen"])
        if not back:
            add(a, sweaty_trips=frac)
            if not t.changes_anyway:
                t.t_go = t.t_go + sw["change_min"] * sweaty
    return t


MET_W_PER_KG = 1.163   # 1 MET = 1 kcal/kg/h


def _grade(R: dict, back: bool) -> float:
    g = -R["elevation_drop_m"] / (R["distance_km"] * 1000.0)   # 行きは下り
    return -g if back else g


def _walk_min(km: float, grade: float, P: dict, load_factor: float = 1.0) -> float:
    return km / (ph.tobler_walk_kmh(grade, P["walk"]["flat_kmh"]) * load_factor) * 60.0


def _road_min(R: dict, km: float, D: Days, immunity: float = 0.0) -> np.ndarray:
    """道路を車で km 進む所要時間 [分]。immunity は渋滞の影響を受けない割合(二輪のすり抜けなど)。"""
    return km / R["road_speed_kmh"] * 60.0 * D.traffic ** (1.0 - immunity)


def _car_energy(a: dict, km: float, P: dict, share: float = 1.0) -> dict:
    c = P["car"]
    return add(a, yen=km / c["fuel_km_per_l"] * c["fuel_yen_per_l"] * share, co2_g=km * c["co2_g_per_km"] * share)


def _walk_effort(t: Trip, back: bool, P: dict, D: Days, minutes, loaded: bool = False) -> None:
    """歩く区間の疲労と汗。loaded は機材を背負っているとき。"""
    effort(t, back, P, D, minutes, P["walk"]["flat_kmh"] / 3.6, met=P["effort"]["met"]["walk_loaded" if loaded else "walk"])


# ---------------------------------------------------------------- ふつうの手段

def walk(R, P, D, rng):
    d = R["distance_km"]
    t = Trip(avail=np.ones(D.n, bool))
    for back in (False, True):
        m = _walk_min(d, _grade(R, back), P)
        setattr(t, "t_back" if back else "t_go", np.full(D.n, m))
        add(t.acct_back if back else t.acct_go, km_walk=d, walk_min=m)
        effort(t, back, P, D, m, d / m * 60 / 3.6, met=P["effort"]["met"]["walk"])
    t.fixed = {"靴": P["walk"]["shoes_yen_per_km"] * d * 2 * R["_work_days"]}
    return t


def running(R, P, D, rng):
    p, d = P["running"], R["distance_km"]
    t = Trip(avail=np.ones(D.n, bool), changes_anyway=True)
    for back in (False, True):
        ratio = ph.tobler_walk_kmh(_grade(R, back)) / ph.tobler_walk_kmh(0.0)
        m = d / (p["flat_kmh"] * ratio) * 60.0
        setattr(t, "t_back" if back else "t_go", np.full(D.n, m + p["change_min"]))
        add(t.acct_back if back else t.acct_go, h_running=m / 60.0, run_min=m)
        effort(t, back, P, D, m, d / m * 60 / 3.6, met=P["effort"]["met"]["run"])
    t.fixed = {"靴・ウェア": p["gear_yen_per_km"] * d * 2 * R["_work_days"]}
    return t


def _cycle(R, P, D, key, power_fn):
    p, d = P[key], R["distance_km"]
    t = Trip(avail=~D.snow)
    for back in (False, True):
        v = ph.steady_speed(power_fn, p["mass_kg"], _grade(R, back), p["crr"], p["cda"])
        kmh = min(v * 3.6, p["cap_kmh"]) * R["signal_factor"]
        m = d / kmh * 60.0
        tt = m * np.where(D.rain, p["rain_slow"], 1.0) + p["park_min"]
        setattr(t, "t_back" if back else "t_go", tt)
        add(t.acct_back if back else t.acct_go, km_bicycle=d, cycle_min=m * p.get("exercise_share", 1.0),
            fine_yen=p["fine_yen_per_trip"], yen=d * p.get("energy_yen_per_km", 0.0))
        # こぐ出力。速度の上限に当たる下り坂では、その速度を保つのに要る分だけこぐ
        rider_w = p["power_w"]
        if v * 3.6 > p["cap_kmh"]:
            vc = p["cap_kmh"] / 3.6
            rider_w = min(rider_w, max(ph.resist_force(vc, p["mass_kg"], _grade(R, back), p["crr"], p["cda"]) * vc, 0.0))
        e = P["effort"]
        m_w = max(rider_w / e["cycling_efficiency"], e["met"]["cycle_min"] * MET_W_PER_KG * e["body_kg"])
        effort(t, back, P, D, m, kmh / 3.6, metabolic_w=m_w, work_w=rider_w)
    t.fixed = dict(p["fixed"])
    t.fixed["駐輪場"] = R["bike_parking_yen_per_month"] * 12
    return t


def bicycle(R, P, D, rng):
    return _cycle(R, P, D, "bicycle", P["bicycle"]["power_w"])


def e_bike(R, P, D, rng):
    return _cycle(R, P, D, "e_bike", ph.ebike_power(P["e_bike"]["power_w"], P["e_bike"]["motor_max_w"]))


def motorcycle(R, P, D, rng):
    p, d = P["motorcycle"], R["distance_km"]
    t = Trip(avail=~D.snow)
    base = _road_min(R, d, D, p["congestion_immunity"]) + p["gear_min"]
    t.t_go, t.t_back = base, base.copy()
    for a in (t.acct_go, t.acct_back):
        add(a, km_motorcycle=d, yen=d / p["fuel_km_per_l"] * P["car"]["fuel_yen_per_l"], co2_g=d * p["co2_g_per_km"],
            fine_yen=p["fine_yen_per_trip"])
    for back in (False, True):
        effort(t, back, P, D, base - p["gear_min"], R["road_speed_kmh"] / 3.6, met=P["effort"]["met"]["motorcycle"])
    t.fixed = dict(p["fixed"])
    t.fixed["駐輪場"] = R["parking_yen_per_month"] * 12 * p["parking_share"]
    return t


def car(R, P, D, rng):
    p, d = P["car"], R["distance_km"]
    t = Trip(avail=np.ones(D.n, bool))
    base = _road_min(R, d, D) + R["car_park_min"]
    t.t_go, t.t_back = base, base.copy()
    for a in (t.acct_go, t.acct_back):
        _car_energy(add(a, km_car=d, fine_yen=p["fine_yen_per_trip"], walk_min=R["car_park_min"] * 0.5), d, P)
    for back in (False, True):
        _walk_effort(t, back, P, D, R["car_park_min"] * 0.5)
    t.fixed = dict(p["fixed"])
    t.fixed["職場の駐車場"] = R["parking_yen_per_month"] * 12
    return t


def taxi(R, P, D, rng):
    p, d = P["taxi"], R["distance_km"]
    if R["taxi_wait_min"] is None:
        return infeasible("朝に呼べるタクシーが無い")
    t = Trip(avail=np.ones(D.n, bool))
    ride = _road_min(R, d, D)
    t.t_go = ride + rng.exponential(R["taxi_wait_min"], D.n)
    t.t_back = ride + rng.exponential(R["taxi_wait_min"], D.n)
    tar = p["tariffs"][R["taxi_tariff"]]
    fare = tar["base_yen"] + math.ceil(max(d - tar["base_km"], 0.0) * 1000.0 / tar["step_m"]) * tar["step_yen"] + tar["pickup_yen"]
    # 時速 10 km 以下で走る時間にかかる加算。低速で走る時間の割合は地域ごとの仮定
    slow = float(ride.mean()) * R["taxi_slow_frac"] * 60.0 / tar["time_step_s"] * tar["step_yen"]
    for a in (t.acct_go, t.acct_back):
        add(a, km_car=d, yen=fare + slow, usable_min=float(ride.mean()) * p["usable_frac"], co2_g=d * P["car"]["co2_g_per_km"])
    return t


def bus(R, P, D, rng):
    p, d = P["bus"], R["distance_km"]
    if not R["transit"]["bus"]:
        return infeasible("路線バスが無い")
    t = Trip(avail=np.ones(D.n, bool))
    walk_m = _walk_min(R["bus_access_km"] * 2, 0.0, P)
    ride = d / R["bus_speed_kmh"] * 60.0 * D.traffic
    fare = p["base_yen"] + p["yen_per_km"] * max(d - p["base_km"], 0.0)
    sched = R["transit"]["bus_headway_min"] / 2.0 + p["stop_wait_min"]   # 始業に合う便が早すぎる分 + 停留所での待ち
    t.t_go, t.t_back = walk_m + sched + ride, walk_m + sched + ride
    for a in (t.acct_go, t.acct_back):
        add(a, km_bus=d, km_walk=R["bus_access_km"] * 2, walk_min=walk_m, usable_min=float(ride.mean()) * p["usable_frac"],
            co2_g=d * p["co2_g_per_km"], yen=fare)
    for back in (False, True):
        _walk_effort(t, back, P, D, walk_m)
    t.pass_year = fare * p["pass_fares_per_year"]
    return t


def train(R, P, D, rng):
    p, d = P["train"], R["distance_km"]
    if not R["transit"]["rail"]:
        return infeasible("鉄道が無い")
    t = Trip(avail=np.ones(D.n, bool))
    walk_km = R["station_access_km"] + R["station_egress_km"]
    walk_m = _walk_min(walk_km, 0.0, P)
    ride = d / R["rail_speed_kmh"] * 60.0
    sched = R["transit"]["rail_headway_min"] / 2.0 + R["rail_transfer_min"]
    t.t_go = walk_m + sched + ride + D.rail_delay
    t.t_back = walk_m + sched + ride + rng.permutation(D.rail_delay)
    fare = R["rail_fare_yen"]
    for a in (t.acct_go, t.acct_back):
        add(a, km_rail=d, km_walk=walk_km, walk_min=walk_m, usable_min=ride * R["rail_usable_frac"], co2_g=d * p["co2_g_per_km"], yen=fare)
    for back in (False, True):
        _walk_effort(t, back, P, D, walk_m)
    t.pass_year = fare * p["pass_fares_per_year"]
    return t


# ---------------------------------------------------------------- その他の手段

def hitchhike(R, P, D, rng):
    p, d = P["hitchhike"], R["distance_km"]
    mean_wait = ph.hitch_wait_mean_min(R["traffic_flow_veh_h"], p["pickup_prob"])
    if not math.isfinite(mean_wait):
        return infeasible("車が通らない")
    t = Trip(avail=np.ones(D.n, bool))
    walk_m = _walk_min(p["walk_km"], 0.0, P)
    t.t_go = walk_m + rng.exponential(mean_wait, D.n) + _road_min(R, d, D)
    t.t_back = walk_m + rng.exponential(mean_wait * p["evening_wait_factor"], D.n) + _road_min(R, d, D)
    for a in (t.acct_go, t.acct_back):
        add(a, km_car=d, km_walk=p["walk_km"], walk_min=walk_m)   # 燃料と CO2 は乗せた車の分なので数えない
    for back in (False, True):
        _walk_effort(t, back, P, D, walk_m)
    t.notes.append(f"平均待ち時間 {mean_wait:.0f} 分(交通量 {R['traffic_flow_veh_h']} 台/時 × 乗せてくれる確率 {p['pickup_prob']:.1%})")
    return t


def kick_scooter(R, P, D, rng):
    p, d = P["kick_scooter"], R["distance_km"]
    t = Trip(avail=~D.snow)
    for back in (False, True):
        g = _grade(R, back)
        kmh = ph.tobler_walk_kmh(g, P["walk"]["flat_kmh"]) if g > p["max_grade"] else p["flat_kmh"] * R["signal_factor"]
        m = d / kmh * 60.0
        setattr(t, "t_back" if back else "t_go", m * np.where(D.rain, p["rain_slow"], 1.0))
        add(t.acct_back if back else t.acct_go, h_kick_scooter=m / 60.0, walk_min=m,
            fine_yen=p["fine_yen"] * p["caught_prob_per_trip"] * (1.0 if R["busy_roads"] else 0.0))
        effort(t, back, P, D, m, kmh / 3.6, met=P["effort"]["met"]["walk" if g > p["max_grade"] else "kick_scooter"])
    t.fixed = dict(p["fixed"])
    return t


def e_scooter(R, P, D, rng):
    p, d = P["e_scooter"], R["distance_km"]
    if d > p["range_km"] * p["range_margin"]:
        return infeasible(f"片道 {d:.0f} km は航続距離 {p['range_km']} km の {p['range_margin']:.0%} を超える")
    t = Trip(avail=~(D.snow | D.rain) if not p["rain_ok"] else ~D.snow)
    for back in (False, True):
        v = ph.steady_speed(p["motor_w"], p["mass_kg"], _grade(R, back), p["crr"], p["cda"])
        kmh = min(v * 3.6, p["cap_kmh"]) * R["signal_factor"]
        setattr(t, "t_back" if back else "t_go", np.full(D.n, d / kmh * 60.0 + p["park_min"]))
        add(t.acct_back if back else t.acct_go, km_e_scooter=d, yen=d * p["energy_yen_per_km"], co2_g=d * p["co2_g_per_km"],
            fine_yen=p["fine_yen_per_trip"])
    t.fixed = dict(p["fixed"])
    return t


def _animal_speed(p: dict, grade: float) -> float:
    """平地の巡航速度から出力を逆算し、坂での速度 [km/h] を出す。"""
    pw = ph.power_from_flat_speed(p["cruise_kmh"] / 3.6, p["mass_kg"], p["crr"], p["cda"])
    return min(ph.steady_speed(pw, p["mass_kg"], grade, p["crr"], p["cda"]) * 3.6, p["cap_kmh"])


def horse(R, P, D, rng):
    p, d = P["horse"], R["distance_km"]
    t = Trip(avail=np.ones(D.n, bool), care_min_day=p["care_min_day"])
    for back in (False, True):
        ride = d / (_animal_speed(p, _grade(R, back)) * R["signal_factor"]) * 60.0
        setattr(t, "t_back" if back else "t_go", np.full(D.n, ride + p["tack_min"]))
        add(t.acct_back if back else t.acct_go, h_horse=ride / 60.0, fine_yen=p["fine_yen_per_trip"])
        effort(t, back, P, D, ride, d / ride * 60 / 3.6, met=P["effort"]["met"]["horse"])
    t.fixed = dict(p["fixed"])
    t.fixed["職場の馬つなぎ場"] = R["parking_yen_per_month"] * 12 * p["parking_share"]
    return t


def dog_sled(R, P, D, rng):
    p, d = P["dog_sled"], R["distance_km"]
    if R["snow_days_per_year"] <= 0:
        return infeasible("雪が無い")
    t = Trip(avail=D.snow.copy(), care_min_day=p["care_min_day"])
    for back in (False, True):
        ride = d / _animal_speed(p, _grade(R, back)) * 60.0
        setattr(t, "t_back" if back else "t_go", np.full(D.n, ride + p["harness_min"]))
        add(t.acct_back if back else t.acct_go, h_dog_sled=ride / 60.0)
        effort(t, back, P, D, ride, d / ride * 60 / 3.6, met=P["effort"]["met"]["dog_sled"])
    t.fixed = dict(p["fixed"])
    return t


def ski(R, P, D, rng):
    p, d = P["ski"], R["distance_km"]
    if R["snow_days_per_year"] <= 0:
        return infeasible("雪が無い")
    t = Trip(avail=D.snow.copy(), changes_anyway=True)
    for back in (False, True):
        g = _grade(R, back)
        v = ph.steady_speed(p["power_w"], p["mass_kg"], g, p["mu_snow"], p["cda"])
        m = d / min(v * 3.6, p["cap_kmh"]) * 60.0
        setattr(t, "t_back" if back else "t_go", np.full(D.n, m + p["change_min"]))
        add(t.acct_back if back else t.acct_go, h_ski=m / 60.0, run_min=m)
        effort(t, back, P, D, m, d / m * 60 / 3.6, met=P["effort"]["met"]["ski"])
    glide = ph.steady_speed(0.0, p["mass_kg"], _grade(R, False), p["mu_snow"], p["cda"])
    t.notes.append("坂が緩く、こがずに滑るだけでは進まない" if glide == 0 else f"こがずに滑ると時速 {glide * 3.6:.0f} km")
    t.fixed = dict(p["fixed"])
    return t


def paraglider(R, P, D, rng):
    p, d = P["paraglider"], R["distance_km"]
    drop = R["elevation_drop_m"]
    if drop <= p["reserve_m"]:
        return infeasible("飛び立つ高さが無い")
    air_km = d / R["detour_factor"]                     # 空中は直線で進める
    glide_km = min(ph.glide_distance(drop, p["glide_ratio"], p["airspeed_ms"], 0.0, p["reserve_m"]) / 1000.0, air_km)
    rest_km = (air_km - glide_km) * R["detour_factor"]  # 届かない分は道を歩く
    fly_min = glide_km * 1000.0 / p["airspeed_ms"] / 60.0
    walk_m = _walk_min(rest_km, _grade(R, False), P, p["carry_speed_factor"])
    t = Trip(one_way=True, avail=(~D.rain) & (~D.snow) & (D.wind < p["wind_limit_ms"]))
    t.t_go = np.full(D.n, p["setup_min"] + fly_min + p["pack_min"] + walk_m)
    add(t.acct_go, n_paraglider=1, km_walk=rest_km, walk_min=walk_m)
    _walk_effort(t, False, P, D, walk_m, loaded=True)
    t.fixed = dict(p["fixed"])
    t.notes.append(f"標高差 {drop:.0f} m で滑空できるのは {glide_km:.1f} km。残り {rest_km:.1f} km は機材を背負って歩く。"
                   f"全区間を飛ぶには標高差 {ph.required_drop(air_km * 1000, p['glide_ratio'], p['reserve_m']):.0f} m が必要")
    return t


def helicopter(R, P, D, rng):
    p, d = P["helicopter"], R["distance_km"]
    air_km = d / R["detour_factor"]
    fly_min = air_km / p["cruise_kmh"] * 60.0 + p["hover_taxi_min"]
    t = Trip(avail=(D.wind < p["wind_limit_ms"]) & (rng.random(D.n) < p["vfr_prob"]))
    ground_km = R["heliport_home_km"] + R["heliport_work_km"]
    ground = _road_min(R, ground_km, D)
    base = ground + p["preflight_min"] + fly_min + p["shutdown_min"]
    t.t_go, t.t_back = base, base.copy()
    block_h = (fly_min + p["billed_ground_min"]) / 60.0
    for a in (t.acct_go, t.acct_back):
        add(a, h_helicopter=fly_min / 60.0, km_car=ground_km, yen=block_h * p["charter_yen_per_h"] + ground_km * p["ground_yen_per_km"],
            co2_g=block_h * p["fuel_l_per_h"] * p["co2_g_per_l"])
    t.fixed = dict(p["fixed"])
    t.notes.append(f"飛んでいるのは {fly_min:.0f} 分。離着陸場所との行き来が {ground_km:.1f} km")
    return t


def parachute(R, P, D, rng):
    p, d = P["parachute"], R["distance_km"]
    desc = ph.parachute_descent(p["exit_m"], p["open_m"], p["freefall_ms"], p["sink_ms"], 0.0)
    drive = _road_min(R, R["airfield_km"], D)
    miss_km = np.abs(rng.normal(0.0, p["landing_sigma_m"], D.n)) / 1000.0 + R["landing_site_km"]
    walk_m = miss_km / P["walk"]["flat_kmh"] * 60.0 / p["carry_speed_factor"]
    t = Trip(one_way=True, avail=(~D.rain) & (~D.snow) & (D.wind < p["wind_limit_ms"]) & (rng.random(D.n) < p["cloud_ok_prob"]))
    t.t_go = drive + p["boarding_min"] + p["climb_min"] + desc["time_s"] / 60.0 + p["stow_min"] + walk_m
    add(t.acct_go, n_parachute=1, km_car=R["airfield_km"], km_walk=float(miss_km.mean()), walk_min=float(walk_m.mean()),
        yen=p["jump_yen"] + p["repack_yen"], co2_g=p["climb_min"] / 60.0 * p["plane_fuel_l_per_h"] * p["co2_g_per_l"])
    _car_energy(t.acct_go, R["airfield_km"], P)
    _walk_effort(t, False, P, D, walk_m, loaded=True)
    t.fixed = dict(p["fixed"])
    t.notes.append(f"飛行場まで {R['airfield_km']} km。降下そのものは {desc['time_s'] / 60:.1f} 分")
    return t


def raft(R, P, D, rng):
    p, d = P["raft"], R["distance_km"]
    if not R["river_to_work"]:
        return infeasible("職場へ向かう川が無い")
    slope = R["elevation_drop_m"] / (d * 1000.0 * R["river_len_factor"])
    v = ph.manning_velocity(R["river_manning_n"], R["river_depth_m"], slope) * p["speed_vs_flow"]
    float_min = d * R["river_len_factor"] * 1000.0 / v / 60.0
    walk_m = _walk_min(p["walk_km"], 0.0, P)
    t = Trip(one_way=True, avail=D.river_ok & ~D.snow, changes_anyway=True)
    t.t_go = np.full(D.n, walk_m + p["inflate_min"] + float_min + R["river_weirs"] * p["portage_min"] + p["pack_change_min"])
    add(t.acct_go, h_raft=float_min / 60.0, km_walk=p["walk_km"], walk_min=walk_m)
    _walk_effort(t, False, P, D, walk_m, loaded=True)
    _walk_effort(t, False, P, D, R["river_weirs"] * p["portage_min"], loaded=True)
    effort(t, False, P, D, float_min, v, met=P["effort"]["met"]["raft"])
    t.fixed = dict(p["fixed"])
    t.notes.append(f"川の勾配 {slope:.2%}、流速 {v * 3.6:.1f} km/h(マニングの式)。堰の迂回 {R['river_weirs']} 回")
    return t


def human_cannon(R, P, D, rng):
    p, d = P["human_cannon"], R["distance_km"]
    v0 = ph.v0_from_accel(p["accel_g"], p["barrel_m"])
    shot = ph.cannon_best(v0, p["mass_kg"], p["cda"])
    air_m = d * 1000.0 / R["detour_factor"]
    n = math.ceil(air_m / shot["range_m"])
    t = Trip(one_way=True, avail=(~D.rain) & (~D.snow) & (D.wind < p["wind_limit_ms"]))
    t.t_go = np.full(D.n, n * (p["load_min"] + shot["time_s"] / 60.0 + p["net_exit_min"]))
    add(t.acct_go, n_cannon=n, yen=n * p["shot_yen"])
    t.fixed = {k: v * n for k, v in p["fixed_per_cannon"].items()}
    t.notes.append(f"加速度 {p['accel_g']} G・砲身 {p['barrel_m']} m で初速 {v0:.0f} m/s、1 発 {shot['range_m']:.0f} m。"
                   f"{n} 門を乗り継ぐ")
    return t


def zipline(R, P, D, rng):
    p, d = P["zipline"], R["distance_km"]
    drop = R["elevation_drop_m"]
    if drop <= 0:
        return infeasible("高低差が無い")
    # 止まらずに着ける最も緩い勾配を探す
    slope = None
    for s in np.arange(0.02, 0.40, 0.005):
        r = ph.zipline_span(p["span_m"], p["span_m"] * s, p["sag_ratio"], p["mass_kg"], p["mu"], p["cda"])
        if r["arrived"]:
            slope, run = float(s), r
            break
    if slope is None:
        return infeasible("どの勾配でも途中で止まる")
    air_km = d / R["detour_factor"]
    zip_km = min(drop / slope / 1000.0, air_km)
    n = math.ceil(zip_km * 1000.0 / p["span_m"])
    rest_km = (air_km - zip_km) * R["detour_factor"]
    walk_m = _walk_min(rest_km, 0.0, P)
    t = Trip(one_way=True, avail=(~D.snow) & (D.wind < p["wind_limit_ms"]))
    t.t_go = np.full(D.n, n * (run["time_s"] / 60.0 + p["transfer_min"]) + walk_m)
    add(t.acct_go, n_zipline=n, km_walk=rest_km, walk_min=walk_m)
    _walk_effort(t, False, P, D, walk_m)
    t.fixed = {"ワイヤーと支柱(年割り)": (zip_km * 1000.0 * p["cable_yen_per_m"] + n * p["tower_yen"]) / p["life_years"],
               "点検": p["inspection_yen_year"]}
    t.notes.append(f"止まらずに着ける最小の勾配は {slope:.1%}(区間 {p['span_m']} m、たるみ {p['sag_ratio']:.0%}、最高時速 {run['v_max'] * 3.6:.0f} km)。"
                   f"標高差 {drop:.0f} m で張れるのは {zip_km:.1f} km({n} 区間)、残り {rest_km:.1f} km は歩く")
    return t


def remote_work(R, P, D, rng):
    p = P["remote_work"]
    t = Trip(avail=np.ones(D.n, bool))
    t.t_go, t.t_back = np.zeros(D.n), np.zeros(D.n)
    add(t.acct_go, yen=p["utility_yen_per_day"])
    return t


def move_next_door(R, P, D, rng):
    p = P["move_next_door"]
    m = _walk_min(p["walk_km"], 0.0, P)
    t = Trip(avail=np.ones(D.n, bool))
    t.t_go, t.t_back = np.full(D.n, m), np.full(D.n, m)
    for a in (t.acct_go, t.acct_back):
        add(a, km_walk=p["walk_km"], walk_min=m)
    for back in (False, True):
        _walk_effort(t, back, P, D, m)
    t.fixed = {"家賃の差額": R["rent_gap_yen_per_month"] * 12, "引っ越し(年割り)": p["moving_yen"] / p["stay_years"]}
    return t


def _finished(f):
    def model(R, P, D, rng):
        return finish(f(R, P, D, rng), P)
    model.__name__ = f.__name__
    return model


MODELS = {f.__name__: _finished(f) for f in (walk, running, bicycle, e_bike, motorcycle, car, taxi, bus, train, hitchhike, kick_scooter,
                                  e_scooter, horse, dog_sled, ski, paraglider, helicopter, parachute, raft, human_cannon,
                                  zipline, remote_work, move_next_door)}
