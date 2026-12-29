"""まちに二足歩行ロボットが普及したときの、1 つのまちのシミュレーション。

ロボット 1 台ずつが、1 日の予定(家事・見守り・買い物)をこなし、電池が減れば充電し、ときどき故障する。
まちの側には、数の限られた充電器・回収の班・修理の技術者がいて、足りなければ行列ができる。
時間は一定の刻み(5 分)で進める。描画はしない。数えたものを返す。
"""

from __future__ import annotations

import numpy as np

from . import energy as E

HOME, OUT, SHOP, BACK, TO_PUB, QUEUE, CHARGE, FROM_PUB, DOWN, WAIT, REPAIR = range(11)
NAMES = ["家", "店へ歩く", "店", "家へ歩く", "充電器へ歩く", "充電の順番待ち", "まちで充電", "充電から戻る", "動けない(回収待ち)", "修理の順番待ち", "修理中"]
OUTSIDE = (OUT, BACK, TO_PUB, FROM_PUB)          # 歩道を歩いている


def simulate(cfg: dict, seed: int, adoption: float | None = None, record: bool = False, **over) -> dict:
    """1 回の計算。over で town の値を上書きできる(public_chargers_per_1000、technicians_per_1000、mtbf_h など)。

    record=True なら、1 台ずつの状態と、移動の進み具合(0〜1)を刻みごとに記録して返す(絵を描くため)。
    """
    T = dict(cfg["town"], **over)
    R = cfg["robot"]
    rng = np.random.default_rng(seed)
    n = max(1, round(T["households"] * (T["adoption"] if adoption is None else adoption)))
    dt = T["dt_min"]
    steps_day = round(24 * 60 / dt)
    total_days = T["days"] + T["warmup_days"]

    cap = R["battery_kwh"] * R["usable_fraction"]                      # 使える電池 [kWh]
    mass = R["mass_dry_kg"] + E.battery_mass(R, R["battery_kwh"])
    P = E.powers(R, mass, 5.0)                                         # 状態ごとの電力 [W]
    p_walk, p_manip, p_stand, p_sleep = P["walk"], P["manip"], P["stand"], P["sleep"]

    ln = lambda spec, k: spec["median"] * np.exp(rng.normal(0.0, spec["sigma"], k))      # noqa: E731
    d_shop, d_pub = ln(T["shop_distance_m"], n), ln(T["public_distance_m"], n)
    by_bus = d_shop > T["bus_over_m"]
    t_shop = np.where(by_bus, d_shop / (T["bus_speed_kmh"] / 3.6) / 60 + T["bus_wait_min"], d_shop / R["walk_speed_ms"] / 60)      # 片道 [分]
    walk_share = np.where(by_bus, 0.2, 1.0)                            # バスに乗る客は、行程の 2 割だけ歩く
    t_pub = d_pub / R["walk_speed_ms"] / 60
    has_home = rng.random(n) < T["home_charger_share"]

    n_pub = max(0, round(T["public_chargers_per_1000"] * n / 1000))
    n_tech = max(1, round(T["technicians_per_1000"] * n / 1000))
    crews = max(1, round(T["pickup_crews_per_1000"] * n / 1000))

    soc = np.full(n, cap * 0.8)
    state = np.full(n, HOME)
    timer = np.zeros(n)                # 残りの時間 [分](歩く・店・修理)
    since = np.zeros(n)                # いまの状態になった時刻(行列の順番に使う)
    trip_at = np.zeros(n)
    tripped = np.zeros(n, dtype=bool)
    was_out = np.zeros(n, dtype=bool)
    pickup_credit = 0.0

    keep = {k: 0.0 for k in ("planned_h", "done_h", "trips", "trips_done", "failures", "street_failures", "kwh", "kwh_public", "tech_h", "crew_h",
                             "queue_h", "down_h", "wait_h", "repair_h", "robot_h", "bus_pax")}
    series = np.zeros((T["days"] * steps_day, len(NAMES)), dtype=np.int32)
    bus_series = np.zeros(T["days"] * steps_day)
    waits_charge, waits_repair = [], []
    rec_state = np.zeros((T["days"] * steps_day, n), dtype=np.int8) if record else None
    rec_frac = np.zeros((T["days"] * steps_day, n), dtype=np.float32) if record else None
    rec_soc = np.zeros((T["days"] * steps_day, n), dtype=np.float32) if record else None
    rec_where = np.zeros((T["days"] * steps_day, n), dtype=np.int8) if record else None
    frac_at_fail = np.zeros(n, dtype=np.float32)
    state_at_fail = np.zeros(n, dtype=np.int8)

    for step in range(total_days * steps_day):
        day, k = divmod(step, steps_day)
        hour = k * dt / 60
        live = day >= T["warmup_days"]
        h = dt / 60
        if k == 0:
            trip_at = rng.uniform(*T["trip_window"], n)
            tripped[:] = False

        at_home = state == HOME
        work_time = any(a <= hour < b for a, b in T["work_blocks"])
        watch_time = T["watch_block"][0] <= hour < T["watch_block"][1]
        low = soc < cap * T["low_soc"]

        # --- 家: 予定をこなす / 充電する / 出かける
        working = at_home & (work_time | watch_time) & ~low
        power = np.full(n, 0.0)
        power[working] = p_manip if work_time else p_stand
        resting = at_home & ~working
        power[resting] = p_sleep
        charge_home = resting & has_home & (soc < cap * T["full_soc"])
        if live and (work_time or watch_time):
            keep["planned_h"] += n * h
            keep["done_h"] += working.sum() * h
        # 買い物に出る(電池が往復ぶん足りるときだけ)
        need = 2 * t_shop / 60 * p_walk * walk_share / 1000 + T["shop_min"] / 60 * p_manip / 1000
        want = at_home & ~tripped & (hour >= trip_at)
        go = want & (soc > need + cap * 0.1)
        if live:
            keep["trips"] += (want & ~tripped & (np.abs(hour - trip_at) < h)).sum()
        late = want & ~go & (hour >= T["trip_window"][1] + 4.0)       # 夕方になっても出られなければ、その日はあきらめる
        tripped |= late
        state[go], timer[go], tripped[go] = OUT, t_shop[go], True
        if live:
            keep["bus_pax"] += 2 * (go & by_bus).sum()
            bus_series[step - T["warmup_days"] * steps_day] += (go & by_bus).sum()
        # 家に充電器が無いロボットは、まちの充電器へ
        to_pub = (state == HOME) & ~has_home & (soc < cap * T["go_public_soc"]) & (n_pub > 0)
        state[to_pub], timer[to_pub] = TO_PUB, t_pub[to_pub]

        # --- 外: 歩く・店
        walking = np.isin(state, OUTSIDE)
        power[walking] = p_walk * np.where(np.isin(state, (OUT, BACK)), walk_share, 1.0)[walking] + (1 - np.where(np.isin(state, (OUT, BACK)), walk_share, 1.0)[walking]) * p_stand
        power[state == SHOP] = p_manip
        timer[walking | (state == SHOP)] -= dt
        arrive = (state == OUT) & (timer <= 0)
        state[arrive], timer[arrive] = SHOP, T["shop_min"]
        leave = (state == SHOP) & (timer <= 0)
        state[leave], timer[leave] = BACK, t_shop[leave]
        if live:
            keep["bus_pax"] += 0
        home_now = (state == BACK) & (timer <= 0)
        state[home_now] = HOME
        if live:
            keep["trips_done"] += home_now.sum()
        at_pub = (state == TO_PUB) & (timer <= 0)
        state[at_pub], since[at_pub] = QUEUE, step
        back_pub = (state == FROM_PUB) & (timer <= 0)
        state[back_pub] = HOME

        # --- まちの充電器(先に並んだ順)
        free = n_pub - (state == CHARGE).sum()
        if free > 0:
            q = np.flatnonzero(state == QUEUE)
            if len(q):
                pick = q[np.argsort(since[q], kind="stable")[:free]]
                state[pick] = CHARGE
                if live:
                    waits_charge.extend(((step - since[pick]) * dt).tolist())
        charging = state == CHARGE
        add = np.zeros(n)
        add[charging] = T["public_charger_kw"] * h
        add[charge_home & (state == HOME)] = R["charger_kw"] * h
        add = np.minimum(add, cap * T["full_soc"] - soc).clip(min=0)
        if live:
            keep["kwh_public"] += add[charging].sum()
        done_chg = charging & (soc + add >= cap * T["full_soc"] - 1e-9)
        state[done_chg], timer[done_chg] = FROM_PUB, t_pub[done_chg]

        # --- 電池
        use = power * h / 1000
        use = np.where(np.isin(state, (QUEUE, CHARGE, DOWN, WAIT, REPAIR)), 0.0, use)
        soc = np.clip(soc - use + add, 0.0, cap)
        if live:
            keep["kwh"] += use.sum()
        flat = (soc <= 1e-9) & np.isin(state, (OUT, SHOP, BACK, TO_PUB, FROM_PUB))       # 外で電池が切れた

        # --- 故障(動いているときだけ)
        active = working | walking | (state == SHOP)
        fail = (active & (rng.random(n) < h / T["mtbf_h"])) | flat
        if fail.any():
            total_t = np.where(np.isin(state, (OUT, BACK)), t_shop, np.where(np.isin(state, (TO_PUB, FROM_PUB)), t_pub, 1.0))
            frac_at_fail[fail] = np.clip(1.0 - timer[fail] / total_t[fail], 0, 1)
            state_at_fail[fail] = state[fail]
            was_out[fail] = np.isin(state[fail], (OUT, SHOP, BACK, TO_PUB, FROM_PUB))
            if live:
                keep["failures"] += fail.sum()
                keep["street_failures"] += was_out[fail].sum()
            state[fail], since[fail] = DOWN, step

        # --- 回収の班(先に倒れた順)
        pickup_credit = min(pickup_credit + crews * dt / T["pickup_min"], crews)
        d = np.flatnonzero(state == DOWN)
        take = min(len(d), int(pickup_credit))
        if take:
            pick = d[np.argsort(since[d], kind="stable")[:take]]
            pickup_credit -= take
            state[pick], since[pick] = WAIT, step
            timer[pick] = ln(T["repair_h"], take) * 60
            if live:
                keep["crew_h"] += take * T["pickup_min"] / 60

        # --- 修理(営業時間のあいだ、技術者の人数ぶんだけ進む)
        if T["shop_hours"][0] <= hour < T["shop_hours"][1]:
            in_rep = np.flatnonzero(state == REPAIR)
            room = n_tech - len(in_rep)
            if room > 0:
                wq = np.flatnonzero(state == WAIT)
                if len(wq):
                    pick = wq[np.argsort(since[wq], kind="stable")[:room]]
                    state[pick] = REPAIR
                    if live:
                        waits_repair.extend(((step - since[pick]) * dt / 60).tolist())
            rep = state == REPAIR
            timer[rep] -= dt
            if live:
                keep["tech_h"] += rep.sum() * h
            fixed = rep & (timer <= 0)
            state[fixed] = HOME
            soc[fixed] = cap * T["full_soc"]

        if live:
            i = step - T["warmup_days"] * steps_day
            series[i] = np.bincount(state, minlength=len(NAMES))
            if record:
                total_t = np.where(np.isin(state, (OUT, BACK)), t_shop, np.where(np.isin(state, (TO_PUB, FROM_PUB)), t_pub, 1.0))
                rec_state[i] = state
                rec_frac[i] = np.where(state == DOWN, frac_at_fail, np.clip(1.0 - timer / total_t, 0, 1))
                rec_soc[i] = soc / cap
                rec_where[i] = state_at_fail
            keep["queue_h"] += (state == QUEUE).sum() * h
            keep["down_h"] += (state == DOWN).sum() * h
            keep["wait_h"] += (state == WAIT).sum() * h
            keep["repair_h"] += (state == REPAIR).sum() * h
            keep["robot_h"] += n * h

    days = T["days"]
    out = {"robots": n, "public_chargers": n_pub, "technicians": n_tech, "crews": crews, "series": series, "bus_series": bus_series, "dt_min": dt,
           "task_done": keep["done_h"] / max(keep["planned_h"], 1e-9), "trip_done": keep["trips_done"] / max(n * days, 1e-9),
           "availability": 1.0 - (keep["down_h"] + keep["wait_h"] + keep["repair_h"]) / keep["robot_h"],
           "failures_per_robot_year": keep["failures"] / n / days * 365, "street_failures_per_day": keep["street_failures"] / days,
           "kwh_per_robot_day": keep["kwh"] / n / days, "kwh_public_share": keep["kwh_public"] / max(keep["kwh"], 1e-9),
           "charger_wait_min": float(np.mean(waits_charge)) if waits_charge else 0.0, "charger_wait_p95_min": float(np.percentile(waits_charge, 95)) if waits_charge else 0.0,
           "repair_wait_h": float(np.mean(waits_repair)) if waits_repair else 0.0, "repair_wait_p95_h": float(np.percentile(waits_repair, 95)) if waits_repair else 0.0,
           "tech_h_per_robot_year": keep["tech_h"] / n / days * 365, "crew_h_per_robot_year": keep["crew_h"] / n / days * 365,
           "tech_utilization": keep["tech_h"] / (n_tech * (T["shop_hours"][1] - T["shop_hours"][0]) * days),
           "down_on_street_mean": float(series[:, DOWN].mean()), "down_on_street_max": int(series[:, DOWN].max()),
           "walking_max": int(series[:, list(OUTSIDE)].sum(axis=1).max()), "walking_mean_daytime": float(series[:, list(OUTSIDE)].sum(axis=1).reshape(days, -1)[:, round(9 * 60 / dt):round(19 * 60 / dt)].mean()),
           "queue_max": int(series[:, QUEUE].max()), "bus_pax_per_day": keep["bus_pax"] / days,
           "done_h_per_robot_day": keep["done_h"] / n / days + keep["trips_done"] / n / days * (T["shop_min"] / 60 + 2 * float(np.mean(t_shop)) / 60)}
    out["bus_peak_per_hour"] = float(bus_series.reshape(days, 24, -1).sum(axis=2).mean(axis=0).max() * 2)        # 行きと帰りで 2 回乗る
    if record:
        out.update(rec_state=rec_state, rec_frac=rec_frac, rec_soc=rec_soc, rec_where=rec_where, d_shop=d_shop, d_pub=d_pub, by_bus=by_bus, has_home=has_home, state_at_fail=state_at_fail)
    return out


def society_cost(cfg: dict, r: dict, **over) -> dict:
    """1 台・1 年の費用 [円] と、人が 1 時間でやる仕事ぶんあたりの費用。まちの設備(充電器・修理・回収)と保険を含む。"""
    T, C = dict(cfg["town"], **over), cfg["cost"]
    mid = lambda k: C[k]["mid"]      # noqa: E731
    n = r["robots"]
    parts = {
        "本体": mid("price_yen") / mid("life_years"),
        "定期の保守": mid("price_yen") * mid("maintenance_per_year"),
        "故障の修理": r["tech_h_per_robot_year"] * T["technician_yen_per_h"],
        "回収": r["crew_h_per_robot_year"] * T["crew_yen_per_h"],
        "竹の交換": T["bamboo_swaps_per_year"] * T["swap_h"] * T["technician_yen_per_h"],
        "電気": r["kwh_per_robot_day"] * 365 * C["electricity_yen_per_kwh"],
        "まちの充電器": r["public_chargers"] * T["public_charger_yen_per_year"] / n,
        "家の充電器": T["home_charger_share"] * T["home_charger_yen_per_year"],
        "保険": T["insurance_yen_per_year"],
        "遠隔の見守り": mid("supervision") * C["supervisor_wage_yen"] * r["done_h_per_robot_day"] * 365,
    }
    total = sum(parts.values())
    work_h = r["done_h_per_robot_day"] * 365
    return {"parts": parts, "yen_per_robot_year": total, "work_h_per_robot_year": work_h, "yen_per_human_hour": total / max(work_h * mid("productivity"), 1e-9),
            "technicians_per_1000": r["technicians"] / n * 1000, "chargers_per_1000": r["public_chargers"] / n * 1000}
