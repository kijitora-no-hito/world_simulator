"""テーマ005「二足歩行ロボットが普及した社会」実行入口(第 1 段: 1 台の電力と費用、巨大化の力学)。

使い方:
    python run.py                 # 全ステップ
    python run.py                 # energy(電力)→ cost(費用)→ giant(巨大化)→ materials(骨組みの素材)→ town(まちの規模。約 2 分)→ report

結果は outputs/ に CSV・図・report.md として出力する。
"""

from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.markdown import md_table  # noqa: E402
from common.report.plotting import plt, save_figure, setup_japanese_font  # noqa: E402
from humanoid import cost as C  # noqa: E402
from humanoid import energy as E  # noqa: E402
from humanoid import materials as M  # noqa: E402
from humanoid import ros2_results as RR  # noqa: E402
from humanoid import scale as S  # noqa: E402
from humanoid import town as TW  # noqa: E402

OUT = HERE / "outputs"
STATE = {"walk": "歩く", "manip": "手を使う作業", "stand": "立って見守る", "sleep": "待機"}


def load_config() -> dict:
    return yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def step_energy(cfg: dict) -> list[dict]:
    """1 日の電力量、いまの電池での充電回数、充電なしで 24 時間に要る電池。"""
    rows = []
    for name, sch in cfg["schedules"].items():
        for key in ("low", "mid", "high"):          # low = 楽観(電力が小さい・電池が軽い)、high = 悲観
            r = dict(cfg["robot"])
            if key != "mid":                         # 電池は、楽観のとき質量あたりのエネルギーが大きい
                r = dict(r, pack_wh_per_kg=cfg["robot"]["pack_wh_per_kg"]["high" if key == "low" else "low"])
            fixed = E.with_fixed_battery(r, sch, key)
            alone = E.standalone_battery(r, sch, key)
            rows.append({"schedule": name, "label": sch["label"], "case": {"low": "楽観", "mid": "中央", "high": "悲観"}[key],
                         "daily_kwh": round(fixed["daily_kwh"], 2), **{f"kwh_{k}": round(v, 2) for k, v in fixed["parts"].items()},
                         "walk_w": round(fixed["walk_w"]), "manip_w": round(fixed["manip_w"]), "active_runtime_h": round(fixed["active_runtime_h"], 1),
                         "charges_per_day": round(fixed["charges_per_day"], 2), "charge_h_per_day": round(fixed["charge_h_per_day"], 1),
                         "standalone_kwh": round(alone["battery_kwh"], 1), "standalone_battery_kg": round(alone["battery_kg"], 1),
                         "standalone_mass_kg": round(alone["mass_kg"], 1), "standalone_battery_share": round(alone["battery_share"], 3)})
    h = E.human_daily(cfg["human"])
    rows.append({"schedule": "human", "label": "人(食事)", "case": "—", "daily_kwh": round(h["daily_kwh"], 2), "walk_w": round(h["walk_w"])})
    write_csv("energy.csv", rows)
    return rows


def step_cost(cfg: dict) -> dict:
    """人の 1 時間ぶんの仕事あたりの費用。中央の値と、幅を持たせたモンテカルロ。"""
    c, rng = cfg["cost"], np.random.default_rng(cfg["seed"])
    r = cfg["robot"]
    kwh = E.with_fixed_battery(r, cfg["schedules"]["home"])["daily_kwh"]
    mid = C.per_human_hour(c, kwh, {k: c[k]["mid"] for k in C.KEYS})
    v = C.sample(c, cfg["samples"], rng)
    mc = C.per_human_hour(c, kwh, v)["total"]
    lab = cfg["labor"]
    house = rng.triangular(lab["housekeeping"]["low"], lab["housekeeping"]["mid"], lab["housekeeping"]["high"], cfg["samples"])
    q = np.percentile(mc, [2.275, 15.866, 50, 84.134, 97.725])
    rows = [{"item": "中央の値", **{k: round(float(x)) for k, x in mid.items()}}]
    rows.append({"item": "モンテカルロ", "q02": round(q[0]), "q16": round(q[1]), "q50": round(q[2]), "q84": round(q[3]), "q98": round(q[4]),
                 "p_below_min_wage": round(float(np.mean(mc < lab["minimum_wage"])), 4), "p_below_housekeeping": round(float(np.mean(mc < house)), 4),
                 "p_below_housekeeping_mid": round(float(np.mean(mc < lab["housekeeping"]["mid"])), 4)})
    for label, target in (("最低賃金", lab["minimum_wage"]), ("家事代行(目安)", lab["housekeeping"]["mid"])):
        rows.append({"item": f"つり合う本体価格: {label}", "target_yen": target, "price_mid": round(C.break_even_price(c, kwh, target)),
                     "price_if_equal_to_human": round(C.break_even_price(c, kwh, target, productivity=1.0)),
                     "price_if_equal_and_16h": round(C.break_even_price(c, kwh, target, productivity=1.0, work_h_per_day=16.0)),
                     "price_if_equal_16h_no_watch": round(C.break_even_price(c, kwh, target, productivity=1.0, work_h_per_day=16.0, supervision=0.0))})
    sens = []
    for k in C.KEYS:                                 # 1 つずつ動かしたときの幅
        lo = C.per_human_hour(c, kwh, {**{x: c[x]["mid"] for x in C.KEYS}, k: c[k]["low"]})["total"]
        hi = C.per_human_hour(c, kwh, {**{x: c[x]["mid"] for x in C.KEYS}, k: c[k]["high"]})["total"]
        sens.append({"param": k, "low_value": c[k]["low"], "high_value": c[k]["high"], "cost_at_low": round(lo), "cost_at_high": round(hi)})
    write_csv("cost.csv", rows)
    write_csv("cost_sensitivity.csv", sens)
    np.save(OUT / "cost_samples.npy", mc)
    return {"mid": mid, "q": q, "rows": rows, "sens": sens, "mc": mc, "kwh": kwh}


def step_giant(cfg: dict) -> list[dict]:
    """巨大化。形を変えずに大きくした場合と、実在した軽いフレーム(全高 18 m、25 t)の場合。"""
    g = cfg["giant"]
    rows = [dict(S.scaled(g, h), build="等身大と同じ作り") for h in g["heights_m"]]
    rows.append(dict(S.scaled(g, g["light_frame"]["height_m"], g["light_frame"]["mass_kg"]), build="軽いフレーム(実在の像の質量)"))
    write_csv("giant.csv", [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    town = S.in_town(g, cfg["giant_town"])
    write_csv("giant_town.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in town.items()}])
    up = S.upkeep(cfg["robot"], cfg["cost"], cfg["giant_town"], town["walk_kw"])
    write_csv("giant_upkeep.csv", [{k: round(v, 3) for k, v in up.items()}])
    rows.append(town)
    write_csv("giant_breakthroughs.csv", S.breakthroughs(g, cfg["giant_town"]))
    return rows


def step_materials(cfg: dict) -> list[dict]:
    """骨組みの管を素材ごとに設計し、質量・費用・CO2 を 1 台・1 年あたりで比べる。"""
    link, n = cfg["materials"]["link"], cfg["materials"]["link"]["links_per_robot"]
    rows = []
    for key, m in cfg["materials"]["table"].items():
        d = M.design_link(link, m)
        row = {"material": key, "label": m["label"], **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}}
        if d["feasible"]:
            row.update(robot_mass_kg=round(d["mass_kg"] * n, 2), robot_yen_per_year=round(d["yen_per_year"] * n), robot_co2_per_year=round(d["co2_per_year"] * n, 2),
                       robot_swaps_per_year=round(d["swaps_per_year"] * n, 1), life_years=m["life_years"])
        rows.append(row)
        if key == "aluminum" and "thin_wall_m" in link:              # 比較: アルミ合金の肉厚を薄くした場合
            t = M.design_link({**link, "min_wall_m": link["thin_wall_m"]}, m)
            rows.append({"material": "aluminum_thin", "label": f"アルミ合金(肉厚 {link['thin_wall_m'] * 1000:.1f} mm まで許す)",
                         **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()},
                         "robot_mass_kg": round(t["mass_kg"] * n, 2), "robot_yen_per_year": round(t["yen_per_year"] * n), "robot_co2_per_year": round(t["co2_per_year"] * n, 2),
                         "robot_swaps_per_year": round(t["swaps_per_year"] * n, 1), "life_years": m["life_years"]})
    write_csv("materials.csv", rows)
    return rows


TOWN_KEYS = ("task_done", "trip_done", "availability", "failures_per_robot_year", "street_failures_per_day", "kwh_per_robot_day", "kwh_public_share",
             "charger_wait_min", "charger_wait_p95_min", "queue_max", "repair_wait_h", "repair_wait_p95_h", "tech_utilization", "tech_h_per_robot_year",
             "crew_h_per_robot_year", "down_on_street_mean", "down_on_street_max", "walking_max", "walking_mean_daytime", "bus_peak_per_hour", "done_h_per_robot_day")


def _town_job(args):
    key, cfg, seed, adoption, over = args
    r = TW.simulate(cfg, seed, adoption, **over)
    c = TW.society_cost(cfg, r, **over)
    out = {k: float(r[k]) for k in TOWN_KEYS}
    out.update(robots=r["robots"], public_chargers=r["public_chargers"], technicians=r["technicians"], yen_per_robot_year=c["yen_per_robot_year"],
               yen_per_human_hour=c["yen_per_human_hour"], **{f"cost_{k}": v for k, v in c["parts"].items()})
    return key, out


def step_town(cfg: dict) -> list[dict]:
    """まちの規模の計算。普及率・まちの充電器・技術者・故障の間隔を 1 つずつ変える。"""
    T = cfg["town"]
    cases = [("基本", "base", "", T["adoption"], {})]
    cases += [("普及率", "adoption", a, a, {}) for a in T["adoptions"]]
    cases += [("まちの充電器(1,000 台あたり)", "public_chargers_per_1000", v, T["adoption"], {"public_chargers_per_1000": v}) for v in T["public_chargers_list"]]
    cases += [("技術者(1,000 台あたり)", "technicians_per_1000", v, T["adoption"], {"technicians_per_1000": v}) for v in T["technicians_list"]]
    cases += [("故障の間隔 [h]", "mtbf_h", v, T["adoption"], {"mtbf_h": v}) for v in T["mtbf_list"]]
    jobs = [(i, cfg, cfg["seed"] + 100 * k, c[3], c[4]) for i, c in enumerate(cases) for k in range(T["runs"])]
    res: dict[int, list[dict]] = {}
    with Pool() as pool:
        for i, out in pool.imap_unordered(_town_job, jobs, chunksize=2):
            res.setdefault(i, []).append(out)
    rows = []
    for i, (group, param, value, adoption, _) in enumerate(cases):
        row = {"group": group, "param": param, "value": value, "adoption": adoption, "runs": T["runs"]}
        for k in res[i][0]:
            v = np.array([x[k] for x in res[i]], dtype=float)
            row[k] = round(float(v.mean()), 4)
            if k in ("task_done", "availability", "charger_wait_min", "repair_wait_h", "yen_per_human_hour"):
                row[k + "_sd"] = round(float(v.std()), 4)
        rows.append(row)
    write_csv("town.csv", rows)
    return rows


RECORDS = {"base": ("基本(充電器 20 基、故障は 500 時間に 1 回)", {}),
           "few_chargers": ("まちの充電器が少ない(1,000 台あたり 5 基)", {"public_chargers_per_1000": 5.0}),
           "fragile": ("よく壊れる(故障は 100 時間に 1 回)", {"mtbf_h": 100.0})}


def step_record(cfg: dict) -> None:
    """動画・図のために、まちの計算を 1 回ずつ、1 台ごとの状態つきで記録する(2 日ぶん)。"""
    import json
    T = cfg["town"]
    for name, (label, over) in RECORDS.items():
        r = TW.simulate(cfg, cfg["seed"], record=True, days=2, **over)
        meta = {"label": label, "robots": r["robots"], "public_chargers": r["public_chargers"], "technicians": r["technicians"], "dt_min": r["dt_min"],
                "names": TW.NAMES, "work_blocks": T["work_blocks"], "watch_block": T["watch_block"], "low_soc": T["low_soc"],
                "summary": {k: float(r[k]) for k in ("task_done", "availability", "charger_wait_min", "repair_wait_h", "failures_per_robot_year")}}
        np.savez_compressed(OUT / f"record_town_{name}.npz", state=r["rec_state"], frac=r["rec_frac"], soc=r["rec_soc"], where=r["rec_where"], d_shop=r["d_shop"], d_pub=r["d_pub"],
                            by_bus=r["by_bus"], has_home=r["has_home"], series=r["series"], meta=json.dumps(meta, ensure_ascii=False))


def report(cfg: dict, en: list[dict], co: dict, gi: list[dict], ma: list[dict], tw: list[dict]) -> None:
    setup_japanese_font()
    lab = cfg["labor"]
    L = ["# テーマ005 計算結果(第 1 段)", "", "run.py の出力から自動で作った。等身大の二足歩行ロボット 1 台の電力と費用、巨大化の力学。", "",
         "## 1 日の電力", "", "楽観・中央・悲観は、計算機の電力・歩行の移動コスト・電池の軽さを、それぞれの幅の端に置いた場合。", "",
         md_table(["過ごし方", "場合", "1 日の電力量 [kWh]", "歩くとき [W]", "作業のとき [W]", f"いまの電池({cfg['robot']['battery_kwh']} kWh)で動ける時間 [h]", "充電の回数 [回/日]",
                   "充電の時間 [h/日]", "充電なしで 24 時間に要る電池 [kWh]", "その電池の質量 [kg]", "機体に占める割合"],
                  [[r["label"], r["case"], r["daily_kwh"], r["walk_w"], r.get("manip_w", "—"), r.get("active_runtime_h", "—"), r.get("charges_per_day", "—"), r.get("charge_h_per_day", "—"),
                    r.get("standalone_kwh", "—"), r.get("standalone_battery_kg", "—"), f"{r['standalone_battery_share'] * 100:.0f}%" if "standalone_battery_share" in r else "—"] for r in en]), ""]
    fig, ax = plt.subplots(figsize=(8, 4))
    rs = [r for r in en if r["case"] == "中央"]
    bottom = np.zeros(len(rs))
    for k, col in (("walk", "#e07b39"), ("manip", "#3b7dd8"), ("stand", "#5a8f4e"), ("sleep", "#9aa3aa")):
        v = np.array([r[f"kwh_{k}"] for r in rs])
        ax.bar(range(len(rs)), v, bottom=bottom, color=col, label=STATE[k])
        bottom += v
    human = next(r for r in en if r["schedule"] == "human")
    ax.axhline(cfg["robot"]["battery_kwh"], color="#c0392b", ls="--", lw=1.5)
    ax.text(len(rs) - 0.55, cfg["robot"]["battery_kwh"] + 0.1, f"いまの電池 {cfg['robot']['battery_kwh']} kWh", color="#c0392b", ha="right", fontsize=9)
    ax.axhline(human["daily_kwh"], color="#555", ls=":", lw=1.5)
    ax.text(len(rs) - 0.55, human["daily_kwh"] + 0.1, f"人の食事 1 日ぶん {human['daily_kwh']} kWh", color="#555", ha="right", fontsize=9)
    ax.set_xticks(range(len(rs)), [r["label"] for r in rs])
    ax.set_ylabel("1 日の電力量 [kWh]")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, OUT / "fig_energy.png")
    L += ["![1 日の電力](fig_energy.png)", ""]

    m, q = co["mid"], co["q"]
    mcrow = co["rows"][1]
    L += ["## 費用: 人が 1 時間でやる仕事ぶんあたり", "",
          f"中央の値では {m['total']:,.0f} 円(本体 {m['body']:,.0f}、保守 {m['maintenance']:,.0f}、電気 {m['power']:,.0f}、遠隔の見守り {m['supervision']:,.0f})。"
          f"ロボットが動いている 1 時間あたりでは {m['per_robot_hour']:,.0f} 円。", "",
          f"幅を持たせた計算({cfg['samples']:,} 通り)では、順に並べて −2σ {q[0]:,.0f}、−1σ {q[1]:,.0f}、中央 {q[2]:,.0f}、+1σ {q[3]:,.0f}、+2σ {q[4]:,.0f} 円。", "",
          md_table(["比べる相手", "金額 [円/h]", "ロボットのほうが安い割合"],
                   [["最低賃金(全国加重平均)", f"{lab['minimum_wage']:,.0f}", f"{mcrow['p_below_min_wage'] * 100:.1f}%"],
                    ["家事代行(目安)", f"{lab['housekeeping']['mid']:,.0f}", f"{mcrow['p_below_housekeeping_mid'] * 100:.1f}%"],
                    ["家事代行(幅つき)", f"{lab['housekeeping']['low']:,.0f}〜{lab['housekeeping']['high']:,.0f}", f"{mcrow['p_below_housekeeping'] * 100:.1f}%"]]), "",
          "### つり合う本体価格", "",
          md_table(["比べる相手", "ほかは中央の値", "人と同じ速さで働ける", "さらに 1 日 16 時間働く", "さらに見守りが要らない"],
                   [[r["item"].split(": ")[1], f"{r['price_mid'] / 1e4:,.0f} 万円", f"{r['price_if_equal_to_human'] / 1e4:,.0f} 万円", f"{r['price_if_equal_and_16h'] / 1e4:,.0f} 万円",
                     f"{r['price_if_equal_16h_no_watch'] / 1e4:,.0f} 万円"] for r in co["rows"][2:]]), "",
          "### 1 つずつ動かしたときの幅(ほかは中央の値)", "",
          md_table(["項目", "下の値", "上の値", "下の値のとき [円]", "上の値のとき [円]"], [[s["param"], s["low_value"], s["high_value"], f"{s['cost_at_low']:,}", f"{s['cost_at_high']:,}"] for s in co["sens"]]), ""]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.clip(co["mc"], 0, 20000), bins=80, color="#3b7dd8", alpha=0.85)
    for x, label, col in ((lab["minimum_wage"], "最低賃金", "#c0392b"), (lab["housekeeping"]["mid"], "家事代行", "#5a8f4e")):
        ax.axvline(x, color=col, lw=2)
        ax.text(x + 120, ax.get_ylim()[1] * 0.92, f"{label} {x:,.0f} 円", color=col, fontsize=9)
    ax.set_xlabel("人の 1 時間ぶんの仕事あたりの費用 [円](2 万円以上は右端にまとめた)")
    ax.set_ylabel("件数")
    ax.grid(alpha=0.3)
    save_figure(fig, OUT / "fig_cost.png")
    L += ["![費用の分布](fig_cost.png)", ""]

    L += ["## 巨大化(人が乗れる大きさ)", "",
          md_table(["全高 [m]", "作り", "質量 [t]", "片足の接地圧 [kPa]", "骨にかかる応力(等身大 = 1)", "歩く速さ [km/h]", "歩く電力 [kW]", "1 km あたり [kWh]", "1 時間歩く電池が機体に占める割合",
                    "歩調 [歩/s]", "操縦席の上下動 [m]", "上下の加速度 [G]"],
                   [[r["height_m"], r["build"], f"{r['mass_kg'] / 1000:,.2f}", f"{r['foot_pressure_kpa']:,.0f}", f"{r['stress_ratio']:.1f}", f"{r['speed_kmh']:.1f}", f"{r['walk_kw']:,.1f}", f"{r['kwh_per_km']:,.2f}",
                     f"{r['battery_share_1h'] * 100:.0f}%", f"{r['step_hz']:.2f}", f"{r['rise_m']:.2f}", f"{r['accel_g']:.2f}"] for r in gi[:-1]]), ""]
    gt, g = gi[-1], cfg["giant_town"]
    up = S.upkeep(cfg["robot"], cfg["cost"], g, gt["walk_kw"])
    L += ["### まちに投入する(全高 18 m、25 t、1 人乗り)", "",
          md_table(["項目", "値", "比べる相手"],
                   [["機体の重さ", f"{gt['weight_kn']:.0f} kN", f"道路と橋が想定するいちばん重い車 1 台({g['design_vehicle_kn']:.0f} kN)と同じ"],
                    ["片足で立つ瞬間に地面を押す力", f"{gt['foot_dynamic_kn']:.0f} kN", f"その車の {gt['vs_design_vehicle']:.1f} 台ぶんが、足の裏 1 つ({gt['foot_m2']:.1f} m²)にかかる。車輪 1 つの想定({g['design_wheel_kn']:.0f} kN)の {gt['vs_design_wheel']:.0f} 倍"],
                    ["その接地圧", f"{gt['foot_dynamic_kpa']:.0f} kPa", f"大型車のタイヤ({g['truck_tire_kpa']:.0f} kPa)の {gt['vs_truck_tire']:.2f} 倍"],
                    ["歩幅 / 肩幅", f"{gt['step_m']:.1f} m / {gt['width_m']:.1f} m", f"車線 {gt['lanes']:.1f} 本ぶんの幅"],
                    ["歩く速さ", f"時速 {gt['speed_kmh']:.1f} km", "自転車くらい"],
                    ["歩く電力", f"{gt['walk_kw']:,.0f} kW", f"家庭 {gt['households_equiv']:,.0f} 世帯ぶんの契約"],
                    ["1 km あたりの電力量(1 人あたり)", f"{gt['kwh_per_person_km']:.1f} kWh", f"電気バス {gt['bus_kwh_per_person_km']:.3f}(満員の 1 人あたり)、等身大のロボット {gt['humanoid_kwh_per_km']:.2f}、人が歩く {gt['human_kwh_per_km']:.3f}"],
                    ["1 時間歩くための電池", f"{gt['battery_1h_kg'] / 1000:.1f} t", f"機体の {gt['battery_1h_kg'] / gt['mass_kg'] * 100:.0f}%。充電に {gt['charge_h_for_1h_walk']:.1f} 時間(350 kW の充電器)"],
                    ["操縦席の上下動", f"{gt['rise_m']:.2f} m を毎秒 {gt['step_hz']:.2f} 回", f"加速度の実効値 {gt['accel_rms_ms2']:.1f} m/s²。「きわめて不快」の目安の {gt['vs_uncomfortable']:.1f} 倍"]]), "",
          "### 維持費と、置き場所(駐機)", "",
          f"等身大のロボットと同じ、質量あたりの値段({up['yen_per_kg'] / 1e4:.1f} 万円/kg)・保守の割合・使える年数で作れた、と置いた場合(根拠のない置き値)。1 日 {g['walk_h_per_day']:g} 時間歩く。", "",
          md_table(["項目", "値", "比べる相手"],
                   [["本体の値段", f"{up['price_yen'] / 1e8:.1f} 億円", f"等身大 1 台({cfg['cost']['price_yen']['mid'] / 1e4:,.0f} 万円)の {up['price_yen'] / cfg['cost']['price_yen']['mid']:,.0f} 倍"],
                    ["保守", f"年 {up['maintenance_yen_year'] / 1e8:.2f} 億円", "本体の値段の 10%"],
                    ["本体の償却", f"年 {up['depreciation_yen_year'] / 1e8:.2f} 億円", f"{cfg['cost']['life_years']['mid']:g} 年で割る"],
                    ["電気", f"年 {up['electricity_yen_year'] / 1e4:,.0f} 万円", f"{up['kwh_year']:,.0f} kWh"],
                    ["合計", f"年 {up['total_yen_year'] / 1e8:.2f} 億円", f"1 日あたり {up['total_yen_year'] / 365 / 1e4:,.0f} 万円。等身大 1 台(年 {up['small_total_yen_year'] / 1e4:,.0f} 万円)の {up['total_yen_year'] / up['small_total_yen_year']:,.0f} 倍"],
                    ["置き場所(立たせたまま)", f"{up['stand_m2']:.0f} m²、高さ {g['height_m'] + g['clearance_m']:.0f} m", f"乗用車 {up['stand_cars']:.1f} 台ぶんの床に、{up['stand_floors']:.0f} 階建てぶんの高さ"],
                    ["置き場所(寝かせる)", f"{up['lie_m2']:.0f} m²", f"乗用車 {up['lie_cars']:.0f} 台ぶん"]]), "",
          "### 実現に要るブレイクスルー", "",
          md_table(["何が", "どれだけ要るか", "理由"], [[b["item"], b["need"], b["why"]] for b in S.breakthroughs(cfg["giant"], cfg["giant_town"])]), ""]
    T, lab = cfg["town"], cfg["labor"]
    base = tw[0]
    people = T["households"] * T["people_per_household"]
    human_walking = people * T["human_trips_per_person"] * T["human_walk_min"] / (10 * 60)          # 昼の 10 時間に均した、歩いている人の数
    bus_cap = T["bus_capacity"] * T["buses_per_hour"]
    L += ["## まちに普及したとき(第 2 段)", "",
          f"世帯 {T['households']:,}(人口 約 {people:,.0f} 人)のまち。{T['days']} 日ぶんを {T['runs']} 回ずつ計算した平均。基本は、普及率 {T['adoption'] * 100:.0f}%(ロボット {base['robots']:,.0f} 台)、"
          f"まちの充電器 1,000 台あたり {T['public_chargers_per_1000']:.0f} 基、技術者 1,000 台あたり {T['technicians_per_1000']:.0f} 人、故障の間隔 {T['mtbf_h']:.0f} 時間。", "",
          "### 基本の場合", "",
          md_table(["項目", "値"],
                   [["予定した家事・見守りをこなせた割合", f"{base['task_done'] * 100:.0f}%"], ["買い物に行けた割合", f"{base['trip_done'] * 100:.0f}%"],
                    ["動ける状態にある割合", f"{base['availability'] * 100:.1f}%"], ["故障(1 台・1 年)", f"{base['failures_per_robot_year']:.1f} 回"],
                    ["外で動けなくなるロボット(まち全体・1 日)", f"{base['street_failures_per_day']:.1f} 台"], ["同時に道で倒れている台数(平均 / 最大)", f"{base['down_on_street_mean']:.2f} / {base['down_on_street_max']:.0f} 台"],
                    ["1 台・1 日の電力量", f"{base['kwh_per_robot_day']:.2f} kWh"], ["まちの充電器での充電の割合", f"{base['kwh_public_share'] * 100:.0f}%"],
                    ["まちの充電器の待ち時間(平均 / 遅い 5%)", f"{base['charger_wait_min']:.0f} / {base['charger_wait_p95_min']:.0f} 分"], ["充電の行列の最大", f"{base['queue_max']:.0f} 台"],
                    ["修理の待ち時間(平均 / 遅い 5%)", f"{base['repair_wait_h']:.1f} / {base['repair_wait_p95_h']:.1f} 時間"], ["技術者の稼働率", f"{base['tech_utilization'] * 100:.0f}%"],
                    ["昼に歩道を歩いているロボット(平均 / 最大)", f"{base['walking_mean_daytime']:.0f} / {base['walking_max']:.0f} 台"], ["昼に歩いている人(同じまち、均した値)", f"{human_walking:.0f} 人"],
                    ["バスに乗るロボット(いちばん多い 1 時間)", f"{base['bus_peak_per_hour']:.0f} 台(バスの定員の合計 {bus_cap:,} 人の {base['bus_peak_per_hour'] / bus_cap * 100:.1f}%)"]]), ""]
    for group in dict.fromkeys(r["group"] for r in tw[1:]):
        rs = [r for r in tw if r["group"] == group]
        L += [f"### {group} を変える", "",
              md_table([group, "ロボット [台]", "家事をこなせた割合", "動ける割合", "充電の待ち [分]", "充電の行列の最大 [台]", "修理の待ち [h]", "技術者の稼働率", "道で倒れている最大 [台]", "歩道のロボット(昼の平均)[台]",
                        "バス(多い 1 時間)[台]", "人の 1 時間ぶんの費用 [円]"],
                       [[f"{r['value'] * 100:.0f}%" if r["param"] == "adoption" else r["value"], f"{r['robots']:,.0f}", f"{r['task_done'] * 100:.0f}%", f"{r['availability'] * 100:.1f}%", f"{r['charger_wait_min']:.0f}",
                         f"{r['queue_max']:.0f}", f"{r['repair_wait_h']:.1f}", f"{r['tech_utilization'] * 100:.0f}%", f"{r['down_on_street_max']:.0f}", f"{r['walking_mean_daytime']:.0f}", f"{r['bus_peak_per_hour']:.0f}",
                         f"{r['yen_per_human_hour']:,.0f}"] for r in rs]), ""]
    parts = {k[5:]: v for k, v in base.items() if k.startswith("cost_")}
    L += ["### 社会の費用(基本の場合。1 台・1 年)", "",
          md_table(["項目", "円", "割合"], [[k, f"{v:,.0f}", f"{v / base['yen_per_robot_year'] * 100:.0f}%"] for k, v in parts.items()] + [["合計", f"{base['yen_per_robot_year']:,.0f}", "100%"]]), "",
          f"1 台が 1 日にこなす仕事は {base['done_h_per_robot_day']:.1f} 時間。人の半分の速さとすると、人が 1 時間でやる仕事ぶんあたり **{base['yen_per_human_hour']:,.0f} 円**"
          f"(最低賃金 {lab['minimum_wage']:,.0f} 円、家事代行の目安 {lab['housekeeping']['mid']:,.0f} 円)。", ""]
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(parts)
    ax.barh(range(len(labels)), [parts[k] / 1e4 for k in labels], color="#3b7dd8")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("1 台・1 年の費用 [万円]")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, OUT / "fig_town_cost.png")
    L += ["![社会の費用](fig_town_cost.png)", ""]

    loc, lk = RR.localization(OUT), RR.link(OUT)
    if loc:
        L += ["## ROS 2 での検証 1: 自己位置の推定(第 3 段)", "",
              f"家 → 道 → 店 → 道 → 家の 約 {loc[0]['distance_m']:,.0f} m を歩く。本当の位置からセンサーの値を作り、robot_localization の拡張カルマンフィルタで位置を推定した。"
              f"乱数の種を変えた {loc[0]['runs']} 回の平均。", "",
              md_table(["使うセンサー", "誤差の中央値 [m]", "遅い 5% [m]", "最大 [m]", "家に戻ったとき [m]", "1 m を超える時間", "3 m を超える時間", *[f"{v}の中央値 [m]" for v in RR.ZONES.values()]],
                       [[r["label"], f"{r['median_m']:.2f}", f"{r['p95_m']:.2f}", f"{r['max_m']:.1f}", f"{r['final_m']:.2f}", f"{r['over_1m'] * 100:.0f}%", f"{r['over_3m'] * 100:.0f}%",
                         *[f"{r[f'median_{z}']:.2f}" for z in RR.ZONES]] for r in loc]), ""]
        fig, ax = plt.subplots(figsize=(8, 4))
        for key, col in (("legs", "#c0392b"), ("legs_imu", "#e07b39"), ("legs_imu_gnss", "#3b7dd8"), ("all", "#5a8f4e")):
            p = OUT / "ros2" / f"loc_{key}_1.csv"
            if p.exists():
                r = RR.read_run(p)
                ax.plot(r["distance"], r["error"], color=col, lw=1.2, label=RR.SENSORS[key])
        ax.set_yscale("log")
        ax.axhline(1.0, color="#555", ls=":", lw=1)
        ax.set_xlabel("歩いた距離 [m]")
        ax.set_ylabel("位置の誤差 [m](対数)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        save_figure(fig, OUT / "fig_localization.png")
        L += ["![位置の誤差](fig_localization.png)", ""]
    if lk:
        name = {"auto": "人に頼らない", "assist": "要る所だけ人に聞く", "teleop": "人が遠隔で操縦"}
        lk = sorted(lk, key=lambda r: (["auto", "assist", "teleop"].index(r["mode"]), r["outage_per_min"], r["loss"], r["delay_ms"]))
        L += ["## ROS 2 での検証 2: 遠隔の手助けと通信(第 3 段)", "",
              f"{lk[0]['distance_m']:.0f} m を歩く。回線の遅れ・取りこぼし・切断を入れたノードを間にはさんだ。「要る所だけ人に聞く」は 25 m ごとに判断を仰ぎ、人は 5 秒考えて返事をする。"
              "「人が遠隔で操縦」は、合図が 0.3 秒とだえると止まる。時間は 5 倍に早回しして測った。", "",
              md_table(["やり方", "遅れ [ms]", "取りこぼし", "切断 [回/分](1 回 5 秒)", "かかった時間 [s]", "人に頼らない場合の何倍", "止まっていた時間 [s]", "止まった回数", "歩き終えた割合"],
                       [[name[r["mode"]], f"{r['delay_ms']:.0f}", f"{r['loss'] * 100:.0f}%", f"{r['outage_per_min']:.0f}", f"{r['time_s']:.0f}", f"{r['vs_auto']:.2f}", f"{r['wait_s']:.0f}", f"{r['stops']:.0f}",
                         f"{r['finished'] * 100:.0f}%"] for r in lk]), ""]

    link = cfg["materials"]["link"]
    L += ["## 骨組みの素材(竹を使い、定期的に交換する案)", "",
          f"太ももにあたる管(長さ {link['length_m'] * 100:.0f} cm、外径 {link['outer_diameter_m'] * 1000:.0f} mm)を、曲げモーメント {link['moment_nm']:.0f} N·m、"
          f"たわみを長さの 1/{link['deflection_ratio']} までとして設計した。1 台ぶんは、この管 {link['links_per_robot']} 本とみなす。", "",
          md_table(["素材", "肉厚 [mm]", "決め手", "1 本の質量 [kg]", "曲げ応力 / 許せる値 [MPa]", "1 本の値段 [円]", "交換の間隔 [年]", "1 台の骨組み [kg]", "1 台・1 年の費用 [円]", "1 台・1 年の CO2 [kg]", "1 台・1 年の交換 [本]"],
                   [[r["label"], f"{r['wall_mm']:.1f}", r["governing"], f"{r['mass_kg']:.2f}", f"{r['stress_mpa']:.0f} / {r['allow_mpa']:.0f}", f"{r['part_yen']:,.0f}", r["life_years"], r["robot_mass_kg"],
                     f"{r['robot_yen_per_year']:,}", r["robot_co2_per_year"], r["robot_swaps_per_year"]] if r["feasible"] else
                    [r["label"], "—", r["governing"], "作れない", f"中実でも {r['need_over_solid']:.1f} 倍足りない", "—", "—", "—", "—", "—", "—"] for r in ma]), ""]
    mm = {r["material"]: r for r in ma}
    if "aluminum_thin" in mm:
        bam, alu, thin = mm["bamboo"], mm["aluminum"], mm["aluminum_thin"]
        L += [f"- **費用は、アルミ合金のほうが安い。** 竹を {bam['life_years']:g} 年ごとに交換すると 1 台・1 年で {bam['robot_yen_per_year']:,} 円、アルミ合金({alu['life_years']:g} 年ごと)は {alu['robot_yen_per_year']:,} 円。"
              f"竹が {bam['yen_per_year'] / alu['yen_per_year'] * bam['life_years']:.1f} 年もてば、費用は並ぶ。",
              f"- **重さも、アルミ合金を薄くすれば竹より軽い。** 肉厚 {alu['wall_mm']:.1f} mm では {alu['mass_kg']:.2f} kg で竹({bam['mass_kg']:.2f} kg)と並ぶが、{thin['wall_mm']:.1f} mm まで薄くすると {thin['mass_kg']:.2f} kg になる"
              f"(強さでは {thin['stress_mpa']:.0f} / {thin['allow_mpa']:.0f} MPa でまだ余裕がある。へこみやすさは見ていない)。",
              f"- **竹がまさるのは、作るときの CO2。** 1 台・1 年で竹 {bam['robot_co2_per_year']} kg、アルミ合金 {alu['robot_co2_per_year']} kg(薄くしても {thin['robot_co2_per_year']} kg)。",
              "- 素材の値段・加工費・交換の間隔は置き値で、費用の順位はこれに左右される。", ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(OUT / "report.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    cfg = load_config()
    OUT.mkdir(exist_ok=True)
    step_record(cfg)
    report(cfg, step_energy(cfg), step_cost(cfg), step_giant(cfg), step_materials(cfg), step_town(cfg))


if __name__ == "__main__":
    main()
