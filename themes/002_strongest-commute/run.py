"""テーマ002「最強の通勤手段を考える」実行入口。

使い方:
    python run.py                  # 全ステップ
    python run.py --only physics   # 一部だけ (physics / year / report)

結果は outputs/ に CSV・図・report.md として出力する。
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.markdown import md_table  # noqa: E402
from common.report.plotting import plt, save_figure, setup_japanese_font  # noqa: E402
from commute import evaluate as ev  # noqa: E402
from commute import modes as md  # noqa: E402
from commute import physics as ph  # noqa: E402

OUT = HERE / "outputs"
PART_COLORS = {"お金": "#4c78a8", "時間": "#f58518", "疲労": "#b279a2", "死亡リスク": "#e45756", "運動の効果": "#54a24b", "CO2": "#9d9d9d"}


def load_config() -> tuple[dict, dict]:
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    P = yaml.safe_load((HERE / "config" / "modes.yaml").read_text(encoding="utf-8"))
    for R in cfg["regions"].values():
        R["_work_days"] = cfg["commuter"]["work_days_per_year"]
    return cfg, P


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ 物理の小実験

def step_physics(cfg, P):
    """人間大砲・パラグライダー・ジップライン・川の、手段ごとの物理を単独で調べる。"""
    setup_japanese_font()
    c = P["human_cannon"]
    rows = []
    for v0 in (20, 30, 40, 50, 63, 80, 100, 150, 200, 300, 500, 1000, 2000, 4000, 8000):
        b = ph.cannon_best(v0, c["mass_kg"], c["cda"])
        rows.append({"v0_ms": v0, "range_m": round(b["range_m"], 1), "vacuum_range_m": round(v0 * v0 / ph.G, 1), "angle_deg": b["angle_deg"],
                     "flight_s": round(b["time_s"], 1), "apex_m": round(b["apex_m"], 1), "v_land_ms": round(b["v_land"], 1),
                     "accel_g": round(ph.barrel_accel_g(v0, c["barrel_m"]), 1)})
    write_csv("cannon.csv", rows)
    need = []
    for dist in (59, 100, 300, 1000, 2000, 4000, 8000, 20000):
        v = ph.cannon_required_v0(dist, c["mass_kg"], c["cda"])
        need.append({"distance_m": dist, "v0_ms": None if v is None else round(v, 1),
                     "accel_g": None if v is None else round(ph.barrel_accel_g(v, c["barrel_m"]), 1),
                     "barrel_for_limit_m": None if v is None else round(v * v / (2 * c["accel_g"] * ph.G), 1)})
    write_csv("cannon_required.csv", need)

    fig, ax = plt.subplots(figsize=(8, 5))
    v = [r["v0_ms"] for r in rows]
    ax.loglog(v, [r["range_m"] for r in rows], "o-", label="空気抵抗あり")
    ax.loglog(v, [r["vacuum_range_m"] for r in rows], "--", color="gray", label="真空(v²/g)")
    for km in (8, 20):
        ax.axhline(km * 1000, color="#e45756", lw=0.8)
        ax.text(v[0], km * 1000 * 1.08, f"通勤 {km} km", color="#e45756", fontsize=9)
    ax.set_xlabel("初速 [m/s]"); ax.set_ylabel("飛距離 [m]"); ax.set_title("人間大砲: 初速と飛距離"); ax.legend(); ax.grid(alpha=0.3, which="both")
    save_figure(fig, OUT / "fig_cannon.png")

    # ジップライン: 区間の長さとたるみごとの、止まらずに着ける最小勾配
    z = P["zipline"]
    zrows = []
    for span in (100, 200, 500, 1000, 2000):
        for sag in (0.02, 0.03, 0.05):
            found = None
            for s in np.arange(0.02, 0.40, 0.005):
                r = ph.zipline_span(span, span * s, sag, z["mass_kg"], z["mu"], z["cda"])
                if r["arrived"]:
                    found = (float(s), r)
                    break
            zrows.append({"span_m": span, "sag_ratio": sag, "min_slope": None if found is None else round(found[0], 3),
                          "v_max_kmh": None if found is None else round(found[1]["v_max"] * 3.6, 1),
                          "time_s": None if found is None else round(found[1]["time_s"], 1)})
    write_csv("zipline.csv", zrows)

    # パラグライダー: 標高差と届く距離
    g = P["paraglider"]
    grows = [{"drop_m": d, "reach_km": round(ph.glide_distance(d, g["glide_ratio"], g["airspeed_ms"], 0.0, g["reserve_m"]) / 1000, 2),
              "reach_headwind3_km": round(ph.glide_distance(d, g["glide_ratio"], g["airspeed_ms"], 3.0, g["reserve_m"]) / 1000, 2)}
             for d in (100, 200, 400, 800, 1200, 1600, 2000)]
    write_csv("paraglider.csv", grows)
    print(f"  人間大砲: 初速 8000 m/s でも {rows[-1]['range_m'] / 1000:.1f} km。ジップライン {len(zrows)} 条件。")


# ------------------------------------------------------------------ 1 年分の通勤

def central(cfg) -> dict:
    return dict(cfg["valuation"]["central"])


def run_region(key: str, idx: int, cfg: dict, P: dict) -> tuple[list[dict], dict]:
    R = cfg["regions"][key]
    wd = cfg["commuter"]["work_days_per_year"]
    n = wd * cfg["commuter"]["sim_years"]
    days = md.make_days(R, n, np.random.default_rng([cfg["seed"], idx]))
    trips = {}
    for j, m in enumerate(cfg["modes"]):
        trips[m["id"]] = md.MODELS[m["id"]](R, P, days, np.random.default_rng([cfg["seed"], idx, j + 1]))
    cands = {k: trips[k] for k in cfg["fallback_candidates"] if trips[k].feasible and trips[k].avail.all() and not trips[k].one_way}
    rows, series = [], {}
    for m in cfg["modes"]:
        t = trips[m["id"]]
        row = {"region": key, "region_name": R["name"], "mode": m["id"], "name": m["name"], "group": m.get("group", "other"),
               "feasible": t.feasible, "reason": t.reason}
        if t.feasible:
            fb = ev.pick_fallback(t, {k: v for k, v in cands.items() if k != m["id"]}, P, wd, central(cfg))
            a = ev.annual(t, cands[fb] if fb else None, P, wd)
            g = ev.generalized(a, **central(cfg))
            row.update(fallback=fb or "", **a, cost_total=ev.money(a), **{f"g_{k}": v for k, v in g.items()}, notes=" / ".join(t.notes))
            row["_annual"] = a
            row["limited"] = bool(a["avail"] < cfg["commuter"]["min_avail"])   # 半分以上の日を代わりの手段で通う
            use = t.avail
            row["go_main_mean"] = float(t.t_go[use].mean()) if use.any() else float("nan")
            series[m["id"]] = np.where(use, t.t_go, cands[fb].t_go if fb else 0.0).astype(np.float32)
        rows.append(row)
    return rows, series


def step_year(cfg, P):
    all_rows = []
    for i, key in enumerate(cfg["regions"]):
        rows, series = run_region(key, i, cfg, P)
        np.savez_compressed(OUT / f"go_minutes_{key}.npz", **series)
        all_rows += rows
    # 係数を振ったときの順位
    grid = cfg["valuation"]["grid"]
    sens = []
    for tv in grid["time_yen_per_hour"]:
        for vsl in grid["vsl_yen"]:
            for key in cfg["regions"]:
                scored = []
                for r in all_rows:
                    if r["region"] == key and r["feasible"] and not r["limited"]:
                        c = {**central(cfg), "time_yen_per_hour": tv, "vsl_yen": vsl}
                        scored.append((ev.generalized(r["_annual"], **c)["total"], r["name"], r["group"]))
                scored.sort()
                commute = [s for s in scored if s[2] != "no_commute"]
                sens.append({"time_yen_per_hour": tv, "vsl_yen": vsl, "region": key, "best_all": scored[0][1],
                             "best_commute": commute[0][1], "second_commute": commute[1][1], "third_commute": commute[2][1]})
    write_csv("sensitivity.csv", sens)
    # 汗と疲労を数えない場合の順位(比較用)。同じ乱数で計算し直す
    cfg0, P0 = copy.deepcopy(cfg), copy.deepcopy(P)
    cfg0["valuation"]["central"]["fatigue_per_met_hour"] = 0.0
    P0["effort"]["enabled"] = False
    eff = []
    for i, key in enumerate(cfg["regions"]):
        rows0, _ = run_region(key, i, cfg0, P0)
        for label, rr in (("数える", [r for r in all_rows if r["region"] == key]), ("数えない", rows0)):
            ok = sorted([r for r in rr if r["feasible"] and not r["limited"] and r["group"] != "no_commute"], key=lambda r: r["g_total"])
            eff.append({"region": key, "region_name": cfg["regions"][key]["name"], "sweat_fatigue": label,
                        **{f"rank{j + 1}": f"{r['name']} {r['g_total'] / 1e4:,.1f}" for j, r in enumerate(ok[:5])}})
    write_csv("effort_effect.csv", eff)
    # 疲労の重みを振ったときの順位(汗は数えたまま)
    fat = []
    for k in grid["fatigue_per_met_hour"]:
        for key in cfg["regions"]:
            c = {**central(cfg), "fatigue_per_met_hour": k}
            ok = sorted(((ev.generalized(r["_annual"], **c)["total"], r["name"]) for r in all_rows
                         if r["region"] == key and r["feasible"] and not r["limited"] and r["group"] != "no_commute"))
            fat.append({"fatigue_per_met_hour": k, "region": key, **{f"rank{j + 1}": nm for j, (_, nm) in enumerate(ok[:3])}})
    write_csv("fatigue_sensitivity.csv", fat)
    # 電動キックボードの事故率を振ったときの順位(実測の幅が広いので、低い・中心・高いの 3 通り)
    esc = []
    for case in P["risk"].get("e_scooter_cases", []):
        P2 = copy.deepcopy(P)
        P2["risk"]["per_1e9_km"]["e_scooter"] = {"fatal": case["fatal"], "injury": case["injury"]}
        for i, key in enumerate(cfg["regions"]):
            rows2, _ = run_region(key, i, cfg, P2)
            ok = sorted([r for r in rows2 if r["feasible"] and not r["limited"] and r["group"] != "no_commute"], key=lambda r: r["g_total"])
            me = next((j for j, r in enumerate(ok) if r["mode"] == "e_scooter"), None)
            esc.append({"case": case["name"], "fatal_per_1e9_km": case["fatal"], "injury_per_1e9_km": case["injury"], "region": key, "region_name": cfg["regions"][key]["name"],
                        "e_scooter_rank": None if me is None else me + 1, "e_scooter_total": None if me is None else ok[me]["g_total"],
                        "e_scooter_fatal_risk_yen": None if me is None else ok[me]["g_死亡リスク"],
                        **{f"rank{j + 1}": f"{r['name']} {r['g_total'] / 1e4:,.1f}" for j, r in enumerate(ok[:3])}})
    write_csv("escooter_risk.csv", esc)
    write_csv("summary.csv", [{k: v for k, v in r.items() if k != "_annual"} for r in all_rows])
    (OUT / "summary.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "_annual"} for r in all_rows], ensure_ascii=False, indent=1,
                                                 default=float), encoding="utf-8")
    return all_rows, sens, eff, fat


# ------------------------------------------------------------------ 図とレポート

def fmt_man(yen: float) -> str:
    return f"{yen / 1e4:,.1f}"


def figures(cfg, rows):
    setup_japanese_font()
    regions = list(cfg["regions"])
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    for ax, key in zip(axes.ravel(), regions):
        rs = sorted([r for r in rows if r["region"] == key and r["feasible"]], key=lambda r: r["g_total"])
        names = [r["name"] + ("※" if r["limited"] else "") for r in rs]
        pos = np.zeros(len(rs)); neg = np.zeros(len(rs))
        for part, col in PART_COLORS.items():
            vals = np.array([r[f"g_{part}"] for r in rs]) / 1e4
            base = np.where(vals >= 0, pos, neg)
            ax.barh(names, vals, left=base, color=col, label=part)
            pos += np.clip(vals, 0, None); neg += np.clip(vals, None, 0)
        ax.plot([r["g_total"] / 1e4 for r in rs], names, "k|", ms=12, label="合計")
        ax.set_xscale("symlog", linthresh=100); ax.invert_yaxis(); ax.grid(alpha=0.3, axis="x")
        ax.set_title(f"{cfg['regions'][key]['name']}(片道 {cfg['regions'][key]['distance_km']:.0f} km)"); ax.set_xlabel("金額換算の合計 [万円/年](小さいほど良い)。対数目盛。※ は使える日が半分未満")
    axes[0, 0].legend(fontsize=9)
    save_figure(fig, OUT / "fig_generalized.png")

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    for ax, key in zip(axes.ravel(), regions):
        for r in rows:
            if r["region"] == key and r["feasible"]:
                col = {"ordinary": "#4c78a8", "other": "#e45756", "no_commute": "#54a24b"}[r["group"]]
                x, y = max(r["go_p95"], 0.5), max(r["cost_total"], 1000) / 1e4
                ax.scatter(x, y, color=col, s=40)
                ax.annotate(r["name"], (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("行きの所要時間(95% の日に間に合う値)[分]"); ax.set_ylabel("コスト [万円/年]"); ax.set_title(cfg["regions"][key]["name"])
    save_figure(fig, OUT / "fig_time_cost.png")


def step_report(cfg, P, rows, sens, eff, fat):
    figures(cfg, rows)
    c = central(cfg)
    L = ["# テーマ002 最強の通勤手段 — 結果", "",
         f"乱数シード {cfg['seed']}、{cfg['commuter']['sim_years']} 年分 × 年 {cfg['commuter']['work_days_per_year']} 日。値は 1 年あたりの平均。",
         f"金額換算の中心の係数: 時間 {c['time_yen_per_hour']:,} 円/時、命 {c['vsl_yen'] / 1e8:.2f} 億円、移動中に使える時間の割引 {c['usable_discount']:.0%}、CO2 {c['co2_yen_per_t']:,} 円/t、疲労 1 MET 超過あたり時間の {c['fatigue_per_met_hour']} 倍。", ""]
    name_of = {m["id"]: m["name"] for m in cfg["modes"]}
    for key, R in cfg["regions"].items():
        every = sorted([r for r in rows if r["region"] == key and r["feasible"]], key=lambda r: r["g_total"])
        rs = [r for r in every if not r["limited"]]
        lim = [r for r in every if r["limited"]]
        L += [f"## {R['name']}(片道 {R['distance_km']:.0f} km" + (f"、標高差 {R['elevation_drop_m']:.0f} m" if R["elevation_drop_m"] else "") + ")", "",
              "### 総合(金額換算の合計が小さい順)", "",
              md_table(["順位", "手段", "行き 平均 [分]", "行き 95% [分]", "帰り 平均 [分]", "使える日", "代わりの手段", "コスト [万円/年]", "換算合計 [万円/年]"],
                       [[i + 1, r["name"], f"{r['go_mean']:.0f}", f"{r['go_p95']:.0f}", f"{r['back_mean']:.0f}", f"{r['avail']:.0%}",
                         (name_of[r["fallback"]] + ("(帰り)" if r["one_way"] else "")) if r["fallback"] else "–",
                         fmt_man(r["cost_total"]), fmt_man(r["g_total"])] for i, r in enumerate(rs)]), ""]
        if lim:
            L += [f"使える日が {cfg['commuter']['min_avail']:.0%} 未満の手段(大半の日は代わりの手段で通うので、順位には入れない):", "",
                  md_table(["手段", "使える日", "使えた日の行き [分]", "代わりの手段", "コスト [万円/年]", "換算合計 [万円/年]"],
                           [[r["name"], f"{r['avail']:.0%}", f"{r['go_main_mean']:.0f}", name_of[r["fallback"]], fmt_man(r["cost_total"]), fmt_man(r["g_total"])]
                            for r in lim]), ""]
        rs = every
        L += ["### コストの内訳 [万円/年]", "",
              md_table(["手段", "固定費", "変動費", "罰金", "医療費", "洗濯", "合計"],
                       [[r["name"], fmt_man(r["cost_fixed"]), fmt_man(r["cost_variable"]), f"{r['cost_fine'] / 1e4:.2f}", f"{r['cost_medical'] / 1e4:.2f}",
                         f"{r['cost_sweat'] / 1e4:.2f}", fmt_man(r["cost_total"])] for r in rs]), "",
              "### 換算合計の内訳 [万円/年]", "",
              md_table(["手段"] + list(PART_COLORS) + ["合計"],
                       [[r["name"]] + [fmt_man(r[f"g_{k}"]) for k in PART_COLORS] + [fmt_man(r["g_total"])] for r in rs]), "",
              "### 汗と疲労", "",
              md_table(["手段", "疲労の量 [MET·時/年]", "汗 [L/年]", "汗だくで職場に着く日 [日/年]"],
                       [[r["name"], f"{r['effort_met_h']:,.0f}", f"{r['sweat_l']:.0f}", f"{r['sweaty_days']:.0f}"] for r in rs]), "",
              "### 付加価値と損失", "",
              md_table(["手段", "運動 [分/週]", "死亡リスクの低下(運動)", "死亡 [100 万分の 1/年]", "負傷 [回/年]", "移動中に使える時間 [時間/年]", "世話 [時間/年]", "CO2 [kg/年]"],
                       [[r["name"], f"{r['active_min_week']:.0f}", f"{r['health_reduction']:.1%}", f"{r['fatal'] * 1e6:,.0f}", f"{r['injury']:.3f}",
                         f"{r['hours_usable']:.0f}", f"{r['hours_care']:.0f}", f"{r['co2_kg']:,.0f}"] for r in rs]), ""]
        bad = [r for r in rows if r["region"] == key and not r["feasible"]]
        if bad:
            L += ["成立しない手段: " + "、".join(f"{r['name']}({r['reason']})" for r in bad), ""]
        notes = [f"- {r['name']}: {r['notes']}" for r in rs if r.get("notes")]
        if notes:
            L += ["補足:", ""] + notes + [""]
    L += ["## 観点ごとの 1 位", "",
          md_table(["地域", "行きが最短(95%)", "コスト最小", "総合", "総合(通勤しない系を除く)"],
                   [[R["name"]] + [min((r for r in rows if r["region"] == key and r["feasible"] and not r["limited"] and (grp or r["group"] != "no_commute")), key=lambda r: r[col])["name"]
                                   for col, grp in (("go_p95", False), ("cost_total", False), ("g_total", True), ("g_total", False))]
                    for key, R in cfg["regions"].items()]),
          "", "「行きが最短」「コスト最小」は通勤しない系(在宅勤務、職場の隣に引っ越す)を除いた中での 1 位。", "",
          "## 汗と疲労を数える場合と数えない場合の 1〜5 位(通勤しない系を除く。数字は換算合計 [万円/年])", "",
          md_table(["地域", "汗と疲労", "1 位", "2 位", "3 位", "4 位", "5 位"],
                   [[e["region_name"], e["sweat_fatigue"]] + [e[f"rank{j}"] for j in range(1, 6)] for e in eff]), "",
          "## 疲労の重みを変えたときの 1〜3 位(通勤しない系を除く)", "",
          "重みは「運転より 1 MET きつい運動 1 時間を、時間の何倍ぶん余計に数えるか」。0.2 は徒歩 1.3 倍・自転車 1.8 倍、0.6 は徒歩 1.9 倍・自転車 3.5 倍に当たる。", "",
          md_table(["疲労の重み"] + [R["name"] for R in cfg["regions"].values()],
                   [[f"{k:g}"] + [" > ".join((f["rank1"], f["rank2"], f["rank3"])) for f in fat if f["fatigue_per_met_hour"] == k]
                    for k in cfg["valuation"]["grid"]["fatigue_per_met_hour"]]), "",
          "## 係数を変えたときの 1〜3 位(通勤しない系を除く)", "",
          md_table(["時間 [円/時]", "命 [億円]"] + [R["name"] for R in cfg["regions"].values()],
                   [[f"{tv:,}", f"{vsl / 1e8:.1f}"] + [" > ".join((s["best_commute"], s["second_commute"], s["third_commute"])) for s in sens
                                                       if s["time_yen_per_hour"] == tv and s["vsl_yen"] == vsl]
                    for tv in cfg["valuation"]["grid"]["time_yen_per_hour"] for vsl in cfg["valuation"]["grid"]["vsl_yen"]]), "",
          "![金額換算の合計](fig_generalized.png)", "", "![時間とコスト](fig_time_cost.png)", ""]
    if (OUT / "cannon.csv").exists():
        with open(OUT / "cannon.csv", encoding="utf-8-sig") as f:
            cr = list(csv.DictReader(f))
        with open(OUT / "cannon_required.csv", encoding="utf-8-sig") as f:
            nr = list(csv.DictReader(f))
        with open(OUT / "zipline.csv", encoding="utf-8-sig") as f:
            zr = list(csv.DictReader(f))
        with open(OUT / "paraglider.csv", encoding="utf-8-sig") as f:
            gr = list(csv.DictReader(f))
        L += ["## 物理の小実験", "", f"### 人間大砲(体重 {P['human_cannon']['mass_kg']} kg、抗力面積 {P['human_cannon']['cda']} m²、砲身 {P['human_cannon']['barrel_m']} m)", "",
              md_table(["初速 [m/s]", "飛距離 [m]", "真空なら [m]", "最適な仰角 [°]", "滞空 [秒]", "最高点 [m]", "着地の速さ [m/s]", "砲身内の加速度 [G]"],
                       [[r["v0_ms"], r["range_m"], r["vacuum_range_m"], r["angle_deg"], r["flight_s"], r["apex_m"], r["v_land_ms"], r["accel_g"]] for r in cr]), "",
              md_table(["飛びたい距離 [m]", "必要な初速 [m/s]", "砲身内の加速度 [G]", f"{P['human_cannon']['accel_g']} G に抑える砲身の長さ [m]"],
                       [[r["distance_m"], r["v0_ms"] or "届かない", r["accel_g"] or "–", r["barrel_for_limit_m"] or "–"] for r in nr]), "",
              "![人間大砲](fig_cannon.png)", "", "### ジップライン: 止まらずに着ける最小の勾配", "",
              md_table(["区間 [m]", "たるみ", "最小の勾配", "最高速度 [km/h]", "所要 [秒]"],
                       [[r["span_m"], f"{float(r['sag_ratio']):.0%}", f"{float(r['min_slope']):.1%}" if r["min_slope"] else "止まる", r["v_max_kmh"] or "–", r["time_s"] or "–"] for r in zr]), "",
              "### パラグライダー: 標高差と届く距離", "",
              md_table(["標高差 [m]", "無風 [km]", "向かい風 3 m/s [km]"], [[r["drop_m"], r["reach_km"], r["reach_headwind3_km"]] for r in gr]), ""]
    esc_path = OUT / "escooter_risk.csv"
    if esc_path.is_file():
        with open(esc_path, encoding="utf-8-sig", newline="") as f:
            esc = list(csv.DictReader(f))
        L += ["## 電動キックボードの事故率を変えたときの順位(通勤しない系を除く)", "",
              "距離あたりの事故率は実測の幅が広いので、3 通りで計算した。数字は換算合計 [万円/年]。", "",
              md_table(["事故率の置き方", "死亡 / 負傷(10 億 km あたり)", "地域", "電動キックボードの順位", "1 位", "2 位", "3 位"],
                       [[e["case"], f"{float(e['fatal_per_1e9_km']):g} / {float(e['injury_per_1e9_km']):,.0f}", e["region_name"], e["e_scooter_rank"] or "—", e["rank1"], e["rank2"], e["rank3"]] for e in esc]), ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"  report.md を出力({len(L)} 行)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["physics", "year", "report"])
    args = ap.parse_args()
    cfg, P = load_config()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    if args.only in (None, "physics"):
        print("[physics]"); step_physics(cfg, P)
    if args.only in (None, "year", "report"):
        print("[year]"); rows, sens, eff, fat = step_year(cfg, P)
        print("[report]"); step_report(cfg, P, rows, sens, eff, fat)
    print(f"完了 {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
