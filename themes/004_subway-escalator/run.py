"""テーマ004「地下鉄のエスカレーターの、いちばん効率のよい運用」実行入口。

使い方:
    python run.py                    # 全ステップ
    python run.py --only basic       # 一部だけ (validate / basic / layouts / odds / sens / trains / waiting / record / report)
    python run.py --runs 3           # 繰り返しを減らして手早く

結果は outputs/ に CSV・図・report.md・位置の時系列(record_*.npz)として出力する。
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from station import scenarios as sc  # noqa: E402
from station.sim import Sim, summarize  # noqa: E402

OUT = HERE / "outputs"
MODE_COLORS = {"walk_right": "#e07b39", "stand_both": "#3b7dd8", "walk_both": "#c0392b", "stairs_only": "#5a8f4e"}
SHORT = {"walk_right": "①片側空け", "stand_both": "②両側立ち", "walk_both": "③両側歩き", "stairs_only": "④全部階段"}
LOADS = [(300, 1), (500, 1), (700, 1), (900, 1)]          # (1 編成から降りる人数, 同時に着く列車の数)
BIG = (700, 1)                                            # 基本の場面: ラッシュ時に 1 編成から 700 人が降りる(8 両の定員は 780 人)


def load_config() -> dict:
    return yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(name: str) -> list[dict]:
    with open(OUT / name, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def _job(args):
    key, cfg, seed = args
    return key, summarize(Sim(cfg, seed).run())


def run_all(cfg: dict, cases: list[tuple[dict, dict]], runs: int, pool: Pool) -> list[dict]:
    """cases = [(見出しの辞書, 設定)]。条件ごとに runs 回くり返し、平均と標準偏差を返す。"""
    jobs = [(i, c, cfg["seed"] + 1000 * k) for i, (_, c) in enumerate(cases) for k in range(runs)]
    res: dict[int, list[dict]] = {}
    for i, s in pool.imap_unordered(_job, jobs, chunksize=4):
        res.setdefault(i, []).append(s)
    rows = []
    for i, (head, _) in enumerate(cases):
        row = dict(head, runs=runs)
        for k in res[i][0]:
            v = np.array([float(s[k]) for s in res[i]])
            row[k] = round(float(np.nanmean(v)), 3)
            if k in ("clear_s", "mean_s", "p95_s", "platform_clear_s", "carried", "peak_flow1_pm", "falls_per_1000", "injured_per_1000", "q02_s", "q16_s", "q50_s", "q84_s", "q98_s"):
                row[k + "_sd"] = round(float(np.nanstd(v)), 3)
        rows.append(row)
    return rows


def head(mode: str, layout: str, alight: int, trains: int, **kw) -> dict:
    return dict({"mode": mode, "layout": layout, "alight": alight, "trains": trains, "people": alight * trains}, **kw)


# ------------------------------------------------------------------ 妥当性の確認

def capacity(cfg: dict, device: dict, mode: str, rise: float, seed: int = 1, n: int = 500, extra=None) -> float:
    """装置 1 つだけを置き、十分な人数を流し込んだときの最大の流量 [人/分]。上の階は詰まらないよう広くする。"""
    c = copy.deepcopy(cfg)
    c["escalator_mode"] = mode
    c["station"]["rise1_m"] = rise
    c["bank1"] = [device]
    c["bank2"] = [{"type": "escalator", "speed_mpm": 60, "lanes": 3, "mode": "stand_both"} for _ in range(3)]
    c["people"]["adjacent_step_prob"] = c["people"]["adjacent_step_prob"]
    c["trains"] = [{"side": 0, "t": 0.0, "alight": n // 2}, {"side": 1, "t": 0.0, "alight": n - n // 2}]
    c["station"]["bank1_x_m"] = 66.0
    if extra:
        extra(c)
    return summarize(Sim(c, seed).run())["mid_flow1_pm"]


def step_validate(cfg, runs, pool):
    def p(v):
        return lambda c: c["people"].__setitem__("adjacent_step_prob", v)

    esc = lambda mpm: {"type": "escalator", "speed_mpm": mpm, "lanes": 2}      # noqa: E731
    rows = []

    def add(name, value, ref, note):
        rows.append({"check": name, "model": f"{value:.1f}", "reference": ref, "note": note})
        print(f"  {name}: {value:.1f}  (参考 {ref})")

    add("エスカレーター 30 m/分・両側立ち・全段に 2 人(詰める)", capacity(cfg, esc(30), "stand_both", 6, extra=p(1.0)), 150, "公称の輸送能力 9,000 人/時 = 150 人/分")
    add("同・1 段おき", capacity(cfg, esc(30), "stand_both", 6, extra=p(0.0)), 75, "理論値(段の半分)")
    add("45 m/分(0.75 m/s)・高さ 24 m・両側立ち(ロンドンの乗り方: 半数がすぐ後ろの段に詰める)", capacity(cfg, esc(45), "stand_both", 24, extra=p(0.5)), 151, "ロンドン Holborn 駅の試行(実測)。これに合うよう、すぐ後ろの段に乗る確率 0.5 を決めた")
    def london(share):
        def f(c):
            c["people"]["adjacent_step_prob"] = 0.5
            c["people"]["effort"]["free_walk_share"] = share
        return f

    ref = "同じ試行の、片側空けのエスカレーター(実測)。歩く人は少なかったと報告されている。歩く人の割合はモデルでは決められないので、置き方で値が変わる"
    add("同・片側空け(歩く人の割合を東京と同じ 35% と置く)", capacity(cfg, esc(45), "walk_right", 24, extra=london(0.35)), 115, ref)
    add("同・片側空け(歩く人の割合を 10% と置く)", capacity(cfg, esc(45), "walk_right", 24, extra=london(0.10)), 115, ref)
    add("階段 2 列・上り", capacity(cfg, {"type": "stairs", "lanes": 2}, "walk_right", 6), 67, "Fruin の階段の最大流量(幅 1 m あたり毎分 約 56 人)× 1.2 m")
    c = copy.deepcopy(cfg)                    # 1 人だけ歩かせて、所要時間が距離 ÷ 速さに合うか
    c["trains"] = [{"side": 0, "t": 0.0, "alight": 1}]
    c["escalator_mode"] = "stand_both"
    c["bank1"] = [c["bank1"][0]]
    c["bank2"] = [c["bank2"][0]]
    c["people"]["walk_speed"] = {"mean": 1.3, "sd": 0.0001, "min": 1.0, "max": 1.6}
    r = Sim(c, 3).run()
    ride = (r["t_top1"][0] - r["t_board1"][0], r["t_top2"][0] - r["t_board2"][0])
    S = c["station"]
    expect = [(round(S[f"rise{b}_m"] / 0.5 / c["cell"]) + 2 * S["flat_steps"]) * c["cell"] / 0.5 for b in (1, 2)]
    add("1 人・エスカレーターに乗っている時間 B4→B3 [s]", ride[0], round(expect[0], 1), "段の数 × 0.4 m ÷ 0.5 m/s")
    add("1 人・エスカレーターに乗っている時間 B3→B2 [s]", ride[1], round(expect[1], 1), "同上")
    for mode in ("walk_right", "stand_both", "walk_both"):          # 東京の乗り方(1 段おき)での、エスカレーター 1 基の処理能力
        c = sc.make(cfg, mode, "base", *BIG)
        s = [summarize(Sim(c, cfg["seed"] + k).run()) for k in range(3)]
        m = lambda key: float(np.mean([x[key] for x in s]))      # noqa: E731
        rows.append({"check": f"基本の駅・700 人・{sc.MODES[mode]}: B4→B3 の流量(立つ / 歩く / 階段)[人/分]",
                     "model": f"{m('flow1_stand_pm'):.0f} / {m('flow1_walk_pm'):.0f} / {m('flow1_stairs_pm'):.0f}", "reference": "37.5 × 列の数 / — / —", "note": "立つ列は 1 段おきなら 1 列 37.5 人/分"})
        print("  ", rows[-1]["check"], rows[-1]["model"])
    write_csv("validate.csv", rows)


# ------------------------------------------------------------------ 計算の各ステップ

def step_basic(cfg, runs, pool):
    """基本検討 ①〜④ を、降りる人数を変えて比べる。"""
    cases = []
    for alight, trains in LOADS:
        for mode in sc.MODES:
            cases.append((head(mode, "base", alight, trains, case=mode), sc.make(cfg, mode, "base", alight, trains)))
        cases.append((head("walk_right", "stairs_only", alight, trains, case="stairs_only"), sc.make(cfg, "walk_right", "stairs_only", alight, trains)))
    write_csv("basic.csv", run_all(cfg, cases, runs, pool))


def step_layouts(cfg, runs, pool):
    """設備の構成の案 × 乗り方。"""
    cases = []
    for alight, trains in ((300, 1), BIG):
        for layout in sc.LAYOUTS:
            for mode in sc.MODES:
                if layout == "stairs_only" and mode != "walk_right":
                    continue
                cases.append((head(mode, layout, alight, trains, label=sc.LAYOUTS[layout][0]), sc.make(cfg, mode, layout, alight, trains)))
        for key, (label, mode, fn) in sc.TWEAKS.items():
            cases.append((head(mode, key, alight, trains, label=label), sc.make(cfg, mode, "base", alight, trains, extra=fn)))
    write_csv("layouts.csv", run_all(cfg, cases, runs, pool))


def step_odds(cfg, runs, pool):
    """斬新な代替案(エスカレーターを別の装置に置き換える)。"""
    cases = [(head("stand_both", k, *BIG, label=v[0]), sc.make(cfg, "stand_both", k, *BIG)) for k, v in sc.ODDS.items()]
    rows = run_all(cfg, cases, runs, pool)
    S = cfg["station"]
    for r, k, (_, c) in zip(rows, sc.ODDS, cases):
        if k in ("paternoster", "big_lift"):
            spec = {"paternoster": sc.paternoster, "big_lift": sc.big_lift}[k](S["rise2_m"])
            r["nominal_per_min"] = round(spec["batch"] / spec["period_s"] * 60, 1)
        elif k == "catapult_cable":
            spec, cab = c["bank1"][0], c["bank1"][1]
            r["nominal_per_min"] = f"{spec['batch'] / spec['period_s'] * 60:.0f}(カタパルト)/ {cab['speed_mpm'] / cfg['cell'] / 2 * 2:.0f}(リフト)"
            r["hang1_s"] = round(Sim(c, 0)._ramp_cells(cab, S["rise1_m"]) * cfg["cell"] / (cab["speed_mpm"] / 60), 1)
            r["hang2_s"] = round(Sim(c, 0)._ramp_cells(c["bank2"][1], S["rise2_m"]) * cfg["cell"] / (c["bank2"][1]["speed_mpm"] / 60), 1)
            for i in (0, 1):
                r[f"launch{i + 1}_kmh"] = round(spec["launch_ms"][i] * 3.6, 1)
                r[f"land{i + 1}_kmh"] = round(spec["land_ms"][i] * 3.6, 1)
                r[f"flight{i + 1}_s"] = round(spec["flight_s"][i], 2)
                r[f"dx{i + 1}_m"] = round(spec["dx_m"][i], 1)
                r[f"land{i + 1}_ms"] = round(spec["land_ms"][i], 3)
                r[f"stroke_g{i + 1}"] = round(spec["launch_ms"][i] ** 2 / (2 * 2.0) / sc.G, 1)      # 2 m の行程で加速
    write_csv("odds.csv", rows)


def step_sens(cfg, runs, pool):
    """仮定への感度: 歩くのをいとわない人の割合、段の詰め方、前に空ける間隔。"""
    cases = []
    for share in (0.02, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9):
        for alight, trains in ((300, 1), BIG):
            for mode in ("walk_right", "stand_both"):
                cases.append((head(mode, "base", alight, trains, param="free_walk_share", value=share),
                              sc.make(cfg, mode, "base", alight, trains, extra=lambda c, m=share: c["people"]["effort"].__setitem__("free_walk_share", m))))
    for name, values in (("adjacent_step_prob", (0.0, 0.25, 0.5, 0.75, 1.0)), ("mover_gap_cells", (2, 3)), ("queue_lane_m", (1.2, 3.2, 6.0)), ("walk_lane_min_speed", (0.0, 0.6, 0.7)),
                         ("decide_radius_m", (4.0, 8.0, 16.0)), ("rethink_s", (5.0, 10.0, 1e9))):
        for v in values:
            for mode in sc.MODES:
                cases.append((head(mode, "base", *BIG, param=name, value=v), sc.make(cfg, mode, "base", *BIG, extra=lambda c, n=name, x=v: c["people"].__setitem__(n, x))))
    for r1, r2 in ((3.0, 6.0), (6.0, 12.0), (9.0, 18.0), (12.0, 24.0)):
        def fn(c, a=r1, b=r2):
            c["station"]["rise1_m"], c["station"]["rise2_m"] = a, b
        for mode in sc.MODES:
            cases.append((head(mode, "base", *BIG, param="rise_total_m", value=r1 + r2), sc.make(cfg, mode, "base", *BIG, extra=fn)))
        cases.append((head("walk_right", "stairs_only", *BIG, param="rise_total_m", value=r1 + r2), sc.make(cfg, "walk_right", "stairs_only", *BIG, extra=fn)))
    write_csv("sens.csv", run_all(cfg, cases, runs, pool))


def step_trains(cfg, runs, pool):
    """2 本の列車の到着をずらす(ダイヤの工夫)。"""
    cases = [(head(mode, "base", 350, 2, offset_s=off), sc.make(cfg, mode, "base", 350, 2, offset_s=off)) for off in (0, 30, 60, 90, 120, 180) for mode in sc.MODES]
    write_csv("trains.csv", run_all(cfg, cases, runs, pool))


def step_waiting(cfg, runs, pool):
    """⑥の落とし穴: ホームの床が動くと、電車を待っている人が運ばれてしまう。"""
    cases = []
    for per_door in (0, 6, 10, 12, 14, 16, 18):          # 向かいの 1 番線で次の電車を待つ人(ドア 1 つあたり)。列車は 2 番線に着く
        for layout in ("base", "through"):
            def fn(c, n=per_door):
                c["trains"][0]["side"] = 1
                if n:
                    c["waiting"] = {"per_door": n, "sides": [0]}
            cases.append((head("walk_right", layout, *BIG, per_door=per_door, line_m=round(math.ceil(per_door / 2) * cfg["cell"], 1)),
                          sc.make(cfg, "walk_right", layout, *BIG, extra=fn)))
    write_csv("waiting.csv", run_all(cfg, cases, runs, pool))


RECORDS = {"1_walk_right": ("walk_right", "base"), "2_stand_both": ("stand_both", "base"), "3_walk_both": ("walk_both", "base"), "4_stairs_only": ("walk_right", "stairs_only"),
           "5_less_down": ("walk_right", "less_down"), "6_through": ("walk_right", "through"), "catapult_cable": ("stand_both", "catapult_cable"), "paternoster": ("stand_both", "paternoster"),
           "big_lift": ("stand_both", "big_lift")}


def _record(args):
    name, cfg, seed = args
    r = Sim(cfg, seed, record=True).run()
    meta = {"devices": [{k: (v if not isinstance(v, np.ndarray) else None) for k, v in d.items() if k not in ("boarded",)} for d in r["devices"]],
            "geometry": r["geometry"], "summary": summarize(r), "cell": cfg["cell"], "snapshot": cfg["time"]["snapshot"],
            "n_pass": int(len(r["t_done"])), "station": cfg["station"], "floor_belt": cfg.get("floor_belt")}
    np.savez_compressed(OUT / f"record_{name}.npz", snaps=r["snaps"], kind1=r["kind1"], kind2=r["kind2"], fallmask=r["fallmask"], injured=r["injured"], t_done=r["t_done"], series=r["series"],
                        wall0=r["walls"][0], wall1=r["walls"][1], wall2=r["walls"][2], meta=json.dumps(meta, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return name


def step_record(cfg, runs, pool):
    """動画・図のために、代表の 1 回ずつの位置の時系列を保存する。"""
    OUT.mkdir(exist_ok=True)
    jobs = []
    for name, (mode, layout) in RECORDS.items():
        extra = sc.with_waiting(16) if layout == "through" else None
        jobs.append((name, sc.make(cfg, mode, layout, *BIG, extra=extra), cfg["seed"]))
    for name in pool.imap_unordered(_record, jobs):
        print("  記録:", name)


STEPS = {"validate": step_validate, "basic": step_basic, "layouts": step_layouts, "odds": step_odds, "sens": step_sens, "trains": step_trains,
         "waiting": step_waiting, "record": step_record}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=[*STEPS, "report"])
    ap.add_argument("--runs", type=int)
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    cfg = load_config()
    runs = args.runs or cfg["runs"]
    with Pool(args.workers) as pool:
        for name, fn in STEPS.items():
            if args.only and name not in args.only:
                continue
            t = time.time()
            print(f"[{name}]")
            fn(cfg, runs, pool)
            print(f"  {time.time() - t:.0f} 秒")
    if not args.only or "report" in args.only:
        import report
        report.make(cfg, OUT)


if __name__ == "__main__":
    main()
