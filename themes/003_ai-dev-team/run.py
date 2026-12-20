"""テーマ003「AI エージェントで開発は速くなるのか」実行入口。

使い方:
    python run.py                    # 全ステップ
    python run.py --only grid        # 一部だけ (validate / calibrate / grid / sweep / sensitivity / solo / report)
    python run.py --seeds 4          # 繰り返し回数を減らして速く回す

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
from devsim import business as Bz  # noqa: E402
from devsim import model as M  # noqa: E402

OUT = HERE / "outputs"
CONFIG_COLORS = {"all_docs": "#a1d99b", "all_final": "#41ab5d", "all_full": "#006d2c", "solo_full": "#7a0177", "human": "#7f7f7f", "partial": "#f2b66d", "all": "#9ecae1", "all_select": "#6baed6", "all_hier": "#3182bd", "all_oracle": "#08519c",
                 "solo": "#f4a6a0", "solo_oracle": "#d62728", "solo_manager": "#c994c7", "solo_manager_full": "#49006a"}
KIND_NAMES = {"req": "要件定義(顧客と)", "spec": "設計", "impl": "実装", "steer": "AI への指示", "rescue": "AI の立て直し", "check": "AI の成果の確認",
              "review": "相互レビュー", "verify": "検証", "fix": "手直し", "setup": "検証の仕組みづくり", "deliver": "納品", "coordination": "調整(会議・連絡)", "idle": "手待ち"}
SHARE_KINDS = M.HUMAN_KINDS + ("coordination", "idle")
SOLO_COLORS = {"human_small": "#7f7f7f", "claude_steady": "#3182bd", "claude_fast": "#f2b66d", "claude_full_steady": "#74c476", "claude_fast_big": "#d62728"}
DEV_ONLY = {"lifecycle": {"enabled": False}}
SOLO0 = {"humans": 1, "ai_users": 0, "agents_per_user": 0}


def load_config() -> dict:
    return yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def team_of(cfg: dict, team_key: str, size_key: str) -> dict:
    T = cfg["teams"][team_key]
    n = T.get("humans", cfg["sizes"][size_key]["humans"])
    n_ai = 0 if T["frac_ai"] <= 0 else max(1, round(n * T["frac_ai"]))
    return {"humans": n, "ai_users": n_ai, "agents_per_user": T["agents"]}


def style_over(cfg: dict, style: str, extra: dict | None = None) -> dict:
    """進め方(styles)の上書きに、追加の上書きを重ねる。"""
    over = {"ai": dict(cfg["styles"][style]["ai"])}
    for k, v in (extra or {}).items():
        over[k] = {**over.get(k, {}), **v}
    return over


def simulate(cfg: dict, genre: str, pm: float, existing: bool, team: dict, seed: int, overrides: dict | None = None) -> dict:
    sim = M.Simulation(cfg, genre, pm, existing, team, seed, overrides)
    r = sim.run(max_hours=M.HOURS_PER_MONTH * 12 * cfg["max_years"])
    c, a = cfg["cost"], sim.A
    r["cost_human"] = r["human_pm"] * c["human_yen_month"]
    r["cost_ai"] = team["ai_users"] * r["months"] * a["seat_yen_month"] + r["agent_hours"] * a["agent_hour_yen"]
    r["cost"] = r["cost_human"] + r["cost_ai"]
    r["escaped_per_100"] = 100.0 * r["n_escaped"] / r["tasks"]
    done = r["n_agent_tasks"] + r["n_human_tasks"]
    r["ai_share"] = r["n_agent_tasks"] / done if done else 0.0
    r.update(Bz.lifecycle_cost(cfg, r, pm, r["ai_share"], a["rigor"]))
    return r


def average(cfg: dict, genre: str, pm: float, existing: bool, team: dict, n_seeds: int, overrides: dict | None = None) -> dict:
    """乱数だけ変えて繰り返し、平均と広がりを返す。"""
    runs = [simulate(cfg, genre, pm, existing, team, cfg["seed"] + i, overrides) for i in range(n_seeds)]
    keys = [k for k, v in runs[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    out = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    out["months_sd"] = float(np.std([r["months"] for r in runs]))
    out["finished"] = float(np.mean([r["finished"] for r in runs]))
    return out


# ------------------------------------------------------------------ 1. モデルの検証

def step_validate(cfg: dict, n_seeds: int) -> dict:
    """解析的に答えがわかる条件・極端な条件で、モデルが正しく動くか確かめる。"""
    res = {}
    ideal = {"process": {"skill_sigma": 0.0, "defects_per_h": 0.0, "conflict_rate": 0.0, "coordination": {"enabled": False}},
             "genre": {"wait_prob": 0.0, "redo_prob": 0.0}, "lifecycle": {"enabled": False}}
    r = simulate(cfg, "ec", 10.0, False, SOLO0, cfg["seed"], ideal)
    res["ideal_months"], res["ideal_expected"] = r["months"], 10.0
    r = simulate(cfg, "game", 30.0, True, team_of(cfg, "all", "medium"), cfg["seed"], style_over(cfg, "oracle"))
    res["hours_sum"] = sum(v for k, v in r.items() if k.startswith("h_"))
    res["hours_expected"] = r["hours"] * r["humans"]
    res["defects"] = r["n_defects"]
    res["defects_accounted"] = sum(r[f"n_found_{k}"] for k in ("check", "areview", "review", "verify", "accept")) + r["n_escaped"]
    rows = []
    years = cfg["business"]["maintenance"]["years"]
    for key, S in cfg["sizes"].items():   # 人だけのチームを COCOMO II・JUAS の経験式と比べる
        a = average(cfg, "enterprise", S["pm"], False, team_of(cfg, "human", key), n_seeds)
        pm = a["human_pm"]
        rows.append({"size": S["name"], "nominal_pm": S["pm"], "humans": S["humans"], "sim_pm": pm, "sim_months": a["months"], "req_months": a["req_months"],
                     "accept_months": a["accept_months"], "cocomo_months": 3.67 * pm ** 0.318, "juas_months": 3.23 * pm ** (1 / 3), "overhead": a["overhead"],
                     "pm_per_nominal": pm / S["pm"], "maint_per_year": a["maint_pm"] / years / pm, "corrective_share": a["corrective_pm"] / a["maint_pm"]})
    res["scale"] = rows
    write_csv("validate_scale.csv", rows)
    rows = []
    for n in (1, 2, 3, 5, 8, 12, 20, 40):   # ブルックスの法則
        a = average(cfg, "ec", 30.0, False, {"humans": n, "ai_users": 0, "agents_per_user": 0}, n_seeds, DEV_ONLY)
        rows.append({"humans": n, "months": a["months"], "human_pm": a["human_pm"], "overhead": a["overhead"], "idle_share": a["h_idle"] / (a["hours"] * n)})
    res["brooks"] = rows
    write_csv("validate_brooks.csv", rows)
    rows = []
    for sp in (1, 2, 4, 8, 16, 64, 1000):   # アムダールの法則
        a = average(cfg, "ec", 30.0, False, {"humans": 1, "ai_users": 1, "agents_per_user": 4}, n_seeds, {"ai": {"agent_speed": float(sp)}, **DEV_ONLY})
        rows.append({"agent_speed": sp, "months": a["months"]})
    res["amdahl"] = rows
    write_csv("validate_amdahl.csv", rows)
    return res


# ------------------------------------------------------------------ 2. 実測との突き合わせ

def step_calibrate(cfg: dict, n_seeds: int) -> list[dict]:
    """開発者 1 人が AI を 1 体使ったときの速さ。実測の研究は開発の作業だけを測っているので、前後の工程は外して比べる。"""
    rows = []
    solo_ai = {"humans": 1, "ai_users": 1, "agents_per_user": 1}
    for genre in cfg["genres"]:
        for existing in (False, True):
            a = average(cfg, genre, 3.0, existing, SOLO0, n_seeds, DEV_ONLY)
            row = {"genre": cfg["genres"][genre]["name"], "existing": existing, "months_human": a["months"], "escaped_human": a["escaped_per_100"]}
            for style in ("naive", "select"):
                b = average(cfg, genre, 3.0, existing, solo_ai, n_seeds, style_over(cfg, style, DEV_ONLY))
                row.update({f"months_{style}": b["months"], f"change_{style}": 100 * (b["months"] / a["months"] - 1), f"escaped_{style}": b["escaped_per_100"],
                            f"kept_{style}": b["n_kept_by_human"] / max(b["n_kept_by_human"] + b["n_agent_tasks"], 1)})
            rows.append(row)
    write_csv("calibrate.csv", rows)
    return rows


# ------------------------------------------------------------------ 3. 本番: 体制 × 規模 × ジャンル × 新規/既存

def step_grid(cfg: dict, n_seeds: int) -> list[dict]:
    rows = []
    for genre, G in cfg["genres"].items():
        for existing in (False, True):
            for size_key, S in cfg["sizes"].items():
                base = None
                for ck, C in cfg["configs"].items():
                    team = team_of(cfg, C["team"], size_key)
                    a = average(cfg, genre, S["pm"], existing, team, n_seeds, style_over(cfg, C["style"]))
                    if ck == "human":
                        base = a
                    row = {"genre": genre, "genre_name": G["name"], "existing": existing, "size": size_key, "size_name": S["name"], "nominal_pm": S["pm"],
                           "config": ck, "config_name": C["name"], "humans": team["humans"], "agents": team["ai_users"] * team["agents_per_user"]}
                    row.update(a)
                    row["speedup"] = base["months"] / a["months"]
                    row["dev_speedup"] = (base["dev_months"] - base["req_months"]) / max(a["dev_months"] - a["req_months"], 1e-9)
                    row["cost_ratio"] = a["cost"] / base["cost"]
                    row["life_cost_ratio"] = a["life_cost"] / base["life_cost"]
                    row["escaped_ratio"] = a["escaped_per_100"] / max(base["escaped_per_100"], 1e-9)
                    row["maint_ratio"] = a["maint_pm"] / base["maint_pm"]
                    rows.append(row)
    write_csv("grid.csv", rows)
    return rows


def step_inhouse(cfg: dict, n_seeds: int) -> list[dict]:
    """自社開発(顧客がいない): 顧客の都合で決まる最短の期間と回答待ちを無くして、同じ条件を計算する。"""
    I = cfg["inhouse"]
    rows = []
    for genre, G in cfg["genres"].items():
        for existing in (False, True):
            for size_key, S in cfg["sizes"].items():
                base = None
                for ck in I["configs"]:
                    C = cfg["configs"][ck]
                    team = team_of(cfg, C["team"], size_key)
                    a = average(cfg, genre, S["pm"], existing, team, n_seeds, style_over(cfg, C["style"], {"lifecycle": I["lifecycle"], "genre": I["genre"]}))
                    if ck == "human":
                        base = a
                    rows.append({"genre": genre, "genre_name": G["name"], "existing": existing, "size": size_key, "size_name": S["name"], "nominal_pm": S["pm"],
                                 "config": ck, "config_name": C["name"], "humans": team["humans"], "months": a["months"], "req_months": a["req_months"],
                                 "accept_months": a["accept_months"], "human_pm": a["human_pm"], "cost": a["cost"], "escaped_per_100": a["escaped_per_100"],
                                 "finished": a["finished"], "speedup": base["months"] / a["months"], "cost_ratio": a["cost"] / base["cost"],
                                 "escaped_ratio": a["escaped_per_100"] / max(base["escaped_per_100"], 1e-9)})
    write_csv("inhouse.csv", rows)
    return rows


# ------------------------------------------------------------------ 4. 条件を 1 つずつ動かす

def step_sweep(cfg: dict, n_seeds: int) -> dict:
    out = {}
    # (a) 1 人が使うエージェントの数(進め方ごと)
    rows = []
    for style in cfg["styles"]:
        for existing in (False, True):
            for n in (0, 1, 2, 3, 4, 6, 8, 10):
                team = {"humans": 1, "ai_users": 1 if n else 0, "agents_per_user": n}
                a = average(cfg, "ec", 30.0, existing, team, n_seeds, style_over(cfg, style, DEV_ONLY))
                rows.append({"style": style, "existing": existing, "agents": n, "months": a["months"], "escaped_per_100": a["escaped_per_100"],
                             "effective_agents": a["agent_hours"] / a["hours"] if n else 0.0, "kept_share": a["n_kept_by_human"] / max(a["n_kept_by_human"] + a["n_agent_tasks"], 1),
                             **{f"share_{k}": a[f"h_{k}"] / a["hours"] for k in SHARE_KINDS}})
    out["agents"] = rows
    write_csv("sweep_agents.csv", rows)
    # (b) チームのうち何人が使うか
    rows = []
    n = 6
    for existing in (False, True):
        for k in range(0, n + 1):
            a = average(cfg, "ec", 30.0, existing, {"humans": n, "ai_users": k, "agents_per_user": 2}, n_seeds, DEV_ONLY)
            rows.append({"existing": existing, "humans": n, "ai_users": k, "months": a["months"], "human_pm": a["human_pm"], "escaped_per_100": a["escaped_per_100"],
                         "review_wait_h": a["review_wait_h"], "review_share": a["h_review"] / (a["hours"] * n)})
    out["adoption"] = rows
    write_csv("sweep_adoption.csv", rows)
    # (c) 人数を減らしてエージェントで補えるか
    rows = []
    for size_key, humans_list in (("medium", (1, 2, 3, 5, 8)), ("large", (3, 5, 10, 20, 40))):
        S = cfg["sizes"][size_key]
        for existing in (False, True):
            for nh in humans_list:
                for label, team, style in (("人だけ", {"humans": nh, "ai_users": 0, "agents_per_user": 0}, "naive"),
                                           ("全員 Claude(全部任せて全部確認)", {"humans": nh, "ai_users": nh, "agents_per_user": 2}, "naive"),
                                           ("全員 Claude(検証の仕組みを先に作る)", {"humans": nh, "ai_users": nh, "agents_per_user": 4}, "oracle")):
                    a = average(cfg, "ec", S["pm"], existing, team, max(4, n_seeds // 2), style_over(cfg, style))
                    rows.append({"size": size_key, "existing": existing, "humans": nh, "team": label, "months": a["months"], "human_pm": a["human_pm"], "cost": a["cost"],
                                 "escaped_per_100": a["escaped_per_100"], "finished": a["finished"]})
    out["headcount"] = rows
    write_csv("sweep_headcount.csv", rows)
    # (d) 確認の丁寧さ
    rows = []
    for rigor in (0.0, 0.25, 0.5, 1.0, 1.5):
        for label, team in (("1 人 + 10 体", {"humans": 1, "ai_users": 1, "agents_per_user": 10}), ("4 人 全員 Claude", {"humans": 4, "ai_users": 4, "agents_per_user": 2})):
            a = average(cfg, "ec", 30.0, False, team, n_seeds, {"ai": {"rigor": rigor}})
            rows.append({"team": label, "rigor": rigor, "months": a["months"], "escaped_per_100": a["escaped_per_100"], "human_pm": a["human_pm"],
                         "maint_pm": a["maint_pm"], "corrective_pm": a["corrective_pm"], "life_pm": a["life_pm"]})
    out["rigor"] = rows
    write_csv("sweep_rigor.csv", rows)
    # (e) AI の能力(ひとりでやり遂げられる作業の長さ)
    rows = []
    for h50 in (2, 8, 40, 160, 640):
        for ck in ("all", "all_oracle", "solo", "solo_oracle"):
            C = cfg["configs"][ck]
            for existing in (False, True):
                a = average(cfg, "enterprise", 30.0, existing, team_of(cfg, C["team"], "medium"), n_seeds, style_over(cfg, C["style"], {"ai": {"horizon_h": float(h50)}}))
                rows.append({"config": ck, "config_name": C["name"], "existing": existing, "horizon_h": h50, "months": a["months"], "dev_months": a["dev_months"], "escaped_per_100": a["escaped_per_100"]})
    out["horizon"] = rows
    write_csv("sweep_horizon.csv", rows)
    # (f) 人が触る割合: 仕様と正解が外から与えられている仕事(コンパイラ、移植、互換実装)。実在の事例との突き合わせ
    rows = []
    g = {"req_ratio": 0.0, "spec_ratio": 0.8, "test_ratio": 1.0, "wait_prob": 0.0, "redo_prob": 0.0, "novelty": 1.0, "oracle_cap": 0.98, "auto_share": 0.98}
    for touch_label, ai in (("標準の進め方(検証の仕組みを先に作る)", dict(cfg["styles"]["oracle"]["ai"])),
                            ("人はほとんど触らない", {"select": True, "split": True, "spec_delegate": 0.98, "delegate_redo": 0.0, "agent_review": True, "oracle": True,
                                             "oracle_setup_frac": 0.01, "rigor": 0.02, "steer_ratio": 0.01, "oracle_retry": 1.0, "max_retries": 20})):
        for speed in (4.0, 13.0):
            for n in (1, 4, 16, 64):
                a = average(cfg, "traffic", 167.0, False, {"humans": 1, "ai_users": 1, "agents_per_user": n}, 3, {"ai": {**ai, "agent_speed": speed}, "genre": g, **DEV_ONLY})
                touch = sum(a[f"h_{k}"] for k in M.HUMAN_KINDS) / (167.0 * M.HOURS_PER_MONTH)
                rows.append({"mode": touch_label, "agent_speed": speed, "agents": n, "months": a["months"], "effective_agents": a["agent_hours"] / a["hours"],
                             "human_touch": touch, "cost_ai": a["cost_ai"], "escaped_per_100": a["escaped_per_100"]})
    out["anchor"] = rows
    write_csv("sweep_anchor.csv", rows)
    return out


# ------------------------------------------------------------------ 5. 仮定の感度

SENSITIVITY = [  # (名前, 上書きの場所, キー, 低い値, 高い値)
    ("エージェントの速さ", "ai", "agent_speed", 4.0, 200.0),
    ("やり遂げられる作業の長さ", "ai", "horizon_h", 2.0, 40.0),
    ("エージェントの欠陥の多さ", "ai", "defect_factor", 1.5, 3.0),
    ("成果の確認にかかる手間", "ai", "check_ratio", 0.10, 0.40),
    ("指示にかかる手間", "ai", "steer_ratio", 0.04, 0.16),
    ("失敗の立て直しの手間", "ai", "rescue_ratio", 0.25, 1.0),
    ("AI コードのレビューの手間", "ai", "review_factor", 1.0, 2.0),
    ("仕様・設計での AI の助け", "ai", "spec_speedup", 1.0, 1.6),
    ("欠陥の混入率", "process", "defects_per_h", 0.08, 0.30),
    ("レビューの時間", "process", "review_ratio", 0.08, 0.30),
    ("衝突の起こりやすさ", "process", "conflict_rate", 0.01, 0.09),
    ("既存コードでの AI の扱いにくさ", "existing", "ai_handling_factor", 1.2, 2.2),
    ("仕様変更の多さ", "lifecycle", "change_rate_month", 0.0, 0.03),
]


def step_sensitivity(cfg0: dict, n_seeds: int) -> list[dict]:
    """主な結論(全員 Claude の速さ、1 人 + 大量エージェントの速さ)が、仮定を動かしてどれだけ変わるか。"""
    rows = []
    cases = [("数十人月・新規・EC", "ec", "medium", False), ("数十人月・既存・業務基幹", "enterprise", "medium", True)]
    for cname, genre, size_key, existing in cases:
        S = cfg0["sizes"][size_key]
        for name, where, key, lo, hi in [("(基準)", None, None, None, None)] + SENSITIVITY:
            for side, val in (("基準", None),) if where is None else (("低", lo), ("高", hi)):
                cfg = copy.deepcopy(cfg0)
                extra = None
                if where == "existing":
                    cfg["existing"][key] = val
                elif where is not None:
                    extra = {where: {key: val}}
                res = {}
                for ck in ("human", "all", "all_oracle", "solo"):
                    C = cfg["configs"][ck]
                    res[ck] = average(cfg, genre, S["pm"], existing, team_of(cfg, C["team"], size_key), n_seeds, style_over(cfg, C["style"], extra))
                h = res["human"]
                rows.append({"case": cname, "param": name, "side": side, "value": val, "speedup_all": h["months"] / res["all"]["months"],
                             "speedup_all_oracle": h["months"] / res["all_oracle"]["months"], "speedup_solo": h["months"] / res["solo"]["months"],
                             "escaped_ratio_all": res["all"]["escaped_per_100"] / max(h["escaped_per_100"], 1e-9)})
    write_csv("sensitivity.csv", rows)
    return rows


# ------------------------------------------------------------------ 6. 1 人で請け負う開発者の 3 年間

def step_solo(cfg: dict, n_seeds: int) -> dict:
    n = cfg["solo_seeds"] if n_seeds >= cfg["n_seeds"] else max(8, n_seeds * 3)
    out = {"n": n, "archetypes": {}}
    rows = []
    for key, A in cfg["business"]["solo"]["archetypes"].items():
        est = Bz.solo_estimates(cfg, key)
        runs = [Bz.SoloBusiness(cfg, key, cfg["seed"] + 5000 + i, est).run() for i in range(n)]
        profit = np.array([r["profit"] for r in runs])
        cum = profit.cumsum(axis=1)
        hours = {k: float(np.mean([r["hours"][k] for r in runs])) for k in runs[0]["hours"]}
        tot_h = sum(hours.values())
        totals = [r["total"] for r in runs]
        # 納品後の不具合対応に使った時間を、請負の単価(名目 1 人月の金額 ÷ 160 時間)でお金に直したもの。手取りから引いた額も出す
        rate_h = {**cfg["business"]["solo"], **A.get("solo_over", {})}["price_per_pm"] / M.HOURS_PER_MONTH
        inc_cost = [r["hours"]["incident"] * rate_h for r in runs]
        net = [t - c for t, c in zip(totals, inc_cost)]

        def med(k):
            return float(np.median([r[k] for r in runs]))

        def mean(k):
            return float(np.mean([r[k] for r in runs]))

        typical = min(runs, key=lambda r: abs(r["total"] - med("total")))     # 3 年の合計が中央値にいちばん近い 1 回を、経過の例にする
        roll = np.apply_along_axis(lambda x: np.convolve(x, np.ones(3) / 3, "same"), 1, profit)
        a = {"name": A["name"], "total_med": med("total"), "total_p25": float(np.percentile(totals, 25)), "total_p75": float(np.percentile(totals, 75)),
             "cash_med": med("cash_total"), "ai_cost_med": med("ai_cost_total"), "peak3_med": med("peak3"), "peak3_month_med": med("peak3_month"), "first12_med": med("first12"), "last12_med": med("last12"),
             "incident_hours_med": float(np.median([r["hours"]["incident"] for r in runs])), "incident_cost_med": float(np.median(inc_cost)), "net_after_incident_med": float(np.median(net)),
             "delivered": mean("delivered"), "late": mean("late"), "cancelled": mean("cancelled"), "incidents": mean("incidents"), "unfinished": mean("unfinished"),
             "p_any_cancel": float(np.mean([r["cancelled"] > 0 for r in runs])), "p_last12_below_first12": float(np.mean([r["last12"] < r["first12"] for r in runs])),
             "hours_share": {k: v / tot_h for k, v in hours.items()}, "estimates": {f"{pm:g}人月・{'既存' if ex else '新規'}": v for (pm, ex), v in est.items()},
             "profit_med": np.median(profit, axis=0).tolist(), "cum_med": np.median(cum, axis=0).tolist(), "cum_p25": np.percentile(cum, 25, axis=0).tolist(),
             "cum_p75": np.percentile(cum, 75, axis=0).tolist(), "profit_roll3_med": np.median(roll, axis=0).tolist(),
             "example_log": typical["log"], "example_profit": typical["profit"], "example_total": typical["total"]}
        a["group"] = A.get("group", "experienced")
        if A.get("crowd"):  # 未経験から始める人: 1 件も取れずにやめた割合、最初の受注までの月数、やめた人・続けた人それぞれの手取り
            quit_ = [r for r in runs if r["quit_month"] is not None]
            stay = [r for r in runs if r["quit_month"] is None]
            wins = [r["first_win_month"] for r in runs if r["first_win_month"] is not None]
            a.update({"upfront_cost": float(A.get("upfront_cost", 0.0)), "p_quit": len(quit_) / n, "first_win_med": float(np.median(wins)) if wins else None,
                      "total_med_quit": float(np.median([r["total"] for r in quit_])) if quit_ else None, "total_med_stay": float(np.median([r["total"] for r in stay])) if stay else None,
                      "last12_med_stay": float(np.median([r["last12"] for r in stay])) if stay else None, "delivered_stay": float(np.mean([r["delivered"] for r in stay])) if stay else None,
                      "proposals": mean("n_proposals"), "reputation_end": mean("reputation_end"), "price_per_pm": rate_h * M.HOURS_PER_MONTH,
                      "cum_med_stay": np.median(np.array([r["profit"] for r in stay]).cumsum(axis=1), axis=0).tolist() if stay else None})
        if "big" in A:      # 大きな案件の行方
            tag = f"{A['big']['pm']:.0f} 人月の案件"
            fate = {"解約": 0, "検収": 0, "未完": 0, "受注せず": 0}
            dur, by_fate, paid, took = [], {"解約": [], "検収": []}, [], []      # 結末ごとの 3 年の手取り、検収できた回の入金額と完成までの月数
            for r in runs:
                ev = [(m, s) for m, s in r["log"] if tag in s]
                kinds = [s.split(":")[0] for _, s in ev]
                if "解約" in kinds:
                    fate["解約"] += 1
                    by_fate["解約"].append(r["total"])
                    dur.append(next(m for m, s in ev if s.startswith("解約")) - next(m for m, s in ev if s.startswith("開始")))
                elif "検収" in kinds:
                    fate["検収"] += 1
                    by_fate["検収"].append(r["total"])
                    done = next(s for _, s in ev if s.startswith("検収"))
                    paid.append(float(done.split("入金 ")[1].split(" 万円")[0]) * 1e4)
                    took.append(next(m for m, s in ev if s.startswith("検収")) - next(m for m, s in ev if s.startswith("開始")))
                elif "開始" in kinds:
                    fate["未完"] += 1
                else:
                    fate["受注せず"] += 1
            a["big_fate"] = {k: v / n for k, v in fate.items()}
            a["big_cancel_after_months"] = float(np.mean(dur)) if dur else None
            a["big_n"] = dict(fate)                              # 結末ごとの回数
            a["big_total_med"] = {k: (float(np.median(v)) if v else None) for k, v in by_fate.items()}     # 結末ごとの、3 年の手取りの中央値
            a["big_paid_range"] = [min(paid), max(paid)] if paid else None
            a["big_done_months_range"] = [min(took), max(took)] if took else None
        out["archetypes"][key] = a
        rows.append({"archetype": A["name"], **{k: v for k, v in a.items() if isinstance(v, (int, float))}})
    write_csv("solo.csv", rows)
    # 解約の仮定にどれだけ乗っているか: 顧客が解約しない場合の 3 年の手取り(経験者の型だけ。ほかの設定は同じ)
    free = copy.deepcopy(cfg)
    free["business"]["solo"]["cancel_prob_month"] = 0.0
    out["no_cancel"] = {}
    for key, A in cfg["business"]["solo"]["archetypes"].items():
        if A.get("group") == "novice" or "crowd" in A:
            continue
        est = Bz.solo_estimates(free, key)
        rs = [Bz.SoloBusiness(free, key, cfg["seed"] + 5000 + i, est).run() for i in range(n)]
        row = {"total_med": float(np.median([r["total"] for r in rs]))}
        if "big" in A:
            tag = f"{A['big']['pm']:.0f} 人月の案件"
            took = [next(m for m, s in r["log"] if tag in s and s.startswith("検収")) - next(m for m, s in r["log"] if tag in s and s.startswith("開始"))
                    for r in rs if any(tag in s and s.startswith("検収") for _, s in r["log"])]
            row.update({"big_done": len(took), "big_done_months_med": float(np.median(took)) if took else None})
        out["no_cancel"][key] = row
    # 30 人月を 1 人で抱えたら本当は何か月かかるか(ほかの案件なし)と、チームならどうか
    big = []
    So = cfg["business"]["solo"]
    fast = So["archetypes"]["claude_fast_big"]           # 爆速の進め方は、型の設定をそのまま使う
    for label, team, style, extra in ((f"1 人 + {fast['agents']} 体(爆速の進め方)", {"humans": 1, "ai_users": 1, "agents_per_user": fast["agents"]}, fast["style"], {"ai": fast.get("ai_over", {})}),
                                      ("1 人 + 3 体(堅実な進め方)", {"humans": 1, "ai_users": 1, "agents_per_user": 3}, "hierarchy", None),
                                      ("1 人・人だけ", SOLO0, "naive", None),
                                      ("4 人 全員 Claude(堅実な進め方)", {"humans": 4, "ai_users": 4, "agents_per_user": 3}, "hierarchy", None),
                                      ("4 人・人だけ", {"humans": 4, "ai_users": 0, "agents_per_user": 0}, "naive", None)):
        for existing in (False, True):
            a = average(cfg, So["genre"], 30.0, existing, team, max(4, n_seeds // 2), style_over(cfg, style, extra))
            big.append({"team": label, "existing": existing, "months": a["months"], "escaped_per_100": a["escaped_per_100"], "standard_months": Bz.standard_months(30.0),
                        "claimed_months": Bz.standard_months(30.0) / 2.0})
    out["big_alone"] = big
    write_csv("solo_big.csv", big)
    return out


# ------------------------------------------------------------------ 7. 図とレポート

def _gi(grid):
    return {(r["genre"], r["existing"], r["size"], r["config"]): r for r in grid}


def figures(cfg: dict, grid: list[dict], sweep: dict, sens: list[dict], solo: dict) -> None:
    setup_japanese_font()
    gi = _gi(grid)
    genres, sizes, configs = list(cfg["genres"]), list(cfg["sizes"]), list(cfg["configs"])
    # 図 1: 速さ(要件定義〜検収。人だけ = 1)
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), sharey=True)
    w = 0.8 / (len(configs) - 1)
    for i, existing in enumerate((False, True)):
        for j, sk in enumerate(sizes):
            ax = axes[i][j]
            x = np.arange(len(genres))
            for k, ck in enumerate(configs[1:]):
                ax.bar(x + (k - (len(configs) - 2) / 2) * w, [gi[(g, existing, sk, ck)]["speedup"] for g in genres], w * 0.95, color=CONFIG_COLORS[ck], label=cfg["configs"][ck]["name"])
            ax.axhline(1.0, color="k", lw=1)
            ax.set_xticks(x, [cfg["genres"][g]["name"].replace("シミュレーション", "シミュ") for g in genres], fontsize=9)
            ax.set_title(f"{'既存ソフトあり' if existing else '新規開発'}・{cfg['sizes'][sk]['name']}(人だけなら {cfg['sizes'][sk]['humans']} 人)", fontsize=11)
            ax.set_yscale("log")
            ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 4], ["0.1", "0.2", "0.5", "1", "2", "4"])
            if j == 0:
                ax.set_ylabel("速さ(人だけのチーム = 1)")
    axes[0][0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("体制ごとの速さ(要件定義から検収までの期間の逆数。1 より上が速い)")
    save_figure(fig, OUT / "fig_speedup.png")
    # 図 2: エージェントの数(進め方ごと)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = plt.get_cmap("viridis")(np.linspace(0, 0.85, len(cfg["styles"])))
    for (style, St), col in zip(cfg["styles"].items(), cols):
        for existing, ls in ((False, "-"), (True, "--")):
            rs = [r for r in sweep["agents"] if r["style"] == style and r["existing"] == existing]
            xs = [max(r["agents"], 0.5) for r in rs]
            axes[0].plot(xs, [r["months"] for r in rs], ls, color=col, marker="o", ms=4, label=f"{St['name']}・{'既存' if existing else '新規'}")
            axes[1].plot(xs[1:], [r["effective_agents"] for r in rs[1:]], ls, color=col, marker="o", ms=4)
            axes[2].plot(xs, [r["escaped_per_100"] for r in rs], ls, color=col, marker="o", ms=4)
    for ax, title, yl in zip(axes, ("開発の期間", "実際に動いているエージェントの数", "残存バグ"), ("月", "体(平均)", "作業 100 件あたり")):
        ax.set_xscale("linear")
        ax.set_xticks([0.5, 1, 2, 3, 4, 6, 8, 10], ["0", "1", "2", "3", "4", "6", "8", "10"])
        ax.set_xlabel("1 人が使うエージェントの数")
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5)
    fig.suptitle("1 人で 30 人月の EC サイト: エージェントを増やすとどうなるか(実線 = 新規、点線 = 既存)")
    save_figure(fig, OUT / "fig_agents.png")
    # 図 3: 1 人の時間の使い方(進め方ごと、エージェント 10 体・新規)
    fig, ax = plt.subplots(figsize=(11, 5))
    rs = [next(r for r in sweep["agents"] if r["style"] == "naive" and not r["existing"] and r["agents"] == 0)]
    labels = ["人だけ"]
    for style, St in cfg["styles"].items():
        rs.append(next(r for r in sweep["agents"] if r["style"] == style and not r["existing"] and r["agents"] == 10))
        labels.append(St["name"])
    bottom = np.zeros(len(rs))
    cmap = plt.get_cmap("tab20")
    for k, kind in enumerate(SHARE_KINDS):
        v = np.array([r[f"share_{kind}"] for r in rs]) * 100
        if v.max() < 0.5:
            continue
        ax.bar(range(len(rs)), v, bottom=bottom, color=cmap(k), label=KIND_NAMES[kind])
        bottom += v
    ax.set_xticks(range(len(rs)), [f"{lab}\n({r['months']:.1f} か月)" for lab, r in zip(labels, rs)], fontsize=9)
    ax.set_ylabel("人の時間の内訳 [%]")
    ax.set_title("1 人の時間は何に使われるか(EC サイト・新規・30 人月・エージェント 10 体)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save_figure(fig, OUT / "fig_time_use.png")
    # 図 4: 使う人の割合
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for existing, col in ((False, "#4c78a8"), (True, "#e45756")):
        rs = [r for r in sweep["adoption"] if r["existing"] == existing]
        lab = "既存ソフトあり" if existing else "新規開発"
        axes[0].plot([r["ai_users"] for r in rs], [r["months"] for r in rs], color=col, marker="o", label=lab)
        axes[1].plot([r["ai_users"] for r in rs], [r["review_share"] * 100 for r in rs], color=col, marker="o", label=lab)
        axes[2].plot([r["ai_users"] for r in rs], [r["escaped_per_100"] for r in rs], color=col, marker="o", label=lab)
    for ax, title, yl in zip(axes, ("開発の期間", "相互レビューに使う時間の割合", "残存バグ"), ("月", "%", "作業 100 件あたり")):
        ax.set_xlabel("6 人のうち Claude を使う人数")
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("チームの一部だけが使う場合(EC サイト・30 人月・6 人)")
    save_figure(fig, OUT / "fig_adoption.png")
    # 図 5: 感度
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, case in zip(axes, dict.fromkeys(r["case"] for r in sens)):
        rs = [r for r in sens if r["case"] == case]
        base = next(r for r in rs if r["param"] == "(基準)")["speedup_all"]
        names = [s[0] for s in SENSITIVITY]
        lo = [next(r for r in rs if r["param"] == n and r["side"] == "低")["speedup_all"] for n in names]
        hi = [next(r for r in rs if r["param"] == n and r["side"] == "高")["speedup_all"] for n in names]
        order = np.argsort([abs(h - l) for l, h in zip(lo, hi)])
        for y, i in enumerate(order):
            ax.plot([lo[i], hi[i]], [y, y], color="#4c78a8", lw=8, solid_capstyle="butt")
            ax.text(lo[i], y + 0.3, f"{SENSITIVITY[i][3]:g}", fontsize=8, ha="center")
            ax.text(hi[i], y + 0.3, f"{SENSITIVITY[i][4]:g}", fontsize=8, ha="center")
        ax.axvline(base, color="k", lw=1)
        ax.axvline(1.0, color="#e45756", lw=1, ls="--")
        ax.set_yticks(range(len(names)), [names[i] for i in order])
        ax.set_xlabel("全員 Claude の速さ(人だけのチーム = 1)")
        ax.set_title(case)
    fig.suptitle("仮定を動かしたときの結論の動き(黒線 = 基準、赤点線 = 人だけと同じ。棒の端の数字は仮定の値)")
    save_figure(fig, OUT / "fig_sensitivity.png")
    # 図 6: 受注から保守までの手間(数十人月)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
    parts = [("sales_pm", "営業", "#bcbd22"), ("dev", "開発(要件定義〜検収)", "#4c78a8"), ("maint_other", "保守(問い合わせ・改良など)", "#98df8a"), ("corrective_pm", "保守(欠陥への対応)", "#e45756")]
    for ax, existing in zip(axes, (False, True)):
        rows = [gi[("ec", existing, "medium", ck)] for ck in configs]
        bottom = np.zeros(len(rows))
        for key, label, col in parts:
            v = np.array([r["human_pm"] if key == "dev" else r["maint_pm"] - r["corrective_pm"] if key == "maint_other" else r[key] for r in rows])
            ax.bar(range(len(rows)), v, bottom=bottom, color=col, label=label)
            bottom += v
        ax.set_xticks(range(len(rows)), [cfg["configs"][ck]["name"].replace("(", "\n(") for ck in configs], fontsize=7.5, rotation=20)
        ax.set_title(f"EC サイト・30 人月・{'既存ソフトあり' if existing else '新規開発'}")
        ax.set_ylabel("人の工数 [人月]")
    axes[0].legend(fontsize=9)
    fig.suptitle(f"受注から保守 {cfg['business']['maintenance']['years']} 年分までの人の手間")
    save_figure(fig, OUT / "fig_lifecycle.png")
    # 図 7: 1 人で請け負う開発者
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for key, a in solo["archetypes"].items():
        if a.get("group") == "novice":      # 未経験から始める人は別枠(レポートの表で見せる)
            continue
        m = np.arange(1, len(a["cum_med"]) + 1)
        axes[0].plot(m, np.array(a["profit_roll3_med"]) / 1e4, color=SOLO_COLORS[key], label=a["name"], lw=2)
        axes[1].plot(m, np.array(a["cum_med"]) / 1e4, color=SOLO_COLORS[key], label=a["name"], lw=2)
        axes[1].fill_between(m, np.array(a["cum_p25"]) / 1e4, np.array(a["cum_p75"]) / 1e4, color=SOLO_COLORS[key], alpha=0.12)
    axes[0].set_title("月の手取り(入金 − AI の料金。3 か月の移動平均、中央値)")
    axes[0].set_ylabel("万円 / 月")
    axes[1].set_title("手取りの累計(中央値。帯は 25〜75%)")
    axes[1].set_ylabel("万円")
    for ax in axes:
        ax.set_xlabel("開業からの月")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=9)
    fig.suptitle(f"1 人で請け負う開発者の 3 年間({solo['n']} 回の繰り返し)")
    save_figure(fig, OUT / "fig_solo.png")
    # 図 8: 人が触る割合と、実在の事例
    fig, ax = plt.subplots(figsize=(9, 5))
    for mode, ls in zip(dict.fromkeys(r["mode"] for r in sweep["anchor"]), ("-", "--")):
        for speed, col in ((4.0, "#4c78a8"), (13.0, "#e45756")):
            rs = [r for r in sweep["anchor"] if r["mode"] == mode and r["agent_speed"] == speed]
            ax.plot([r["agents"] for r in rs], [r["months"] for r in rs], ls, color=col, marker="o", label=f"{mode}・速さ {speed:g}")
    ax.scatter([16], [0.5], marker="*", s=260, color="k", zorder=5, label="実在の事例(16 体・2 週間)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
    ax.set_xlabel("エージェントの数")
    ax.set_ylabel("期間 [月]")
    ax.set_title("仕様と正解が外から与えられている仕事(約 10 万行 = 名目 167 人月)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    save_figure(fig, OUT / "fig_anchor.png")


def fmt(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}"


def man(yen: float) -> str:
    return f"{yen / 1e4:,.0f}"


def step_report(cfg: dict, val: dict, cal: list[dict], grid: list[dict], sweep: dict, sens: list[dict], solo: dict, inhouse: list[dict]) -> None:
    figures(cfg, grid, sweep, sens, solo)
    gi = _gi(grid)
    yrs = cfg["business"]["maintenance"]["years"]
    L = ["# テーマ003 分析レポート(自動生成)", "",
         "数値はすべて `run.py` の出力。**仮定の多いモデルなので、数字そのものより「どの条件で傾向が変わるか」を見る。**", ""]
    L += ["## 1. モデルの検証", "",
          md_table(["確認", "結果", "期待"], [
              ["1 人・調整なし・欠陥なしの期間", f"{val['ideal_months']:.2f} 月", f"{val['ideal_expected']:.2f} 月(名目の規模)"],
              ["人の時間の内訳の合計", f"{val['hours_sum']:.0f} h", f"{val['hours_expected']:.0f} h(人数 × 経過時間)"],
              ["欠陥の数の収支(発見 + 残存)", f"{val['defects_accounted']:.0f} 件", f"{val['defects']:.0f} 件(混入)"]]), "",
          "人だけのチームを、経験式・調査と比べる(業務基幹・新規)。", "",
          md_table(["規模", "人数", "工数 [人月]", "期間 [月]", "うち要件定義", "うち受入", "COCOMO II の期間", "JUAS の期間", "保守 ÷ 開発(年)", "保守のうち欠陥対応"],
                   [[r["size"], r["humans"], fmt(r["sim_pm"]), fmt(r["sim_months"]), fmt(r["req_months"]), fmt(r["accept_months"]), fmt(r["cocomo_months"]), fmt(r["juas_months"]),
                     f"{r['maint_per_year'] * 100:.1f}%", f"{r['corrective_share'] * 100:.0f}%"] for r in val["scale"]]), "",
          "JUAS の調査では、保守は開発費の年 8.7%、そのうち是正(欠陥対応)は 15.6%。", "",
          "人を増やしたときの開発の期間(EC・新規・30 人月)。", "",
          md_table(["人数", "期間 [月]", "工数 [人月]", "調整の割合", "手待ちの割合"], [[r["humans"], fmt(r["months"]), fmt(r["human_pm"]), f"{r['overhead'] * 100:.0f}%", f"{r['idle_share'] * 100:.0f}%"] for r in val["brooks"]]), "",
          "エージェントの速さだけを上げたとき(1 人 + 4 体・EC・新規・30 人月)。", "",
          md_table(["エージェントの速さ", "期間 [月]"], [[r["agent_speed"], fmt(r["months"])] for r in val["amdahl"]]), ""]
    L += ["## 2. 実測との突き合わせ(開発者 1 人 + エージェント 1 体、3 人月、開発の作業だけ)", "",
          md_table(["ジャンル", "新規/既存", "人だけ [月]", "全部任せる: 時間の変化", "選んで任せる: 時間の変化", "選んで任せる: 自分でやった割合", "残存バグ(人 → 全部任せる → 選んで任せる)"],
                   [[r["genre"], "既存" if r["existing"] else "新規", fmt(r["months_human"], 2), f"{r['change_naive']:+.0f}%", f"{r['change_select']:+.0f}%", f"{r['kept_select'] * 100:.0f}%",
                     f"{r['escaped_human']:.0f} → {r['escaped_naive']:.0f} → {r['escaped_select']:.0f}"] for r in cal]), ""]
    L += ["## 3. 体制 × 規模 × ジャンル × 新規/既存", "", "![速さ](fig_speedup.png)", "",
          f"期間は要件定義から検収まで。費用は人件費 + AI の料金。「受注〜保守」は営業と保守 {yrs} 年分を足したもの。", ""]
    for existing in (False, True):
        L += [f"### {'既存ソフトあり' if existing else '新規開発'}", ""]
        rows = []
        for g in cfg["genres"]:
            for sk in cfg["sizes"]:
                for ck in cfg["configs"]:
                    r = gi[(g, existing, sk, ck)]
                    rows.append([r["genre_name"], r["size_name"], r["config_name"], r["humans"], int(r["agents"]), fmt(r["months"]) + ("" if r["finished"] >= 1 else " (未完あり)"), fmt(r["speedup"], 2),
                                 fmt(r["human_pm"]), man(r["cost"]), fmt(r["cost_ratio"], 2), fmt(r["escaped_per_100"]), fmt(r["escaped_ratio"], 2), fmt(r["maint_pm"]), fmt(r["life_cost_ratio"], 2)])
        L += [md_table(["ジャンル", "規模", "体制", "人", "エージェント", "期間 [月]", "速さ", "人の工数 [人月]", "費用 [万円]", "費用比", "残存バグ/100 件", "欠陥比", f"保守 {yrs} 年 [人月]", "受注〜保守の費用比"], rows), ""]
    L += ["### 受注から保守まで(EC サイト・30 人月)", "", "![受注から保守まで](fig_lifecycle.png)", ""]
    rows = []
    for ex in (False, True):
        for ck in cfg["configs"]:
            r = gi[("ec", ex, "medium", ck)]
            rows.append(["既存" if ex else "新規", r["config_name"], fmt(r["sales_pm"]), fmt(r["human_pm"]), fmt(r["maint_pm"]), fmt(r["corrective_pm"]), fmt(r["life_pm"]),
                         fmt(r["life_pm"] / gi[("ec", ex, "medium", "human")]["life_pm"], 2)])
    L += [md_table(["新規/既存", "体制", "営業 [人月]", "開発 [人月]", f"保守 {yrs} 年 [人月]", "うち欠陥対応", "合計 [人月]", "合計の比"], rows), ""]
    L += ["## 4. 条件を 1 つずつ動かす", "", "### 1 人が使うエージェントの数(EC・30 人月・開発の作業だけ)", "", "![エージェントの数](fig_agents.png)", "", "![時間の使い方](fig_time_use.png)", "",
          md_table(["進め方", "新規/既存", "エージェント", "期間 [月]", "動いている数(平均)", "自分でやった割合", "残存バグ/100 件"],
                   [[cfg["styles"][r["style"]]["name"], "既存" if r["existing"] else "新規", r["agents"], fmt(r["months"]), fmt(r["effective_agents"]), f"{r['kept_share'] * 100:.0f}%", fmt(r["escaped_per_100"])]
                    for r in sweep["agents"]]), "",
          "### チームのうち何人が使うか(EC・30 人月・6 人)", "", "![使う人の割合](fig_adoption.png)", "",
          md_table(["新規/既存", "使う人数", "期間 [月]", "人の工数 [人月]", "レビューの割合", "レビュー待ち [h]", "残存バグ/100 件"],
                   [["既存" if r["existing"] else "新規", r["ai_users"], fmt(r["months"]), fmt(r["human_pm"]), f"{r['review_share'] * 100:.0f}%", fmt(r["review_wait_h"]), fmt(r["escaped_per_100"])] for r in sweep["adoption"]]), "",
          "### 人数を減らしてエージェントで補えるか(EC)", "",
          md_table(["規模", "新規/既存", "人数", "体制", "期間 [月]", "人の工数 [人月]", "費用 [万円]", "残存バグ/100 件"],
                   [[cfg["sizes"][r["size"]]["name"], "既存" if r["existing"] else "新規", r["humans"], r["team"], fmt(r["months"]) + ("" if r["finished"] >= 1 else " (未完あり)"), fmt(r["human_pm"]), man(r["cost"]), fmt(r["escaped_per_100"])] for r in sweep["headcount"]]), "",
          "### 確認の丁寧さ(EC・新規・30 人月)", "",
          md_table(["体制", "丁寧さ", "期間 [月]", "残存バグ/100 件", "開発の工数 [人月]", f"保守 {yrs} 年 [人月]", "うち欠陥対応", "受注〜保守の合計 [人月]"],
                   [[r["team"], r["rigor"], fmt(r["months"]), fmt(r["escaped_per_100"]), fmt(r["human_pm"]), fmt(r["maint_pm"]), fmt(r["corrective_pm"]), fmt(r["life_pm"])] for r in sweep["rigor"]]), "",
          "### AI の能力(業務基幹・30 人月)", "",
          md_table(["体制", "新規/既存", "やり遂げられる長さ [h]", "期間 [月]", "残存バグ/100 件"],
                   [[r["config_name"], "既存" if r["existing"] else "新規", r["horizon_h"], fmt(r["months"]), fmt(r["escaped_per_100"])] for r in sweep["horizon"]]), "",
          "### 人が触る割合と、実在の事例", "", "![実在の事例](fig_anchor.png)", "",
          "1 人 + 16 体で、2 週間に約 10 万行の C コンパイラを作った報告がある(仕様は言語規格、正解は既存のテスト群)。IPA の生産性(1 人月 0.6 千行)で換算すると名目 167 人月。同じ条件を入れてみる。", "",
          md_table(["進め方", "エージェントの速さ", "エージェント", "期間 [月]", "動いている数(平均)", "人が触った時間 ÷ 名目の工数", "AI の料金 [万円]"],
                   [[r["mode"], r["agent_speed"], r["agents"], fmt(r["months"], 2), fmt(r["effective_agents"]), f"{r['human_touch'] * 100:.1f}%", man(r["cost_ai"])] for r in sweep["anchor"]]), ""]
    L += ["## 5. 仮定の感度", "", "![感度](fig_sensitivity.png)", "",
          md_table(["条件", "動かした仮定", "側", "値", "全員 Claude(全部任せる)", "全員 Claude(検証を先に作る)", "1 人 + 10 体", "全員 Claude の欠陥比"],
                   [[r["case"], r["param"], r["side"], "" if r["value"] is None else f"{r['value']:g}", fmt(r["speedup_all"], 2), fmt(r["speedup_all_oracle"], 2), fmt(r["speedup_solo"], 2), fmt(r["escaped_ratio_all"], 2)] for r in sens]), ""]
    So = cfg["business"]["solo"]
    novices = {k: a for k, a in solo["archetypes"].items() if a.get("group") == "novice"}
    solo = {**solo, "archetypes": {k: a for k, a in solo["archetypes"].items() if a.get("group") != "novice"}}
    L += ["## 6. 1 人で請け負う開発者の 3 年間", "", "![1 人で請け負う開発者](fig_solo.png)", "",
          "ここの型は、IT 企業で開発と営業の経験があり、人脈と知名度があって、最初からふつうに仕事が来る人(経験者)。未経験から始める人は、あとの節で別に扱う。", "",
          f"EC サイトの請負(1〜3 人月、新規と既存が半々)。名目 1 人月あたり {man(So['price_per_pm'])} 万円。{solo['n']} 回の繰り返しの中央値(件数は平均)。手取り = 入金 − AI の料金。", "",
          md_table(["型", "3 年の手取り [万円](25〜75%)", "最高の 3 か月平均 [万円/月]", "その時期", "最初の 1 年 [万円/月]", "最後の 1 年 [万円/月]", "検収", "うち遅延", "解約", "納品後の不具合", "解約を経験する確率"],
                   [[a["name"], f"{man(a['total_med'])}({man(a['total_p25'])}〜{man(a['total_p75'])})", man(a["peak3_med"]), f"{a['peak3_month_med']:.0f} か月目", man(a["first12_med"]), man(a["last12_med"]),
                     fmt(a["delivered"]), fmt(a["late"]), fmt(a["cancelled"]), fmt(a["incidents"]), f"{a['p_any_cancel'] * 100:.0f}%"] for a in solo["archetypes"].values()]), "",
          f"納品後の不具合対応に使った時間を、請負の単価(1 時間 {So['price_per_pm'] / M.HOURS_PER_MONTH:,.0f} 円)でお金に直して、手取りから引いた額。"
          "不具合対応の時間は、案件に使えない時間としてすでに手取りを減らしているので、二重に数える面がある(「無償で直した仕事の値段」を見るための数字)。", "",
          md_table(["型", "手取り [万円]", "不具合対応の時間 [h]", "その金額 [万円]", "引いたあと [万円]"],
                   [[a["name"], man(a["total_med"]), f"{a['incident_hours_med']:,.0f}", man(a["incident_cost_med"]), man(a["net_after_incident_med"])] for a in solo["archetypes"].values()]), "",
          "時間の使い方。", "",
          md_table(["型", "案件の作業", "納品後の不具合対応", "営業", "手待ち", "切り替えの損"],
                   [[a["name"]] + [f"{a['hours_share'][k] * 100:.0f}%" for k in ("project", "incident", "sales", "idle", "switch")] for a in solo["archetypes"].values()]), ""]
    if novices:
        A0 = next(iter(cfg["business"]["solo"]["archetypes"][k] for k in novices))
        Cw = A0["crowd"]
        L += ["### 未経験から始める人(経験者とは別枠)", "",
              f"実績も人脈もないところから、公募の小さな仕事(1 件 {A0['phases'][0]['sizes'][0] * A0['solo_over']['price_per_pm'] / 1e4:.0f}〜{A0['phases'][-1]['sizes'][-1] * A0['solo_over']['price_per_pm'] / 1e4:.0f} 万円)に応募する。"
              f"応募は月 {Cw['proposals_per_month']} 件まで、通る確率は {Cw['win_rate'] * 100:g}% × 評判。予算の大きい仕事には届かない、と置いている。"
              "応募の通りやすさ・評判の上がり方・やめる時期は、数値の資料が見つからず、すべて仮定。**結果は、この前提の置き方でほぼ決まる。**経験者の型と同じ土俵で比べるものではない。", "",
              md_table(["型", "最初に払う額 [万円]", "1 件も取れずにやめた割合", "3 年の手取り [万円](25〜75%)", "やめた人 [万円]", "続けた人 [万円]", "続けた人の最後の 1 年 [万円/月]", "最初の受注まで [月]", "検収(続けた人)", "応募の数"],
                       [[a["name"], man(a["upfront_cost"]), f"{a['p_quit'] * 100:.0f}%", f"{man(a['total_med'])}({man(a['total_p25'])}〜{man(a['total_p75'])})",
                         "—" if a["total_med_quit"] is None else man(a["total_med_quit"]), "—" if a["total_med_stay"] is None else man(a["total_med_stay"]),
                         "—" if a["last12_med_stay"] is None else fmt(a["last12_med_stay"] / 1e4), "—" if a["first_win_med"] is None else fmt(a["first_win_med"]),
                         "—" if a["delivered_stay"] is None else fmt(a["delivered_stay"]), f"{a['proposals']:.0f}"] for a in novices.values()]), "",
              "時間の使い方。", "",
              md_table(["型", "案件の作業", "納品後の不具合対応", "営業(応募)", "手待ち", "切り替えの損"],
                       [[a["name"]] + [f"{a['hours_share'][k] * 100:.0f}%" for k in ("project", "incident", "sales", "idle", "switch")] for a in novices.values()]), ""]
    for a in solo["archetypes"].values():
        if "big_fate" in a:
            f = a["big_fate"]
            L += [f"### 30 人月の案件の行方({a['name']})", "",
                  md_table(["解約(入金なし)", "検収までこぎつけた", "3 年たっても未完", "受注に至らず", "解約までの平均"],
                           [[f"{f['解約'] * 100:.0f}%", f"{f['検収'] * 100:.0f}%", f"{f['未完'] * 100:.0f}%", f"{f['受注せず'] * 100:.0f}%", "—" if a["big_cancel_after_months"] is None else f"{a['big_cancel_after_months']:.1f} か月"]]), "",
                  f"経過の例(3 年の手取りが中央値にいちばん近い回、合計 {man(a['example_total'])} 万円)。", "", "```"]
            L += [f"{m:5.1f} か月  {s}" for m, s in a["example_log"]] + ["```", ""]
            bt, bn = a["big_total_med"], a["big_n"]
            L += ["結末ごとの 3 年の手取り(中央値)。", "",
                  md_table(["結末", "回数", "3 年の手取り"], [[k, bn[k], "—" if bt[k] is None else man(bt[k]) + " 万円"] for k in ("解約", "検収")]), ""]
    L += ["### 解約の仮定を外した場合(顧客が解約しない)", "",
          "解約の条件(約束の納期の 2 倍を過ぎると毎月 30%)は資料のない仮定なので、これを外した試算を並べる。ほかの設定は同じ。", "",
          md_table(["型", "いまの仮定", "解約なし"], [[solo["archetypes"][k]["name"], man(solo["archetypes"][k]["total_med"]) + " 万円", man(v["total_med"]) + " 万円"] for k, v in solo["no_cancel"].items()]), ""]
    L += ["### 30 人月の案件を抱えたら、本当は何か月かかるか(ほかの案件なし)", "",
          f"顧客が思う標準の期間は {solo['big_alone'][0]['standard_months']:.1f} か月、「半分でやります」の約束は {solo['big_alone'][0]['claimed_months']:.1f} か月。", "",
          md_table(["体制", "新規/既存", "期間 [月]", "残存バグ/100 件"], [[r["team"], "既存" if r["existing"] else "新規", fmt(r["months"]), fmt(r["escaped_per_100"])] for r in solo["big_alone"]]), ""]
    L += ["## 7. 自社開発(顧客がいない場合)", "",
          "顧客の都合で決まる最短の期間(要件定義・受入試験)と、顧客の回答待ちを無くした計算。要件を決める作業そのもの、仕様変更、公開の作業は残している。"
          "速さは、自社開発の人だけのチームを 1 とした比。かっこ内は、顧客がいる場合(3 節)の同じ体制の速さ。", ""]
    for existing in (False, True):
        rows = []
        for ck in cfg["inhouse"]["configs"]:
            sel = [r for r in inhouse if r["config"] == ck and r["existing"] == existing]
            ref = [gi[(r["genre"], existing, r["size"], ck)] for r in sel]
            rows.append([sel[0]["config_name"], fmt(float(np.mean([r["speedup"] for r in sel])), 2), f"({fmt(float(np.mean([r['speedup'] for r in ref])), 2)})",
                         *[fmt(float(np.mean([r["speedup"] for r in sel if r["size"] == sk])), 2) for sk in cfg["sizes"]],
                         fmt(float(np.mean([r["escaped_ratio"] for r in sel])), 2), fmt(float(np.mean([r["cost_ratio"] for r in sel])), 2)])
        L += [f"### {'既存ソフトあり' if existing else '新規開発'}(ジャンル 4 種 × 規模 3 種の平均)", "",
              md_table(["体制", "速さ", "顧客がいる場合", *[S["name"] for S in cfg["sizes"].values()], "欠陥比", "費用比"], rows), ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"validate": val, "calibrate": cal, "grid": grid, "sweep": sweep, "sensitivity": sens, "solo": solo, "inhouse": inhouse}, ensure_ascii=False, indent=1), encoding="utf-8")


STEPS = ("validate", "calibrate", "grid", "sweep", "sensitivity", "solo", "inhouse", "report")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=STEPS)
    ap.add_argument("--seeds", type=int, help="条件ごとの繰り返し回数(省略時は設定の n_seeds)")
    args = ap.parse_args()
    cfg = load_config()
    n = args.seeds or cfg["n_seeds"]
    OUT.mkdir(exist_ok=True)
    cache = OUT / "steps.json"
    done = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    funcs = {"validate": step_validate, "calibrate": step_calibrate, "grid": step_grid, "sweep": step_sweep, "sensitivity": step_sensitivity, "solo": step_solo, "inhouse": step_inhouse}
    for name in STEPS[:-1]:
        if args.only in (None, name):
            t0 = time.time()
            done[name] = funcs[name](copy.deepcopy(cfg), n)
            print(f"[{name}] {time.time() - t0:.0f} 秒", flush=True)
            cache.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    if args.only in (None, "report"):
        missing = [s for s in STEPS[:-1] if s not in done]
        if missing:
            raise SystemExit(f"先に実行が必要: {missing}")
        step_report(cfg, *(done[s] for s in STEPS[:-1]))
        print(f"レポート: {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
