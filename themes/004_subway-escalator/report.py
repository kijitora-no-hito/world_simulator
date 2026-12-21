"""run.py の出力(CSV・記録)から、図と report.md を作る。計算はやり直さない。

評価は「改札を出た順に並べたときの、−2σ・−1σ・中央値・+1σ・+2σ の位置の人が出るまでの時間」で行う
(正規分布の ±1σ・±2σ にあたる順位 = 先頭から 2.3%・15.9%・50%・84.1%・97.7%)。最後の 1 人の時間は使わない。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from common.report.markdown import md_table
from common.report.plotting import plt, save_figure, setup_japanese_font
from station import risk

COLORS = {"walk_right": "#e07b39", "stand_both": "#3b7dd8", "walk_both": "#c0392b", "stairs_only": "#5a8f4e"}
SHORT = {"walk_right": "①片側空け", "stand_both": "②両側立ち", "walk_both": "③両側歩き", "stairs_only": "④全部階段"}


def read(out: Path, name: str) -> list[dict]:
    p = out / name
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def f0(v) -> str:
    return "—" if v in ("", None) or not np.isfinite(float(v)) else f"{float(v):.0f}"


def f1(v) -> str:
    return "—" if v in ("", None) else f"{float(v):.1f}"


def pm(r: dict, k: str, d: int = 0) -> str:
    if not np.isfinite(r[k]):
        return "出られない"
    return f"{r[k]:.{d}f} ± {r[k + '_sd']:.{d}f}"


QHEAD = ["−2σ の人 [s]", "−1σ の人 [s]", "中央値の人 [s]", "+1σ の人 [s]", "+2σ の人 [s]"]


def qs(r: dict) -> list[str]:
    return [f0(r["q02_s"]), f0(r["q16_s"]), pm(r, "q50_s"), f0(r["q84_s"]), pm(r, "q98_s")]


def case_of(r: dict) -> str:
    return "stairs_only" if r["layout"] == "stairs_only" else r["mode"]


def whisker(ax, x, r, color, w=0.16, label=None):
    """−2σ〜+2σ の人を細い線、−1σ〜+1σ の人を箱、中央値の人を白い線で描く。"""
    ax.plot([x, x], [r["q02_s"], r["q98_s"]], color=color, lw=1.6, solid_capstyle="butt")
    ax.bar(x, r["q84_s"] - r["q16_s"], w, bottom=r["q16_s"], color=color, label=label)
    ax.plot([x - w / 2, x + w / 2], [r["q50_s"]] * 2, color="white", lw=2)


def make(cfg: dict, out: Path) -> None:
    setup_japanese_font()
    N = cfg["injury"]["daily_people"]

    def rk(r: dict, layout: str = "base") -> list[str]:
        """1 日 N 人が通るとしたときの、つまずく・転ぶ人 [人/日] と、救急搬送されるほどの怪我 [人/年]。乗り方の内訳からの見込み。"""
        f, h = risk.expected(r, cfg, layout)
        return [f"{f * N:,.0f}", f"{h * N * 365:,.0f}"]

    RHEAD = [f"つまずく・転ぶ人 [人/日。1 日 {N // 10000} 万人で]", "救急搬送されるほどの怪我 [人/年]"]
    L = ["# テーマ004 計算結果", "", "run.py の出力から自動で作った。時間は、列車のドアが開いてからの秒。各条件 "
         f"{cfg['runs']} 回(乱数の種を変える)の平均 ± 標準偏差。", "",
         "評価は、改札を出た順に並べたときの **−2σ・−1σ・中央値・+1σ・+2σ の位置の人**(先頭から 2.3%・15.9%・50%・84.1%・97.7% の人)が出るまでの時間で行う。", ""]

    val = read(out, "validate.csv")
    if val:
        L += ["## 妥当性の確認", "", md_table(["確認したこと", "計算", "参考値", "参考値の意味"], [[r["check"], r["model"], r["reference"], r["note"]] for r in val]), ""]

    basic = read(out, "basic.csv")
    if basic:
        L += ["## 基本検討(①〜④)", ""]
        rows = [[f"{r['people']:.0f} 人", SHORT[r["case"]], *qs(r), f1(r["climbed_m"]), *rk(r),
                 f"{r['share1_stand'] * 100:.0f} / {r['share1_walk'] * 100:.0f} / {r['share1_stairs'] * 100:.0f}", f0(r["max_wait1"])] for r in basic]
        L += [md_table(["降りる人数", "案", *QHEAD, "自分の足で上った高さ [m]", *RHEAD, "B4→B3 の内訳 立つ/歩く/階段 [%]", "乗り口の行列の最大 [人]"], rows), ""]
        loads = list(dict.fromkeys(r["people"] for r in basic))
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, case in enumerate(SHORT):
            for j, r in enumerate(x for x in basic if x["case"] == case):
                whisker(ax, j + (i - 1.5) * 0.2, r, COLORS[case], label=SHORT[case] if j == 0 else None)
        ax.set_xticks(range(len(loads)), [f"{p:.0f} 人が降りる" for p in loads])
        ax.set_ylabel("改札を出るまでの時間 [s]")
        ax.set_title("改札を出た順に並べたときの時間(箱 = −1σ〜+1σ の人、線 = −2σ〜+2σ の人、白線 = 中央値の人)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)
        save_figure(fig, out / "fig_basic.png")
        L += ["![基本検討](fig_basic.png)", ""]

    lay = read(out, "layouts.csv")
    if lay:
        L += ["## 設備の構成の案 × 乗り方", ""]
        for people in sorted({r["people"] for r in lay}):
            rs = [r for r in lay if r["people"] == people]
            base = {r["mode"]: r for r in rs if r["layout"] == "base"}
            rows = []
            for r in rs:
                b = base[r["mode"]]
                rows.append([r["label"], SHORT[case_of(r)], pm(r, "q50_s"), f"{r['q50_s'] - b['q50_s']:+.0f}", f0(r["q84_s"]), pm(r, "q98_s"), f"{r['q98_s'] - b['q98_s']:+.0f}",
                             f0(r["max_wait1"]), f0(r["max_wait2"]), f1(r["climbed_m"]), *rk(r)])
            L += [f"### 降りる人数 {people:.0f} 人", "",
                  md_table(["構成", "乗り方", "中央値の人 [s]", "基本との差", "+1σ の人 [s]", "+2σ の人 [s]", "基本との差", "B4 の行列の最大", "B3 の行列の最大", "上った高さ [m]", *RHEAD], rows), ""]
        rs = [r for r in lay if r["people"] == max(r["people"] for r in lay)]
        labels = list(dict.fromkeys(r["label"] for r in rs))
        fig, ax = plt.subplots(figsize=(11, 0.5 * len(labels) + 1.8))
        for r in rs:
            n_modes = sum(1 for x in rs if x["label"] == r["label"])
            y = labels.index(r["label"]) + ({"walk_right": -0.25, "stand_both": 0.0, "walk_both": 0.25}[r["mode"]] if n_modes > 1 else 0.0)
            col = COLORS[case_of(r)]
            ax.plot([r["q02_s"], r["q98_s"]], [y, y], color=col, lw=1.4)
            ax.barh(y, r["q84_s"] - r["q16_s"], 0.2, left=r["q16_s"], color=col)
            ax.plot([r["q50_s"]] * 2, [y - 0.1, y + 0.1], color="white", lw=2)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"改札を出るまでの時間 [s]({rs[0]['people']:.0f} 人が降りる。箱 = ±1σ の人、線 = ±2σ の人、白線 = 中央値の人)")
        ax.grid(axis="x", alpha=0.3)
        for k in SHORT:
            ax.barh(0, 0, color=COLORS[k], label=SHORT[k])
        ax.legend(fontsize=9)
        save_figure(fig, out / "fig_layouts.png")
        L += ["![構成の比較](fig_layouts.png)", ""]

    odds = read(out, "odds.csv")
    if odds:
        for r in odds:
            if "catapult" in r["layout"]:
                r["land_ms"] = [r["land1_ms"], r["land2_ms"]]
        L += ["## 斬新な代替案(上りのエスカレーターを置き換える。700 人)", "",
              md_table(["装置", "運べる人数 [人/分・1 基]", *QHEAD, "階段を選んだ人 [%]", *RHEAD],
                       [[r["label"], r["nominal_per_min"], *qs(r), f"{r['share1_stairs'] * 100:.0f}", *rk(r, r["layout"])] for r in odds]), ""]
        c = next((r for r in odds if "catapult" in r["layout"]), None)
        if c:
            L += [f"二段カタパルト: 1 段目は横に {c['dx1_m']:.1f} m・高さ 6 m を {c['flight1_s']:.2f} 秒で飛び、打ち出しは時速 {c['launch1_kmh']:.0f} km、着くときの横の速さは時速 {c['land1_kmh']:.0f} km。"
                  f"2 段目は横に {c['dx2_m']:.1f} m・高さ 12 m を {c['flight2_s']:.2f} 秒で飛び、打ち出しは時速 {c['launch2_kmh']:.0f} km、着くときは時速 {c['land2_kmh']:.0f} km。"
                  f"2 m の行程で加速すると {c['stroke_g1']:.0f} G と {c['stroke_g2']:.0f} G。空気抵抗は無視。", ""]
        if c:
            L += [f"ケーブルのリフト: 運ぶ能力は、立って乗るエスカレーター(1 段おき)と同じと置いた。手でぶら下がる時間は B4→B3 が {c['hang1_s']:.0f} 秒、B3→B2 が {c['hang2_s']:.0f} 秒。", ""]

    inj = cfg.get("injury")
    if inj and basic:
        v = risk.speeds(cfg)
        rows = []
        for key, label in (("stand", "エスカレーターに立つ"), ("walk", "エスカレーターを歩く"), ("stairs", "階段を上る"), ("cable", "ケーブルにぶら下がる")):
            p = risk.injury_prob(cfg, key, v[key])
            rows.append([label, f"{inj['fall_prob'][key] * 100:.1f}%", f"{v[key]:.1f}", f"{risk.fall_height(cfg, key, v[key]):.2f}", f"{p * 100:.3g}%", f"{inj['fall_prob'][key] * p * 1e6:,.2f}"])
        c = next((r for r in odds if "catapult" in r["layout"]), None)
        if c:
            for i in (1, 2):
                vv = c[f"land{i}_ms"]
                p = risk.injury_prob(cfg, "catapult", vv)
                rows.append([f"カタパルトの着地 {i} 段目", f"{inj['fall_prob']['catapult'] * 100:.0f}%", f"{vv:.1f}", f"{risk.fall_height(cfg, 'catapult', vv):.1f}", f"{p * 100:.0f}%", f"{inj['fall_prob']['catapult'] * p * 1e6:,.0f}"])
        L += ["## 転倒と怪我の置き方", "",
              "転ぶ確率は、エスカレーターの「つまずき等 約 0.2%」(東京都の観測)を立つ人と歩く人に分けた値。**歩く人を立つ人の 4 倍とした分け方と、階段の値は仮定**である。",
              f"転んだ人が救急搬送されるほどの怪我をする確率は、立っていて転んだ場合を {inj['severe_per_fall_stand']:.0e}(都内の救急搬送 年 約 1,400 人に桁を合わせた値)とし、勢い(落下に直した高さ)に比例させた。"
              f"高さが {inj['severe_from_m']:.0f} m を超える勢いでは大きく上がり、{inj['severe_sure_m']:.0f} m で必ず怪我をするとした。", "",
              md_table(["使い方(1 回あたり)", "転ぶ確率", "そのときの速さ [m/s]", "落下に直した高さ [m]", "転んだら怪我をする確率", "怪我をする人 [100 万回あたり]"], rows), "",
              f"### 1 日 {N // 10000} 万人が、この駅と同じ道のり(2 回の上り)を通るとしたら(700 人の計算の、乗り方の内訳から)", ""]
        cases = [r for r in basic if r["people"] == cfg["trains"][0]["alight"]]
        rows = []
        for r in cases:
            row = [SHORT[r["case"]], f0(r["q50_s"])]
            for m in (4, 2, 1):
                f, h = risk.expected(r, cfg, walk_factor=m)
                row += [f"{f * N:,.0f}", f"{h * N * 365:,.0f}"]
            rows.append(row)
        L += [md_table(["案", "中央値の人 [s]", "つまずく人 [人/日](歩く人は立つ人の 4 倍)", "怪我 [人/年](同)", "つまずく人(2 倍)", "怪我(2 倍)", "つまずく人(同じ)", "怪我(同じ)"], rows), "",
              "歩く人のつまずきやすさを立つ人と同じと置くと、①と②の差はほぼ無くなる。差の大きさは、この置き値で決まる。", ""]

    sens = read(out, "sens.csv")
    if sens:
        L += ["## 仮定への感度", ""]
        ws = [r for r in sens if r["param"] == "free_walk_share"]
        if ws:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
            for ax, (key, title) in zip(axes, (("q50_s", "中央値の人が改札を出るまで [s]"), ("q98_s", "+2σ の人が改札を出るまで [s]"))):
                for people, ls in ((300, "--"), (700, "-")):
                    for mode in ("walk_right", "stand_both"):
                        rs = [r for r in ws if r["people"] == people and r["mode"] == mode]
                        ax.plot([r["value"] * 100 for r in rs], [r[key] for r in rs], ls, marker="o", color=COLORS[mode], label=f"{SHORT[mode]}・{people} 人")
                ax.set_xlabel("空いているときにエスカレーターを歩く人の割合 [%]")
                ax.set_title(title)
                ax.grid(alpha=0.3)
            axes[0].legend(fontsize=8)
            save_figure(fig, out / "fig_walk_share.png")
            rows = []
            for people in (300, 700):
                for v in dict.fromkeys(r["value"] for r in ws):
                    a = next(r for r in ws if r["people"] == people and r["value"] == v and r["mode"] == "walk_right")
                    b = next(r for r in ws if r["people"] == people and r["value"] == v and r["mode"] == "stand_both")
                    rows.append([f"{people}", f"{v * 100:.0f}", f0(a["q50_s"]), f0(b["q50_s"]), f"{b['q50_s'] - a['q50_s']:+.0f}", f0(a["q98_s"]), f0(b["q98_s"]), f"{b['q98_s'] - a['q98_s']:+.0f}"])
            L += ["### 歩く人の割合", "", md_table(["人数", "歩く人 [%]", "①中央値", "②中央値", "② − ①", "① +2σ", "② +2σ", "② − ①"], rows), "", "![歩く人の割合](fig_walk_share.png)", ""]
        for name, title in (("adjacent_step_prob", "立つ人が、前の人のすぐ後ろの段に乗る確率"), ("mover_gap_cells", "上る人が前に空けるマスの数"), ("queue_lane_m", "乗り口の手前で 1 列に並ぶ長さ [m]"),
                            ("walk_lane_min_speed", "歩く列に入る人の、上る速さの下限 [m/s]"), ("decide_radius_m", "乗り方を決める距離 [m]"),
                            ("rethink_s", "行列で選び直す間隔 [s](1e9 = 選び直さない)"), ("rise_total_m", "B4 から B2 までの高さ [m](2 つの区間は 1:2)")):
            rs = [r for r in sens if r["param"] == name]
            if rs:
                L += [f"### {title}(700 人)", "", md_table(["値", "案", "中央値の人 [s]", "+1σ の人 [s]", "+2σ の人 [s]", "B4→B3 の流量 立つ/歩く/階段 [人/分]", "上った高さ [m]"],
                                                          [[r["value"], SHORT[case_of(r)], pm(r, "q50_s"), f0(r["q84_s"]), pm(r, "q98_s"),
                                                            f"{r['flow1_stand_pm']:.0f} / {r['flow1_walk_pm']:.0f} / {r['flow1_stairs_pm']:.0f}", f1(r["climbed_m"])] for r in rs]), ""]

    tr = read(out, "trains.csv")
    if tr:
        L += ["## 2 本の列車の到着をずらす(各 350 人。時間はそれぞれの列車のドアが開いてから)", "",
              md_table(["ずらす時間 [s]", "案", "中央値の人 [s]", "+1σ の人 [s]", "+2σ の人 [s]", "乗り口の行列の最大 [人]"],
                       [[f0(r["offset_s"]), SHORT[r["mode"]], pm(r, "q50_s"), f0(r["q84_s"]), pm(r, "q98_s"), f0(r["max_wait1"])] for r in tr]), ""]

    wt = read(out, "waiting.csv")
    if wt:
        L += ["## ⑥の落とし穴: 動く床と、電車を待つ人", "", "向かいの番線のドアごとに、次の電車を待つ人が両脇に 1 列ずつ並ぶ。動く床はホームの端から 2.8 m の所を通る。", "",
              md_table(["ドアごとの待つ人", "列の長さ [m]", "構成", "待つ人の合計", "運ばれた人", "中央値の人 [s]", "+2σ の人 [s]"],
                       [[f0(r["per_door"]), r["line_m"], "⑥動く床" if r["layout"] == "through" else "基本", f0(r["n_waiting"]), pm(r, "carried"), pm(r, "q50_s"), pm(r, "q98_s")] for r in wt]), ""]

    recs = sorted(out.glob("record_[1-4]_*.npz"))
    if recs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for p in recs:
            d = np.load(p)
            s, key = d["series"], p.stem.split("_", 2)[2]
            axes[0].plot(s[:, 0], s[:, 4], color=COLORS[key], label=SHORT[key])
            axes[1].plot(s[:, 0], s[:, 6], color=COLORS[key], label=SHORT[key])
        n = json.loads(str(np.load(recs[0])["meta"]))["n_pass"]
        for q in (2.275, 15.866, 50.0, 84.134, 97.725):
            axes[1].axhline(n * q / 100, color="#888", lw=0.6, ls=":")
        axes[0].set_title("B4→B3 の乗り口で待つ人数")
        axes[1].set_title("改札を出た人数(累計。点線は −2σ〜+2σ の順位)")
        for ax in axes:
            ax.set_xlabel("ドアが開いてから [s]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
        save_figure(fig, out / "fig_series.png")
        L += ["## 時間の経過(700 人、代表の 1 回)", "", "![時間の経過](fig_series.png)", ""]

    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(out / "report.md")
