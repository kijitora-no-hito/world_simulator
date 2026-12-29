"""テーマ005 の本編の動画を作る。

    python make_video.py --prepare        # 台本(script.md)と解説役の連番
    python make_video.py --scenes 0 1 2   # 場面ごとに書き出す(並列可)
    python make_video.py --assemble       # つないで音声を付ける
    python make_video.py --preview 90     # 90 フレームおきの静止画を outputs/preview/ に出す

run.py の出力(CSV と、まちの記録 record_town_*.npz)が要る。ROS 2 の実験の結果(outputs/ros2/)があれば、その場面も入る。
画面の数値・グラフ・ロボットの動きは、すべてその出力から作る。巨大ロボットが歩く絵だけは、計算した歩幅・歩調・上下動から描いた模式図。
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from matplotlib.patches import Ellipse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video.overlay import INK, PAPER, OverlayShow  # noqa: E402
from common.video.show import Line, Production, Scene, add_cli_arguments, run  # noqa: E402
from humanoid import materials as M  # noqa: E402
from humanoid import ros2_results as RR  # noqa: E402
from humanoid import scale as S  # noqa: E402
from humanoidviz.dummy_map import draw_route_map  # noqa: E402
from humanoidviz.town_scene import COL, TownRecord, TownView  # noqa: E402

OUT = HERE / "outputs"
TITLE = "二足歩行ロボットが普及したら? 電池・費用・まち・巨大ロボまで計算してみた"
CONFERENCE = "第1回 ロボットと暮らす社会学会　一般講演 Z-07"
CONF_GREEN, GREY, RED, BLUE, ORANGE, GREEN = "#2d5a3d", "#5b6770", "#c0392b", "#3b7dd8", "#e07b39", "#5a8f4e"
ZUN_HAIR, ZUN_POD, ZUN_BEAN, ZUN_DARK, ZUN_GREEN = "#8fd16a", "#b7e38a", "#6fb048", "#3d7a3a", "#5a9e4b"      # ずんだもんを思わせる緑(自作の絵の色)
CHALLENGES = ["電力と電池", "歩行と転倒", "手と腕", "常時の状態推定", "自己位置の推定", "通信", "判断", "安全と信頼性", "素材", "社会の側(道路・交通・修理・法律)"]
TOWN_LEGEND = [("家で作業", COL["work"]), ("買い物の行き帰り", COL["walk"]), ("充電の順番待ち", COL["queue"]), ("充電中", COL["charge"]), ("動けない(回収待ち)", COL["down"]),
               ("修理の順番待ち", COL["wait"])]


def read_csv(name: str) -> list[dict]:
    with open(OUT / name, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


class Data:
    def __init__(self):
        read = lambda n: yaml.safe_load((HERE / "config" / n).read_text(encoding="utf-8"))      # noqa: E731
        self.cfg, self.video = read("default.yaml"), read("video.yaml")
        local = HERE / "config" / "video.local.yaml"
        if local.exists():
            for k, v in (read("video.local.yaml") or {}).items():
                self.video[k] = {**self.video.get(k, {}), **v} if isinstance(v, dict) else v
        en = read_csv("energy.csv")
        self.energy = {(r["schedule"], r["case"]): r for r in en}
        co = read_csv("cost.csv")
        self.cost_mid, self.cost_mc, self.cost_even = co[0], co[1], co[2:]
        self.cost_samples = np.load(OUT / "cost_samples.npy")
        self.materials = {r["material"]: r for r in read_csv("materials.csv")}
        tw = read_csv("town.csv")
        self.town = {(r["param"], r["value"]): r for r in tw}
        self.town_base = tw[0]
        self.giant = read_csv("giant.csv")
        self.gt = read_csv("giant_town.csv")[0]
        self.up = read_csv("giant_upkeep.csv")[0]
        self.breaks = S.breakthroughs(self.cfg["giant"], self.cfg["giant_town"])
        self.loc = {r["sensors"]: r for r in RR.localization(OUT)}
        self.link = RR.link(OUT)
        self.has_ros = len(self.loc) == 4 and bool(self.link)


class Show(OverlayShow):
    def __init__(self):
        self.d = Data()
        super().__init__(self.d.video)
        self.big_band = {"opening": (960, 560), "appeal": (860, 470)}
        self.towns: dict[str, TownRecord] = {}

    # ------------------------------------------------------------ 部品

    def robot(self, x, y, h, color=ZUN_DARK, phase=0.0, lw=None, walk=True, z=16):
        """ロボットの絵。ずんだもんを思わせる見た目(緑の頭に、枝豆のさやの形の耳)の、頭の大きい丸っこい姿にした自作の図形。

        x, y は足もと、h は身長 [画素]。color は服(胴と手足)の色。頭とさやは、どのロボットも同じ緑にする。
        """
        pt = 72.0 / 100.0                                   # 画素 → 線の太さの単位
        s = math.sin(phase) * 0.11 * h if walk else 0.03 * h
        limb = max(2.0, 0.085 * h * pt)
        hip, sh = y + 0.26 * h, y + 0.50 * h                # 腰と肩の高さ
        for sign in (-1, 1):                                # 足(短く太く)と、丸い靴
            fx = x + sign * 0.085 * h + sign * s
            self.line([x + sign * 0.07 * h, fx], [hip, y + 0.05 * h], color, limb, z=z)
            self.circle(fx + 0.02 * h, y + 0.035 * h, 0.05 * h, "#5b4636", z=z + 0.1)
        for sign in (-1, 1):                                # 腕
            self.line([x + sign * 0.14 * h, x + sign * 0.23 * h - sign * s * 0.8], [sh - 0.02 * h, y + 0.33 * h + abs(s) * 0.3], color, limb * 0.85, z=z)
            self.circle(x + sign * 0.23 * h - sign * s * 0.8, y + 0.33 * h + abs(s) * 0.3, 0.035 * h, "#fff4e6", z=z + 0.1)
        body = Ellipse((x, (hip + sh) / 2 + 0.01 * h), 0.36 * h, 0.34 * h, fc=color, ec=ZUN_DARK, lw=max(0.6, h / 150), zorder=z + 0.2)      # 丸い胴(つなぎの服)
        self.ov.add_patch(body)
        self.tmp.append(body)
        bib = Ellipse((x, (hip + sh) / 2 + 0.06 * h), 0.17 * h, 0.15 * h, fc="#ffffff", ec="none", zorder=z + 0.3)                          # 胸当て
        self.ov.add_patch(bib)
        self.tmp.append(bib)
        cy, r = y + 0.74 * h, 0.21 * h                      # 大きな頭
        for sign in (-1, 1):                                # 枝豆のさやの形の耳
            ang = math.radians(32)
            cx, cyy = x + sign * 0.30 * h, cy + 0.17 * h
            e = Ellipse((cx, cyy), 0.36 * h, 0.13 * h, angle=sign * 32, fc=ZUN_POD, ec=ZUN_DARK, lw=max(0.6, h / 150), zorder=z + 0.4)
            self.ov.add_patch(e)
            self.tmp.append(e)
            for k in (-1, 0, 1):
                self.circle(cx + sign * 0.10 * k * math.cos(ang) * h, cyy + 0.10 * k * math.sin(ang) * h, 0.03 * h, ZUN_BEAN, z=z + 0.5)
        self.circle(x, cy, r, ZUN_HAIR, ec=ZUN_DARK, lw=max(0.6, h / 150), z=z + 0.6)
        face = Ellipse((x, cy - 0.035 * h), 0.31 * h, 0.25 * h, fc="#fff4e6", ec="none", zorder=z + 0.7)
        self.ov.add_patch(face)
        self.tmp.append(face)
        for sign in (-1, 1):
            self.circle(x + sign * 0.075 * h, cy - 0.03 * h, 0.028 * h, INK, z=z + 0.8)                # 目
            self.circle(x + sign * 0.068 * h, cy - 0.02 * h, 0.010 * h, "#ffffff", z=z + 0.9)          # 目の光
            self.circle(x + sign * 0.115 * h, cy - 0.075 * h, 0.026 * h, "#f7b4b4", alpha=0.8, z=z + 0.8)   # ほお
        self.line([x - 0.022 * h, x, x + 0.022 * h], [cy - 0.085 * h, cy - 0.10 * h, cy - 0.085 * h], INK, max(1.0, 0.012 * h * pt), z=z + 0.9)     # 口

    def town(self, name: str, minute: float, legend: bool = True) -> np.ndarray:
        def build():
            if name not in self.towns:
                self.towns[name] = TownRecord(OUT / f"record_town_{name}.npz")
            ax = self.fig.add_axes([0.005, 0.10, 0.70, 0.80])
            return {"axes": [ax], "view": TownView(ax, self.towns[name], icon=75.0, lw=1.2), "rec": self.towns[name]}
        st = self.stage(f"town:{name}", build)
        r = st["rec"]
        minute = min(minute, r.duration_min - 6)
        s = st["view"].update(minute)
        day, m = divmod(int(minute), 1440)
        self.text(1880, 1040, f"{day + 1} 日目 {m // 60:02d}:{m % 60:02d}", 28, INK, ha="right")
        if legend:
            work = int((r.at(minute)[1].astype(str) == "work").sum())
            vals = [work, s[1] + s[2] + s[3], s[5], s[6], s[8], s[9]]
            self.rect(1380, 560, 510, 400, "#ffffff", alpha=0.9, r=16)
            self.text(1400, 925, f"ロボット {r.n:,} 台", 26, INK, ha="left", weight="bold")
            for k, ((label, col), v) in enumerate(zip(TOWN_LEGEND, vals)):
                y = 870 - k * 52
                self.circle(1415, y, 11, col)
                self.text(1440, y, label, 24, INK, ha="left")
                self.text(1870, y, f"{int(v):,} 台", 26, INK, ha="right", weight="bold")
        return s

    def slide(self, title: str, page: str) -> None:
        """学会発表風のスライドの枠。"""
        self.hide_stages()
        self.rect(0, 0, 1920, 1080, "#161a1f", z=1)
        self.rect(64, 184, 1412, 812, "#000000", z=2)
        self.rect(70, 190, 1400, 800, "#f6f4ec", z=3)
        self.rect(70, 944, 1400, 46, CONF_GREEN, z=4)
        self.text(96, 967, CONFERENCE, 24, "#ffffff", ha="left")
        self.text(1444, 967, page, 22, "#ffffff", ha="right")
        self.text(120, 892, title, 44, CONF_GREEN, ha="left", weight="bold")

    def card(self, x, y, w, h, rows, sizes=None, colors=None):
        self.rect(x, y, w, h, "#ffffff", alpha=0.94, r=18)
        step = (h - 30) / max(len(rows), 1)
        for k, row in enumerate(rows):
            self.text(x + 28, y + h - 15 - step * (k + 0.5), row, (sizes or [30] * len(rows))[k], (colors or [INK] * len(rows))[k], ha="left", weight="bold" if k == 0 or (colors and colors[k] != INK and colors[k] != GREY) else "normal")

    # ------------------------------------------------------------ 場面

    def opening(self, t, cues, T):
        self.town("base", 9 * 60 + t * 24.0, legend=False)

    def intro(self, t, cues, T):
        self.hide_stages()
        self.head("お題: 人の手伝いをする二足歩行ロボット")
        for k in range(3):
            self.robot(190 + k * 190, 470, 330, ZUN_GREEN, t * 4 + k)
        self.text(380, 420, "買い物・家事を、24 時間ほど自分だけでこなす", 28, INK)
        n = min(len(CHALLENGES), int(max(0.0, t - cues[1] + 0.2) * 4.0) + 1) if t >= cues[1] - 0.2 else 0
        self.text(780, 930, "技術的な課題", 30, GREY, ha="left")
        for k in range(n):
            x, y = 780 + (k // 5) * 540, 860 - (k % 5) * 80
            self.rect(x, y - 30, 510, 62, "#ffffff", alpha=0.92, r=12)
            self.text(x + 22, y, f"{k + 1}. {CHALLENGES[k]}", 28, INK, ha="left", weight="bold")

    def energy(self, t, cues, T):
        d = self.d
        rows = [d.energy[("home", "中央")], d.energy[("active24", "中央")]]
        human = d.energy[("human", "—")]
        bat = d.cfg["robot"]["battery_kwh"]

        def draw(ax):
            bottom = np.zeros(2)
            for k, col, label in (("walk", ORANGE, "歩く"), ("manip", BLUE, "手を使う作業"), ("stand", GREEN, "立って見守る"), ("sleep", "#9aa3aa", "待機")):
                v = np.array([r[f"kwh_{k}"] for r in rows])
                ax.bar([0, 1], v, 0.55, bottom=bottom, color=col, label=label)
                bottom += v
            for i, r in enumerate(rows):
                ax.text(i, r["daily_kwh"] + 0.2, f"{r['daily_kwh']:.1f} kWh", ha="center", fontsize=24, weight="bold")
            ax.bar(2, human["daily_kwh"], 0.55, color="#b98b5a")
            ax.text(2, human["daily_kwh"] + 0.2, f"{human['daily_kwh']:.1f} kWh", ha="center", fontsize=24, weight="bold")
            ax.axhline(bat, color=RED, ls="--", lw=2.5)
            ax.text(-0.42, bat + 0.15, f"いまの電池 {bat} kWh", color=RED, ha="left", fontsize=20, weight="bold")
            ax.set_xlim(-0.45, 2.45)
            ax.set_xticks([0, 1, 2], ["家の手伝い\n(歩く 2 時間・作業 6 時間)", "24 時間\n動き続ける", "人\n(食事 1 日ぶん)"], fontsize=20)
            ax.set_ylabel("1 日のエネルギー [kWh]", fontsize=20)
            ax.tick_params(axis="y", labelsize=18)
            ax.legend(fontsize=18, frameon=False, loc="upper right")
            ax.set_ylim(0, 11)
            ax.grid(axis="y", alpha=0.3)
            ax.set_facecolor(PAPER)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.chart("energy", draw, rect=(0.08, 0.27, 0.62, 0.58))
        self.head("電力: 1 日にどれだけ使うか", "中央の値")
        if t >= cues[1] - 0.2:
            r = rows[0]
            self.card(1380, 640, 500, 240, [f"歩くとき {r['walk_w']:.0f} W", f"人は {human['walk_w']:.0f} W", "計算機とセンサーで 150 W"], [34, 30, 24], [RED, INK, GREY])

    def battery(self, t, cues, T):
        d = self.d
        self.hide_stages()
        self.head("充電なしで 24 時間動くには", "電池を重くすると、歩く電力も増える")
        cases = [("いまの電池", d.cfg["robot"]["battery_kwh"], M_battery(d, d.cfg["robot"]["battery_kwh"]), None, f"1 日 {d.energy[('home', '中央')]['charges_per_day']:.1f} 回の充電"),
                 ("家の手伝いを 24 時間", d.energy[("home", "中央")]["standalone_kwh"], d.energy[("home", "中央")]["standalone_battery_kg"], d.energy[("home", "中央")]["standalone_battery_share"], "充電なし"),
                 ("24 時間動き続ける", d.energy[("active24", "中央")]["standalone_kwh"], d.energy[("active24", "中央")]["standalone_battery_kg"], d.energy[("active24", "中央")]["standalone_battery_share"], "充電なし")]
        dry = d.cfg["robot"]["mass_dry_kg"]
        for k, (label, kwh, kg, share, note) in enumerate(cases):
            if t < cues[min(k, len(cues) - 1)] - 0.2:
                continue
            x = 260 + k * 480
            total = dry + kg
            h = 520 * total / 125.0                      # 機体の重さを、棒の高さで見せる
            hb = h * kg / total
            self.rect(x - 90, 250, 180, h - hb, "#aebccb", r=10)
            self.rect(x - 90, 250 + h - hb, 180, hb, "#d4a017", r=10)
            self.text(x, 250 + (h - hb) / 2, f"機体 {dry:.0f} kg", 24, INK)
            self.text(x, 250 + h - hb / 2, f"電池 {kg:.0f} kg", 24, INK, weight="bold")
            self.text(x, 250 + h + 40, f"{kwh:.1f} kWh", 40, INK, weight="bold")
            self.text(x, 205, label, 28, INK, weight="bold")
            self.text(x, 165, note + (f"(電池が機体の {share * 100:.0f}%)" if share else ""), 22, RED if share and share > 0.5 else GREY)

    def localization(self, t, cues, T):
        """ROS 2 の実験: 道のりと、推定した位置。"""
        d = self.d
        runs = {k: RR.read_run(OUT / "ros2" / f"loc_{k}_1.csv") for k in RR.SENSORS}
        cols = {"legs": RED, "legs_imu": ORANGE, "legs_imu_gnss": BLUE, "all": GREEN}
        order = ["legs", "legs_imu", "legs_imu_gnss", "all"]

        def draw(ax):
            r = runs["all"]
            draw_route_map(ax)                                    # 飾りの地図(計算には使わない)
            ax.plot(r["xy"][:, 0], r["xy"][:, 1], color=INK, lw=5, alpha=0.45, label="本当の道のり")
            ax.lines_by_key = {}
            for k in order:
                ax.lines_by_key[k], = ax.plot([], [], color=cols[k], lw=2.2, label=RR.SENSORS[k])
            ax.set_aspect("equal")
            ax.set_xlim(-180, 640)
            ax.set_ylim(-140, 480)
            box = dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="none", alpha=0.85)
            ax.text(4, -48, "家", fontsize=20, ha="center", bbox=box, zorder=8)
            ax.text(439, 400, "店", fontsize=20, ha="center", bbox=box, zorder=8)
            ax.set_xlabel("[m]", fontsize=16)
            ax.tick_params(labelsize=14)
            ax.set_facecolor(PAPER)
            ax.legend(fontsize=15, frameon=True, facecolor="#ffffff", framealpha=0.92, edgecolor="none", loc="upper left").set_zorder(9)
        st = self.chart("loc", draw, rect=(0.04, 0.24, 0.52, 0.62))
        starts = [cues[0] + 4.0, cues[1], cues[1] + 1.5, cues[2]]      # 脚だけ → 慣性センサー → 衛星測位 → カメラ
        ax = st["axes"][0]
        for i, k in enumerate(order):
            show = t >= starts[i] - 0.2
            n = len(runs[k]["est"])
            m = int(n * min(1.0, max(0.0, (t - starts[i]) / 3.0))) if show else 0
            ax.lines_by_key[k].set_data(runs[k]["est"][:m, 0], runs[k]["est"][:m, 1])
        self.head("自己位置の推定(ROS 2 での検証)", f"約 {d.loc['all']['distance_m']:,.0f} m の買い物の道のり")
        self.rect(1130, 380, 760, 520, "#ffffff", alpha=0.94, r=18)
        self.text(1160, 860, "使うセンサー", 22, GREY, ha="left")
        self.text(1600, 860, "誤差(中央)", 22, GREY, ha="left")
        self.text(1770, 860, "店の中", 22, GREY, ha="left")
        for i, k in enumerate(order):
            if t >= starts[i] - 0.2:
                y = 790 - i * 100
                r = d.loc[k]
                self.circle(1172, y, 12, cols[k])
                self.text(1198, y, RR.SENSORS[k], 26, INK, ha="left", weight="bold")
                self.text(1600, y, fmt_m(r["median_m"]), 30, INK, ha="left", weight="bold")
                self.text(1770, y, fmt_m(r["median_shop"]), 30, INK, ha="left")

    def link(self, t, cues, T):
        """通信の実験を、絵で見せる。左にロボット、右に遠くの人、間に電波。下に、歩き終えるまでの時間の棒。"""
        d = self.d
        self.hide_stages()
        get = lambda mode, delay, loss, outage: next(r for r in d.link if r["mode"] == mode and r["delay_ms"] == delay and r["loss"] == loss and r["outage_per_min"] == outage)      # noqa: E731
        auto = next(r for r in d.link if r["mode"] == "auto")
        ask, tele = get("assist", 100.0, 0.0, 0.0), get("teleop", 100.0, 0.0, 4.0)
        second = t >= cues[1] - 0.2
        cut = second and (t - cues[1]) % 3.0 < 1.5                    # 回線が切れている間(絵の上の演出。数値は下の棒)
        self.head("通信: 困ったら人に聞く・人が操縦する", "ROS 2 での検証。200 m を歩き終えるまでの時間")
        ground = 560
        self.line([80, 1560], [ground, ground], INK, 3)
        self.robot(330, ground, 300, ZUN_GREEN, t * 6, walk=not cut)
        self.text(330, 905, "ロボット", 26, GREY)
        if not second:
            self.rect(430, 800, 250, 70, "#ffffff", ec=INK, lw=1.5, r=20)
            self.text(555, 835, "どっちに行く?", 26, INK, weight="bold")
        elif cut:
            self.rect(430, 800, 210, 70, "#ffffff", ec=RED, lw=1.5, r=20)
            self.text(535, 835, "止まる…", 26, RED, weight="bold")
        for k in range(4):                                            # 電波
            cx = 760 + k * 95
            a = np.radians(np.linspace(-55, 55, 16))
            lit = int(t * 5) % 4 == k
            self.line(cx + 60 * np.cos(a) - 60, 740 + (55 + k * 12) * np.sin(a), "#b9c0c4" if cut else (BLUE if lit else "#8fb3e3"), 6)
        if cut:
            self.line([850, 950], [690, 790], RED, 9, z=18)
            self.line([850, 950], [790, 690], RED, 9, z=18)
            self.text(900, 650, "回線が切れた", 26, RED, weight="bold")
        self.rect(1180, ground + 80, 330, 16, "#8a6f3a")              # 机
        self.line([1200, 1200], [ground, ground + 80], "#8a6f3a", 6)
        self.line([1490, 1490], [ground, ground + 80], "#8a6f3a", 6)
        self.rect(1200, ground + 96, 140, 100, "#3a3f46", r=8)        # 画面
        self.rect(1210, ground + 106, 120, 80, "#9fd0f0", r=4, z=11)
        self.rect(1375, ground + 96, 100, 120, "#3b7dd8", r=26)       # 人(机の向こう)
        self.circle(1425, ground + 262, 44, "#f1c9a5", ec=INK, lw=1.5)
        a = np.radians(np.linspace(20, 160, 14))
        self.line(1425 + 50 * np.cos(a), ground + 262 + 50 * np.sin(a), INK, 5, z=17)      # ヘッドセット
        self.circle(1377, ground + 258, 12, INK, z=17)
        self.text(1345, 905, "遠くの人", 26, GREY)
        rows = [("ロボットだけで歩く", auto, GREY), ("困ったら人に聞く", ask, BLUE)] + ([("人が遠隔で操縦(5 秒の切断が 1 分に 4 回)", tele, ORANGE)] if second else [])
        for k, (label, r, col) in enumerate(rows):
            y = 450 - k * 85
            w = 620 * r["time_s"] / (auto["time_s"] * 1.5)
            self.text(90, y, label, 26, INK, ha="left")
            self.rect(720, y - 22, w, 44, col, alpha=0.9, r=6)
            self.text(735 + w, y, f"{r['time_s']:.0f} 秒" + ("" if r is auto else f"({r['vs_auto']:.1f} 倍)"), 28, INK, ha="left", weight="bold")

    def bamboo(self, t, cues, T):
        d = self.d
        self.hide_stages()
        link = d.cfg["materials"]["link"]
        self.head("素材: 骨組みを竹で作り、定期的に交換する案", f"太ももの管(長さ {link['length_m'] * 100:.0f} cm、外径 {link['outer_diameter_m'] * 1000:.0f} mm)の断面")
        order = [("bamboo", "#b9a15c"), ("aluminum", "#9aa7b4"), ("aluminum_thin", "#9aa7b4"), ("cfrp", "#3a3f46")]
        short = {"bamboo": "竹(モウソウチク)", "aluminum": "アルミ合金", "aluminum_thin": "アルミ合金(薄く)", "cfrp": "炭素繊維強化樹脂"}
        best = min(order, key=lambda o: d.materials[o[0]]["robot_yen_per_year"])[0]
        intro = t < cues[1] - 0.2                                     # 前振り: どんな素材がほしいか
        if intro:
            self.text(120, 850, "骨組みの素材に、ほしいこと", 30, GREY, ha="left")
            wants = [("軽い", "電池が重いぶん、機体は軽くしたい"), ("丈夫", "曲がらない・折れない"), ("安く交換できる", "毎日使う道具は傷む"), ("身近で手に入る", "どこでも直せる")]
            for k, (a, b_) in enumerate(wants):
                if t >= cues[0] + k * 1.6:
                    y = 730 - k * 120
                    self.rect(120, y - 45, 1100, 96, "#ffffff", alpha=0.94, r=16)
                    self.text(150, y, a, 34, INK, ha="left", weight="bold")
                    self.text(520, y, b_, 26, GREY, ha="left")
        for k, (key, col) in enumerate(order):
            if intro or (k > 0 and t < cues[2] - 0.2):
                continue
            r = d.materials[key]
            x, y, R = 200 + k * 330, 730, 120.0
            self.circle(x, y, R, col, ec=INK, lw=2)
            self.circle(x, y, R * (1 - 2 * r["wall_mm"] / (link["outer_diameter_m"] * 1000)), PAPER, ec=INK, lw=1.5, z=17)
            self.text(x, y, f"肉厚\n{r['wall_mm']:.1f} mm", 22, INK)
            self.text(x, 560, short[key], 25, INK, weight="bold")
            self.text(x, 505, f"{r['mass_kg']:.2f} kg", 42, RED if key == "bamboo" else INK, weight="bold")
            if t >= cues[2] + 4.0:
                self.text(x, 440, f"交換 {r['life_years']:.0f} 年ごと", 24, GREY)
                self.text(x, 395, f"1 台・年 {r['robot_yen_per_year'] / 1e4:.1f} 万円", 28, RED if key == best else INK, weight="bold")
            if t >= cues[3] - 0.2:
                self.text(x, 350, f"CO2 年 {r['robot_co2_per_year']:.1f} kg", 26, RED if key == "bamboo" else GREY, weight="bold" if key == "bamboo" else "normal")
        self.robot(1560, 520, 330, ZUN_GREEN if intro else "#b9a15c", t * 4)      # 竹の話に入ったら、竹色の服にする
        self.text(1560, 890, "どんな素材がいい?" if intro else "骨組みが竹のロボット", 24, GREY)
        if t >= cues[3] - 0.2:
            self.card(90, 230, 1400, 70, ["竹は割れに弱く、つなぎ目が課題。値段と交換の間隔は置き値で、費用の順位はこれに左右される"], [26], [RED])

    def cost(self, t, cues, T):
        d = self.d
        lab = d.cfg["labor"]

        def draw(ax):
            ax.hist(np.clip(d.cost_samples, 0, 6000), bins=70, color=BLUE, alpha=0.85)
            top = ax.get_ylim()[1] * 1.25      # 上に見出しを置く余白
            ax.set_ylim(0, top)
            for x, label, col, ha in ((lab["minimum_wage"], f"最低賃金\n{lab['minimum_wage']:,.0f} 円", RED, "right"), (lab["housekeeping"]["mid"], f"家事代行\n{lab['housekeeping']['mid']:,.0f} 円", GREEN, "left")):
                ax.axvline(x, color=col, lw=3)
                ax.text(x + (60 if ha == "left" else -60), top * 0.97, label, color=col, fontsize=20, weight="bold", va="top", ha=ha)
            ax.axvline(d.cost_mc["q50"], color=INK, lw=2, ls="--")
            ax.text(d.cost_mc["q50"] + 60, top * 0.97, f"ロボットの中央\n{d.cost_mc['q50']:,.0f} 円", color=INK, fontsize=20, weight="bold", va="top")
            ax.set_xlabel("人が 1 時間でやる仕事ぶんあたりの費用 [円]", fontsize=20)
            ax.set_ylabel("件数(2 万通り)", fontsize=18)
            ax.tick_params(labelsize=16)
            ax.grid(alpha=0.3)
            ax.set_facecolor(PAPER)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.chart("cost", draw, rect=(0.07, 0.27, 0.60, 0.58))
        self.head("費用: 人に頼むのと、どちらが安いか", "本体・保守・電気・遠隔の見守り")
        if t >= cues[1] - 0.2:
            self.card(1330, 660, 560, 250, ["ロボットのほうが安い割合", f"最低賃金と比べて {d.cost_mc['p_below_min_wage'] * 100:.0f}%", f"家事代行と比べて {d.cost_mc['p_below_housekeeping_mid'] * 100:.0f}%"], [26, 34, 34], [GREY, RED, GREEN])
        if t >= cues[2] - 0.2:
            self.card(1330, 430, 560, 200, ["ただし前提がある", "ロボットが、家事を人の", "0.3〜1.0 倍の速さでこなせること"], [26, 28, 28], [RED, INK, INK])

    def method(self, t, cues, T):
        page = 0 if t < cues[1] else 1
        self.slide("方法: 1 台の計算と、まちの計算" if page == 0 else "前提", f"{page + 1} / 2")
        if page == 0:
            boxes = [("電力", "P = P₀ + c·m·g·v", "動きごとの電力 × 時間を足す"), ("費用", "(本体 + 保守 + 電気 + 見守り) ÷ 仕事の量", "幅のある値を 2 万通り組み合わせる"),
                     ("自己位置", "拡張カルマンフィルタ", "ROS 2 の robot_localization")]
            for k, (a, b, c_) in enumerate(boxes):
                y = 690 - k * 175
                self.rect(110, y, 700, 150, "#ffffff", ec="#c9c3b0", lw=1.2, r=14, z=5)
                self.text(135, y + 112, a, 26, CONF_GREEN, ha="left", weight="bold")
                self.text(135, y + 68, b, 30, INK, ha="left", weight="bold")
                self.text(135, y + 26, c_, 22, GREY, ha="left")
            self.text(860, 815, "まち: ロボット 1 台ずつを 5 分刻みで動かす", 26, CONF_GREEN, ha="left", weight="bold")
            flows = [(700, [("家", "#cfe0f5"), ("店", "#f6d9a8")], "買い物"), (560, [("家", "#cfe0f5"), ("まちの充電器", "#fff2b8")], "行列ができる"),
                     (420, [("故障", "#f3c9c0"), ("回収", "#e3d6ef"), ("修理工場", "#e3d6ef")], "行列ができる")]
            for y, items, note in flows:
                for k, (label, col) in enumerate(items):
                    x = 870 + k * 200
                    self.rect(x, y, 160, 70, col, ec="#8b989f", lw=1.2, r=12, z=5)
                    self.text(x + 80, y + 35, label, 24, INK, weight="bold")
                    if k:
                        self.text(x - 20, y + 35, "→", 30, INK, weight="bold")
                self.text(875, y - 22, note, 21, RED if "行列" in note else GREY, ha="left")
            self.robot(1360, 240, 150, ZUN_GREEN, t * 5)
        else:
            rows = [("歩行の移動コスト", "1.0(人は 0.2)", "報告は 0.8〜1.5"), ("計算機とセンサー", "150 W", "100〜300 W"), ("電池", "2.3 kWh、200 Wh/kg", "発表機は 0.4〜2.3 kWh"),
                    ("本体の価格", "600 万円(300〜1,500 万円)", "2〜10 万ドルを換算"), ("故障の間隔", "500 時間", "公表値なし(仮定)")]
            self.text(130, 815, "項目", 24, GREY, ha="left")
            self.text(520, 815, "計算に使った値", 24, GREY, ha="left")
            self.text(1010, 815, "根拠", 24, GREY, ha="left")
            for k, (a, b, c_) in enumerate(rows):
                y = 760 - k * 58
                self.line([120, 1420], [y + 30, y + 30], "#c9c3b0", 1.0)
                self.text(130, y, a, 26, INK, ha="left")
                self.text(520, y, b, 26, CONF_GREEN, ha="left", weight="bold")
                self.text(1010, y, c_, 24, INK, ha="left")
            for k, row in enumerate(["数値は紹介記事などで見たもので、元の資料では確かめていない", "ロボットが仕事をこなせるか(能率)は置き値。ここが結論を左右する"]):
                self.text(130, 410 - k * 52, row, 24, RED, ha="left")

    def town_base(self, t, cues, T):
        self.town("base", 6 * 60 + t * 26.0)
        self.head("まちに普及したら(人口 約 1 万人、普及率 30%)")

    def town_trouble(self, t, cues, T):
        d = self.d
        if t < cues[1]:
            self.town("few_chargers", 8 * 60 + t * 30.0)
            self.head("まちの充電器が足りないと(4 分の 1)")
            r = d.town[("public_chargers_per_1000", 5.0)]
            if t >= cues[0] + 2.0:
                self.card(60, 120, 900, 110, [f"待ち時間 平均 {r['charger_wait_min'] / 60:.0f} 時間。家事は {r['task_done'] * 100:.0f}% しかこなせない"], [30], [RED])
        else:
            self.town("fragile", 8 * 60 + (t - cues[1]) * 30.0)
            self.head("よく壊れると(100 時間に 1 回)")
            r = d.town[("mtbf_h", 100.0)]
            if t >= cues[1] + 2.0:
                self.card(60, 120, 1000, 110, [f"動けるのは {r['availability'] * 100:.0f}%。道に最大 {r['down_on_street_max']:.0f} 台が座り込んでいる"], [30], [RED])

    def town_cost(self, t, cues, T):
        d = self.d
        b = d.town_base
        parts = sorted(((k[5:], v) for k, v in b.items() if k.startswith("cost_")), key=lambda x: -x[1])

        def draw(ax):
            ax.barh(range(len(parts)), [v / 1e4 for _, v in parts], color=[BLUE if v > 3e5 else "#9aa3aa" for _, v in parts])
            for i, (_, v) in enumerate(parts):
                ax.text(v / 1e4 + 1.5, i, f"{v / 1e4:,.1f} 万円", va="center", fontsize=18, weight="bold")
            ax.set_yticks(range(len(parts)), [k for k, _ in parts], fontsize=20)
            ax.invert_yaxis()
            ax.set_xlabel("1 台・1 年の費用 [万円]", fontsize=20)
            ax.tick_params(axis="x", labelsize=16)
            ax.set_xlim(0, 150)
            ax.grid(axis="x", alpha=0.3)
            ax.set_facecolor(PAPER)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.chart("town_cost", draw, rect=(0.14, 0.27, 0.50, 0.58))
        self.head("社会全体の費用(1 台・1 年)", f"合計 {b['yen_per_robot_year'] / 1e4:,.0f} 万円")
        lab = d.cfg["labor"]
        if t >= cues[0] + 3.0:
            self.card(1290, 640, 600, 270, ["人の 1 時間ぶんの仕事あたり", f"{b['yen_per_human_hour']:,.0f} 円", f"最低賃金 {lab['minimum_wage']:,.0f} 円 / 家事代行 {lab['housekeeping']['mid']:,.0f} 円"], [26, 54, 24], [GREY, RED, INK])
        if t >= cues[1] - 0.2:
            self.card(1290, 430, 600, 180, ["法律は、まだこれから", "歩くロボットは、公道では", "道路使用許可が要る段階"], [28, 26, 26], [RED, INK, INK])

    def giant(self, t, cues, T):
        d = self.d
        self.hide_stages()
        self.head("人が乗れる大きさにすると", "等身大と同じ形のまま大きくした場合")
        rows = d.giant[:4]
        ground, scale = 330, 34.0                       # 1 m = 34 画素
        self.line([60, 1560], [ground, ground], INK, 3)
        xs = [130, 370, 700, 1170]
        for k, r in enumerate(rows):
            if t < cues[0] + k * 1.6:
                continue
            h = r["height_m"] * scale
            self.robot(xs[k], ground, h, [ZUN_GREEN, ZUN_GREEN, ORANGE, RED][k], phase=1.2)
            self.text(xs[k], ground - 40, f"{r['height_m']:g} m", 30, INK, weight="bold")
            self.text(xs[k], ground - 80, f"{r['mass_kg'] / 1000:,.2f} t" if r["mass_kg"] < 10000 else f"{r['mass_kg'] / 1000:,.0f} t", 28, INK)
            self.text(xs[k], ground - 118, f"骨の負担 {r['stress_ratio']:.1f} 倍", 24, RED if r["stress_ratio"] > 3 else GREY)
        if t >= cues[1] - 0.2:
            self.card(1560, 620, 330, 300, ["長さを k 倍にすると", "重さは k³ 倍", "骨の太さは k² 倍", "骨の負担は k 倍"], [24, 30, 30, 30], [GREY, INK, INK, RED])

    def giant_town(self, t, cues, T):
        """巨大ロボットがまちを歩く模式図(歩幅・歩調・上下動は計算値)と、要るブレイクスルー。"""
        d = self.d
        g = d.gt
        self.hide_stages()
        ground, sc = 250, 30.0                           # 1 m = 30 画素
        if t < cues[2]:
            self.head("まちに投入する(18 m、25 t、1 人乗り)", "歩幅・歩調・上下動は計算値。絵は模式図")
            self.rect(0, 150, 1920, 100, "#b9c0c4")                                        # 道
            for k, (x, floors) in enumerate(((120, 3), (420, 5), (760, 2), (1500, 4), (1720, 6))):
                self.rect(x, ground, 170, floors * 3.2 * sc, "#c9cfd4", ec="#8b989f", lw=1.5, z=5)
            self.rect(1080, ground, 11 * sc, 3.0 * sc, "#5a8f4e", r=10, z=8)             # バス(長さ 11 m)
            self.text(1080 + 5.5 * sc, ground + 1.5 * sc, "バス", 22, "#ffffff")
            for k in range(6):
                self.robot(1440 + k * 40, ground, 1.7 * sc, ZUN_GREEN, t * 6 + k, z=9)   # 等身大のロボットと人
            speed = g["speed_kmh"] / 3.6
            x = 80 + (t * speed * sc) % 1500
            phase = 2 * math.pi * g["step_hz"] * t / 2
            bob = g["rise_m"] / 2 * math.sin(2 * math.pi * g["step_hz"] * t) * sc
            self.robot(x, ground, g["height_m"] * sc + bob, ZUN_GREEN, phase, z=12)
            self.text(x, ground + (g["height_m"] * sc + bob) * 0.44, "操縦席", 20, INK)
            rows = [(f"片足の力 {g['foot_dynamic_kn']:.0f} kN", f"いちばん重い車 {g['vs_design_vehicle']:.0f} 台ぶんが、足の裏 1 つに"), (f"幅 {g['width_m']:.1f} m、歩幅 {g['step_m']:.1f} m", f"車線 {g['lanes']:.1f} 本をふさぐ"),
                    (f"時速 {g['speed_kmh']:.1f} km で {g['walk_kw']:,.0f} kW", f"家庭 {g['households_equiv']:,.0f} 世帯ぶんの電力")]
            for k, (a, b_) in enumerate(rows):
                if t >= cues[min(k, 1)] - 0.2:
                    self.rect(1190, 880 - k * 120, 700, 104, "#ffffff", alpha=0.94, r=14)
                    self.text(1215, 880 - k * 120 + 70, a, 30, INK, ha="left", weight="bold")
                    self.text(1215, 880 - k * 120 + 28, b_, 23, GREY, ha="left")
        elif t < cues[3]:
            up, gcfg = d.up, d.cfg["giant_town"]
            self.head("維持費と、置き場所(駐機)", "等身大と同じ、重さあたりの値段で作れたと置いた場合")
            sc = 24.0                                                                      # 1 m = 24 画素
            self.line([40, 1170], [ground, ground], INK, 3)
            hh = (gcfg["height_m"] + gcfg["clearance_m"]) * sc                             # 立たせたまま置く建物(横から見た図。絵のロボットは頭と耳が大きいので、幅は絵に合わせた)
            self.rect(60, ground, 440, hh, "#eef1ee", ec="#8b989f", lw=2.5, z=5)
            self.robot(280, ground, gcfg["height_m"] * sc, ZUN_GREEN, 0.0, walk=False, z=8)
            floors = int(up["stand_floors"])
            for k in range(floors):                                                        # 比べる相手: 6 階建ての建物
                self.rect(530, ground + k * 3.0 * sc, 140, 3.0 * sc, "#c9cfd4", ec="#8b989f", lw=1.5, z=5)
                self.text(600, ground + (k + 0.5) * 3.0 * sc, f"{k + 1} 階", 20, INK)
            self.text(60, ground + hh + 40, f"立たせて置く: 高さ {gcfg['height_m'] + gcfg['clearance_m']:.0f} m({floors} 階建てぶん)", 26, INK, ha="left", weight="bold")
            n = int(round(up["lie_cars"]))                                                 # 寝かせて置く広さ(上から見た図)。駐車ますの数で見せる
            for k in range(n):
                x, y = 730 + (k % 6) * 72, 410 - (k // 6) * 150
                self.rect(x, y, 66, 140, "#ffffff", ec="#8b989f", lw=1.5, z=5)
                self.rect(x + 12, y + 18, 42, 104, "#9aa7b4" if k else "#3b7dd8", r=12, z=6)
            self.text(730, 620, f"寝かせて置く: {up['lie_m2']:.0f} m²", 26, INK, ha="left", weight="bold")
            self.text(730, 580, f"乗用車 {n} 台ぶんの駐車場", 24, GREY, ha="left")
            self.card(1210, 620, 680, 310, ["維持費(置き値にもとづく目安)", f"本体 {up['price_yen'] / 1e8:.0f} 億円", f"年 {up['total_yen_year'] / 1e8:.1f} 億円(1 日 {up['total_yen_year'] / 365 / 1e4:,.0f} 万円)",
                                            f"保守 {up['maintenance_yen_year'] / 1e8:.1f} 億 + 償却 {up['depreciation_yen_year'] / 1e8:.1f} 億 + 電気 {up['electricity_yen_year'] / 1e8:.2f} 億"], [24, 40, 36, 24], [GREY, INK, RED, GREY])
        else:
            self.head("巨大ロボットに要るブレイクスルー", "道が耐える力・乗り心地から逆算した値")
            for k, b in enumerate(d.breaks):
                if t >= (cues[3] if k < 2 else cues[4]) - 0.2:
                    y = 880 - k * 140
                    self.rect(70, y - 56, 1500, 118, "#ffffff", alpha=0.92, r=16)
                    self.text(100, y + 22, b["item"], 32, RED if "反重力" in b["item"] else INK, ha="left", weight="bold")
                    self.text(640, y + 22, b["need"], 32, INK, ha="left", weight="bold")
                    self.text(100, y - 26, b["why"], 22, GREY, ha="left")

    def summary(self, t, cues, T):
        d = self.d
        self.hide_stages()
        self.head("まとめ")
        e, b, up = d.energy[("home", "中央")], d.town_base, d.up
        lab = d.cfg["labor"]
        rows = [(f"いまの電池では 24 時間は動けない(1 日 {e['daily_kwh']:.1f} kWh、電池は {d.cfg['robot']['battery_kwh']} kWh)", f"充電なしには {e['standalone_kwh']:.0f} kWh(電池 {e['standalone_battery_kg']:.0f} kg)が要る"),
                (f"費用は、人の 1 時間ぶんで 約 {round(b['yen_per_human_hour'], -2):,.0f} 円", f"最低賃金({lab['minimum_wage']:,.0f} 円)より高く、家事代行({lab['housekeeping']['mid']:,.0f} 円)より安い。前提は「仕事をこなせること」"),
                ("まちでは、充電器・技術者・故障の間隔が効く", f"100 時間に 1 回壊れると、動けるのは {d.town[('mtbf_h', 100.0)]['availability'] * 100:.0f}%"),
                ("骨組みは、重さも費用も、薄いアルミが有利", f"竹の利点は、作るときの CO2(薄いアルミの {d.materials['aluminum_thin']['robot_co2_per_year'] / d.materials['bamboo']['robot_co2_per_year']:.0f} 分の 1)。値段と交換の間隔は置き値"),
                ("巨大ロボットには、反重力などのブレイクスルーが要る", f"維持費は年 {up['total_yen_year'] / 1e8:.0f} 億円、置き場所は {int(up['stand_floors'])} 階建ての高さか、車 {up['lie_cars']:.0f} 台ぶん(置き値)")]
        for k, (a, sub) in enumerate(rows):
            if t >= cues[0 if k < 2 else 1] - 0.2:
                y = 930 - k * 128
                self.rect(70, y - 55, 1500, 112, "#ffffff", alpha=0.9, r=16)
                self.text(100, y + 20, f"{k + 1}. {a}", 29, INK, ha="left", weight="bold")
                self.text(140, y - 26, sub, 23, GREY, ha="left")
        self.robot(1745, 560, 300, ZUN_GREEN, t * 4)
        if t >= cues[-1] - 0.2:
            for k, row in enumerate(["限界: 数値は紹介記事などで見たもので、元の資料では確かめていない。価格・能率・故障の間隔は置き値。",
                                     f"{d.video['bgm']['credit']}   {d.video['narration']['credit']}   {d.video['character']['credit']}"]):
                self.text(80, 270 - k * 42, row, 22, GREY, ha="left")



def M_battery(d: Data, kwh: float) -> float:
    return kwh * 1000.0 / d.cfg["robot"]["pack_wh_per_kg"]["mid"]


def fmt_m(v: float) -> str:
    return f"{v:.2f} m" if v < 10 else f"{v:.0f} m"


# ------------------------------------------------------------------ セリフ

def build_scenes(show: Show) -> list[Scene]:
    d = show.d
    e, a24, human = d.energy[("home", "中央")], d.energy[("active24", "中央")], d.energy[("human", "—")]
    bat = d.cfg["robot"]["battery_kwh"]
    mc, lab = d.cost_mc, d.cfg["labor"]
    b = d.town_base
    few, frag = d.town[("public_chargers_per_1000", 5.0)], d.town[("mtbf_h", 100.0)]
    g = d.gt
    bam, alu, thin = d.materials["bamboo"], d.materials["aluminum"], d.materials["aluminum_thin"]
    same18 = d.giant[3]
    scenes: list[Scene] = []

    def add(name, title, note, lines, **kw):
        scenes.append(Scene(name, title, note, lines, getattr(show, name), **kw))

    up = d.up
    add("opening", "ダイジェスト", "まちをロボットが行き来するアニメーションに、大きな字を重ねる", [
        Line("二足歩行ロボットが普及したら?", "二足歩行のロボットが普及したら、どうなるのか。1台の電池から、まち全体まで計算したのだ。", "think", "smile"),
        Line("いまの電池では 24 時間は動けない", "結論。いまの電池では、24時間は動けない。費用は、人を雇うより高く、家事代行より安かったのだ。", "idea", "smile", color="red"),
        Line("最後に、巨大ロボットも投入する", "最後に、人が乗れる巨大ロボットも投入するのだ。", "cheer", "star"),
    ], lead=0.4)
    add("intro", "お題と技術的な課題", "ロボットの絵と、課題の一覧", [
        Line("買い物や家事を手伝うロボット", "考えるのは、買い物や家事を手伝う、等身大の二足歩行ロボットなのだ。", "point", "smile"),
        Line("技術的な課題は 10 個", "課題は、電池、歩行、手、自己位置、通信、素材など10個。数字で確かめられるものから計算するのだ。", "think", "smile"),
    ])
    add("energy", "電力", "1 日のエネルギーの棒グラフ", [
        Line(f"家の手伝いで 1 日 {e['daily_kwh']:.1f} kWh", f"まず電力。買い物と家事で、1日に{e['daily_kwh']:.1f}キロワット時を使う。いまのロボットの電池は、{bat}キロワット時くらいなのだ。", "point", "smile"),
        Line(f"歩くと {e['walk_w']:.0f} W(人は {human['walk_w']:.0f} W)", f"歩くだけで{e['walk_w']:.0f}ワット。人の約{e['walk_w'] / human['walk_w']:.0f}倍なのだ。人は、食事1日ぶんの{human['daily_kwh']:.1f}キロワット時で1日を過ごせるのだ。", "surprise", "surprise"),
    ])
    add("battery", "充電なしで 24 時間", "機体と電池の重さを棒で比べる", [
        Line(f"いまの電池なら 1 日 {e['charges_per_day']:.1f} 回の充電", f"いまの電池だと、1日に{e['charges_per_day']:.1f}回の充電が要る。", "point", "smile"),
        Line(f"充電なしなら 電池 {e['standalone_battery_kg']:.0f} kg。動き続けるなら {a24['standalone_battery_kg']:.0f} kg", f"充電なしで24時間もたせるには、電池が{e['standalone_battery_kg']:.0f}キロ。動き続けるなら{a24['standalone_battery_kg']:.0f}キロで、機体の半分以上が電池になる。充電か、電池の交換が前提なのだ。", "shrug", "trouble"),
    ])
    if d.has_ros:
        L = d.loc
        add("localization", "自己位置の推定(ROS 2)", "架空の地図の上の道のりに、推定した位置の線を順に引く", [
            Line(f"脚の動きだけだと 誤差 {fmt_m(L['legs']['median_m'])}", f"次は、自分の位置の推定。ロボット用のソフト、ロスツーで、店までの往復{L['all']['distance_m'] / 1000:.1f}キロを歩かせたのだ。脚の動きだけで数えると、{L['legs']['median_m']:.0f}メートルもずれる。", "surprise", "panic"),
            Line(f"慣性センサーと衛星測位で {fmt_m(L['legs_imu_gnss']['median_m'])}", f"慣性センサーと衛星測位を足すと{L['legs_imu_gnss']['median_m']:.1f}メートル。でも、店の中は衛星が届かず、{L['legs_imu_gnss']['median_shop']:.0f}メートルずれるのだ。", "think", "jito"),
            Line(f"カメラで地図と照合: 店の中で {fmt_m(L['all']['median_shop'])}", f"カメラで地図と照らし合わせて、店の中で{L['all']['median_shop'] * 100:.0f}センチ。棚の前に立つには、ここまで要るのだ。", "idea", "joy"),
        ])
        get = lambda mode, delay, loss, outage: next(r for r in d.link if r["mode"] == mode and r["delay_ms"] == delay and r["loss"] == loss and r["outage_per_min"] == outage)      # noqa: E731
        a1, to = get("assist", 100.0, 0.0, 0.0), get("teleop", 100.0, 0.0, 4.0)
        add("link", "通信(ROS 2)", "ロボットと遠くの人の絵。下に、歩き終えるまでの時間の棒", [
            Line(f"困ったら、遠くの人に聞く: {a1['vs_auto']:.1f} 倍", f"通信も試したのだ。困ったときに遠くの人に聞くと、人が考えるぶん、かかる時間は{a1['vs_auto']:.1f}倍。", "point", "smile"),
            Line(f"回線が切れると、遠隔操縦は止まる: {to['vs_auto']:.1f} 倍", f"人が遠くから操縦する場合、回線がたびたび切れると、そのたびに止まって{to['vs_auto']:.1f}倍。だから、転ばないことは、ロボットの中で完結させる必要があるのだ。", "think", "jito"),
        ])
    add("bamboo", "素材: 竹", "ほしい条件の一覧 → 管の断面を同じ縮尺で並べる。竹色のロボットの絵", [
        Line("骨組みは、軽く・安く交換できる素材で", "次は素材。電池が重いぶん、骨組みは軽くしたい。それに、毎日使う道具は傷むので、安く交換できるほうがいいのだ。", "think", "smile", hold=7.0),
        Line("候補は竹: 骨組みを竹で作り、定期的に交換する", "そこで候補にしたのが、竹。軽くて丈夫で、身近に手に入る。骨組みを竹で作って、定期的に交換する案なのだ。", "idea", "star"),
        Line("重さも費用も、薄いアルミが有利", f"太ももの管を設計すると、竹は{bam['mass_kg']:.2f}キロ。アルミは、肉厚{alu['wall_mm']:.1f}ミリなら{alu['mass_kg']:.2f}キロで並ぶけど、{thin['wall_mm']:.0f}ミリまで薄くすると{thin['mass_kg']:.2f}キロで、竹より軽い。費用も、毎年交換する竹は年{bam['robot_yen_per_year'] / 1e4:.1f}万円、アルミは{alu['robot_yen_per_year'] / 1e4:.1f}万円で、アルミのほうが安いのだ。", "surprise", "trouble"),
        Line(f"竹の利点は CO2(薄いアルミの {thin['robot_co2_per_year'] / bam['robot_co2_per_year']:.0f} 分の 1)", f"竹がまさるのは、作るときの二酸化炭素。薄いアルミと比べても{thin['robot_co2_per_year'] / bam['robot_co2_per_year']:.0f}分の1なのだ。ただ、竹は割れに弱く、つなぎ目が課題。値段と交換の間隔は、置いた値なのだ。", "think", "jito"),
    ])
    add("cost", "費用", "費用の分布と、最低賃金・家事代行の料金", [
        Line(f"人の 1 時間ぶんで 約 {mc['q50']:,.0f} 円", f"費用なのだ。本体、保守、電気、見守る人の費用を、人が1時間でやる仕事ぶんに直すと、真ん中で{mc['q50']:,.0f}円。", "point", "smile"),
        Line("何と比べるかで、答えが変わる", f"最低賃金の{lab['minimum_wage']:,.0f}円より安くなるのは{mc['p_below_min_wage'] * 100:.0f}パーセント。家事代行の{lab['housekeeping']['mid']:,.0f}円より安くなるのは{mc['p_below_housekeeping_mid'] * 100:.0f}パーセント。何と比べるかで、答えが変わるのだ。", "idea", "smile"),
        Line("前提: ロボットが家事をこなせること", "ただし、ロボットが家事を人の3割から同じ速さでこなせる、と置いた場合。いまの技術でできる根拠はないのだ。", "shrug", "trouble"),
    ])
    add("method", "計算の方法(学会発表風)", "スライド 2 枚。計算の方法の図と、前提の表", [
        Line("", "計算の方法なのだ。電力は、動きごとの電力に時間を掛けて足す。費用は、幅のある値を2万通り組み合わせた。まちは、ロボット1台ずつを5分刻みで動かして、行列を数えるのだ。", "point", "smile"),
        Line("", "前提。数値は紹介記事などで見たもので、元の資料では確かめていない。故障の間隔と、仕事の速さは仮定で、ここが結論を左右するのだ。", "shrug", "trouble"),
    ])
    add("town_base", "まちに普及したら", "架空の地図の上を、小さなロボットが行き来する", [
        Line(f"人口 1 万人のまちに、{b['robots']:,.0f} 台", f"ここからは、まち全体。人口1万人のまちで、3割の家が持つと{b['robots']:,.0f}台。朝夕に家事、昼に買い物へ行くのだ。", "point", "smile"),
        Line(f"充電の待ち 平均 {b['charger_wait_min']:.0f} 分", f"家に充電器を置けないロボットは、まちの充電器に並ぶ。待ちは平均{b['charger_wait_min']:.0f}分で、家事は{b['task_done'] * 100:.0f}パーセントしかこなせないのだ。", "think", "jito"),
        Line(f"外で動けなくなるのは 1 日 {b['street_failures_per_day']:.1f} 台", f"故障で、1日に{b['street_failures_per_day']:.1f}台が、外で動けなくなって回収を待つのだ。", "surprise", "trouble"),
    ])
    add("town_trouble", "足りないと・壊れると", "充電器が少ない場合と、よく壊れる場合", [
        Line(f"充電器を 4 分の 1 にすると 待ち {few['charger_wait_min'] / 60:.0f} 時間", f"充電器を4分の1に減らすと、待ちは平均{few['charger_wait_min'] / 60:.0f}時間。家事は{few['task_done'] * 100:.0f}パーセントに落ちるのだ。", "surprise", "panic"),
        Line(f"よく壊れると、動けるのは {frag['availability'] * 100:.0f}%", f"100時間に1回壊れるロボットだと、修理が追いつかず、動けるのは{frag['availability'] * 100:.0f}パーセント。故障の少なさが、いちばん効くのだ。", "shrug", "pale"),
    ])
    add("town_cost", "社会全体の費用と法律", "1 台・1 年の費用の内訳", [
        Line(f"まちの設備を足しても {b['yen_per_human_hour']:,.0f} 円", f"充電器、修理、回収、保険まで足すと、1台につき年{b['yen_per_robot_year'] / 1e4:,.0f}万円。人の1時間ぶんで{b['yen_per_human_hour']:,.0f}円。1台だけの計算と、ほとんど変わらないのだ。", "point", "smile"),
        Line("歩くロボットの法律は、これから", "法律もこれから。いまは、公道を歩くたびに許可が要る段階なのだ。", "think", "smile"),
    ])
    add("giant", "人が乗れる大きさにすると", "等身大から 18 m までを同じ縮尺で並べる", [
        Line("人が乗れる巨大ロボット: 4 m、8 m、18 m", "最後に、人が乗れる巨大ロボット。形を変えずに、18メートルまで大きくするのだ。", "cheer", "star", hold=7.0),
        Line(f"18 m で {same18['mass_kg'] / 1000:.0f} t、骨の負担は {same18['stress_ratio']:.1f} 倍", "長さを10倍にすると、重さは1000倍、骨の太さは100倍。骨の負担は10倍になって、同じ作りでは立てないのだ。", "surprise", "panic"),
    ])
    add("giant_town", "まちに投入する・維持費と置き場所・要るブレイクスルー", "巨大ロボットがまちを歩く模式図 → 維持費と置き場所の図 → 要るブレイクスルーの一覧", [
        Line(f"片足で、いちばん重い車 {g['vs_design_vehicle']:.0f} 台ぶん", f"25トンまで軽く作れたとして、まちを歩かせるのだ。足を着くたびに、いちばん重い車{g['vs_design_vehicle']:.0f}台ぶんの力が、足の裏1つにかかる。", "surprise", "panic"),
        Line(f"{g['walk_kw']:,.0f} kW、操縦席は {g['rise_m'] * 100:.0f} cm 揺れる", f"車線を{g['lanes']:.1f}本ふさいで、時速{g['speed_kmh']:.0f}キロ。電力は家庭{g['households_equiv']:,.0f}世帯ぶん。操縦席は、1歩ごとに{g['rise_m'] * 100:.0f}センチ揺れるのだ。", "shrug", "pale"),
        Line(f"維持費 1 日 {up['total_yen_year'] / 365 / 1e4:,.0f} 万円。置き場所は {int(up['stand_floors'])} 階建ての高さ", f"維持費も大変なのだ。等身大と同じ、重さあたりの値段で作れたとしても、本体は{up['price_yen'] / 1e8:.0f}億円。保守と償却と電気で、1日あたり{up['total_yen_year'] / 365 / 1e4:,.0f}万円。置き場所は、立たせたままなら{int(up['stand_floors'])}階建ての高さ、寝かせるなら車{up['lie_cars']:.0f}台ぶんの駐車場が要るのだ。", "think", "jito"),
        Line("実現には、ブレイクスルーが要る", f"成り立たせるには、素材の強さが{d.breaks[0]['factor']:.0f}倍、電池がいまの{d.breaks[1]['factor']:.0f}倍。", "point", "smile"),
        Line("重さの 90% を打ち消す: 反重力", "そして、道が耐えられる力に収めるには、重さの9割を打ち消す、反重力が要る。いまの物理では、見通しはないのだ。揺れ止めと、歩く効率の改善も要るのだ。", "surprise", "star", color="red"),
    ])
    add("summary", "まとめ", "結論 5 点、限界、クレジット", [
        Line("", "まとめなのだ。いまの電池では24時間は動けない。費用は、人を雇うより高く、家事代行より安い。ただし、仕事をこなせることが前提なのだ。", "point", "smile"),
        Line("", "まちでは、充電器と修理の人手、故障の少なさが効く。竹の骨組みは、重さと費用では薄いアルミに及ばず、利点は二酸化炭素。巨大ロボットには、反重力と、高い維持費と、広い置き場所が要るのだ。", "idle", "smile"),
        Line("", "費用だけでは、人でいい、とは言い切れなかった。でも、いまのところ確かなのは人のほうなのだ。", "cheer", "joy"),
    ], tail=2.5)
    return scenes


def make_production() -> tuple[Show, Production]:
    show = Show()
    prod = Production(HERE, show.d.video, build_scenes(show), TITLE, key="full", label="本編", out_name="humanoid_society.mp4", script_name="script.md", command="make_video.py")
    show.prod = prod
    return show, prod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, ["full"])
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show, prod = make_production()
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
