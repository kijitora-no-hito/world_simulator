"""テーマ004 の本編の動画を作る。

    python make_video.py --prepare        # 台本(script.md)と解説役の連番
    python make_video.py --scenes 0 1 2   # 場面ごとに書き出す(並列可)
    python make_video.py --assemble       # つないで音声を付ける
    python make_video.py --preview 90     # 90 フレームおきの静止画を outputs/preview/ に出す

run.py の出力(CSV と位置の記録 record_*.npz)が要る。画面の数値・グラフ・人の動きは、すべてその出力から作る。
ナレーションは VOICEVOX エンジン(起動しておく)、BGM は config/video.local.yaml で指定した曲を使う。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import report as rp  # noqa: E402
from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video.show import Line, Production, Scene, add_cli_arguments, run  # noqa: E402
from station import risk  # noqa: E402
from stationviz.scene import COL, INK, KX, PAPER, Record, View, proj  # noqa: E402

OUT = HERE / "outputs"
TITLE = "エスカレーター、歩く? 止まる? 早さと怪我を計算してみた"
CONFERENCE = "第1回 駅の人の流れ学会　一般講演 Z-06"
CONF_GREEN, GREY, RED = "#2d5a3d", "#5b6770", "#c0392b"
MODE_COL = {"walk_right": "#e07b39", "stand_both": "#3b7dd8", "walk_both": "#c0392b", "stairs_only": "#5a8f4e"}
NAMES = {"walk_right": "① 片側を空けて歩く", "stand_both": "② 両側とも立つ", "walk_both": "③ 両側とも歩く", "stairs_only": "④ 全部階段"}
REC = {"walk_right": "1_walk_right", "stand_both": "2_stand_both", "walk_both": "3_walk_both", "stairs_only": "4_stairs_only"}


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


class Data:
    """計算の出力。"""

    def __init__(self):
        read = lambda n: yaml.safe_load((HERE / "config" / n).read_text(encoding="utf-8"))      # noqa: E731
        self.cfg, self.video = read("default.yaml"), read("video.yaml")
        local = HERE / "config" / "video.local.yaml"
        if local.exists():
            for k, v in (read("video.local.yaml") or {}).items():
                self.video[k] = {**self.video.get(k, {}), **v} if isinstance(v, dict) else v
        self.n = self.cfg["trains"][0]["alight"]
        self.basic = {r["case"]: r for r in rp.read(OUT, "basic.csv") if r["people"] == self.n}
        self.lay = {(r["layout"], r["mode"]): r for r in rp.read(OUT, "layouts.csv") if r["people"] == self.n}
        self.odds = {r["layout"]: r for r in rp.read(OUT, "odds.csv")}
        self.sens = rp.read(OUT, "sens.csv")
        self.wait = {(r["layout"], int(r["per_door"])): r for r in rp.read(OUT, "waiting.csv")}
        self.trains = {(r["mode"], int(r["offset_s"])): r for r in rp.read(OUT, "trains.csv")}
        self.val = rp.read(OUT, "validate.csv")
        self.flow = {}
        for r in self.sens:          # 基本の設定での、B4→B3 の流量
            if r["param"] == "adjacent_step_prob" and r["value"] == 0.0:
                self.flow[r["mode"]] = (r["flow1_stand_pm"], r["flow1_walk_pm"], r["flow1_stairs_pm"])
        self.share = [r for r in self.sens if r["param"] == "free_walk_share" and r["people"] == self.n]
        self.pack = self.lay[("pack", "stand_both")]
        # 転倒と怪我の見込み(1 日 N 人が、この駅と同じ道のりを通るとして)。乗り方の内訳から求める
        self.N = self.cfg["injury"]["daily_people"]
        self.risk = {m: tuple(x * self.N for x in risk.expected(r, self.cfg)) for m, r in self.basic.items()}            # (転ぶ人/日, 怪我/日)
        self.risk_same = {m: risk.expected(r, self.cfg, walk_factor=1)[0] * self.N for m, r in self.basic.items()}      # 歩く人も立つ人と同じつまずきやすさと置いた場合
        self.combo = self.odds["catapult_cable"]
        self.combo["land_ms"] = [self.combo["land1_ms"], self.combo["land2_ms"]]
        self.combo_risk = tuple(x * self.N for x in risk.expected(self.combo, self.cfg, "catapult_cable"))      # (転ぶ人/日, 怪我/日)


class Show:
    """場面の描画。1 枚の Figure に、場面ごとの軸(舞台)を重ねて持ち、出番の舞台だけを見せる。"""

    def __init__(self):
        self.d = Data()
        self.fps = self.d.video["fps"]
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=PAPER)
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=1000)          # 文字・帯・解説役を載せる、いちばん上の透明な軸
        self.ov.set_xlim(0, 1920)
        self.ov.set_ylim(0, 1080)
        self.ov.axis("off")
        self.ov.patch.set_alpha(0)
        self.tmp: list = []
        self.stages: dict[str, dict] = {}
        self.records: dict[str, Record] = {}
        self.prod: Production | None = None
        self.telop = ""

    # ------------------------------------------------------------ 部品

    def text(self, x, y, s, px=30, color=INK, ha="center", va="center", weight="normal", alpha=1.0, box=None):
        t = self.ov.text(x, y, s, fontsize=px * 0.72, color=color, ha=ha, va=va, weight=weight, alpha=alpha, zorder=20,
                         bbox=None if box is None else {"boxstyle": "round,pad=0.25", "fc": box, "ec": "none", "alpha": 0.9})
        self.tmp.append(t)

    def rect(self, x, y, w, h, fc, ec="none", lw=0.0, alpha=1.0, r=0.0, z=10):
        p = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z) if r else \
            Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z)
        self.ov.add_patch(p)
        self.tmp.append(p)

    def line(self, xs, ys, color=INK, lw=2.0, alpha=1.0):
        self.tmp.extend(self.ov.plot(xs, ys, color=color, lw=lw, alpha=alpha, zorder=15, solid_capstyle="round"))

    def band(self, s: str, y: float = 78, px: float = 46, x: float = 800, bg: str = INK) -> None:
        if not s:
            return
        px = min(px, 1400 / (len(s) + 1))
        w = px * (len(s) + 1.5)
        self.rect(x - w / 2, y - px * 0.95, w, px * 1.9, bg, alpha=0.92, r=px * 0.45, z=18)
        self.text(x, y, s, px, "#ffffff", weight="bold")

    def head(self, s: str, sub: str = "") -> None:
        self.text(40, 1036, s, 44, INK, ha="left", weight="bold")
        if sub:
            self.text(1880, 1040, sub, 24, GREY, ha="right")

    def rec(self, name: str) -> Record:
        if name not in self.records:
            self.records[name] = Record(OUT / f"record_{name}.npz")
        return self.records[name]

    def stage(self, key: str, build) -> dict:
        """舞台(軸の組)を、最初に使うときに作る。ほかの舞台は隠す。"""
        if key not in self.stages:
            self.stages[key] = build()
        for k, st in self.stages.items():
            for ax in st["axes"]:
                ax.set_visible(k == key)
        return self.stages[key]

    def hide_stages(self) -> None:
        for st in self.stages.values():
            for ax in st["axes"]:
                ax.set_visible(False)

    def anim(self, name: str, layout: str = "both") -> dict:
        """記録 name を見せる舞台。layout: both(上に全体・下に乗り口の拡大)/ wide / close / upper(B3 から上の拡大)。"""
        def build():
            r = self.rec(name)
            total, W, H = r.x0[2] + r.length[2], 1920 * 0.98, 1080
            axes, views = [], []

            def add(rect, x0, span, lw, y_pad=3.0):
                ax = self.fig.add_axes(rect)
                y0 = KX * x0 - y_pad
                views.append(View(ax, r, (x0, x0 + span), (y0, y0 + span * rect[3] * H / (rect[2] * 1920)), person=1.0, lw=lw))
                axes.append(ax)

            if layout in ("both", "wide"):
                add([0.01, 0.555, 0.98, 0.365] if layout == "both" else [0.01, 0.24, 0.98, 0.50], -10, total + 22, 1.0 if layout == "both" else 1.1)
            if layout in ("both", "close"):
                add([0.01, 0.10, 0.98, 0.455] if layout == "both" else [0.01, 0.10, 0.98, 0.80], r.xe[0] - (20 if layout == "both" else 16), 66.0 if layout == "both" else 46.0, 1.9 if layout == "both" else 2.3)
            if layout == "upper":
                add([0.01, 0.10, 0.98, 0.80], r.x0[1] - 6, 62.0, 1.9, y_pad=-2.0)
            return {"axes": axes, "views": views, "rec": r}
        return self.stage(f"anim:{name}:{layout}", build)

    def play(self, name: str, t_sim: float, layout: str = "both", hud: bool = True) -> Record:
        st = self.anim(name, layout)
        r = st["rec"]
        t_sim = min(max(t_sim, 0.0), r.duration - 0.6)
        for v in st["views"]:
            v.update(t_sim)
        if hud:
            s = r.series[min(int(t_sim), len(r.series) - 1)]
            self.text(1880, 1040, f"{clock(t_sim)}   ホーム {int(s[1]):3d} 人   改札を出た {int(s[6]):3d} / {r.n_pass} 人", 26, INK, ha="right")
        return r

    def compare(self, t_sim: float) -> None:
        """①〜④を縦に 4 段並べて、同じ時刻の様子を見せる(乗り口の手前から改札まで)。"""
        ROW, TOP, LEFT, WIDE = 0.2, 0.91, 0.245, 0.62

        def build():
            axes, views, recs = [], [], []
            for k, mode in enumerate(REC):
                r = self.rec(REC[mode])
                rect = [LEFT, TOP - (k + 1) * ROW, WIDE, ROW]
                ax = self.fig.add_axes(rect)
                x0, x1 = r.xe[0] - 16, r.x0[2] + r.length[2] + 3
                y0 = -1.0
                views.append(View(ax, r, (x0, x1), (y0, y0 + (x1 - x0) * rect[3] * 1080 / (rect[2] * 1920)), person=1.0, lw=1.2))
                axes.append(ax)
                recs.append(r)
            return {"axes": axes, "views": views, "recs": recs}
        st = self.stage("compare", build)
        for k, (mode, v, r) in enumerate(zip(REC, st["views"], st["recs"])):
            tt = min(t_sim, r.duration - 0.6)
            v.update(tt)
            s = r.series[min(int(tt), len(r.series) - 1)]
            y = (TOP - (k + 0.5) * ROW) * 1080
            self.text(30, y + 26, NAMES[mode], 30, MODE_COL[mode], ha="left", weight="bold")
            done = int(s[6]) if t_sim < r.duration - 1 else r.n_pass
            self.text(30, y - 24, f"改札を出た {done:3d} 人", 26, INK, ha="left")
        self.text(1880, 1040, clock(t_sim), 30, INK, ha="right")
        self.head(f"同じ {st['recs'][0].n_pass} 人が降りて、改札を出るまで")

    def chart(self, key: str, draw, rect=(0.17, 0.27, 0.62, 0.58)) -> None:
        """グラフの舞台。draw(ax) は 1 回だけ呼ぶ。"""
        def build():
            ax = self.fig.add_axes(list(rect))
            draw(ax)
            return {"axes": [ax]}
        self.stage(f"chart:{key}", build)

    # ------------------------------------------------------------ 場面

    def opening(self, t, cues, T):
        self.compare(20 + t * 9.0)

    def station(self, t, cues, T):
        r = self.play("1_walk_right", 2 + t * 5.0, "wide")
        self.head("お題: ホームから改札まで")
        ax = self.stages["anim:1_walk_right:wide"]["axes"][0]
        tr = ax.transData + self.ov.transData.inverted()
        marks = [(f"B4 ホーム  電車 1 本から {self.d.n} 人が降りる", 20.0, r.width[0], 0.0, 0.0, 4.0),
                 ("B4→B3(高さ 6 m)  エスカレーター 1 基 + 階段", r.xe[0] + 4, 0.0, 3.0, -8.0, -9.0),
                 ("B3→B2(高さ 12 m)  上りエスカレーター 2 基(片方は高速)", r.xe[1] + 6, r.width[1], r.z[1] + 5.0, -70.0, 7.0),
                 ("B2 改札(6 台)", r.x0[2] + 10, 0.0, r.z[2], -6.0, -7.0)]
        for k, (s, x, y, z, dx, dy) in enumerate(marks):
            if t >= cues[min(k, len(cues) - 1)] - 0.2:
                px, py = proj(x, y, z)
                X, Y = tr.transform((float(px) + dx, float(py) + dy))
                self.text(X, Y, s, 28, INK, ha="left", box="#ffffff")

    def four(self, t, cues, T):
        self.compare(15 + t * 6.0)

    def result(self, t, cues, T):
        d = self.d

        def draw(ax):
            for k, mode in enumerate(NAMES):
                r = d.basic[mode]
                y = 3 - k
                ax.plot([r["q02_s"], r["q98_s"]], [y, y], color=MODE_COL[mode], lw=5, solid_capstyle="butt")
                ax.barh(y, r["q84_s"] - r["q16_s"], 0.5, left=r["q16_s"], color=MODE_COL[mode])
                ax.plot([r["q50_s"]] * 2, [y - 0.25, y + 0.25], color="white", lw=5)
                ax.text(r["q50_s"], y + 0.36, f"{r['q50_s']:.0f} 秒", ha="center", fontsize=22, color=INK, weight="bold")
                ax.text(r["q98_s"] + 6, y, f"{r['q98_s']:.0f} 秒", ha="left", va="center", fontsize=18, color=GREY)
            ax.set_yticks([3, 2, 1, 0], list(NAMES.values()), fontsize=24)
            ax.set_xlabel("ドアが開いてから、改札を出るまで [秒]", fontsize=20)
            ax.tick_params(axis="x", labelsize=18)
            ax.set_xlim(0, max(r["q98_s"] for r in d.basic.values()) * 1.12)
            ax.set_ylim(-0.6, 3.75)
            ax.grid(axis="x", alpha=0.3)
            ax.set_facecolor(PAPER)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.chart("result", draw)
        self.head(f"結果: {d.n} 人が改札を出るまで", "各 10 回の計算の平均")
        self.text(330, 160, "白い線 = 真ん中の人(中央値)   箱 = −1σ〜+1σ の人   細い線 = −2σ〜+2σ の人(出た順に並べたときの順位)", 21, GREY, ha="left")

    def why(self, t, cues, T):
        d = self.d
        mode = "walk_right" if t < cues[2] else "stand_both"
        self.play(REC[mode], 60 + (t if mode == "walk_right" else t - cues[2]) * 3.0, "close", hud=False)
        self.head("なぜ? エスカレーター 1 基が 1 分に運ぶ人数", "いま見えているのは " + NAMES[mode])
        f1, f2 = d.flow["walk_right"], d.flow["stand_both"]
        self.rect(1180, 700, 700, 250, "#ffffff", alpha=0.93, r=18)
        self.text(1210, 905, "① 片側を空けて歩く", 28, MODE_COL["walk_right"], ha="left", weight="bold")
        self.text(1210, 858, f"立つ列 {f1[0]:.0f} 人 + 歩く列 {f1[1]:.0f} 人 = {f1[0] + f1[1]:.0f} 人", 30, INK, ha="left", weight="bold")
        if t >= cues[2]:
            self.text(1210, 795, "② 両側とも立つ", 28, MODE_COL["stand_both"], ha="left", weight="bold")
            self.text(1210, 748, f"立つ列 2 本 = {f2[0]:.0f} 人", 30, INK, ha="left", weight="bold")

    def flip(self, t, cues, T):
        d = self.d

        def draw(ax):
            for mode in ("walk_right", "stand_both"):
                rs = [r for r in d.share if r["mode"] == mode]
                ax.plot([r["value"] * 100 for r in rs], [r["q50_s"] for r in rs], "-o", color=MODE_COL[mode], lw=4, ms=10, label=NAMES[mode])
            ax.axvline(35, color=GREY, lw=1.5, ls="--")
            ax.text(36, ax.get_ylim()[1], "東京の実測 35%", fontsize=18, color=GREY, va="top")
            ax.set_xlabel("空いているときに、エスカレーターを歩く人の割合 [%]", fontsize=20)
            ax.set_ylabel("真ん中の人が改札を出るまで [秒]", fontsize=20)
            ax.tick_params(labelsize=18)
            ax.legend(fontsize=22, loc="upper right", frameon=False)
            ax.grid(alpha=0.3)
            ax.set_facecolor(PAPER)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.chart("flip", draw, rect=(0.08, 0.27, 0.52, 0.58))
        self.head("ただし、結論は乗り方しだいで入れ替わる")
        if t >= cues[2]:
            self.rect(1190, 520, 660, 190, "#ffffff", alpha=0.95, r=18)
            self.text(1215, 668, "②で、前の人のすぐ後ろの段に詰めると", 24, INK, ha="left")
            self.text(1215, 610, f"真ん中の人 {d.basic['stand_both']['q50_s']:.0f} 秒 → {d.pack['q50_s']:.0f} 秒", 32, MODE_COL["stand_both"], ha="left", weight="bold")
            self.text(1215, 556, f"(① は {d.basic['walk_right']['q50_s']:.0f} 秒)", 24, GREY, ha="left")

    def _figure(self, x, y, h, color=INK, cane=False, lw=3.0):
        """説明用の小さな棒人間(計算の結果ではない、イメージの絵)。x, y は足もと、h は身長 [px]。"""
        self.line([x, x], [y + 0.45 * h, y + 0.8 * h], color, lw)
        self.line([x, x - 0.1 * h], [y + 0.45 * h, y], color, lw)
        self.line([x, x + 0.1 * h], [y + 0.45 * h, y], color, lw)
        self.ov.add_patch(c := plt.Circle((x, y + 0.9 * h), 0.1 * h, fc=color, zorder=16))
        self.tmp.append(c)
        if cane:
            self.line([x, x + 0.2 * h], [y + 0.72 * h, y + 0.45 * h], color, lw)
            self.line([x + 0.2 * h, x + 0.2 * h], [y + 0.45 * h, y], "#8a5a2b", lw)

    def safety(self, t, cues, T):
        """1 日 50 万人ぶんの、つまずく人と怪我の見込み。右に、計算の記録から ① と ② のエスカレーターの様子を流す。"""
        d = self.d

        def build():
            axes, views = [], []
            for k, mode in enumerate(("walk_right", "stand_both")):
                r = self.rec(REC[mode])
                rect = [0.605, 0.675 - k * 0.245, 0.385, 0.23]
                ax = self.fig.add_axes(rect)
                ax.set_facecolor("#eef2ef")
                x0, span = r.xe[0] - 4.0, 26.0
                y0 = KX * x0 + 0.6
                views.append(View(ax, r, (x0, x0 + span), (y0, y0 + span * rect[3] * 1080 / (rect[2] * 1920)), person=1.0, lw=1.7))
                axes.append(ax)
            return {"axes": axes, "views": views}
        st = self.stage("safety", build)
        for v in st["views"]:
            v.update(50 + t * 2.5)
        self.text(1175, 968, "① 歩く人(赤)が、立つ人(青)の横を上る", 24, MODE_COL["walk_right"], ha="left", weight="bold", box="#ffffff")
        self.text(1175, 703, "② 全員が立つ", 24, MODE_COL["stand_both"], ha="left", weight="bold", box="#ffffff")
        self.text(1890, 462, "計算の記録から(B4→B3 の乗り口、2.5 倍速)", 18, GREY, ha="right")

        self.head(f"安全: 1 日 {d.N // 10000} 万人が通ると、何人がつまずくか", "乗り方の内訳からの見込み")
        for x, h in [(90, "乗り方"), (420, "真ん中の人"), (560, "つまずく・転ぶ人(1 日)"), (930, "救急搬送級の怪我(1 年)")]:
            self.text(x, 925, h, 21, GREY, ha="left")
        top = max(v[0] for v in d.risk.values())
        grow = min(1.0, max(0.0, (t - cues[2]) / 1.2))
        grow = grow * grow * (3 - 2 * grow)                    # 棒と数字は、なめらかに伸びる
        for k, mode in enumerate(NAMES):
            y = 850 - k * 96
            f, h = d.risk[mode]
            self.line([80, 1130], [y + 50, y + 50], "#b8c0bb", 1.2)
            self.text(90, y, NAMES[mode], 30, MODE_COL[mode], ha="left", weight="bold")
            self.text(420, y, f"{d.basic[mode]['q50_s']:.0f} 秒", 30, INK, ha="left")
            if grow > 0:
                self.rect(560, y - 24, max(2.0, 215 * f / top * grow), 48, MODE_COL[mode], alpha=0.85)
                self.text(570 + 215 * f / top * grow, y, f"{f * grow:,.0f} 人", 30, INK, ha="left", weight="bold")
            if t >= cues[3] - 0.2:
                up = min(1.0, max(0.0, (t - cues[3] + 0.2) / 1.0))
                self.text(930, y, f"{h * 365 * up:,.0f} 人", 30, INK, ha="left", weight="bold")
        ra, rb = d.risk["walk_right"], d.risk["stand_both"]
        if t >= cues[4] - 0.2:
            self.rect(80, 300, 1500, 120, "#ffffff", alpha=0.95, r=18)
            dt = d.basic["stand_both"]["q50_s"] - d.basic["walk_right"]["q50_s"]
            self.text(110, 385, f"① は {dt:.0f} 秒早い。その代わり、つまずく人が 1 日 {ra[0] - rb[0]:,.0f} 人増える", 36, RED, ha="left", weight="bold")
            self.text(110, 330, "多少の早さより、立ち止まって乗るほうが大事", 34, INK, ha="left", weight="bold")
        if t >= cues[5] - 0.2:          # 計算には入れていない、乗る人の事情
            self.rect(80, 168, 1500, 116, "#ffffff", alpha=0.95, r=18)
            self.text(110, 250, "駅には、お子様連れの人、足の不自由な人もいる", 34, INK, ha="left", weight="bold")
            self.text(110, 198, "手をつないで並びたい人、片側の手すりにしかつかまれない人は、片側空けだと乗りにくい(計算には入れていない)", 22, GREY, ha="left")
            u = min(1.0, (t - cues[5] + 0.2) / 0.8)
            sway = 2.0 * np.sin(t * 2.2)
            self._figure(1300, 182, 88 * u, "#3b7dd8")                      # 親子(手をつなぐ)
            self._figure(1350, 182, 52 * u, "#e07b39")
            self.line([1300, 1350], [182 + 55 * u + sway, 182 + 36 * u + sway], INK, 2.5)
            self._figure(1450, 182, 86 * u, "#5a8f4e", cane=True)           # 杖の人
            self.text(1560, 182, "イメージ", 16, GREY, ha="right")
        notes = ["つまずく確率: エスカレーター全体で約 0.2%(東京都の観測)。歩く人は立つ人の 4 倍、階段は 2 倍と置いた(仮定)",
                 "怪我: 都内の救急搬送(2023 年、約 1,400 人。大半が転倒・転落)に桁を合わせた目安。大江戸線の乗車人員は 1 日 約 92 万人(2025 年度)"]
        if t >= cues[6] - 0.2:
            notes.insert(0, f"歩く人も立つ人と同じつまずきやすさと置くと、① {d.risk_same['walk_right']:,.0f} 人、② {d.risk_same['stand_both']:,.0f} 人で、差はなくなる")
        for k, row in enumerate(notes):
            self.text(90, 136 - k * 36, row, 22, RED if (k == 0 and len(notes) == 3) else GREY, ha="left")

    def method(self, t, cues, T):
        """計算の方法(学会発表風のスライド)。"""
        d = self.d
        self.hide_stages()
        self.rect(0, 0, 1920, 1080, "#161a1f", z=1)
        self.rect(64, 184, 1412, 812, "#000000", z=2)
        self.rect(70, 190, 1400, 800, "#f6f4ec", z=3)
        self.rect(70, 944, 1400, 46, CONF_GREEN, z=4)
        self.text(96, 967, CONFERENCE, 24, "#ffffff", ha="left")
        page = 0 if t < cues[3] else 1
        self.text(1444, 967, f"{page + 1} / 2", 22, "#ffffff", ha="right")
        if page == 0:
            self.text(120, 892, "方法: 格子の上を人が歩くモデル", 44, CONF_GREEN, ha="left", weight="bold")
            g0x, g0y, s = 130, 420, 34            # 格子の絵: 床の 1 マスに 1 人
            for i in range(9):
                for j in range(8):
                    self.rect(g0x + i * s, g0y + j * s, s, s, "#ffffff", ec="#b9b3a0", lw=1.0, z=5)
            rng = np.random.default_rng(4)
            for i, j in {(int(a), int(b)) for a, b in rng.integers(0, 8, (20, 2))}:
                self.ov.add_patch(c := plt.Circle((g0x + (i + 0.5) * s, g0y + (j + 0.5) * s), s * 0.33, fc=COL["stand"], zorder=6))
                self.tmp.append(c)
            self.text(g0x + 4.5 * s, g0y - 30, "床: 1 マス 0.4 m に 1 人", 24, INK)
            e0x, e0y = 560, 420                    # エスカレーターの絵: 列 × 段
            for lane, col in ((0, COL["stand"]), (1, COL["walk"])):
                for k in range(11):
                    self.rect(e0x + lane * s, e0y + k * s * 0.75, s, s * 0.75, "#dfe6ee" if lane == 0 else "#f3e3de", ec="#8f9aa6", lw=1.0, z=5)
                    if (k % 2 == 0 and lane == 0) or (lane == 1 and k in (0, 3, 5, 8)):
                        self.ov.add_patch(c := plt.Circle((e0x + (lane + 0.5) * s, e0y + (k + 0.5) * s * 0.75), s * 0.3, fc=col, zorder=6))
                        self.tmp.append(c)
            self.text(e0x + s, e0y - 30, "エスカレーター: 列 × 段", 24, INK)
            self.text(e0x + s, e0y - 66, "青 = 立つ(1 段おき)  赤 = 歩く", 20, GREY)
            for k, row in enumerate(["・人は、目的地に近づく向きの空いたマスへ進む", "・エスカレーターは、一定の時間ごとに全員を 1 段送る", "・歩く人は、前の 2 段が空いていれば自分の速さで上る",
                                     "・乗り口の手前で、行列の長さと「上るしんどさ」から", "　立つ・歩く・階段を選ぶ(空いていれば 35% が歩く)"]):
                if t >= cues[min(1 + k // 2, 2)] - 0.2 or k < 2:
                    self.text(700, 800 - k * 62, row, 24, INK, ha="left")
        else:
            self.text(120, 892, "モデルの確認と、前提", 44, CONF_GREEN, ha="left", weight="bold")
            v = {r["check"][:14]: r for r in d.val}
            rows = [("全部の段に 2 人ずつ", f"{float(d.val[0]['model']):.0f} 人/分", "公称 150 人/分(9,000 人/時)"),
                    ("1 段おき", f"{float(d.val[1]['model']):.0f} 人/分", "理論値 75 人/分"),
                    ("ロンドンの駅・両側立ち", f"{float(d.val[2]['model']):.0f} 人/分", "実測 151 人/分(これで調整)"),
                    ("同・片側空け(歩く人 10%)", f"{float(d.val[4]['model']):.0f} 人/分", "実測 115 人/分"),
                    ("階段 2 列", f"{float(d.val[5]['model']):.0f} 人/分", "文献から約 67 人/分")]
            self.text(130, 815, "確かめたこと", 24, GREY, ha="left")
            self.text(640, 815, "計算", 24, GREY, ha="left")
            self.text(860, 815, "参考", 24, GREY, ha="left")
            for k, (a, b, c_) in enumerate(rows):
                y = 760 - k * 58
                self.line([120, 1420], [y + 30, y + 30], "#c9c3b0", 1.0)
                self.text(130, y, a, 27, INK, ha="left")
                self.text(640, y, b, 27, CONF_GREEN, ha="left", weight="bold")
                self.text(860, y, c_, 25, INK, ha="left")
            for k, row in enumerate(["前提: 駅は架空で、寸法は仮定。降りる客だけを計算(乗る客・乗り換えは無し)", "乗り方は東京の通勤時間帯の観察(立つ列も歩く列も 1 段おき)に合わせた",
                                     "歩く人の割合はモデルでは決められない。35% は首都圏の駅の実測の値"]):
                self.text(130, 410 - k * 52, row, 24, INK if k else RED, ha="left")

    def lessdown(self, t, cues, T):
        d = self.d
        self.play("5_less_down", 60 + t * 4.0, "upper")
        self.head("⑤ 下りを 1 列に減らして、上りを 1 列増やす")
        a, b = d.lay[("less_down", "walk_right")], d.basic["walk_right"]
        if t >= cues[1]:
            self.rect(60, 760, 760, 190, "#ffffff", alpha=0.94, r=18)
            self.text(90, 905, "真ん中の人が改札を出るまで", 26, GREY, ha="left")
            self.text(90, 845, f"{b['q50_s']:.0f} 秒 → {a['q50_s']:.0f} 秒({a['q50_s'] - b['q50_s']:+.0f} 秒)", 40, INK, ha="left", weight="bold")
            self.text(90, 790, "詰まっているのは下の B4→B3。上を増やしても変わらない", 24, RED, ha="left")

    def through(self, t, cues, T):
        d = self.d
        self.play("6_through", 30 + t * 4.0, "close")
        self.head("⑥ ホームの床から、動く床でつなぐ")
        a, b = d.lay[("through", "walk_right")], d.basic["walk_right"]
        if t >= cues[1]:
            self.rect(1080, 760, 800, 190, "#ffffff", alpha=0.94, r=18)
            self.text(1110, 905, "真ん中の人が改札を出るまで", 26, GREY, ha="left")
            self.text(1110, 845, f"{b['q50_s']:.0f} 秒 → {a['q50_s']:.0f} 秒({a['q50_s'] - b['q50_s']:+.0f} 秒)", 40, INK, ha="left", weight="bold")
            self.text(1110, 790, "動く床は時速 1.8 km。歩く(時速 約 4.8 km)より遅い", 24, RED, ha="left")
        if t >= cues[3]:
            w = d.wait[("through", 16)]
            self.rect(1080, 560, 800, 170, "#ffffff", alpha=0.94, r=18)
            self.text(1110, 688, "電車を待つ列(ドアごとに 16 人)が動く床に届くと", 25, GREY, ha="left")
            self.text(1110, 628, f"{w['carried']:.0f} 人が、上まで運ばれる", 40, COL["carried"], ha="left", weight="bold")
            self.text(1110, 582, "桃色の人 = 運ばれた、電車待ちの人", 22, INK, ha="left")

    def others(self, t, cues, T):
        d = self.d
        items = [("less_down", "⑤ 下りを 1 列減らし、上りを 1 列増やす"), ("reverse", "下りを上りに切り替える"), ("esc_for_stairs", "B4→B3 の階段もエスカレーターに"), ("fast40", "全部を毎分 40 m に"),
                 ("wide", "3 人幅にする"), ("fast45", "全部を毎分 45 m に"), ("through", "⑥ 動く床でつなぐ")]

        def draw(ax):
            base = d.basic["walk_right"]["q50_s"]
            vals = [d.lay[(k, "walk_right")]["q50_s"] - base for k, _ in items]
            order = np.argsort(vals)
            for y, i in enumerate(order[::-1]):
                col = "#3b8f5a" if vals[i] < 0 else RED
                ax.barh(y, vals[i], 0.62, color=col)
                ax.text(vals[i] + (1.2 if vals[i] >= 0 else -1.2), y, f"{vals[i]:+.0f} 秒", va="center", ha="left" if vals[i] >= 0 else "right", fontsize=22, weight="bold", color=col)
            ax.set_yticks(range(len(items)), [items[i][1] for i in order[::-1]], fontsize=22)
            ax.axvline(0, color=INK, lw=1.5)
            ax.set_xlabel("真ん中の人が改札を出るまでの時間の変化 [秒](乗り方は ①)", fontsize=20)
            ax.tick_params(axis="x", labelsize=18)
            ax.set_xlim(min(vals) - 12, max(vals) + 12)
            ax.grid(axis="x", alpha=0.3)
            ax.set_facecolor(PAPER)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.chart("others", draw, rect=(0.27, 0.27, 0.52, 0.58))
        self.head("設備を変える案: 効くのはどれ?", f"{d.n} 人、各 10 回の平均")

    def odd(self, t, cues, T):
        """斬新な案: 二段カタパルト + ケーブルのリフト(1 つの駅として計算)。"""
        d = self.d
        o = d.combo
        if t < cues[3]:
            self.play("catapult_cable", 30 + t * 1.2, "close")
        else:
            self.play("catapult_cable", 70 + (t - cues[3]) * 2.5, "both")
        self.head("斬新な案: 二段カタパルト + ケーブルのリフト")
        if cues[1] - 0.2 <= t < cues[3]:
            self.rect(60, 760, 860, 190, "#ffffff", alpha=0.94, r=18)
            self.text(90, 905, f"1 段目: 打ち出し 時速 {o['launch1_kmh']:.0f} km、着地 時速 {o['land1_kmh']:.0f} km", 28, INK, ha="left", weight="bold")
            self.text(90, 852, f"2 段目: 打ち出し 時速 {o['launch2_kmh']:.0f} km、着地 時速 {o['land2_kmh']:.0f} km", 28, INK, ha="left", weight="bold")
            self.text(90, 798, f"加速は {o['stroke_g1']:.0f} G と {o['stroke_g2']:.0f} G(2 m で加速。空気抵抗は無視。放物線のてっぺんで着く)", 22, GREY, ha="left")
        if cues[2] - 0.2 <= t < cues[3]:
            self.rect(60, 610, 860, 120, "#ffffff", alpha=0.94, r=18)
            self.text(90, 690, f"リフト: {o['hang1_s']:.0f} 秒と {o['hang2_s']:.0f} 秒、手でぶら下がる", 28, INK, ha="left", weight="bold")
            self.text(90, 640, "運ぶ能力は、立って乗るエスカレーターと同じと置いた。青 = ぶら下がる人、紫 = カタパルトの人、赤 = 転んだ人", 20, GREY, ha="left")
        if t >= cues[3]:
            self.rect(60, 395, 900, 150, "#ffffff", alpha=0.95, r=18)
            self.text(90, 500, f"真ん中の人 {o['q50_s']:.0f} 秒(① は {d.basic['walk_right']['q50_s']:.0f} 秒)", 32, INK, ha="left", weight="bold")
            self.text(90, 440, f"1 日 {d.N // 10000} 万人なら、怪我は 1 日 {d.combo_risk[1]:,.0f} 人", 36, RED, ha="left", weight="bold")

    def appeal(self, t, cues, T):
        """いちばん伝えたいこと。後ろに ② 両側立ちの様子(計算の記録)を流し、大きな字は frame() が帯で出す。"""
        self.play(REC["stand_both"], 70 + t * 2.5, "close", hud=False)
        self.head("駅は、みんなが使う場所", "後ろの絵: ② 両側とも立つ(計算の記録)")
        if t >= cues[3] - 0.2:
            self.rect(60, 842, 1180, 100, "#ffffff", alpha=0.95, r=16)
            self.text(90, 912, "都内のエスカレーターの事故で救急搬送される人: 約 1,400 人(2023 年)", 28, INK, ha="left", weight="bold")
            self.text(90, 868, "その 6〜7 割が 65 歳以上(東京都の協議会の資料)", 28, RED, ha="left", weight="bold")

    def summary(self, t, cues, T):
        d = self.d
        self.hide_stages()
        self.head("まとめ")
        b = d.basic
        ra, rb = d.risk["walk_right"], d.risk["stand_both"]
        rows = [(f"東京の乗り方では、① 片側空けが ② 両側立ちより {b['stand_both']['q50_s'] - b['walk_right']['q50_s']:.0f} 秒早い", f"真ん中の人 {b['walk_right']['q50_s']:.0f} 秒 と {b['stand_both']['q50_s']:.0f} 秒。歩く人が少ない・詰めて立つ、なら ② が逆転"),
                (f"でも、つまずく人は 1 日 {ra[0]:,.0f} 人 と {rb[0]:,.0f} 人。立ち止まって乗るのが大事", f"1 日 {d.N // 10000} 万人で、歩く人は立つ人の 4 倍つまずきやすいと置いた場合。お子様連れ・足の不自由な人も乗りやすい"),
                ("詰まっている所(B4→B3)を増やす・速くする案だけが効く", "⑤ 上の階の上りを増やしてもほぼ効かず、⑥ 動く床は遅くなり、待つ人を運んでしまう"),
                ("駅はみんなが使う場所。早さより、みんなが安全に使えることが大事", "高齢化が進むほど、もっと大事になる"),
                (f"カタパルトとリフトにすると、1 日 {d.combo_risk[1]:,.0f} 人が怪我をする", "エスカレーターは、よくできている")]
        for k, (a, sub) in enumerate(rows):
            if t >= cues[min(k, len(cues) - 1)] - 0.2:
                y = 930 - k * 128
                self.rect(70, y - 55, 1500, 112, "#ffffff", alpha=0.9, r=16)
                self.text(100, y + 20, f"{k + 1}. {a}", 30, RED if k == 3 else INK, ha="left", weight="bold")
                self.text(140, y - 26, sub, 23, GREY, ha="left")
        if t >= cues[-1] - 0.2:
            for k, row in enumerate(["限界: 駅は架空で寸法は仮定。降りる客だけの計算。安全は「怪我率」の置き値で見ただけ。", "転ぶ確率は、エスカレーターのつまずき(約 0.2%、東京都の観測)以外は仮定。",
                                     f"{d.video['bgm']['credit']}   {d.video['narration']['credit']}   {d.video['character']['credit']}"]):
                self.text(80, 300 - k * 42, row, 22, GREY, ha="left")

    # ------------------------------------------------------------ 1 フレーム

    def frame(self, sc, t, index):
        for a in self.tmp:
            a.remove()
        self.tmp = []
        i = self.prod.line_at(sc, t)
        ln = sc.lines[i] if i >= 0 else None
        getattr(self, sc.name)(t, sc.cues, sc.length)
        ch = self.d.video.get("character") or {}
        path = self.prod.narrator_frame(index)
        if path is not None:
            box = OffsetImage(plt.imread(path), zoom=72 / 100 * ch["scale_3d"], resample=True)
            ab = AnnotationBbox(box, (ch["x_3d"], -0.01), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=30)
            self.ov.add_artist(ab)
            self.tmp.append(ab)
        if ln and ln.telop:
            if sc.name in ("opening", "appeal"):
                self.band(ln.telop, y=560 if sc.name == "opening" else 470, px=ln.size + 14, x=960 if sc.name == "opening" else 860, bg=RED if ln.color else INK)
            else:
                self.band(ln.telop, px=ln.size)
        return self.fig


# ------------------------------------------------------------------ セリフ

def build_scenes(show: Show) -> list[Scene]:
    d = show.d
    b, n = d.basic, d.n
    w, s2, s3, s4 = b["walk_right"], b["stand_both"], b["walk_both"], b["stairs_only"]
    f1, f2 = d.flow["walk_right"], d.flow["stand_both"]
    lay = d.lay
    sl, th = lay[("less_down", "walk_right")], lay[("through", "walk_right")]
    cat = d.combo
    wt = d.wait[("through", 16)]
    low = min((r for r in d.share if r["mode"] == "walk_right"), key=lambda r: r["value"])
    low2 = next(r for r in d.share if r["mode"] == "stand_both" and r["value"] == low["value"])
    tr0, tr90 = d.trains[("walk_right", 0)], d.trains[("walk_right", 90)]
    scenes: list[Scene] = []

    def add(name, title, note, lines, **kw):
        scenes.append(Scene(name, title, note, lines, getattr(show, name), **kw))

    add("opening", "ダイジェスト", "4 つの乗り方を並べたアニメーションに、大きな字を重ねる", [
        Line("エスカレーター、歩く? 止まる?", "エスカレーターは、歩くべきか、止まるべきか。", "think", "smile", hold=3.2),
        Line(f"{n} 人が降りる駅で計算", f"地下鉄の駅に{n}人が降りてくる場面を、シミュレーションで計算してみたのだ。", "point", "smile"),
        Line(f"片側空けのほうが {s2['q50_s'] - w['q50_s']:.0f} 秒早い。でも…", f"先に結論。東京の通勤時間帯の乗り方だと、片側を空けて歩かせるほうが、{s2['q50_s'] - w['q50_s']:.0f}秒早かったのだ。", "idea", "smile"),
        Line("つまずく人は、ほぼ倍。立ち止まるのが大事", "でも、つまずく人は、ほぼ倍になる。多少の早さより、立ち止まって乗るのが大事、という話なのだ。", "point", "trouble", color="red"),
        Line("動く床・カタパルト・リフトも試した", "動く床や、カタパルトや、ぶら下がるリフトも試したのだ。", "cheer", "star"),
    ], lead=0.4)
    add("station", "お題", "駅の全体を見せ、階と設備に名前を付けていく", [
        Line("地下 4 階のホームに電車が着く", f"舞台は架空の地下鉄の駅。地下4階のホームに電車が着いて、{n}人が降りるのだ。", "point", "smile"),
        Line("B4→B3: エスカレーター 1 基と階段", "地下3階へは、2人乗りのエスカレーターが1基と、2人が並べる階段。", "idle", "smile"),
        Line("B3→B2: 上りエスカレーター 2 基", "そこから地下2階へは、上りのエスカレーターが2基。片方は高速なのだ。", "idle", "smile"),
        Line("改札を出るまでの時間を比べる", "全員が改札を出るまでの時間を、乗り方を変えて比べるのだ。", "idea", "smile"),
    ])
    add("four", "4 つの乗り方", "① 〜 ④ を 2 × 2 に並べて同時に動かす", [
        Line("① 片側を空けて、右を歩く", "1番。左に立って、右を歩く。いつものやり方なのだ。", "point", "smile"),
        Line("② 両側とも立つ", "2番。両側とも立ち止まる。", "idle", "smile"),
        Line("③ 両側とも歩く", "3番。両側とも歩く。", "idle", "smile"),
        Line("④ エスカレーターをやめて全部階段", "4番。エスカレーターをやめて、全部階段にする。", "shrug", "trouble"),
        Line("色は乗り方(青 = 立つ、赤 = 歩く、緑 = 階段)", "青は立つ人、赤は歩く人、緑は階段を選んだ人なのだ。", "idle", "smile", hold=4.0),
    ])
    add("result", "結果", "出た順に並べたときの、中央値・±1σ・±2σ の人の時間", [
        Line("出た順に並べて、真ん中の人で比べる", "結果なのだ。改札を出た順に全員を並べて、真ん中の人が出るまでの時間で比べる。", "point", "smile"),
        Line(f"① {w['q50_s']:.0f} 秒、② {s2['q50_s']:.0f} 秒", f"片側空けは{w['q50_s']:.0f}秒。両側立ちは{s2['q50_s']:.0f}秒。片側空けのほうが{s2['q50_s'] - w['q50_s']:.0f}秒早いのだ。", "idea", "joy"),
        Line(f"③ 両側歩きが最速の {s3['q50_s']:.0f} 秒", f"いちばん早いのは両側とも歩く場合で、{s3['q50_s']:.0f}秒。ただし全員が平均{s3['climbed_m']:.0f}メートルぶんを自分の足で上るのだ。", "surprise", "surprise"),
        Line(f"④ 全部階段は最下位の {s4['q50_s']:.0f} 秒", f"全部階段は{s4['q50_s']:.0f}秒で最下位。しかも全員が18メートルを上る。", "shrug", "trouble"),
        Line("遅いほうの人(+2σ)でも順位は同じ", f"遅いほうの人で見ても、順位は同じなのだ。片側空けは{w['q98_s']:.0f}秒、両側立ちは{s2['q98_s']:.0f}秒。", "idle", "smile"),
    ])
    add("why", "なぜ片側空けが早いのか", "乗り口の拡大。① と ② の、1 分に運ぶ人数", [
        Line("東京では、立つ人は 1 段おきに乗る", "なぜなのか。東京の通勤時間帯では、立つ人はだいたい1段おきに乗るのだ。", "think", "smile"),
        Line(f"① 立つ列 {f1[0]:.0f} 人 + 歩く列 {f1[1]:.0f} 人", f"片側空けだと、1分に、立つ列が{f1[0]:.0f}人、歩く列が{f1[1]:.0f}人を運ぶ。歩く列は途切れずに流れるからなのだ。", "point", "smile"),
        Line(f"② 立つ列 2 本で {f2[0]:.0f} 人", f"両側立ちだと、立つ列が2本で{f2[0]:.0f}人。歩く列1本ぶんに届かないのだ。", "idea", "smile", hold=5.0),
    ])
    add("flip", "結論が入れ替わる条件", "歩く人の割合を変えたグラフ。詰めて乗る場合の数値", [
        Line("歩く人が少ないと、逆転する", "ただし、この結論は乗り方しだいで入れ替わるのだ。", "think", "jito"),
        Line(f"歩く人 {low['value'] * 100:.0f}% なら ① {low['q50_s']:.0f} 秒、② {low2['q50_s']:.0f} 秒", f"歩く人が{low['value'] * 100:.0f}パーセントしかいないと、片側空けは{low['q50_s']:.0f}秒、両側立ちは{low2['q50_s']:.0f}秒。両側立ちのほうが早いのだ。", "point", "surprise"),
        Line(f"詰めて立てば ② は {d.pack['q50_s']:.0f} 秒", f"それから、立つ人が前の人のすぐ後ろに詰めて乗れば、両側立ちは{d.pack['q50_s']:.0f}秒まで縮んで、片側空けを逆転する。", "idea", "smile"),
        Line("ロンドンの実験は「詰めて立ち、歩く人が少ない」条件", "ロンドンの駅で両側立ちが3割多く運べた、という実験は、この条件に近かったのだ。", "idle", "smile"),
    ])
    ra, rb = d.risk["walk_right"], d.risk["stand_both"]
    add("safety", "安全: つまずく人と怪我", "4 つの乗り方の表。真ん中の人の時間、1 日につまずく人、1 年の怪我", [
        Line("", f"早さの次は、安全なのだ。大江戸線には、1日に約92万人が乗る。ここでは、1日に{d.N // 10000}万人が、この駅と同じ道のりを通るとして、つまずいたり転んだりする人を数えるのだ。", "point", "smile"),
        Line("", "東京都の観測では、エスカレーターでつまずく人は、およそ500人に1人。歩く人は、立つ人の4倍つまずきやすい、と置いてみる。ここは仮定なのだ。", "think", "smile"),
        Line("", f"すると、片側空けでは、1日に{ra[0]:,.0f}人がつまずく。両側立ちなら{rb[0]:,.0f}人。ほぼ半分なのだ。", "surprise", "surprise"),
        Line("", f"救急車で運ばれるほどの怪我は、片側空けで年に{ra[1] * 365:.0f}人、両側立ちで{rb[1] * 365:.0f}人、という見込みになった。", "idle", "trouble"),
        Line("", f"片側空けで早くなるのは、真ん中の人で{s2['q50_s'] - w['q50_s']:.0f}秒。その{s2['q50_s'] - w['q50_s']:.0f}秒のために、1日に{ra[0] - rb[0]:,.0f}人が余計につまずく。多少の早さより、立ち止まって乗るほうが大事なのだ。", "idea", "smile", hold=6.0),
        Line("", "それに、駅には、お子様連れの人や、足の不自由な人もいるのだ。子どもと手をつないで並びたい人や、片側の手すりにしかつかまれない人は、片側を空ける乗り方だと、乗りにくい。この計算には入れていないけれど、立ち止まって乗るほうがいい理由の一つなのだ。", "point", "smile", hold=6.0),
        Line("", "ただし、歩く人のつまずきやすさを、立つ人と同じと置くと、この差は消える。歩く人がどれだけ危ないのか、実測が要るところなのだ。", "shrug", "jito", hold=5.0),
    ])
    add("method", "計算の方法(学会発表風)", "スライド 2 枚。格子のモデルと、確認・前提", [
        Line("", "ここで、計算の方法を手短に説明するのだ。", "point", "smile"),
        Line("", "床を40センチのマスに分けて、1マスに1人。人は、目的地に近づく向きの、空いたマスへ進む。エスカレーターは、列と段のマスで、一定の時間ごとに全員を1段送るのだ。", "idle", "smile"),
        Line("", "乗り口の手前で、行列の長さと、自分の足で上るしんどさから、立つか、歩くか、階段かを選ぶ。", "think", "smile"),
        Line("", f"確認として、全部の段に2人ずつ乗せると、公称の輸送能力と同じ、1分に{float(d.val[0]['model']):.0f}人になったのだ。ロンドンの実測や、階段の文献の値とも、おおむね合っている。", "idea", "joy"),
        Line("", "ただし、駅は架空で、寸法は仮定。歩く人の割合も、モデルの外から与えた値なのだ。", "shrug", "trouble"),
    ])
    add("lessdown", "⑤ 下りを減らして上りを増やす", "B3 から上の拡大。上りが 1 列増えた様子と、結果", [
        Line("⑤ 下りを 1 列に減らして、上りを 1 列増やす", "ここからは、設備を変える案。まず、B3から上の、下りのエスカレーターを1列に減らして、空いた1列を上りに回すのだ。", "idea", "star"),
        Line(f"{sl['q50_s'] - w['q50_s']:+.0f} 秒しか変わらない", f"結果は、真ん中の人で{abs(sl['q50_s'] - w['q50_s']):.0f}秒しか縮まらなかったのだ。", "shrug", "trouble"),
        Line("詰まっているのは、下の B4→B3", "詰まっているのは、下の、ホームから上がる所。その先を増やしても、流れてくる人数が変わらないのだ。", "think", "jito", hold=5.0),
    ])
    add("through", "⑥ 動く床", "乗り口の拡大。動く床の上の人と、運ばれる電車待ちの人", [
        Line("⑥ ホームの床から、動く床でつなぐ", "次は、ホームの床を動く歩道にして、エスカレーターとひと続きにする案なのだ。", "idea", "star"),
        Line(f"かえって {th['q50_s'] - w['q50_s']:.0f} 秒遅くなる", f"結果は、かえって{th['q50_s'] - w['q50_s']:.0f}秒遅くなったのだ。動く床は時速1.8キロ。歩いたほうが早い。", "shrug", "trouble"),
        Line("しかも、ホームは電車を待つ場所", "しかも、ホームには、次の電車を待っている人がいるのだ。", "think", "jito"),
        Line(f"待っている {wt['carried']:.0f} 人が、運ばれてしまう", f"待つ列の後ろが動く床に届くと、止まっているのに、{wt['carried']:.0f}人が上まで運ばれてしまった。危ないのだ。", "surprise", "panic", hold=5.0),
    ])
    add("others", "効く案・効かない案", "設備を変える案を、時間の変化で並べた棒グラフ", [
        Line("効くのは、詰まっている所を増やす・速くする案", "ほかの案も並べると、効くのは、詰まっている所を広げる案と、速くする案だったのだ。", "point", "smile"),
        Line(f"毎分 45 m にすると {lay[('fast45', 'walk_right')]['q50_s'] - w['q50_s']:+.0f} 秒", f"エスカレーターを全部、法令の上限の毎分45メートルにすると、{abs(lay[('fast45', 'walk_right')]['q50_s'] - w['q50_s']):.0f}秒縮む。", "idle", "smile"),
        Line(f"電車の到着を 90 秒ずらすと {tr0['q50_s']:.0f} → {tr90['q50_s']:.0f} 秒", f"設備を変えなくても、2本の電車が同時に着くのを90秒ずらすだけで、{tr0['q50_s']:.0f}秒が{tr90['q50_s']:.0f}秒になるのだ。", "idea", "joy"),
    ])
    add("odd", "斬新な案: カタパルトとリフト", "乗り口の拡大をゆっくり見せ、あとから全体。速さと怪我", [
        Line("斬新な案: カタパルトと、ケーブルのリフト", "最後に、斬新な案。エスカレーターをカタパルトに、階段を、ケーブルにぶら下がるリフトに取り替えるのだ。", "cheer", "star"),
        Line(f"二段ジャンプ: 打ち出しは時速 {cat['launch1_kmh']:.0f} km と {cat['launch2_kmh']:.0f} km", f"カタパルトは、着地点にもう1台置いて、二段ジャンプで改札の階まで飛ぶ。打ち出しは、1段目が時速{cat['launch1_kmh']:.0f}キロ、2段目が時速{cat['launch2_kmh']:.0f}キロ。1秒に1人、次々に撃てることにした。ただし、着地のたびに1割が転ぶ。", "surprise", "panic"),
        Line(f"リフトは {cat['hang1_s']:.0f} 秒と {cat['hang2_s']:.0f} 秒、ぶら下がる", f"飛びたくない人は、リフトなのだ。動くケーブルに、{cat['hang1_s']:.0f}秒と{cat['hang2_s']:.0f}秒、手でぶら下がり続ける。手が離れる人も出る。", "think", "jito"),
        Line(f"怪我は 1 日 {d.combo_risk[1]:,.0f} 人", f"結果は、真ん中の人で{cat['q50_s']:.0f}秒。そして、1日{d.N // 10000}万人が使うと、1日に{d.combo_risk[1]:,.0f}人が怪我をする計算になったのだ。飛ぶのも、ぶら下がるのも、棒人間だけにしておくのだ。", "shrug", "pale", hold=7.0),
    ])
    add("appeal", "みんなが安全に使えること", "② 両側立ちの様子を後ろに流し、中央に大きな字", [
        Line("鉄道は、公共交通機関", "最後に、いちばん伝えたいことなのだ。鉄道は、公共交通機関。駅も、ほかの施設のエスカレーターも、いろいろな人が使う場所なのだ。", "point", "smile"),
        Line("急ぐ人も、お子様連れも、足の不自由な人も、お年寄りも", "急いでいる人もいれば、お子様連れの人も、足の不自由な人も、お年寄りもいる。", "idle", "smile"),
        Line("早さより、みんなが安全に使えること", "だから、いちばん大事なのは、少しの早さより、みんなが安全に使えることなのだ。", "idea", "joy", color="red", hold=5.0),
        Line("高齢化が進むほど、もっと大事になる", "都内でエスカレーターの事故で救急車で運ばれる人の、6割から7割は、65歳以上。これから高齢化が進むと、立ち止まって乗ることは、もっと大事になっていくのだ。", "think", "smile", color="red", hold=7.0),
    ])
    add("summary", "まとめ", "結論 4 点、限界、クレジット", [
        Line("", f"まとめなのだ。東京の乗り方なら、片側を空けて歩かせるほうが、真ん中の人で{s2['q50_s'] - w['q50_s']:.0f}秒早い。", "point", "smile"),
        Line("", f"でも、つまずく人は、1日に{ra[0]:,.0f}人と{rb[0]:,.0f}人。多少の早さより、立ち止まって乗るのが大事なのだ。お子様連れの人や、足の不自由な人も、そのほうが乗りやすい。", "idea", "smile"),
        Line("", "設備は、詰まっている所を広げるか、速くする案だけが効く。動く床は、電車を待つ人を運んでしまうのだ。", "idle", "smile"),
        Line("", "そして、駅はみんなが使う場所。早さより、みんなが安全に使えることが大事で、高齢化が進むほど、もっと大事になるのだ。", "point", "joy"),
        Line("", "カタパルトとリフトは、大勢が怪我をする。エスカレーターは、よくできているのだ。", "shrug", "smile"),
        Line("", "駅は架空で、数字は仮定に左右される。とくに、歩く人のつまずきやすさは置いた値なのだ。計算のプログラムは公開しているから、確かめてみてほしいのだ。", "cheer", "joy", hold=6.0),
    ], tail=2.5)
    return scenes


def make_production() -> tuple[Show, Production]:
    show = Show()
    prod = Production(HERE, show.d.video, build_scenes(show), TITLE, key="full", label="本編", out_name="subway_escalator.mp4", script_name="script.md",
                      command="make_video.py")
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
