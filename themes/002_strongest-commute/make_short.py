"""テーマ002の縦型ショート動画(1080×1920)を作る。本編へ誘導するための短い版。

使い方(make_video.py と同じ引数):
    python make_short.py --script        # 台本 script_short.md だけ書き出す
    python make_short.py --preview 45    # 静止画を outputs/preview/ に出すだけ
    python make_short.py                 # outputs/commute_short.mp4

数値はすべてシミュレーション出力から取る。絵の部品は make_video.py のものを使う。
"""

from __future__ import annotations

import argparse
import logging
import math

import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Rectangle

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.show import Line, Production, Scene, add_cli_arguments, run

W, H = 9.0, 16.0
INK, GOLD, RED, GREEN, BLUE, GREY, DARK = mv.INK, mv.GOLD, mv.RED, mv.GREEN, mv.BLUE, mv.GREY, mv.DARK
smooth = mv.smooth
NARRATOR = {"x": 0.5, "scale": 1.0}   # 画面下の中央(右下はショートの操作ボタンに隠れる)
TELOP_Y = 5.75                         # 解説役の頭の上


class Stage:
    def __init__(self):
        self.fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])

    def begin(self, sky=mv.SKY, ground=6.6):
        ax = self.ax
        ax.cla()
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        ax.add_patch(Rectangle((-1, -1), W + 2, H + 2, color=sky, zorder=0))
        if ground:
            ax.add_patch(Rectangle((-1, -1), W + 2, ground + 1, color=mv.GROUND, zorder=1))
        return ax

    def text(self, x, y, s, size=30, color=INK, ha="center", va="center", weight="bold", z=50, stroke=True, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z,
                            path_effects=mv.STROKE if stroke else None, **kw)

    def panel(self, x, y, w, h, color=DARK, alpha=0.75, z=30):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.18", color=color, alpha=alpha, zorder=z, lw=0))


class Short:
    def __init__(self):
        self.d = mv.Data()
        self.st = Stage()
        self.prod = None

    # 0: つかみ(大砲から棒人間が飛ぶ)
    def hook(self, t, c, T):
        d, st = self.d, self.st
        ax = st.begin()
        st.text(4.5, 14.3, "最強の通勤手段", 76, GOLD)
        st.text(4.5, 12.9, "計算で決めてみた", 60, GOLD)
        tip = mv.cannon(ax, 1.3, 6.6, 2.2, 32)
        cyc = (t % 2.6) / 2.6
        if cyc > 0.12:
            p = smooth(0.12, 0.95, cyc)
            x = tip[0] + 5.0 * p
            y = tip[1] + 0.5 * 4 * p * (1 - p) - 0.8 * p
            mv.stick(ax, x, y - 0.6, 0.95, 0.6, arm="up", z=32)
        if 0.10 < cyc < 0.28:
            ax.add_patch(plt.Circle(tuple(tip), 0.6 * (1 - (cyc - 0.10) / 0.18) + 0.12, color=GOLD, alpha=0.8, zorder=30))
        if t >= c[1]:
            names = ["徒歩", "自転車", "電車", "車", "馬", "ヘリコプター", "人間大砲"]
            n = int(len(names) * smooth(c[1], c[1] + 1.5, t)) + 1
            st.text(4.5, 11.7, " ・ ".join(names[:4][:n]), 34, INK)
            if n > 4:
                st.text(4.5, 10.95, " ・ ".join(names[4:n]), 34, INK)

    # 1: 人間大砲の飛距離
    def cannon(self, t, c, T):
        d, st = self.d, self.st
        ax = st.begin(sky="#263039", ground=0)
        v0, shot, n = d.cannon_plan("urban")
        st.text(4.5, 15.0, "人間大砲で通勤できる？", 50, GOLD)
        if t < c[1]:
            v = np.array([float(x["v0_ms"]) for x in d.cannon])
            rng_m, vac = np.array([float(x["range_m"]) for x in d.cannon]), np.array([float(x["vacuum_range_m"]) for x in d.cannon])
            lx = lambda a: 1.0 + (np.log10(a) - 1.3) / (3.9 - 1.3) * 6.6
            ly = lambda a: 7.6 + (np.log10(a) - 1.5) / (7 - 1.5) * 5.6
            show = max(2, int(len(v) * smooth(c[0] + 0.2, c[0] + 2.6, t)))
            ax.plot(lx(v), ly(vac), color=GREY, lw=2.5, ls="--", zorder=5)
            ax.plot(lx(v[:show]), ly(rng_m[:show]), color=RED, lw=7, marker="o", ms=9, zorder=6)
            st.text(lx(v[-1]), ly(vac[-1]) + 0.3, "真空なら", 24, GREY, ha="right", weight="normal")
            for km in (8, 20):
                ax.plot([1.0, 7.8], [ly(km * 1000)] * 2, color=GOLD, lw=2, zorder=4)
                st.text(1.1, ly(km * 1000) + 0.28, f"通勤 {km} km", 24, GOLD, ha="left")
            ax.plot([1.0, 7.8], [7.6, 7.6], color=GREY, lw=2)
            for a in (30, 100, 1000, 8000):
                st.text(lx(a), 7.25, f"{a:,}", 20, GREY, weight="normal")
            st.text(4.4, 6.75, "撃ち出す速さ [m/s]", 22, GREY, weight="normal")
            if show == len(v):
                st.text(lx(v[-1]), ly(rng_m[-1]) - 0.55, f"飛距離は {rng_m.max() / 1000:.1f} km で頭打ち", 34, RED, ha="right")
            return
        cols = 6
        k_now = int(n * smooth(c[1] + 0.3, T - 0.8, t))
        for k in range(n):
            x, y = 0.9 + (k % cols) * 1.3, 12.6 - (k // cols) * 0.95
            mv.cannon(ax, x, y, 0.55, 44, z=10)
            if k < k_now:
                th = np.linspace(0, 1, 12)
                ax.plot(x + 0.4 + 0.85 * th, y + 0.6 + 1.0 * th * (1 - th), color=GOLD, lw=2, zorder=9)
        st.text(4.5, 13.9, f"1 発 {shot['range_m']:.0f} m → 8 km に {n} 門", 44, RED)

    # 2: 自転車と汗
    def bike(self, t, c, T):
        d, st = self.d, self.st
        ax = st.begin(sky=mv.REGION_SKY["urban"], ground=7.0)
        R, r = d.regions["urban"], d.r("urban", "bicycle")
        u = d.ranked("urban")
        rank = next(i + 1 for i, x in enumerate(u) if x["mode"] == "bicycle")
        first = d.effect_names("urban", "数えない")[0] == "自転車"
        month = int(np.clip((t - c[0]) / max(T - c[0], 1e-6) * 12, 0, 11))
        temp = 0.5 * (R["temp_mean_c"][month] + R["temp_min_c"][month])
        m_w, w_w, air = d.exertion("bicycle")
        wet = float(d.wettedness(m_w, w_w, temp, air * R["signal_factor"], R["humidity_pct"][month] / 100)["wettedness"])
        for k in range(-1, 8):
            off = (t * 5) % 1.6
            ax.plot([k * 1.6 - off, k * 1.6 - off + 0.8], [6.55, 6.55], color="#4a545e", lw=4, zorder=2)
        head = mv.bike(ax, 4.5, 7.0, 2.0, t * 9)
        mv.sweat(ax, head, 2.0, wet, t)
        st.text(4.5, 15.0, "自転車通勤(都市部 片道 8 km)", 40, GOLD)
        st.panel(0.6, 12.5, 7.8, 1.8)
        st.text(1.0, 13.75, f"{month + 1} 月の朝 {temp:4.1f} ℃", 34, INK, ha="left")
        st.text(8.0, 13.75, f"汗 年 {r['sweat_l']:.0f} L", 34, BLUE, ha="right")
        ax.add_patch(Rectangle((1.0, 12.8), 7.0, 0.35, color="#00000066", zorder=40))
        ax.add_patch(Rectangle((1.0, 12.8), 7.0 * wet, 0.35, color=BLUE, zorder=41))
        g = smooth(c[0] + 0.5, c[0] + 1.2, t)
        if first and g > 0:
            st.text(2.4, 12.0, "汗と疲労を数えない", 25, GREY)
            st.text(2.4, 11.1, "1 位", 64, GOLD)
        if len(c) > 1 and t >= c[1]:
            st.text(6.6, 12.0, "汗と疲労を数える", 25, GREY)
            st.text(6.6, 11.1, f"{rank} 位", 64 * (1 + 0.3 * (1 - smooth(c[1], c[1] + 0.25, t))), RED)
            st.text(4.5, 11.1, "→", 54, INK)

    # 3: 本編へ
    def tease(self, t, c, T):
        d, st = self.d, self.st
        ax = st.begin(sky="#263039", ground=0)
        st.text(4.5, 15.0, "では、本当の 1 位は？", 54, GOLD)
        for i, (key, R) in enumerate(d.regions.items()):
            y = 13.3 - i * 1.35
            g = smooth(c[0] + i * 0.25, c[0] + 0.4 + i * 0.25, t)
            if g <= 0:
                continue
            st.panel(0.7, y - 0.5, 7.6, 1.05)
            st.text(1.0, y, f"{R['name']}({R['distance_km']:.0f} km)", 34, INK, ha="left")
            st.text(8.0, y, "1 位 ？？？", 36, GOLD, ha="right")
        if len(c) > 1 and t >= c[1]:
            pop = 1 + 0.2 * (1 - smooth(c[1], c[1] + 0.2, t))
            st.panel(0.9, 7.25, 7.2, 1.35, color=RED, alpha=0.95)
            st.text(4.5, 7.92, "答えは本編で", 62 * pop, INK)
        st.text(4.5, 6.95, "音楽：魔王魂　音声：VOICEVOX:ずんだもん　キャラクター：ずんだもん", 16, GREY, weight="normal")
        st.text(4.5, 6.62, "簡易モデルによる計算です。順位は目安です。", 16, GREY, weight="normal")

    def frame(self, sc, t, index):
        getattr(self, sc.name)(t, sc.cues, sc.length)
        st = self.st
        path = self.prod.narrator_frame(index)
        if path is not None:
            box = OffsetImage(plt.imread(path), zoom=72 / 100 * NARRATOR["scale"], resample=True)
            st.ax.add_artist(AnnotationBbox(box, (NARRATOR["x"], 0.03), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=58))
        i = self.prod.line_at(sc, t)
        if i >= 0 and sc.lines[i].telop:
            ln = sc.lines[i]
            pop = 1 + 0.2 * (1 - smooth(sc.cues[i], sc.cues[i] + 0.18, t))
            st.ax.add_patch(Rectangle((0, TELOP_Y - 0.62), W, 1.24, color=DARK, alpha=0.72, zorder=59))
            st.text(4.5, TELOP_Y, ln.telop, ln.size * pop, ln.color or INK, z=60, linespacing=1.15)
        return st.fig


def build_scenes(show: Short) -> list[Scene]:
    d, L = show.d, Line
    v0, shot, n = d.cannon_plan("urban")
    rmax = max(float(x["range_m"]) for x in d.cannon) / 1000
    u = d.ranked("urban")
    rank = next(i + 1 for i, x in enumerate(u) if x["mode"] == "bicycle")
    first = d.effect_names("urban", "数えない")[0] == "自転車"
    b = d.r("urban", "bicycle")
    bike_lines = ([L("自転車は 汗と疲れを数えなければ 1 位", "自転車は、汗と疲れを数えなければ、都市部の1位。", "point", "joy", size=36, hold=3.5),
                   L(f"数えると {rank} 位に転落", f"でも、1年で{b['sweat_l']:.0f}リットルの汗。数えると、{rank}位に落ちるのだ。", "surprise", "panic", size=46, color=RED, hold=4.5)]
                  if first else
                  [L(f"自転車は 1 年で {b['sweat_l']:.0f} L の汗", f"自転車は、1年で{b['sweat_l']:.0f}リットルの汗をかくのだ。", "surprise", "panic", size=42, hold=4.0)])
    return [
        Scene("hook", "つかみ", "上に題名。大砲から棒人間が撃ち出されて飛んでいく(繰り返し)。手段の名前が順に並ぶ。", [
            L("最強の通勤手段はどれ？", "最強の通勤手段を、計算で決めてみたのだ！", "cheer", "joy", size=50),
            L("徒歩から人間大砲まで 23 手段", "徒歩から人間大砲まで、23の手段を比べたのだ。", "point", "smile", size=44, hold=3.2)], show.hook),
        Scene("cannon", "人間大砲", "前半: 撃ち出す速さと飛距離のグラフ(空気抵抗ありは頭打ち)。後半: 乗り継ぐ大砲を並べた図。", [
            L(f"どれだけ速く撃っても {rmax:.1f} km", f"人間大砲は、どれだけ速く撃ち出しても、{rmax:.1f}キロで頭打ち。", "point", "surprise", size=44, hold=4.5),
            L(f"8 km の通勤に {n} 門の乗り継ぎ", f"人が耐えられる加速では1発{shot['range_m']:.0f}メートル。8キロの通勤に、{n}門の乗り継ぎなのだ。", "shrug", "trouble", size=42, hold=5.5)], show.cannon),
        Scene("bike", "自転車と汗", "自転車をこぐ棒人間。月が進み、朝の気温と皮膚のぬれ率のメーターが動く。汗のしずく。順位が 1 位から落ちる。", bike_lines, show.bike),
        Scene("tease", "本編へ", "4 地域の 1 位を「？？？」で伏せた表。「答えは本編で」の札。", [
            L("本当の 1 位は？", "じゃあ、本当の1位は、どれなのだ？", "think", "jito", size=50, hold=2.6),
            L("答えは本編で！", "答えは、本編で確かめてほしいのだ！", "cheer", "star", size=56, color=GOLD, hold=3.5)], show.tease, tail=1.2),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, ["short"])
    args = ap.parse_args()
    setup_japanese_font()
    plt.rcParams["font.weight"] = "bold"
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show = Short()
    prod = Production(mv.HERE, show.d.video, build_scenes(show), mv.TITLE, key="short", label="縦型ショート", out_name="commute_short.mp4",
                      script_name="script_short.md", size=(1080, 1920), command="make_short.py")
    show.prod = prod
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
