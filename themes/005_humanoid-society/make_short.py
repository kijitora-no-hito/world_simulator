"""テーマ005 の縦型ショート動画(1080×1920)を作る。本編へ誘導するための短い版。

使い方(make_video.py と同じ引数):
    python make_short.py --script       # 台本 script_short.md だけ書き出す
    python make_short.py --preview 45   # 静止画を outputs/preview/ に出すだけ
    python make_short.py                # outputs/humanoid_society_short.mp4

数値はすべて計算の出力から取る。絵は本編と同じ部品(まちの記録の絵、ずんだもんを思わせる見た目の自作のロボット)。
"""

from __future__ import annotations

import argparse
import logging

from matplotlib.offsetbox import AnnotationBbox, OffsetImage

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.overlay import INK, OverlayShow
from common.video.show import Line, Production, Scene, add_cli_arguments, run
from humanoidviz.town_scene import TownRecord, TownView

W, H = 1080, 1920
RED, GREY, BLUE, GREEN = mv.RED, mv.GREY, mv.BLUE, mv.GREEN
NARRATOR = {"x": 0.5, "scale": 1.15}   # 画面下の中央(右下はショートの操作ボタンに隠れる)
TELOP_Y = 735                          # 解説役の頭の上
CREDIT = "音楽：魔王魂　音声：VOICEVOX:ずんだもん　キャラクター：ずんだもん"
TOWN_RECT = [0.02, 0.41, 0.96, 0.418]  # まちの絵(横 5300 m × 縦 4100 m の比に合わせる)


class Short(mv.Show):
    """縦型の画面。部品(文字・板・ロボットの絵)は本編の Show のものを使う。"""

    def __init__(self):
        self.d = mv.Data()
        OverlayShow.__init__(self, self.d.video, size=(W, H))
        self.towns: dict[str, TownRecord] = {}

    def town_panel(self, name: str, minute: float) -> None:
        def build():
            self.towns[name] = TownRecord(mv.OUT / f"record_town_{name}.npz")
            ax = self.fig.add_axes(TOWN_RECT)
            return {"axes": [ax], "view": TownView(ax, self.towns[name], icon=95.0, lw=1.6), "rec": self.towns[name]}
        st = self.stage(f"town:{name}", build)
        st["view"].update(min(minute, st["rec"].duration_min - 6))

    def title(self, a: str, b: str = "", color: str = INK) -> None:
        self.text(W / 2, 1800, a, 76, color, weight="bold")
        if b:
            self.text(W / 2, 1695, b, 76, color, weight="bold")

    def bars(self, rows, top: float, step: float, full: float, t: float) -> None:
        """横棒。rows は (名前, 値, 色, 値の書き方)。棒は 1.5 秒かけて伸ばす。"""
        grow = min(1.0, max(0.0, t / 1.5))
        grow = grow * grow * (3 - 2 * grow)
        peak = max(v for _, v, _, _ in rows)
        for k, (label, v, col, fmt) in enumerate(rows):
            y = top - k * step
            w = max(4.0, full * v / peak * grow)
            self.text(60, y + 92, label, 44, col, ha="left", weight="bold")
            self.rect(60, y - 45, w, 90, col, alpha=0.9, r=8)
            self.text(80 + w, y, fmt.format(v * grow), 56, INK, ha="left", weight="bold")

    # ---- 場面

    def s_hook(self, t, cues, T):
        self.title("二足歩行ロボットが", "普及したら?")
        self.town_panel("base", 9 * 60 + t * 30.0)

    def s_battery(self, t, cues, T):
        d = self.d
        e = d.energy[("home", "中央")]
        self.hide_stages()
        self.title("電池は 24 時間", "もたない", RED)
        self.bars([("家の手伝いで 1 日に使う", e["daily_kwh"], mv.ORANGE, "{:.1f} kWh"), ("いまのロボットの電池", d.cfg["robot"]["battery_kwh"], BLUE, "{:.1f} kWh")], 1450, 230, 640, t)
        self.robot(W / 2, 830, 300, mv.ZUN_GREEN, t * 5)

    def s_cost(self, t, cues, T):
        d = self.d
        lab = d.cfg["labor"]
        self.hide_stages()
        self.title("人に頼むのと", "どっちが安い?")
        self.bars([("最低賃金(人を雇う)", lab["minimum_wage"], GREY, "{:,.0f} 円"), ("ロボット(人の 1 時間ぶん)", d.cost_mc["q50"], RED, "{:,.0f} 円"),
                   ("家事代行(人に頼む)", lab["housekeeping"]["mid"], GREEN, "{:,.0f} 円")], 1480, 215, 620, t)
        self.text(W / 2, 930, "ロボットは、家事を人の 0.3〜1.0 倍の速さで", 32, GREY)
        self.text(W / 2, 882, "こなせる、と置いた場合(仮定)", 32, GREY)

    def s_giant(self, t, cues, T):
        d = self.d
        up, g = d.up, d.cfg["giant_town"]
        self.hide_stages()
        self.title("人が乗れる", "巨大ロボットは?")
        ground, sc = 850, 29.0                           # 1 m = 30 画素
        self.line([30, W - 30], [ground, ground], INK, 3)
        self.robot(400, ground, g["height_m"] * sc, mv.ZUN_GREEN, t * 1.8, z=12)
        for k in range(int(up["stand_floors"])):         # 比べる相手: 6 階建ての建物と、等身大のロボット
            self.rect(770, ground + k * 3.0 * sc, 150, 3.0 * sc, "#c9cfd4", ec="#8b989f", lw=1.5, z=5)
            self.text(845, ground + (k + 0.5) * 3.0 * sc, f"{k + 1} 階", 22, INK)
        self.robot(990, ground, 1.7 * sc, mv.ZUN_GREEN, t * 6, z=9)
        self.rect(60, 1432, 960, 150, "#ffffff", alpha=0.95, r=22)
        self.text(W / 2, 1542, "道を歩くには 重さの 90% を打ち消す「反重力」", 38, RED, weight="bold")
        self.text(W / 2, 1477, f"維持費は 1 日 {up['total_yen_year'] / 365 / 1e4:,.0f} 万円(置き値にもとづく目安)", 34, INK)
        self.text(W / 2, 1615, CREDIT, 24, GREY)

    # ---- 1 フレーム

    def frame(self, sc, t, index):
        for a in self.tmp:
            a.remove()
        self.tmp = []
        self.hide_stages()
        i = self.prod.line_at(sc, t)
        ln = sc.lines[i] if i >= 0 else None
        getattr(self, sc.name)(t, sc.cues, sc.length)
        path = self.prod.narrator_frame(index)
        if path is not None:
            box = OffsetImage(plt.imread(path), zoom=72 / 100 * NARRATOR["scale"], resample=True)
            ab = AnnotationBbox(box, (NARRATOR["x"], 0.012), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=30)
            self.ov.add_artist(ab)
            self.tmp.append(ab)
        if ln and ln.telop:
            px = min(ln.size, 1000 / (len(ln.telop) + 1))
            w = px * (len(ln.telop) + 1.5)
            self.rect(W / 2 - w / 2, TELOP_Y - px * 0.95, w, px * 1.9, RED if ln.color else INK, alpha=0.92, r=px * 0.45, z=18)
            self.text(W / 2, TELOP_Y, ln.telop, px, "#ffffff", weight="bold")
        return self.fig


def build_scenes(show: Short) -> list[Scene]:
    d = show.d
    e, lab, up = d.energy[("home", "中央")], d.cfg["labor"], d.up
    bat = d.cfg["robot"]["battery_kwh"]
    return [
        Scene("s_hook", "つかみ", "まちをロボットが行き来する絵", [
            Line("普及したら、どうなる?", "二足歩行のロボットが普及したら、どうなるのか。1台の電池から、まち全体まで計算したのだ。", "think", "smile", size=60),
        ], show.s_hook, lead=0.3),
        Scene("s_battery", "電池", "1 日に使う電力量と、いまの電池の棒", [
            Line("いまの電池では 24 時間は動けない", f"家の手伝いで、1日に{e['daily_kwh']:.1f}キロワット時。いまの電池は{bat}キロワット時。24時間は動けないのだ。", "point", "smile", size=52, color="red"),
        ], show.s_battery),
        Scene("s_cost", "費用", "最低賃金・ロボット・家事代行の棒", [
            Line("何と比べるかで、答えが変わる", f"費用は、人の1時間ぶんで{d.cost_mc['q50']:,.0f}円。最低賃金より高く、家事代行より安いのだ。", "idea", "smile", size=56),
            Line("前提: 家事をこなせること(仮定)", "ただし、ロボットが家事をこなせる、と置いた場合なのだ。", "think", "jito", size=50),
        ], show.s_cost),
        Scene("s_giant", "巨大ロボット", "18 m のロボットを、6 階建ての建物と並べる", [
            Line("巨大ロボットには、反重力が要る", f"人が乗れる18メートルの巨大ロボットは、道を歩くのに反重力が要る。維持費は、1日{up['total_yen_year'] / 365 / 1e4:,.0f}万円なのだ。", "surprise", "star", size=54, color="red"),
            Line("くわしくは本編で", "竹で作る案や、まちの充電の行列も計算したのだ。くわしくは本編で。", "point", "joy", size=60, hold=3.0),
        ], show.s_giant, tail=1.0),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, ["short"])
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show = Short()
    prod = Production(mv.HERE, show.d.video, build_scenes(show), mv.TITLE, key="short", label="縦型ショート", out_name="humanoid_society_short.mp4",
                      script_name="script_short.md", size=(W, H), command="make_short.py")
    show.prod = prod
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
