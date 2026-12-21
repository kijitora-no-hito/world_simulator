"""テーマ004 の縦型ショート動画(1080×1920)を作る。本編へ誘導するための短い版。

使い方(make_video.py と同じ引数):
    python make_short.py --script       # 台本 script_short.md だけ書き出す
    python make_short.py --preview 45   # 静止画を outputs/preview/ に出すだけ
    python make_short.py                # outputs/subway_escalator_short.mp4

数値はすべて計算の出力から取る。絵は本編と同じ描画(計算の記録からの、乗り口の拡大)。
"""

from __future__ import annotations

import argparse
import logging

from matplotlib.offsetbox import AnnotationBbox, OffsetImage

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.show import Line, Production, Scene, add_cli_arguments, run
from stationviz.scene import INK, KX, PAPER, View

W, H = 1080, 1920
RED, GREY = mv.RED, mv.GREY
NARRATOR = {"x": 0.5, "scale": 1.15}   # 画面下の中央(右下はショートの操作ボタンに隠れる)
TELOP_Y = 735                          # 解説役の頭の上
CREDIT = "音楽：魔王魂　音声：VOICEVOX:ずんだもん　キャラクター：ずんだもん"
PANELS = {"top": [0.02, 0.625, 0.96, 0.215], "low": [0.02, 0.405, 0.96, 0.215]}


class Short(mv.Show):
    """縦型の画面。部品(文字・板・記録の読み込み)は本編の Show のものを使う。"""

    def __init__(self):
        self.d = mv.Data()
        self.fps = self.d.video["fps"]
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=PAPER)
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=1000)
        self.ov.set_xlim(0, W)
        self.ov.set_ylim(0, H)
        self.ov.axis("off")
        self.ov.patch.set_alpha(0)
        self.tmp, self.stages, self.records = [], {}, {}
        self.prod: Production | None = None

    def panel(self, key: str, name: str, t_sim: float, label: str = "", color: str = INK) -> None:
        """乗り口の拡大を、上か下の枠に流す。"""
        st = self.stages.get(f"{key}:{name}")
        if st is None:
            r = self.rec(name)
            rect = PANELS[key]
            ax = self.fig.add_axes(rect)
            x0, span = r.xe[0] - 9.0, 24.0
            y0 = KX * x0 - 0.8
            st = self.stages[f"{key}:{name}"] = {"axes": [ax], "view": View(ax, r, (x0, x0 + span), (y0, y0 + span * rect[3] * H / (rect[2] * W)), person=1.0, lw=2.6), "rec": r}
        st["axes"][0].set_visible(True)
        st["view"].update(min(t_sim, st["rec"].duration - 0.6))
        if label:
            self.text(40, (PANELS[key][1] + PANELS[key][3]) * H - 34, label, 36, color, ha="left", weight="bold", box="#ffffff")

    def title(self, a: str, b: str = "", color: str = INK) -> None:
        self.text(W / 2, 1800, a, 76, color, weight="bold")
        if b:
            self.text(W / 2, 1695, b, 76, color, weight="bold")

    # ---- 場面

    def s_hook(self, t, cues, T):
        self.title("エスカレーター", "歩く? 止まる?")
        self.panel("top", "1_walk_right", 55 + t * 3.0, "① 片側を空けて歩く", mv.MODE_COL["walk_right"])
        self.panel("low", "2_stand_both", 55 + t * 3.0, "② 両側とも立つ", mv.MODE_COL["stand_both"])

    def s_speed(self, t, cues, T):
        d = self.d
        w, s = d.basic["walk_right"], d.basic["stand_both"]
        self.title("早いのは?", f"{d.n} 人が改札を出るまで")
        self.panel("top", "1_walk_right", 80 + t * 3.0, f"① 真ん中の人 {w['q50_s']:.0f} 秒", mv.MODE_COL["walk_right"])
        self.panel("low", "2_stand_both", 80 + t * 3.0, f"② 真ん中の人 {s['q50_s']:.0f} 秒", mv.MODE_COL["stand_both"])

    def s_safety(self, t, cues, T):
        d = self.d
        self.hide_stages()
        self.title("でも、つまずく人は?", f"1 日 {d.N // 10000} 万人が通ると", RED)
        ra, rb = d.risk["walk_right"], d.risk["stand_both"]
        grow = min(1.0, max(0.0, t / 1.5))
        grow = grow * grow * (3 - 2 * grow)
        for k, (mode, v) in enumerate((("walk_right", ra[0]), ("stand_both", rb[0]))):
            y = 1420 - k * 300
            self.text(60, y + 100, mv.NAMES[mode], 48, mv.MODE_COL[mode], ha="left", weight="bold")
            self.rect(60, y - 50, max(4.0, 640 * v / ra[0] * grow), 100, mv.MODE_COL[mode], alpha=0.9)
            self.text(80 + 640 * v / ra[0] * grow, y, f"{v * grow:,.0f} 人", 60, INK, ha="left", weight="bold")
        self.text(W / 2, 960, "つまずく・転ぶ人(1 日あたりの見込み)", 34, GREY)
        self.text(W / 2, 905, "歩く人は立つ人の 4 倍つまずきやすい、と置いた場合(仮定)", 30, GREY)

    def s_message(self, t, cues, T):
        self.title("少しの早さより", "みんなが安全に", RED)
        self.panel("top", "2_stand_both", 60 + t * 2.5, "② 両側とも立つ", mv.MODE_COL["stand_both"])
        self.rect(40, 800, 1000, 420, "#ffffff", alpha=0.95, r=24)
        for k, row in enumerate(("駅は、みんなが使う場所", "お子様連れの人も、足の不自由な人も", "お年寄りも")):
            self.text(W / 2, 1150 - k * 78, row, 46 if k == 0 else 40, INK, weight="bold" if k == 0 else "normal")
        if t >= cues[-1] - 0.2:
            self.text(W / 2, 880, "くわしくは本編で", 56, RED, weight="bold")
        self.text(W / 2, 1640, CREDIT, 24, GREY)

    # ---- 1 フレーム

    def frame(self, sc, t, index):
        for a in self.tmp:
            a.remove()
        self.tmp = []
        for st in self.stages.values():
            st["axes"][0].set_visible(False)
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
    w, s = d.basic["walk_right"], d.basic["stand_both"]
    ra, rb = d.risk["walk_right"], d.risk["stand_both"]
    dt = s["q50_s"] - w["q50_s"]
    return [
        Scene("s_hook", "つかみ", "① と ② の乗り口の様子を上下に流す", [
            Line("歩く? 止まる?", f"エスカレーターは、歩くべきか、止まるべきか。{d.n}人が降りる駅で、計算してみたのだ。", "think", "smile", size=60),
        ], show.s_hook, lead=0.3),
        Scene("s_speed", "早さ", "① と ② の、真ん中の人が改札を出るまでの時間", [
            Line(f"片側を空けると {dt:.0f} 秒早い", f"片側を空けて歩かせると{w['q50_s']:.0f}秒。両側に立つと{s['q50_s']:.0f}秒。歩かせるほうが、{dt:.0f}秒早かったのだ。", "point", "smile", size=56),
        ], show.s_speed),
        Scene("s_safety", "つまずく人", "1 日あたりのつまずく人の棒", [
            Line("つまずく人は、ほぼ倍", f"でも、1日に{d.N // 10000}万人が通ると、つまずく人は、{ra[0]:,.0f}人と{rb[0]:,.0f}人。ほぼ倍になるのだ。", "surprise", "surprise", size=60, color="red"),
            Line("歩く人は 4 倍つまずきやすい、と仮定", "歩く人は、立つ人の4倍つまずきやすい、と置いた場合なのだ。", "think", "jito", size=44),
        ], show.s_safety),
        Scene("s_message", "伝えたいこと", "② の様子と、伝えたいこと", [
            Line("立ち止まって乗るのが大事", "駅は、みんなが使う場所。少しの早さより、立ち止まって乗るのが大事なのだ。", "idea", "joy", size=56, color="red"),
            Line("くわしくは本編で", "動く床や、カタパルトも試したのだ。くわしくは本編で。", "point", "star", size=60, hold=3.0),
        ], show.s_message, tail=1.0),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, ["short"])
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show = Short()
    prod = Production(mv.HERE, show.d.video, build_scenes(show), mv.TITLE, key="short", label="縦型ショート", out_name="subway_escalator_short.mp4",
                      script_name="script_short.md", size=(W, H), command="make_short.py")
    show.prod = prod
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
