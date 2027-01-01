"""テーマ006 の縦型ショート動画(1080×1920)を作る。前編(本編)へ誘導するための短い版。

使い方(make_video.py と同じ引数):
    python make_short.py --script       # 台本 script_short.md だけ書き出す
    python make_short.py --preview 45   # 静止画を outputs/preview/ に出すだけ
    python make_short.py                # outputs/no_signal_cycling_short.mp4

数値・地図・ルートはすべて run.py の出力から取る。地図は本編と同じ、焼いておいた画像(make_video.py --assets)。
"""

from __future__ import annotations

import argparse
import logging

from matplotlib.offsetbox import AnnotationBbox, OffsetImage

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.overlay import INK
from common.video.show import Line, Production, Scene, add_cli_arguments, run

W, H = 1080, 1920
RED, GREY, BLUE, ORANGE, GREEN, PURPLE = mv.RED, mv.GREY, mv.BLUE, mv.ORANGE, mv.GREEN, mv.PURPLE
NARRATOR = {"x": 0.5, "scale": 1.15}   # 画面下の中央(右下はショートの操作ボタンに隠れる)
TELOP_Y = 735                          # 解説役の頭の上
MAP = (103, 795, 874, 813)             # 地図の枠(本編の地図と同じ縦横比)
CREDITS = "音楽：魔王魂　音声：VOICEVOX:ずんだもん　キャラクター：ずんだもん"


class Short(mv.Show):
    """縦型の画面。部品(地図・ルート・板・自転車の絵)は本編の Show のものを使う。"""

    def __init__(self):
        super().__init__(size=(W, H))

    def title(self, a: str, b: str = "", color: str = INK) -> None:
        self.text(W / 2, 1800, a, 76, color, weight="bold")
        if b:
            self.text(W / 2, 1695, b, 76, color, weight="bold")

    # ---- 場面

    def s_hook(self, t, cues, T):
        d = self.d
        self.title("信号なしで", "どこまで走れる?")
        self.map("all", "all_base", "all_signals", a=(t - 2.5) / 2.0, rect=MAP)
        if t >= 3.5:
            self.rect(560, 812, 405, 112, "#ffffff", alpha=0.94, r=16)
            self.text(580, 893, f"道 {d.net['road_km']:,} km", 32, INK, ha="left", weight="bold")
            self.text(580, 843, f"信号の点 {d.net['signal_nodes']:,} 個", 32, RED, ha="left", weight="bold")

    def s_areas(self, t, cues, T):
        st = self.a["areas"]["strict"]
        self.title("信号ゼロは", "無理だった", RED)
        self.map("all", "all_base", "all_strict_major", wipe=mv.ease((t - 0.3) / 3.5), rect=MAP)
        if t >= 4.0:
            self.rect(545, 812, 425, 150, "#ffffff", alpha=0.94, r=16)
            self.text(565, 928, "信号なしで行き来できる", 28, GREY, ha="left")
            self.text(565, 884, "いちばん広い範囲でも", 28, GREY, ha="left")
            self.text(565, 838, f"道 {st[0]['km']:,.0f} km ぶん", 36, RED, ha="left", weight="bold")
        self.text(MAP[0] + 8, MAP[1] + MAP[3] - 22, "色: 信号なしで行き来できる範囲　黒い線: 国道・主な都道", 22, INK, ha="left", box="#ffffff")

    def s_course(self, t, cues, T):
        d = self.d
        c, row, far = self.a["course"][0], d.course[0], d.course[max(d.course)]
        total = float(c["along"][-1])
        head = total * mv.ease((t - 0.5) / max(cues[1] - 1.5, 3.0))
        done = head >= total - 0.01
        self.title(f"往復 {row['length_km']:.0f} km で", f"信号 {row['signals']:.0f} か所", BLUE)
        self.map("course", "course_base", rect=MAP)
        x, y = self.route("course", 0, head, rect=MAP, lw=5.0, r=9)
        sx, sy = self.pt("course", c["xy"][0], MAP)
        self.pin(sx, sy, "杉並区役所", BLUE, dx=95, dy=34, px=28)
        ax_, ay_ = self.pt("course", c["xy"][c["go_end"]], MAP)
        self.pin(ax_, ay_, "荒川", "#12a3a3", dx=-55, dy=-36, px=28)
        if not done:
            self.circle(x, y, 13, "#ffffff", ec=INK, lw=3.0, z=19)
        sig = row["signals"] if done else min(self.passed(0, head, "信号"), row["signals"])
        self.rect(585, 812, 380, 165, "#ffffff", alpha=0.94, r=16)
        self.text(605, 940, f"距離 {head:.1f} km", 34, INK, ha="left", weight="bold")
        self.text(605, 890, f"信号 {sig:.0f} か所", 34, RED, ha="left", weight="bold")
        self.text(605, 840, "青: 行き　橙: 帰り", 24, GREY, ha="left")
        if t >= cues[1] - 0.2:
            self.rect(115, 1455, 640, 140, "#ffffff", ec="#12a3a3", lw=3, alpha=0.96, r=18, z=20)
            self.text(140, 1555, "荒川の自転車道で延ばすと", 28, GREY, ha="left")
            self.text(140, 1500, f"{far['length_km']:.0f} km でも 信号 {far['signals']:.0f} か所", 38, "#12a3a3", ha="left", weight="bold")

    def s_caution(self, t, cues, T):
        self.hide_stages()
        self.title("走るときは", "ご注意ください", RED)
        self.rect(50, 830, 980, 750, "#ffffff", ec=RED, lw=6, alpha=0.97, r=30)
        self.text(W / 2, 1505, "このルートは、", 42, INK, weight="bold")
        self.text(W / 2, 1443, "地図のデータから作ったもの", 42, INK, weight="bold")
        self.text(W / 2, 1340, "道路交通法に沿っているかは", 56, RED, weight="bold")
        self.text(W / 2, 1258, "不明", 84, RED, weight="bold")
        self.text(W / 2, 1160, "現地の標識と交通ルールが最優先", 40, INK, weight="bold")
        self.line([150, 930], [905, 905], GREY, 3)
        self.bike(250 + 560 * ((t / 6.0) % 1.0), 908, 19, phase=-t * 7)
        if t >= cues[1] - 0.2:
            self.rect(180, 1036, 720, 84, mv.CONF_GREEN, r=22)
            self.text(W / 2, 1078, "後編: 実際に走って確かめる", 42, "#ffffff", weight="bold")
        self.text(W / 2, 880, CREDITS, 21, GREY)
        self.text(W / 2, 853, mv.CREDIT, 21, GREY)

    # ---- 1 フレーム

    def frame(self, sc, t, index):
        self.clear()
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
    c0, far = d.course[0], d.course[max(d.course)]
    return [
        Scene("s_hook", "つかみ", "23 区の道の地図に、信号の赤い点が重なる", [
            Line("23 区の道を、全部調べた", "自転車で、信号に止まらずに、どこまで走れるのか。東京23区の道を、地図のデータで全部調べたのだ。", "think", "smile", size=60),
        ], show.s_hook, lead=0.3),
        Scene("s_areas", "信号ゼロは無理", "信号なしで行き来できる範囲の色分けが、中心から広がる", [
            Line("大通りで、細かく区切られる", "大通りは信号で渡る、と決めると、信号なしで行き来できる範囲は、細かく区切られる。信号ゼロで23区を走り回るのは、無理だったのだ。", "shrug", "trouble", size=56, color="red"),
        ], show.s_areas),
        Scene("s_course", "走るコース", "杉並区役所から荒川へ行って戻るルートが伸びる。距離と信号の数が増える", [
            Line(f"{c0['length_km']:.0f} km を、信号 {c0['signals']:.0f} か所で", f"でも、杉並区役所から荒川まで行って戻る{c0['length_km']:.0f}キロを、信号{c0['signals']:.0f}か所で走れるルートができたのだ。", "idea", "joy", size=58),
            Line("荒川に着けば、好きなだけ延ばせる", "荒川に着けば、信号なしの自転車道。好きなだけ、距離を延ばせるのだ。", "point", "star", size=52),
        ], show.s_course),
        Scene("s_caution", "注意と、後編の予告", "「道路交通法に沿っているかは不明」の板。下を棒人間の自転車が走る", [
            Line("地図から作ったルート。走るときは注意", "ただし、地図から作ったルートなので、道路交通法に沿っているかは、分からない。走るときは、ご注意くださいなのだ。", "point", "jito", size=50, color="red"),
            Line("後編で、実際に走って確かめる", "後編で、実際に走って確かめるのだ。くわしくは本編で。", "point", "joy", size=56, hold=3.0),
        ], show.s_caution, tail=1.0),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, ["short"])
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show = Short()
    prod = Production(mv.HERE, show.d.video, build_scenes(show), mv.TITLE, key="short", label="縦型ショート", out_name="no_signal_cycling_short.mp4",
                      script_name="script_short.md", size=(W, H), command="make_short.py")
    show.prod = prod
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
