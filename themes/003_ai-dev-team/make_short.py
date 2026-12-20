"""テーマ003の縦型ショート動画(1080×1920)を作る。本編 3 本へ誘導するための短い版(1 本ずつ)。

使い方(make_video.py と同じ引数):
    python make_short.py --edition short1 --script     # 台本 script_short1.md だけ書き出す
    python make_short.py --edition short1 --preview 45 # 静止画を outputs/preview/ に出すだけ
    python make_short.py --edition short1              # outputs/ai_dev_team_short1.mp4(前編のショート)
    python make_short.py --edition short2              # 後編のショート
    python make_short.py --edition shortx              # 番外編のショート

数値はすべて計算の出力から取る。絵の部品は make_video.py と同じもの(棒人間・エージェント)。
"""

from __future__ import annotations

import argparse
import logging

from matplotlib.offsetbox import AnnotationBbox, OffsetImage

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.show import Line, Production, Scene, add_cli_arguments, run
from devviz.canvas import INK, PAPER, PEOPLE, Canvas, person, robot, smooth

W, H = 1080, 1920
RED, GREY, GOLD, TEAL = mv.RED, mv.GREY, mv.GOLD, mv.TEAL
NARRATOR = {"x": 0.5, "scale": 1.15}   # 画面下の中央(右下はショートの操作ボタンに隠れる)
TELOP_Y = 735                          # 解説役の頭の上
CREDIT = "音楽：魔王魂　音声：VOICEVOX:ずんだもん　キャラクター：ずんだもん"
EDITIONS = {"short1": {"label": "前編のショート", "out": "ai_dev_team_short1.mp4", "script": "script_short1.md"},
            "short2": {"label": "後編のショート", "out": "ai_dev_team_short2.mp4", "script": "script_short2.md"},
            "shortx": {"label": "番外編のショート", "out": "ai_dev_team_shortx.mp4", "script": "script_shortx.md"}}


class VCanvas(Canvas):
    """縦型(1080×1920 の画素の座標)の板。部品の描き方は横型と同じ。"""

    def __init__(self):
        self.fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.z = 0

    def begin(self, bg: str = PAPER) -> None:
        ax = self.ax
        ax.clear()
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        self.fig.patch.set_facecolor(bg)
        self.z = 0


class Short:
    def __init__(self):
        self.d = mv.Data()
        self.c = VCanvas()
        self.prod: Production | None = None
        self._scene = None

    def k(self, t) -> int:
        return max(0, self.prod.line_at(self._scene, t))

    def title(self, a: str, b: str = "", color: str = INK) -> None:
        self.c.text(W / 2, 1730, a, 78, color, weight="bold")
        if b:
            self.c.text(W / 2, 1620, b, 78, color, weight="bold")

    def crew(self, y: float, t: float, mood: str = "cheer") -> None:
        """1 人とエージェント 10 体。"""
        c = self.c
        person(c, 150, y, 1.5, PEOPLE[5], mood, t * 2, face="smile" if mood != "slump" else "tired")
        for r in range(10):
            robot(c, 300 + (r % 5) * 150, y + 110 - (r // 5) * 120, 0.95, PEOPLE[5], "work" if (r + int(t * 2)) % 3 else "idle", t * 2.5 + r * 0.3)

    def tease(self, q1: str, q2: str, t: float, cues, note: str) -> None:
        c = self.c
        c.begin()
        self.title(q1, q2)
        if len(cues) > 1 and t >= cues[1]:
            pop = 1 + 0.2 * (1 - smooth((t - cues[1]) / 0.2))
            c.rrect(140, 1290, 800, 190, RED, r=30)
            c.text(W / 2, 1385, "答えは本編で", 92 * pop, "#ffffff", weight="bold")
        c.text(W / 2, 1180, note, 26, GREY)
        c.text(W / 2, 1130, CREDIT, 22, GREY)

    # ------------------------------------------------------------ 前編のショート

    def a_hook(self, t, cues, T_):
        c, big = self.c, self.d.arch["claude_fast_big"]
        c.begin()
        self.title("AI で爆速開発", f"月 {big['peak3_med'] / 1e4:.0f} 万円!?", RED)
        self.crew(1180, t)
        c.text(W / 2, 1000, "1 人で請け負う開発者の 3 年間を計算", 36, INK, weight="bold")

    def a_graph(self, t, cues, T_):
        """手取りの累計(3 年)。堅実な 2 人 → 爆速で 30 人月も受ける人。"""
        c, d = self.c, self.d
        k = self.k(t)
        end = cues[k + 1] if k + 1 < len(cues) else T_
        p = min(1.0, max(0.0, (t - cues[k]) / max(end - cues[k] - 0.8, 0.5)))
        c.begin()
        c.text(W / 2, 1790, "手取りの累計(3 年)", 60, INK, weight="bold")
        c.text(W / 2, 1722, f"EC サイトの請負。{d.solo['n']} 回の計算の中央値", 28, GREY)
        x0, x1, y0, y1 = 150, 1010, 900, 1660
        keys = ("human_small", "claude_steady", "claude_fast_big")
        top = max(max(d.arch[q]["cum_med"]) for q in keys) * 1.1
        low = min(min(min(d.arch[q]["cum_med"]) for q in keys) * 1.3, -top * 0.04)
        X = lambda m: x0 + (x1 - x0) * m / 36
        Y = lambda v: y0 + (y1 - y0) * (v - low) / (top - low)
        c.rect(x0, y0, x1 - x0, y1 - y0, "#ffffff", "#cfcabb", 1.5)
        for v in range(0, int(top), 5_000_000):
            c.line([x0, x1], [Y(v), Y(v)], "#e3dfd2" if v else INK, 1.5)
            c.text(x0 - 12, Y(v), f"{v / 1e4:,.0f}", 26, GREY, ha="right")
        c.text(x0, y1 + 26, "万円", 26, GREY, ha="left")
        for m in (12, 24, 36):
            c.line([X(m), X(m)], [y0, y1], "#e3dfd2", 1.5)
            c.text(X(m), y0 - 30, f"{m // 12} 年", 28, GREY)
        big = d.arch["claude_fast_big"]
        pm = min(30.0, float(big["peak3_month_med"]))
        upto = {"human_small": 36 * p if k == 0 else 36, "claude_steady": 36 * p if k == 0 else 36,
                "claude_fast_big": 0 if k == 0 else (pm * p if k == 1 else pm + (36 - pm) * p)}
        short = {"human_small": "人だけ・堅実", "claude_steady": "AI 併用・堅実", "claude_fast_big": "爆速・30 人月も受ける"}
        for q in keys:
            a, n = d.arch[q], int(upto[q])
            if n < 1:
                continue
            col = mv.SOLO_COLORS[q]
            xs, ys = [X(0)] + [X(m + 1) for m in range(n)], [Y(0)] + [Y(v) for v in a["cum_med"][:n]]
            c.line(xs, ys, col, 7 if q == "claude_fast_big" else 5)
            c.circle(xs[-1], ys[-1], 11, col)
            if n >= 36:                                           # 名前と金額は、線の終点の左上に置く(右は画面の外)
                c.text(x1 - 16, ys[-1] + (44 if q != "claude_fast_big" else -48), f"{short[q]}  {mv.man(a['total_med'])}", 31, col, ha="right", weight="bold", box="#ffffff")
            elif q == "claude_fast_big":
                happy = n <= int(big["peak3_month_med"])
                person(c, xs[-1] + 50, ys[-1] + 14, 1.1, PEOPLE[5], "cheer" if happy else "slump", t * 2, face="smile" if happy else "tired")
        if k == 1 and p >= 0.98:
            m = int(big["peak3_month_med"])
            c.text(X(m) + 150, Y(big["cum_med"][m - 1]) + 300, f"{m} か月目ごろ: 月 {big['peak3_med'] / 1e4:.0f} 万円!", 40, "#ffffff", box=RED, weight="bold")
            c.text(X(m) + 150, Y(big["cum_med"][m - 1]) + 238, "(入金が重なった 3 か月の平均)", 25, GREY)
        if k >= 2:
            c.text(W / 2, 852 - 20, "※ 解約の条件は仮定。結論はこれしだい", 26, RED, weight="bold")

    def a_tease(self, t, cues, T_):
        self.tease("じゃあ、いちばん", "稼いだのは?", t, cues, "簡易モデルによる計算です。数値は目安です。")

    # ------------------------------------------------------------ 後編のショート

    def b_hook(self, t, cues, T_):
        c = self.c
        c.begin()
        self.title("エージェント 10 体で", "開発は 10 倍速い?")
        self.crew(1180, t)
        c.text(W / 2, 1000, "人と AI エージェントの開発チームを計算", 36, INK, weight="bold")

    def _hbars(self, head: str, sub: str, rows: list, k: int, t: float, cues, unit: str, vmax: float, base: float | None = None) -> None:
        """横棒。rows は (名前, 値, 色, 出すセリフの番号, 添える言葉)。"""
        c = self.c
        c.begin()
        c.text(W / 2, 1790, head, 60, INK, weight="bold")
        c.text(W / 2, 1722, sub, 28, GREY)
        x0, w = 90, 700
        for n, (name, v, col, at, word) in enumerate(rows):
            y = 1560 - n * 230
            c.text(x0, y + 62, name, 38, INK, ha="left", weight="bold")
            if k < at:
                continue
            g = smooth((t - cues[min(at, len(cues) - 1)]) / 1.0)
            c.rect(x0, y - 40, w * v / vmax * g, 70, col)
            c.text(x0 + w * v / vmax * g + 18, y - 5, f"{v:{unit[0]}}{unit[1]}", 52, col, ha="left", weight="bold", box=PAPER)
            if word and g > 0.9:
                c.text(x0, y - 78, word, 30, RED, ha="left", weight="bold")
        if base is not None:
            xx = x0 + w * base / vmax
            c.line([xx, xx], [1560 - (len(rows) - 1) * 230 - 60, 1610], INK, 2, ls="--")

    def b_bars(self, t, cues, T_):
        d = self.d
        self._hbars("速さ(人だけのチーム = 1)", "新しく作る開発。ジャンル 4 種 × 規模 3 種の平均",
                    [("人だけのチーム", 1.0, mv.SOLO_COLORS["human_small"], 0, ""),
                     ("全員が AI を使うチーム", d.speed["all"][0], TEAL, 0, ""),
                     (f"1 人 + エージェント 10 体(管理役 {d.n_mgr} 体)", d.speed["solo_manager"][0], RED, 1, "人だけのチームより遅い"),
                     ], self.k(t), t, cues, (".1f", " 倍"), 1.6, base=1.0)
        if self.k(t) >= 2:
            self.c.text(W / 2, 900, f"10 体のうち、同時に動いていたのは 平均 {d.busy('solo'):.1f} 体", 34, INK, weight="bold")
            self.c.text(W / 2, 852, "(EC サイト・3 人月の 1 回の計算)", 25, GREY)

    def b_tease(self, t, cues, T_):
        self.tease("進め方を工夫すると", "どこまで速くなる?", t, cues, "簡易モデルによる計算です。数値は目安です。")

    # ------------------------------------------------------------ 番外編のショート

    def x_hook(self, t, cues, T_):
        c, ref = self.c, self.d.bank_ref
        c.begin()
        self.title("銀行の巨大システムを", "AI にやらせたら")
        for r in range(40):                                        # 大勢の開発者(4000 人を 40 人の絵で)
            person(c, 110 + (r % 10) * 96, 1330 - (r // 10) * 105, 0.55, PEOPLE[r % len(PEOPLE)], "work", t * 2 + r * 0.17)
        c.text(W / 2, 960, f"実例: 延べ {ref['human_pm'] / 1e4:.0f} 万人月・約 {ref['months'] / 12:.0f} 年(報道による)", 34, INK, weight="bold")

    def x_bars(self, t, cues, T_):
        B = self.d.bank
        self._hbars("完成までの期間", "銀行の勘定系の作り直し。条件ごとに 1 回の計算",
                    [("人だけ 4000 人", B["human"]["months"], mv.SOLO_COLORS["human_small"], 0, ""),
                     ("4000 人 全員 AI(全部任せて全部確認)", B["all"]["months"], RED, 1, "ほとんど変わらない"),
                     ("4000 人 全員 AI(進め方を工夫)", B["all_full"]["months"], TEAL, 2, "")], self.k(t), t, cues, (".0f", " か月"), 150.0)
        self.c.text(W / 2, 852, "仮定の多い試算です。目安として見てください", 26, GREY)

    def x_tease(self, t, cues, T_):
        self.tease("AI で、人は", "何人まで減らせる?", t, cues, "1 回ずつの計算で、仮定の多い試算です。数値は目安です。")

    # ------------------------------------------------------------ 共通

    def frame(self, sc, t, index):
        self._scene = sc
        getattr(self, sc.name)(t, sc.cues, sc.length)
        c = self.c
        path = self.prod.narrator_frame(index)
        if path is not None:
            box = OffsetImage(plt.imread(path), zoom=72 / 100 * NARRATOR["scale"], resample=True)
            c.z += 1
            c.ax.add_artist(AnnotationBbox(box, (NARRATOR["x"], 0.02), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=c.z))
        i = self.prod.line_at(sc, t)
        if i >= 0 and sc.lines[i].telop:
            ln = sc.lines[i]
            px = min(ln.size, 1000 / (len(ln.telop) + 1))
            c.rect(0, TELOP_Y - 62, W, 124, INK, alpha=0.9)
            c.text(W / 2, TELOP_Y, ln.telop, px, "#ffffff", weight="bold")
        return c.fig


def build_scenes(show: Short, edition: str) -> list[Scene]:
    d, L = show.d, Line
    if edition == "short1":
        big, hu, st = d.arch["claude_fast_big"], d.arch["human_small"], d.arch["claude_steady"]
        peak, peak_m = round(big["peak3_med"] / 1e4), int(big["peak3_month_med"])
        pm = d.cfg["business"]["solo"]["archetypes"]["claude_fast_big"]["big"]["pm"]
        lowest = big["total_med"] < min(a["total_med"] for q, a in d.arch.items() if q != "claude_fast_big")
        last = (L(f"3 年の合計は {mv.man(big['total_med'])}。5 つの型でいちばん少ない", f"でも、大きな仕事の間は、入金がないのだ。3年の合計は{mv.say_man(big['total_med'])}で、いちばん少なくなったのだ。", "shrug", "pale", size=44, hold=5.5)
                if lowest else
                L(f"3 年の合計は {mv.man(big['total_med'])}", f"でも、大きな仕事の間は、入金がないのだ。3年の合計は{mv.say_man(big['total_med'])}だったのだ。", "shrug", "pale", size=48, hold=5.5))
        return [
            Scene("a_hook", "つかみ", "上に題。1 人とエージェント 10 体。", [
                L(f"AI で爆速開発 月 {peak} 万円!?", f"AIエージェントで爆速開発、月{peak}万円！　本当に儲かるのか、計算してみたのだ。", "cheer", "star", size=56)], show.a_hook),
            Scene("a_graph", "手取りの累計", "手取りの累計の折れ線。堅実な 2 人の線 → 爆速で 30 人月も受ける人の線(山まで → 3 年目まで)。", [
                L(f"堅実な人: {mv.man(hu['total_med'])} と {mv.man(st['total_med'])}", f"1人で請け負う開発者の、3年間。堅実に進める人は、人だけで{mv.say_man(hu['total_med'])}、AIを使うと{mv.say_man(st['total_med'])}。", "point", "smile", size=46, hold=5.0),
                L(f"爆速で {pm} 人月も受けると {peak_m} か月目ごろ 月 {peak} 万円!", f"爆速で、{pm}人月の大きな仕事も受けると、{peak_m}か月目ごろに、月{peak}万円！", "cheer", "joy", size=42, hold=4.5),
                last], show.a_graph),
            Scene("a_tease", "本編へ", "問いかけと「答えは本編で」の札。", [
                L("いちばん稼いだのは?", "じゃあ、いちばん稼いだのは、どんな人なのか？", "think", "jito", size=56, hold=2.6),
                L("答えは本編で!", "答えは、本編で確かめてほしいのだ！", "cheer", "star", size=60, hold=3.2)], show.a_tease, tail=1.2),
        ]
    if edition == "short2":
        all_, solo = d.speed["all"][0], d.speed["solo_manager"][0]
        return [
            Scene("b_hook", "つかみ", "上に題。1 人とエージェント 10 体。", [
                L("エージェント 10 体で 10 倍速い?", "AIエージェントを10体使えば、開発は10倍速くなるのか？　計算してみたのだ。", "think", "smile", size=52)], show.b_hook),
            Scene("b_bars", "速さの比較", "速さの横棒(人だけのチーム = 1)。人だけ・全員 AI・1 人 + 10 体。", [
                L(f"全員が AI を使うチーム: {all_:.1f} 倍", f"人だけのチームを1とすると、全員がAIを使うチームは、新しく作る開発で{all_:.1f}倍。", "point", "smile", size=50, hold=4.5),
                L(f"1 人 + 10 体: {solo:.1f} 倍", f"1人と10体は、{solo:.1f}倍。人だけのチームより、遅かったのだ。", "surprise", "surprise", size=54, hold=4.0),
                L(f"同時に動いていたのは 平均 {d.busy('solo'):.1f} 体", f"10体のうち、同時に動いていたのは、平均たったの{d.busy('solo'):.1f}体だったのだ。", "shrug", "trouble", size=46, hold=4.0)], show.b_bars),
            Scene("b_tease", "本編へ", "問いかけと「答えは本編で」の札。", [
                L("工夫すると どこまで速くなる?", "じゃあ、進め方を工夫すると、どこまで速くなるのか？", "think", "jito", size=50, hold=2.8),
                L("答えは本編で!", "答えは、本編で確かめてほしいのだ！", "cheer", "star", size=60, hold=3.2)], show.b_tease, tail=1.2),
        ]
    B, ref = d.bank, d.bank_ref
    return [
        Scene("x_hook", "つかみ", "上に題。大勢の開発者。", [
            L("銀行の巨大システムを AI にやらせたら", f"のべ{ref['human_pm'] / 1e4:.0f}万人月と言われる、銀行の巨大なシステム開発。AIにやらせたら、どうなるのか、試算してみたのだ。", "cheer", "joy", size=46)], show.x_hook),
        Scene("x_bars", "期間の比較", "完成までの期間の横棒。人だけ 4000 人・全員 AI(任せて確認)・全員 AI(工夫)。", [
            L(f"人だけ 4000 人: {B['human']['months']:.0f} か月", f"人だけ4000人で計算すると、{B['human']['months']:.0f}か月。", "point", "smile", size=52, hold=3.5),
            L(f"全員 AI でも {B['all']['months']:.0f} か月", f"全員がAIを使っても、全部任せて確かめるだけだと、{B['all']['months']:.0f}か月。ほとんど変わらないのだ。", "shrug", "trouble", size=52, hold=4.5),
            L(f"進め方を工夫すると {B['all_full']['months']:.0f} か月", f"進め方を工夫すると、{B['all_full']['months']:.0f}か月なのだ。", "idea", "smile", size=50, hold=3.5)], show.x_bars),
        Scene("x_tease", "本編へ", "問いかけと「答えは本編で」の札。", [
            L("人は何人まで減らせる?", "じゃあ、AIで、人は何人まで減らせるのか？", "think", "jito", size=54, hold=2.8),
            L("答えは本編で!", "答えは、本編で確かめてほしいのだ！", "cheer", "star", size=60, hold=3.2)], show.x_tease, tail=1.2),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, list(EDITIONS))
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show, ed = Short(), EDITIONS[args.edition]
    prod = Production(mv.HERE, show.d.video, build_scenes(show, args.edition), mv.TITLE, key=args.edition, label=ed["label"], out_name=ed["out"],
                      script_name=ed["script"], size=(W, H), command=f"make_short.py --edition {args.edition}")
    show.prod = prod
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
