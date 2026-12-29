"""まちの計算の記録から、小さなロボットがまちを行き来するアニメーションを作る(ナレーションなしの素材)。

    python make_animation.py                    # 記録のある全部の場合(outputs/anim/town_*.mp4)
    python make_animation.py --only base        # 1 つだけ
    python make_animation.py --preview 9 13 20  # 動画にせず、指定の時刻 [時] の静止画を outputs/anim/preview/ に出す

run.py の出力(outputs/record_town_*.npz)が要る。位置は模式的なもの(距離だけが計算の値)。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video.encoder import VideoWriter, figure_to_rgb  # noqa: E402
from humanoidviz.town_scene import COL, INK, LEGEND, PAPER, TownRecord, TownView  # noqa: E402

OUT = HERE / "outputs"
ANIM = OUT / "anim"


class TownAnim:
    def __init__(self, name: str, size=(1920, 1080)):
        self.rec = TownRecord(OUT / f"record_town_{name}.npz")
        r = self.rec
        self.fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=PAPER)
        ax = self.fig.add_axes([0.005, 0.02, 0.73, 0.90])
        self.view = TownView(ax, r, icon=70.0, lw=1.1)
        self.fig.text(0.02, 0.955, r.meta["label"], fontsize=27, color=INK, weight="bold", va="center")
        self.clock = self.fig.text(0.985, 0.955, "", fontsize=24, color=INK, ha="right", va="center")
        self.fig.text(0.748, 0.90, f"ロボット {r.n:,} 台 / まちの充電器 {r.meta['public_chargers']} 基 / 技術者 {r.meta['technicians']} 人", fontsize=13, color=INK, va="center")
        self.rows = []
        for k, (label, col) in enumerate(LEGEND):
            y = 0.845 - k * 0.047
            self.fig.text(0.748, y, "●", color=col, fontsize=18, va="center")
            self.fig.text(0.768, y, label, color=INK, fontsize=16, va="center")
            self.rows.append(self.fig.text(0.985, y, "", color=INK, fontsize=17, va="center", ha="right"))
        self.fig.text(0.748, 0.03, "位置は模式的(距離だけが計算の値)", fontsize=12, color="#5b6770")
        # 1 日の流れ(状態ごとの台数)
        self.chart = self.fig.add_axes([0.775, 0.10, 0.205, 0.33], facecolor=PAPER)
        t = np.arange(r.steps) * r.dt / 60
        s = r.series
        ys = [s[:, 5], s[:, 8], s[:, 9] + s[:, 10], s[:, 1] + s[:, 2] + s[:, 3] + s[:, 4] + s[:, 7]]
        self.chart.stackplot(t, *ys, colors=[COL["queue"], COL["down"], COL["wait"], COL["walk"]], alpha=0.9)
        self.chart.set_xlim(0, t[-1])
        self.chart.set_xlabel("時刻 [時](2 日ぶん)", fontsize=11)
        self.chart.set_ylabel("家の外にいる・動けない台数", fontsize=11)
        self.chart.tick_params(labelsize=10)
        self.cursor = self.chart.axvline(0, color=INK, lw=1.2)
        self.duration_min = r.duration_min

    def draw(self, minute: float) -> None:
        s = self.view.update(minute)
        day, m = divmod(int(minute), 1440)
        self.clock.set_text(f"{day + 1} 日目 {m // 60:02d}:{m % 60:02d}")
        work = int(((self.rec.at(minute)[1].astype(str)) == "work").sum())
        vals = [work, s[1] + s[2] + s[3], s[4] + s[7], s[5], s[6], s[8], s[9], s[10]]
        for row, v in zip(self.rows, vals):
            row.set_text(f"{int(v):,} 台")
        self.cursor.set_xdata([minute / 60, minute / 60])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--seconds", type=float, default=60.0, help="動画の長さ(2 日ぶんをこの秒数で見せる)")
    args = ap.parse_args()
    setup_japanese_font()
    ANIM.mkdir(parents=True, exist_ok=True)
    names = args.only or sorted(p.stem[len("record_town_"):] for p in OUT.glob("record_town_*.npz"))
    for name in names:
        a = TownAnim(name)
        if args.preview is not None:
            (ANIM / "preview").mkdir(exist_ok=True)
            for h in args.preview or [9, 13, 20]:
                a.draw(h * 60)
                p = ANIM / "preview" / f"town_{name}_{int(h):02d}.png"
                a.fig.savefig(p, dpi=100, facecolor=a.fig.get_facecolor())
                print(p)
        else:
            fps = 30
            n = int(args.seconds * fps)
            with VideoWriter(ANIM / f"town_{name}.mp4", 1920, 1080, fps=fps) as vw:
                for i in range(n):
                    a.draw(i / n * (a.duration_min - 6))
                    vw.write(figure_to_rgb(a.fig))
            print(ANIM / f"town_{name}.mp4")
        plt.close(a.fig)


if __name__ == "__main__":
    main()
