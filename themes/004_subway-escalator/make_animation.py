"""計算の記録から、駅の中を人が歩くアニメーションを作る(ナレーションなしの素材)。

    python make_animation.py                       # 記録のある全部の案
    python make_animation.py --only 1_walk_right   # 1 つだけ
    python make_animation.py --preview 20 60 120   # 動画にせず、指定の時刻 [s] の静止画を outputs/anim/preview/ に出す
    python make_animation.py --compare             # ①〜④を 1 画面に並べた比較

run.py --only record の出力(outputs/record_*.npz)が要る。上の段は駅の全体、下の段は B4→B3 の乗り口の拡大。
色は乗り方(青 = 立つ、赤 = 歩く、緑 = 階段、紫 = 乗り物)。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video.encoder import VideoWriter, figure_to_rgb  # noqa: E402
from stationviz.scene import COL, INK, KX, PAPER, Record, View, proj  # noqa: E402

OUT = HERE / "outputs"
ANIM = OUT / "anim"
TITLES = {"1_walk_right": "① 片側を空けて、右を歩く", "2_stand_both": "② 両側とも立つ", "3_walk_both": "③ 両側とも歩く", "4_stairs_only": "④ エスカレーターをやめて全部階段",
          "5_less_down": "⑤ 下りを 1 列に減らして、上りを 1 列増やす", "6_through": "⑥ ホームから動く床でつなぐ(電車待ちの人が運ばれる)",
          "catapult_cable": "二段カタパルト + ケーブルのリフト", "paternoster": "循環式エレベーター", "big_lift": "大型エレベーター"}
LEGEND = [("立つ", COL["stand"]), ("歩く", COL["walk"]), ("階段", COL["stairs"]), ("乗り物", COL["ride"]), ("電車を待つ人", COL["waiting"]), ("運ばれた人", COL["carried"])]
RENAME = {"catapult_cable": {"立つ": "リフトにぶら下がる", "乗り物": "カタパルト"}}


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


class Single:
    """1 つの案: 上に全体、下に乗り口の拡大。"""

    def __init__(self, name: str, size=(1920, 1080)):
        self.name, self.rec = name, Record(OUT / f"record_{name}.npz")
        r = self.rec
        self.fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=PAPER)
        total = r.x0[2] + r.length[2]
        top = self.fig.add_axes([0.01, 0.555, 0.98, 0.365])
        self.wide = View(top, r, (-10, total + 12), (-3.2, (total + 22) * 0.365 * size[1] / (0.98 * size[0]) - 3.2), person=1.0, lw=1.0)
        low = self.fig.add_axes([0.01, 0.02, 0.98, 0.53])
        x0 = r.xe[0] - 20
        span = 66.0
        y0 = KX * x0 - 3.0
        self.close = View(low, r, (x0, x0 + span), (y0, y0 + span * 0.53 * size[1] / (0.98 * size[0])), person=1.0, lw=1.9)
        self.fig.text(0.02, 0.955, TITLES.get(name, name), fontsize=30, color=INK, weight="bold", va="center")
        self.hud = self.fig.text(0.98, 0.955, "", fontsize=22, color=INK, ha="right", va="center")
        x = 0.02
        used = set(r.kind[0].tolist()) | set(r.kind[1].tolist())
        for k, (label, col) in enumerate(LEGEND):
            if (k < 4 and k not in used) or (k >= 4 and r.n == r.n_pass):
                continue
            label = RENAME.get(name, {}).get(label, label)
            self.fig.text(x, 0.045, "●", color=col, fontsize=20, va="center")
            self.fig.text(x + 0.014, 0.045, label, color=INK, fontsize=17, va="center")
            x += 0.03 + 0.012 * len(label)
        for ax, label, y in ((top, "駅の全体", 0.03), (low, "B4→B3 の乗り口(拡大)", 0.93)):
            ax.text(0.005, y, label, transform=ax.transAxes, fontsize=14, color="#5b6770")
        for k, label in enumerate(("B4", "B3", "B2 改札")):
            px, py = proj(r.x0[k] + r.length[k] * (0.03 if k == 0 else 0.5), r.yoff[k] + r.width[k], r.z[k])
            top.text(float(px), float(py) + 1.2, label, fontsize=13, color="#5b6770", ha="center")
        self.duration = r.duration

    def draw(self, t: float) -> None:
        r = self.rec
        self.wide.update(t)
        self.close.update(t)
        s = r.series[min(int(t), len(r.series) - 1)]
        self.hud.set_text(f"{clock(t)}  ホーム {int(s[1]):3d} 人  改札を出た {int(s[6]):3d} / {r.n_pass} 人")


class Compare:
    """①〜④を 2 × 2 に並べる。"""

    def __init__(self, names: list[str], size=(1920, 1080)):
        self.recs = [Record(OUT / f"record_{n}.npz") for n in names]
        self.fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=PAPER)
        self.views, self.huds = [], []
        for k, (n, r) in enumerate(zip(names, self.recs)):          # 2 × 2。ホームは乗り口の手前 20 m から先だけを見せる
            col, row = k % 2, k // 2
            ax = self.fig.add_axes([0.005 + col * 0.5, 0.47 - row * 0.465, 0.49, 0.455])
            x0, x1 = r.xe[0] - 22, r.x0[2] + r.length[2] + 8
            y0 = KX * x0 - 2.5
            self.views.append(View(ax, r, (x0, x1), (y0, y0 + (x1 - x0) * 0.455 * size[1] / (0.49 * size[0])), person=1.0, lw=1.2))
            ax.text(0.02, 0.93, TITLES.get(n, n), transform=ax.transAxes, fontsize=21, color=INK, weight="bold")
            self.huds.append(ax.text(0.02, 0.84, "", transform=ax.transAxes, fontsize=17, color=INK))
        self.clock = self.fig.text(0.98, 0.965, "", fontsize=24, color=INK, ha="right", va="center")
        self.fig.text(0.02, 0.965, f"同じ {self.recs[0].n_pass} 人が降りて、改札を出るまで", fontsize=26, color=INK, weight="bold", va="center")
        self.duration = max(r.duration for r in self.recs)

    def draw(self, t: float) -> None:
        self.clock.set_text(clock(t))
        for v, r, hud in zip(self.views, self.recs, self.huds):
            v.update(min(t, r.duration - 0.6))
            s = r.series[min(int(t), len(r.series) - 1)]
            done = int(s[6]) if t < r.duration else r.n_pass
            hud.set_text(f"ホーム {int(s[1]) if t < r.duration else 0:3d} 人   改札を出た {done:3d} 人" + ("   全員出た" if done >= r.n_pass else ""))


def render(scene, path: Path, fps: int, speed: float, tail: float = 1.5) -> None:
    w, h = (int(v * scene.fig.dpi) for v in scene.fig.get_size_inches())
    n = int((scene.duration / speed + tail) * fps)
    with VideoWriter(path, w, h, fps=fps) as vw:
        for i in range(n):
            scene.draw(min(i / fps * speed, scene.duration - 0.6))
            vw.write(figure_to_rgb(scene.fig))
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--records", help="記録のあるフォルダ(既定は outputs)")
    args = ap.parse_args()
    global OUT
    if args.records:
        OUT = Path(args.records)
    setup_japanese_font()
    V = yaml.safe_load((HERE / "config" / "video.yaml").read_text(encoding="utf-8"))
    speed, fps = args.speed or V["animation_speed"], V["fps"]
    ANIM.mkdir(parents=True, exist_ok=True)
    names = args.only or sorted(p.stem[len("record_"):] for p in OUT.glob("record_*.npz"))
    scenes = [("compare", lambda: Compare(["1_walk_right", "2_stand_both", "3_walk_both", "4_stairs_only"]))] if args.compare else [(n, lambda n=n: Single(n)) for n in names]
    for name, build in scenes:
        scene = build()
        if args.preview is not None:
            (ANIM / "preview").mkdir(exist_ok=True)
            for t in args.preview or [30, 90, 150]:
                scene.draw(min(t, scene.duration - 0.6))
                p = ANIM / "preview" / f"{name}_{int(t):03d}.png"
                scene.fig.savefig(p, dpi=100, facecolor=scene.fig.get_facecolor())
                print(p)
        else:
            render(scene, ANIM / f"{name}.mp4", fps, speed)
        plt.close(scene.fig)


if __name__ == "__main__":
    main()
