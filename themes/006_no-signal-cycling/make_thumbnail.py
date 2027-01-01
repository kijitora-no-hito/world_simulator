"""YouTube 用サムネイルを作る。

    python make_thumbnail.py     # outputs/thumbnail.png(1280×720、前編)と outputs/thumbnail_short.png(1080×1920、縦型ショート)

地図とルートは動画と同じ素材(make_video.py --assets で焼いた画像と、run.py の出力)。解説役は Blender で 1 枚だけ描画する。
見出しの数値は計算の出力から取る。
"""

from __future__ import annotations

import json
import subprocess

from matplotlib import patheffects
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.show import REPO, find_blender

OUT, HERE = mv.OUT, mv.HERE
BG, GOLD, WHITE, DARK = "#2b3947", "#f2c230", "#ffffff", "#1c2530"


def narrator_still(video: dict, pose: str, expr: str, size: int = 1100):
    """解説役を指定のポーズ・表情で 1 枚描画して RGBA 配列で返す。使えなければ None。"""
    ch = video.get("character") or {}
    blender, model = find_blender(ch), (HERE / ch.get("model", "")).resolve()
    if not blender or not model.is_file():
        return None
    out = OUT / f"thumbnail_narrator_{pose}_{expr}"
    out.mkdir(exist_ok=True)
    tl = {"fps": 30, "size": [size, size], "frames": [30], "cues": [{"t": 0.0, "pose": pose, "expr": expr}], "mouth": [0.9] * 40}
    (out / "timeline.json").write_text(json.dumps(tl), encoding="utf-8")
    script = REPO / "common" / "video" / "blender_narrator.py"
    subprocess.run([blender, "-b", "--python", str(script), "--", str(model), str((HERE / ch["rig"]).resolve()), str(out / "timeline.json"), str(out)],
                   check=True, capture_output=True)
    return plt.imread(out / "00030.png")


def headline(show, x, y, s, px, ha="left"):
    """金色の縁取り文字。"""
    t = show.ov.text(x, y, s, fontsize=px * 0.72, color=GOLD, ha=ha, va="center", weight="bold", zorder=25,
                     path_effects=[patheffects.withStroke(linewidth=px * 0.16, foreground="#0c0f12")])
    show.tmp.append(t)


def course_on_map(show, rect) -> None:
    """23 区の色分けの地図に、走るコースを重ねる。"""
    show.map("all", "all_strict_major", rect=rect)
    c = show.a["course"][0]
    X, Y = show.pt("all", c["xy"], rect)
    show.line(X, Y, WHITE, 11, z=14)
    show.route("all", 0, rect=rect, lw=6.0, marks=())
    show.circle(float(X[0]), float(Y[0]), 13, WHITE, ec=mv.BLUE, lw=4, z=18)
    i = c["go_end"]
    show.circle(float(X[i]), float(Y[i]), 13, WHITE, ec="#12a3a3", lw=4, z=18)


def tall(narrator) -> None:
    """縦型ショート用(1080×1920)。右下と下端はショートの操作ボタンと題名に隠れるので、文字は上から 2/3 までに置く。"""
    import make_short as ms

    show = ms.Short()
    c0 = show.d.course[0]
    W, H = ms.W, ms.H
    show.fig.set_facecolor(BG)
    headline(show, W / 2, 1790, "信号なしで", 150, ha="center")
    headline(show, W / 2, 1625, "どこまで走れる?", 124, ha="center")
    show.rect(40, 1400, 1000, 130, mv.RED, r=26, z=5)
    show.text(W / 2, 1465, f"東京 23 区  {c0['length_km']:.0f} km で 信号 {c0['signals']:.0f} か所", 52, WHITE, weight="bold")
    course_on_map(show, (40, 440, 1000, 930))
    if narrator is not None:
        ob = OffsetImage(narrator, zoom=0.5, resample=True)
        show.ov.add_artist(AnnotationBbox(ob, (0.7, -0.02), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=30))
    show.fig.savefig(OUT / "thumbnail_short.png", dpi=W / show.fig.get_size_inches()[0], facecolor=BG)
    print(OUT / "thumbnail_short.png")


def main():
    setup_japanese_font()
    show = mv.Show()                       # 1920×1080 の座標で描き、1280×720 で保存する
    c0 = show.d.course[0]
    narrator = narrator_still(show.d.video, "think", "smile")
    show.fig.set_facecolor(BG)
    course_on_map(show, (985, 270, 840, 781))
    headline(show, 60, 950, "信号なしで", 170)
    headline(show, 60, 760, "どこまで", 170)
    headline(show, 60, 570, "走れる?", 170)
    show.rect(60, 300, 900, 140, mv.RED, r=28, z=5)
    show.text(510, 370, f"{c0['length_km']:.0f} km で 信号 {c0['signals']:.0f} か所", 66, WHITE, weight="bold")
    show.rect(60, 170, 900, 84, WHITE, r=20, z=5)
    show.text(510, 212, "東京 23 区の道を、地図のデータで全部調べた", 36, DARK, weight="bold")
    show.bike(210, 35, 20, phase=0.9, color=WHITE)
    show.text(330, 80, "前編: ルートを作る", 34, WHITE, ha="left", weight="bold")
    if narrator is not None:
        ob = OffsetImage(narrator, zoom=0.55, resample=True)
        show.ov.add_artist(AnnotationBbox(ob, (0.905, -0.03), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=30))
    show.fig.savefig(OUT / "thumbnail.png", dpi=100 * 1280 / 1920, facecolor=BG)
    print(OUT / "thumbnail.png")
    tall(narrator)


if __name__ == "__main__":
    main()
