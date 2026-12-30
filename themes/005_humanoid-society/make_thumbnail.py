"""YouTube 用サムネイルを作る。

    python make_thumbnail.py     # outputs/thumbnail.png(1280×720、本編)と outputs/thumbnail_short.png(1080×1920、縦型ショート)

絵は動画と同じ部品(ずんだもんを思わせる見た目のロボット。自作の図形)。解説役は Blender で 1 枚だけ描画する。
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


def tall():
    """縦型ショート用(1080×1920)。右下と下端はショートの操作ボタンと題名に隠れるので、文字は上から 2/3 までに置く。"""
    import make_short as ms

    show = ms.Short()
    d = show.d
    e, g, up = d.energy[("home", "中央")], d.cfg["giant_town"], d.up
    W, H = ms.W, ms.H
    show.fig.set_facecolor(BG)
    show.rect(0, 0, W, H, BG, z=1)
    headline(show, W / 2, 1790, "二足歩行ロボット", 112, ha="center")
    headline(show, W / 2, 1625, "普及したら?", 150, ha="center")
    show.rect(40, 1400, 1000, 130, mv.RED, r=26, z=5)
    show.text(W / 2, 1465, f"電池は 24 時間もたない(1 日 {e['daily_kwh']:.1f} kWh)", 46, WHITE, weight="bold")
    show.rect(40, 640, 1000, 730, mv.PAPER, r=30, z=2)          # 巨大ロボットと 6 階建ての建物を並べる明るい板
    ground, sc = 690, 33.0                                       # 1 m = 33 画素
    show.line([70, 1010], [ground, ground], DARK, 3)
    show.robot(330, ground, g["height_m"] * sc, mv.ZUN_GREEN, 1.2, z=12)
    for k in range(int(up["stand_floors"])):
        show.rect(640, ground + k * 3.0 * sc, 170, 3.0 * sc, "#c9cfd4", ec="#8b989f", lw=1.5, z=5)
        show.text(725, ground + (k + 0.5) * 3.0 * sc, f"{k + 1} 階", 26, DARK)
    for k in range(2):                                           # 等身大のロボット
        show.robot(880 + k * 80, ground, 1.7 * sc, mv.ZUN_GREEN, 0.8 + k * 1.3, z=9)
    show.rect(600, 1290, 420, 62, WHITE, r=18, z=6)
    show.text(810, 1321, f"{g['height_m']:.0f} m の巨大ロボも", 32, DARK, weight="bold")
    narrator = narrator_still(d.video, "think", "smile")
    if narrator is not None:
        ob = OffsetImage(narrator, zoom=0.62, resample=True)
        show.ov.add_artist(AnnotationBbox(ob, (0.36, -0.02), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=30))
    show.fig.savefig(OUT / "thumbnail_short.png", dpi=W / show.fig.get_size_inches()[0], facecolor=BG)
    print(OUT / "thumbnail_short.png")


def main():
    setup_japanese_font()
    show = mv.Show()                       # 1920×1080 の座標で描き、1280×720 で保存する
    d = show.d
    e = d.energy[("home", "中央")]
    show.fig.set_facecolor(BG)
    show.rect(0, 0, 1920, 1080, BG, z=1)
    show.rect(60, 60, 1280, 420, mv.PAPER, r=30, z=2)          # ロボットを並べる明るい板
    for k, h in enumerate((300, 300, 300)):
        show.robot(230 + k * 240, 95, h, mv.ZUN_GREEN, phase=0.8 + k * 1.3)
    show.robot(1110, 90, 310, mv.RED, phase=1.2)               # 大きいロボット(巨大化の話)
    show.text(1110, 448, "巨大ロボも", 30, DARK, weight="bold")

    headline(show, 60, 960, "二足歩行ロボット", 150)
    headline(show, 60, 790, "普及したら?", 160)
    show.rect(60, 520, 1280, 140, mv.RED, r=28, z=5)
    show.text(700, 590, f"いまの電池では 24 時間動けない(1 日 {e['daily_kwh']:.1f} kWh)", 50, WHITE, weight="bold")
    show.rect(1420, 960, 440, 80, WHITE, r=20, z=5)
    show.text(1640, 1000, "1 台からまち全体まで計算", 30, DARK, weight="bold")
    narrator = narrator_still(d.video, "think", "smile")
    if narrator is not None:
        ob = OffsetImage(narrator, zoom=0.75, resample=True)
        show.ov.add_artist(AnnotationBbox(ob, (0.865, -0.03), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=30))
    show.fig.savefig(OUT / "thumbnail.png", dpi=100 * 1280 / 1920, facecolor=BG)
    print(OUT / "thumbnail.png")
    tall()


if __name__ == "__main__":
    main()
