"""YouTube 用サムネイル(1280×720)を作る。

    python make_thumbnail.py     # outputs/thumbnail.png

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

    def headline(x, y, s, px):
        t = show.ov.text(x, y, s, fontsize=px * 0.72, color=GOLD, ha="left", va="center", weight="bold", zorder=25,
                         path_effects=[patheffects.withStroke(linewidth=px * 0.16, foreground="#0c0f12")])
        show.tmp.append(t)

    headline(60, 960, "二足歩行ロボット", 150)
    headline(60, 790, "普及したら?", 160)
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


if __name__ == "__main__":
    main()
