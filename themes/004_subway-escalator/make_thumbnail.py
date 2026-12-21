"""YouTube 用サムネイル(1280×720)を作る。

    python make_thumbnail.py     # outputs/thumbnail.png

絵は計算の記録(片側を空ける乗り方、ドアが開いてから 100 秒後)を動画と同じ描画で描き、解説役は Blender で 1 枚だけ描画する。
見出しの数値は計算の出力から取る。
"""

from __future__ import annotations

import json
import subprocess

from matplotlib import patheffects
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.show import REPO, find_blender
from stationviz.scene import KX, Record, View

OUT, HERE = mv.OUT, mv.HERE
BG, GOLD, RED, WHITE, DARK = "#2b3947", "#f2c230", mv.RED, "#ffffff", "#1c2530"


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
    d = mv.Data()
    w, s2 = d.basic["walk_right"], d.basic["stand_both"]
    ra, rb = d.risk["walk_right"], d.risk["stand_both"]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, 1280)
    ov.set_ylim(0, 720)
    ov.axis("off")
    ov.patch.set_alpha(0)

    def box(x, y, bw, bh, fc, r=14):
        ov.add_patch(FancyBboxPatch((x + r, y + r), bw - 2 * r, bh - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec="none", zorder=1))

    def headline(x, y, s, px):
        ov.text(x, y, s, fontsize=px * 0.72, color=GOLD, ha="left", va="center", weight="bold", zorder=5,
                path_effects=[patheffects.withStroke(linewidth=px * 0.16, foreground="#0c0f12")])

    # 絵: 乗り口の拡大(棒人間の線が暗い地に沈まないよう、明るい板の上に描く)
    rect = [0.03, 0.05, 0.70, 0.40]
    ax = fig.add_axes(rect, zorder=2)
    r = Record(OUT / "record_1_walk_right.npz")
    x0, span = r.xe[0] - 11, 30.0
    y0 = KX * x0 - 0.6
    View(ax, r, (x0, x0 + span), (y0, y0 + span * rect[3] * 720 / (rect[2] * 1280)), person=1.0, lw=2.4).update(100.0)
    ax.axis("on")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#dde4df")

    headline(40, 640, "エスカレーター", 104)
    headline(40, 520, "歩く? 止まる?", 112)
    box(40, 345, 900, 96, RED)
    ov.text(490, 393, f"歩くと {s2['q50_s'] - w['q50_s']:.0f} 秒早い。でも つまずく人は {ra[0] / rb[0]:.1f} 倍", fontsize=30, color=WHITE, ha="center", va="center", weight="bold", zorder=5)
    box(930, 640, 320, 56, WHITE)
    ov.text(1090, 668, f"{d.n} 人の駅で計算", fontsize=22, color=DARK, ha="center", va="center", weight="bold", zorder=5)
    narrator = narrator_still(d.video, "think", "jito")
    if narrator is not None:
        ob = OffsetImage(narrator, zoom=0.50, resample=True)
        ov.add_artist(AnnotationBbox(ob, (0.865, -0.03), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=6))
    fig.savefig(OUT / "thumbnail.png", dpi=100, facecolor=fig.get_facecolor())
    print(OUT / "thumbnail.png")


if __name__ == "__main__":
    main()
