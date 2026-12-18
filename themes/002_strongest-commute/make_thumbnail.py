"""YouTube 用サムネイル(1280×720)を作る。

    python make_thumbnail.py     # outputs/thumbnail.png、thumbnail_digest.png、thumbnail_short.png(縦型ショート用、1080×1920)

絵は動画と同じ部品(棒人間・乗り物・大砲)で描き、解説役は Blender で 1 枚だけ描画する。
見出しの数値(人間大砲の飛距離の頭打ち)はシミュレーション出力から取る。
"""

from __future__ import annotations

import json
import subprocess

from matplotlib import patheffects
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Rectangle

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.show import REPO, find_blender

OUT, HERE = mv.OUT, mv.HERE


def narrator_still(d, pose, expr, size=1100):
    """解説役を指定のポーズ・表情で 1 枚描画して RGBA 配列で返す。使えなければ None。"""
    ch = d.video.get("character") or {}
    blender, model = find_blender(ch), (HERE / ch.get("model", "")).resolve()
    if not blender or not model.is_file():
        return None
    out = OUT / "thumbnail_narrator"
    out.mkdir(exist_ok=True)
    tl = {"fps": 30, "size": [size, size], "frames": [30], "cues": [{"t": 0.0, "pose": pose, "expr": expr}], "mouth": [0.9] * 40}
    (out / "timeline.json").write_text(json.dumps(tl), encoding="utf-8")
    script = REPO / "common" / "video" / "blender_narrator.py"
    subprocess.run([blender, "-b", "--python", str(script), "--", str(model), str((HERE / ch["rig"]).resolve()), str(out / "timeline.json"), str(out)],
                   check=True, capture_output=True)
    return plt.imread(out / "00030.png")


def draw(d, narrator, badge=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, mv.W)
    ax.set_ylim(0, mv.H)
    ax.axis("off")
    ax.add_patch(Rectangle((-1, -1), 18, 11, color="#2b3947", zorder=0))
    ax.add_patch(Rectangle((-1, -1), 18, 2.6, color="#1a2026", zorder=1))
    stroke = lambda w: [patheffects.withStroke(linewidth=w, foreground="#0c0f12")]
    # 乗り物の列と、大砲から飛ぶ棒人間
    mv.draw_mode(ax, "walk", 0.9, 1.6, 1.3, 0.6)
    mv.bike(ax, 2.6, 1.6, 1.4, 0.8)
    mv.car(ax, 4.9, 1.6, 1.4)
    mv.horse(ax, 7.3, 1.6, 1.3, 0.9)
    tip = mv.cannon(ax, 9.3, 1.6, 2.1, 46)
    ax.add_patch(plt.Circle(tuple(tip), 0.45, color=mv.GOLD, alpha=0.85, zorder=30))
    mv.stick(ax, 11.3, 5.2, 1.3, 0.6, arm="up", z=32, mood=-1)
    ax.plot([tip[0], 11.0], [tip[1], 5.6], color=mv.GOLD, lw=4, ls=(0, (2, 3)), zorder=29)
    if narrator is not None:
        box = OffsetImage(narrator, zoom=72 / 100 * 0.62, resample=True)
        ax.add_artist(AnnotationBbox(box, (0.86, -0.03), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=40))
    ax.text(0.4, 7.95, "最強の通勤手段", fontsize=74, color=mv.GOLD, fontweight="bold", path_effects=stroke(18), zorder=50, va="center")
    ax.text(0.4, 6.45, "決めてみた", fontsize=74, color=mv.GOLD, fontweight="bold", path_effects=stroke(18), zorder=50, va="center")
    rmax = max(float(x["range_m"]) for x in d.cannon) / 1000
    ax.add_patch(FancyBboxPatch((0.3, 4.15), 8.6, 1.1, boxstyle="round,pad=0.0,rounding_size=0.15", color=mv.RED, zorder=49))
    ax.text(4.6, 4.7, f"人間大砲は {rmax:.1f} km しか飛ばない", fontsize=31, color="#ffffff", fontweight="bold", ha="center", va="center", zorder=50)
    ax.add_patch(FancyBboxPatch((9.7, 8.0), 6.0, 0.8, boxstyle="round,pad=0.0,rounding_size=0.15", color="#ffffff", zorder=49))
    ax.text(12.7, 8.4, "徒歩〜人間大砲 23 手段を計算", fontsize=21, color="#1c2530", fontweight="bold", ha="center", va="center", zorder=50)
    if badge:
        ax.add_patch(FancyBboxPatch((11.3, 6.95), 4.4, 0.85, boxstyle="round,pad=0.0,rounding_size=0.15", color=mv.GREEN, zorder=49))
        ax.text(13.5, 7.37, badge, fontsize=25, color="#10321f", fontweight="bold", ha="center", va="center", zorder=50)
    return fig


def draw_short(d, narrator):
    """縦型ショート用(1080×1920)。右下と下端はショートの操作ボタンと題名に隠れるので、文字は上から 2/3 までに置く。"""
    W, H = 9.0, 16.0
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((-1, -1), W + 2, H + 2, color="#2b3947", zorder=0))
    ax.add_patch(Rectangle((-1, -1), W + 2, 6.3, color="#1a2026", zorder=1))
    stroke = lambda w: [patheffects.withStroke(linewidth=w, foreground="#0c0f12")]
    ax.text(W / 2, 14.55, "人間大砲で", fontsize=104, color=mv.GOLD, fontweight="bold", path_effects=stroke(22), zorder=50, ha="center", va="center")
    ax.text(W / 2, 12.85, "通勤できる？", fontsize=104, color=mv.GOLD, fontweight="bold", path_effects=stroke(22), zorder=50, ha="center", va="center")
    rmax = max(float(x["range_m"]) for x in d.cannon) / 1000
    ax.add_patch(FancyBboxPatch((0.45, 10.75), W - 0.9, 1.15, boxstyle="round,pad=0.0,rounding_size=0.18", color=mv.RED, zorder=49))
    ax.text(W / 2, 11.32, f"どれだけ速く撃っても {rmax:.1f} km", fontsize=46, color="#ffffff", fontweight="bold", ha="center", va="center", zorder=50)
    # 大砲から飛ぶ棒人間と、ほかの手段
    tip = mv.cannon(ax, 1.7, 5.3, 2.6, 52)
    ax.add_patch(plt.Circle(tuple(tip), 0.55, color=mv.GOLD, alpha=0.85, zorder=30))
    ax.plot([tip[0], 6.35], [tip[1], 8.9], color=mv.GOLD, lw=6, ls=(0, (2, 3)), zorder=29)
    mv.stick(ax, 6.9, 7.0, 1.3, 0.6, arm="up", z=32, mood=-1)
    mv.bike(ax, 1.3, 2.9, 1.5, 0.8)
    mv.car(ax, 7.4, 2.9, 1.5)
    if narrator is not None:
        box = OffsetImage(narrator, zoom=72 / 100 * 0.72, resample=True)
        ax.add_artist(AnnotationBbox(box, (0.5, 0.0), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=40))
    ax.add_patch(FancyBboxPatch((0.9, 15.42), W - 1.8, 0.42, boxstyle="round,pad=0.0,rounding_size=0.12", color="#ffffff", zorder=49))
    ax.text(W / 2, 15.63, "最強の通勤手段を 計算で決めてみた", fontsize=27, color="#1c2530", fontweight="bold", ha="center", va="center", zorder=50)
    return fig


def main():
    setup_japanese_font()
    plt.rcParams["font.weight"] = "bold"
    d = mv.Data()
    narrator = narrator_still(d, "surprise", "surprise")
    for name, badge in (("thumbnail.png", None), ("thumbnail_digest.png", "ダイジェスト版")):
        fig = draw(d, narrator, badge)
        fig.savefig(OUT / name, dpi=100)
        plt.close(fig)
        print(OUT / name)
    fig = draw_short(d, narrator)
    fig.savefig(OUT / "thumbnail_short.png", dpi=100)
    plt.close(fig)
    print(OUT / "thumbnail_short.png")


if __name__ == "__main__":
    main()
