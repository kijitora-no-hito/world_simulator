"""YouTube 用サムネイル(1280×720)を作る。

    python make_thumbnail.py     # outputs/thumbnail.png と outputs/thumbnail_digest.png

絵は動画と同じ部品(棒人間・傘・雨)で描き、解説役は Blender で 1 枚だけ描画する。
見出しの数値(「風速 6 m/s で傘なしと同じ」)はシミュレーション出力で成り立つときだけ出す。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Rectangle

import make_video as mv
from common.report.plotting import plt, setup_japanese_font

OUT = mv.OUT
HERE = mv.HERE


def narrator_still(d, pose, expr, size=1100):
    """解説役を指定のポーズ・表情で 1 枚描画して RGBA 配列で返す。"""
    ch = d.video["character"]
    out = OUT / "thumbnail_narrator"
    out.mkdir(exist_ok=True)
    tl = {"fps": 30, "size": [size, size], "frames": [30], "cues": [{"t": 0.0, "pose": pose, "expr": expr}], "mouth": [0.9] * 40}
    (out / "timeline.json").write_text(json.dumps(tl), encoding="utf-8")
    script = HERE.parents[1] / "common" / "video" / "blender_narrator.py"
    subprocess.run([mv.find_blender(ch), "-b", "--python", str(script), "--", str((HERE / ch["model"]).resolve()), str((HERE / ch["rig"]).resolve()),
                    str(out / "timeline.json"), str(out)], check=True, capture_output=True)
    return plt.imread(out / "00030.png")


def draw(d, narrator, badge=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-3.3, 5.1)
    ax.set_ylim(-0.95, 3.775)
    ax.axis("off")
    ax.add_patch(Rectangle((-4, -2), 10, 7, color="#2b3947", zorder=0))
    ax.add_patch(Rectangle((-4, -2), 10, 2, color="#1a2026", zorder=1))
    stroke = lambda w: [patheffects.withStroke(linewidth=w, foreground="#0c0f12")]

    # 雨(風速 10 m/s)と、まっすぐ持った標準傘
    wind = 10.0
    rng = np.random.default_rng(7)
    rain = mv.Rain(330, rng)
    lines = mv.umbrella_lines(d.shapes["standard"])
    for _ in range(90):
        rain.step(1 / 30, wind, mv.segments_of(lines), 0.0)
    tail = rain.pos - rain.vel * 0.035
    ax.add_collection(LineCollection(np.stack([tail, rain.pos], axis=1), colors=mv.RAIN, linewidths=3.2, alpha=0.8, zorder=10))
    mv.draw_umbrella(ax, lines)
    mv.person(ax, mood=1.0, leg_wet=1.0)
    ax.annotate("", xy=(-0.24, 0.5), xytext=(-1.2, 1.05), arrowprops=dict(arrowstyle="-|>", color=mv.RED, lw=7, mutation_scale=38), zorder=30)
    ax.text(-1.15, 1.2, "びしょ濡れ", fontsize=38, color=mv.RED, fontweight="bold", path_effects=stroke(10), zorder=31, va="center", ha="right")

    # 解説役
    box = OffsetImage(narrator, zoom=72 / 100 * 0.64, resample=True)
    ax.add_artist(AnnotationBbox(box, (0.82, -0.03), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=40))

    # 見出し
    ax.text(0.03, 0.875, "その傘、", transform=ax.transAxes, fontsize=68, color=mv.GOLD, fontweight="bold", path_effects=stroke(18), zorder=50, va="center")
    ax.text(0.03, 0.71, "ほんとに最適？", transform=ax.transAxes, fontsize=68, color=mv.GOLD, fontweight="bold", path_effects=stroke(18), zorder=50, va="center")
    same = abs(d.lower("standard", 6, tilt=0) - d.lower("none", 6)) < 0.05
    claim = "風速6m/sで「傘なし」と同じ濡れ方" if same else "風が吹くと脚はほとんど守れない"
    ax.add_patch(FancyBboxPatch((0.02, 0.045), 0.63, 0.125, transform=ax.transAxes, boxstyle="round,pad=0.005,rounding_size=0.015", color=mv.RED, zorder=49))
    ax.text(0.335, 0.107, claim, transform=ax.transAxes, fontsize=31, color="#ffffff", fontweight="bold", ha="center", va="center", zorder=50)
    ax.add_patch(FancyBboxPatch((0.60, 0.865), 0.385, 0.105, transform=ax.transAxes, boxstyle="round,pad=0.005,rounding_size=0.015", color="#ffffff", zorder=49))
    ax.text(0.7925, 0.917, "物理シミュレーションで検証", transform=ax.transAxes, fontsize=22, color="#1c2530", fontweight="bold", ha="center", va="center", zorder=50)
    if badge:
        ax.add_patch(FancyBboxPatch((0.66, 0.745), 0.325, 0.1, transform=ax.transAxes, boxstyle="round,pad=0.005,rounding_size=0.015", color=mv.GREEN, zorder=49))
        ax.text(0.8225, 0.795, badge, transform=ax.transAxes, fontsize=26, color="#10321f", fontweight="bold", ha="center", va="center", zorder=50)
    return fig


def main():
    setup_japanese_font()
    plt.rcParams["font.weight"] = "bold"
    d = mv.Data()
    narrator = narrator_still(d, "surprise", "surprise")
    for name, badge in (("thumbnail.png", None), ("thumbnail_digest.png", "2分でわかる版")):
        fig = draw(d, narrator, badge)
        fig.savefig(OUT / name, dpi=100)
        plt.close(fig)
        print(OUT / name)


if __name__ == "__main__":
    main()
