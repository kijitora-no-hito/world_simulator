"""YouTube 用サムネイルを作る。

    python make_thumbnail.py     # outputs/thumbnail_1.png・_2.png・_x.png(1280×720、前編・後編・番外編)
                                 # outputs/thumbnail_short1.png・_short2.png・_shortx.png(縦型ショート用、1080×1920)

絵は動画と同じ部品(棒人間・エージェント)で描き、解説役は Blender で 1 枚だけ描画する。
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
from devviz.canvas import PAPER, PEOPLE, Canvas, person, robot
from make_short import VCanvas

OUT, HERE = mv.OUT, mv.HERE
BG, FLOOR, GOLD, RED, WHITE, DARK = "#2b3947", "#1a2026", "#f2c230", mv.RED, "#ffffff", "#1c2530"
LABEL = {"1": ("前編", "#e07b39"), "2": ("後編", mv.TEAL), "x": ("番外編", "#7768ae")}


def narrator_still(d, pose: str, expr: str, size: int = 1100):
    """解説役を指定のポーズ・表情で 1 枚描画して RGBA 配列で返す。使えなければ None。"""
    ch = d.video.get("character") or {}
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


def headline(c: Canvas, x: float, y: float, s: str, px: float, ha: str = "left") -> None:
    """ふち取りつきの大きな見出し。"""
    c.z += 1
    c.ax.text(x, y, s, fontsize=px * 0.72, color=GOLD, ha=ha, va="center", weight="bold", zorder=c.z,
              path_effects=[patheffects.withStroke(linewidth=px * 0.16, foreground="#0c0f12")])


def crew(c: Canvas, x: float, y: float, s: float, mood: str = "cheer") -> None:
    """1 人とエージェント 10 体。"""
    person(c, x, y, 1.6 * s, PEOPLE[5], mood, 0.1, face="smile" if mood != "slump" else "tired")
    for r in range(10):
        robot(c, x + (130 + (r % 5) * 125) * s, y + (105 - (r // 5) * 105) * s, 0.85 * s, PEOPLE[5], "work" if r % 3 else "idle", r * 0.3)


def crowd(c: Canvas, x: float, y: float, s: float, cols: int = 12, rows: int = 3) -> None:
    """大勢の開発者。"""
    for r in range(cols * rows):
        person(c, x + (r % cols) * 88 * s, y - (r // cols) * 100 * s, 0.6 * s, PEOPLE[r % len(PEOPLE)], "work", r * 0.17)


def content(d) -> dict:
    """版ごとの見出しと、計算の出力から作る札の文。"""
    big, B = d.arch["claude_fast_big"], d.bank
    return {
        "1": {"title": ("AIで爆速開発", "本当に儲かる？"), "badge": f"月 {big['peak3_med'] / 1e4:.0f} 万円! その 3 年後は…", "sub": "1 人で請け負う 3 年間を計算", "art": "crew", "pose": ("surprise", "surprise")},
        "2": {"title": ("エージェント10体で", "10倍速くなる？"), "badge": f"同時に動いたのは 平均 {d.busy('solo'):.1f} 体", "sub": "人と AI のチーム 14 通りを計算", "art": "crew", "pose": ("think", "jito")},
        "x": {"title": ("銀行の巨大システム", "AIにやらせたら"), "badge": f"4000 人 全員 AI でも {B['human']['months']:.0f} → {B['all']['months']:.0f} か月", "sub": "延べ 35 万人月の開発を試算", "art": "crowd", "pose": ("shrug", "trouble")},
    }


def draw(c: Canvas, key: str, info: dict, narrator) -> None:
    """横長(1920×1080 の座標。書き出しは 1280×720)。"""
    c.begin(BG)
    c.rect(0, 0, 1920, 300, FLOOR)
    name, col = LABEL[key]
    c.rrect(60, 930, 250, 110, col, r=20)
    c.text(185, 985, name, 74, WHITE, weight="bold")
    c.rrect(340, 945, 880, 80, WHITE, r=18)
    c.text(780, 985, mv.TITLE, 42, DARK, weight="bold")
    for n, row in enumerate(info["title"]):
        headline(c, 60, 800 - n * 190, row, min(165, 1330 / len(row)))
    c.rrect(60, 345, 1290, 135, RED, r=22)
    c.text(705, 412, info["badge"], min(72, 1230 / (len(info["badge"]) * 0.8)), WHITE, weight="bold")
    c.rrect(60, 30, 640, 70, WHITE, r=16, alpha=0.92)
    c.text(380, 65, info["sub"], 36, DARK, weight="bold")
    c.rrect(735, 60, 720, 265, PAPER, r=24)          # 棒人間の線が暗い地に沈まないよう、明るい板を敷く
    if info["art"] == "crew":
        crew(c, 820, 110, 0.95, "cheer" if key == "1" else "think")
    else:
        crowd(c, 790, 205, 0.72, cols=10, rows=2)
    if narrator is not None:
        box = OffsetImage(narrator, zoom=72 / 100 * 0.62 * (c.fig.dpi / 100) * 1.5, resample=True)
        c.z += 1
        c.ax.add_artist(AnnotationBbox(box, (0.855, -0.03), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=c.z))


def draw_short(c: VCanvas, key: str, info: dict, narrator) -> None:
    """縦型ショート用(1080×1920)。右下と下端はショートの操作ボタンと題名に隠れるので、文字は上から 2/3 までに置く。"""
    c.begin(BG)
    c.rect(0, 0, 1080, 760, FLOOR)
    c.rrect(90, 1810, 900, 70, WHITE, r=16)
    c.text(540, 1845, mv.TITLE, 40, DARK, weight="bold")
    for n, row in enumerate(info["title"]):
        headline(c, 540, 1670 - n * 180, row, min(150, 1000 / len(row)), ha="center")
    c.rrect(50, 1230, 980, 130, RED, r=22)
    c.text(540, 1295, info["badge"], min(64, 930 / (len(info["badge"]) * 0.8)), WHITE, weight="bold")
    c.rrect(60, 850, 960, 320, PAPER, r=28)
    if info["art"] == "crew":
        crew(c, 170, 900, 1.15, "cheer" if key == "1" else "think")
    else:
        crowd(c, 110, 1075, 0.98, cols=10, rows=3)
    if narrator is not None:
        box = OffsetImage(narrator, zoom=72 / 100 * 0.72, resample=True)
        c.z += 1
        c.ax.add_artist(AnnotationBbox(box, (0.5, 0.0), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=c.z))


def main():
    setup_japanese_font()
    d = mv.Data()
    info = content(d)
    wide, tall = Canvas((1280, 720)), VCanvas()
    for key, it in info.items():
        narrator = narrator_still(d, *it["pose"])
        draw(wide, key, it, narrator)
        wide.fig.savefig(OUT / f"thumbnail_{key}.png", dpi=wide.fig.dpi, facecolor=wide.fig.get_facecolor())
        print(OUT / f"thumbnail_{key}.png")
        draw_short(tall, key, it, narrator)
        tall.fig.savefig(OUT / f"thumbnail_short{key}.png", dpi=100, facecolor=tall.fig.get_facecolor())
        print(OUT / f"thumbnail_short{key}.png")


if __name__ == "__main__":
    main()
