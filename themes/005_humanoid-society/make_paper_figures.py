r"""論文風のまとめ(paper/paper.html)に載せる図を、計算の記録から作る。

    ..\..\.venv\Scripts\python make_paper_figures.py

まちの絵は動画と同じ描画(src/humanoidviz)。解説役・テロップは入れない。run.py の出力(record_town_*.npz)が要る。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.plotting import plt, save_figure, setup_japanese_font  # noqa: E402
from humanoidviz.town_scene import LEGEND, TownRecord, TownView  # noqa: E402

OUT = HERE / "outputs"


def town() -> None:
    """まちの様子: 基本の場合と、よく壊れる場合(1 日目の 16 時)。"""
    fig = plt.figure(figsize=(12, 4.6), dpi=200, facecolor="white")
    for k, (name, label) in enumerate((("base", "(a) 基本の場合(故障の間隔 500 時間)"), ("fragile", "(b) よく壊れる場合(故障の間隔 100 時間)"))):
        rec = TownRecord(OUT / f"record_town_{name}.npz")
        ax = fig.add_axes([0.005 + k * 0.5, 0.10, 0.49, 0.82])
        TownView(ax, rec, icon=70.0, lw=0.8).update(16 * 60.0)
        ax.set_title(label, fontsize=11, loc="left")
    for k, (label, col) in enumerate(LEGEND):
        fig.text(0.02 + (k % 4) * 0.245, 0.055 - (k // 4) * 0.04, "● ", color=col, fontsize=9, va="center")
        fig.text(0.035 + (k % 4) * 0.245, 0.055 - (k // 4) * 0.04, label, color="#26323a", fontsize=9, va="center")
    save_figure(fig, OUT / "paper_town.png", dpi=200)


def main():
    setup_japanese_font()
    town()
    print(OUT / "paper_town.png")


if __name__ == "__main__":
    main()
