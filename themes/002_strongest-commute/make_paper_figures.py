"""論文風のまとめ(paper/paper.html)に載せる図を、動画の「計算の方法」の場面から切り出す。

    ..\\..\\.venv\\Scripts\\python make_paper_figures.py

動画と同じ描画(make_video.py の Show.method)で、スライドの中身だけを outputs/paper_method_N.png に保存する。
解説役・テロップ・スライドの題とページ番号は入れない。run.py の出力と、3D の地形の連番(outputs/terrain3d。
make_video.py --prepare で作る)が要る。セリフの時刻を決めるので、VOICEVOX を起動しておく。
"""

from __future__ import annotations

import logging
import re

import matplotlib.pyplot as plt

import make_video as mv
from common.report.plotting import setup_japanese_font

# スライドの番号(セリフの番号) → ファイル名
SLIDES = {1: "paper_method_montecarlo.png", 2: "paper_method_speed.png", 3: "paper_method_sweat.png", 4: "paper_method_terrain.png"}
BODY = (0.7, 1.75, 12.4, 7.52)   # スライドの本文の範囲(題の帯の下)。make_video.py の slide() と同じ座標


def main() -> None:
    setup_japanese_font()
    plt.rcParams["font.weight"] = "bold"
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show, prod = mv.make_production("full")
    prod.time_lines()
    mv.render_terrain(show)
    sc = show.scene("method")
    x0, y0, x1, y1 = BODY
    for i, name in SLIDES.items():
        t = sc.cues[i + 1] - 0.1   # そのスライドの最後(グラフが出そろった状態)
        show.method(t, sc.cues, sc.length)
        fig, ax = show.st.fig, show.st.ax
        for text in ax.texts:
            if re.fullmatch(r"\d+ / \d+", text.get_text()):
                text.set_visible(False)
        w, h = fig.get_size_inches()
        box = plt.matplotlib.transforms.Bbox([[x0 / mv.W * w, y0 / mv.H * h], [x1 / mv.W * w, y1 / mv.H * h]])
        fig.savefig(mv.OUT / name, dpi=100, bbox_inches=box)
        print(mv.OUT / name)


if __name__ == "__main__":
    main()
