r"""論文風のまとめ(paper/paper.html)に載せる図を、動画と同じ素材から作る。

    ..\..\.venv\Scripts\python make_paper_figures.py

地図は make_video.py --assets で焼いた画像、ルートと数値は run.py の出力。解説役・テロップは入れない。
出力は outputs/paper_method.png・paper_areas.jpg・paper_wards.jpg・paper_course.jpg(地図の図は JPEG)。
"""

from __future__ import annotations

import numpy as np

import make_video as mv
from common.report.plotting import plt, setup_japanese_font
from common.video.overlay import INK

OUT = mv.OUT
SCALE = 2                                  # 1920×1080 の座標を、この倍率の画素で保存する
MAP = (20, 135, 930, 865)                  # 地図の枠(make_video.py の "all"・"course" と同じ)


def grab(show, box) -> np.ndarray:
    """いまの絵から、box(左, 下, 幅, 高さ。1920×1080 の座標)を切り出す。"""
    show.fig.canvas.draw()
    img = np.asarray(show.fig.canvas.buffer_rgba())[..., :3]
    k = img.shape[0] / 1080
    le, b, w, h = box
    return img[int(round((1080 - b - h) * k)):int(round((1080 - b) * k)), int(round(le * k)):int(round((le + w) * k))].copy()


def save_jpeg(name: str, img: np.ndarray) -> None:
    """地図の図は線が細かく PNG では大きくなるので、JPEG で保存する。"""
    from PIL import Image
    Image.fromarray(img).save(OUT / name, quality=88)


def side_by_side(images: list[np.ndarray], gap: int = 24) -> np.ndarray:
    h = min(im.shape[0] for im in images)
    parts = []
    for k, im in enumerate(images):
        if k:
            parts.append(np.full((h, gap, 3), 255, np.uint8))
        parts.append(im[:h])
    return np.hstack(parts)


def label(show, box, s: str) -> None:
    show.text(box[0] + 14, box[1] + box[3] - 26, s, 30, INK, ha="left", weight="bold", box="#ffffff")


def method(show) -> None:
    """道路網の一部で、信号の近くを取り除き、残った道のつながる範囲を求める手順。"""
    g = show.method_geo()
    le, b, w, h = g["box"]
    box = (le - 4, b - 4, w + 8, h + 8)
    images = []
    for step, s in ((1, "(a) 道路網"), (2, "(b) 信号から 20 m 以内を除く"), (3, "(c) 残った道のつながる範囲")):
        show.clear()
        show.hide_stages()
        show.rect(0, 0, 1920, 1080, "#ffffff", z=1)
        show.method_diagram(step)
        show.tmp.pop().remove()                       # 図の下の説明の字は、論文では図の説明に書く
        label(show, g["box"], s)
        images.append(grab(show, box))
    plt.imsave(OUT / "paper_method.png", side_by_side(images))


def areas(show) -> None:
    """信号なしで行き来できる範囲(2 通りの決め方)。"""
    images = []
    for layer, key, s in (("all_loose_major", "loose", "(a) 信号だけを避ける"), ("all_strict_major", "strict", "(b) 幹線の平面横断も避ける")):
        show.clear()
        show.map("all", layer)
        show.area_labels(key, 6)
        label(show, MAP, s)
        images.append(grab(show, MAP))
    save_jpeg("paper_areas.jpg", side_by_side(images))


def wards(show) -> None:
    """荒川の自転車道に着くまでの信号の数と、各区役所からのルート。"""
    show.clear()
    top = show.a["top"]
    show.map("all", "all_heat")
    for w_ in show.a["wards"]:
        X, Y = show.pt("all", w_["xy"])
        show.line(X, Y, "#1c2530", 2.2, z=15)
        show.circle(X[0], Y[0], 15, show.heat[min(w_["signals"], top)], ec="#1c2530", lw=1.6, z=17)
        show.text(X[0], Y[0], str(w_["signals"]), 19, "#ffffff" if w_["signals"] >= 6 else INK, weight="bold")
    x0, y0 = 930 - (top + 1) * 39 - 4, 160
    show.rect(x0 - 14, y0 - 14, (top + 1) * 39 + 26, 96, "#ffffff", alpha=0.95, r=10)
    show.text(x0, y0 + 60, "荒川の自転車道に着くまでの信号の数(最少)", 20, INK, ha="left")
    for k in range(top + 1):
        show.rect(x0 + k * 39, y0, 37, 32, show.heat[k])
        show.text(x0 + 18 + k * 39, y0 + 16, f"{k}" + ("+" if k == top else ""), 19, "#ffffff" if k >= 6 or k == 0 else INK, weight="bold")
    save_jpeg("paper_wards.jpg", grab(show, MAP))


def course(show) -> None:
    """杉並区役所から荒川の自転車道へ行って戻るルート。"""
    show.clear()
    c = show.a["course"][0]
    show.map("course", "course_base")
    show.route("course", 0, lw=4.5, marks=("信号", "踏切", "幹線(信号なし)"), r=8)
    sx, sy = show.pt("course", c["xy"][0])
    show.pin(sx, sy, "杉並区役所", mv.BLUE, dx=70, dy=-34)
    ax_, ay_ = show.pt("course", c["xy"][c["go_end"]])
    show.pin(ax_, ay_, "荒川の自転車道", "#12a3a3", dx=-120, dy=42)
    save_jpeg("paper_course.jpg", grab(show, MAP))


def main():
    setup_japanese_font()
    show = mv.Show()
    show.fig.set_dpi(100 * SCALE)
    for draw in (method, areas, wards, course):
        draw(show)
        print(f"paper_{draw.__name__}")


if __name__ == "__main__":
    main()
