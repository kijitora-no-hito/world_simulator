"""動画の 1 フレームを、「舞台(場面ごとの軸)」と「上に重ねる文字・図形」で組み立てる小道具。

テーマ004 の make_video.py で使った作りを、テーマ005 でも使うので共通化した。

- Figure は 1 枚。場面ごとに軸の組(舞台)を作って持ち、出番の舞台だけを見せる(作り直さないので速い)。
- 文字・板・線・解説役・テロップは、いちばん上の透明な軸(画素の座標)に毎フレーム描き直す。
- 場面の描画は、サブクラスに場面名と同じ名前のメソッド(t, cues, T)を書く。
"""

from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

INK = "#26323a"
PAPER = "#dde4df"


class OverlayShow:
    """場面を描く土台。座標は画素(左下が原点)。"""

    def __init__(self, video: dict, size: tuple[int, int] = (1920, 1080), background: str = PAPER):
        self.video, self.size = video, size
        self.fps = video["fps"]
        self.fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=background)
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=1000)
        self.ov.set_xlim(0, size[0])
        self.ov.set_ylim(0, size[1])
        self.ov.axis("off")
        self.ov.patch.set_alpha(0)
        self.tmp: list = []
        self.stages: dict[str, dict] = {}
        self.prod = None                      # common.video.show.Production(あとで入れる)
        self.big_band: dict[str, tuple[float, float]] = {}      # 場面名 → テロップを大きく出す位置 (x, y)

    # ---- 上に重ねる部品(毎フレーム描き直す)

    def text(self, x: float, y: float, s: str, px: float = 30, color: str = INK, ha: str = "center", va: str = "center", weight: str = "normal",
             alpha: float = 1.0, box: str | None = None) -> None:
        """文字。px は文字の高さのめやす [画素]。box を与えると、その色の板を敷く。"""
        t = self.ov.text(x, y, s, fontsize=px * 0.72, color=color, ha=ha, va=va, weight=weight, alpha=alpha, zorder=20,
                         bbox=None if box is None else {"boxstyle": "round,pad=0.25", "fc": box, "ec": "none", "alpha": 0.9})
        self.tmp.append(t)

    def rect(self, x: float, y: float, w: float, h: float, fc: str, ec: str = "none", lw: float = 0.0, alpha: float = 1.0, r: float = 0.0, z: float = 10) -> None:
        """板。r は角の丸み。"""
        p = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z) if r else \
            Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z)
        self.ov.add_patch(p)
        self.tmp.append(p)

    def circle(self, x: float, y: float, r: float, fc: str, ec: str = "none", lw: float = 0.0, alpha: float = 1.0, z: float = 16) -> None:
        p = Circle((x, y), r, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z)
        self.ov.add_patch(p)
        self.tmp.append(p)

    def line(self, xs, ys, color: str = INK, lw: float = 2.0, alpha: float = 1.0, z: float = 15) -> None:
        self.tmp.extend(self.ov.plot(xs, ys, color=color, lw=lw, alpha=alpha, zorder=z, solid_capstyle="round"))

    def band(self, s: str, y: float = 78, px: float = 46, x: float | None = None, bg: str = INK, max_width: float | None = None) -> None:
        """テロップの帯。"""
        if not s:
            return
        x = self.size[0] * 0.417 if x is None else x
        px = min(px, (max_width or self.size[0] * 0.73) / (len(s) + 1))
        w = px * (len(s) + 1.5)
        self.rect(x - w / 2, y - px * 0.95, w, px * 1.9, bg, alpha=0.92, r=px * 0.45, z=18)
        self.text(x, y, s, px, "#ffffff", weight="bold")

    def head(self, s: str, sub: str = "") -> None:
        """場面の題(左上)と、補足(右上)。"""
        self.text(40, self.size[1] - 44, s, 44, INK, ha="left", weight="bold")
        if sub:
            self.text(self.size[0] - 40, self.size[1] - 40, sub, 24, "#5b6770", ha="right")

    # ---- 舞台(場面ごとの軸。1 回だけ作って使い回す)

    def stage(self, key: str, build: Callable[[], dict]) -> dict:
        """舞台を、最初に使うときに作る。build は {"axes": [軸, ...], ...} を返す。ほかの舞台は隠す。"""
        if key not in self.stages:
            self.stages[key] = build()
        for k, st in self.stages.items():
            for ax in st["axes"]:
                ax.set_visible(k == key)
        return self.stages[key]

    def hide_stages(self) -> None:
        for st in self.stages.values():
            for ax in st["axes"]:
                ax.set_visible(False)

    def chart(self, key: str, draw: Callable, rect=(0.17, 0.27, 0.62, 0.58)) -> dict:
        """グラフの舞台。draw(ax) は 1 回だけ呼ばれる。"""
        def build():
            ax = self.fig.add_axes(list(rect))
            draw(ax)
            return {"axes": [ax]}
        return self.stage(f"chart:{key}", build)

    # ---- 1 フレーム

    def clear(self) -> None:
        for a in self.tmp:
            a.remove()
        self.tmp = []

    def frame(self, sc, t: float, index: int):
        """場面 sc の時刻 t を描いて Figure を返す(common.video.show.Production.render に渡す)。"""
        self.clear()
        i = self.prod.line_at(sc, t)
        ln = sc.lines[i] if i >= 0 else None
        getattr(self, sc.name)(t, sc.cues, sc.length)
        ch = self.video.get("character") or {}
        path = self.prod.narrator_frame(index)
        if path is not None:
            box = OffsetImage(plt.imread(path), zoom=72 / 100 * ch["scale_3d"], resample=True)
            ab = AnnotationBbox(box, (ch["x_3d"], -0.01), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=30)
            self.ov.add_artist(ab)
            self.tmp.append(ab)
        if ln and ln.telop:
            if sc.name in self.big_band:
                x, y = self.big_band[sc.name]
                self.band(ln.telop, y=y, px=ln.size + 14, x=x, bg="#c0392b" if ln.color else INK)
            else:
                self.band(ln.telop, px=ln.size, bg="#c0392b" if ln.color else INK)
        return self.fig
