"""アニメーションの描画の土台と、登場人物(人・顧客・エージェントのロボット)の絵。

座標は常に 1920×1080 の画素。出力の大きさを変えても、同じ絵が拡大・縮小されるだけになる。
ロボットはこのテーマのために描いた、特定の製品を表さない絵。
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from common.report.plotting import plt

W, H = 1920, 1080
INK = "#2b2f36"
PAPER = "#dde4df"      # 場面の地の色。解説役の肌と白い服が溶けないよう、生成り(#f5f5f0)から濃くした(レビューでの指摘)
TRACK = "#c3cbc5"      # 地の上にじかに置く帯(時間の帯・床)の色
PEOPLE = ["#e07b39", "#3d7dca", "#5aa469", "#b565a7", "#c9a227", "#d1495b", "#2a9d8f", "#7768ae"]   # 人ごとの色(服と、その人のエージェントの帯)
ROBOT = "#e6ecf0"
CUSTOMER = "#3a4660"


class Canvas:
    """1 フレームぶんの絵を描く板。begin() で消して、描いて、fig を返す。"""

    def __init__(self, size: tuple[int, int] = (1920, 1080)):
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=size[0] / 19.2)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.z = 0

    def begin(self, bg: str = PAPER) -> None:
        ax = self.ax
        ax.clear()
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        self.fig.patch.set_facecolor(bg)
        self.z = 0

    def _add(self, patch):
        self.z += 1
        patch.set_zorder(self.z)
        self.ax.add_patch(patch)
        return patch

    def rect(self, x, y, w, h, fc, ec="none", lw=0.0, alpha=1.0):
        return self._add(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, alpha=alpha))

    def rrect(self, x, y, w, h, fc, ec="none", lw=0.0, r=10.0, alpha=1.0):
        r = min(r, w / 2, h / 2)
        return self._add(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, alpha=alpha, mutation_aspect=1.0))

    def circle(self, x, y, r, fc, ec="none", lw=0.0, alpha=1.0):
        return self._add(Circle((x, y), r, fc=fc, ec=ec, lw=lw, alpha=alpha))

    def poly(self, pts, fc, ec="none", lw=0.0, alpha=1.0):
        return self._add(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha))

    def line(self, xs, ys, color=INK, lw=2.0, alpha=1.0, ls="-"):
        self.z += 1
        self.ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, ls=ls, solid_capstyle="round", zorder=self.z)

    def text(self, x, y, s, px=30, color=INK, ha="center", va="center", weight="normal", alpha=1.0, box=None):
        """px は文字の高さ(画素)。box を渡すと、文字の後ろに角丸の札を敷く。"""
        self.z += 1
        kw = {}
        if box:
            kw["bbox"] = dict(boxstyle="round,pad=0.3", fc=box, ec="none", alpha=alpha)
        self.ax.text(x, y, s, fontsize=px * 0.72, color=color, ha=ha, va=va, weight=weight, alpha=alpha, zorder=self.z, **kw)


def lerp(a, b, u):
    return a + (b - a) * u


def smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def person(c: Canvas, x: float, y: float, s: float = 1.0, color: str = PEOPLE[0], pose: str = "idle", phase: float = 0.0,
           alpha: float = 1.0, tie: bool = False, face: str = "smile") -> None:
    """人。x, y は足もと。pose: idle / work(手を前に動かす) / talk(片手を上げる) / think / cheer / slump。"""
    lw = 5 * s
    sk = "#f3d9c0"
    hip, sh, hd = y + 42 * s, y + 84 * s, y + 110 * s
    c.line([x - 9 * s, x - 11 * s], [hip, y], INK, lw, alpha)
    c.line([x + 9 * s, x + 11 * s], [hip, y], INK, lw, alpha)
    w = math.sin(phase * 2 * math.pi)
    hands = {"idle": ((-30, 44), (30, 44)), "work": ((-34 + 5 * w, 62 + 4 * w), (34 - 5 * w, 62 - 4 * w)), "talk": ((-30, 44), (40, 96 + 5 * w)),
             "think": ((-30, 44), (14, 96)), "cheer": ((-40, 118 + 3 * w), (40, 118 - 3 * w)), "slump": ((-26, 34), (26, 34))}[pose]
    for sx, (hx, hy) in zip((-1, 1), hands):
        c.line([x + sx * 20 * s, x + hx * s], [sh - 4 * s, y + hy * s], INK, lw, alpha)
        c.circle(x + hx * s, y + hy * s, 5.5 * s, sk, INK, 1.2 * s, alpha)
    c.rrect(x - 23 * s, hip - 4 * s, 46 * s, 50 * s, color, INK, 2 * s, 12 * s, alpha)
    if tie:
        c.poly([(x - 5 * s, sh + 2 * s), (x + 5 * s, sh + 2 * s), (x + 3 * s, sh - 26 * s), (x, sh - 32 * s), (x - 3 * s, sh - 26 * s)], "#c8463c", "none", 0, alpha)
    dy = -6 * s if pose == "slump" else 0
    c.circle(x, hd + dy, 21 * s, sk, INK, 2 * s, alpha)
    ey = hd + dy + 2 * s
    if face == "tired":
        for sx in (-1, 1):
            c.line([x + sx * 4 * s, x + sx * 11 * s], [ey, ey - 1.5 * s], INK, 2 * s, alpha)
        c.line([x - 5 * s, x + 5 * s], [ey - 10 * s, ey - 10 * s], INK, 2 * s, alpha)
    else:
        for sx in (-1, 1):
            c.circle(x + sx * 7.5 * s, ey, 2.6 * s, INK, alpha=alpha)
        t = np.linspace(-1, 1, 7)
        c.line(x + t * 6 * s, ey - 9 * s + (t ** 2 - 1) * (3.5 if face == "smile" else -2.5) * s, INK, 1.8 * s, alpha)


def robot(c: Canvas, x: float, y: float, s: float = 1.0, band: str = PEOPLE[0], state: str = "idle", phase: float = 0.0,
          alpha: float = 1.0, tool: str | None = None) -> None:
    """エージェントを表すロボット。state: idle(目を閉じて待機) / work / fail / happy。tool: magnifier(検査) / check(検証) / wrench(手直し)。"""
    w = math.sin(phase * 2 * math.pi)
    body, ec = ROBOT, INK
    c.rrect(x - 20 * s, y, 40 * s, 10 * s, "#8a949e", ec, 1.5 * s, 4 * s, alpha)                    # 足
    c.rrect(x - 25 * s, y + 8 * s, 50 * s, 40 * s, body, ec, 2 * s, 9 * s, alpha)                    # 胴
    c.rect(x - 25 * s, y + 20 * s, 50 * s, 9 * s, band, "none", 0, alpha)                            # 持ち主の色の帯
    lift = {"idle": (0, 0), "work": (10 + 4 * w, 10 - 4 * w), "fail": (-4, -4), "happy": (22, 22)}[state]
    for sx, up in zip((-1, 1), lift):
        c.line([x + sx * 25 * s, x + sx * 36 * s], [y + 36 * s, y + (24 + up) * s], ec, 4 * s, alpha)
        c.circle(x + sx * 36 * s, y + (24 + up) * s, 4.5 * s, "#8a949e", ec, 1.2 * s, alpha)
    hy = y + 50 * s + (1.5 * s * w if state == "work" else 0)
    c.line([x, x], [hy + 44 * s, hy + 58 * s], ec, 2.5 * s, alpha)                                    # アンテナ
    c.circle(x, hy + 60 * s, 5 * s, "#f2b441" if state == "work" else ("#d1495b" if state == "fail" else "#9aa5ae"), ec, 1.2 * s, alpha)
    c.rrect(x - 31 * s, hy, 62 * s, 44 * s, body, ec, 2 * s, 12 * s, alpha)                           # 頭
    c.rrect(x - 25 * s, hy + 8 * s, 50 * s, 28 * s, "#2f3944", "none", 0, 8 * s, alpha)               # 顔の画面
    ey, glow = hy + 23 * s, "#7fe3d4"
    for sx in (-1, 1):
        ex = x + sx * 11 * s
        if state == "idle":
            c.line([ex - 5 * s, ex + 5 * s], [ey, ey], glow, 2.2 * s, alpha * 0.8)
        elif state == "fail":
            c.line([ex - 4 * s, ex + 4 * s], [ey - 4 * s, ey + 4 * s], "#ff8a80", 2.4 * s, alpha)
            c.line([ex - 4 * s, ex + 4 * s], [ey + 4 * s, ey - 4 * s], "#ff8a80", 2.4 * s, alpha)
        elif state == "happy":
            t = np.linspace(-1, 1, 7)
            c.line(ex + t * 5 * s, ey + (1 - t ** 2) * 4 * s - 1 * s, glow, 2.4 * s, alpha)
        else:
            c.circle(ex, ey, 5 * s, glow, alpha=alpha)
    if state == "idle":
        c.text(x + 30 * s, hy + 56 * s, "z", 18 * s, "#8a949e", alpha=alpha * (0.55 + 0.35 * w))
    if state == "fail":
        c.text(x + 36 * s, hy + 54 * s, "?", 30 * s, "#d1495b", weight="bold", alpha=alpha)
    tx, ty = x + 40 * s, y + 40 * s
    if tool == "magnifier":
        c.circle(tx + 4 * s, ty + 6 * s, 9 * s, "#cfeaf7", ec, 2 * s, alpha)
        c.line([tx - 2 * s, tx - 10 * s], [ty, ty - 10 * s], ec, 3 * s, alpha)
    elif tool == "check":
        c.rrect(tx - 6 * s, ty - 10 * s, 22 * s, 26 * s, "#ffffff", ec, 1.5 * s, 3 * s, alpha)
        c.line([tx - 1 * s, tx + 4 * s, tx + 12 * s], [ty + 3 * s, ty - 3 * s, ty + 9 * s], "#3a9d5d", 2.6 * s, alpha)
    elif tool == "wrench":
        c.line([tx - 6 * s, tx + 10 * s], [ty - 8 * s, ty + 10 * s], "#8a949e", 5 * s, alpha)
        c.circle(tx + 11 * s, ty + 11 * s, 6 * s, "#8a949e", ec, 1.2 * s, alpha)


def card(c: Canvas, x: float, y: float, size: float = 50, label: str = "", fc: str = "#fff6c9", ec: str = INK, lw: float = 1.5,
         mark: str | None = None, alpha: float = 1.0) -> None:
    """作業 1 件を表す札。x, y は中心。mark: bug(欠陥の手直し中) / wait(顧客の回答待ち)。"""
    c.rrect(x - size / 2, y - size / 2, size, size, fc, ec, lw, 6, alpha)
    for k in (0.22, 0.0, -0.22):
        c.line([x - size * 0.28, x + size * 0.28], [y + size * k, y + size * k], "#b9b08a", 1.5, alpha)
    if label:
        c.text(x, y, label, size * 0.42, INK, weight="bold", alpha=alpha)
    if mark == "bug":
        bug(c, x + size * 0.42, y + size * 0.42, 9, alpha)
    elif mark == "wait":
        c.circle(x + size * 0.42, y + size * 0.42, 11, "#ffffff", INK, 1.2, alpha)
        c.text(x + size * 0.42, y + size * 0.42, "?", 17, CUSTOMER, weight="bold", alpha=alpha)


def bug(c: Canvas, x: float, y: float, r: float = 10, alpha: float = 1.0) -> None:
    """欠陥の印(赤い虫)。"""
    for k in (-0.6, 0.0, 0.6):
        c.line([x - r * 1.5, x + r * 1.5], [y + r * k - r * 0.2, y + r * k + r * 0.2], INK, 1.2, alpha)
    c.circle(x, y, r, "#d1495b", INK, 1.2, alpha)
    c.line([x, x], [y - r, y + r], INK, 1.0, alpha)


def bubble(c: Canvas, x: float, y: float, s: str, px: float = 26, fc: str = "#ffffff", color: str = INK, alpha: float = 1.0) -> None:
    """吹き出し(しっぽは下向き)。x, y はしっぽの先。"""
    w = max(60.0, px * (len(s) * 1.02 + 1.2))
    h = px * 1.9
    c.poly([(x - 10, y + 16), (x + 10, y + 16), (x, y)], fc, INK, 1.5, alpha)
    c.rrect(x - w / 2, y + 14, w, h, fc, INK, 1.5, 12, alpha)
    c.rect(x - 8.5, y + 13, 17, 4, fc, alpha=alpha)
    c.text(x, y + 14 + h / 2, s, px, color, alpha=alpha)


def tag(c: Canvas, x: float, y: float, s: str, px: float = 22, fc: str = INK, color: str = "#ffffff", alpha: float = 1.0) -> None:
    """名札のような小さな札。"""
    w = px * (len(s) * 1.02 + 0.9)
    c.rrect(x - w / 2, y - px * 0.75, w, px * 1.5, fc, "none", 0, px * 0.5, alpha)
    c.text(x, y, s, px, color, alpha=alpha, weight="bold")
