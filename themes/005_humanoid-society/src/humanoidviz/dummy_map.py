"""絵の下に敷く、それらしいダミーの地図。

**計算には使わない飾り**である。自己位置の実験の道のり(ROS 2 の world_sim.py の ROUTE)と、まちの計算の模式的な配置に合わせて、
道・建物・公園・川・線路を自作の図形で描く。実在の場所ではない。乱数の種を固定し、毎回同じ絵になる。
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Polygon, Rectangle

ROAD, ROAD_EDGE = "#f7f8f5", "#c3cbc6"
BUILDING, TOWER, PARK, WATER, RAIL = "#c9d0cc", "#9da8b0", "#bfdcb6", "#b7d2e8", "#7d868c"
LABEL = "#5b6770"


def draw_route_map(ax, seed: int = 5, z: float = 0.2) -> None:
    """自己位置の実験の道のりに合わせた街区の地図(x −180〜640 m、y −140〜480 m)。

    道のりが通る道(y=6、x=120、y=150、x=300、y=330)を広い道とし、間に細い道を足す。
    y=150 の道の両側は背の高いビル(衛星測位の誤差が増える区間)として濃く描く。
    """
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = -180.0, 640.0, -140.0, 480.0
    xs = [(-40.0, 3.5), (120.0, 6.0), (210.0, 3.5), (300.0, 6.0), (420.0, 3.5), (530.0, 3.5)]        # (中心線, 半幅)
    ys = [(-70.0, 3.5), (6.0, 6.0), (150.0, 6.0), (240.0, 3.5), (330.0, 6.0), (410.0, 3.5)]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#e6ebe6", ec="none", zorder=z))
    ex = [x0] + [c for c, _ in xs] + [x1]
    ey = [y0] + [c for c, _ in ys] + [y1]
    hx = [0.0] + [h for _, h in xs] + [0.0]
    hy = [0.0] + [h for _, h in ys] + [0.0]
    shop = (406.0, 337.0, 66.0, 40.0)
    for i in range(len(ex) - 1):
        for j in range(len(ey) - 1):
            bx0, bx1, by0, by1 = ex[i] + hx[i] + 3, ex[i + 1] - hx[i + 1] - 3, ey[j] + hy[j] + 3, ey[j + 1] - hy[j + 1] - 3
            if (ex[i], ey[j]) == (300.0, 150.0):                      # 公園
                ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc=PARK, ec="none", zorder=z + 0.1))
                ax.text((bx0 + bx1) / 2, (by0 + by1) / 2, "公園", fontsize=12, color="#4f7a48", ha="center", va="center", zorder=z + 0.3)
                continue
            canyon = 120.0 <= ex[i] < 300.0 and ey[j] in (6.0, 150.0)   # ビルにはさまれた道の両側
            lot = 44.0 if canyon else 26.0
            nx, ny = max(1, int((bx1 - bx0) // lot)), max(1, int((by1 - by0) // lot))
            wx, wy = (bx1 - bx0) / nx, (by1 - by0) / ny
            for a in range(nx):
                for b in range(ny):
                    if not canyon and rng.random() < 0.12:
                        continue
                    mx, my = rng.uniform(2, 5 if canyon else 7, 2)
                    px, py, pw, ph = bx0 + a * wx + mx, by0 + b * wy + my, wx - 2 * mx, wy - 2 * my
                    if px < shop[0] + shop[2] and px + pw > shop[0] and py < shop[1] + shop[3] and py + ph > shop[1]:
                        continue
                    ax.add_patch(Rectangle((px, py), pw, ph, fc=TOWER if canyon else BUILDING, ec="none", zorder=z + 0.1))
    for c, h in xs:
        ax.add_patch(Rectangle((c - h, y0), 2 * h, y1 - y0, fc=ROAD, ec="none", zorder=z + 0.2))
    for c, h in ys:
        ax.add_patch(Rectangle((x0, c - h), x1 - x0, 2 * h, fc=ROAD, ec="none", zorder=z + 0.2))
    ax.add_patch(Rectangle(shop[:2], shop[2], shop[3], fc="#f6d9a8", ec="#8a6f3a", lw=1.2, zorder=z + 0.3))       # 店
    ax.add_patch(Rectangle((-8.0, -22.0), 24.0, 20.0, fc="#f3c9c0", ec="#9a5a4a", lw=1.2, zorder=z + 0.3))        # 家
    ax.text(210, 196, "ビルの間", fontsize=11, color="#ffffff", ha="center", va="center", weight="bold", zorder=z + 0.35)
    ax.text(x1 - 6, y0 + 6, "地図はイメージ(架空)", fontsize=10, color=LABEL, ha="right", va="bottom", zorder=z + 0.35)


def draw_town_map(ax, seed: int = 11, z: float = 0.1) -> None:
    """まちの絵の下に敷く地図(x ±2650 m、y ±2050 m)。川・線路と駅・公園・ゆるく曲がった道。位置に意味はない。"""
    rng = np.random.default_rng(seed)
    X0, X1, Y0, Y1 = -2650.0, 2650.0, -2050.0, 2050.0
    t = np.linspace(X0, X1, 120)
    for cx, cy, w, h in ((-1900, 900, 520, 380), (1300, -1200, 600, 420), (350, 1650, 420, 260), (-1250, -900, 360, 300)):      # 公園・緑地
        a = np.linspace(0, 2 * np.pi, 40)
        r = 1 + 0.12 * np.sin(3 * a + rng.uniform(0, 6)) + 0.08 * np.sin(5 * a + rng.uniform(0, 6))
        ax.add_patch(Polygon(np.stack([cx + w / 2 * r * np.cos(a), cy + h / 2 * r * np.sin(a)], 1), fc=PARK, ec="none", alpha=0.75, zorder=z))
    river = 0.42 * t - 1500 + 180 * np.sin(t / 700.0) + 90 * np.sin(t / 260.0 + 1.0)      # 川
    ax.plot(t, river, color=WATER, lw=13, solid_capstyle="butt", zorder=z + 0.01)
    for k, y in enumerate(np.arange(-1750, 1900, 250)):                                     # 東西の道
        main = k % 2 == 0
        ax.plot(t, y + rng.uniform(40, 90) * np.sin(t / rng.uniform(900, 1500) + rng.uniform(0, 6)), color=ROAD, lw=3.2 if main else 1.3, zorder=z + 0.02)
    s = np.linspace(Y0, Y1, 100)
    for k, x in enumerate(np.arange(-2400, 2500, 300)):                                     # 南北の道
        main = k % 2 == 1
        ax.plot(x + rng.uniform(40, 90) * np.sin(s / rng.uniform(900, 1500) + rng.uniform(0, 6)), s, color=ROAD, lw=3.2 if main else 1.3, zorder=z + 0.02)
    rail = -0.18 * t + 250 + 60 * np.sin(t / 1100.0)                                        # 線路と駅
    ax.plot(t, rail, color=RAIL, lw=3.0, zorder=z + 0.03)
    ax.plot(t, rail, color="#ffffff", lw=1.6, ls=(0, (6, 6)), zorder=z + 0.04)
    sx = 1150.0
    sy = float(np.interp(sx, t, rail))
    ax.add_patch(Rectangle((sx - 130, sy - 38), 260, 76, fc="#ffffff", ec=RAIL, lw=1.2, zorder=z + 0.5))
    ax.text(sx, sy, "駅", fontsize=10, color=LABEL, ha="center", va="center", zorder=z + 0.6)
    ax.text(X1 - 30, Y0 + 20, "地図はイメージ(架空)。位置は模式的", fontsize=10, color=LABEL, ha="right", va="bottom", zorder=z + 0.06)
