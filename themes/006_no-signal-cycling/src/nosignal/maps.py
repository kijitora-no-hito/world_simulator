"""地図の絵(信号なしで行き来できる範囲、ルート)。背景の地図は使わず、道路と区の境界だけを描く。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from shapely.geometry import shape

from common.report.plotting import plt, setup_japanese_font

from .network import Network, to_xy

CREDIT = "道路データ © OpenStreetMap contributors"
PAPER = "#dde4df"


def _wards(ax, wards: dict, lw: float = 0.6) -> None:
    for f in wards["features"]:
        g = shape(f["geometry"])
        for poly in getattr(g, "geoms", [g]):
            lon, lat = np.array(poly.exterior.coords).T
            x, y = to_xy(lon, lat)
            ax.plot(x, y, color="#33414d", lw=lw, zorder=3)


def _segments(net: Network, e: np.ndarray) -> np.ndarray:
    return np.stack([np.c_[net.x[net.eu[e]], net.y[net.eu[e]]], np.c_[net.x[net.ev[e]], net.y[net.ev[e]]]], axis=1)


def draw_components(net: Network, wards: dict, lab: np.ndarray, keep: np.ndarray, path: Path, title: str, top: int = 20) -> None:
    """信号なしで行き来できる範囲を、道の長い順に色分けして描く。"""
    setup_japanese_font()
    fig, ax = plt.subplots(figsize=(14, 12.5), facecolor=PAPER)
    e = np.flatnonzero(keep & (lab[net.eu] == lab[net.ev]) & (lab[net.eu] >= 0))
    c = lab[net.eu[e]]
    cols = plt.cm.tab20(np.arange(20) / 19.0)
    color = np.where((c < top)[:, None], cols[np.clip(c, 0, 19)], np.array([0.72, 0.74, 0.74, 1.0]))
    ax.add_collection(LineCollection(_segments(net, e), colors=color, linewidths=0.35, zorder=2))
    _wards(ax, wards)
    for k in range(min(top, 12)):
        nodes = np.flatnonzero(lab == k)
        ax.text(net.x[nodes].mean(), net.y[nodes].mean(), str(k + 1), fontsize=15, weight="bold", ha="center", va="center", zorder=5,
                bbox={"boxstyle": "circle,pad=0.2", "fc": "white", "ec": "#33414d", "lw": 1.0})
    ax.set_aspect("equal")
    ax.set_xlim(net.x.min() - 800, net.x.max() + 800)
    ax.set_ylim(net.y.min() - 800, net.y.max() + 800)
    ax.axis("off")
    ax.set_title(title, fontsize=17)
    ax.text(0.99, 0.01, CREDIT, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color="#55616b")
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def draw_route(net: Network, wards: dict, keep: np.ndarray, route: list[int], waypoints: list, path: Path, title: str) -> None:
    """ルート 1 本を、信号なしの道(灰色)の上に描く。気を付ける点は印で示す。"""
    setup_japanese_font()
    p = np.asarray(route)
    pad = 1500.0
    x0, x1, y0, y1 = net.x[p].min() - pad, net.x[p].max() + pad, net.y[p].min() - pad, net.y[p].max() + pad
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, x1, y0, y1 = cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2
    fig, ax = plt.subplots(figsize=(11, 11.6), facecolor=PAPER)
    mx, my = (net.x[net.eu] + net.x[net.ev]) / 2, (net.y[net.eu] + net.y[net.ev]) / 2
    box = (mx > x0) & (mx < x1) & (my > y0) & (my < y1)
    ax.add_collection(LineCollection(_segments(net, np.flatnonzero(box & ~keep & ~net.ewalk)), colors="#e3b0a8", linewidths=0.5, zorder=1))
    ax.add_collection(LineCollection(_segments(net, np.flatnonzero(box & keep)), colors="#aab3ad", linewidths=0.4, zorder=2))
    _wards(ax, wards, 0.8)
    ax.plot(net.x[p], net.y[p], color="#1d6fb8", lw=2.6, zorder=6, solid_capstyle="round")
    marks = {"信号": ("o", "#d2452d"), "幹線(信号なし)": ("^", "#b3661a"), "踏切": ("X", "#7a4fb5"), "車止め": ("s", "#3d8f4e"), "押して歩く": ("D", "#e08a1e")}
    for name, (m, col) in marks.items():
        pts = [(lo, la) for lo, la, nm in waypoints if nm == name]
        if pts:
            x, y = to_xy(*np.array(pts).T)
            ax.scatter(x, y, marker=m, s=46, color=col, edgecolor="white", linewidth=0.7, zorder=8, label=f"{name} {len(pts)}")
    ax.scatter(net.x[p[0]], net.y[p[0]], s=170, color="#2a9d3c", edgecolor="white", linewidth=1.5, zorder=9, label="出発")
    ax.scatter(net.x[p[-1]], net.y[p[-1]], s=170, color="#d2452d", marker="*", edgecolor="white", linewidth=1.0, zorder=9, label="到着")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right", fontsize=11, framealpha=0.9)
    ax.plot([x0 + side * 0.04, x0 + side * 0.04 + 1000], [y0 + side * 0.04] * 2, color="#33414d", lw=3, zorder=9)
    ax.text(x0 + side * 0.04 + 500, y0 + side * 0.052, "1 km", ha="center", fontsize=11, zorder=9)
    ax.text(0.99, 0.01, CREDIT + "　灰: 信号なしで走れる道　薄赤: 信号のある点にかかる道", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color="#55616b")
    fig.savefig(path, dpi=100, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def draw_signal_field(net: Network, wards: dict, count: np.ndarray, routes: list[tuple[list[int], str]], starts: list[tuple[float, float, str]],
                      target: np.ndarray, path: Path, title: str, top: int = 12) -> None:
    """道を「目的地まで信号いくつ」で色分けして描く。routes は (点の並び, 色)、starts は (x, y, 名前)。"""
    setup_japanese_font()
    fig, ax = plt.subplots(figsize=(14, 12.8), facecolor=PAPER)
    e = np.flatnonzero(~net.ewalk & np.isfinite(count[net.eu]) & np.isfinite(count[net.ev]))
    c = np.clip(np.maximum(count[net.eu[e]], count[net.ev[e]]), 0, top).astype(int)
    cols = plt.cm.YlOrRd(np.linspace(0.08, 1.0, top + 1))
    cols[0] = (0.16, 0.62, 0.35, 1.0)
    ax.add_collection(LineCollection(_segments(net, e), colors=cols[c], linewidths=0.35, zorder=2))
    _wards(ax, wards, 0.8)
    t = np.flatnonzero(target[net.eu] & target[net.ev] & ~net.ewalk)
    ax.add_collection(LineCollection(_segments(net, t), colors="#1d6fb8", linewidths=2.2, zorder=4))
    for route, col in routes:
        p = np.asarray(route)
        ax.plot(net.x[p], net.y[p], color=col, lw=1.6, zorder=6, solid_capstyle="round")
    for x, y, name in starts:
        ax.scatter(x, y, s=42, color="white", edgecolor="#1c2530", linewidth=1.2, zorder=8)
        ax.text(x, y + 260, name, fontsize=9.5, ha="center", va="bottom", zorder=9, weight="bold",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=cols[k], lw=4, label=f"信号 {k}{' 以上' if k == top else ''}") for k in (0, 1, 2, 3, 4, 6, 8, 10, top)]
    handles.append(Line2D([0], [0], color="#1d6fb8", lw=3, label="荒川の自転車道(目的地)"))
    ax.legend(handles=handles, loc="lower right", fontsize=11, framealpha=0.92, bbox_to_anchor=(1.0, 0.03))
    ax.set_aspect("equal")
    ax.set_xlim(net.x.min() - 800, net.x.max() + 800)
    ax.set_ylim(net.y.min() - 800, net.y.max() + 800)
    ax.axis("off")
    ax.set_title(title, fontsize=17)
    ax.text(0.99, 0.005, CREDIT, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color="#55616b")
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
