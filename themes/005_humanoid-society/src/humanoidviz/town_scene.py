"""まちの計算の記録(record_town_*.npz)を、上から見た絵にする。

家・店・まちの充電器・修理工場の間を、小さなロボットが行き来する。計算はしない。状態と進み具合は、すべて記録から読む。
**位置は模式的なもの**である。計算では「家から店まで何メートル」という距離だけを持っているので、絵では、その距離だけ離れた向きを乱数で決めて家を置く。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection

from humanoidviz.dummy_map import draw_town_map

HOME, OUT, SHOP, BACK, TO_PUB, QUEUE, CHARGE, FROM_PUB, DOWN, WAIT, REPAIR = range(11)
PAPER, INK = "#dde4df", "#26323a"
COL = {"work": "#3b7dd8", "rest": "#9aa3aa", "walk": "#2f9e55", "shop": "#1f8a8a", "to_charge": "#e07b39", "queue": "#c0392b", "charge": "#d4a017",
       "down": "#b00020", "wait": "#8e44ad", "repair": "#6b5b95"}
LEGEND = [("家で作業", COL["work"]), ("買い物の行き帰り", COL["walk"]), ("充電器へ", COL["to_charge"]), ("充電の順番待ち", COL["queue"]), ("充電中", COL["charge"]),
          ("動けない(座り込んで回収待ち)", COL["down"]), ("修理の順番待ち", COL["wait"]), ("修理中", COL["repair"])]


class TownRecord:
    def __init__(self, path: Path, seed: int = 7):
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        self.state, self.frac, self.soc, self.where = d["state"].astype(int), d["frac"], d["soc"], d["where"].astype(int)
        self.series, self.dt = d["series"], self.meta["dt_min"]
        self.n = self.state.shape[1]
        self.steps = self.state.shape[0]
        rng = np.random.default_rng(seed)
        # 店 3 つ、充電器の場所 5 つ、修理工場 1 つ(模式的な配置)[m]
        self.shops = np.array([[-900.0, 500.0], [900.0, 600.0], [0.0, -800.0]])
        self.sites = np.array([[-1500.0, -300.0], [-300.0, 1300.0], [1500.0, -300.0], [300.0, -100.0], [-600.0, -1500.0]])
        self.depot = np.array([2100.0, 1500.0])
        shop_of = rng.integers(0, len(self.shops), self.n)
        ang = rng.uniform(0, 2 * math.pi, self.n)
        d_shop = np.minimum(d["d_shop"], 2200.0)                      # 絵に収めるため、遠い家は 2.2 km に寄せて描く
        self.shop_xy = self.shops[shop_of] + rng.normal(0, 25, (self.n, 2))
        self.home = self.shops[shop_of] + np.stack([np.cos(ang), np.sin(ang)], 1) * d_shop[:, None]
        self.home = np.clip(self.home, [-2500, -1900], [2500, 1900])
        site_of = np.argmin(np.linalg.norm(self.home[:, None, :] - self.sites[None, :, :], axis=2), axis=1)
        self.site_of, self.site_xy = site_of, self.sites[site_of]
        self.duration_min = self.steps * self.dt
        hours = (np.arange(self.steps) * self.dt / 60) % 24
        self.work_time = np.zeros(self.steps, dtype=bool)
        for a, b in self.meta["work_blocks"] + [self.meta["watch_block"]]:
            self.work_time |= (hours >= a) & (hours < b)

    def positions(self, i: int):
        """刻み i での、全ロボットの位置と種類。"""
        st, f, n = self.state[i], self.frac[i][:, None], self.n
        pos = self.home.copy()
        kind = np.where(self.work_time[i] & (self.soc[i] >= self.meta["low_soc"]), "work", "rest").astype(object)
        m = st == OUT
        pos[m], kind[m] = (self.home + (self.shop_xy - self.home) * f)[m], "walk"
        m = st == SHOP
        pos[m], kind[m] = self.shop_xy[m], "shop"
        m = st == BACK
        pos[m], kind[m] = (self.shop_xy + (self.home - self.shop_xy) * f)[m], "walk"
        m = st == TO_PUB
        pos[m], kind[m] = (self.home + (self.site_xy - self.home) * f)[m], "to_charge"
        m = st == FROM_PUB
        pos[m], kind[m] = (self.site_xy + (self.home - self.site_xy) * f)[m], "to_charge"
        for s_idx in range(len(self.sites)):                           # 充電器の前に、順番待ちの列を並べる
            for code, name, dy in ((QUEUE, "queue", -60.0), (CHARGE, "charge", 60.0)):
                idx = np.flatnonzero((st == code) & (self.site_of == s_idx))
                if len(idx):
                    k = np.arange(len(idx))
                    pos[idx] = self.sites[s_idx] + np.stack([(k % 16 - 7.5) * 34.0, dy * (1 + (k // 16) * 0.9) * np.ones(len(idx))], 1)
                    kind[idx] = name
        m = st == DOWN                                                  # 動けなくなった場所(歩いていた途中か、家)
        if m.any():
            w = self.where[i]
            p = self.home.copy()
            a = w == OUT
            p[a] = (self.home + (self.shop_xy - self.home) * f)[a]
            a = w == BACK
            p[a] = (self.shop_xy + (self.home - self.shop_xy) * f)[a]
            a = w == SHOP
            p[a] = self.shop_xy[a]
            a = w == TO_PUB
            p[a] = (self.home + (self.site_xy - self.home) * f)[a]
            a = w == FROM_PUB
            p[a] = (self.site_xy + (self.home - self.site_xy) * f)[a]
            pos[m], kind[m] = p[m], "down"
        for code, name, row in ((WAIT, "wait", 0), (REPAIR, "repair", 1)):
            idx = np.flatnonzero(st == code)
            if len(idx):
                k = np.arange(len(idx))
                pos[idx] = self.depot + np.stack([-(k % 20) * 34.0 + 150.0, -110.0 - row * 0 - (k // 20) * 70.0 - (0 if row else 140.0)], 1) if row == 0 else \
                    self.depot + np.stack([-(k % 20) * 34.0 + 150.0, 70.0 + (k // 20) * 70.0], 1)
                kind[idx] = name
        return pos, kind

    def at(self, minute: float):
        """時刻 [分] の位置。刻みの間は、同じ種類の動きならまっすぐつなぐ。"""
        x = min(max(minute / self.dt, 0.0), self.steps - 1.001)
        i = int(x)
        w = x - i
        p0, k0 = self.positions(i)
        p1, k1 = self.positions(i + 1)
        smooth = (k0 == k1) & np.isin(k0.astype(str), ("walk", "to_charge"))
        pos = np.where(smooth[:, None], p0 * (1 - w) + p1 * w, p0)
        return pos, k0, i


class TownView:
    """1 つの軸に、まちと小さなロボットを描く。"""

    def __init__(self, ax, rec: TownRecord, icon: float = 60.0, lw: float = 1.0, base_map: bool = True):
        self.ax, self.rec, self.icon = ax, rec, icon
        ax.set_xlim(-2650, 2650)
        ax.set_ylim(-2050, 2050)
        ax.set_aspect("equal")
        ax.axis("off")
        if base_map:
            draw_town_map(ax)                                     # 飾りの地図(計算には使わない)
        ax.scatter(rec.home[:, 0], rec.home[:, 1], s=14, marker="s", color="#aab3ad", zorder=1, linewidths=0)
        for k, xy in enumerate(rec.shops):
            ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(xy - [90, 60], 180, 120, boxstyle="round,pad=12", fc="#f6d9a8", ec="#8a6f3a", lw=1.2, zorder=2))
            ax.text(xy[0], xy[1] + 110, "店", fontsize=11, ha="center", color=INK, zorder=3)
        for xy in rec.sites:
            ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(xy - [280, 22], 560, 44, boxstyle="round,pad=6", fc="#fff2b8", ec="#a08a20", lw=1.0, zorder=2))
            ax.text(xy[0] - 300, xy[1], "充電", fontsize=10, ha="right", va="center", color=INK, zorder=3)
        ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(rec.depot - [560, 30], 760, 60, boxstyle="round,pad=8", fc="#e3d6ef", ec="#6b5b95", lw=1.2, zorder=2))
        ax.text(rec.depot[0] - 180, rec.depot[1], "修理工場", fontsize=11, ha="center", va="center", color=INK, zorder=3)
        self.limbs = LineCollection([], linewidths=lw * 2.4, zorder=5, capstyle="round")      # 手足は太く短く(丸っこい姿)
        ax.add_collection(self.limbs)
        self.heads = ax.scatter([], [], s=1, zorder=6, linewidths=0.4, edgecolors="#3d7a3a")
        self.pods = ax.scatter([], [], s=1, zorder=5.5, linewidths=0, color="#b7e38a")      # 枝豆のさやの形の耳(ずんだもんを思わせる見た目。自作の図形)
        self.dots = ax.scatter(rec.home[:, 0], rec.home[:, 1], s=14, marker="s", zorder=1.5, linewidths=0)
        px_per_m = ax.get_window_extent().width / 5300.0
        self.head_s = (0.3 * icon * px_per_m * 72 / ax.figure.dpi) ** 2 * 3.6      # 頭は大きく

    def update(self, minute: float) -> np.ndarray:
        r, H = self.rec, self.icon
        pos, kind, i = r.at(minute)
        kinds = kind.astype(str)
        home = np.isin(kinds, ("work", "rest"))
        self.dots.set_color([COL["work"] if k == "work" else "#aab3ad" for k in kinds])
        self.dots.set_alpha(None)
        idx = np.flatnonzero(~home)
        if not len(idx):
            self.limbs.set_segments([])
            self.heads.set_offsets(np.empty((0, 2)))
            self.pods.set_offsets(np.empty((0, 2)))
            return r.series[i]
        x, y, k = pos[idx, 0], pos[idx, 1], kinds[idx]
        down = k == "down"
        walking = np.isin(k, ("walk", "to_charge"))
        s = np.where(walking, np.sin(minute * 9.0 + idx) * 0.22 * H, 0.08 * H)
        low = np.where(down, 0.42 * H, 0.0)                       # 動けないロボットは、その場に座り込んだ姿で描く(倒れた姿にはしない)
        pt = lambda dx, dy: np.stack([x + dx, y + np.maximum(dy - low, 0.0)], 1)      # noqa: E731
        hip, neck = pt(0, 0.30 * H), pt(0, 0.62 * H)
        foot = np.where(down, 0.3 * H, s * 0.7)                         # 座り込むと、足は前に投げ出す
        segs = np.concatenate([np.stack([hip, neck], 1), np.stack([hip, pt(foot, 0)], 1), np.stack([hip, pt(-foot, 0)], 1), np.stack([neck, pt(-0.18 * H - s * 0.5, 0.42 * H)], 1), np.stack([neck, pt(0.18 * H + s * 0.5, 0.42 * H)], 1)])
        cols = np.array([COL.get(v, INK) for v in k], dtype=object)
        self.limbs.set_segments(segs)
        self.limbs.set_color(list(np.tile(cols, 5)))
        head = pt(0, 0.86 * H)
        self.heads.set_offsets(head)
        self.heads.set_sizes(np.full(len(idx), self.head_s))
        self.heads.set_facecolor("#8fd16a")                       # 頭はどれも緑。状態は体の色で見分ける
        self.pods.set_offsets(np.concatenate([head + [-0.27 * H, 0.2 * H], head + [0.27 * H, 0.2 * H]]))
        self.pods.set_sizes(np.full(2 * len(idx), self.head_s * 0.4))
        return r.series[i]
