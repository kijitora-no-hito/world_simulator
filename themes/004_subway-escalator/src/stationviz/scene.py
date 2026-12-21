"""計算の記録(record_*.npz)を、駅を斜め上から見た絵にする。

計算は格子(0.4 m)だが、描くときは 0.5 秒ごとの位置をなめらかにつなぎ、小さな棒人間を歩かせる。
ここでは計算をしない。位置・乗り方・人数・転んだかどうかは、すべて記録から読む。
装置の絵(カタパルト、ケーブルのリフト)は自作の図形で、実在の製品や作品の形を写したものではない。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection

ROLL_DEG = 58.0          # 視点のロール角 [°]: ホームの長さの向き(x 軸)を軸に、真横(0°)から真上(90°)へ回した角度。大きいほど列が見分けやすい
KX = 0.0                 # 長さの向きの傾き(使わない。ホームは画面に水平に置く)
KY = (0.0, math.sin(math.radians(ROLL_DEG)))      # 奥行き(ホームの幅の向き)1 m の、画面での右・上へのずれ
KZ = math.cos(math.radians(ROLL_DEG))             # 高さ 1 m の、画面での長さ
COL = {"stand": "#2f6fd0", "walk": "#e8452c", "stairs": "#2f9e55", "ride": "#8e44ad", "none": "#666666", "waiting": "#8a8f98", "carried": "#d81b9a", "fallen": "#b00020"}
KIND_COL = [COL["stand"], COL["walk"], COL["stairs"], COL["ride"]]
PAPER, INK = "#dde4df", "#26323a"
FLOOR = {0: "#f3c9d0", 1: "#f4e3b5", 2: "#f6d9a8"}
NORMAL, FLYING, HANGING, LYING = 0, 1, 2, 3
HANG_Z = 0.9             # ぶら下がる人の足が、斜面から浮く高さ [m]


def proj(x, y, z):
    """駅の座標 [m](x: ホームの長さの向き、y: 幅の向き、z: 高さ)→ 画面の座標 [m]。"""
    x, y, z = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    return x + KY[0] * y, z * KZ + KY[1] * y + KX * x


class Record:
    """1 回の計算の記録と、駅の形。"""

    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        self.snaps = d["snaps"].astype(int)
        self.series, self.walls = d["series"], [d["wall0"], d["wall1"], d["wall2"]]
        self.c, self.dt = self.meta["cell"], self.meta["snapshot"]
        self.n_pass, self.n = self.meta["n_pass"], self.snaps.shape[1]
        pad = lambda a: np.concatenate([np.asarray(a).astype(int), np.zeros(self.n - len(a), dtype=int)])      # noqa: E731
        self.kind = [pad(d["kind1"]), pad(d["kind2"])]
        self.fallmask = pad(d["fallmask"]) if "fallmask" in d else np.zeros(self.n, dtype=int)
        S, G = self.meta["station"], self.meta["geometry"]
        self.S, self.G = S, G
        tan = math.tan(math.radians(S["incline_deg"]))
        self.rise = [S["rise1_m"], S["rise2_m"]]
        self.run = [r / tan for r in self.rise]
        self.width = [w.shape[1] * self.c for w in self.walls]
        self.length = [w.shape[0] * self.c for w in self.walls]
        self.yoff = [(self.width[0] - w) / 2 for w in self.width]
        self.xe = [(G["entry_x"][0] + 1) * self.c]
        self.x0 = [0.0, self.xe[0] + self.run[0]]
        self.xe.append(self.x0[1] + (G["entry_x"][1] + 1) * self.c)
        self.x0.append(self.xe[1] + self.run[1])
        self.z = [0.0, self.rise[0], self.rise[0] + self.rise[1]]
        self.devices = {10 + d["index"]: d for d in self.meta["devices"]}
        self.duration = self.snaps.shape[0] * self.dt
        self._positions()

    def lane_y(self, dev: dict, lane: int, top: bool) -> float:
        b = dev["dest"] if top else dev["bank"]
        ys = dev["exit_ys"] if top else dev["entry_ys"]
        return (ys[min(lane, len(ys) - 1)] + 0.5) * self.c + self.yoff[b]

    def lane_ys(self, dev: dict, lane):
        lane = np.clip(np.asarray(lane), 0, dev["lanes"] - 1)
        y0 = np.array([self.lane_y(dev, k, False) for k in range(dev["lanes"])])[lane]
        y1 = np.array([self.lane_y(dev, k, True) for k in range(dev["lanes"])])[lane]
        return y0, y1

    def ramp_xyz(self, dev: dict, lane, frac):
        """装置の上の位置。frac は乗り口 0 → 降り口 1(段の番号 ÷ 段の数)。"""
        b = dev["bank"]
        frac = np.asarray(frac, dtype=float)
        y0, y1 = self.lane_ys(dev, lane)
        if dev.get("through") is None:
            return self.xe[b] + frac * self.run[b], y0 + (y1 - y0) * frac, self.z[b] + frac * self.rise[b]
        n, n1, into = dev["n"], dev["n_first"], dev["into"]            # ⑥ ひと続きの動く床: 上り → 平ら → 上り → 平ら
        nb3 = round(self.S["b3"]["length_m"] / self.c)
        n2 = n - n1 - nb3 - into
        s = frac * n
        xs = [self.xe[0], self.x0[1], self.xe[1], self.x0[2], self.x0[2] + (1 + into) * self.c]
        zs = [self.z[0], self.z[1], self.z[1], self.z[2], self.z[2]]
        edges = np.cumsum([0, n1, nb3, n2, max(into, 1)])
        return np.interp(s, edges, xs), y0 + (y1 - y0) * np.clip(s / (n1 + nb3 + n2), 0, 1), np.interp(s, edges, zs)

    def catapult_points(self, dev: dict):
        """カタパルト 1 台目・2 台目・着地点の x と高さ。"""
        dx = dev["spec"]["dx_m"]
        x = [self.xe[0] + 1.0, self.xe[0] + 1.0 + dx[0], self.xe[0] + 1.0 + dx[0] + dx[1]]
        return x, self.z

    def _catapult(self, dev: dict, m, a, b):
        """二段カタパルトの上の人の位置と姿勢。打ち出されてからの時間で、飛ぶ → (転ぶ)→ 飛ぶ → (転ぶ)。"""
        T, N = m.shape
        spec = dev["spec"]
        t1, t2 = spec["flight_s"]
        get_up = (self.meta.get("injury") or {}).get("get_up_s", 5.0)
        dep = np.where(m & (b == 1), np.arange(T)[:, None], T).min(axis=0)
        tau = ((np.arange(T)[:, None] - dep[None, :]) * self.dt)[m]
        who = np.broadcast_to(np.arange(N)[None, :], (T, N))[m]
        on = (b[m] == 1)
        f1, f2 = (self.fallmask[who] & 1) > 0, (self.fallmask[who] & 2) > 0
        e1 = t1 + np.where(f1, get_up, 0.0) + spec["pause_s"]          # 2 段目に撃たれる時刻
        xs, zs = self.catapult_points(dev)
        y0, y1 = self.lane_ys(dev, a[m])
        x, z, pose = np.full(tau.shape, xs[0]), np.full(tau.shape, zs[0]), np.zeros(tau.shape, dtype=int)
        y = y0.copy()
        s1 = on & (tau < t1)
        fr = np.clip(tau / t1, 0, 1)
        x[s1], z[s1], pose[s1] = (xs[0] + (xs[1] - xs[0]) * fr)[s1], (zs[0] + (zs[1] - zs[0]) * (1 - (1 - fr) ** 2))[s1], FLYING
        g1 = on & (tau >= t1) & (tau < e1)
        x[g1], z[g1] = xs[1], zs[1]
        pose[g1 & f1 & (tau < t1 + get_up)] = LYING
        s2 = on & (tau >= e1) & (tau < e1 + t2)
        fr = np.clip((tau - e1) / t2, 0, 1)
        x[s2], z[s2], pose[s2] = (xs[1] + (xs[2] - xs[1]) * fr)[s2], (zs[1] + (zs[2] - zs[1]) * (1 - (1 - fr) ** 2))[s2], FLYING
        y[s2] = (y0 + (y1 - y0) * fr)[s2]
        g2 = on & (tau >= e1 + t2)
        x[g2], z[g2], y[g2] = xs[2], zs[2], y1[g2]
        pose[g2 & f2 & (tau < e1 + t2 + get_up)] = LYING
        return x, y, z, pose

    def _positions(self) -> None:
        """記録の各時刻の、全員の位置 [m]・どの層にいるか・姿勢・足を動かした距離。"""
        T, N, c = self.snaps.shape[0], self.n, self.c
        pos, layer, pose = np.zeros((T, N, 3)), np.full((T, N), -1), np.zeros((T, N), dtype=int)
        place, a, b = self.snaps[..., 0], self.snaps[..., 1], self.snaps[..., 2]
        for k in range(3):
            m = place == k
            pos[m] = np.stack([self.x0[k] + (a[m] + 0.5) * c, (b[m] + 0.5) * c + self.yoff[k], np.full(m.sum(), self.z[k])], axis=1)
            layer[m] = 2 * k
        stepping = np.zeros((T, N), dtype=bool)          # 装置の上で、自分の足で上っている
        for code, dev in self.devices.items():
            m = place == code
            if not m.any():
                continue
            if dev["type"] == "catapult":
                x, y, z, p = self._catapult(dev, m, a, b)
                pose[m] = p
            elif dev["n"] > 0:
                x, y, z = self.ramp_xyz(dev, a[m], (b[m] + 0.5) / dev["n"])
                if dev["type"] == "cable":
                    z = z + HANG_Z
                    pose[m] = HANGING
                kind = np.broadcast_to(self.kind[dev["bank"]][None, :], (T, N))
                stepping |= m & ((kind == 1) | (kind == 2) | (dev["type"] == "stairs"))
            else:                           # 箱でまとめて運ぶ装置: 乗ってから ride 秒かけて上へ
                dep = np.where(m & (b == 1), np.arange(T)[:, None], T).min(axis=0)
                tt = np.broadcast_to(np.arange(T)[:, None], (T, N))
                frac = np.clip((tt - dep[None, :]) * self.dt / max(dev["ride"], 1e-6), 0, 1)[m] * (b[m] == 1)
                x, y, z = self.ramp_xyz(dev, a[m], frac)
                x = self.xe[dev["bank"]] + np.where(frac >= 1, self.run[dev["bank"]], 1.2)
            pos[m] = np.stack([x, y, z], axis=1)
            layer[m] = 2 * dev["bank"] + 1 if dev["dest"] - dev["bank"] == 1 else 3
        self.pos, self.layer, self.pose = pos, layer, pose
        both = (layer[1:] >= 0) & (layer[:-1] >= 0)
        own = np.zeros((T, N))
        dist = np.linalg.norm(pos[1:] - pos[:-1], axis=2)
        on_floor = (place[1:] < 10) & (place[:-1] < 10)
        own[1:] = np.where(both & on_floor, dist, 0.0)
        own[1:] += np.where(both & stepping[1:] & (b[1:] != b[:-1]), 0.7, 0.0)      # エスカレーターを歩く人・階段の人は、進んでいる間ずっと足を動かす
        self.walked = np.cumsum(own, axis=0)

    def at(self, t: float):
        """時刻 t [s] の位置(記録の間はまっすぐつなぐ)、層、歩いた距離、姿勢。"""
        f = min(max(t / self.dt, 0.0), self.snaps.shape[0] - 1.001)
        i = int(f)
        w = f - i
        l0, l1 = self.layer[i], self.layer[i + 1]
        vis = (l0 >= 0) & (l1 >= 0)
        pos = self.pos[i] * (1 - w) + self.pos[i + 1] * w
        layer = np.where(vis, np.maximum(l0, l1) if w > 0.5 else l0, -1)
        return pos, layer, self.walked[i] * (1 - w) + self.walked[i + 1] * w, self.pose[i if w < 0.5 else i + 1]

    def colors(self, layer: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """人ごとの色: いま向かっている(乗っている)区間の乗り方。電車を待つ人は灰色、運ばれた人・転んだ人は別の色。"""
        bank = np.clip(layer // 2, 0, 1)
        k = np.where(bank == 0, self.kind[0], self.kind[1])
        out = np.array(KIND_COL + [COL["none"]], dtype=object)[np.where((k >= 0) & (k < 4), k, 4)]
        out[layer >= 4] = INK
        idx = np.arange(self.n)
        out[(idx >= self.n_pass) & (layer > 0)] = COL["carried"]
        out[(idx >= self.n_pass) & (layer <= 0)] = COL["waiting"]
        out[pose == LYING] = COL["fallen"]
        return out


class View:
    """1 つの軸に駅を描き、時刻ごとに人を描き直す。"""

    def __init__(self, ax, rec: Record, xlim: tuple[float, float], ylim: tuple[float, float], person: float = 1.0, lw: float = 1.4):
        self.ax, self.rec, self.person, self.lw = ax, rec, person, lw
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        self._static()
        self.limbs = [LineCollection([], linewidths=lw, zorder=10 * k + 5, capstyle="round") for k in range(5)]
        self.heads = [ax.scatter([], [], s=1, zorder=10 * k + 6, linewidths=0) for k in range(5)]
        for lc in self.limbs:
            ax.add_collection(lc)
        px_per_m = ax.get_window_extent().width / (xlim[1] - xlim[0])
        self.head_s = (0.30 * person * px_per_m * 72 / ax.figure.dpi) ** 2

    # ---- 動かないもの

    def _quad(self, x0, x1, y0, y1, z0, z1, color, zorder, edge=None, alpha=1.0, lw=0.8):
        px, py = proj([x0, x1, x1, x0], [y0, y0, y1, y1], [z0, z1, z1, z0])
        self.ax.fill(px, py, color=color, zorder=zorder, ec=edge, lw=lw, alpha=alpha)

    def _line(self, xs, ys, zs, color, zorder, lw=1.0, alpha=1.0):
        px, py = proj(xs, ys, zs)
        self.ax.plot(px, py, color=color, lw=lw, zorder=zorder, alpha=alpha, solid_capstyle="round")

    def _catapult(self, x, y0, y1, z, zorder) -> None:
        """カタパルト: 黒い台、後ろが低く前が開いた座面、打ち出す向き(上の階の側)へ斜めに伸びる 2 本のレール。"""
        self._quad(x - 1.1, x + 1.3, y0 - 0.25, y1 + 0.25, z, z, "#2b2f33", zorder, edge="#111417")
        self._quad(x - 0.9, x + 0.9, y0 - 0.1, y1 + 0.1, z + 0.75, z + 0.12, "#59616a", zorder + 0.2, edge="#111417")
        for y in (y0 - 0.2, y1 + 0.2):
            self._line([x + 1.1, x + 2.3], [y, y], [z + 0.15, z + 3.1], "#1c1f23", zorder + 4.3, lw=3.2)      # レールは人垣の上に見せる
            self._line([x + 0.5, x + 2.3], [y, y], [z + 0.15, z + 3.1], "#1c1f23", zorder + 4.3, lw=1.4)
            for f in (0.3, 0.55, 0.8):
                self._line([x + 1.1 + 1.2 * f, x + 0.5 + 1.8 * f - 0.25], [y, y], [z + 0.15 + 2.95 * f, z + 0.15 + 2.95 * f - 0.45], "#1c1f23", zorder + 4.3, lw=1.0)
        for k in range(3):
            self._line([x + 0.5 - 0.35 * k] * 2, [y0, y1], [z + 0.26 + 0.12 * k] * 2, "#9fe0a8", zorder + 0.4, lw=1.0)

    def _cable_station(self, x, y0, y1, z, zorder) -> None:
        """リフトの駅: 緑がかった台、柱、上の腕。"""
        ym = (y0 + y1) / 2
        self._quad(x - 0.9, x + 0.9, y0 - 0.35, y1 + 0.35, z, z, "#5d6b52", zorder, edge="#2b3327")
        self._quad(x - 0.45, x + 0.45, y0 - 0.1, y1 + 0.1, z + 0.05, z + 0.05, "#3a3f3a", zorder + 0.1)
        self._line([x, x], [ym, ym], [z, z + HANG_Z + 2.35], "#22272b", zorder + 0.2, lw=3.4)
        self._line([x, x], [ym, ym], [z + 1.4, z + 2.0], "#4d6b4a", zorder + 0.3, lw=4.6)
        self._line([x, x], [y0 - 0.25, y1 + 0.25], [z + HANG_Z + 2.35] * 2, "#22272b", zorder + 0.2, lw=2.6)
        for y in (y0 - 0.3, y1 + 0.3):
            self._line([x, x], [ym, y], [z + HANG_Z + 2.2, z + 0.05], "#22272b", zorder + 0.15, lw=0.7)

    def _static(self) -> None:
        r, c = self.rec, self.rec.c
        W = r.width[0]
        for side in {0 if d["cells"][0][1] == 0 else 1 for d in r.G["doors"]}:          # 着いた列車の床とドアの位置(中の人は描かない)
            y0, y1 = (-3.0, -0.25) if side == 0 else (W + 0.25, W + 3.0)
            self._quad(0, r.length[0], y0, y1, -0.1, -0.1, "#c9d3d8", 1, edge="#8b989f")
            for d in r.G["doors"]:
                if (d["cells"][0][1] == 0) == (side == 0):
                    xs = [(cx + 0.5) * c for cx, _ in d["cells"]]
                    self._quad(min(xs) - 0.3, max(xs) + 0.3, y1 if side == 0 else y0 - 0.25, (y1 + 0.25) if side == 0 else y0, 0, 0, "#f0a030", 3)
        for k in range(3):
            self._quad(r.x0[k], r.x0[k] + r.length[k], r.yoff[k], r.yoff[k] + r.width[k], r.z[k], r.z[k], FLOOR[k], 10 * k, edge="#8a6f6f", lw=1.0, alpha=1.0 if k == 0 else 0.93)
        for fb in r.G.get("floor_belts", []):
            ys = [(y + 0.5) * c for y in fb["ys"]]
            self._quad(fb["x0"] * c, (fb["x1"] + 1) * c, min(ys) - c / 2, max(ys) + c / 2, 0, 0, "#9fb4c8", 1, edge="#5f7890")
            for x in np.arange(fb["x0"] * c + 1, fb["x1"] * c, 3.0):
                self._line([x, x + 0.8], [np.mean(ys)] * 2, [0.01] * 2, "#5f7890", 2, lw=1.2)
        gx = r.x0[2] + (r.G["gate_x"] + 0.5) * c
        for y in range(r.walls[2].shape[1]):
            if y not in r.G["gate_ys"]:
                yy = y * c + r.yoff[2]
                self._quad(gx - 0.2, gx + 0.2, yy, yy + c, r.z[2], r.z[2], "#e07b39", 21)
        for dev in r.meta["devices"]:
            b = dev["bank"]
            ys = [r.lane_y(dev, k, False) for k in range(dev["lanes"])]
            y0, y1 = min(ys) - c / 2, max(ys) + c / 2
            zo = 10 * b + 3
            if dev["type"] == "catapult":
                xs, zs = r.catapult_points(dev)
                self._catapult(xs[0], y0, y1, zs[0], 3)
                self._catapult(xs[1], y0, y1, zs[1], 13)
                self._quad(xs[2] - 0.8, xs[2] + 0.8, r.lane_y(dev, 0, True) - 0.4, r.lane_y(dev, dev["lanes"] - 1, True) + 0.4, zs[2], zs[2], "#c8b98f", 21, edge="#8a7a50")
                continue
            if dev.get("through") is not None:
                xs = [r.xe[0], r.x0[1], r.xe[1], r.x0[2], r.x0[2] + (1 + dev["into"]) * c]
                zs = [r.z[0], r.z[1], r.z[1], r.z[2], r.z[2]]
                for k in range(4):
                    self._quad(xs[k], xs[k + 1], y0, y1, zs[k], zs[k + 1], "#9fb4c8", 10 * min(b + (k + 1) // 2, 2) + 3 if k % 2 == 0 else 10 * ((k + 1) // 2) + 1, edge="#5f7890")
                continue
            if dev["type"] == "cable":
                self._cable_station(r.xe[b] + 0.3, y0 + 0.2, y1 - 0.2, r.z[b], zo)
                self._cable_station(r.xe[b] + r.run[b] - 0.3, y0 + 0.2, y1 - 0.2, r.z[b + 1], zo + 10)
                for y in ys:
                    self._line([r.xe[b] + 0.3, r.xe[b] + r.run[b] - 0.3], [y, y], [r.z[b] + HANG_Z + 2.3, r.z[b + 1] + HANG_Z + 2.3], "#22272b", zo + 4.5, lw=1.3)
                continue
            if dev["n"] > 0:              # エスカレーター・階段: 列ごとに色を変えて、列を見分けやすくする
                shades = {"escalator": ("#9fb0c2", "#c3cfdb"), "stairs": ("#cdbfa6", "#e4dac6")}[dev["type"]]
                for k, y in enumerate(ys):
                    self._quad(r.xe[b], r.xe[b] + r.run[b], y - c / 2, y + c / 2, r.z[b], r.z[b + 1], shades[k % 2], zo, edge="#6d7b88", alpha=0.97, lw=0.5)
                for f in np.linspace(0, 1, int(r.run[b] / (0.4 if dev["type"] == "stairs" else 0.8)) + 1)[1:-1]:
                    self._line([r.xe[b] + f * r.run[b]] * 2, [y0, y1], [r.z[b] + f * r.rise[b]] * 2, "#6d7b88", zo + 1, lw=0.35, alpha=0.6)
            else:                         # 箱でまとめて運ぶ装置は、縦の筒として描く
                self._quad(r.xe[b] + 0.4, r.xe[b] + 2.0, y0, y1, r.z[b], r.z[b], "#e3d6ef", zo, edge="#6d7b88")
                for yy in (y0, y1):
                    self._line([r.xe[b] + 1.2] * 2, [yy, yy], [r.z[b], r.z[b + 1]], "#6d7b88", zo, lw=0.8, alpha=0.5)

    # ---- 人

    def update(self, t: float) -> None:
        r, P = self.rec, self.person
        pos, layer, walked, pose = r.at(t)
        cols = r.colors(layer, pose)
        swing = np.sin(walked * (2 * math.pi / 1.4)) * 0.36
        for k in range(5):
            idx = np.flatnonzero(layer == k)
            if not len(idx):
                self.limbs[k].set_segments([])
                self.heads[k].set_offsets(np.empty((0, 2)))
                continue
            idx = idx[np.argsort(-pos[idx, 1], kind="stable")]          # 奥の人から描く
            x, y, z, s, ps = pos[idx, 0], pos[idx, 1], pos[idx, 2], swing[idx], pose[idx]
            n = len(idx)

            def pick(normal, flying, hanging, lying):
                return np.select([ps == FLYING, ps == HANGING, ps == LYING], [np.full(n, flying), np.full(n, hanging), np.full(n, lying)], normal) * P

            zero = np.zeros(n)
            pts = {  # 足もとからの (前後, 高さ)
                "hip": (pick(zero, 0, 0, 0), pick(zero + 0.8, 0.8, 0.8, 0.15)),
                "neck": (pick(zero, 0, 0, 0.6), pick(zero + 1.38, 1.38, 1.38, 0.15)),
                "head": (pick(zero, 0, 0, 0.82), pick(zero + 1.58, 1.58, 1.58, 0.17)),
                "foot1": (pick(s, 0.35, 0.08, -0.75), pick(zero, 0.1, 0, 0.1)),
                "foot2": (pick(-s, -0.35, -0.08, -0.7), pick(zero, 0.1, 0, 0.22)),
                "hand1": (pick(-s * 0.9, 0.3, 0.1, 0.3), pick(zero + 0.92, 1.85, 2.3, 0.4)),
                "hand2": (pick(s * 0.9, -0.3, -0.1, 0.9), pick(zero + 0.92, 1.85, 2.3, 0.32)),
            }

            def at(name):
                px, py = proj(x + pts[name][0], y, z + pts[name][1])
                return np.stack([px, py], 1)

            hip, neck = at("hip"), at("neck")
            segs = np.concatenate([np.stack([hip, neck], 1), np.stack([hip, at("foot1")], 1), np.stack([hip, at("foot2")], 1),
                                   np.stack([neck, at("hand1")], 1), np.stack([neck, at("hand2")], 1)])
            self.limbs[k].set_segments(segs)
            self.limbs[k].set_color(list(np.tile(cols[idx], 5)))
            self.heads[k].set_offsets(at("head"))
            self.heads[k].set_sizes(np.full(n, self.head_s))
            self.heads[k].set_color(list(cols[idx]))
