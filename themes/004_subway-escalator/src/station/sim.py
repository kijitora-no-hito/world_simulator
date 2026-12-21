"""地下鉄の駅の歩行者シミュレーション(格子)。

ホーム(B4)に列車が着き、降りた客が B3 を経て B2 の改札を出るまでを計算する。

- 床は一辺 0.4 m の格子で、1 マスに 1 人。人は目的地までの距離の場(床場)を下る向きに、空いているマスへ進む。
- エスカレーター・階段は「列 × 段」のマスの並び。エスカレーターは一定の時間ごとに全員を 1 段送る。
  立つ人は運ばれるだけ、歩く人・階段を上る人は、前のマスが空いていれば自分の速さで進む。
- 乗り口の手前で、行列の長さと自分のしんどさから、乗り方(立つ・歩く・階段)を選ぶ。

描画はしない。位置の時系列を返すので、絵はそれを読んで作る。
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque

import numpy as np

from . import risk

STAND, WALK, CLIMB, RIDE = 0, 1, 2, 3
KIND_NAMES = {STAND: "立つ", WALK: "歩く", CLIMB: "階段", RIDE: "乗り物"}
INF = float("inf")
QKEYS = ("q02_s", "q16_s", "q50_s", "q84_s", "q98_s")
QPOINTS = (2.275, 15.866, 50.0, 84.134, 97.725)      # 正規分布の −2σ・−1σ・中央・+1σ・+2σ にあたる順位 [%]
NB = [(1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (-1, 0, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]


class Agent:
    __slots__ = ("id", "train", "state", "area", "x", "y", "speed", "climb", "effort", "adj_ok", "target", "opt", "dev", "lane", "step",
                 "moving", "next_t", "ev", "blocked", "t0", "t_alight", "kinds", "t_decide", "t_board", "t_top", "t_done", "climbed", "bank",
                 "falls", "injured", "fallmask")

    def __init__(self, i: int, train: int, t0: float):
        self.id, self.train, self.t0 = i, train, t0
        self.state, self.area, self.x, self.y = "train", -1, 0, 0
        self.target, self.opt, self.dev, self.lane, self.step, self.moving = None, None, None, 0, 0, False
        self.next_t, self.ev, self.blocked, self.bank = 0.0, 0, False, 0
        self.t_alight = self.t_done = math.nan
        self.kinds, self.t_decide, self.t_board, self.t_top = [-1, -1], [math.nan] * 2, [math.nan] * 2, [math.nan] * 2
        self.climbed = 0.0
        self.falls = self.injured = self.fallmask = 0


class Area:
    """1 つの階の床。wall[x][y] が壁、occ[x][y] がそこにいる人。"""

    def __init__(self, name: str, w: int, h: int):
        self.name, self.w, self.h = name, w, h
        self.wall = [[False] * h for _ in range(w)]
        self.occ: list[list[Agent | None]] = [[None] * h for _ in range(w)]
        self.fields: dict[str, list[list[float]]] = {}
        self.options: list[Option] = []          # この階から上へ行く手段(無ければ改札へ向かう)
        self.entry: dict[tuple[int, int], tuple[Option, int]] = {}

    def make_field(self, goals: list[tuple[int, int]], blocked: set[tuple[int, int]] = frozenset()) -> list[list[float]]:
        """goals までの距離(マス単位、斜めは 1.414)。壁と blocked は通れない。"""
        f = [[INF] * self.h for _ in range(self.w)]
        heap = []
        for g in goals:
            f[g[0]][g[1]] = 0.0
            heap.append((0.0, g[0], g[1]))
        heapq.heapify(heap)
        while heap:
            d, x, y = heapq.heappop(heap)
            if d > f[x][y]:
                continue
            for dx, dy, c in NB:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.w and 0 <= ny < self.h and not self.wall[nx][ny] and (nx, ny) not in blocked:
                    if dx and dy and (self.wall[x + dx][y] or self.wall[x][y + dy]):
                        continue
                    nd = d + c
                    if nd < f[nx][ny]:
                        f[nx][ny] = nd
                        heapq.heappush(heap, (nd, nx, ny))
        return f


class Option:
    """乗り方の選択肢(ある装置の、ある列の組を、ある使い方で使う)。"""

    def __init__(self, dev, lanes: list[int], kind: int):
        self.dev, self.lanes, self.kind = dev, lanes, kind
        self.key, self.n_wait, self.rate = "", 0, 1.0


class Ramp:
    """エスカレーター(belt > 0)または階段(belt = 0)。cells[列][段]。"""

    carrier = False

    def __init__(self, sim, index: int, spec: dict, n: int, rise: float, bank: int):
        self.sim, self.index, self.spec, self.n, self.rise, self.bank = sim, index, spec, n, rise, bank
        self.type = spec["type"]
        self.lanes = spec["lanes"]
        self.belt = spec.get("speed_mpm", 0) / 60.0 if self.type in ("escalator", "cable") else 0.0
        self.cells: list[list[Agent | None]] = [[None] * n for _ in range(self.lanes)]
        self.acc = 0.0
        self.exits: list[tuple[int, int]] = []
        self.dest = 0
        self.groups: dict[int, list[int]] = {}     # 列 → 同じ使い方の列(追い越しで移れる先)
        self.boarded: list[float] = []
        self.boarded_kind: list[int] = []
        self.blocked_s = 0.0

    def try_board(self, a: Agent, lane: int, kind: int, t: float) -> bool:
        c = self.cells[lane]
        if c[0] is not None:
            return False
        if kind == STAND:
            if c[1] is not None and not a.adj_ok:
                return False
        else:
            for k in range(1, self.sim.gap):
                if c[k] is not None:
                    return False
        c[0] = a
        a.dev, a.lane, a.step, a.moving = self, lane, 0, kind != STAND
        if a.moving:
            self.sim.schedule(a, t + self.sim.cell / a.climb)
        return True

    def update(self, t: float) -> None:
        """ベルトを進める。降り口がふさがっていたら止まる。"""
        if self.belt <= 0:
            return
        self.acc += self.belt * self.sim.dt
        cell = self.sim.cell
        while self.acc >= cell:
            tops = [c[-1] for c in self.cells]
            for lane, a in enumerate(tops):
                if a is not None and self.sim.place_exit(a, self, lane, t):
                    self.cells[lane][-1] = None
            if any(c[-1] is not None for c in self.cells):
                self.acc = cell
                self.blocked_s += self.sim.dt
                return
            self.acc -= cell
            for c in self.cells:
                c.pop()
                c.insert(0, None)
                for a in c:
                    if a is not None:
                        a.step += 1

    def mover_step(self, a: Agent, t: float) -> None:
        """歩く人・階段を上る人が 1 マス進む。"""
        sim, n = self.sim, self.n
        c, s = self.cells[a.lane], a.step
        if s == n - 1:
            if sim.place_exit(a, self, a.lane, t):
                c[s] = None
            else:
                a.blocked = True
                sim.schedule(a, t + sim.dt)
            return
        if all(c[k] is None for k in range(s + 1, min(n, s + 1 + sim.gap))):
            c[s], c[s + 1] = None, a
            a.step = s + 1
            a.climbed += self.rise / n
            sim.advance(a, t, sim.cell / a.climb)
            return
        for l2 in self.groups.get(a.lane, ()):          # 追い越し(となりの列が空いていれば移る)
            if abs(l2 - a.lane) != 1:
                continue
            c2 = self.cells[l2]
            if all(c2[k] is None for k in range(max(0, s - 1), min(n, s + 1 + sim.gap))):
                c[s], c2[s] = None, a
                a.lane = l2
                a.blocked = True
                sim.schedule(a, t + 0.3)
                return
        a.blocked = True
        sim.schedule(a, t + sim.dt)


class Carrier:
    """一定の間隔で、決まった人数をまとめて運ぶ装置(エレベーター、循環式の箱、リフト、大砲など)。"""

    carrier = True
    belt = 0.0

    def __init__(self, sim, index: int, spec: dict, rise: float, bank: int):
        self.sim, self.index, self.spec, self.rise, self.bank = sim, index, spec, rise, bank
        self.type, self.lanes, self.n = spec["type"], spec["lanes"], 0
        self.batch, self.period, self.ride = spec["batch"], spec["period_s"], spec["ride_s"]
        self.headway = spec.get("board_headway_s", 0.6)
        self.hopper: list[Agent] = []
        self.transit: deque = deque()
        self.unload: deque = deque()
        self.next_dep = self.period
        self.last_in = [-INF] * self.lanes
        self.last_out = [-INF] * self.lanes
        self.exits, self.dest = [], 0
        self.boarded: list[float] = []
        self.boarded_kind: list[int] = []
        self.blocked_s = 0.0
        self.departures: list[tuple[float, int]] = []

    def try_board(self, a: Agent, lane: int, kind: int, t: float) -> bool:
        if len(self.hopper) >= self.batch or t < self.last_in[lane] + self.headway:
            return False
        self.last_in[lane] = t
        self.hopper.append(a)
        a.dev, a.lane, a.step, a.moving = self, lane, 0, False
        return True

    def update(self, t: float) -> None:
        if t >= self.next_dep:
            self.next_dep += self.period
            if self.hopper:
                extra = 0.0
                if self.type == "catapult":          # 着地のたびに、一定の確率で転ぶ。転んだ人が起き上がるまで、次の打ち出しを待つ
                    J = self.sim.J or {}
                    for a in self.hopper:
                        for k, v in enumerate(self.spec["land_ms"]):
                            if self.sim.hazard(a, "catapult", v):
                                a.fallmask |= 1 << k
                                extra += J.get("get_up_s", 0.0)
                    self.next_dep += extra
                self.transit.append((t + self.ride + extra, self.hopper))
                self.departures.append((t, len(self.hopper)))
                for a in self.hopper:
                    a.step = 1
                self.hopper = []
        while self.transit and self.transit[0][0] <= t:
            self.unload.extend(self.transit.popleft()[1])
        waiting = bool(self.unload)
        for lane in range(self.lanes):
            if self.unload and t >= self.last_out[lane] + self.headway and self.sim.place_exit(self.unload[0], self, lane, t):
                self.unload.popleft()
                self.last_out[lane] = t
        if waiting and len(self.unload) > self.batch:
            self.blocked_s += self.sim.dt


def effort_median(cfg: dict) -> tuple[float, float]:
    """しんどさの中央値と、歩く・歩かないの境目。空いている基準のエスカレーターで、歩く人の割合が free_walk_share になるように決める。"""
    P, E, c = cfg["people"], cfg["people"]["effort"], cfg["cell"]
    ref, S = E["reference"], cfg["station"]
    belt, climb = ref["speed_mpm"] / 60.0, P["climb_speed"]["mean"]
    n = round(ref["rise_m"] / math.sin(math.radians(S["incline_deg"])) / c) + 2 * S["flat_steps"]
    t_stand, t_walk = n * c / belt, n * c / (belt + climb)
    e_crit = (t_stand - t_walk) / t_walk             # これよりしんどさが小さい人は歩く
    share = min(max(E["free_walk_share"], 1e-6), 1 - 1e-6)
    from statistics import NormalDist
    return e_crit / math.exp(NormalDist().inv_cdf(share) * E["sigma"]), e_crit


class Sim:
    """1 回の計算。cfg は config/default.yaml の形の辞書。"""

    def __init__(self, cfg: dict, seed: int, record: bool = False):
        self.cfg, self.rng, self.record = cfg, random.Random(seed), record
        self.hrng, self.J = random.Random(seed + 7919), cfg.get("injury")      # 転倒・怪我は別の乱数で決める(人の流れの計算に影響させない)
        self.dt, self.cell = cfg["time"]["dt"], cfg["cell"]
        P = cfg["people"]
        self.gap, self.retry = P["mover_gap_cells"], P["retry_s"]
        self.R = P["decide_radius_m"] / self.cell
        self.front = max(1, round(P["queue_lane_m"] / self.cell))     # 乗り口の手前の、その列に並ぶ人だけが入れるマスの数
        self.tick, self.t = 0, 0.0
        self.effort_median, self.effort_crit = effort_median(cfg)
        self.buckets: dict[int, list] = {}
        self.agents: list[Agent] = []
        self.devices: list = []
        self.areas: list[Area] = []
        self.snaps: list[np.ndarray] = []
        self.series: list[tuple] = []
        self.done = 0
        self._build()
        self._make_people()

    # ------------------------------------------------------------ 駅を組み立てる

    def _ramp_cells(self, spec: dict, rise: float) -> int:
        S = self.cfg["station"]
        n = round(rise / math.sin(math.radians(S["incline_deg"])) / self.cell)
        if spec["type"] in ("escalator", "cable"):
            return n + 2 * S["flat_steps"]
        return n + (math.ceil(rise / S["stair_landing_every_m"]) - 1) * S["stair_landing_cells"]

    @staticmethod
    def _layout(specs: list[dict], h: int) -> tuple[list[list[int]], int, int]:
        """装置を横に並べたときの、各装置の列の y。装置の間は壁 1 マス。"""
        total = sum(s["lanes"] for s in specs) + len(specs) - 1
        y = (h - total) // 2
        y0, out = y, []
        for s in specs:
            out.append(list(range(y, y + s["lanes"])))
            y += s["lanes"] + 1
        return out, y0 - 1, y0 + total

    def _options(self, dev, spec: dict) -> list[Option]:
        lanes = list(range(spec["lanes"]))
        if dev.carrier:
            return [Option(dev, lanes, RIDE)]
        if spec["type"] == "stairs":
            return [Option(dev, lanes, CLIMB)]
        if spec["type"] == "cable":          # ケーブルにぶら下がるリフト: 立って乗るエスカレーターと同じ扱い(歩けない)
            return [Option(dev, lanes, STAND)]
        mode = spec.get("mode", self.cfg["escalator_mode"])
        if mode == "stand_both":
            return [Option(dev, lanes, STAND)]
        if mode == "walk_both":
            return [Option(dev, lanes, WALK)]
        return [Option(dev, lanes[:-1], STAND), Option(dev, lanes[-1:], WALK)]      # 右の 1 列を歩く列にする

    def _build(self) -> None:
        S, c = self.cfg["station"], self.cell
        dims = [(S["platform"]["length_m"], S["platform"]["width_m"]), (S["b3"]["length_m"], S["b3"]["width_m"]), (S["b2"]["length_m"], S["b2"]["width_m"])]
        self.areas = [Area(n, round(L / c), round(W / c)) for n, (L, W) in zip(("B4", "B3", "B2"), dims)]
        entry_x = [round(S["bank1_x_m"] / c) - 1, self.areas[1].w - 2]
        self.entry_x = entry_x
        for b, key in enumerate(("bank1", "bank2")):
            specs, rise = self.cfg[key], S[f"rise{b + 1}_m"]
            src, dst = self.areas[b], self.areas[b + 1]
            ys_in, lo, hi = self._layout(specs, src.h)
            ys_out, _, _ = self._layout(specs, dst.h)
            ex = entry_x[b]
            if b == 0:        # ホームの上の装置は、乗り口から先が壁になる
                depth = max(int(self._ramp_cells(s, rise) * math.cos(math.radians(S["incline_deg"]))) for s in specs)
                for x in range(ex + 1, min(src.w, ex + 1 + depth)):
                    for y in range(max(0, lo), min(src.h, hi + 1)):
                        src.wall[x][y] = True
            else:
                for y in range(src.h):
                    src.wall[ex + 1][y] = True
            for y in (lo, hi):          # 装置の両脇の手すり(乗り口の手前まで)
                if 0 <= y < src.h:
                    src.wall[ex][y] = True
            for spec, yin, yout in zip(specs, ys_in, ys_out):
                if len(yin) > 1 and 0 <= yin[-1] + 1 < src.h and yin[-1] + 1 != hi:
                    src.wall[ex][yin[-1] + 1] = True
                if spec.get("direction") == "down" or spec["type"] == "none":
                    for y in yin:
                        src.wall[ex][y] = True
                    continue
                if spec["type"] in ("escalator", "stairs", "cable"):
                    dev = Ramp(self, len(self.devices), spec, self._ramp_cells(spec, rise), rise, b)
                else:
                    dev = Carrier(self, len(self.devices), spec, rise, b)
                dev.exits, dev.dest, dev.entry_ys, dev.exit_ys = [(1, y) for y in yout], b + 1, yin, yout
                dev.through = None
                if b == 0 and spec.get("through") is not None and dev.carrier:
                    # 二段で飛ばす装置: B3 には降りず、B2 の through 番目の装置の位置に着く
                    k, into = spec["through"], round(3.0 / c)
                    ys2 = self._layout(self.cfg["bank2"], self.areas[2].h)[0][k]
                    dev.through, dev.into, dev.rise = k, into, S["rise1_m"] + S["rise2_m"]
                    dev.exits, dev.dest, dev.exit_ys = [(1 + into, y) for y in ys2[:dev.lanes]], 2, ys2
                elif b == 0 and spec.get("through") is not None:
                    # B3 の通路も動く床でつなぎ、B2 まで乗り換えなしで運ぶ(bank2 の through 番目の装置の位置に出る)
                    k = spec["through"]
                    into = round(S.get("through_into_b2_m", 0.0) / c)
                    n = dev.n + round(S["b3"]["length_m"] / c) + self._ramp_cells(self.cfg["bank2"][k], S["rise2_m"]) + into
                    dev.through, dev.n_first, dev.n, dev.rise = k, dev.n, n, S["rise1_m"] + S["rise2_m"]
                    dev.cells = [[None] * n for _ in range(dev.lanes)]
                    ys2 = self._layout(self.cfg["bank2"], self.areas[2].h)[0][k]
                    dev.exits, dev.dest, dev.exit_ys = [(1 + into, y) for y in ys2[:dev.lanes]], 2, ys2
                    dev.into = into
                self.devices.append(dev)
                for opt in self._options(dev, spec):
                    opt.key = f"o{len(src.options)}"
                    src.options.append(opt)
                    for lane in opt.lanes:
                        src.entry[(ex, yin[lane])] = (opt, lane)
                        if not dev.carrier:
                            dev.groups[lane] = opt.lanes if opt.kind != STAND else []
                    opt.rate = self._rate(opt)
            front = {o.key: {(ex - k, src_y) for (x_, src_y), (oo, _) in src.entry.items() if oo is o for k in range(self.front)} for o in src.options}
            still = set(self._waiting_cells()) if b == 0 else set()      # 並んで待つ人は、よけて歩く
            src.fields["any"] = src.make_field(list(src.entry), still)
            for o in src.options:
                blocked = still.union(*(v for k, v in front.items() if k != o.key))
                src.fields[o.key] = src.make_field([xy for xy, (oo, _) in src.entry.items() if oo is o], blocked)
        hall = self.areas[2]
        gx = hall.w - 2
        self.gate_x = gx
        self.gate_ys = [min(hall.h - 1, int((i + 0.5) * hall.h / S["gates"])) for i in range(S["gates"])]
        for y in range(hall.h):
            hall.wall[gx][y] = y not in self.gate_ys
            hall.wall[gx + 1][y] = True
        for i, y in enumerate(self.gate_ys):          # 改札機ごとの場。客は、近さと並んでいる人数から 1 台を選ぶ
            hall.fields[f"g{i}"] = hall.make_field([(gx, y)])
        self.gate_n = [0] * len(self.gate_ys)
        self.gate_last = {y: -INF for y in self.gate_ys}
        # 動く床(ホームの上。乗り口へ向かって流れる)
        self.floor_belts = []
        fb = self.cfg.get("floor_belt")
        if fb:
            plat = self.areas[0]
            for d in self.devices:
                if d.bank == 0 and d.through is not None:
                    x0 = max(0, entry_x[0] - round(fb["length_m"] / c))
                    self.floor_belts.append({"area": plat, "ys": list(d.entry_ys), "x0": x0, "x1": entry_x[0], "v": fb["speed_mpm"] / 60.0, "acc": 0.0})
        self.carried = 0

    def _rate(self, o: Option) -> float:
        """客が行列の待ち時間を見積もるときに使う、その乗り方のおおよその処理能力 [人/s]。"""
        d, P = o.dev, self.cfg["people"]
        if o.kind == RIDE:
            return d.batch / d.period
        if o.kind == STAND:
            return len(o.lanes) * d.belt / self.cell / (2.0 - P["adjacent_step_prob"])
        return len(o.lanes) * (d.belt + 0.5) / (self.cell * self.gap) * (0.8 if o.kind == WALK else 1.0)

    def _make_people(self) -> None:
        P, T, c = self.cfg["people"], self.cfg["train"], self.cell
        rng, plat = self.rng, self.areas[0]

        def trunc(spec):
            while True:
                v = rng.gauss(spec["mean"], spec["sd"])
                if spec["min"] <= v <= spec["max"]:
                    return v

        self.doors = []
        for ti, tr in enumerate(self.cfg["trains"]):
            y = 0 if tr["side"] == 0 else plat.h - 1
            doors = []
            for car in range(T["cars"]):
                for off in T["door_offsets_m"]:
                    x0 = int((car * T["car_length_m"] + off) / c) - T["door_cells"] // 2
                    doors.append({"cells": [(min(plat.w - 1, x0 + k), y) for k in range(T["door_cells"])], "queue": deque(), "last": [-INF] * T["door_cells"], "t": tr["t"]})
            for _ in range(tr["alight"]):
                a = Agent(len(self.agents), ti, tr["t"])
                a.speed, a.climb = trunc(P["walk_speed"]), trunc(P["climb_speed"])
                a.effort = self.effort_median * math.exp(rng.gauss(0.0, P["effort"]["sigma"]))
                self.agents.append(a)
                rng.choice(doors)["queue"].append(a)
            self.doors.extend(doors)
        self.n_pass = len(self.agents)
        for x, y in self._waiting_cells():       # 次の電車を待つ人。動かない(動く床に乗っていれば運ばれる)
            if plat.occ[x][y] is None:
                a = Agent(len(self.agents), -1, 0.0)
                a.speed, a.climb, a.effort = trunc(P["walk_speed"]), trunc(P["climb_speed"]), 0.0
                a.state, a.area, a.x, a.y, a.adj_ok = "waiting", 0, x, y, True
                plat.occ[x][y] = a
                self.agents.append(a)

    def _waiting_cells(self) -> list[tuple[int, int]]:
        """電車を待つ人の立つマス。ドアの両脇に 1 列ずつ、ホームの内側へ向かって並ぶ(ドアの正面は降りる人のために空ける)。"""
        W, T, c, plat = self.cfg.get("waiting"), self.cfg["train"], self.cell, self.areas[0]
        if not W:
            return []
        out = []
        for side in W["sides"]:
            for car in range(T["cars"]):
                for off in T["door_offsets_m"]:
                    x0 = int((car * T["car_length_m"] + off) / c) - T["door_cells"] // 2
                    for i in range(W["per_door"]):
                        x = x0 - 1 if i % 2 == 0 else x0 + T["door_cells"]
                        y = 1 + i // 2 if side == 0 else plat.h - 2 - i // 2
                        if 0 <= x < plat.w and not plat.wall[x][y]:
                            out.append((x, y))
        return out

    # ------------------------------------------------------------ 時間の進め方

    def schedule(self, a: Agent, t: float) -> None:
        a.next_t = t
        a.ev += 1
        k = max(self.tick + 1, math.ceil(t / self.dt - 1e-9))
        self.buckets.setdefault(k, []).append((a, a.ev))

    def advance(self, a: Agent, t: float, dur: float) -> None:
        """1 マス進んだあとの、次に動く時刻。ふさがれていなければ端数を持ち越して、平均の速さを正しく保つ。"""
        base = t if a.blocked or a.next_t < t - self.dt else a.next_t
        a.blocked = False
        self.schedule(a, base + dur)

    def hazard(self, a: Agent, key: str, v: float) -> bool:
        """装置を 1 回使うときに転ぶかどうか。転んだら、そのときの速さ v [m/s] から、救急搬送されるほどの怪我かどうかも決める(risk.py)。"""
        J = self.J
        if not J or self.hrng.random() >= J["fall_prob"].get(key, 0.0):
            return False
        a.falls += 1
        if self.hrng.random() < risk.injury_prob(self.cfg, key, v):
            a.injured += 1
        return True

    def place_exit(self, a: Agent, dev, lane: int, t: float) -> bool:
        """装置の降り口に人を置く。ふさがっていたら、まわりの空いたマスへ。置けなければ False。"""
        area = self.areas[dev.dest]
        x, y = dev.exits[lane]
        if a.train < 0:          # 運ばれてしまった電車待ちの人は、上に着いた時点で数えて消す(戻る動きは計算しない)
            a.state, a.t_done = "lost", t
            self.carried += 1
            return True
        for dx, dy in ((0, 0), (1, 0), (1, 1), (1, -1), (2, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= ny < area.h and not area.wall[nx][ny] and area.occ[nx][ny] is None:
                area.occ[nx][ny] = a
                a.state, a.area, a.x, a.y, a.dev, a.opt, a.moving = "walk", dev.dest, nx, ny, None, None, False
                a.t_top[dev.bank] = t - a.t0
                a.bank = dev.dest
                if dev.dest - dev.bank == 2:
                    a.kinds[1], a.t_top[1] = a.kinds[0], t - a.t0
                if area.options:
                    a.target = "any"
                else:
                    a.lane = -1
                    self._pick_gate(a, area)
                a.blocked = True
                self.schedule(a, t + self.cell / a.speed)
                return True
        return False

    def _pick_gate(self, a: Agent, area: Area) -> None:
        """改札機を選ぶ: そこまで歩く時間 + 先に向かっている人数 × 1 人が通る時間 が最小の 1 台。選び直すのは 2 秒以上早くなるとき。"""
        hw, best, bv, cur = self.cfg["station"]["gate_headway_s"], -1, INF, INF
        for i in range(len(self.gate_ys)):
            n = self.gate_n[i] - (1 if i == a.lane else 0)
            cost = area.fields[f"g{i}"][a.x][a.y] * self.cell / a.speed + n * hw
            if i == a.lane:
                cur = cost
            if cost < bv:
                best, bv = i, cost
        if a.lane >= 0:
            if best == a.lane or bv > cur - 2.0:
                return
            self.gate_n[a.lane] -= 1
        a.lane, a.target = best, f"g{best}"
        self.gate_n[best] += 1

    def _choose(self, a: Agent, area: Area, t: float) -> None:
        """行列の長さ・乗っている時間・自分の足で上るしんどさから、乗り方を選ぶ。並んでいる途中の選び直しにも使う。"""
        P, c, rng = self.cfg["people"], self.cell, self.rng
        best, bv, stay = None, INF, INF
        can_stand = any(o.kind == STAND for o in area.options)
        for o in area.options:
            d = o.dev
            if o.kind == WALK and can_stand and a.climb < P["walk_lane_min_speed"]:
                continue          # 上るのが遅い人は、立つ列があるなら歩く列には入らない(後ろをつかえさせるので)
            if o.kind == RIDE:
                ride, own = d.ride + d.period / 2, 0.0
            elif o.kind == STAND:
                ride, own = d.n * c / d.belt, 0.0
            else:      # 自分の足で上る
                ride = d.n * c / (d.belt + a.climb)
                own = ride
            ahead = o.n_wait
            if o is a.opt:          # いま並んでいる列は、自分より前にいる人数を、乗り口までの距離から見積もる
                dist = area.fields[o.key][a.x][a.y]
                ahead = min(o.n_wait - 1, 1.57 * dist * dist)
            cost = (ahead / o.rate + ride) * math.exp(rng.gauss(0.0, P["perception_sigma"])) + a.effort * own
            if o is a.opt:
                stay = cost
            if cost < bv:
                best, bv = o, cost
        if a.opt is not None:
            if best is a.opt or bv > P["switch_ratio"] * stay:
                return
            a.opt.n_wait -= 1
        else:
            a.t_decide[best.dev.bank] = t - a.t0
            a.adj_ok = rng.random() < P["adjacent_step_prob"]
        a.opt, a.target = best, best.key
        best.n_wait += 1
        a.kinds[best.dev.bank] = best.kind

    def _act(self, a: Agent, t: float) -> None:
        if a.state == "ramp":
            a.dev.mover_step(a, t)
            return
        if a.state != "walk":
            return
        area = self.areas[a.area]
        x, y = a.x, a.y
        if a.opt is None and area.options and area.fields["any"][x][y] <= self.R:
            self._choose(a, area, t)
        forced = area.entry.get((x, y))
        if forced is not None and forced[0] is not a.opt:      # 動く床に運ばれて、選んでいない乗り口に来てしまった
            if a.opt is not None:
                a.opt.n_wait -= 1
            elif math.isnan(a.t_decide[forced[0].dev.bank]):
                a.t_decide[forced[0].dev.bank] = t - a.t0
                a.adj_ok = True
            a.opt, a.target = forced[0], forced[0].key
            a.opt.n_wait += 1
            a.kinds[a.opt.dev.bank] = a.opt.kind
        f = area.fields[a.target]
        cur = f[x][y]
        if cur == 0.0:
            if a.opt is not None:
                opt, lane = area.entry[(x, y)]
                if opt.dev.try_board(a, lane, opt.kind, t):
                    area.occ[x][y] = None
                    opt.n_wait -= 1
                    a.state = "ride" if opt.dev.carrier or not a.moving else "ramp"
                    a.t_board[opt.dev.bank] = t - a.t0
                    opt.dev.boarded.append(t)
                    d = opt.dev
                    if not d.carrier:
                        key = "cable" if d.type == "cable" else ("stand", "walk", "stairs")[opt.kind]
                        self.hazard(a, key, d.belt + (a.climb if opt.kind != STAND else 0.0))
                    opt.dev.boarded_kind.append(opt.kind)
                else:
                    self.schedule(a, t + self.dt)
            elif t >= self.gate_last[y] + self.cfg["station"]["gate_headway_s"]:
                self.gate_last[y] = t
                self.gate_n[a.lane] -= 1
                area.occ[x][y] = None
                a.state, a.t_done = "done", t - a.t0
                self.done += a.train >= 0
            else:
                self.schedule(a, t + self.dt)
            return
        occ, w, h, rnd = area.occ, area.w, area.h, self.rng.random
        best, bv, side = None, cur - 1e-6, None
        for dx, dy, cost in NB:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and occ[nx][ny] is None:
                v = f[nx][ny]
                if v == INF:
                    continue
                v2 = v + rnd() * 0.3
                if v2 < bv:
                    best, bv = (nx, ny, cost), v2
                elif v <= cur + 0.5 and side is None:
                    side = (nx, ny, cost)
        if best is None and side is not None and rnd() < 0.15:      # ふさがれたら、たまに横へずれる
            best = side
        if best is None:
            # 行き先の違う人どうしが向かい合ってふさぎ合ったら、場所を入れ替える(すれ違い)
            bx, by, bf = -1, -1, cur
            for dx, dy, _ in NB:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and f[nx][ny] < bf:
                    bx, by, bf = nx, ny, f[nx][ny]
            b = occ[bx][by] if bx >= 0 else None
            if b is not None and b.target != a.target and b.state == "walk":
                fb = area.fields[b.target]
                if fb[x][y] < fb[bx][by]:
                    occ[x][y], occ[bx][by] = b, a
                    a.x, a.y, b.x, b.y = bx, by, x, y
                    a.blocked = b.blocked = True
                    self.schedule(a, t + 1.5 * self.cell / a.speed)
                    self.schedule(b, t + 1.5 * self.cell / b.speed)
                    return
            a.blocked = True
            if a.opt is not None and cur > self.front and rnd() < self.retry / self.cfg["people"]["rethink_s"]:
                self._choose(a, area, t)
            elif not area.options and rnd() < 0.2:          # 改札の前で止まったら、空いている改札機へ移る
                self._pick_gate(a, area)
            self.schedule(a, t + self.retry)
            return
        occ[x][y] = None
        a.x, a.y = best[0], best[1]
        occ[a.x][a.y] = a
        self.advance(a, t, best[2] * self.cell / a.speed)

    def _doors(self, t: float) -> None:
        hw, occ = self.cfg["train"]["door_headway_s"], self.areas[0].occ
        for d in self.doors:
            q = d["queue"]
            if not q or t < d["t"]:
                continue
            for k, (x, y) in enumerate(d["cells"]):
                if q and occ[x][y] is None and t >= d["last"][k] + hw:
                    a = q.popleft()
                    d["last"][k] = t
                    occ[x][y] = a
                    a.state, a.area, a.x, a.y, a.target, a.t_alight = "walk", 0, x, y, "any", t - a.t0
                    a.blocked = True
                    self.schedule(a, t + self.cell / a.speed)

    def _floor_belt(self, fb: dict, t: float) -> None:
        """動く床の上の人を、前が空いていれば 1 マス運ぶ。立ち止まっている電車待ちの人も運ぶ。"""
        fb["acc"] += fb["v"] * self.dt
        if fb["acc"] < self.cell:
            return
        fb["acc"] -= self.cell
        area = fb["area"]
        occ = area.occ
        for y in fb["ys"]:
            for x in range(fb["x1"] - 1, fb["x0"] - 1, -1):
                a = occ[x][y]
                if a is None or occ[x + 1][y] is not None:
                    continue
                occ[x][y], occ[x + 1][y] = None, a
                a.x = x + 1
                if a.state == "waiting" and (x + 1, y) in area.entry:
                    a.state, a.t0 = "walk", t
                    a.target = "any"
                    self.schedule(a, t + self.dt)

    def _snapshot(self) -> None:
        arr = np.full((len(self.agents), 3), -1, dtype=np.int16)
        for a in self.agents:
            if a.state in ("walk", "waiting"):
                arr[a.id] = (a.area, a.x, a.y)
            elif a.state in ("ramp", "ride"):
                arr[a.id] = (10 + a.dev.index, a.lane, a.step)
            elif a.state == "done":
                arr[a.id, 0] = 99
        self.snaps.append(arr)

    def run(self) -> dict:
        T = self.cfg["time"]
        n_ticks, snap_every, n = int(T["t_max"] / self.dt), max(1, round(T["snapshot"] / self.dt)), self.n_pass
        per_s = round(1.0 / self.dt)
        shuffle = self.rng.shuffle
        while self.tick < n_ticks and self.done < n:
            t = self.t = self.tick * self.dt
            self._doors(t)
            for d in self.devices:
                d.update(t)
            for fb in self.floor_belts:
                self._floor_belt(fb, t)
            due = self.buckets.pop(self.tick, None)
            if due:
                shuffle(due)
                for a, ev in due:
                    if ev == a.ev:
                        self._act(a, t)
            if self.record and self.tick % snap_every == 0:
                self._snapshot()
            if self.tick % per_s == 0:
                w = [sum(o.n_wait for o in ar.options) for ar in self.areas[:2]]
                on = [0, 0, 0]
                for a in self.agents:
                    if a.state == "walk" and a.train >= 0:
                        on[a.area] += 1
                self.series.append((t, on[0], on[1], on[2], w[0], w[1], self.done))
            self.tick += 1
        return self.result()

    # ------------------------------------------------------------ 結果

    def result(self) -> dict:
        A = self.agents[:self.n_pass]
        col = lambda f: np.array([f(a) for a in A], dtype=float)      # noqa: E731
        out = {
            "finished": self.done == len(A), "carried": self.carried, "n_waiting": len(self.agents) - self.n_pass,
            "t_end": self.t,
            "train": col(lambda a: a.train), "t0": col(lambda a: a.t0), "t_alight": col(lambda a: a.t_alight), "t_done": col(lambda a: a.t_done),
            "climbed": col(lambda a: a.climbed), "falls": col(lambda a: a.falls), "injured": col(lambda a: a.injured), "fallmask": col(lambda a: a.fallmask), "effort": col(lambda a: a.effort), "climb": col(lambda a: a.climb),
            "series": np.array(self.series, dtype=float),
            "keen": np.array([a.effort < self.effort_crit for a in A], dtype=bool),
            "devices": [{"index": d.index, "type": d.type, "bank": d.bank, "lanes": d.lanes, "n": d.n, "belt": d.belt, "label": d.spec.get("label", ""),
                         "boarded": np.array(d.boarded), "boarded_kind": np.array(d.boarded_kind), "blocked_s": d.blocked_s, "entry_ys": d.entry_ys, "exit_ys": d.exit_ys,
                         "departures": getattr(d, "departures", []), "through": d.through, "dest": d.dest, "rise": d.rise, "n_first": getattr(d, "n_first", d.n), "into": getattr(d, "into", 0),
                         "ride": getattr(d, "ride", 0.0), "period": getattr(d, "period", 0.0), "spec": d.spec} for d in self.devices],
        }
        for b in range(2):
            out[f"kind{b + 1}"] = col(lambda a: a.kinds[b])
            out[f"t_decide{b + 1}"] = col(lambda a: a.t_decide[b])
            out[f"t_board{b + 1}"] = col(lambda a: a.t_board[b])
            out[f"t_top{b + 1}"] = col(lambda a: a.t_top[b])
        if self.record:
            out["snaps"] = np.stack(self.snaps)
            out["walls"] = [np.array(ar.wall, dtype=bool) for ar in self.areas]
            out["geometry"] = {"floor_belts": [{k: v for k, v in fb.items() if k != "area"} for fb in self.floor_belts], "entry_x": self.entry_x, "gate_x": self.gate_x, "gate_ys": self.gate_ys,
                               "doors": [{"cells": d["cells"], "t": d["t"]} for d in self.doors]}
        return out


def summarize(r: dict) -> dict:
    """1 回の計算の結果を、比べるための数値にまとめる。時刻は最初の列車のドアが開いてから [s]。"""
    done = r["t_done"] + r["t0"]
    journey = r["t_done"]
    ok = ~np.isnan(journey)
    s = r["series"]
    out = {
        "finished": bool(r["finished"]),
        "n": int(len(journey)),
        "clear_s": float(np.nanmax(done)) if ok.any() else math.nan,                      # 最後の 1 人が改札を出る
        "platform_clear_s": float(np.nanmax(r["t_board1"] + r["t0"])) if ok.any() else math.nan,   # 最後の 1 人がホームを離れる
        "mean_s": float(np.nanmean(journey)), "median_s": float(np.nanmedian(journey)), "p95_s": float(np.nanpercentile(journey, 95)),
        # 改札を出た順に並べたときの、−2σ・−1σ・中央値・+1σ・+2σ の位置の人が出るまでの時間(出られなかった人は最後に並べる)
        **{k: float(v) for k, v in zip(QKEYS, np.percentile(np.where(ok, journey, np.inf), QPOINTS, method="lower"))},
        "max_wait1": float(s[:, 4].max()), "max_wait2": float(s[:, 5].max()),
        "wait1_mean_s": float(np.nanmean(r["t_board1"] - r["t_decide1"])), "wait2_mean_s": float(np.nanmean(r["t_board2"] - r["t_decide2"])),
        "climbed_m": float(np.mean(r["climbed"])),
        "mean_keen_s": float(np.nanmean(journey[r["keen"]])) if r["keen"].any() else math.nan,           # 歩くのをいとわない人(空いていれば歩く人)
        "mean_rest_s": float(np.nanmean(journey[~r["keen"]])) if (~r["keen"]).any() else math.nan,         # それ以外の人
        "blocked_s": float(sum(d["blocked_s"] for d in r["devices"])),
        "falls_per_1000": float(np.sum(r["falls"]) / len(journey) * 1000), "injured_per_1000": float(np.sum(r["injured"] > 0) / len(journey) * 1000),
        "carried": int(r["carried"]), "n_waiting": int(r["n_waiting"]),
    }
    for b in (1, 2):
        k = r[f"kind{b}"]
        for kind, name in ((STAND, "stand"), (WALK, "walk"), (CLIMB, "stairs"), (RIDE, "ride")):
            out[f"share{b}_{name}"] = float(np.mean(k == kind))
        t = np.sort(np.concatenate([d["boarded"] for d in r["devices"] if d["bank"] == b - 1] or [np.array([])]))
        out[f"peak_flow{b}_pm"] = float(max((np.searchsorted(t, x + 30.0) - i - 1 for i, x in enumerate(t)), default=0) * 2.0)   # 30 秒間の最大 [人/分]
        k0, k1 = int(len(t) * 0.25), int(len(t) * 0.75)
        busy = len(t) > 8 and t[k1] > t[k0]
        out[f"mid_flow{b}_pm"] = float((k1 - k0) / (t[k1] - t[k0]) * 60.0) if busy else 0.0                 # 中ほどの半数が乗る間の流量
        devs = [d for d in r["devices"] if d["bank"] == b - 1]
        tt = np.concatenate([d["boarded"] for d in devs] or [np.array([])])
        kk = np.concatenate([d["boarded_kind"] for d in devs] or [np.array([])])
        for kind, name in ((STAND, "stand"), (WALK, "walk"), (CLIMB, "stairs")):      # 同じ時間帯の、乗り方ごとの流量
            out[f"flow{b}_{name}_pm"] = float(np.sum((kk == kind) & (tt >= t[k0]) & (tt < t[k1])) / (t[k1] - t[k0]) * 60.0) if busy else 0.0
    return out
