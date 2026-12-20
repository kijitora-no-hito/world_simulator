"""工程のアニメーション: 記録した案件の経過を、人とロボット(エージェント)が工程の間を動く絵にする。

描くものはすべて devsim.trace.record の記録から決まる。位置をなめらかにつなぐ以外の演出は足していない。
"""

from __future__ import annotations

import numpy as np

from . import product
from .canvas import CUSTOMER, INK, PEOPLE, TRACK, Canvas, bug, card, person, robot, tag
from .poc import View

STATIONS = ["cust", "spec", "impl", "review", "verify", "done"]
ST_X = {"cust": 165, "spec": 478, "impl": 790, "review": 1102, "verify": 1414, "done": 1745}
ST_W = {"done": 310}
ST_NAME = {"cust": "顧客", "spec": "仕様・設計", "impl": "実装", "review": "確認・レビュー", "verify": "検証", "done": "完了・納品"}
ST_COLOR = {"cust": "#e8e4d8", "spec": "#e3ecf7", "impl": "#e6f3e6", "review": "#f7ecd9", "verify": "#efe6f5", "done": "#e3f1ef"}
HUMAN_ST = {"req": "cust", "spec": "spec", "impl": "impl", "steer": "impl", "rescue": "impl", "fix": "impl", "check": "review", "review": "review",
            "selfreview": "review", "verify": "verify", "setup": "verify", "deliver": "done"}
HUMAN_LABEL = {"req": "要件定義", "spec": "仕様・設計", "impl": "実装", "steer": "指示", "rescue": "立て直し", "fix": "手直し", "check": "確認", "review": "レビュー",
               "selfreview": "見直し", "verify": "検証", "setup": "検証の仕組みづくり", "deliver": "納品"}
AGENT_ST = {"part": "impl", "conflict": "impl", "fix": "impl", "areview": "review", "verify": "verify"}     # 管理役("manage")は、受け持ちの作業役と同じ工程に立つ
AGENT_TOOL = {"part": None, "manage": None, "conflict": "wrench", "fix": "wrench", "areview": "magnifier", "verify": "check"}
CARD_ST = {"new": "cust", "wait": "cust", "spec": "spec", "impl": "impl", "steer": "impl", "a_part": "impl", "rescue": "impl", "a_conflict": "impl",
           "fix": "impl", "a_fix": "impl", "check": "review", "a_areview": "review", "review": "review", "selfreview": "review",
           "verify": "verify", "a_verify": "verify", "done": "done"}
EVENT_AT = {"agent_fail": ("impl", "エージェントが失敗", "#d1495b"), "conflict": ("impl", "ほかの作業と衝突", "#b5651d"), "redo": ("spec", "作り直し", "#b5651d"),
            "change": ("cust", "仕様変更", CUSTOMER), "found_check": ("review", "欠陥 {n} 件", "#d1495b"), "found_review": ("review", "欠陥 {n} 件", "#d1495b"),
            "found_areview": ("review", "欠陥 {n} 件", "#d1495b"), "found_verify": ("verify", "欠陥 {n} 件", "#d1495b"), "found_accept": ("cust", "受入で欠陥 {n} 件", "#d1495b")}
PHASE_NAME = {"req": "要件定義", "dev": "開発", "accept": "受入試験・納品", "done": "検収"}
PHASE_COLOR = {"req": "#c9b458", "dev": "#5aa469", "accept": "#7768ae", "done": "#7768ae"}
TEAL = "#1f9e8f"
MANAGER = "#e0a100"      # 管理役のエージェントの帯と印の色


class Office:
    """記録 1 本ぶんのアニメーション。frame(i) で i 番目のフレームを描く。"""

    def __init__(self, trace: dict, title: str, fps: int = 30, hours_per_second: float = 12.0, horizon_hours: float | None = None, hold: float = 3.0):
        self.tr, self.title, self.fps = trace, title, fps
        self.fph = fps / hours_per_second                      # 1 時間あたりのフレーム数
        self.n_hours = len(trace["frames"])
        self.horizon = horizon_hours or self.n_hours
        self.n_frames = int(self.n_hours * self.fph + hold * fps)
        self.nh = trace["team"]["humans"]
        self.na = trace["team"]["ai_users"] * trace["team"]["agents_per_user"]
        self.per = trace["team"]["agents_per_user"]
        self.nm = trace.get("managers", 0)                     # 1 人が持つエージェントのうち、管理役の数(記録の並びでは後ろの nm 体)
        self.n_cards = len(trace["tasks"])
        self.caption = None                                     # 動画では、見出しの代わりにセリフのテロップを出す
        self._plan()

    # ------------------------------------------------------------ 位置の計画(全フレームぶんを先に決める)

    def is_manager(self, a: int) -> bool:
        return self.nm > 0 and a % self.per >= self.per - self.nm

    @staticmethod
    def _station(x: list) -> str:
        return AGENT_ST[x[2] if x[0] == "manage" else x[0]]

    def _home(self, a: int) -> tuple[float, float]:
        if self.nm:                                             # 上の段に管理役、下の段に作業役
            nw = self.na - self.nm
            if self.is_manager(a):
                return 582 + (a - nw - (self.nm - 1) / 2) * 80, 262
            cols = min(nw, 8)
            return 582 + (a % cols - (cols - 1) / 2) * 80, 150 - (a // cols) * 112
        cols = min(self.na, 7)
        rows = (self.na + cols - 1) // cols
        col, row = a % cols, a // cols
        return 582 + (col - (cols - 1) / 2) * (86 if rows > 1 else 120), (262 if rows > 1 else 130) - row * 112

    def _plan(self) -> None:
        tr, nh, na = self.tr, self.nh, self.na
        H = self.n_hours
        hp = np.zeros((H, nh, 2)); ap = np.zeros((H, max(na, 1), 2)); cp = np.zeros((H, self.n_cards, 2))
        self.worked = []                                        # 時間ごと: 札の番号 → 触っている者の色
        for hi, fr in enumerate(tr["frames"]):
            at: dict[str, list[int]] = {}
            for i, j in enumerate(fr["humans"]):
                at.setdefault(HUMAN_ST[j[0]] if j else "rest", []).append(i)
            for st, ids in at.items():
                for k, i in enumerate(ids):
                    off = (k - (len(ids) - 1) / 2) * 84
                    hp[hi, i] = (90 + k * 90, 110) if st == "rest" else ((ST_X[st] + 62 + off, 572) if st == "cust" else (ST_X[st] + off, 572))
            at = {}
            flat = [x for per in fr["agents"] for x in per] + [None] * na
            for a in range(na):
                if flat[a]:
                    at.setdefault(self._station(flat[a]), []).append(a)
                else:
                    ap[hi, a] = self._home(a)
            for st, ids in at.items():
                gap = min(68.0, 230.0 / max(len(ids) - 1, 1))
                for k, a in enumerate(ids):
                    ap[hi, a] = (ST_X[st] + (k - (len(ids) - 1) / 2) * gap, 440)
            at = {}
            stage = fr["stage"]
            for k in range(self.n_cards):
                at.setdefault(CARD_ST[stage[k]] if k < len(stage) else "cust", []).append(k)
            for st, ids in at.items():
                for n, k in enumerate(ids):
                    cp[hi, k] = (ST_X[st] + (n % 6 - 2.5) * 46, 852 - (n // 6) * 50)
            w = {}
            for i, j in enumerate(fr["humans"]):
                if j and j[0] not in ("req", "setup", "deliver"):
                    w[j[1]] = PEOPLE[i % len(PEOPLE)]
            for a in range(na):
                if flat[a]:
                    w.setdefault(flat[a][1], TEAL)
            self.worked.append(w)
        idx = np.minimum((np.arange(self.n_frames) / self.fph).astype(int), H - 1)
        self.hour_of = idx
        k = 1.0 - np.exp(-6.0 / self.fps)                        # なめらかに追いかける(時定数 約 0.17 秒)
        self.hp, self.ap, self.cp = (self._ease(x[idx], k) for x in (hp, ap, cp))
        # 出来事: 吹き出しのように出て消える札、ロボットの失敗の顔
        self.pops, self.fail_until = [], np.zeros(max(na, 1), dtype=int)
        self.fails: list[tuple[int, int, int]] = []
        stack: dict[tuple[int, str], int] = {}
        for t, kind, tid, n in tr["events"]:
            st, text, color = EVENT_AT[kind]
            f0 = int(t * self.fph)
            slot = stack.get((int(t) // 3, st), 0)
            stack[(int(t) // 3, st)] = slot + 1
            self.pops.append((f0, st, text.format(n=n), color, slot))
            if kind == "agent_fail" and int(t) < H:
                flat = [x for per in tr["frames"][int(t)]["agents"] for x in per]
                for a, x in enumerate(flat):
                    if x and x[1] == tid and x[0] == "part":
                        self.fails.append((f0, f0 + int(1.2 * self.fps), a))
        ev = tr["events"]
        self.found_at = sorted(t for t, kind, _, n in ev if kind.startswith("found") for _ in range(n))

    @staticmethod
    def _ease(x: np.ndarray, k: float) -> np.ndarray:
        out = np.empty_like(x)
        out[0] = x[0]
        for f in range(1, len(x)):
            out[f] = out[f - 1] + (x[f] - out[f - 1]) * k
        return out

    # ------------------------------------------------------------ 描画

    def frame(self, c: Canvas, f: int):
        tr, hi = self.tr, int(self.hour_of[min(f, self.n_frames - 1)])
        f = min(f, self.n_frames - 1)
        fr = tr["frames"][hi]
        ended = f >= self.n_hours * self.fph
        phase = "done" if ended else fr["phase"]
        sec = f / self.fps
        c.begin()
        # 見出しと時間の帯
        c.text(40, 1038, self.caption or self.title, 44, INK, ha="left", weight="bold")
        month = (hi + 1) / 160.0
        c.text(1880, 1040, f"{month:.1f} か月目" if not ended else f"検収まで {tr['hours'] / 160:.1f} か月", 44, INK, ha="right", weight="bold")
        if not ended:
            c.text(1500, 1040, PHASE_NAME[phase], 34, "#ffffff", box=PHASE_COLOR[phase], weight="bold")
        x0, x1 = 40, 1880
        c.rrect(x0, 972, x1 - x0, 20, TRACK, r=10)
        frames = tr["frames"]
        start = 0
        for h in range(1, hi + 2):
            if h == hi + 1 or frames[h]["phase"] != frames[start]["phase"]:
                c.rect(x0 + (x1 - x0) * start / self.horizon, 972, (x1 - x0) * (h - start) / self.horizon, 20, PHASE_COLOR[frames[start]["phase"]])
                start = h
        for m in range(1, int(self.horizon / 160) + 1):
            xm = x0 + (x1 - x0) * m * 160 / self.horizon
            c.line([xm, xm], [966, 998], "#8a8678", 1.5)
            c.text(xm, 952, f"{m} か月", 20, "#6b6759")
        # 工程の床
        for st in STATIONS:
            w = ST_W.get(st, 290)
            c.rrect(ST_X[st] - w / 2, 420, w, 516, ST_COLOR[st], r=18)
            c.text(ST_X[st], 906, ST_NAME[st], 30, INK, weight="bold")
        flat = [x for per in fr["agents"] for x in per] + [None] * self.na
        busy = 0 if ended else sum(1 for x in flat[: self.na] if x)
        c.rrect(262, 14, 640, 392, "#eef1ec", r=18)
        if self.na:
            c.text(280, 382, "待機所(上の段 = 管理役)" if self.nm else "エージェントの待機所", 21, "#6b6759", ha="left")
            c.text(884, 382, f"動いている {busy} / {self.na} 体", 23, TEAL, ha="right", weight="bold")
        c.rrect(20, 14, 230, 392, "#eef1ec", r=18)
        c.text(34, 382, "手があいている人", 21, "#6b6759", ha="left")
        # 札
        stage = fr["stage"]
        worked = self.worked[hi]
        for k in range(self.n_cards):
            x, y = self.cp[f, k]
            if k >= len(stage):
                continue
            s = stage[k]
            size = float(np.clip(26 + 6 * np.sqrt(tr["tasks"][k]["size"]), 32, 42))
            col = worked.get(k) if not ended else None
            card(c, x, y, size, "", "#d6efe9" if s == "done" else ("#eeeade" if s == "new" else "#fff6c9"), col or INK, 4.0 if col else 1.3,
                 "bug" if s in ("fix", "a_fix") else ("wait" if s == "wait" else None), alpha=0.55 if s == "new" else 1.0)
        # 顧客
        talking = any(j and j[0] == "req" for j in fr["humans"]) and not ended
        person(c, 92, 572, 0.9, CUSTOMER, "talk" if talking else ("think" if phase == "accept" else ("cheer" if ended else "idle")), sec * 1.5, tie=True)
        note = "打ち合わせ" if talking else ("受入試験中" if phase == "accept" else ("検収" if ended else ""))
        if note:
            tag(c, 92 + (20 if not talking else 0), 710, note, 20, CUSTOMER)
        # エージェント
        failing = {a for f0, f1, a in self.fails if f0 <= f < f1}
        for a in range(self.na):
            x, y = self.ap[f, a]
            job = None if ended else flat[a]
            home = self._home(a)
            moving = abs(x - home[0]) + abs(y - home[1]) > 4
            sc = 0.68 if self.na > 7 else 0.95
            if job or moving:
                sc = 0.72
            state = "fail" if a in failing else ("work" if job else "idle")
            mgr = self.is_manager(a)
            robot(c, x, y, sc, MANAGER if mgr else PEOPLE[(a // self.per) % len(PEOPLE)], state, sec * 2.5 + a * 0.37, tool=AGENT_TOOL[job[0]] if job else None)
            if mgr:
                c.text(x - 30 * sc, y + 104 * sc, "管理", 13 * sc / 0.68, "#ffffff", box=MANAGER, weight="bold")
        # 人
        for i in range(self.nh):
            x, y = self.hp[f, i]
            j = None if ended else fr["humans"][i]
            rest = y < 410
            pose = "idle" if not j else ("talk" if j[0] in ("req", "steer", "deliver") else ("think" if j[0] in ("check", "review", "selfreview", "spec") else "work"))
            person(c, x, y, 0.9, PEOPLE[i % len(PEOPLE)], pose, sec * 2 + i * 0.3, face="tired" if (j and j[0] == "rescue") else "smile")
            if j and not rest:
                tag(c, x, y + 138, HUMAN_LABEL[j[0]], 20, PEOPLE[i % len(PEOPLE)])
        # 出来事
        for f0, st, text, color, slot in self.pops:
            u = (f - f0) / (1.6 * self.fps)
            if 0 <= u < 1:
                c.text(ST_X[st], 740 + slot * 40 + 40 * u, text, 26, "#ffffff", weight="bold", alpha=min(1.0, 3 * (1 - u)), box=color)
        # 作っているソフトの画面と数字(欠陥は、まだ見つかっていないものも赤く見せる)
        latent = fr["latent"] if not ended else self.tr["frames"][-1]["latent"]
        c.rrect(914, 14, 574, 392, "#ffffff", "#cfcabb", 1.5, 18)
        product.draw(View(c, 922, 84, 0.582), product.parts_from_tasks(stage, latent))
        done = sum(1 for s in stage if s == "done")
        found = int(np.searchsorted(self.found_at, hi + 1, side="right"))
        left = int(tr["result"]["n_escaped"]) if ended else sum(latent)
        c.text(934, 62, f"作業 {done} / {len(stage)}", 22, INK, ha="left")
        bug(c, 1100, 62, 8)
        c.text(1118, 62, f"見つけた {found}", 22, INK, ha="left")
        c.text(1474, 62, ("納品後に残った " if ended else "残っている ") + f"{left}", 22, "#d1495b", ha="right", weight="bold")
        c.text(934, 32, "1 回の計算の例(平均ではない)。欠陥の見た目は説明のための絵", 15, "#6b6759", ha="left")
        return c.fig
