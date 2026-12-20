"""『人月の神話』の話を絵にする: 人を足したとき、エージェントを足したとき、期間はどう変わるか。

期間・工数・同時に動くエージェントの数は、run.py の出力(validate_brooks.csv、sweep_agents.csv)をそのまま読む。
「連絡の経路 n(n-1)/2」はブルックスの式を計算して添えたもので、モデルの中でこの式を使っているわけではない
(モデルの調整の手間は、7 人までの組の人数に比例し、階層が増えるごとに上乗せする形)。画面にもそう書く。
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from .canvas import INK, PEOPLE, Canvas, person, robot, smooth

TEAL, RED, GREY, GOLD = "#1f9e8f", "#d1495b", "#6b6759", "#b07d00"
CX, CY = 440, 500


def read(out: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    """人を足したときの表と、エージェントを足したときの表(新規開発、進め方ごと)。"""
    rows = lambda name: list(csv.DictReader(open(out / name, encoding="utf-8-sig")))
    people = [{"n": int(r["humans"]), "months": float(r["months"]), "pm": float(r["human_pm"])} for r in rows("validate_brooks.csv")]
    agents: dict[str, list[dict]] = {}
    for r in rows("sweep_agents.csv"):
        if r["existing"] == "False":
            agents.setdefault(r["style"], []).append({"n": int(r["agents"]), "months": float(r["months"]), "busy": float(r["effective_agents"])})
    return people, agents


class Brooks:
    def __init__(self, out: Path, fps: int = 30, seconds_each: float = 2.4):
        self.people, self.agents = read(out)
        self.fps, self.each = fps, int(seconds_each * fps)
        self.na, self.nb = len(self.people), len(self.agents["naive"])
        self.n_frames = self.each * (self.na + self.nb) + fps * 2
        self.top = max(p["months"] for p in self.people) * 1.08

    def _ring(self, n: int, r0: float = 290.0) -> list[tuple[float, float]]:
        if n == 1:
            return [(CX, CY - 60)]
        return [(CX + r0 * math.sin(2 * math.pi * k / n), CY - 60 + r0 * 0.9 * math.cos(2 * math.pi * k / n)) for k in range(n)]

    def _chart(self, c: Canvas, part: str, k: int) -> None:
        x0, x1, y0, y1 = 1000, 1460, 150, 480
        c.rect(x0, y0, x1 - x0, y1 - y0, "#ffffff", "#cfcabb", 1.5)
        for m in (10, 20, 30, 40):
            y = y0 + (y1 - y0) * m / self.top
            c.line([x0, x1], [y, y], "#e3dfd2", 1)
            c.text(x0 - 10, y, f"{m}", 20, GREY, ha="right")
        c.text(x0 - 4, y1 + 22, "期間(か月)", 20, GREY, ha="left")
        series = [("人だけ" if part == "people" else "全部任せて全部確認", self.people if part == "people" else self.agents["naive"], INK, 22)]
        if part == "agents":
            series.append(("管理役を置く", self.agents["manager"], GOLD, 22))
            series.append(("検証の仕組みを先に作る", self.agents["oracle"], TEAL, -24))
        n = len(series[0][1])
        xs = [x0 + (x1 - x0) * (i + 0.5) / n for i in range(n)]
        for i, row in enumerate(series[0][1]):
            c.text(xs[i], y0 - 24, str(row["n"]), 20, INK if i == k else GREY, weight="bold" if i == k else "normal")
        c.text((x0 + x1) / 2, y0 - 62, "人数" if part == "people" else "エージェントの数(人は 1 人)", 20, GREY)
        for name, rows_, col, dy in series:
            ys = [y0 + (y1 - y0) * r["months"] / self.top for r in rows_]
            c.line(xs[: k + 1], ys[: k + 1], col, 3)
            for i in range(k + 1):
                c.circle(xs[i], ys[i], 9 if i == k else 6, col)
            if col == GOLD and k < 2:                            # 管理役は 2 体から置ける。それまでは線が重なるので、名前を出さない
                continue
            c.text(xs[k] + 14, ys[k] + dy, name, 19, col, ha="left" if k < n - 3 else "right", weight="bold")

    def frame(self, c: Canvas, f: int):
        f = min(f, self.n_frames - 1)
        step = min(f // self.each, self.na + self.nb - 1)
        u = min(1.0, (f - step * self.each) / self.each)
        part, k = ("people", step) if step < self.na else ("agents", step - self.na)
        return self.frame_at(c, part, k, u, f / self.fps)

    def frame_at(self, c: Canvas, part: str, k: int, u: float, sec: float, title: str | None = None):
        """part(people / agents)の k 番目の段の絵。右下は解説役のために空けてある。"""
        grow = smooth(u * 3)
        c.begin()
        c.text(40, 1036, title or ("人を足すと、速くなるか" if part == "people" else "エージェントを足すと、速くなるか"), 44, INK, ha="left", weight="bold")
        c.text(1880, 984, "30 人月の EC サイト(新規)・開発の工程だけ・10 回の平均", 20, GREY, ha="right")
        if part == "people":
            row = self.people[k]
            n = row["n"]
            pts = self._ring(n)
            s = min(1.0, 2.6 / math.sqrt(n) + 0.12)
            for a in range(n):                                   # 連絡の経路(全員どうし)
                for b in range(a + 1, n):
                    c.line([pts[a][0], pts[b][0]], [pts[a][1] + 60 * s, pts[b][1] + 60 * s], RED, max(0.35, 2.2 * s), 0.5 * grow if n > 12 else 0.7 * grow)
            for a, (x, y) in enumerate(pts):
                person(c, x, y, s, PEOPLE[a % len(PEOPLE)], "talk" if n > 1 else "work", sec * 1.5 + a * 0.21)
            paths = n * (n - 1) // 2
            c.text(960, 900, f"{n} 人", 72, INK, ha="left", weight="bold")
            c.text(1230, 912, f"連絡の経路  {paths} 本", 40, RED, ha="left", weight="bold")
            c.text(1230, 862, "n(n-1)/2(ブルックスの式)", 22, GREY, ha="left")
            c.text(960, 770, f"期間  {row['months']:.1f} か月", 50, INK, ha="left", weight="bold")
            c.text(960, 700, f"かかった工数  {row['pm']:.0f} 人月", 40, INK, ha="left")
            one = self.people[0]
            c.text(960, 640, f"1 人のときの {one['months'] / row['months']:.1f} 倍の速さ・{row['pm'] / one['pm']:.1f} 倍の工数", 28, GREY, ha="left")
            c.text(40, 24, "モデルの調整の手間は、7 人までの組の人数に比例し、階層が 1 段増えるごとに上乗せする形(経路の数そのものは使っていない)", 21, GREY, ha="left")
        else:
            row, best, mgr = self.agents["naive"][k], self.agents["oracle"][k], self.agents["manager"][k]
            n = row["n"]
            rings = [min(n, 16), min(max(n - 16, 0), 22), max(n - 38, 0)]
            s = 1.0 if n <= 8 else (0.8 if n <= 16 else 0.5)
            i = 0
            pts = []
            for ring, r0 in zip(rings, (290 if n <= 16 else 205, 300, 385)):
                pts += [(CX + r0 * math.sin(2 * math.pi * (j + 0.5 * (r0 > 300)) / ring), CY - 60 + r0 * 0.9 * math.cos(2 * math.pi * j / ring)) for j in range(ring)]
            for x, y in pts:                                     # 連絡の経路(すべて 1 人に集まる)
                c.line([CX, x], [CY, y + 40 * s], RED, 2.0 if n <= 16 else 1.0, 0.7 * grow)
            busy = row["busy"]
            for a, (x, y) in enumerate(pts):
                working = a < int(busy) or (a == int(busy) and (sec * 0.9 + 0.01) % 1.0 < busy - int(busy))
                robot(c, x, y, 0.85 * s, PEOPLE[0], "work" if working else "idle", sec * 2.5 + a * 0.3)
            person(c, CX, CY - 80, 1.25, PEOPLE[0], "work" if n else "work", sec * 2, face="tired" if n >= 2 else "smile")
            c.text(960, 900, f"1 人 + {n} 体", 66, INK, ha="left", weight="bold")
            c.text(960, 822, f"人が直接指示すると  連絡の経路 {n} 本(すべて 1 人に集まる)", 30, RED, ha="left", weight="bold")
            c.text(960, 740, f"期間  {row['months']:.1f} か月", 50, INK, ha="left", weight="bold")
            c.text(960, 672, f"同時に動いているエージェント  平均 {row['busy']:.2f} 体", 30, INK, ha="left")
            if n >= 2:
                c.text(960, 562, f"5 体に 1 体を管理役にすると  {mgr['months']:.1f} か月(平均 {mgr['busy']:.2f} 体)", 28, GOLD, ha="left", weight="bold")
            if n:
                c.text(960, 612, f"検証の仕組みを先に作ると  {best['months']:.1f} か月(平均 {best['busy']:.2f} 体)", 28, TEAL, ha="left", weight="bold")
            c.text(40, 24, "目を閉じているエージェントは、人の指示・確認を待っている。動いている数は、計算で出た平均をそのまま表示", 21, GREY, ha="left")
        self._chart(c, part, k)
        return c.fig
