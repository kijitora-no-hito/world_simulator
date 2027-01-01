"""テーマ006 の前編の動画を作る(ルートの作成と提案まで。後編は、実際に走った検証)。

    python make_video.py --script         # 台本(script.md)だけ書き出す
    python make_video.py --assets         # 地図の画像などの素材を作る(outputs/video/。約 2 分。場面を並列に書き出す前に 1 回)
    python make_video.py --prepare        # 台本と解説役の連番
    python make_video.py --scenes 0 1 2   # 場面ごとに書き出す(並列可)
    python make_video.py --assemble       # つないで音声を付ける

run.py の出力(network・arakawa・course の段)が要る。台本と画面の数値・地図・ルートは、すべてその出力から作る。
道は線分が多いので、地図は先に画像に焼いておき(src/nosignalviz/assets.py)、その上にルートや文字を重ねる。
信号で止まる自転車の絵と、荒川を走る自転車の絵は、説明のための模式図(計算の結果ではない)。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video.overlay import INK, PAPER, OverlayShow  # noqa: E402
from common.video.show import Line, Production, Scene, add_cli_arguments, run  # noqa: E402

OUT = HERE / "outputs"
TITLE = "信号なしでどこまで走れる? 東京 23 区の道を全部調べて、サイクリングルートを作った"
CONFERENCE = "第1回 信号のない道学会　一般講演 Z-08"
GREY = "#6b7780"
CONF_GREEN, RED, BLUE, ORANGE, GREEN, PURPLE, BROWN = "#2d5a3d", "#c0392b", "#0b7fd6", "#e0531f", "#2a9d3c", "#7a4fb5", "#b3661a"
CREDIT = "道路データ © OpenStreetMap contributors"
MARK = {"信号": RED, "踏切": PURPLE, "幹線(信号なし)": BROWN}
CENTER = (495, 135, 930, 865)          # 地図を画面の中央に置くときの枠


def read_csv(name: str) -> list[dict]:
    """outputs の CSV を読む。数に見える値は数に直す。"""
    def num(v: str):
        try:
            return float(v)
        except ValueError:
            return v
    with open(OUT / name, encoding="utf-8") as f:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


class Data:
    """台本と絵に使う、計算の出力。"""

    def __init__(self):
        read = lambda n: yaml.safe_load((HERE / "config" / n).read_text(encoding="utf-8"))      # noqa: E731
        self.cfg, self.video = read("default.yaml"), read("video.yaml")
        if (HERE / "config" / "video.local.yaml").is_file():
            for k, v in (read("video.local.yaml") or {}).items():
                self.video[k] = {**self.video.get(k, {}), **v} if isinstance(v, dict) else v
        self.net = json.loads((OUT / "network_info.json").read_text(encoding="utf-8"))
        self.osm_date = json.loads((OUT / "extract_info.json").read_text(encoding="utf-8"))["osm_timestamp"][:10]
        r = self.cfg["signal"]["buffer_m"]
        self.sweep = {row["variant"]: row for row in read_csv("buffer_sweep.csv") if row["buffer_m"] == r}
        self.wards = read_csv("arakawa.csv")
        self.ward = {row["ward"]: row for row in self.wards}
        self.course = {int(row["river_km"]): row for row in read_csv("course.csv")}
        self.sweep_all = read_csv("buffer_sweep.csv")


def build_assets(method_only: bool = False) -> None:
    """地図の画像などの素材を作る(outputs/video/)。"""
    from nosignalviz import assets
    read = lambda n: yaml.safe_load((HERE / "config" / n).read_text(encoding="utf-8"))      # noqa: E731
    ex = read("video.yaml")["method_example"]
    assets.build(HERE, read("default.yaml"), (ex["lon"], ex["lat"]), tuple(ex["half_m"]), method_only=method_only)


def clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def ease(v: float) -> float:
    v = clip01(v)
    return v * v * (3 - 2 * v)


class Show(OverlayShow):
    """場面の絵。地図は焼いておいた画像、ルート・印・文字は毎フレーム重ねる。"""

    def __init__(self, size: tuple[int, int] = (1920, 1080)):
        self.d = Data()
        super().__init__(self.d.video, size=size)
        self.big_band = {"opening": (960, 300)}
        if not (OUT / "video" / "assets.pkl").is_file():
            build_assets()
        with open(OUT / "video" / "assets.pkl", "rb") as f:
            self.a = pickle.load(f)
        self.images: dict[str, np.ndarray] = {}
        self.px: dict = {}
        self.heat = ["#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c[:3]) for c in self._heat()]

    def _heat(self):
        from nosignalviz.assets import heat_colors
        return heat_colors()

    # ------------------------------------------------------------ 部品

    def image(self, name: str) -> np.ndarray:
        if name not in self.images:
            self.images[name] = (plt.imread(OUT / "video" / f"{name}.png")[..., :3] * 255).astype(np.uint8)
        return self.images[name]

    def map(self, view: str, layer: str, top: str | None = None, a: float = 1.0, wipe: float | None = None, rect=None) -> None:
        """地図の画像を出す。top を与えると、layer の上に濃さ a で重ねる(wipe は、中心から円で広げる割合)。"""
        rect = rect or self.a["rect"][view]

        def build():
            le, b, w, h = rect
            W, H = self.size
            ax = self.fig.add_axes([le / W, b / H, w / W, h / H])
            ax.axis("off")
            return {"axes": [ax], "im": ax.imshow(self.image(layer), aspect="auto"), "key": None}
        st = self.stage(f"map:{view}:{rect[0]}", build)
        a = round(clip01(a), 2)
        if top is None or (wipe is None and a <= 0) or (wipe is not None and wipe <= 0):
            key = (layer,)
        elif wipe is not None:
            key = (layer, top, "wipe", round(wipe, 3))
        else:
            key = (top,) if a >= 1 else (layer, top, a)
        if key != st["key"]:
            if len(key) == 1:
                data = self.image(key[0])
            elif wipe is not None:
                base = self.image(layer)
                h, w = base.shape[:2]
                yy, xx = np.ogrid[:h, :w]
                r = key[3] * math.hypot(w, h) / 2 * 1.02
                data = np.where(((xx - w / 2) ** 2 + (yy - h / 2) ** 2 < r * r)[..., None], self.image(top), base)
            else:
                data = (self.image(layer) * (1 - a) + self.image(top) * a).astype(np.uint8)
            st["im"].set_data(data)
            st["key"] = key
        self.text(rect[0] + 8, rect[1] + 12, CREDIT, 18, GREY, ha="left")

    def pt(self, view: str, xy, rect=None):
        """地図の座標 [m] を、画面の画素に直す。"""
        le, b, w, h = rect or self.a["rect"][view]
        x0, x1, y0, y1 = self.a["views"][view]
        xy = np.asarray(xy, float)
        return le + (xy[..., 0] - x0) / (x1 - x0) * w, b + (xy[..., 1] - y0) / (y1 - y0) * h

    def course_px(self, view: str, km: int, rect=None):
        key = ("course", view, km, rect)
        if key not in self.px:
            self.px[key] = self.pt(view, self.a["course"][km]["xy"], rect)
        return self.px[key]

    def route(self, view: str, km: int, head: float | None = None, rect=None, lw: float = 4.0, marks: tuple = ("信号", "踏切"), r: float = 8.0):
        """走るコースを、出発から head [km] のところまで描く。行きは青、荒川は青緑、帰りは橙。先頭の位置を返す。"""
        c = self.a["course"][km]
        X, Y = self.course_px(view, km, rect)
        n = len(X) if head is None else max(1, int(np.searchsorted(c["along"], head, side="right")))
        for i0, i1, col in ((0, c["go_end"], BLUE), (c["go_end"], c["back_start"], "#12a3a3"), (c["back_start"], len(X) - 1, ORANGE)):
            if n - 1 > i0:
                hi = min(n - 1, i1)
                self.line(X[i0:hi + 1], Y[i0:hi + 1], col, lw, z=15)
        for p in c["points"]:
            if p["kind"] in marks and (head is None or p["km"] <= head):
                x, y = self.pt(view, (p["x"], p["y"]), rect)
                self.circle(x, y, r, MARK[p["kind"]], ec="#ffffff", lw=1.2, z=17)
        return float(X[n - 1]), float(Y[n - 1])

    def passed(self, km: int, head: float, kind: str) -> int:
        return sum(1 for p in self.a["course"][km]["points"] if p["kind"] == kind and p["km"] <= head)

    def pin(self, x: float, y: float, label: str, color: str = INK, dx: float = 0, dy: float = 34, px: float = 24) -> None:
        self.circle(x, y, 11, "#ffffff", ec=color, lw=3.0, z=18)
        self.text(x + dx, y + dy, label, px, color, weight="bold", box="#ffffff")

    def bike(self, x: float, y: float, s: float, phase: float = 0.0, color: str = INK, z: float = 19) -> None:
        """自転車に乗った棒人間(自作の図形)。x, y は両輪の間の地面、s は車輪の半径 [画素]。"""
        pt = 0.72
        lw = max(1.0, s * 0.22 * pt)
        for cx in (x - 1.7 * s, x + 1.7 * s):
            self.circle(cx, y + s, s, "none", ec=color, lw=lw, z=z)
        A, C, S, H, F, B = (x - 1.7 * s, y + s), (x - 0.2 * s, y + s), (x - 0.7 * s, y + 2.5 * s), (x + 1.1 * s, y + 2.6 * s), (x + 1.7 * s, y + s), (x + 1.3 * s, y + 3.2 * s)
        for p, q in ((A, C), (C, S), (A, S), (S, H), (C, H), (H, F), (H, B)):
            self.line([p[0], q[0]], [p[1], q[1]], color, lw, z=z)
        hip, sh = (x - 0.7 * s, y + 2.9 * s), (x + 0.3 * s, y + 4.5 * s)
        body = max(1.4, s * 0.34 * pt)
        for k in (0, 1):
            ang = phase + k * math.pi
            ped = (C[0] + 0.55 * s * math.cos(ang), C[1] + 0.55 * s * math.sin(ang))
            knee = ((hip[0] + ped[0]) / 2 + 0.55 * s, (hip[1] + ped[1]) / 2 + 0.25 * s)
            self.line([hip[0], knee[0], ped[0]], [hip[1], knee[1], ped[1]], color, body, z=z + 0.1)
        self.line([hip[0], sh[0]], [hip[1], sh[1]], color, body, z=z + 0.1)
        self.line([sh[0], B[0]], [sh[1], B[1]], color, body * 0.85, z=z + 0.1)
        self.circle(sh[0] + 0.3 * s, sh[1] + 0.85 * s, 0.62 * s, "#ffffff", ec=color, lw=body * 0.8, z=z + 0.2)

    def light(self, x: float, y: float, state: str) -> None:
        """信号機(自作の図形)。state は "red" か "green"。"""
        self.line([x, x], [y, y + 190], "#6b7780", 6)
        self.rect(x - 78, y + 190, 156, 60, "#30383f", r=14)
        for k, (name, on, off) in enumerate((("green", "#2fc18c", "#3f5850"), ("yellow", "#f2c230", "#5c553a"), ("red", "#e5412d", "#5c3f3a"))):
            self.circle(x - 46 + k * 46, y + 220, 18, on if state == name else off, z=12)

    def card(self, x, y, w, h, rows, sizes=None, colors=None, bold=None):
        self.rect(x, y, w, h, "#ffffff", alpha=0.94, r=18)
        step = (h - 30) / max(len(rows), 1)
        for k, row in enumerate(rows):
            col = (colors or [INK] * len(rows))[k]
            heavy = (k == 0 or col not in (INK, GREY)) if bold is None else bold[k]
            self.text(x + 28, y + h - 15 - step * (k + 0.5), row, (sizes or [30] * len(rows))[k], col, ha="left", weight="bold" if heavy else "normal")

    def bars(self, x, y, w, rows, vmax, step=58, px=26):
        """横棒の並び。rows は (名前, 値, 色)。y はいちばん上の棒の中心。"""
        for k, (label, v, col) in enumerate(rows):
            yy = y - k * step
            self.text(x, yy, label, px, INK, ha="left")
            self.rect(x + 150, yy - 15, max(3.0, (w - 330) * v / vmax), 30, col, r=4)
            self.text(x + 150 + (w - 330) * v / vmax + 14, yy, f"{v:,.0f} km", px, INK, ha="left", weight="bold")

    def slide(self, title: str, page: str) -> None:
        """学会発表風のスライドの枠。"""
        self.hide_stages()
        self.rect(0, 0, 1920, 1080, "#161a1f", z=1)
        self.rect(64, 184, 1412, 812, "#000000", z=2)
        self.rect(70, 190, 1400, 800, "#f6f4ec", z=3)
        self.rect(70, 944, 1400, 46, CONF_GREEN, z=4)
        self.text(96, 967, CONFERENCE, 24, "#ffffff", ha="left")
        self.text(1444, 967, page, 22, "#ffffff", ha="right")
        if title:
            self.text(120, 892, title, 44, CONF_GREEN, ha="left", weight="bold")

    # ------------------------------------------------------------ 場面

    def opening(self, t, cues, T):
        self.map("all", "all_base", "all_strict_major", wipe=ease(t / max(cues[1] - 1.0, 1.0)), rect=CENTER)
        if t >= cues[1] - 0.2:
            c = self.a["course"][0]
            self.route("all", 0, c["along"][-1] * ease((t - cues[1]) / 5.0), rect=CENTER, lw=4.5, marks=())
            x, y = self.pt("all", c["xy"][0], CENTER)
            self.pin(x, y, "杉並区役所", BLUE, dx=-20, dy=-36)
            x, y = self.pt("all", c["xy"][c["go_end"]], CENTER)
            self.pin(x, y, "荒川", "#12a3a3")

    def street(self, tt: float) -> None:
        """信号で止まる自転車(模式図)。"""
        self.rect(60, 400, 1480, 100, "#b9c2bd", r=10)
        self.line([80, 1520], [450, 450], "#ffffff", 3, alpha=0.8)
        stops = [(2.5, 560.0), (7.5, 1180.0)]
        if tt < 2.5:
            x = 130 + (560 - 130) * ease(tt / 2.5)
        elif tt < 5.0:
            x = 560.0
        else:
            x = 560 + (1180 - 560) * ease((tt - 5.0) / 2.5)
        self.light(700, 500, "red" if tt < 4.7 else "green")
        self.light(1320, 500, "green" if tt < 6.3 else "red")
        for lx in (640, 1260):                                   # 停止線
            self.line([lx, lx], [405, 495], "#ffffff", 5)
        self.bike(x, 460, 30, phase=-x / 18.0)
        n = sum(1 for ts, _ in stops if tt >= ts)
        if (2.5 <= tt < 4.7) or tt >= 7.5:
            self.rect(x - 250, 610, 200, 66, "#ffffff", ec=INK, lw=1.5, r=22)
            self.text(x - 150, 643, "また赤…" if n == 2 else "赤…", 30, INK, weight="bold")
        self.text(800, 880, f"信号で止まった回数  {n}", 40, RED if n else GREY, weight="bold")
        self.text(800, 330, "(説明のための絵)", 22, GREY)

    def intro(self, t, cues, T):
        d = self.d
        if t < cues[1] - 0.2:
            self.hide_stages()
            self.head("お題: 信号で止まらずに走りたい")
            self.street(t - cues[0])
            return
        fade = clip01((t - cues[1] - 6.0) / 2.0)
        self.map("all", "all_base", "all_signals", a=fade)
        self.head("お題: 信号で止まらずに走りたい", f"OpenStreetMap({d.osm_date} 時点のデータ)")
        rows = ["東京 23 区(オープンストリートマップ)", f"自転車で走れる道   {d.net['road_km']:,} km"]
        cols = [GREY, INK]
        if fade > 0:
            rows.append(f"信号の点(赤い点)   {d.net['signal_nodes']:,} 個")
            cols.append(RED)
        self.card(990, 990 - 100 * len(rows) - 30, 880, 100 * len(rows), rows, [26, 40, 40][:len(rows)], cols)
        if t >= cues[2] - 0.2:
            self.card(990, 450, 880, 190, ["×  信号を無視して走る", "○  もともと信号のない道を選ぶ"], [38, 38], [RED, GREEN], bold=[True, True])

    # ---- 計算の方法

    def method_geo(self):
        """「計算の方法」の図の、画面の上の座標(実際の道路網の切り出し)。"""
        if "method" not in self.px:
            from shapely.geometry import LineString, box
            m = self.a["method"]
            (cx, cy), (hx, hy) = m["center"], m["half"]
            le, b, w = 110, 300, 700
            sc = w / (2 * hx)
            to = lambda p: (le + (p[0] - cx + hx) * sc, b + (p[1] - cy + hy) * sc)      # noqa: E731
            frame = box(cx - hx, cy - hy, cx + hx, cy + hy)
            edges = []
            for e in m["edges"]:
                g = LineString([e["a"], e["b"]]).intersection(frame)
                if g.is_empty or g.geom_type != "LineString":
                    continue
                pa, pb = to(g.coords[0]), to(g.coords[-1])
                dx, dy = e["b"][0] - e["a"][0], e["b"][1] - e["a"][1]
                n = math.hypot(dx, dy) or 1.0
                edges.append({**e, "pa": pa, "pb": pb, "dir": (dx / n, dy / n), "len": math.hypot(pb[0] - pa[0], pb[1] - pa[1])})
            nodes = [{**nd, "pp": to(nd["p"])} for nd in m["nodes"] if abs(nd["p"][0] - cx) < hx and abs(nd["p"][1] - cy) < hy]
            ids = sorted({e["area"] for e in edges if e["area"] >= 0}, key=lambda k: -sum(e["len"] for e in edges if e["area"] == k))
            self.px["method"] = {"edges": edges, "nodes": nodes, "sc": sc, "box": (le, b, w, 2 * hy * sc), "ids": ids}
        return self.px["method"]

    def method_diagram(self, step: int) -> None:
        """step 1: 道路網、2: 信号から 20 m を取り除く、3: 残った道のつながる範囲。"""
        g = self.method_geo()
        le, b, w, h = g["box"]
        pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#bcbd22", "#e377c2"]
        wide = {"trunk": 9, "primary": 9, "secondary": 7.5, "tertiary": 6}
        self.rect(le, b, w, h, "#e9ecea", ec="#c9c3b0", lw=1.2, z=5)
        for e in g["edges"]:
            lw = wide.get(e["highway"].replace("_link", ""), 3.6) * 0.72
            if step >= 2 and not e["free"]:
                col = "#e58f84"
            elif step >= 3:
                col = pal[g["ids"].index(e["area"]) % len(pal)] if e["area"] >= 0 else "#9aa3aa"
            else:
                col = "#7d8a86"
            self.line([e["pa"][0], e["pb"][0]], [e["pa"][1], e["pb"][1]], col, lw, z=6)
            if e["fwd"] != e["bwd"] and e["len"] > 26:                    # 一方通行の矢印
                s = 1.0 if e["fwd"] else -1.0
                ux, uy = e["dir"][0] * s, e["dir"][1] * s
                mx, my = (e["pa"][0] + e["pb"][0]) / 2, (e["pa"][1] + e["pb"][1]) / 2
                for sg in (-1, 1):
                    self.line([mx + ux * 6, mx - ux * 5 - uy * 6 * sg], [my + uy * 6, my - uy * 5 + ux * 6 * sg], INK, 1.6, z=7)
        for nd in g["nodes"]:
            x, y = nd["pp"]
            if step >= 2 and nd["signal"]:
                self.circle(x, y, self.a["buffer_m"] * g["sc"], RED, alpha=0.16, z=7)
                self.circle(x, y, self.a["buffer_m"] * g["sc"], "none", ec=RED, lw=1.4, z=7.1)
            if nd["signal"]:
                self.circle(x, y, 7.5, RED, ec="#ffffff", lw=1.0, z=8)
            elif step >= 2 and nd["zone"]:
                self.circle(x, y, 4.5, "#e58f84", z=7.5)
            elif nd["junction"]:
                self.circle(x, y, 3.2, "#4b5960", z=7.5)
        hx, hy = self.a["method"]["half"]
        self.text(le, b - 24, f"実際の道路網の一部(約 {2 * hx:.0f} m × {2 * hy:.0f} m)。赤い点は信号、矢印は一方通行", 21, GREY, ha="left")

    def method(self, t, cues, T):
        d = self.d
        r = self.a["buffer_m"]
        if t < cues[0] + 3.0:                                    # 表題
            self.slide("", "")
            self.text(770, 760, "OpenStreetMap の道路網を用いた", 46, CONF_GREEN, weight="bold")
            self.text(770, 690, "信号を通らない自転車ルートの抽出", 46, CONF_GREEN, weight="bold")
            self.text(770, 610, "— 東京 23 区の場合 —", 32, INK)
            self.text(770, 500, "○ きじとら", 32, INK)
            self.text(770, 330, "キーワード: OpenStreetMap、道路網、強連結成分、最短経路、自転車", 24, GREY)
            return
        if t < cues[1]:
            tt = t - cues[0] - 3.0
            span = max(cues[1] - cues[0] - 3.0, 3.0)
            step = 1 if tt < span * 0.3 else (2 if tt < span * 0.62 else 3)
            self.slide("方法: 道を、点と線の網として扱う", "1 / 3")
            self.method_diagram(step)
            items = [("① 道を、点と線の網にする", f"点 {d.net['nodes'] / 1e4:.0f} 万、線 {d.net['edges'] / 1e4:.0f} 万(23 区)"),
                     (f"② 信号の点と、{r:.0f} m 以内の点を取り除く", "停止線に描かれた信号も拾うため"),
                     ("③ 残った道で、つながる範囲を求める", "行って戻れる点の集まり(強連結成分)")]
            for k, (a, b) in enumerate(items):
                y = 730 - k * 130
                on = step >= k + 1
                self.text(840, y, a, 26, CONF_GREEN if on else "#b5b8b0", ha="left", weight="bold")
                self.text(876, y - 42, b, 22, INK if on else "#b5b8b0", ha="left")
            self.text(840, 350, "一方通行は守る", 24, INK, ha="left", weight="bold")
            self.text(876, 310, "「自転車を除く」の道は、逆向きにも走れる", 22, INK, ha="left")
            if step >= 3:
                self.text(110, 246, "③ の色: 同じ色の道どうしは、信号を通らずに行き来できる", 21, GREY, ha="left")
        elif t < cues[2]:
            self.slide("方法: 走る道・走らない道", "2 / 3")
            rows = [("○", "車道(住宅地の道から国道まで)", "", GREEN), ("○", "自転車道", "", GREEN), ("△", "歩道・歩行者の道", "「自転車可」と描かれた所だけ", BROWN),
                    ("×", "自動車専用の道", "", RED), ("×", "私有地の中の道、駐車場の通路", "", RED), ("×", "自転車通行止めの道", "", RED)]
            for k, (mk, a, b, col) in enumerate(rows):
                y = 800 - k * 62
                self.line([120, 1420], [y - 31, y - 31], "#c9c3b0", 1.0)
                self.text(150, y, mk, 32, col, weight="bold")
                self.text(200, y, a, 28, INK, ha="left")
                self.text(800, y, b, 24, GREY, ha="left")
            self.text(130, 392, "決め方は 2 通り", 26, CONF_GREEN, ha="left", weight="bold")
            self.text(130, 340, "A  信号だけを避ける", 27, INK, ha="left")
            self.text(130, 288, "B  国道・主な都道を、信号のない所では横切らない・走らない", 27, INK, ha="left")
            self.text(130, 236, "ルート: 信号 1 か所を 1,000 km ぶんの遠回りと数えた最短経路(信号の数が最少)", 22, GREY, ha="left")
        else:
            self.slide("前提と限界", "3 / 3")
            rows = ["地図に描かれていない信号は、避けられない", "一時停止・中央分離帯・右左折の禁止は、ほぼ入っていない", "私道かどうかは、描かれた所しか分からない",
                    "→ 言えるのは「地図の上で、信号の点を通らない」まで"]
            for k, row in enumerate(rows):
                self.text(130, 800 - k * 64, ("・" if k < 3 else "") + row, 27, RED if k == 3 else INK, ha="left", weight="bold" if k == 3 else "normal")
            self.text(130, 520, "感度: 信号から何 m までを「信号あり」とするか → いちばん広い範囲の道の長さ", 24, CONF_GREEN, ha="left", weight="bold")
            bufs = sorted({row["buffer_m"] for row in d.sweep_all})
            self.text(130, 462, "信号からの距離", 24, GREY, ha="left")
            self.text(130, 404, "A 信号だけ避ける", 26, INK, ha="left")
            self.text(130, 346, "B 大通りも信号で渡る", 26, INK, ha="left")
            for k, bm in enumerate(bufs):
                x = 620 + k * 210
                mine = bm == r
                self.text(x, 462, f"{bm:.0f} m", 24, CONF_GREEN if mine else GREY, weight="bold" if mine else "normal")
                for j, var in enumerate(("loose", "strict")):
                    v = next(row for row in d.sweep_all if row["buffer_m"] == bm and row["variant"] == var)["largest_km"]
                    self.text(x, 404 - j * 58, f"{v:,.0f} km", 28, CONF_GREEN if mine else INK, weight="bold" if mine else "normal")
            self.text(130, 270, f"(この動画は {r:.0f} m。距離の取り方で、A の広さは大きく変わる)", 22, GREY, ha="left")

    # ---- 範囲

    def area_labels(self, key: str, n: int) -> None:
        for k, ar in enumerate(self.a["areas"][key][:n]):
            x, y = self.pt("all", (ar["x"], ar["y"]))
            self.circle(x, y, 19, "#ffffff", ec=INK, lw=1.4, z=17)
            self.text(x, y, str(k + 1), 24, INK, weight="bold")

    def area_bars(self, key: str, x: float, y: float, vmax: float, n: int = 6, step: float = 58) -> None:
        pal = plt.cm.tab20(np.arange(20) / 19.0)
        rows = [(f"範囲 {k + 1}", ar["km"], "#%02x%02x%02x" % tuple(int(v * 255) for v in pal[k][:3])) for k, ar in enumerate(self.a["areas"][key][:n])]
        self.bars(x, y, 860, rows, vmax, step=step)

    def areas_loose(self, t, cues, T):
        ar = self.a["areas"]["loose"]
        second = t >= cues[1] - 0.2
        if not second:
            self.map("all", "all_loose", "all_loose_first", a=(t - cues[0] - 4.0) / 1.5)
        else:
            self.map("all", "all_loose_first", "all_loose_major", a=(t - cues[1]) / 1.5)
        self.head("信号だけ避けると", "同じ色の道どうしは、信号を通らずに行き来できる")
        self.area_labels("loose", 6)
        self.rect(990, 520, 890, 470, "#ffffff", alpha=0.94, r=18)
        self.text(1018, 950, "信号なしで行き来できる範囲(道の長さ、広い順)", 25, GREY, ha="left")
        self.area_bars("loose", 1018, 885, ar[0]["km"])
        if second:
            self.line([1018, 1090], [480, 480], "#26323a", 5)
            self.text(1105, 480, "黒い線: 国道・主な都道", 26, INK, ha="left")
            self.text(1018, 436, "信号のない所で、大通りを横切っている", 28, RED, ha="left", weight="bold")

    def areas_strict(self, t, cues, T):
        lo, st = self.a["areas"]["loose"], self.a["areas"]["strict"]
        k = ease((t - cues[0] - 1.0) / 3.0)
        self.map("all", "all_loose_major", "all_strict_major", a=k)
        self.head("大通りの横断も避けると", "国道・主な都道は、信号のある交差点でだけ渡る")
        if k >= 1:
            self.area_labels("strict", 6)
        self.rect(990, 520, 890, 470, "#ffffff", alpha=0.94, r=18)
        self.text(1018, 950, "いちばん広い範囲(道の長さ)", 25, GREY, ha="left")
        self.bars(1018, 890, 860, [("信号だけ", lo[0]["km"], "#1f77b4")] + ([("大通りも", st[0]["km"], RED)] if k > 0.5 else []), lo[0]["km"], step=62, px=27)
        if k >= 1:
            self.text(1018, 760, "大通りも避けたときの範囲(広い順)", 24, GREY, ha="left")
            self.area_bars("strict", 1018, 708, lo[0]["km"], n=4, step=50)
        if t >= cues[1] - 0.2:
            self.rect(990, 440, 890, 66, "#ffffff", ec=RED, lw=2.5, r=16)
            self.text(1435, 473, "23 区は、大通りで細かく区切られている", 30, RED, weight="bold")

    # ---- 荒川

    def river_path(self):
        """荒川の自転車道を下流へ走る道のり(片道 20 km のコースの、荒川の行きの区間)。"""
        if "river" not in self.px:
            c = self.a["course"][max(self.a["course"])]
            ge, bs = c["go_end"], c["back_start"]
            turn = ge + int(np.argmax(np.hypot(*(c["xy"][ge:bs] - c["xy"][ge]).T)))
            self.px["river"] = (c["xy"][ge:turn + 1], c["along"][ge:turn + 1] - c["along"][ge])
        return self.px["river"]

    def arakawa(self, t, cues, T):
        rv = self.a["river"]
        self.map("all", "all_river")
        self.head("荒川の自転車道", "青: 荒川沿いの、信号なしでつながる道")
        xy, along = self.river_path()
        X, Y = self.pt("all", xy)
        tri = abs(((t / 9.0) % 2.0) - 1.0)                       # 行って戻る
        i = int(np.searchsorted(along, along[-1] * (1 - tri)))
        i = min(i, len(X) - 1)
        self.circle(X[i], Y[i], 26, "#ffffff", ec="#1d6fb8", lw=2.5, alpha=0.95, z=18)
        self.bike(X[i], Y[i] - 15, 6.5, phase=-t * 9, z=19)
        self.text(X[0] - 30, Y[0] + 40, "荒川", 30, "#1d6fb8", weight="bold", box="#ffffff")
        self.card(990, 760, 880, 210, ["荒川の自転車道", f"信号なしでつながる自転車道  のべ {rv['cycleway_km']:.0f} km(23 区の中)"], [40, 27], [BLUE, INK])
        if t >= cues[1] - 0.2:
            self.card(990, 610, 880, 120, ["でも、有名すぎて地味…"], [38], [GREY], bold=[True])
        if t >= cues[2] - 0.2:
            for w_ in self.a["wards"]:
                x, y = self.pt("all", w_["xy"][0])
                self.circle(x, y, 8, "#ffffff", ec=INK, lw=2.0, z=17)
            self.card(990, 450, 880, 130, ["各区の区役所(白い丸)から荒川へ、", "信号がいちばん少ないルートを探す"], [30, 30], [INK, INK], bold=[True, True])

    def wards(self, t, cues, T):
        ws = self.a["wards"]
        top = self.a["top"]
        self.map("all", "all_heat")
        self.head("荒川まで、信号いくつ?", "道の色: 荒川の自転車道に着くまでに渡る信号の数(最少)")
        self.rect(990, 880, 890, 110, "#ffffff", alpha=0.94, r=18)
        self.text(1018, 958, "荒川に着くまでの信号の数", 24, GREY, ha="left")
        for k in range(top + 1):
            self.rect(1018 + k * 44, 898, 42, 34, self.heat[k])
            self.text(1039 + k * 44, 915, f"{k}" + ("+" if k == top else ""), 20, "#ffffff" if k >= 6 or k == 0 else INK, weight="bold")
        self.line([1620, 1690], [915, 915], "#1d6fb8", 5)
        self.text(1702, 915, "荒川の自転車道", 22, INK, ha="left")
        if t < cues[1] - 0.2:
            return
        grow = ease((t - cues[1]) / 5.0)
        order = sorted(ws, key=lambda w_: (w_["signals"], w_["km"]))
        for w_ in ws:
            key = ("ward", w_["ward"])
            if key not in self.px:
                self.px[key] = self.pt("all", w_["xy"])
            X, Y = self.px[key]
            n = max(2, int(len(X) * grow))
            self.line(X[:n], Y[:n], "#1c2530", 2.2, z=15)
            self.circle(X[0], Y[0], 15, self.heat[min(w_["signals"], top)], ec="#1c2530", lw=1.6, z=17)
            self.text(X[0], Y[0], str(w_["signals"]), 19, "#ffffff" if w_["signals"] >= 6 else INK, weight="bold")
        self.rect(990, 500, 890, 365, "#ffffff", alpha=0.94, r=18)
        self.text(1018, 835, "区役所 → 荒川の自転車道(信号の少ない順)", 24, GREY, ha="left")
        for k, w_ in enumerate(order):
            x, y = 1018 + (k // 8) * 292, 790 - (k % 8) * 37
            self.circle(x + 10, y, 10, self.heat[min(w_["signals"], top)])
            self.text(x + 30, y, w_["ward"], 24, INK, ha="left")
            self.text(x + 215, y, f"{w_['signals']}", 26, INK, ha="right", weight="bold")
        focus = order[:2] if t < cues[2] - 0.2 else [order[-1]]
        for w_ in focus:
            X, Y = self.px[("ward", w_["ward"])]
            col = GREEN if t < cues[2] - 0.2 else RED
            self.circle(X[0], Y[0], 30, "none", ec=col, lw=4.0, z=18)
            self.text(X[0], Y[0] - 50, f"{w_['ward']}  信号 {w_['signals']}", 25, col, weight="bold", box="#ffffff")

    # ---- 走るコース

    def course_legend(self, x: float, y: float, brown: bool = False) -> None:
        items = [("line", BLUE, "行き"), ("line", ORANGE, "帰り"), ("dot", RED, "信号"), ("dot", PURPLE, "踏切")] + ([("dot", BROWN, "信号のない交差点で、少し広い道を渡る")] if brown else [])
        for kind, col, label in items:
            if kind == "line":
                self.line([x, x + 44], [y, y], col, 5)
                x += 56
            else:
                self.circle(x + 10, y, 9, col, ec="#ffffff", lw=1.2)
                x += 28
            self.text(x, y, label, 24, INK, ha="left")
            x += 24 * len(label) + 34

    def course(self, t, cues, T):
        d = self.d
        c, row = self.a["course"][0], d.course[0]
        go_km, total = float(c["along"][c["go_end"]]), float(c["along"][-1])
        if t < cues[1]:
            head = go_km * ease((t - cues[0] - 0.5) / max(cues[1] - cues[0] - 2.5, 2.0))
        else:
            head = go_km + (total - go_km) * ease((t - cues[1]) / max(cues[2] - cues[1] - 2.5, 2.0))
        self.map("course", "course_base")
        self.head("走るコース: 杉並区役所から荒川へ", "薄い赤の道: 信号のある点にかかる道")
        x, y = self.route("course", 0, head)
        sx, sy = self.pt("course", c["xy"][0])
        self.pin(sx, sy, "杉並区役所", BLUE, dx=70, dy=-34)
        ax_, ay_ = self.pt("course", c["xy"][c["go_end"]])
        self.pin(ax_, ay_, "荒川", "#12a3a3", dx=-50, dy=-34)
        if head < total - 0.01:
            self.circle(x, y, 13, "#ffffff", ec=INK, lw=3.0, z=19)
        done = head >= total - 0.01
        sig = row["signals"] if done else min(self.passed(0, head, "信号"), row["signals"])
        cross = row["level_crossings"] if done else min(self.passed(0, head, "踏切"), row["level_crossings"])
        self.rect(990, 560, 890, 430, "#ffffff", alpha=0.94, r=18)
        self.text(1018, 950, "杉並区役所 → 荒川の自転車道 → 杉並区役所", 25, GREY, ha="left")
        for k, (label, val, col) in enumerate([("走った距離", f"{head:.1f} km", INK), ("信号", f"{sig:.0f} か所", RED), ("踏切", f"{cross:.0f} か所", PURPLE)]):
            yy = 880 - k * 84
            self.text(1040, yy, label, 34, INK, ha="left")
            self.text(1700, yy, val, 48, col, ha="right", weight="bold")
        if t >= cues[2] - 0.2:
            self.text(1040, 628, "曲がり角", 34, INK, ha="left")
            self.text(1700, 628, f"{row['turns']:.0f} 回", 48, BROWN, ha="right", weight="bold")
        self.course_legend(1018, 515)

    def extend(self, t, cues, T):
        d = self.d
        kms = sorted(self.a["course"])
        c = self.a["course"][kms[-1]]
        if t < cues[1]:
            one_way = kms[1] * ease((t - cues[0] - 2.0) / 3.5)
        else:
            one_way = kms[1] + (kms[2] - kms[1]) * ease((t - cues[1] - 3.0) / 3.0)
        self.map("extend", "extend_base")
        self.head("荒川に着いたら、好きなだけ延ばせる", "荒川の自転車道は、信号なしでつながっている")
        self.route("extend", 0, lw=3.5, marks=("信号",), r=6)
        xy, along = self.river_path()
        X, Y = self.pt("extend", xy)
        n = max(1, int(np.searchsorted(along, one_way, side="right")))
        if n > 1:
            self.line(X[:n], Y[:n], "#12a3a3", 7, z=16)
        self.circle(X[n - 1], Y[n - 1], 26, "#ffffff", ec="#12a3a3", lw=2.5, alpha=0.95, z=18)
        self.bike(X[n - 1], Y[n - 1] - 15, 6.5, phase=-t * 9, z=19)
        sx, sy = self.pt("extend", c["xy"][0])
        self.pin(sx, sy, "杉並区役所", BLUE, dx=60, dy=-34)
        self.pin(float(X[0]), float(Y[0]), "荒川に出る", "#12a3a3", dx=-40, dy=38)
        self.rect(1270, 560, 620, 430, "#ffffff", alpha=0.94, r=18)
        self.text(1295, 950, "荒川を下流へ走って、折り返すと", 25, GREY, ha="left")
        for h_, x_ in (("荒川を片道", 1295), ("全部で", 1560), ("信号", 1760)):
            self.text(x_, 895, h_, 24, GREY, ha="left")
        for k, km in enumerate(kms):
            if one_way < km - 0.05:
                continue
            row = d.course[km]
            yy = 825 - k * 82
            self.text(1295, yy, f"{km} km" if km else "走らない", 32, INK, ha="left")
            self.text(1560, yy, f"{row['length_km']:.1f} km", 38, "#12a3a3" if km else INK, ha="left", weight="bold")
            self.text(1760, yy, f"{row['signals']:.0f}", 38, RED, ha="left", weight="bold")
        self.text(1295, 590, "距離は延びても、信号の数は同じ", 27, RED, ha="left", weight="bold")

    def limits(self, t, cues, T):
        row = self.d.course[0]
        self.map("course", "course_base")
        self.head("注意: これは、地図の上の答え", "茶色の点: 信号のない交差点で、少し広い道を渡る所　紫の点: 踏切")
        self.route("course", 0, lw=3.5, marks=("幹線(信号なし)", "踏切"), r=9)
        if cues[2] - 0.2 <= t < cues[3] - 0.2:                   # いちばん大事な注意は、画面いっぱいに出す
            self.rect(110, 330, 1400, 520, "#ffffff", ec=RED, lw=6, alpha=0.97, r=30, z=21)
            for k, (s, px, col) in enumerate([("このルートは、地図のデータから作ったもの", 38, INK), ("道路交通法に沿っているかは、不明", 62, RED), ("実際に走るときは、ご注意ください", 50, INK)]):
                tx = self.ov.text(810, 740 - k * 145, s, fontsize=px * 0.72, color=col, ha="center", va="center", weight="bold", zorder=22)
                self.tmp.append(tx)
            return
        cards = [(cues[0], ["地図に描かれていない信号があれば、通ってしまう", "一時停止は、数えていない"], INK),
                 (cues[1], [f"信号のない交差点で、少し広い道を渡る: 往復 {row['major_touches']:.0f} か所", "細い路地に、私道が混ざっているかもしれない"], INK),
                 (cues[2], ["このルートが道路交通法に沿っているかは、不明", "実際に走るときは、ご注意ください"], RED),
                 (cues[3], ["現地の標識と交通ルールが最優先", "走れない所は、降りて歩くか、回り道"], GREEN)]
        for k, (at, rows, col) in enumerate(cards):
            if t >= at - 0.2:
                self.card(990, 862 - k * 142, 890, 128, rows, [30, 30], [col, col], bold=[col != INK, col != INK])

    def summary(self, t, cues, T):
        d = self.d
        c0, c20 = d.course[0], d.course[max(d.course)]
        ws = self.a["wards"]
        lo, hi = min(w_["signals"] for w_ in ws), max(w_["signals"] for w_ in ws)
        self.map("course", "course_base")
        self.head("まとめ")
        c = self.a["course"][0]
        self.route("course", 0, lw=4.0)
        sx, sy = self.pt("course", c["xy"][0])
        self.pin(sx, sy, "杉並区役所", BLUE, dx=70, dy=-34)
        ax_, ay_ = self.pt("course", c["xy"][c["go_end"]])
        self.pin(ax_, ay_, "荒川", "#12a3a3", dx=-50, dy=-34)
        rows = [("信号ゼロで 23 区を走り回る", "無理", RED), ("区役所から荒川まで", f"信号 {lo}〜{hi} か所", INK),
                ("杉並区役所 ⇔ 荒川", f"{c0['length_km']:.1f} km、信号 {c0['signals']:.0f} か所", BLUE), ("荒川で延ばすと", f"{c20['length_km']:.0f} km でも信号 {c20['signals']:.0f} か所", "#12a3a3")]
        self.rect(990, 610, 890, 380, "#ffffff", alpha=0.94, r=18)
        for k, (a, b, col) in enumerate(rows):
            y = 950 - k * 88
            self.text(1018, y, a, 26, GREY, ha="left")
            self.text(1050, y - 40, b, 36, col, ha="left", weight="bold")
        if t >= cues[1] - 0.2:
            self.rect(990, 435, 890, 155, "#ffffff", ec=CONF_GREEN, lw=3, alpha=0.96, r=18)
            self.text(1435, 543, "後編: 実際に走って確かめる", 42, CONF_GREEN, weight="bold")
            self.text(1435, 479, "ルートのファイル(GPX)は概要欄から。走るときは交通ルールを守って", 23, INK)
        v = self.video
        self.text(960, 1040, f"{v['bgm']['credit']}　{v['narration']['credit']}　{CREDIT}", 20, GREY, ha="left")


def build_scenes(show: Show) -> list[Scene]:
    d = show.d
    n, sw, c = d.net, d.sweep, d.course
    loose, strict = sw["loose"], sw["strict"]
    r = d.cfg["signal"]["buffer_m"]
    best = min(d.wards, key=lambda w: (w["to_signals"], w["to_km"]))
    few = sorted(d.wards, key=lambda w: (w["to_signals"], w["to_km"]))[:2]
    worst = max(d.wards, key=lambda w: w["to_signals"])
    sug = d.ward["杉並区"]
    c0, c10, c20 = c[0], c[10], c[20]
    one_way_cross = int(c0["level_crossings"] / 2)
    scenes: list[Scene] = []

    def add(name, title, note, lines, **kw):
        scenes.append(Scene(name, title, note, lines, getattr(show, name), **kw))

    add("opening", "ダイジェスト", "23 区の道が、信号なしで行き来できる範囲ごとに色で塗られていくアニメーションに、大きな字を重ねる", [
        Line("信号なしで、どこまで走れる?", "自転車で、信号に1回も止まらずに、どこまで走れるのか。東京23区の道を、地図のデータで全部調べたのだ。", "think", "smile"),
        Line(f"信号ゼロは無理。でも {c0['length_km']:.0f} km で信号 {c0['signals']:.0f} か所",
             f"結論。信号ゼロで23区を走り回るのは無理だった。でも、杉並区役所から荒川まで行って戻る{c0['length_km']:.0f}キロを、信号{c0['signals']:.0f}か所で走れるルートができたのだ。", "idea", "smile", color="red"),
        Line("後編で、実際に走って確かめる", "このルートが本当に走れるのかは、後編で、実際に走って確かめるのだ。", "cheer", "star"),
    ], lead=0.4)

    add("intro", "お題", "信号で止まる自転車の絵 → 23 区の地図に、道と信号の点を重ねる", [
        Line("信号で止まらずに走りたい", "街なかのサイクリングは、信号で止まってばかり。そこで、信号のない道だけをつないだルートを、地図のデータから作ることにしたのだ。", "shrug", "trouble"),
        Line(f"23 区の道 {n['road_km']:,} km、信号の点 {n['signal_nodes']:,}",
             f"使うのは、オープンストリートマップ。誰でも使える地図のデータなのだ。23区で、自転車が走れる道は{n['road_km']:,}キロ。信号の点は、およそ{round(n['signal_nodes'], -2):,}個あるのだ。", "point", "smile"),
        Line("信号無視はしない。信号のない道を選ぶ", "念のため。信号を無視して走る話ではないのだ。交通ルールを守ったうえで、もともと信号のない道を選ぶ、という話なのだ。", "point", "jito"),
    ])

    add("method", "計算の方法(学会発表風)", "スライド 2 枚。道路網の図(点と線、信号の点から半径 20 m の円、一方通行の矢印)と、前提の表", [
        Line("", f"計算の方法なのだ。道を、点と線の網として扱う。信号の点と、そこから{r:.0f}メートル以内の点を取り除いて、残った道でつながっている範囲を求める。一方通行は守るのだ。", "point", "smile"),
        Line("", "走るのは、車道と自転車道。歩道は、自転車可と書かれた所だけ。自動車専用の道と、私有地の中の道は使わないのだ。", "point", "smile"),
        Line("", "前提。地図に描かれていない信号は、避けられない。一時停止や中央分離帯は、ほとんど地図に入っていない。だから、地図の上の答えなのだ。", "shrug", "trouble"),
    ])

    add("areas_loose", "信号だけ避けると", "23 区の地図。信号なしで行き来できる範囲を、広い順に色で塗る。いちばん広い範囲を強調", [
        Line(f"いちばん広い範囲は、道 {loose['largest_km']:,.0f} km ぶん",
             f"まず、信号だけを避けてみる。信号なしで行き来できる、いちばん広い範囲は、道{loose['largest_km']:,.0f}キロぶん。世田谷、杉並、練馬のあたりが、住宅地の細い道でつながるのだ。", "surprise", "joy"),
        Line("でも、大通りを信号なしで横切っている", "でも、よく見ると、国道のような大通りを、信号のない所で横切っているのだ。これは危ないし、現地では渡れないことも多いのだ。", "think", "jito"),
    ])

    add("areas_strict", "大通りの横断も避けると", "同じ地図で、範囲が大通りに沿って細かく割れていく。荒川沿いの細長い範囲を強調", [
        Line(f"大通りは信号で渡る、と決めると {strict['largest_km']:,.0f} km に",
             f"そこで、国道や主な都道は、信号のある交差点でだけ渡る、と決める。すると、いちばん広い範囲は{strict['largest_km']:,.0f}キロぶんに縮む。23区は、大通りで細かく区切られているのだ。", "surprise", "trouble"),
        Line("信号ゼロで 23 区を走り回るのは、無理", "つまり、信号ゼロのまま、23区を走り回ることはできない。どこかで、信号を渡る必要があるのだ。", "shrug", "pale", color="red"),
    ])

    add("arakawa", "荒川の自転車道", "荒川沿いの細長い範囲を拡大。川に沿って棒人間の自転車が走る", [
        Line("信号なしで長く走れるのは、荒川の自転車道", "信号なしで長く走れる場所は、ある。荒川の自転車道なのだ。河川敷を、信号なしで何十キロも走れるのだ。", "idea", "star"),
        Line("でも、有名すぎて地味", "でも、ここは、自転車に乗る人にはとっくに有名。荒川だけでは、わざわざ計算したかいがないのだ。", "shrug", "jito"),
        Line("各区から荒川へ、信号の少ない道でつなぐ", "そこで、23区のそれぞれの区役所から、荒川の自転車道まで、信号がいちばん少ないルートを探すことにしたのだ。", "point", "smile"),
    ])

    add("wards", "荒川まで、信号いくつ?", "23 区の道を、荒川までの信号の数で色分けした地図。区役所からのルートが順に伸び、区の名前と信号の数が出る", [
        Line("23 区の道を、荒川までの信号の数で色分け", "23区の道を、荒川に着くまでに渡る信号の数で、色分けしたのだ。緑は信号ゼロ、赤いほど信号が多いのだ。", "point", "smile"),
        Line(f"いちばん少ないのは {few[0]['ward']}と{few[1]['ward']}: 信号 {best['to_signals']:.0f} か所",
             f"区役所から荒川まで。いちばん少ないのは、{few[0]['ward']}と{few[1]['ward']}で、信号{best['to_signals']:.0f}か所。信号ゼロで着ける区役所は、1つもなかったのだ。", "think", "smile"),
        Line(f"いちばん多いのは {worst['ward']}: 信号 {worst['to_signals']:.0f} か所",
             f"いちばん多いのは、{worst['ward']}の{worst['to_signals']:.0f}か所。都心は、大通りと信号だらけなのだ。", "surprise", "panic"),
    ])

    add("course", "走るコース: 杉並区役所から", "杉並区役所から荒川までのルートが地図の上を伸びる。信号・踏切の点が順に出る。横に数値の表", [
        Line(f"杉並区役所 → 荒川: {sug['to_km']:.1f} km、信号 {sug['to_signals']:.0f} か所",
             f"実際に走るのは、杉並区役所から。荒川までは{sug['to_km']:.1f}キロで、信号は{sug['to_signals']:.0f}か所。中野、練馬、板橋を抜けて、北区で荒川に出るのだ。", "point", "smile"),
        Line(f"往復 {c0['length_km']:.1f} km、信号 {c0['signals']:.0f} か所",
             f"一方通行を守るので、帰りは別の道になる。往復で{c0['length_km']:.1f}キロ、信号{c0['signals']:.0f}か所。だいたい3キロに1回しか、信号がないのだ。", "idea", "joy", color="red"),
        Line(f"そのかわり、曲がり角は {c0['turns']:.0f} 回",
             f"そのかわり、住宅地の細い道をぬうので、曲がり角は{c0['turns']:.0f}回。踏切も、片道{one_way_cross}か所あるのだ。ナビなしでは、とても走れないのだ。", "surprise", "trouble"),
    ])

    add("extend", "荒川に着いたら", "荒川の自転車道に沿って、コースが下流へ伸びていく。全長の数字が増え、信号の数は変わらない", [
        Line("荒川に着いたら、好きなだけ延ばせる", "荒川に着いてしまえば、あとは信号なしの自転車道。好きなだけ、距離を延ばせるのだ。", "cheer", "star"),
        Line(f"片道 10 km 足して {c10['length_km']:.0f} km。信号は {c10['signals']:.0f} か所のまま",
             f"下流へ片道10キロ走って戻れば、全部で{c10['length_km']:.0f}キロ。片道20キロなら{c20['length_km']:.0f}キロ。それでも、信号は{c20['signals']:.0f}か所のままなのだ。", "idea", "smile"),
    ])

    add("limits", "注意: 地図の上の答え", "気を付ける点の一覧(一時停止、中央分離帯、私道、描き漏れ)と、ルート上の「信号のない交差点」の点。「道路交通法に沿っているかは不明。走るときは注意」を大きく出す", [
        Line("これは、地図の上の答え", "ここまでは、地図の上の答えなのだ。地図に描かれていない信号があれば、通ってしまう。一時停止は、数えていないのだ。", "think", "jito"),
        Line("渡れない交差点や、私道が混ざっているかも", f"信号のない交差点で、少し広い道を渡る所が、往復で{c0['major_touches']:.0f}か所ある。渡りにくいかもしれない。細い路地には、私道が混ざっているかもしれないのだ。", "shrug", "trouble"),
        Line("このルートが道路交通法に沿っているかは、不明", "大事なこと。このルートは地図のデータから作ったもので、道路交通法に沿っているかは、分からないのだ。実際に走るときは、ご注意くださいなのだ。", "point", "jito", color="red", hold=8.0),
        Line("現地の標識と交通ルールが最優先", "現地の標識と交通ルールが最優先。ルートどおりに走れなければ、そこは降りて歩くか、回り道をするのだ。", "point", "smile"),
    ])

    add("summary", "まとめと、後編の予告", "まとめの表と、コースの全体図。最後に「後編: 実際に走ってみた」の字", [
        Line("まとめ", f"まとめ。信号ゼロで23区を走り回るのは無理。でも、区役所から荒川までなら、少ない信号でつなげる。杉並区役所からは、往復{c0['length_km']:.0f}キロで信号{c0['signals']:.0f}か所なのだ。", "point", "smile"),
        Line("後編: 実際に走って確かめる", "本当に信号は少ないのか。渡れない交差点は、ないのか。後編で、実際に走って確かめるのだ。ルートのファイルは、概要欄から取れる。走るときは、交通ルールを守って、気を付けてなのだ。", "cheer", "star"),
    ], tail=1.5)
    return scenes


def make_production() -> tuple[Show, Production]:
    show = Show()
    prod = Production(HERE, show.d.video, build_scenes(show), TITLE, key="full", label="前編", out_name="no_signal_cycling_part1.mp4", script_name="script.md", command="make_video.py")
    show.prod = prod
    return show, prod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, ["full"])
    ap.add_argument("--assets", action="store_true", help="地図の画像などの素材を作り直す")
    ap.add_argument("--assets-method", action="store_true", help="「計算の方法」の図のデータだけ作り直す(場所は video.yaml の method_example)")
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    if args.assets or args.assets_method:
        build_assets(method_only=args.assets_method)
        return
    show, prod = make_production()
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
