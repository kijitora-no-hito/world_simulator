"""動画の絵の素材を、計算の出力から先に作っておく(outputs/video/)。

道は線分が 100 万本を超えるので、フレームごとには描けない。地図は画像に焼いておき、動画ではその上にルートや文字を重ねる。
ここでは計算をやり直さない。run.py の出力(network.pkl、arakawa.pkl、course の GPX と表)を読んで、絵にするだけ。
範囲の色分け(強連結成分)だけは、run.py と同じ関数でもう一度求める(点ごとの番号を保存していないため)。
"""

from __future__ import annotations

import csv
import json
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from shapely.geometry import shape

from common.report.plotting import plt, setup_japanese_font
from nosignal import network as nw

PAPER = "#dde4df"
ROAD = "#aab3ad"            # 信号なしで走れる道
ROAD_SIGNAL = "#e3b0a8"     # 信号のある点にかかる道
BORDER = "#33414d"
RIVER = "#1d6fb8"
MAJOR = "#26323a"
TOP = 12                    # 信号の数の色分けの上限
SCALE = 1.5                 # 画面の大きさに対する、焼く画像の倍率
RECT = {"all": (20, 135, 930, 865), "course": (20, 135, 930, 865), "extend": (20, 135, 1230, 865)}      # 画面の上の地図の枠(左, 下, 幅, 高さ)[画素]


def heat_colors() -> np.ndarray:
    """信号の数(0〜TOP)の色。0 は緑、多いほど赤。"""
    cols = plt.cm.YlOrRd(np.linspace(0.08, 1.0, TOP + 1))
    cols[0] = (0.16, 0.62, 0.35, 1.0)
    return cols


def area_colors(c: np.ndarray, top: int = 20) -> np.ndarray:
    """範囲の番号(広い順)の色。広い順に top 個まで色を付け、残りは灰色。"""
    pal = plt.cm.tab20(np.arange(20) / 19.0)
    return np.where((c < top)[:, None], pal[np.clip(c, 0, 19)], np.array([0.70, 0.73, 0.72, 1.0]))


def fit(x0: float, x1: float, y0: float, y1: float, rect: tuple, pad: float) -> tuple[float, float, float, float]:
    """(x0..x1, y0..y1) が、枠 rect に縦横比を保って収まる範囲を返す。"""
    w, h = rect[2], rect[3]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    m = max((x1 - x0 + 2 * pad) / w, (y1 - y0 + 2 * pad) / h)      # 1 画素あたりの長さ [m]
    return cx - m * w / 2, cx + m * w / 2, cy - m * h / 2, cy + m * h / 2


def read_gpx(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    pts = ET.parse(path).getroot().findall(".//g:trkpt", ns)
    return nw.to_xy(np.array([float(p.get("lon")) for p in pts]), np.array([float(p.get("lat")) for p in pts]))


class Baker:
    """地図の画像を焼く。"""

    def __init__(self, net, wards: dict, out: Path):
        self.net, self.out = net, out
        self.borders, self.names = [], []
        for f in wards["features"]:
            g = shape(f["geometry"])
            for poly in getattr(g, "geoms", [g]):
                lon, lat = np.array(poly.exterior.coords).T
                self.borders.append(np.c_[nw.to_xy(lon, lat)])
            pt = g.representative_point()
            x, y = nw.to_xy(np.array([pt.x]), np.array([pt.y]))
            self.names.append((float(x[0]), float(y[0]), f["properties"]["name"]))
        self.mx, self.my = (net.x[net.eu] + net.x[net.ev]) / 2, (net.y[net.eu] + net.y[net.ev]) / 2

    def seg(self, e: np.ndarray) -> np.ndarray:
        n = self.net
        return np.stack([np.c_[n.x[n.eu[e]], n.y[n.eu[e]]], np.c_[n.x[n.ev[e]], n.y[n.ev[e]]]], axis=1)

    def bake(self, name: str, view: str, ext: tuple, layers: list, names: bool = True, border: float = 0.9, extra=None) -> None:
        """layers は (辺の真偽の配列か番号, 色, 線の太さ) の並び。下から順に描く。"""
        x0, x1, y0, y1 = ext
        w, h = RECT[view][2] * SCALE, RECT[view][3] * SCALE
        fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=PAPER)
        ax = fig.add_axes([0, 0, 1, 1])
        box = (self.mx > x0 - 200) & (self.mx < x1 + 200) & (self.my > y0 - 200) & (self.my < y1 + 200)
        for z, (mask, color, lw) in enumerate(layers):
            if mask.dtype == bool:
                e = np.flatnonzero(mask & box)
                col = color[mask & box] if isinstance(color, np.ndarray) else color
            else:
                keep = box[mask]
                e, col = mask[keep], (color[keep] if isinstance(color, np.ndarray) else color)
            ax.add_collection(LineCollection(self.seg(e), colors=col, linewidths=lw, zorder=2 + z, capstyle="round"))
        for b in self.borders:
            ax.plot(b[:, 0], b[:, 1], color=BORDER, lw=border, zorder=20)
        if names:
            for x, y, nm in self.names:
                if x0 < x < x1 and y0 < y < y1:
                    ax.text(x, y, nm, fontsize=11, color=BORDER, ha="center", va="center", zorder=21, alpha=0.85,
                            bbox={"boxstyle": "round,pad=0.12", "fc": "#ffffff", "ec": "none", "alpha": 0.55})
        if extra:
            extra(ax)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.axis("off")
        fig.savefig(self.out / f"{name}.png", dpi=100, facecolor=PAPER)
        plt.close(fig)
        print(f"  {name}.png", flush=True)


def method_crop(net, zone: np.ndarray, lab: np.ndarray, ride: np.ndarray, center: tuple[float, float], half: tuple[float, float]) -> dict:
    """「計算の方法」の図に使う、実際の道路網の小さな切り出し。center は (経度, 緯度)、half は半分の幅と高さ [m]。"""
    cx, cy = nw.to_xy(np.array([center[0]]), np.array([center[1]]))
    cx, cy = float(cx[0]), float(cy[0])
    inside = (np.abs(net.x - cx) < half[0] * 1.25) & (np.abs(net.y - cy) < half[1] * 1.25)
    e = np.flatnonzero(inside[net.eu] & inside[net.ev] & ~net.ewalk)
    hw = net.highway()[e]
    nodes = np.unique(np.r_[net.eu[e], net.ev[e]])
    deg = np.bincount(np.r_[net.eu[e], net.ev[e]], minlength=net.n)
    return {"center": (cx, cy), "half": half,
            "edges": [{"a": (float(net.x[u]), float(net.y[u])), "b": (float(net.x[v]), float(net.y[v])), "highway": str(h), "fwd": bool(f), "bwd": bool(b),
                       "free": bool(r), "area": int(lab[u]) if r and lab[u] == lab[v] else -1}
                      for u, v, h, f, b, r in zip(net.eu[e], net.ev[e], hw, net.efwd[e], net.ebwd[e], ride[e])],
            "nodes": [{"p": (float(net.x[i]), float(net.y[i])), "signal": bool(net.signal[i]), "zone": bool(zone[i]), "junction": bool(deg[i] >= 3)} for i in nodes]}


def build(here: Path, cfg: dict, example: tuple[float, float], example_half: tuple[float, float] = (230.0, 150.0), method_only: bool = False) -> None:
    """素材を全部作る。example は「計算の方法」の図に使う場所 (経度, 緯度)。method_only なら、その図のデータだけ作り直す。"""
    setup_japanese_font()
    out_dir = here / "outputs"
    out = out_dir / "video"
    out.mkdir(exist_ok=True)
    with open(out_dir / "network.pkl", "rb") as f:
        net = pickle.load(f)
    if method_only:
        zone = nw.blocked_nodes(net, cfg["signal"]["buffer_m"])
        ride = nw.edge_mask(net, zone)
        lab, _ = nw.components(net, ride)
        with open(out / "assets.pkl", "rb") as f:
            data = pickle.load(f)
        data["method"] = method_crop(net, zone, lab, ride, example, example_half)
        with open(out / "assets.pkl", "wb") as f:
            pickle.dump(data, f)
        return
    with open(out_dir / "arakawa.pkl", "rb") as f:
        saved = pickle.load(f)
    wards = json.loads((out_dir / "wards.geojson").read_text(encoding="utf-8"))
    bk = Baker(net, wards, out)
    hw = net.highway()
    zone = nw.blocked_nodes(net, cfg["signal"]["buffer_m"])
    rideable = ~net.ewalk
    data: dict = {"rect": RECT, "views": {}, "top": TOP}

    # ---- 範囲(決め方 2 通り)
    labs = {}
    for key, var in cfg["variants"].items():
        ride = nw.edge_mask(net, zone | nw.nodes_on(net, var.get("avoid_major") or []))
        lab, length = nw.components(net, ride)
        labs[key] = (ride, lab, length)
    major_kinds = cfg["variants"]["strict"]["avoid_major"]
    major = np.isin(hw, list(major_kinds) + [k + "_link" for k in major_kinds]) & rideable
    ride_s, lab_s, len_s = labs["strict"]
    cyc = (hw == "cycleway") & ride_s & (lab_s[net.eu] == lab_s[net.ev]) & (lab_s[net.eu] >= 0)       # run.py の arakawa の段と同じ決め方
    per = np.bincount(lab_s[net.eu[cyc]], weights=net.elen[cyc])
    river = int(np.argmax(per))
    in_river = ride_s & (lab_s[net.eu] == river) & (lab_s[net.ev] == river)
    data["river"] = {"rank": river + 1, "road_km": float(len_s[river] / 1e3), "cycleway_km": float(per[river] / 1e3)}

    # ---- 23 区の全体
    ext = fit(net.x.min(), net.x.max(), net.y.min(), net.y.max(), RECT["all"], 600.0)
    data["views"]["all"] = ext
    bk.bake("all_base", "all", ext, [(rideable, ROAD, 0.45)])
    sig = np.flatnonzero(net.signal)
    bk.bake("all_signals", "all", ext, [(rideable, ROAD, 0.45)], names=False,
            extra=lambda ax: ax.scatter(net.x[sig], net.y[sig], s=2.2, color="#d2452d", linewidths=0, zorder=10))
    areas = {}
    for key, (ride, lab, length) in labs.items():
        e = np.flatnonzero(ride & (lab[net.eu] == lab[net.ev]) & (lab[net.eu] >= 0))
        col = area_colors(lab[net.eu[e]])
        layers = [(rideable, "#c9cfca", 0.35), (e, col, 0.5)]
        bk.bake(f"all_{key}", "all", ext, layers)
        bk.bake(f"all_{key}_major", "all", ext, layers + [(major, MAJOR, 1.5)], names=False)
        areas[key] = []
        for k in range(8):                                   # 広い順に 8 つの、位置と道の長さ
            nodes = np.flatnonzero(lab == k)
            areas[key].append({"x": float(np.median(net.x[nodes])), "y": float(np.median(net.y[nodes])), "km": float(length[k] / 1e3)})
        first = lab[net.eu[e]] == 0                          # いちばん広い範囲だけを濃く、ほかを薄く
        bk.bake(f"all_{key}_first", "all", ext, [(rideable, "#c9cfca", 0.35), (e[first], col[first], 0.6)])
    data["areas"] = areas
    bk.bake("all_river", "all", ext, [(rideable, "#c3cac5", 0.4), (in_river, "#6aa7dc", 0.9), (cyc & in_river, RIVER, 2.2)])
    count = np.load(out_dir / "arakawa_signals_to.npy")
    e2 = np.flatnonzero(rideable & np.isfinite(count[net.eu]) & np.isfinite(count[net.ev]))
    k = np.clip(np.maximum(count[net.eu[e2]], count[net.ev[e2]]), 0, TOP).astype(int)
    bk.bake("all_heat", "all", ext, [(rideable, "#c9cfca", 0.35), (e2, heat_colors()[k], 0.5), (cyc & in_river, RIVER, 2.4)], names=False)

    # ---- 区役所と、荒川までのルート
    rows = list(csv.DictReader(open(out_dir / "arakawa.csv", encoding="utf-8")))
    data["wards"] = []
    for r in rows:
        p = np.asarray(saved[f"{int(r['no']):02d}_{r['ward']}_to"])
        data["wards"].append({"ward": r["ward"], "signals": int(r["to_signals"]), "km": float(r["to_km"]), "xy": np.c_[net.x[p], net.y[p]].astype(np.float32)})

    # ---- 走るコース
    name = cfg["course"]["ward"]
    no = cfg["area"]["wards"].index(name) + 1
    go, back = saved[f"{no:02d}_{name}_to"], saved[f"{no:02d}_{name}_from"]
    data["course"] = {}
    for km in cfg["course"]["river_km"]:
        key = f"{name}_river{km:02d}km"
        x, y = read_gpx(out_dir / "course" / f"{key}.gpx")
        along = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))] / 1e3
        pts = []
        for r in csv.DictReader(open(out_dir / "course" / f"{key}_points.csv", encoding="utf-8")):
            px, py = nw.to_xy(np.array([float(r["lon"])]), np.array([float(r["lat"])]))
            pts.append({"km": float(r["km"]), "kind": r["kind"], "x": float(px[0]), "y": float(py[0])})
        data["course"][km] = {"xy": np.c_[x, y].astype(np.float32), "along": along, "points": pts,
                              "go_end": len(go) - 1, "back_start": len(x) - len(back)}      # 行き: 〜go_end、荒川: go_end〜back_start、帰り: back_start〜
    c0, c20 = data["course"][0]["xy"], data["course"][max(data["course"])]["xy"]
    ride_layers = [(rideable & ~ride_s, ROAD_SIGNAL, 0.7), (ride_s, ROAD, 0.6), (major, "#7d8a86", 1.6), (cyc & in_river, "#6aa7dc", 2.0)]
    ext = fit(c0[:, 0].min(), c0[:, 0].max(), c0[:, 1].min(), c0[:, 1].max(), RECT["course"], 900.0)
    data["views"]["course"] = ext
    bk.bake("course_base", "course", ext, ride_layers, border=1.2)
    ext = fit(c20[:, 0].min(), c20[:, 0].max(), c20[:, 1].min(), c20[:, 1].max(), RECT["extend"], 1200.0)
    data["views"]["extend"] = ext
    bk.bake("extend_base", "extend", ext, [(rideable & ~ride_s, ROAD_SIGNAL, 0.45), (ride_s, ROAD, 0.4), (major, "#7d8a86", 1.1), (cyc & in_river, "#6aa7dc", 2.0)], border=1.1)

    # ---- 「計算の方法」の図
    ride_l, lab_l, _ = labs["loose"]
    data["method"] = method_crop(net, zone, lab_l, ride_l, example, example_half)
    data["buffer_m"] = float(cfg["signal"]["buffer_m"])
    with open(out / "assets.pkl", "wb") as f:
        pickle.dump(data, f)
    print(f"  assets.pkl(荒川の範囲: 道 {data['river']['road_km']:.0f} km、自転車道 {data['river']['cycleway_km']:.1f} km)")
