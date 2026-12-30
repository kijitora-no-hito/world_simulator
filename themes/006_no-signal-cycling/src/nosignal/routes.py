"""ルートの集計と GPX の書き出し。"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .network import Network


class RouteInfo:
    """ルートの集計に使う、辺の引き当て表(点の組 → 辺)。"""

    def __init__(self, net: Network, major: list[str], zone: np.ndarray | None = None):
        self.net = net
        self.zone = np.zeros(net.n, bool) if zone is None else zone      # 信号のある点
        self.hw = net.highway()
        self.key = {}
        for e, (u, v) in enumerate(zip(net.eu.tolist(), net.ev.tolist())):
            self.key[(u, v)] = e
            self.key[(v, u)] = e
        is_major = np.isin(self.hw, major + [m + "_link" for m in major])
        self.on_major = np.zeros(net.n, bool)
        self.on_major[net.eu[is_major]] = True
        self.on_major[net.ev[is_major]] = True
        self.is_major = is_major

    def stats(self, path: list[int]) -> dict:
        net, p = self.net, np.asarray(path)
        edges = np.array([self.key[(a, b)] for a, b in zip(path[:-1], path[1:])])
        seg = net.elen[edges]
        hw = self.hw[edges]
        share = {h: float(seg[hw == h].sum() / 1e3) for h in np.unique(hw)}
        # 信号のない交差点で、幹線を横切る・幹線に出る回数(幹線の上の点が続くところは 1 回と数える)
        z = self.zone[p]
        m = self.on_major[p] & ~z                       # 信号のある交差点で幹線を横切るのは、ここでは数えない
        touches = int((m[1:] & ~m[:-1]).sum() + m[0])
        # 曲がり角(向きが 45 度より大きく変わる点)
        d = np.c_[np.diff(net.x[p]), np.diff(net.y[p])]
        ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        turn = np.abs((np.diff(ang) + 180) % 360 - 180)
        names = []
        for e in edges:
            nm = net.ways[net.eway[e]]["tags"].get("name")
            if nm and (not names or names[-1] != nm):
                names.append(nm)
        first = np.flatnonzero(np.r_[m[0], m[1:] & ~m[:-1]])
        way = [(float(net.lon[p[i]]), float(net.lat[p[i]]), "幹線(信号なし)") for i in first]
        way += [(float(net.lon[p[i]]), float(net.lat[p[i]]), "信号") for i in np.flatnonzero(np.r_[z[0], z[1:] & ~z[:-1]])]
        # 踏切は、線路 1 本ごとに点があるので、道のりで 40 m 以内に続くものは 1 か所にまとめる
        along = np.r_[0.0, np.cumsum(seg)]
        lc = np.flatnonzero(net.level_crossing[p])
        lc = lc[np.r_[True, np.diff(along[lc]) > 40.0]] if len(lc) else lc
        way += [(float(net.lon[p[i]]), float(net.lat[p[i]]), "踏切") for i in lc]
        way += [(float(net.lon[i]), float(net.lat[i]), "車止め") for i in p[net.barrier[p]]]
        _, cnt = np.unique(edges, return_counts=True)
        twice = float(net.elen[np.unique(edges)][cnt > 1].sum() / 1e3)
        walk = net.ewalk[edges]
        if walk.any():                                     # 押して歩く区間の入口に目印
            start = np.flatnonzero(walk & ~np.r_[False, walk[:-1]])
            way += [(float(net.lon[p[i]]), float(net.lat[p[i]]), "押して歩く") for i in start]
        return {"waypoints": way, "walk_km": float(seg[walk].sum() / 1e3), "overlap_km": twice, "length_km": float(seg.sum() / 1e3),
                "straight_km": float(np.hypot(net.x[p[-1]] - net.x[p[0]], net.y[p[-1]] - net.y[p[0]]) / 1e3),
                "level_crossings": int(len(lc)), "barriers": int(net.barrier[p].sum()),
                "major_touches": touches, "major_km": float(seg[self.is_major[edges]].sum() / 1e3),
                "turns": int((turn > 45).sum()), "km_by_highway": share, "names": names}


def write_gpx(path: Path, name: str, lon: np.ndarray, lat: np.ndarray, desc: str = "", waypoints: list[tuple[float, float, str]] = ()) -> None:
    """GPX(トラック 1 本と、気を付ける点)を書く。標高と時刻は入れない。waypoints は (経度, 緯度, 名前)。"""
    pts = "\n".join(f'   <trkpt lat="{la:.7f}" lon="{lo:.7f}"/>' for lo, la in zip(lon, lat))
    wpt = "".join(f' <wpt lat="{la:.7f}" lon="{lo:.7f}"><name>{escape(nm)}</name></wpt>\n' for lo, la, nm in waypoints)
    text = f"""<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="world_simulator theme 006" xmlns="http://www.topografix.com/GPX/1/1">
 <metadata>
  <name>{escape(name)}</name>
  <desc>{escape(desc)}</desc>
  <copyright author="OpenStreetMap contributors"><license>https://opendatacommons.org/licenses/odbl/</license></copyright>
 </metadata>
{wpt} <trk>
  <name>{escape(name)}</name>
  <trkseg>
{pts}
  </trkseg>
 </trk>
</gpx>
"""
    path.write_text(text, encoding="utf-8")
