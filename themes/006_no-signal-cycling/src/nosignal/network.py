"""自転車で走れる道路網を組み、信号のある点を除いて「信号なしでつながる範囲」を求める。

点 = OSM の node、辺 = way の中の隣り合う 2 点。一方通行は辺の向きで持つ。
距離は、23 区の中心付近を原点にした平面の座標(m)で測る(23 区の広さなら誤差は 0.1% 未満)。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.ops import unary_union

R_EARTH = 6_371_008.8
LON0, LAT0 = 139.75, 35.68          # 平面の座標の原点(皇居の近く)


def to_xy(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """経度・緯度(度)を、原点からの東西・南北の距離(m)に直す。"""
    x = np.radians(np.asarray(lon) - LON0) * R_EARTH * np.cos(np.radians(LAT0))
    y = np.radians(np.asarray(lat) - LAT0) * R_EARTH
    return x, y


def way_layer(tags: dict) -> int:
    """道の高さの段(layer)。書かれていなければ橋は 1、トンネルは -1、ほかは 0。"""
    try:
        return int(float(tags["layer"]))
    except (KeyError, ValueError):
        pass
    if tags.get("bridge") not in (None, "no"):
        return 1
    if tags.get("tunnel") not in (None, "no"):
        return -1
    return 0


def rideable(tags: dict, rule: dict) -> bool:
    """自転車で(車両として)走れる道か。"""
    hw = tags.get("highway")
    bike = tags.get("bicycle")
    yes = bike in rule["bicycle_yes"]
    if bike in ("no", "dismount", "use_sidepath") or tags.get("motor_road") == "yes" or tags.get("area") == "yes":
        return False
    if tags.get("indoor") == "yes":
        return False
    if hw in rule["highway_if_bicycle"]:
        return yes
    if hw not in rule["highway"]:
        return False
    if hw == "service" and tags.get("service") in rule["service_exclude"]:
        return False
    if not yes and (tags.get("access") in rule["access_exclude"] or tags.get("vehicle") in rule["access_exclude"]):
        return False
    return True


def walkable(tags: dict, rule: dict) -> bool:
    """自転車を降りて、押して歩ける道か(歩道・歩行者道。階段と屋内、私有地は除く)。走れる道は含めない。"""
    if rideable(tags, rule) or tags.get("highway") not in rule["highway_if_bicycle"]:
        return False
    if tags.get("area") == "yes" or tags.get("indoor") == "yes" or tags.get("foot") == "no":
        return False
    return tags.get("access") not in rule["access_exclude"]


def directions(tags: dict, rule: dict) -> tuple[bool, bool]:
    """(way の向きに走れるか, 逆向きに走れるか)。一方通行を守る。自転車を除く、と書かれた道は両方向。"""
    if not rule.get("respect_oneway", True):
        return True, True
    ow = tags.get("oneway")
    if ow is None and (tags.get("junction") in ("roundabout", "circular")):
        ow = "yes"
    if ow not in ("yes", "true", "1", "-1", "reverse"):
        return True, True
    free = tags.get("oneway:bicycle") == "no" or any(
        str(tags.get(k, "")).startswith("opposite") for k in ("cycleway", "cycleway:left", "cycleway:right", "cycleway:both"))
    if free:
        return True, True
    return (False, True) if ow in ("-1", "reverse") else (True, False)


@dataclass
class Network:
    """自転車で走れる道路網(23 区の中だけ)。"""

    node_id: np.ndarray            # OSM の node の id
    lon: np.ndarray
    lat: np.ndarray
    x: np.ndarray                  # 平面の座標 [m]
    y: np.ndarray
    eu: np.ndarray                 # 辺の両端(点の番号)。way の向きで u → v
    ev: np.ndarray
    elen: np.ndarray               # 辺の長さ [m]
    efwd: np.ndarray               # u → v に走れるか
    ebwd: np.ndarray               # v → u に走れるか
    eway: np.ndarray               # 辺が属する way の番号(ways の添字)
    elayer: np.ndarray             # 辺の高さの段
    ways: list[dict]               # way の id とタグ
    signal: np.ndarray             # 信号の点か(点ごと)
    level_crossing: np.ndarray     # 踏切の点か
    barrier: np.ndarray            # 車止めなどの点か
    layer_mask: np.ndarray = field(default=None)   # 点が属する辺の段(ビットの集まり)
    ewalk: np.ndarray = field(default=None)        # 押して歩く辺か(歩道など。走るルートには使わない)

    def __post_init__(self) -> None:
        if self.ewalk is None:
            self.ewalk = np.zeros(len(self.eu), bool)

    @property
    def n(self) -> int:
        return len(self.node_id)

    def highway(self) -> np.ndarray:
        """辺ごとの道の種別。"""
        hw = np.array([w["tags"].get("highway", "") for w in self.ways])
        return hw[self.eway]


def is_signal(tags: dict) -> bool:
    """信号の点か(車両用の信号、信号つきの横断歩道)。"""
    return tags.get("highway") == "traffic_signals" or tags.get("crossing") == "traffic_signals" or tags.get("crossing:signals") == "yes"


def build(out: Path, cfg: dict) -> Network:
    """切り出したデータから、23 区の中の走れる道路網を組む。"""
    ext = np.load(out / "osm_extract.npz")
    raw = json.loads((out / "osm_ways.json").read_text(encoding="utf-8"))
    wards = json.loads((out / "wards.geojson").read_text(encoding="utf-8"))
    area = unary_union([shape(f["geometry"]) for f in wards["features"]])

    all_id, order = ext["node_id"], None
    order = np.argsort(all_id)
    sid = all_id[order]
    inside = shapely.contains_xy(area, ext["lon"], ext["lat"])

    def index(ids: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(sid, ids)
        pos[pos >= len(sid)] = 0
        ok = sid[pos] == ids
        return np.where(ok, order[pos], -1)

    rule = cfg["rideable"]
    ways, eu, ev, ef, eb, ew, el, ek = [], [], [], [], [], [], [], []
    for w in raw["ways"]:
        tags = w["tags"]
        walk = walkable(tags, rule)
        if not walk and not rideable(tags, rule):
            continue
        idx = index(np.asarray(w["nodes"], dtype=np.int64))
        keep = (idx[:-1] >= 0) & (idx[1:] >= 0)
        keep &= inside[idx[:-1]] & inside[idx[1:]] & (idx[:-1] != idx[1:])
        if not keep.any():
            continue
        fwd, bwd = (True, True) if walk else directions(tags, rule)
        k = int(keep.sum())
        ek.append(np.full(k, walk))
        eu.append(idx[:-1][keep]); ev.append(idx[1:][keep])
        ef.append(np.full(k, fwd)); eb.append(np.full(k, bwd))
        ew.append(np.full(k, len(ways))); el.append(np.full(k, way_layer(tags)))
        ways.append({"id": w["id"], "tags": tags})
    eu, ev = np.concatenate(eu), np.concatenate(ev)
    used = np.unique(np.concatenate([eu, ev]))            # 走れる道に載っている点だけ残して番号を振り直す
    remap = np.full(len(all_id), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    eu, ev = remap[eu], remap[ev]
    lon, lat = ext["lon"][used], ext["lat"][used]
    x, y = to_xy(lon, lat)
    elen = np.hypot(x[eu] - x[ev], y[eu] - y[ev])
    elayer = np.concatenate(el).astype(np.int64)

    n = len(used)
    signal, crossing, barrier = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    fid = np.array([f["id"] for f in raw["features"]], dtype=np.int64)
    fpos = index(fid)
    for f, p in zip(raw["features"], fpos):
        if p < 0 or remap[p] < 0:
            continue
        t, i = f["tags"], remap[p]
        if is_signal(t):
            signal[i] = True
        if t.get("railway") in ("level_crossing", "crossing"):
            crossing[i] = True
        if t.get("barrier") in ("bollard", "gate", "cycle_barrier", "lift_gate", "swing_gate", "block", "chain", "kissing_gate"):
            barrier[i] = True

    bit = (1 << np.clip(elayer + 8, 0, 16)).astype(np.int64)   # 点が属する辺の段を、ビットで集める
    mask = np.zeros(n, dtype=np.int64)
    np.bitwise_or.at(mask, eu, bit)
    np.bitwise_or.at(mask, ev, bit)
    return Network(used_ids(all_id, used), lon, lat, x, y, eu, ev, elen, np.concatenate(ef), np.concatenate(eb),
                   np.concatenate(ew), elayer, ways, signal, crossing, barrier, mask, np.concatenate(ek))


def used_ids(all_id: np.ndarray, used: np.ndarray) -> np.ndarray:
    return all_id[used]


def blocked_nodes(net: Network, buffer_m: float) -> np.ndarray:
    """信号のある点。信号の点そのものと、同じ高さの段で buffer_m 以内にある点。"""
    blocked = net.signal.copy()
    if buffer_m <= 0:
        return blocked
    sig = np.flatnonzero(net.signal)
    tree = cKDTree(np.c_[net.x, net.y])
    for s, near in zip(sig, tree.query_ball_point(np.c_[net.x[sig], net.y[sig]], buffer_m)):
        near = np.asarray(near)
        blocked[near[(net.layer_mask[near] & net.layer_mask[s]) != 0]] = True
    return blocked


def edge_mask(net: Network, blocked: np.ndarray, walk: bool = False) -> np.ndarray:
    """両端とも信号のある点でない辺。walk=True なら、押して歩く辺も含める。"""
    keep = ~blocked[net.eu] & ~blocked[net.ev]
    return keep if walk else keep & ~net.ewalk


def directed_graph(net: Network, keep: np.ndarray, weight: np.ndarray | None = None) -> csr_matrix:
    """向きつきのグラフ(重みは辺の長さ、または weight)。"""
    w = net.elen if weight is None else weight
    f, b = keep & net.efwd, keep & net.ebwd
    rows = np.concatenate([net.eu[f], net.ev[b]])
    cols = np.concatenate([net.ev[f], net.eu[b]])
    vals = np.maximum(np.concatenate([w[f], w[b]]), 1e-3)
    g = coo_matrix((vals, (rows, cols)), shape=(net.n, net.n)).tocsr()
    g.sum_duplicates()
    return g


def components(net: Network, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """信号なしで行き来できる範囲。点ごとの範囲の番号(辺のない点は -1)と、範囲ごとの道の長さ [m] を、長い順で返す。

    一方通行を守って、どの 2 点の間も行って戻れる点の集まり(強連結成分)を 1 つの範囲とする。
    """
    _, lab = connected_components(directed_graph(net, keep), directed=True, connection="strong")
    same = keep & (lab[net.eu] == lab[net.ev])
    length = np.bincount(lab[net.eu[same]], weights=net.elen[same], minlength=lab.max() + 1)
    order = np.argsort(-length)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    lab = rank[lab]
    lab[length[order][lab] <= 0] = -1
    return lab, length[order]


def shortest(graph: csr_matrix, src: int, dst: int) -> tuple[list[int], float]:
    """src から dst への最短の道(点の並びと長さ [m])。届かなければ空。"""
    dist, pred = dijkstra(graph, directed=True, indices=src, return_predecessors=True)
    if not np.isfinite(dist[dst]):
        return [], float("inf")
    path = [dst]
    while path[-1] != src:
        path.append(int(pred[path[-1]]))
    return path[::-1], float(dist[dst])


def farthest_pair_straight(net: Network, nodes: np.ndarray) -> tuple[int, int]:
    """範囲の中で、直線距離がいちばん離れた 2 点(凸包の頂点どうしを総当たり)。"""
    from scipy.spatial import ConvexHull

    pts = np.c_[net.x[nodes], net.y[nodes]]
    hull = ConvexHull(pts).vertices
    h = pts[hull]
    d = np.hypot(h[:, None, 0] - h[None, :, 0], h[:, None, 1] - h[None, :, 1])
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return int(nodes[hull[i]]), int(nodes[hull[j]])


def farthest_route(net: Network, graph: csr_matrix, nodes: np.ndarray, sweeps: int = 4) -> tuple[list[int], float]:
    """範囲の中で、道のり(最短の道の長さ)がいちばん長くなる 2 点の間の道(近似)。点の並びと長さ [m] を返す。

    いちばん遠い点を探す掃き出しを数回くり返す(厳密な最大ではない)。一方通行を守る。
    """
    inside = np.zeros(net.n, bool)
    inside[nodes] = True
    src = farthest_pair_straight(net, nodes)[0]
    best: tuple[list[int], float] = ([src], 0.0)
    for _ in range(sweeps):
        dist, pred = dijkstra(graph, directed=True, indices=src, return_predecessors=True)
        dist[~inside] = -1.0
        dst = int(np.argmax(dist))
        if dist[dst] > best[1]:
            path = [dst]
            while path[-1] != src:
                path.append(int(pred[path[-1]]))
            best = (path[::-1], float(dist[dst]))
        src = dst
    return best


def nodes_on(net: Network, kinds: list[str]) -> np.ndarray:
    """指定の種別(とその連絡路)の道に載っている点。"""
    if not kinds:
        return np.zeros(net.n, bool)
    hit = np.isin(net.highway(), list(kinds) + [k + "_link" for k in kinds])
    out = np.zeros(net.n, bool)
    out[net.eu[hit]] = True
    out[net.ev[hit]] = True
    return out


def signal_count(blocked: np.ndarray, path: list[int]) -> int:
    """ルートが通る信号の数(信号のある点が続くところは 1 か所と数える)。"""
    b = blocked[np.asarray(path)]
    return int(b[0] + (b[1:] & ~b[:-1]).sum())


def fewest_signals(net: Network, blocked: np.ndarray, src: int, dst: int, penalty_m: float) -> list[int]:
    """信号の数をまず最小にし、その中で短い道。信号のある点に入るたびに penalty_m を足して最短の道を引く。"""
    w = net.elen.astype(float)
    keep = ~net.ewalk
    f, b = keep & net.efwd, keep & net.ebwd
    rows = np.concatenate([net.eu[f], net.ev[b]])
    cols = np.concatenate([net.ev[f], net.eu[b]])
    vals = np.maximum(np.concatenate([w[f], w[b]]), 1e-3) + penalty_m * (~blocked[rows] & blocked[cols])
    g = coo_matrix((vals, (rows, cols)), shape=(net.n, net.n)).tocsr()
    return shortest(g, src, dst)[0]


def quality_weight(net: Network, table: dict) -> np.ndarray:
    """辺ごとの「走りやすさで割り増した長さ」[m]。table は道の種別 → 掛ける重み。"""
    hw = np.array([w["tags"].get("highway", "") for w in net.ways])
    factor = np.array([table.get(h, table.get("default", 1.0)) for h in hw], dtype=float)
    return net.elen * np.where(net.ewalk, table.get("walk", 6.0), factor[net.eway])


def loop_route(net: Network, keep: np.ndarray, nodes: np.ndarray, weight: np.ndarray, cfg: dict) -> tuple[list[int], int]:
    """範囲の中の周回ルート。離れた 2 点を、行きと帰りで別の道にしてつなぐ。

    2 点の選び方は 2 通り試す(直線でいちばん離れた 2 点、道のりがいちばん長い 2 点)。
    「全長 − 同じ道を 2 度通る長さ × 2」が大きいほうを採る。
    点の並び(最初と最後は同じ点)と、折り返しの点が何番目かを返す。作れなければ空。
    """
    graph = directed_graph(net, keep, weight)
    far, _ = farthest_route(net, graph, nodes)
    pairs = [farthest_pair_straight(net, nodes), (far[0], far[-1])]
    tree = cKDTree(np.c_[net.x, net.y])
    best: tuple[float, list[int], int] = (-1.0, [], 0)
    for u, v in pairs:
        out, _ = shortest(graph, u, v)
        if len(out) < 2:
            continue
        p = np.asarray(out)
        along = np.r_[0.0, np.cumsum(np.hypot(np.diff(net.x[p]), np.diff(net.y[p])))]
        mid = p[(along > cfg["end_free_m"]) & (along < along[-1] - cfg["end_free_m"])]
        w2 = weight.copy()
        if len(mid):
            near = np.zeros(net.n, bool)
            for hit in tree.query_ball_point(np.c_[net.x[mid], net.y[mid]], cfg["near_m"]):
                near[hit] = True
            w2[near[net.eu] | near[net.ev]] *= cfg["near_factor"]
            on = np.zeros(net.n, bool)
            on[p] = True
            w2[on[net.eu] & on[net.ev]] *= cfg["same_factor"] / cfg["near_factor"]
        # 帰りは 2 通り: 行きの道から離した道と、ただの最短の道(行きがすでに輪になっているとき用)
        for g2 in (directed_graph(net, keep, w2), graph):
            back, _ = shortest(g2, v, u)
            if len(back) < 2:
                continue
            loop = tidy_loop(net, out + back[1:])
            score = _loop_score(net, np.asarray(loop))
            if score > best[0]:
                best = (score, loop, 0)
    return best[1], best[2]


def _loop_score(net: Network, q: np.ndarray) -> float:
    """周回の良さ [m]: 全長 − 同じ道を 2 度通る長さ × 2 + 4 × √(囲む面積) − 押して歩く長さ × 10 − 曲がり角 × 50。

    面積の項は、すぐ隣の道で行って戻るだけの細長い周回より、ちゃんと輪になった周回を選ぶためのもの。
    係数はどれも置き値(同じ範囲の中で、候補の周回どうしを比べるのに使うだけ)。
    """
    a, b = np.minimum(q[:-1], q[1:]), np.maximum(q[:-1], q[1:])
    seg = np.hypot(net.x[a] - net.x[b], net.y[a] - net.y[b])
    _, first, cnt = np.unique(a * net.n + b, return_index=True, return_counts=True)
    x, y = net.x[q], net.y[q]
    area = abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))) / 2.0
    ang = np.degrees(np.arctan2(np.diff(y), np.diff(x)))
    turns = int((np.abs((np.diff(ang) + 180) % 360 - 180) > 45).sum())
    walk = 0.0
    if net.ewalk.any():
        if not hasattr(net, "_walk_pairs"):
            e = np.flatnonzero(net.ewalk)
            net._walk_pairs = np.unique(np.minimum(net.eu[e], net.ev[e]) * net.n + np.maximum(net.eu[e], net.ev[e]))
            r = np.flatnonzero(~net.ewalk)
            net._ride_pairs = np.unique(np.minimum(net.eu[r], net.ev[r]) * net.n + np.maximum(net.eu[r], net.ev[r]))
        key = a * net.n + b
        walk = float(seg[np.isin(key, net._walk_pairs) & ~np.isin(key, net._ride_pairs)].sum())
    return float(seg.sum() - 2.0 * seg[first][cnt > 1].sum() + 4.0 * np.sqrt(area) - 10.0 * walk - 50.0 * turns)


def tidy_loop(net: Network, loop: list[int], max_try: int = 40) -> list[int]:
    """周回を整える。

    1. 同じ点を 2 度通るなら、その間だけでも輪になる。全体とそれぞれの輪を比べ、いちばん良いものを採る
       (ほぼ同じ道を 2 周するような周回を、1 周に直す)。
    2. 行って同じ道を戻るだけの枝(その場で折り返すところ)を取り除く。
    """
    if len(loop) < 3:
        return loop
    q = np.asarray(loop)
    best, best_score = q, _loop_score(net, q)
    seen: dict[int, int] = {}
    cands = []
    for j, node in enumerate(loop[:-1]):
        if node in seen:
            cands.append((seen[node], j))
        seen[node] = j
    cands.sort(key=lambda ij: ij[0] - ij[1])                 # 長い輪から試す
    for i, j in cands[:max_try]:
        for sub in (q[i:j + 1], np.r_[q[j:-1], q[:i + 1]]):  # 2 度通る点で切った、2 つの輪
            if len(sub) >= 4:
                sc = _loop_score(net, sub)
                if sc > best_score:
                    best, best_score = sub, sc
    out = best[:-1].tolist()                                  # 輪として持つ(終点 = 始点を外す)
    changed = True
    while changed and len(out) > 3:
        changed = False
        n = len(out)
        for i in range(n):
            if out[i - 1] == out[(i + 1) % n]:                # その場で折り返している点
                for k in sorted({i, (i + 1) % n}, reverse=True):
                    del out[k]
                changed = True
                break
    return out + out[:1]


def signal_cost_graph(net: Network, zone: np.ndarray, forbid: np.ndarray, weight: np.ndarray, penalty_m: float) -> csr_matrix:
    """信号を数えながら最短の道を引くためのグラフ。

    信号のある点のかたまりに入るたびに penalty_m を足す(まず信号の数を最小にし、その中で短い道)。
    forbid の点(信号のない所の幹線など)は通らない。押して歩く辺は使わない。
    """
    ok = ~net.ewalk & ~forbid[net.eu] & ~forbid[net.ev]
    f, b = ok & net.efwd, ok & net.ebwd
    rows = np.concatenate([net.eu[f], net.ev[b]])
    cols = np.concatenate([net.ev[f], net.eu[b]])
    vals = np.maximum(np.concatenate([weight[f], weight[b]]), 1e-3) + penalty_m * (~zone[rows] & zone[cols])
    g = coo_matrix((vals, (rows, cols)), shape=(net.n, net.n)).tocsr()
    g.sum_duplicates()          # 同じ向きの辺が重なったら足されるが、重なりはごくわずか
    return g


def reach(graph: csr_matrix, targets: np.ndarray, toward: bool) -> tuple[np.ndarray, np.ndarray]:
    """targets のどれかまで(toward=True)、またはどれかから(False)の、いちばん安い道の費用と、道をたどるための表。"""
    g = graph.T.tocsr() if toward else graph
    dist, pred, _ = dijkstra(g, directed=True, indices=targets, return_predecessors=True, min_only=True)
    return dist, pred


def trace(pred: np.ndarray, node: int, toward: bool) -> list[int]:
    """reach の表から道を取り出す。toward=True なら node → 目的地、False なら 出発地 → node の順。"""
    path = [int(node)]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    return path if toward else path[::-1]
