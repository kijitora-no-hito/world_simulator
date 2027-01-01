"""テーマ006 の実行入口: OSM の切り出し → 道路網 → 信号なしで行き来できる範囲 → ルート(GPX)→ 地図と表。

    python run.py                 # 全部(切り出し済みなら pbf は読み直さない)
    python run.py --step routes   # 1 段だけ(extract / network / routes / loops / arakawa / course)
    python run.py --force         # pbf から読み直す
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
OUT = HERE / "outputs"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))


def step_extract(cfg: dict, force: bool) -> None:
    from nosignal.extract import extract

    if (OUT / "osm_ways.json").is_file() and (OUT / "townhalls.json").is_file() and not force:
        print("extract: 済み(--force で読み直す)")
        return
    pbf = HERE / cfg["source"]["file"]
    if not pbf.is_file():
        raise SystemExit(f"OSM のデータがありません: {pbf}\n{cfg['source']['url']} を data/ に置いてください")
    t0 = time.time()
    print("extract:", extract(pbf, cfg, OUT), f"{time.time() - t0:.0f} 秒")


def step_network(cfg: dict, force: bool) -> None:
    """走れる道路網を組み、信号の半径ごとの感度を出す。"""
    from nosignal import network as nw

    net = nw.build(OUT, cfg)
    with open(OUT / "network.pkl", "wb") as f:
        pickle.dump(net, f)
    hw = np.where(net.ewalk, "(押して歩く歩道など)", net.highway())
    rows = [{"highway": h, "km": round(float(net.elen[hw == h].sum() / 1e3), 1)} for h in np.unique(hw)]
    write_csv(OUT / "network_by_highway.csv", rows)
    sweep = []
    for r in cfg["signal"]["buffer_sweep_m"]:
        for name, var in cfg["variants"].items():
            blocked = nw.blocked_nodes(net, r) | nw.nodes_on(net, var["avoid_major"])
            keep = nw.edge_mask(net, blocked)
            _, length = nw.components(net, keep)
            sweep.append({"buffer_m": r, "variant": name, "free_km": round(float(net.elen[keep].sum() / 1e3)),
                          "largest_km": round(float(length[0] / 1e3)), "second_km": round(float(length[1] / 1e3)),
                          "third_km": round(float(length[2] / 1e3))})
    write_csv(OUT / "buffer_sweep.csv", sweep)
    info = {"nodes": int(net.n), "edges": int(len(net.eu)), "road_km": round(float(net.elen[~net.ewalk].sum() / 1e3)), "walk_km": round(float(net.elen[net.ewalk].sum() / 1e3)),
            "signal_nodes": int(net.signal.sum()), "level_crossings": int(net.level_crossing.sum())}
    (OUT / "network_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("network:", info)
    for row in sweep:
        print("  ", row)


def step_routes(cfg: dict, force: bool) -> None:
    """信号なしで行き来できる範囲と、その中の候補のルート(GPX)、地図。"""
    from nosignal import network as nw
    from nosignal.maps import draw_components, draw_route
    from nosignal.routes import RouteInfo, write_gpx

    with open(OUT / "network.pkl", "rb") as f:
        net = pickle.load(f)
    wards = json.loads((OUT / "wards.geojson").read_text(encoding="utf-8"))
    info = RouteInfo(net, cfg["caution"]["major"])
    gpx_dir = OUT / "routes"
    gpx_dir.mkdir(exist_ok=True)
    for old in gpx_dir.glob("*"):
        old.unlink()
    r = cfg["signal"]["buffer_m"]
    signal_zone = nw.blocked_nodes(net, r)
    comp_rows, route_rows, saved = [], [], {}

    def save(key: str, title: str, path: list[int], blocked: np.ndarray, variant: str, kind: str) -> None:
        st = info.stats(path)
        way = st.pop("waypoints")
        by = st.pop("km_by_highway")
        names = st.pop("names")
        row = {"key": key, "variant": variant, "kind": kind, "title": title, **{k: round(v, 2) if isinstance(v, float) else v for k, v in st.items()},
               "signals": nw.signal_count(signal_zone, path),
               "start_lat": round(float(net.lat[path[0]]), 5), "start_lon": round(float(net.lon[path[0]]), 5),
               "end_lat": round(float(net.lat[path[-1]]), 5), "end_lon": round(float(net.lon[path[-1]]), 5),
               "km_by_highway": " ".join(f"{h}:{v:.1f}" for h, v in sorted(by.items(), key=lambda kv: -kv[1]) if v >= 0.05),
               "names": " / ".join(names[:15])}
        route_rows.append(row)
        desc = (f"{title}。{st['length_km']:.1f} km、信号 {row['signals']} か所、踏切 {st['level_crossings']}、"
                f"信号のない交差点で幹線に触れる {st['major_touches']} 回。道路データ © OpenStreetMap contributors (ODbL)。走る前に現地の標識と規制を確かめること。")
        write_gpx(gpx_dir / f"{key}.gpx", title, net.lon[path], net.lat[path], desc, way)
        saved[key] = (path, way, title, row)

    comps = {}
    for name, var in cfg["variants"].items():
        blocked = signal_zone | nw.nodes_on(net, var["avoid_major"])
        keep = nw.edge_mask(net, blocked)
        lab, length = nw.components(net, keep)
        comps[name] = (lab, keep)
        graph = nw.directed_graph(net, keep)
        for c in range(cfg["routes"]["n_components"]):
            nodes = np.flatnonzero(lab == c)
            comp_rows.append({"variant": name, "rank": c + 1, "road_km": round(float(length[c] / 1e3), 1), "nodes": int(len(nodes)),
                              "center_lat": round(float(net.lat[nodes].mean()), 4), "center_lon": round(float(net.lon[nodes].mean()), 4),
                              "span_km": round(float(np.hypot(np.ptp(net.x[nodes]), np.ptp(net.y[nodes])) / 1e3), 1)})
            if c >= cfg["routes"]["n_route_components"]:
                continue
            u, v = nw.farthest_pair_straight(net, nodes)
            path, _ = nw.shortest(graph, u, v)
            save(f"{name}_{c + 1:02d}_far", f"{var['label']}・範囲 {c + 1}・直線でいちばん遠い 2 点", path, blocked, name, "far")
            path, _ = nw.farthest_route(net, graph, nodes)
            save(f"{name}_{c + 1:02d}_long", f"{var['label']}・範囲 {c + 1}・道のりがいちばん長い 2 点", path, blocked, name, "long")
        draw_components(net, wards, lab, keep, OUT / f"map_components_{name}.png", f"信号なしで行き来できる範囲({var['label']}、信号から {r:.0f} m 以内を除く)")

    # 23 区を端から端まで: 信号の数をまず最小にしたルート(信号なしの範囲を、少ない信号でつなぐ)
    lab0 = comps["loose"][0]
    pool = np.flatnonzero((lab0 >= 0) & (lab0 < cfg["routes"]["n_components"]))
    ends = {"south_north": (pool[np.argmin(net.y[pool])], pool[np.argmax(net.y[pool])], "23 区を南から北へ(信号が最少)"),
            "west_east": (pool[np.argmin(net.x[pool])], pool[np.argmax(net.x[pool])], "23 区を西から東へ(信号が最少)")}
    for key, (u, v, title) in ends.items():
        path = nw.fewest_signals(net, signal_zone, int(u), int(v), cfg["routes"]["signal_penalty_m"])
        if path:
            save(f"cross_{key}", title, path, signal_zone, "cross", "fewest_signals")

    write_csv(OUT / "components.csv", comp_rows)
    write_csv(OUT / "routes.csv", route_rows)
    for key, (path, way, title, row) in saved.items():
        lab, keep = comps.get(row["variant"], comps["loose"])
        draw_route(net, wards, keep, path, way, OUT / "routes" / f"{key}.png",
                   f"{title}\n{row['length_km']:.1f} km(直線 {row['straight_km']:.1f} km)、信号 {row['signals']}、踏切 {row['level_crossings']}、幹線 {row['major_touches']} 回")
    with open(OUT / "routes.pkl", "wb") as f:
        pickle.dump({k: v[0] for k, v in saved.items()}, f)
    print(f"routes: {len(route_rows)} 本 → {gpx_dir}")
    for row in route_rows:
        print(f"  {row['key']:22s} {row['length_km']:6.1f} km  直線 {row['straight_km']:5.1f} km  信号 {row['signals']:2d}  踏切 {row['level_crossings']:2d}  "
              f"幹線 {row['major_touches']:2d} 回  曲がり {row['turns']:3d}")


def step_loops(cfg: dict, force: bool) -> None:
    """周回ルート(幹線の平面横断も避ける決め方)。範囲ごとに 1 本。"""
    from scipy.spatial import cKDTree

    from nosignal import network as nw
    from nosignal.maps import draw_route
    from nosignal.routes import RouteInfo, write_gpx

    with open(OUT / "network.pkl", "rb") as f:
        net = pickle.load(f)
    wards = json.loads((OUT / "wards.geojson").read_text(encoding="utf-8"))
    lc = cfg["loops"]
    var = cfg["variants"][lc["variant"]]
    info = RouteInfo(net, cfg["caution"]["major"])
    signal_zone = nw.blocked_nodes(net, cfg["signal"]["buffer_m"])
    blocked = signal_zone | nw.nodes_on(net, var["avoid_major"])
    lab, length = nw.components(net, nw.edge_mask(net, blocked))      # 範囲は、走れる道だけで決める
    ride = nw.edge_mask(net, blocked)
    free = nw.edge_mask(net, blocked, walk=lc["walk_links"])           # 周回には、短い押し歩きの連絡路も使う
    xy = np.c_[net.x, net.y]
    weight = nw.quality_weight(net, lc["weight"])
    out_dir = OUT / "loops"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*"):
        old.unlink()
    rows, paths = [], {}
    for c in range(lc["n_components"]):
        nodes = np.flatnonzero(lab == c)
        # 押して歩く辺は、この範囲の走れる道のすぐそば(両端とも walk_near_m 以内)のものだけ使う
        d, _ = cKDTree(xy[nodes]).query(xy, distance_upper_bound=lc["walk_near_m"])
        close = np.isfinite(d)
        keep = ride | (free & net.ewalk & close[net.eu] & close[net.ev])
        path, turn_at = nw.loop_route(net, keep, nodes, weight, lc)
        if not path:
            continue
        st = info.stats(path)
        way, by, names = st.pop("waypoints"), st.pop("km_by_highway"), st.pop("names")
        wardname = ward_of(wards, float(net.lon[nodes].mean()), float(net.lat[nodes].mean()))
        key = f"loop_{c + 1:02d}"
        title = f"信号なしの周回 {c + 1}({wardname}のあたり)"
        row = {"key": key, "title": title, "area_road_km": round(float(length[c] / 1e3)),
               **{k: round(v, 2) if isinstance(v, float) else v for k, v in st.items()},
               "signals": nw.signal_count(signal_zone, path), "far_km": round(float(np.hypot(net.x[path] - net.x[path[0]], net.y[path] - net.y[path[0]]).max() / 1e3), 2),
               "start_lat": round(float(net.lat[path[0]]), 5), "start_lon": round(float(net.lon[path[0]]), 5),
               "km_by_highway": " ".join(f"{h}:{v:.1f}" for h, v in sorted(by.items(), key=lambda kv: -kv[1]) if v >= 0.05),
               "names": " / ".join(names[:20])}
        rows.append(row)
        paths[key] = path
        desc = (f"{title}。{st['length_km']:.1f} km、信号 {row['signals']} か所、踏切 {st['level_crossings']}。"
                "道路データ © OpenStreetMap contributors (ODbL)。走る前に現地の標識と規制を確かめること。")
        write_gpx(out_dir / f"{key}.gpx", title, net.lon[path], net.lat[path], desc, way)
        draw_route(net, wards, ride, path, way, out_dir / f"{key}.png",
                   f"{title}\n{st['length_km']:.1f} km(同じ道を 2 度通る {st['overlap_km']:.1f} km、押して歩く {st['walk_km'] * 1000:.0f} m)、信号 {row['signals']}、踏切 {st['level_crossings']}、"
                   f"幹線に触れる {st['major_touches']} 回、曲がり角 {st['turns']}")
    write_csv(OUT / "loops.csv", rows)
    with open(OUT / "loops.pkl", "wb") as f:
        pickle.dump(paths, f)
    print(f"loops: {len(rows)} 本 → {out_dir}")
    for r in rows:
        print(f"  {r['key']} {r['title']:28s} {r['length_km']:5.1f} km  最遠 {r['far_km']:4.1f} km  重なり {r['overlap_km']:4.1f} km  押し歩き {r['walk_km'] * 1000:4.0f} m  信号 {r['signals']}  "
              f"踏切 {r['level_crossings']:2d}  幹線 {r['major_touches']} 回  曲がり {r['turns']:3d}  車止め {r['barriers']}")


def step_arakawa(cfg: dict, force: bool) -> None:
    """各区の区役所から荒川の自転車道まで、信号がいちばん少ないルート(行きと帰り)。"""
    from scipy.spatial import cKDTree
    from shapely.geometry import Point, shape

    from nosignal import network as nw
    from nosignal.maps import draw_route, draw_signal_field
    from nosignal.routes import RouteInfo, write_gpx

    with open(OUT / "network.pkl", "rb") as f:
        net = pickle.load(f)
    wards = json.loads((OUT / "wards.geojson").read_text(encoding="utf-8"))
    halls = json.loads((OUT / "townhalls.json").read_text(encoding="utf-8"))
    ac = cfg["arakawa"]
    var = cfg["variants"][ac["variant"]]
    zone = nw.blocked_nodes(net, cfg["signal"]["buffer_m"])
    info = RouteInfo(net, cfg["caution"]["major"], zone)
    major = nw.nodes_on(net, var["avoid_major"])
    ride = nw.edge_mask(net, zone | major)
    lab, length = nw.components(net, ride)

    # 荒川の自転車道 = 信号なしの範囲のうち、自転車道がいちばん長い範囲の、自転車道の点
    cyc = (net.highway() == "cycleway") & ride & (lab[net.eu] == lab[net.ev]) & (lab[net.eu] >= 0)
    per = np.bincount(lab[net.eu[cyc]], weights=net.elen[cyc])
    river = int(np.argmax(per))
    sel = cyc & (lab[net.eu] == river)
    target = np.zeros(net.n, bool)
    target[net.eu[sel]] = True
    target[net.ev[sel]] = True
    print(f"arakawa: 目的地は範囲 {river + 1}(自転車道 {per[river] / 1e3:.1f} km、点 {int(target.sum())})")

    pen = float(ac["signal_penalty_m"])
    graph = nw.signal_cost_graph(net, zone, major & ~zone, nw.quality_weight(net, cfg["loops"]["weight"]), pen)
    tnodes = np.flatnonzero(target)
    river_graph = nw.directed_graph(net, ride & (lab[net.eu] == river) & (lab[net.ev] == river), nw.quality_weight(net, cfg["loops"]["weight"]))
    d_to, p_to = nw.reach(graph, tnodes, toward=True)
    d_from, p_from = nw.reach(graph, tnodes, toward=False)

    out_dir = OUT / "arakawa"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*"):
        old.unlink()
    (HERE / "routes" / "arakawa").mkdir(parents=True, exist_ok=True)
    usable = np.isfinite(d_to) & np.isfinite(d_from) & ~zone
    tree = cKDTree(np.c_[net.x[usable], net.y[usable]])
    idx = np.flatnonzero(usable)
    rows, drawn, starts, paths = [], [], [], {}
    palette = ["#2a9d3c", "#7fb800", "#e0a800", "#f07f1e", "#e0531f", "#c0241b", "#8c1010"]
    for k, name in enumerate(cfg["area"]["wards"], 1):
        poly = next(shape(f["geometry"]) for f in wards["features"] if f["properties"]["name"] == name)
        mine = [h for h in halls if poly.contains(Point(h["lon"], h["lat"]))]          # 同じ名前の区がほかの市にもあるので、区の中のものだけ
        hall = next((h for h in mine if h["name"] == f"{name}役所"), None) or next((h for h in mine if h["name"].startswith(f"{name}役所")), None)
        if hall is None:                                    # 区役所が見つからなければ、区の中の代表の点
            pt = poly.representative_point()
            hall, origin = {"lon": pt.x, "lat": pt.y}, "区の中の代表の点"
        else:
            origin = "区役所"
        hx, hy = nw.to_xy(np.array([hall["lon"]]), np.array([hall["lat"]]))
        dist, j = tree.query([hx[0], hy[0]])
        if not np.isfinite(dist) or dist > ac["snap_m"]:
            print(f"  {name}: 出発点が見つからない")
            continue
        node = int(idx[j])
        go, back = nw.trace(p_to, node, True), nw.trace(p_from, node, False)
        row = {"no": k, "ward": name, "origin": origin, "snap_m": round(float(dist))}
        for tag, path, label in (("to", go, "荒川へ"), ("from", back, "荒川から")):
            st = info.stats(path)
            way = st.pop("waypoints")
            sig = nw.signal_count(zone, path)
            row.update({f"{tag}_signals": sig, f"{tag}_km": round(st["length_km"], 1), f"{tag}_crossings": st["level_crossings"],
                        f"{tag}_turns": st["turns"], f"{tag}_major": st["major_touches"]})
            title = f"{name}役所 → 荒川の自転車道" if tag == "to" else f"荒川の自転車道 → {name}役所"
            desc = (f"{title}。{st['length_km']:.1f} km、信号 {sig} か所、踏切 {st['level_crossings']}。幹線は信号のある交差点でだけ横切る。"
                    "道路データ © OpenStreetMap contributors (ODbL)。走る前に現地の標識と規制を確かめること。")
            key = f"{k:02d}_{name}_{tag}"
            write_gpx(out_dir / f"{key}.gpx", title, net.lon[path], net.lat[path], desc, way)
            draw_route(net, wards, ride, path, way, out_dir / f"{key}.png",
                       f"{title}\n{st['length_km']:.1f} km、信号 {sig}、踏切 {st['level_crossings']}、曲がり角 {st['turns']}")
            paths[key] = path
        # 往復: 行き → 荒川の自転車道を走って帰りの出発点へ → 帰り(荒川の区間は信号なしの道だけ)
        link, _ = nw.shortest(river_graph, go[-1], back[0])
        if link:
            trip = go + link[1:] + back[1:]
            st = info.stats(trip)
            way = st.pop("waypoints")
            sig = nw.signal_count(zone, trip)
            row.update({"round_km": round(st["length_km"], 1), "round_signals": sig, "river_km": round(float(net.elen[[info.key[(a, b)] for a, b in zip(link[:-1], link[1:])]].sum() / 1e3), 1)})
            title = f"{name}役所から荒川の自転車道へ行って戻る"
            desc = (f"{title}。{st['length_km']:.1f} km、信号 {sig} か所、踏切 {st['level_crossings']}。幹線は信号のある交差点でだけ横切る。"
                    "道路データ © OpenStreetMap contributors (ODbL)。走る前に現地の標識と規制を確かめること。")
            write_gpx(out_dir / f"{k:02d}_{name}_round.gpx", title, net.lon[trip], net.lat[trip], desc, way)
            write_gpx(HERE / "routes" / "arakawa" / f"{k:02d}_{name}_round.gpx", title, net.lon[trip], net.lat[trip], desc, way)   # 往復は git でも管理する
            draw_route(net, wards, ride, trip, way, out_dir / f"{k:02d}_{name}_round.png",
                       f"{title}\n{st['length_km']:.1f} km、信号 {sig}、踏切 {st['level_crossings']}、曲がり角 {st['turns']}")
            paths[f"{k:02d}_{name}_round"] = trip
        rows.append(row)
        drawn.append((go, palette[min(row["to_signals"], 6)]))
        starts.append((float(net.x[node]), float(net.y[node]), f"{name} {row['to_signals']}"))
    write_csv(OUT / "arakawa.csv", rows)
    with open(OUT / "arakawa.pkl", "wb") as f:
        pickle.dump(paths, f)
    count = np.floor(d_to / pen)
    np.save(OUT / "arakawa_signals_to.npy", count)
    draw_signal_field(net, wards, count, [(p, "#1c2530") for p, _ in drawn], starts, target, OUT / "map_arakawa.png",
                      "荒川の自転車道まで、信号いくつで行けるか(各区役所からのルートつき。数字は信号の数)")
    for r in rows:
        print(f"  {r['no']:2d} {r['ward']:5s} 行き 信号 {r['to_signals']:2d} {r['to_km']:5.1f} km 踏切 {r['to_crossings']:2d} 曲がり {r['to_turns']:3d} | "
              f"帰り 信号 {r['from_signals']:2d} {r['from_km']:5.1f} km | 往復 {r.get('round_km', 0):5.1f} km 信号 {r.get('round_signals', -1):2d}(荒川 {r.get('river_km', 0):4.1f} km)")


def step_course(cfg: dict, force: bool) -> None:
    """実際に走るコース: 区役所 → 荒川の自転車道 →(下流へ走って折り返す)→ 区役所。GPX・地図・通過点の表。"""
    from scipy.sparse.csgraph import dijkstra

    from nosignal import network as nw
    from nosignal.maps import draw_route
    from nosignal.routes import RouteInfo, write_gpx

    with open(OUT / "network.pkl", "rb") as f:
        net = pickle.load(f)
    with open(OUT / "arakawa.pkl", "rb") as f:
        saved = pickle.load(f)
    wards = json.loads((OUT / "wards.geojson").read_text(encoding="utf-8"))
    name = cfg["course"]["ward"]
    no = cfg["area"]["wards"].index(name) + 1
    go, back = saved[f"{no:02d}_{name}_to"], saved[f"{no:02d}_{name}_from"]
    var = cfg["variants"][cfg["arakawa"]["variant"]]
    zone = nw.blocked_nodes(net, cfg["signal"]["buffer_m"])
    info = RouteInfo(net, cfg["caution"]["major"], zone)
    ride = nw.edge_mask(net, zone | nw.nodes_on(net, var["avoid_major"]))
    lab, _ = nw.components(net, ride)
    river = lab[go[-1]]
    in_river = ride & (lab[net.eu] == river) & (lab[net.ev] == river)
    cyc = in_river & (net.highway() == "cycleway")
    on_cyc = np.zeros(net.n, bool)
    on_cyc[net.eu[cyc]] = True
    on_cyc[net.ev[cyc]] = True
    graph = nw.directed_graph(net, in_river, nw.quality_weight(net, cfg["loops"]["weight"]))
    plain = nw.directed_graph(net, in_river)
    dist = dijkstra(plain, directed=True, indices=go[-1])
    out_dir = OUT / "course"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*"):
        old.unlink()
    rows = []
    for km in cfg["course"]["river_km"]:
        if km > 0:                                           # 下流(東)の側で、道のりが km にいちばん近い自転車道の点で折り返す
            cand = np.flatnonzero(on_cyc & np.isfinite(dist) & (net.x > net.x[go[-1]]))
            turn = int(cand[np.argmin(np.abs(dist[cand] - km * 1000.0))])
            down, _ = nw.shortest(graph, go[-1], turn)
            up, _ = nw.shortest(graph, turn, back[0])
            trip = go + down[1:] + up[1:] + back[1:]
        else:
            link, _ = nw.shortest(graph, go[-1], back[0])
            trip = go + link[1:] + back[1:]
        st = info.stats(trip)
        way = st.pop("waypoints")
        sig = nw.signal_count(zone, trip)
        key = f"{name}_river{km:02d}km"
        title = f"{name}役所から荒川の自転車道へ(荒川を片道 {km} km)"
        desc = (f"{title}。{st['length_km']:.1f} km、信号 {sig} か所、踏切 {st['level_crossings']}。幹線は信号のある交差点でだけ横切る。"
                "道路データ © OpenStreetMap contributors (ODbL)。走る前に現地の標識と規制を確かめること。")
        write_gpx(out_dir / f"{key}.gpx", title, net.lon[trip], net.lat[trip], desc, way)
        if km == cfg["course"]["ride_km"]:                   # 実際に走るコースは、git で管理する場所にも置く
            (HERE / "routes").mkdir(exist_ok=True)
            write_gpx(HERE / "routes" / "suginami_arakawa_round.gpx", title, net.lon[trip], net.lat[trip], desc, way)
        draw_route(net, wards, ride, trip, way, out_dir / f"{key}.png",
                   f"{title}\n{st['length_km']:.1f} km、信号 {sig}、踏切 {st['level_crossings']}、曲がり角 {st['turns']}")
        # 通過点の表(出発からの距離の順)
        p = np.asarray(trip)
        along = np.r_[0.0, np.cumsum(np.hypot(np.diff(net.x[p]), np.diff(net.y[p])))] / 1e3
        cue, cursor = [], {}
        for lo, la, kind in way:                             # 同じ道を行きと帰りで通るので、種類ごとに道のりの順でたどって位置を決める
            start = cursor.get(kind, 0)
            i = start + int(np.argmin(np.hypot(net.lon[p[start:]] - lo, net.lat[p[start:]] - la) > 1e-9))
            cursor[kind] = i + 1
            cue.append({"km": round(float(along[i]), 2), "kind": kind, "lat": round(la, 6), "lon": round(lo, 6)})
        write_csv(out_dir / f"{key}_points.csv", sorted(cue, key=lambda c: c["km"]))
        by = st.pop("km_by_highway")
        st.pop("names")
        rows.append({"key": key, "river_km": km, "signals": sig, **{k: round(v, 2) if isinstance(v, float) else v for k, v in st.items()},
                     "km_by_highway": " ".join(f"{h}:{v:.1f}" for h, v in sorted(by.items(), key=lambda kv: -kv[1]) if v >= 0.05)})
        print(f"course: {key}  {st['length_km']:.1f} km  信号 {sig}  踏切 {st['level_crossings']}  曲がり角 {st['turns']}  信号のない準幹線 {st['major_touches']}  車止め {st['barriers']}")
    write_csv(OUT / "course.csv", rows)


def ward_of(wards: dict, lon: float, lat: float) -> str:
    """その点がある区の名前。"""
    from shapely.geometry import Point, shape

    pt = Point(lon, lat)
    best = min(wards["features"], key=lambda f: shape(f["geometry"]).distance(pt))
    return best["properties"]["name"]


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


STEPS = {"extract": step_extract, "network": step_network, "routes": step_routes, "loops": step_loops, "arakawa": step_arakawa, "course": step_course}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=list(STEPS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    for name, fn in STEPS.items():
        if args.step in (None, name):
            fn(cfg, args.force)


if __name__ == "__main__":
    main()
