"""OpenStreetMap の切り出し(.osm.pbf)から、東京 23 区の道路・信号・区の境界を取り出す。

出力(outputs/):
    wards.geojson      23 区の境界(多角形)
    osm_extract.npz    道路の点(id・経度・緯度)と、信号・踏切などの点
    osm_ways.json      道路(way)ごとの点の並びとタグ

pbf を読むのは重い(数分)ので、ここで一度だけ行い、あとの計算はこの出力を読む。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import osmium
import shapely
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

# 道路(way)から残すタグ
WAY_TAGS = ("highway", "name", "ref", "oneway", "oneway:bicycle", "cycleway", "cycleway:left", "cycleway:right", "cycleway:both",
            "bicycle", "access", "vehicle", "motor_road", "service", "area", "junction", "layer", "bridge", "tunnel", "surface",
            "foot", "lanes", "maxspeed", "motor_vehicle", "width", "smoothness", "indoor", "covered", "level")
# 点(node)から残すタグ
NODE_TAGS = ("highway", "crossing", "crossing:signals", "railway", "barrier", "traffic_signals", "traffic_signals:direction", "bicycle")


def read_wards(pbf: Path, admin_level: str, names: list[str]) -> dict[str, shapely.Geometry]:
    """区の境界(多角形)を名前ごとに返す。"""
    want, out = set(names), {}
    level = osmium.filter.TagFilter(("admin_level", admin_level))
    fp = (osmium.FileProcessor(str(pbf)).with_areas(level)
          .with_filter(osmium.filter.TagFilter(("admin_level", admin_level)))
          .with_filter(osmium.filter.GeoInterfaceFilter(tags=["name", "boundary", "admin_level"])))
    for obj in fp:
        if not obj.is_area():
            continue
        props = obj.__geo_interface__["properties"]
        if props.get("boundary") != "administrative" or props.get("name") not in want:
            continue
        geom = shape(obj.__geo_interface__["geometry"])
        name = props["name"]
        out[name] = unary_union([out[name], geom]) if name in out else geom
    return out


def read_roads(pbf: Path, bbox: list[float]) -> tuple[list[dict], dict[int, tuple[float, float]], list[dict], list[dict]]:
    """bbox にかかる道路(highway のタグが付いた way)と、その点、信号などの点、役所(amenity=townhall)の位置を返す。"""
    west, south, east, north = bbox
    ways: list[dict] = []
    coords: dict[int, tuple[float, float]] = {}
    feats: list[dict] = []
    halls: list[dict] = []

    def inside(lon: float, lat: float) -> bool:
        return west <= lon <= east and south <= lat <= north

    fp = osmium.FileProcessor(str(pbf)).with_locations()
    for obj in fp:
        if obj.is_node():
            if not obj.tags:
                continue
            lon, lat = obj.location.lon, obj.location.lat
            if not inside(lon, lat):
                continue
            if obj.tags.get("amenity") == "townhall":
                halls.append({"name": obj.tags.get("name", ""), "lon": lon, "lat": lat})
            tags = {k: obj.tags[k] for k in NODE_TAGS if k in obj.tags}
            if tags.get("highway") in ("traffic_signals", "stop", "give_way", "crossing") or "crossing" in tags \
                    or tags.get("railway") in ("level_crossing", "crossing") or "barrier" in tags:
                feats.append({"id": obj.id, "lon": lon, "lat": lat, "tags": tags})
        elif obj.is_way():
            if obj.tags.get("amenity") == "townhall":          # 建物の輪郭で描かれた役所は、輪郭の点の平均を位置とする
                loc = [(n.location.lon, n.location.lat) for n in obj.nodes if n.location.valid()]
                if loc and inside(*loc[0]):
                    halls.append({"name": obj.tags.get("name", ""), "lon": sum(p[0] for p in loc) / len(loc), "lat": sum(p[1] for p in loc) / len(loc)})
            if "highway" not in obj.tags:
                continue
            pts = [(n.ref, n.location.lon, n.location.lat) for n in obj.nodes if n.location.valid()]
            if len(pts) < 2 or not any(inside(lon, lat) for _, lon, lat in pts):
                continue
            for ref, lon, lat in pts:
                coords[ref] = (lon, lat)
            ways.append({"id": obj.id, "nodes": [p[0] for p in pts], "tags": {k: obj.tags[k] for k in WAY_TAGS if k in obj.tags}})
    return ways, coords, feats, halls


def extract(pbf: Path, cfg: dict, out: Path) -> dict:
    """pbf から 23 区の道路のデータを取り出して out に書く。件数を返す。"""
    out.mkdir(parents=True, exist_ok=True)
    wards = read_wards(pbf, cfg["area"]["admin_level"], cfg["area"]["wards"])
    missing = [n for n in cfg["area"]["wards"] if n not in wards]
    if missing:
        raise RuntimeError(f"区の境界が見つからない: {missing}")
    gj = {"type": "FeatureCollection",
          "features": [{"type": "Feature", "properties": {"name": n}, "geometry": mapping(g)} for n, g in wards.items()]}
    (out / "wards.geojson").write_text(json.dumps(gj, ensure_ascii=False), encoding="utf-8")

    ways, coords, feats, halls = read_roads(pbf, cfg["area"]["bbox"])
    (out / "townhalls.json").write_text(json.dumps(halls, ensure_ascii=False, indent=1), encoding="utf-8")
    ids = np.fromiter(coords.keys(), dtype=np.int64, count=len(coords))
    lonlat = np.array([coords[i] for i in ids], dtype=np.float64)
    np.savez_compressed(out / "osm_extract.npz", node_id=ids, lon=lonlat[:, 0], lat=lonlat[:, 1])
    (out / "osm_ways.json").write_text(json.dumps({"ways": ways, "features": feats}, ensure_ascii=False), encoding="utf-8")
    header = osmium.io.Reader(str(pbf)).header()
    info = {"ways": len(ways), "nodes": len(ids), "features": len(feats), "wards": len(wards),
            "osm_timestamp": header.get("osmosis_replication_timestamp") or header.get("timestamp") or ""}
    (out / "extract_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info
