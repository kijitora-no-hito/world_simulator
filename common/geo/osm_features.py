"""OpenStreetMap の、建物以外の地物(緑地・水面・木・道路・線路など)を .osm.pbf から抜き出して、タイルごとに引けるようにする。

建物(osm_buildings)とは別のファイル(SQLite)に置く。地物はズーム 15 のタイルの範囲(少し広め)で切ってから、
かかるタイルの全部に入れる(大きな森や長い道でも、1 タイルぶんを読むだけで済むように)。

種類(kind):
    green … 緑地の面(森・公園・草地など)      water … 水面の面
    tree  … 1 本の木(点)                     line  … 線(道路・線路・水路・並木・生け垣)

出典の表示: 「© OpenStreetMap contributors」(ODbL)。ここで作ったデータは配らない。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

import shapely

from common.geo import terrain as tr

ZOOM = 15
MARGIN_DEG = 0.0004                 # タイルの外へ広げて切る幅(約 40 m。縁の木や道幅のため)

GREEN = {"landuse": {"forest", "cemetery", "orchard", "grass", "meadow", "farmland", "village_green", "recreation_ground", "vineyard",
                     "allotments", "greenfield", "farmyard"},
         "natural": {"wood", "scrub", "heath", "grassland"},
         "leisure": {"park", "garden", "pitch", "golf_course"}}
WATER = {"natural": {"water"}, "waterway": {"riverbank"}, "landuse": {"reservoir", "basin"}}
LINE_KEYS = ("highway", "railway", "waterway")
KEEP_TAGS = ("landuse", "natural", "leisure", "waterway", "highway", "railway", "barrier", "leaf_type", "width", "lanes", "bridge", "tunnel",
             "layer", "covered", "location", "level", "tracks", "oneway", "electrified", "gauge", "highspeed", "bridge:structure",
             "height", "diameter_crown", "genus", "species", "taxon", "species:ja", "building", "public_transport", "embankment", "cutting")


def _matches(tags, table: dict[str, set[str]]) -> bool:
    return any(tags.get(k) in v for k, v in table.items())


def _tiles(bounds: tuple[float, float, float, float]) -> list[tuple[int, int]]:
    """範囲(西, 南, 東, 北)にかかるズーム 15 のタイル。"""
    x0, y0 = tr.lonlat_to_tile(bounds[0], bounds[3], ZOOM)
    x1, y1 = tr.lonlat_to_tile(bounds[2], bounds[1], ZOOM)
    return [(x, y) for x in range(int(x0), int(x1) + 1) for y in range(int(y0), int(y1) + 1)]


def tile_bounds(x: int, y: int, margin: float = MARGIN_DEG) -> tuple[float, float, float, float]:
    """ズーム 15 のタイルの範囲(西, 南, 東, 北)を、margin 度だけ広げたもの。"""
    w, n = tr.tile_to_lonlat(x, y, ZOOM)
    e, s = tr.tile_to_lonlat(x + 1, y + 1, ZOOM)
    return w - margin, s - margin, e + margin, n + margin


def build_database(pbf: Path, db: Path, bbox: tuple[float, float, float, float] | None = None,
                   report: Callable[[str], None] = print) -> dict:
    """.osm.pbf から地物を抜き出して SQLite に保存する。bbox(西, 南, 東, 北)を与えると、それにかかる地物だけ。返すのは件数。"""
    import osmium

    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript("CREATE TABLE features (tx INTEGER, ty INTEGER, kind TEXT, id INTEGER, tags TEXT, wkb BLOB);"
                      "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);")
    factory = osmium.geom.WKBFactory()
    stats = {"green": 0, "water": 0, "tree": 0, "line": 0, "rows": 0, "broken": 0}
    rows: list[tuple] = []

    def add(kind: str, ident: int, tags, geom) -> None:
        b = geom.bounds
        if bbox is not None and (b[2] < bbox[0] or b[0] > bbox[2] or b[3] < bbox[1] or b[1] > bbox[3]):
            return
        text = json.dumps({k: tags[k] for k in KEEP_TAGS if k in tags}, ensure_ascii=False)
        stats[kind] += 1
        tiles = _tiles(b)
        for x, y in tiles:
            part = geom if len(tiles) == 1 else shapely.clip_by_rect(geom, *tile_bounds(x, y))
            if part.is_empty:
                continue
            rows.append((x, y, kind, ident, text, shapely.to_wkb(part)))
        if len(rows) >= 50000:
            flush()

    def flush() -> None:
        stats["rows"] += len(rows)
        con.executemany("INSERT INTO features VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.commit()
        rows.clear()
        report(f"  緑地 {stats['green']:,}  水面 {stats['water']:,}  木 {stats['tree']:,}  線 {stats['line']:,}")

    keys = osmium.filter.KeyFilter("landuse", "natural", "leisure", "waterway", "highway", "railway", "barrier")
    for obj in osmium.FileProcessor(str(pbf)).with_locations().with_areas(keys).with_filter(keys):
        tags = obj.tags
        try:
            if obj.is_node():
                if tags.get("natural") == "tree":
                    add("tree", obj.id, tags, shapely.Point(obj.location.lon, obj.location.lat))
            elif obj.is_way():
                line = any(k in tags for k in LINE_KEYS) or tags.get("natural") == "tree_row" or tags.get("barrier") == "hedge"
                if line and not _matches(tags, WATER) and tags.get("area") != "yes":
                    add("line", obj.id, tags, shapely.from_wkb(bytes.fromhex(factory.create_linestring(obj))))
            elif obj.is_area():
                kind = "water" if _matches(tags, WATER) else "green" if _matches(tags, GREEN) else None
                if kind:
                    geom = shapely.from_wkb(bytes.fromhex(factory.create_multipolygon(obj)))
                    if not geom.is_valid:
                        geom = shapely.make_valid(geom)
                    add(kind, obj.orig_id() * (1 if obj.from_way() else -1), tags, geom)
        except Exception:                                        # 位置の無い点を含む線、閉じていない面など
            stats["broken"] += 1
    flush()
    con.execute("CREATE INDEX features_tile ON features (tx, ty, kind)")
    meta = {"source": Path(pbf).name, "bbox": json.dumps(bbox), **{k: str(v) for k, v in stats.items()}}
    con.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))
    con.commit()
    con.close()
    tmp.replace(db)
    return stats


def load_tile(db: Path, x: int, y: int, kinds: tuple[str, ...] = ("green", "water", "tree", "line")) -> dict[str, list[tuple[int, dict, shapely.Geometry]]]:
    """ズーム 15 のタイル (x, y) にかかる地物を、種類ごとに (id, タグ, 形) の並びで返す。"""
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        got = con.execute("SELECT kind, id, tags, wkb FROM features WHERE tx = ? AND ty = ? ORDER BY kind, id", (x, y)).fetchall()
    finally:
        con.close()
    out: dict[str, list] = {k: [] for k in kinds}
    for kind, ident, tags, wkb in got:
        if kind in out:
            out[kind].append((ident, json.loads(tags), shapely.from_wkb(wkb)))
    return out


def line_kind(tags: dict) -> str | None:
    """線の地物の種類: "road"・"foot"・"rail"・"water"・"tree_row"・"hedge"。描かないもの(計画中・ホームなど)は None。"""
    hw, rw = tags.get("highway"), tags.get("railway")
    if tags.get("natural") == "tree_row":
        return "tree_row"
    if tags.get("barrier") == "hedge":
        return "hedge"
    if hw:
        if hw in ("proposed", "construction", "platform", "elevator", "bus_stop", "rest_area", "services", "corridor", "razed", "abandoned"):
            return None
        return "foot" if hw in ("footway", "path", "cycleway", "steps", "track", "bridleway", "pedestrian") else "road"
    if rw:
        return "rail" if rw in ("rail", "light_rail", "narrow_gauge", "monorail", "subway", "tram", "funicular", "preserved") else None
    if tags.get("waterway") in ("river", "canal", "stream", "drain", "ditch"):
        return "water"
    return None


def _number(text: str | None) -> float | None:
    try:
        return float(str(text).split()[0].rstrip("m"))
    except (ValueError, IndexError):
        return None


ROAD_WIDTH_M = {"motorway": 16, "trunk": 16, "primary": 13, "secondary": 10, "tertiary": 8, "motorway_link": 7, "trunk_link": 7,
                "primary_link": 7, "secondary_link": 6, "tertiary_link": 6, "unclassified": 5, "residential": 5, "living_street": 4,
                "service": 3.5, "pedestrian": 5}
WATER_WIDTH_M = {"river": 15, "canal": 8, "stream": 3, "drain": 1.5, "ditch": 1.5}


def line_width(tags: dict) -> float:
    """線の地物の幅 [m]。width のタグ → 道路は lanes × 3.25 + 1.5 → 種類ごとの既定値(diorama_maker と同じ値)。"""
    kind = line_kind(tags)
    w = _number(tags.get("width"))
    if w is not None and 0.5 <= w <= 80:
        return w
    if kind == "road":
        lanes = _number(tags.get("lanes"))
        if lanes and lanes >= 1:
            return lanes * 3.25 + 1.5
        return float(ROAD_WIDTH_M.get(tags.get("highway"), 4))
    if kind == "foot":
        return 5.0 if tags.get("highway") == "pedestrian" else 2.0
    if kind == "rail":
        tracks = _number(tags.get("tracks"))
        return 9.0 if tracks and tracks >= 2 else 4.5
    if kind == "water":
        return float(WATER_WIDTH_M.get(tags.get("waterway"), 3))
    return 1.0


def is_underground(tags: dict) -> bool:
    """トンネル・地下の線(描かない)。"""
    layer, level = _number(tags.get("layer")), _number(tags.get("level"))
    return (tags.get("tunnel") not in (None, "no") or tags.get("covered") == "yes" or tags.get("location") == "underground"
            or (layer is not None and layer < 0) or (level is not None and level < 0))


def is_bridge(tags: dict) -> bool:
    return tags.get("bridge") not in (None, "no")
