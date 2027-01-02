"""OpenStreetMap の建物を、輪郭から押し出して 3D の形にする。

流れ:
    1. build_database … .osm.pbf から建物の輪郭とタグを抜き出し、ズーム 15 のタイルごとに引ける形(SQLite)で保存する。
    2. load_tile       … 1 タイルぶんの建物を読む。
    3. tile_mesh       … 高さを決めて押し出し、三角形の集まりにする。
    4. glb             … glTF(バイナリ)にする。

高さの決め方は、別のアプリ diorama_maker で確かめてある順に従う:
    height のタグ → building:levels × 3.0 m → 建物の種類ごとの既定値 → 種類が分からなければ面積から 6〜10 m。
日本の OpenStreetMap では高さや階数のタグが付いた建物は少なく、ほとんどの建物の高さは既定値(置き値)になる。

出典の表示: 「© OpenStreetMap contributors」(ODbL)。ここで作ったデータは配らない。
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import struct
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import shapely

from common.geo import terrain as tr

ATTRIBUTION = "地図データ © OpenStreetMap contributors(ODbL)"
ZOOM = 15                       # 建物をまとめるタイルのズーム(東京で 1 辺 約 1 km)
LEVEL_M = 3.0                   # 1 階の高さ [m](diorama_maker と同じ)
BELOW_M = 1.0                   # 壁を地面の下へ伸ばす長さ [m](斜面ですき間が見えないように)
KEEP_TAGS = ("building", "height", "building:levels", "min_height", "building:min_level", "roof:shape", "roof:levels", "building:colour", "roof:colour")

# 種類ごとの既定の高さ [m]。(a) は diorama_maker の値、(b) はここでの置き値。
TYPE_HEIGHT_M = {
    **dict.fromkeys(("house", "detached", "semidetached_house", "terrace", "bungalow", "residential"), 7.0),       # (a) 戸建て
    **dict.fromkeys(("apartments", "dormitory"), 12.0),                                                            # (a) 集合住宅
    **dict.fromkeys(("commercial", "office", "retail", "hotel"), 15.0),                                            # (a) 商業・事務所
    **dict.fromkeys(("garage", "garages", "shed", "carport", "hut", "roof"), 3.0),                                 # (a) 車庫・物置
    **dict.fromkeys(("industrial", "warehouse", "train_station", "supermarket"), 9.0),                             # (b)
    **dict.fromkeys(("school", "university", "college", "hospital", "public", "civic", "government"), 12.0),       # (b)
}


def _meters(text: str | None) -> float | None:
    """「12」「12.5 m」のような書き方を m の数にする。読めなければ None。"""
    if not text:
        return None
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*(m|メートル)?\s*$", text)
    return float(m.group(1)) if m else None


def building_height(tags: dict[str, str], area_m2: float) -> tuple[float, float, str]:
    """建物の (上端の高さ, 下端の高さ, 決め方) を返す。高さは地面から [m]。

    決め方は "height"(高さのタグ)・"levels"(階数 × 3 m)・"type"(種類の既定値)・"area"(面積から 6〜10 m)。
    """
    base = _meters(tags.get("min_height"))
    if base is None:
        low = _meters(tags.get("building:min_level"))
        base = low * LEVEL_M if low else 0.0
    base = max(base, 0.0)
    top, how = _meters(tags.get("height")), "height"
    if top is None or top <= 0:
        levels = _meters(tags.get("building:levels"))
        if levels and levels > 0:
            top, how = levels * LEVEL_M, "levels"
        elif tags.get("building") in TYPE_HEIGHT_M:
            top, how = TYPE_HEIGHT_M[tags["building"]], "type"
        else:
            # 種類が分からない建物は、広いほど高いと置く(80 m² 以下で 6 m、1,000 m² 以上で 10 m。あいだは面積の対数で直線)
            t = (math.log(max(area_m2, 1.0)) - math.log(80.0)) / (math.log(1000.0) - math.log(80.0))
            top, how = 6.0 + 4.0 * min(max(t, 0.0), 1.0), "area"
    if top <= base + 0.5:
        base = 0.0 if top <= 0.5 else min(base, top - 0.5)
    return float(top), float(base), how


def build_database(pbf: Path, db: Path, bbox: tuple[float, float, float, float] | None = None,
                   admin_levels: tuple[str, ...] = ("7", "8"), report: Callable[[str], None] = print) -> dict:
    """.osm.pbf から建物と市区町村の境界を抜き出し、SQLite に保存する。bbox(西, 南, 東, 北)を与えると、その中の建物だけ。

    建物は、輪郭の代表点が入るズーム 15 のタイルに割り当てる。返すのは件数の集計。
    """
    import osmium

    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript("CREATE TABLE buildings (tx INTEGER, ty INTEGER, id INTEGER, tags TEXT, wkb BLOB);"
                      "CREATE TABLE boundaries (name TEXT, level TEXT, wkb BLOB);"
                      "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);")
    factory = osmium.geom.WKBFactory()
    stats = {"buildings": 0, "with_height": 0, "with_levels": 0, "broken": 0, "boundaries": 0}
    rows: list[tuple] = []

    def flush() -> None:
        con.executemany("INSERT INTO buildings VALUES (?, ?, ?, ?, ?)", rows)
        con.commit()
        rows.clear()

    key = osmium.filter.KeyFilter("building")
    for obj in osmium.FileProcessor(str(pbf)).with_areas(key).with_filter(key):
        if not obj.is_area():
            continue
        try:
            wkb = bytes.fromhex(factory.create_multipolygon(obj))
            geom = shapely.from_wkb(wkb)
            p = geom.representative_point()
        except Exception:                                        # 輪郭が閉じていない、など
            stats["broken"] += 1
            continue
        if bbox is not None and not (bbox[0] <= p.x <= bbox[2] and bbox[1] <= p.y <= bbox[3]):
            continue
        tags = {k: obj.tags[k] for k in KEEP_TAGS if k in obj.tags}
        if tags.get("building") == "no":
            continue
        fx, fy = tr.lonlat_to_tile(p.x, p.y, ZOOM)
        rows.append((int(fx), int(fy), obj.orig_id() * (1 if obj.from_way() else -1), json.dumps(tags, ensure_ascii=False), wkb))
        stats["buildings"] += 1
        stats["with_height"] += "height" in tags
        stats["with_levels"] += "building:levels" in tags
        if len(rows) >= 50000:
            flush()
            report(f"  建物 {stats['buildings']:,}")
    flush()
    con.execute("CREATE INDEX buildings_tile ON buildings (tx, ty)")

    for level in admin_levels:
        flt = osmium.filter.TagFilter(("admin_level", level))
        for obj in osmium.FileProcessor(str(pbf)).with_areas(flt).with_filter(flt):
            if not obj.is_area() or obj.tags.get("boundary") != "administrative" or "name" not in obj.tags:
                continue
            try:
                wkb = bytes.fromhex(factory.create_multipolygon(obj))
            except Exception:
                continue
            con.execute("INSERT INTO boundaries VALUES (?, ?, ?)", (obj.tags["name"], level, wkb))
            stats["boundaries"] += 1
    header = osmium.io.Reader(str(pbf)).header()
    meta = {"source": Path(pbf).name, "osm_timestamp": header.get("osmosis_replication_timestamp") or "", "bbox": json.dumps(bbox), **{k: str(v) for k, v in stats.items()}}
    con.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))
    con.commit()
    con.close()
    tmp.replace(db)
    return stats


def load_tile(db: Path, x: int, y: int) -> list[tuple[int, dict, shapely.Geometry]]:
    """ズーム 15 のタイル (x, y) に割り当てた建物を、(id, タグ, 輪郭) の並びで返す。"""
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        got = con.execute("SELECT id, tags, wkb FROM buildings WHERE tx = ? AND ty = ? ORDER BY id", (x, y)).fetchall()
    finally:
        con.close()
    return [(i, json.loads(t), shapely.from_wkb(w)) for i, t, w in got]


def load_boundaries(db: Path, name: str) -> list[shapely.Geometry]:
    """名前の合う市区町村の境界(同じ名前が複数あれば全部)。"""
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        got = con.execute("SELECT wkb FROM boundaries WHERE name = ?", (name,)).fetchall()
    finally:
        con.close()
    return [shapely.from_wkb(w) for (w,) in got]


def local_scale(lat: float) -> tuple[float, float]:
    """緯度 lat のまわりで、経度 1 度・緯度 1 度が何 m か(GRS80 の楕円体)。"""
    a, f = 6378137.0, 1 / 298.257222101
    e2 = f * (2 - f)
    s = math.sin(math.radians(lat))
    w = math.sqrt(1 - e2 * s * s)
    return math.radians(1) * a / w * math.cos(math.radians(lat)), math.radians(1) * a * (1 - e2) / w**3


def _wall_color(ident: int) -> np.ndarray:
    """壁の色。建物ごとに、明るい灰色〜生成りのあいだで少しずつ変える(id から決めるので毎回同じ)。"""
    h = (ident * 2654435761) & 0xFFFFFFFF
    tone = 0.80 + 0.14 * ((h & 0xFF) / 255.0)
    warm = 0.03 * (((h >> 8) & 0xFF) / 255.0)
    return np.array([tone + warm, tone, tone - warm])


def colors_from_roof(roof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """空中写真から拾った屋根の色(0〜1)から、(壁の色, 屋根の色) を決める。

    写真の色は暗く沈みがちなので屋根は少し明るくし、壁は明るい灰色に屋根の色味を 3 割だけ混ぜる(置き方)。
    """
    roof = np.clip(roof * 1.12 + 0.03, 0.0, 1.0)
    grey = float(roof.mean())
    wall = 0.7 * np.full(3, 0.62 + 0.3 * grey) + 0.3 * np.clip(roof + 0.25, 0.0, 1.0)
    return np.clip(wall, 0.0, 1.0), roof


def tile_mesh(buildings: Iterable[tuple[int, dict, shapely.Geometry]], origin: tuple[float, float],
              ground: Callable[[np.ndarray, np.ndarray], np.ndarray],
              roof_color: Callable[[shapely.Polygon], np.ndarray | None] | None = None) -> dict[str, np.ndarray] | None:
    """建物を押し出した形を返す。建物が 1 つも無ければ None。

    origin は形の原点の (経度, 緯度)。ground(lon, lat) は地面の高さ [m] を返す関数。
    返す座標は、原点から東へ x・北へ y・上へ z [m](z は ground と同じ基準の高さ)。
    底は輪郭の点のうちいちばん低い地面に合わせ、壁はその 1 m 下まで伸ばす。屋根は平ら。
    roof_color(経度・緯度の輪郭) が色(0〜1 の RGB)を返せば、屋根をその色にし、壁の色もそこから決める。
    "uv" は壁の模様を描くための座標で、(壁に沿った長さ [m], 建物の底からの高さ [m])。屋根では (−1, −1)。
    """
    kx, ky = local_scale(origin[1])
    pos, nrm, col, uvs, idx, count = [], [], [], [], [], 0
    for ident, tags, geom in buildings:
        for poly in getattr(geom, "geoms", [geom]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            source = poly
            poly = shapely.transform(poly, lambda c: np.column_stack([(c[:, 0] - origin[0]) * kx, (c[:, 1] - origin[1]) * ky]))
            if not poly.is_valid:
                poly = shapely.make_valid(poly)
                if poly.geom_type != "Polygon":
                    continue
            if poly.area < 1.0:
                continue
            poly = shapely.geometry.polygon.orient(poly)                    # 外周を反時計回りに
            ext = np.asarray(poly.exterior.coords)
            base = float(np.min(ground(ext[:, 0] / kx + origin[0], ext[:, 1] / ky + origin[1])))
            top, low, _ = building_height(tags, poly.area)
            z1, z0 = base + top, base + low - (BELOW_M if low == 0.0 else 0.0)
            wall = _wall_color(ident)
            roof = wall * 0.82
            seen = roof_color(source) if roof_color is not None else None
            if seen is not None:
                wall, roof = colors_from_roof(np.asarray(seen, float))
            floor = base + low
            # 屋根(と、浮いた建物の底は省く)
            tris = shapely.constrained_delaunay_triangles(poly)
            tri = np.array([np.asarray(t.exterior.coords)[:3] for t in tris.geoms if not t.is_empty]).reshape(-1, 2)
            if len(tri) == 0:
                continue
            a, b, c = tri[0::3], tri[1::3], tri[2::3]
            flip = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
            tri[1::3], tri[2::3] = np.where(flip[:, None], c, b), np.where(flip[:, None], b, c)
            pos.append(np.column_stack([tri, np.full(len(tri), z1)]))
            nrm.append(np.tile([0.0, 0.0, 1.0], (len(tri), 1)))
            col.append(np.tile(roof, (len(tri), 1)))
            uvs.append(np.full((len(tri), 2), -1.0))
            idx.append(count + np.arange(len(tri)))
            count += len(tri)
            # 壁。下の縁は少し暗くする(足もとの陰の代わり)
            for ring in [poly.exterior, *poly.interiors]:
                r = np.asarray(ring.coords)
                p, q = r[:-1], r[1:]
                d = q - p
                length = np.hypot(d[:, 0], d[:, 1])
                keep = length > 1e-6
                p, q, d, length = p[keep], q[keep], d[keep], length[keep]
                n = len(p)
                if n == 0:
                    continue
                normal = np.column_stack([d[:, 1] / length, -d[:, 0] / length, np.zeros(n)])
                quad = np.empty((n, 4, 3))
                quad[:, 0, :2], quad[:, 1, :2], quad[:, 2, :2], quad[:, 3, :2] = p, q, q, p
                quad[:, 0, 2] = quad[:, 1, 2] = z0
                quad[:, 2, 2] = quad[:, 3, 2] = z1
                shade = np.array([0.72, 0.72, 1.0, 1.0])
                along = np.concatenate([[0.0], np.cumsum(length)])
                uv = np.empty((n, 4, 2))
                uv[:, 0, 0] = uv[:, 3, 0] = along[:-1]
                uv[:, 1, 0] = uv[:, 2, 0] = along[1:]
                uv[:, 0, 1] = uv[:, 1, 1] = z0 - floor
                uv[:, 2, 1] = uv[:, 3, 1] = z1 - floor
                uvs.append(uv.reshape(-1, 2))
                pos.append(quad.reshape(-1, 3))
                nrm.append(np.repeat(normal, 4, axis=0))
                col.append((wall[None, None, :] * shade[None, :, None]).repeat(n, axis=0).reshape(-1, 3))
                k = count + 4 * np.arange(n)[:, None]
                idx.append((k + np.array([0, 1, 2, 0, 2, 3])[None, :]).ravel())
                count += 4 * n
    if count == 0:
        return None
    return {"position": np.concatenate(pos).astype(np.float32), "normal": np.concatenate(nrm).astype(np.float32),
            "uv": np.concatenate(uvs).astype(np.float32),
            "color": np.clip(np.concatenate(col) * 255.0, 0, 255).astype(np.uint8), "index": np.concatenate(idx).astype(np.uint32)}


def glb(mesh: dict[str, np.ndarray]) -> bytes:
    """tile_mesh の形を glTF 2.0(バイナリ)にする。glTF は上が +Y なので、(東, 北, 上) → (x, y, z) = (東, 上, −北) に置き換える。"""
    p = mesh["position"]
    position = np.column_stack([p[:, 0], p[:, 2], -p[:, 1]]).astype("<f4")
    n = mesh["normal"]
    normal = np.column_stack([n[:, 0], n[:, 2], -n[:, 1]]).astype("<f4")
    color = np.column_stack([mesh["color"], np.full(len(p), 255, np.uint8)])
    index = mesh["index"].astype("<u4")
    has_uv = "uv" in mesh                                        # 壁の模様の座標(無い形もある)
    chunks = [position.tobytes(), normal.tobytes(), color.tobytes(), index.tobytes()] + ([mesh["uv"].astype("<f4").tobytes()] if has_uv else [])
    views, offset = [], 0
    for data, target in zip(chunks, (34962, 34962, 34962, 34963, 34962)):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        offset += len(data)                                       # どれも 4 バイトの倍数
    doc = {
        "asset": {"version": "2.0", "generator": "world_simulator geo3d"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2, **({"TEXCOORD_0": 4} if has_uv else {})}, "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 1.0}}],
        "buffers": [{"byteLength": offset}], "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(p), "type": "VEC3", "min": position.min(axis=0).tolist(), "max": position.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(p), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5121, "count": len(p), "type": "VEC4", "normalized": True},
            {"bufferView": 3, "componentType": 5125, "count": len(index), "type": "SCALAR"},
            *([{"bufferView": 4, "componentType": 5126, "count": len(p), "type": "VEC2"}] if has_uv else []),
        ],
    }
    text = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary = b"".join(chunks)
    total = 12 + 8 + len(text) + 8 + len(binary)
    return b"".join([struct.pack("<4sII", b"glTF", 2, total), struct.pack("<I4s", len(text), b"JSON"), text, struct.pack("<I4s", len(binary), b"BIN\x00"), binary])
