r"""3D 地図を手元で見るためのサーバー。ブラウザ(CesiumJS)へ、手元に保存したデータを配る。

    ..\.venv\Scripts\python serve.py            # http://127.0.0.1:8137/ を開く
    ..\.venv\Scripts\python serve.py --offline  # 通信しない(保存済みのデータだけで描く。動画の書き出し用)
    ..\.venv\Scripts\python serve.py --host 0.0.0.0   # 同じ LAN のほかの機器からも開けるようにする(既定はこの PC の中だけ)

配るもの:
    /dem/{z}/{x}/{y}          地形。標高 + ジオイド高 [m] の 65×65 の格子(float32、北から南。両端の点はタイルの縁)
    /shade/{z}/{x}/{y}.png    地形の陰影(標高から計算した、半透明の白黒の画像)
    /img/{層}/{z}/{x}/{y}     地面の絵(国土地理院の地図タイル。層は config の imagery)
    /plateau/…                PLATEAU の建物(fetch_plateau.py で保存した 3D Tiles)
    /trees/15/{x}/{y}.glb     木(空中写真の緑と OpenStreetMap の緑地・木から置いたもの。無いタイルは 204)
    /osm/15/{x}/{y}.glb       OpenStreetMap の建物(build_osm.py で抜き出したものを押し出した形。無いタイルは 204)
    /layers.json              保存してある建物の一覧と、出典の表示

足りないタイルは国土地理院へ取りに行き、cache/ に保存する(2 回目からは通信しない)。同時に取りに行くのは 4 本まで。
"""

from __future__ import annotations

import argparse
import io
import json
import mimetypes
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import yaml

from common.geo import osm_buildings as ob
from common.geo import osm_features as of
from common.geo import vegetation as veg
from common.geo import plateau
from common.geo import terrain as tr
from common.geo.geoid import Geoid

HERE = Path(__file__).resolve().parent
CESIUM = HERE / "viewer" / "node_modules" / "cesium" / "Build" / "Cesium"
JAPAN = (122.0, 20.0, 154.0, 46.0)          # 地形と地面の絵を出す範囲(西, 南, 東, 北)
TREES_VERSION = 6                           # 木の置き方・形を変えたら上げる
OSM_VERSION = 2                             # 建物の形の作り方を変えたら上げる(保存した形を作り直す)
GRID = 65                                   # 画面へ渡す地形の格子の点の数(1 辺)。細かい起伏は、より細かいズームのタイルで出す


class Offline(RuntimeError):
    """--offline のときに、保存していないデータが要った。"""


class World:
    """手元のデータの出し入れ。"""

    def __init__(self, cfg: dict, offline: bool):
        self.cfg, self.offline = cfg, offline
        self.cache = HERE / cfg["cache"]
        tc = cfg["terrain"]
        self.layers = tuple(tc["layers"])
        self.lock = threading.Lock()
        self.net = threading.BoundedSemaphore(tc["connections"])      # 配信元へ同時に取りに行く数
        self.store = tr.TileStore(self.cache / "gsi", delay=tc["delay_s"], fetch=self._no_fetch if offline else None)
        self.geoid = Geoid(self.cache / "geoid", download=not offline)
        self.min_zoom = tc["min_zoom"]
        self.missing = 0
        self.memo: dict[tuple[int, int, int], np.ndarray] = {}
        self.osm_db = self.cache / "osm" / "buildings.sqlite"
        self._covered = None
        self._osm_key = None
        self.features_db = self.cache / "osm" / "features.sqlite"
        self._trees_key = None

    def _no_fetch(self, *args):
        self.missing += 1
        raise Offline("保存していないデータ")

    def grid(self, z: int, x: int, y: int) -> np.ndarray:
        """画面へ渡す地形(GRID×GRID 点)。256 画素の格子から、等間隔に抜き出す。"""
        pick = np.round(np.linspace(0, tr.TILE - 1, GRID)).astype(int)
        return np.ascontiguousarray(self.dem(z, x, y)[np.ix_(pick, pick)])

    def dem(self, z: int, x: int, y: int) -> np.ndarray:
        """標高 + ジオイド高(楕円体からの高さ)[m]。海や値の無い所は、標高 0 とする。"""
        if z < self.min_zoom:
            return np.zeros((tr.TILE, tr.TILE), np.float32)
        with self.lock:
            if (z, x, y) in self.memo:
                return self.memo[(z, x, y)]
        with self.net:
            h, _ = self.store.best_tile(z, x, y, self.layers if z >= self.cfg["terrain"]["fine_from_zoom"] else self.layers[-1:])
        w, n = tr.tile_to_lonlat(x, y, z)
        e, s = tr.tile_to_lonlat(x + 1, y + 1, z)
        g = self.geoid.heights(np.array([w, e, w, e]), np.array([n, n, s, s]))       # 四隅のジオイド高。あいだは補間
        u = (np.arange(tr.TILE) + 0.5) / tr.TILE
        geoid = (1 - u[:, None]) * ((1 - u[None, :]) * g[0] + u[None, :] * g[1]) + u[:, None] * ((1 - u[None, :]) * g[2] + u[None, :] * g[3])
        out = (np.nan_to_num(h, nan=0.0) + geoid).astype(np.float32)
        with self.lock:
            if len(self.memo) > 600:
                self.memo.clear()
            self.memo[(z, x, y)] = out
        return out

    def shade(self, z: int, x: int, y: int) -> bytes:
        """地形の陰影。北西からの光。暗い側は黒、明るい側は白の、半透明の画像。"""
        from PIL import Image

        h = self.dem(z, x, y).astype(np.float64)
        lat = tr.tile_to_lonlat(x, y + 0.5, z)[1]
        gy, gx = np.gradient(h, tr.meters_per_pixel(lat, z))
        light = (-gx * 0.7 + gy * 0.7) / np.sqrt(1.0 + gx**2 + gy**2)          # −1(影)〜 +1(日なた)
        rgba = np.zeros((tr.TILE, tr.TILE, 4), np.uint8)
        rgba[..., :3] = np.where(light > 0, 255, 0)[..., None]
        rgba[..., 3] = np.clip(np.abs(light) * 230, 0, 200).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, format="PNG")
        return buf.getvalue()

    def image(self, layer: str, z: int, x: int, y: int) -> tuple[bytes, str] | None:
        """地面の絵のタイル。配信元に無ければ None。"""
        spec = self.cfg["imagery"].get(layer)
        if spec is None or not (spec["min_zoom"] <= z <= spec["max_zoom"]):
            return None
        ext = spec["ext"]
        path = self.cache / "gsi_img" / layer / str(z) / str(x) / f"{y}.{ext}"
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.is_file():
            return path.read_bytes(), kind
        if path.with_suffix(".none").is_file():
            return None
        if self.offline:
            self._no_fetch()
        with self.net:
            req = urllib.request.Request(spec["url"].format(z=z, x=x, y=y), headers={"User-Agent": tr.USER_AGENT})
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(req, timeout=30) as res:
                    data = res.read()
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                path.with_suffix(".none").touch()
                return None
            finally:
                time.sleep(self.cfg["terrain"]["delay_s"])
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        return data, kind

    def cities(self) -> list[str]:
        """保存してある PLATEAU の建物(市区町村ごとのフォルダの名前)。"""
        root = self.cache / "plateau"
        return sorted(p.name for p in root.iterdir() if (p / "tileset.json").is_file()) if root.is_dir() else []

    def covered(self):
        """PLATEAU の建物がある範囲(市区町村の境界を合わせた形)。ここでは OpenStreetMap の建物を描かない。"""
        import shapely

        if self._covered is None:
            shapes = []
            for city in self.cities():
                name = (self.cfg["plateau"].get("areas") or {}).get(city)
                found = ob.load_boundaries(self.osm_db, name) if name else []
                if len(found) > 1:                                     # 同じ名前の市区町村が複数ある: 建物の範囲に近いものを選ぶ
                    region = json.loads((self.cache / "plateau" / city / "tileset.json").read_text(encoding="utf-8"))["root"]["boundingVolume"].get("region")
                    if region:
                        mid = shapely.Point(np.degrees((region[0] + region[2]) / 2), np.degrees((region[1] + region[3]) / 2))
                        found = [min(found, key=lambda g: g.distance(mid))]
                shapes += found
            self._covered = shapely.union_all(shapes) if shapes else shapely.Polygon()
            shapely.prepare(self._covered)
        return self._covered

    def photo(self, x: int, y: int) -> np.ndarray | None:
        """ズーム 15 のタイル (x, y) の空中写真(config の osm.roof_zoom の細かさ。RGB、uint8)。写真がそろわなければ None。"""
        from PIL import Image

        osm = self.cfg.get("osm") or {}
        layer, z = osm.get("roof_layer"), osm.get("roof_zoom", 17)
        if not layer:
            return None
        k = 2 ** (z - ob.ZOOM)
        size = k * tr.TILE
        photo = np.zeros((size, size, 3), np.uint8)
        for j in range(k):
            for i in range(k):
                got = self.image(layer, z, x * k + i, y * k + j)
                if got is None:
                    return None
                photo[j * tr.TILE:(j + 1) * tr.TILE, i * tr.TILE:(i + 1) * tr.TILE] = np.asarray(Image.open(io.BytesIO(got[0])).convert("RGB"))
        return photo

    def trees_tile(self, x: int, y: int) -> bytes | None:
        """木を置いた形(glTF)。ズーム 15 のタイルごと。木が無い・写真が無いタイルは None。"""
        from PIL import Image, ImageDraw

        if not self.features_db.is_file():
            return None
        if self._trees_key is None:
            self._trees_key = f"v{TREES_VERSION}_{int(self.features_db.stat().st_mtime)}"
        path = self.cache / "trees_glb" / self._trees_key / str(x) / f"{y}.glb"
        if path.is_file():
            return path.read_bytes()
        if path.with_suffix(".none").is_file():
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        photo = self.photo(x, y)
        mesh = None
        if photo is not None:
            size = photo.shape[0]
            n = 2.0**ob.ZOOM
            west, north = tr.tile_to_lonlat(x, y, ob.ZOOM)
            east, south = tr.tile_to_lonlat(x + 1, y + 1, ob.ZOOM)
            origin = tr.tile_to_lonlat(x + 0.5, y + 0.5, ob.ZOOM)
            kx, ky = ob.local_scale(origin[1])
            cell_m = (east - west) * kx / size

            def pixels(coords) -> np.ndarray:
                c = np.asarray(coords, float)
                fx = ((c[:, 0] + 180.0) / 360.0 * n - x) * size
                fy = ((1.0 - np.arcsinh(np.tan(np.radians(c[:, 1]))) / np.pi) / 2.0 * n - y) * size
                return np.column_stack([fx, fy])

            def polygons(geom):
                for g in getattr(geom, "geoms", [geom]):
                    if g.geom_type == "Polygon" and not g.is_empty:
                        yield g
                    elif hasattr(g, "geoms"):
                        yield from polygons(g)

            def lines(geom):
                for g in getattr(geom, "geoms", [geom]):
                    if g.geom_type == "LineString" and len(g.coords) >= 2:
                        yield g
                    elif hasattr(g, "geoms"):
                        yield from lines(g)

            def fill(draw, geom, value) -> None:
                for poly in polygons(geom):
                    draw.polygon([tuple(p) for p in pixels(poly.exterior.coords)], fill=value)

            feats = of.load_tile(self.features_db, x, y)
            cls_img = Image.new("L", (size, size), 0)
            draw = ImageDraw.Draw(cls_img)
            leaf_img = Image.new("L", (size, size), 0)                               # 針葉樹の確率 × 100 + 1(0 は分からない)
            leaf_draw = ImageDraw.Draw(leaf_img)
            order = {veg.OPEN: 0, veg.PARK: 1, veg.SCRUB: 2, veg.FOREST: 3}          # 重なる所は、あとに描いた分類が勝つ
            for _, tags, geom in sorted(feats["green"], key=lambda f: order.get(veg.land_class(f[1]), -1)):
                c = veg.land_class(tags)
                if c:
                    fill(draw, geom, c)
                if tags.get("leaf_type") in veg.LEAF_TYPE_P:
                    fill(leaf_draw, geom, int(round(veg.LEAF_TYPE_P[tags["leaf_type"]] * 100)) + 1)
            block_img = Image.new("L", (size, size), 0)
            draw = ImageDraw.Draw(block_img)
            for _, _, geom in feats["water"]:
                fill(draw, geom, 1)
            for dx in (-1, 0, 1):                                                    # 建物(縁をまたぐものがあるので、隣のタイルのぶんも)
                for dy in (-1, 0, 1):
                    for _, _, geom in (ob.load_tile(self.osm_db, x + dx, y + dy) if self.osm_db.is_file() else []):
                        fill(draw, geom, 1)
            rows, hedges = [], []
            for _, tags, geom in feats["line"]:
                kind = of.line_kind(tags)
                for line in lines(geom):
                    px = pixels(line.coords)
                    if kind == "tree_row":
                        rows.append((px, tags))
                    elif kind == "hedge":
                        hedges.append(px)
                    elif kind and not of.is_underground(tags):                        # 道路・線路・水路には木を置かない(橋の上も)
                        width = of.line_width(tags)
                        if (kind == "foot" and width <= 3.0) or (kind == "water" and width < 2.0):
                            continue
                        scale = 0.8 if kind in ("rail", "foot") else 1.0 if kind == "water" else 0.9
                        draw.line([tuple(p) for p in px], fill=1, width=max(int(round(width * scale / cell_m)), 1))
            fixed = [(*pixels([(g.x, g.y)])[0], tags) for _, tags, g in feats["tree"]]
            dem = self.dem(ob.ZOOM, x, y)
            lift = np.ascontiguousarray(np.kron(dem, np.ones((size // tr.TILE, size // tr.TILE), np.float32)))
            rng = np.random.default_rng(0x5EED + x * 100003 + y)
            trees = veg.place_trees(photo.astype(np.float32) / 255.0, cell_m, np.asarray(cls_img), np.asarray(block_img) > 0, rng,
                                    fixed=fixed, rows=rows, hedges=hedges, elevation=lift,
                                    leaf=np.where(np.asarray(leaf_img) > 0, (np.asarray(leaf_img, np.float32) - 1.0) / 100.0, np.nan))
            if len(trees):
                lon = (trees.x / size + x) / n * 360.0 - 180.0
                lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (trees.y / size + y) / n))))
                base = lift[np.clip(trees.y.astype(int), 0, size - 1), np.clip(trees.x.astype(int), 0, size - 1)] - 0.2
                mesh = veg.trees_mesh((lon - origin[0]) * kx, (lat - origin[1]) * ky, base, trees, rng=rng)
        if mesh is None:
            path.with_suffix(".none").touch()
            return None
        data = ob.glb(mesh)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return data

    def roof_sampler(self, x: int, y: int):
        """ズーム 15 のタイル (x, y) の空中写真から、建物の輪郭の中の色の中央値を返す関数。写真がそろわなければ None。"""
        from PIL import Image
        import shapely

        photo = self.photo(x, y)
        if photo is None:
            return None
        size = photo.shape[0]
        n = 2.0**ob.ZOOM

        def pixel(lon, lat):
            fx = ((np.asarray(lon) + 180.0) / 360.0 * n - x) * size
            fy = ((1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0 * n - y) * size
            return fx, fy

        def color(poly) -> np.ndarray | None:
            w, s_, e, n_ = poly.bounds
            (c0, c1), (r0, r1) = pixel(np.array([w, e]), np.array([n_, s_]))
            c0, c1, r0, r1 = int(np.floor(c0)), int(np.ceil(c1)), int(np.floor(r0)), int(np.ceil(r1))
            if c0 < 0 or r0 < 0 or c1 > size or r1 > size or c1 <= c0 or r1 <= r0:      # タイルの外にはみ出す建物は、代表点の色
                p = poly.representative_point()
                cx, cy = pixel(p.x, p.y)
                cx, cy = int(np.clip(cx, 0, size - 1)), int(np.clip(cy, 0, size - 1))
                return photo[cy, cx] / 255.0
            cols, rows = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
            lon = (cols / size + x) / n * 360.0 - 180.0
            lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (rows / size + y) / n))))
            inside = shapely.contains_xy(poly, lon, lat)
            if inside.sum() < 4:
                p = poly.representative_point()
                cx, cy = pixel(p.x, p.y)
                return photo[int(np.clip(cy, 0, size - 1)), int(np.clip(cx, 0, size - 1))] / 255.0
            return np.median(photo[r0:r1, c0:c1][inside], axis=0) / 255.0

        return color

    def osm_tile(self, x: int, y: int) -> bytes | None:
        """OpenStreetMap の建物を押し出した形(glTF)。ズーム 15 のタイルごと。建物が無ければ None。"""
        if not self.osm_db.is_file():
            return None
        if self._osm_key is None:                                      # 元のデータや決め方が変わったら、作り直す
            self._osm_key = f"v{OSM_VERSION}_{int(self.osm_db.stat().st_mtime)}_{'-'.join(self.cities()) or 'none'}"
        path = self.cache / "osm_glb" / self._osm_key / str(x) / f"{y}.glb"
        if path.is_file():
            return path.read_bytes()
        if path.with_suffix(".none").is_file():
            return None
        covered = self.covered()
        items = [b for b in ob.load_tile(self.osm_db, x, y) if covered.is_empty or not covered.contains(b[2].representative_point())]
        path.parent.mkdir(parents=True, exist_ok=True)
        mesh = None
        if items:
            h = self.dem(ob.ZOOM, x, y)

            def ground(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
                n = 2.0**ob.ZOOM
                fx = (lon + 180.0) / 360.0 * n
                fy = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0 * n
                col = np.clip(((fx - x) * tr.TILE).astype(int), 0, tr.TILE - 1)
                row = np.clip(((fy - y) * tr.TILE).astype(int), 0, tr.TILE - 1)
                return h[row, col]

            mesh = ob.tile_mesh(items, tr.tile_to_lonlat(x + 0.5, y + 0.5, ob.ZOOM), ground, self.roof_sampler(x, y))
        if mesh is None:
            path.with_suffix(".none").touch()
            return None
        data = ob.glb(mesh)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return data

    def layers_json(self) -> dict:
        osm = self.osm_db.is_file()
        return {"plateau": self.cities(), "osm": {"zoom": ob.ZOOM} if osm else None, "trees": {"zoom": ob.ZOOM} if self.features_db.is_file() else None, "imagery": {k: {"min_zoom": v["min_zoom"], "max_zoom": v["max_zoom"]} for k, v in self.cfg["imagery"].items()},
                "terrain": {"min_zoom": self.min_zoom, "max_zoom": self.cfg["terrain"]["max_zoom"], "grid": GRID, "bounds": list(JAPAN)},
                "credits": [tr.ATTRIBUTION, "ジオイド2011(国土地理院)", "地理院タイル(https://maps.gsi.go.jp/development/ichiran.html)", plateau.ATTRIBUTION + " を加工して作成", *([ob.ATTRIBUTION] if osm else [])],
                "offline": self.offline, "missing": self.missing}


def make_handler(world: World):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"            # 接続を使い回す(タイルの要求が多いので)

        def log_message(self, *args):
            pass

        def send(self, data: bytes, kind: str, status: int = 200, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(data)

        def file(self, root: Path, rel: str) -> None:
            path = (root / rel).resolve()
            if root.resolve() not in path.parents or not path.is_file():
                return self.send(b"not found", "text/plain", 404)
            kind = {".js": "text/javascript", ".json": "application/json", ".b3dm": "application/octet-stream", ".glb": "model/gltf-binary",
                    ".wasm": "application/wasm"}.get(path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send(path.read_bytes(), kind)

        def do_GET(self):
            parts = self.path.split("?")[0].strip("/").split("/")
            try:
                if parts == [""]:
                    return self.file(HERE / "viewer", "index.html")
                if parts[0] == "layers.json":
                    return self.send(json.dumps(world.layers_json(), ensure_ascii=False).encode("utf-8"), "application/json")
                if parts[0] in ("dem", "shade") and len(parts) == 4:
                    z, x, y = int(parts[1]), int(parts[2]), int(parts[3].split(".")[0])
                    if parts[0] == "dem":
                        return self.send(world.grid(z, x, y).tobytes(), "application/octet-stream")
                    return self.send(world.shade(z, x, y), "image/png")
                if parts[0] == "img" and len(parts) == 5:
                    got = world.image(parts[1], int(parts[2]), int(parts[3]), int(parts[4].split(".")[0]))
                    return self.send(b"", "text/plain", 404) if got is None else self.send(*got)
                if parts[0] in ("osm", "trees") and len(parts) == 4 and int(parts[1]) == ob.ZOOM:
                    data = (world.osm_tile if parts[0] == "osm" else world.trees_tile)(int(parts[2]), int(parts[3].split(".")[0]))
                    return self.send(b"", "model/gltf-binary", 204) if data is None else self.send(data, "model/gltf-binary", cache=True)
                if parts[0] == "cesium":
                    return self.file(CESIUM, "/".join(parts[1:]))
                if parts[0] == "plateau":
                    return self.file(world.cache / "plateau", "/".join(parts[1:]))
                if parts[0] == "viewer":
                    return self.file(HERE / "viewer", "/".join(parts[1:]))
                self.send(b"not found", "text/plain", 404)
            except Offline:
                self.send(b"offline: not cached", "text/plain", 503)
            except (ValueError, IndexError):
                self.send(b"bad request", "text/plain", 400)
            except (ConnectionError, BrokenPipeError):
                pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8137)
    ap.add_argument("--host", default="127.0.0.1", help="待ち受ける宛先。0.0.0.0 にすると、同じ LAN のほかの機器からも開ける(家の中の LAN だけで使う)")
    ap.add_argument("--offline", action="store_true", help="通信しない。保存していないデータは 503 を返す")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    if not CESIUM.is_dir():
        raise SystemExit("CesiumJS が無い。viewer フォルダで npm install を実行する")
    ThreadingHTTPServer.request_queue_size = 256      # 同時に届く要求を取りこぼさない
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((args.host, args.port), make_handler(World(cfg, args.offline)))
    print(f"http://{args.host}:{args.port}/  ({'通信しない' if args.offline else '足りないデータは取りに行く'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
