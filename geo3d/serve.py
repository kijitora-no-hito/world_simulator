r"""3D 地図を手元で見るためのサーバー。ブラウザ(CesiumJS)へ、手元に保存したデータを配る。

    ..\.venv\Scripts\python serve.py            # http://127.0.0.1:8137/ を開く
    ..\.venv\Scripts\python serve.py --offline  # 通信しない(保存済みのデータだけで描く。動画の書き出し用)

配るもの:
    /dem/{z}/{x}/{y}          地形。標高 + ジオイド高 [m] の 65×65 の格子(float32、北から南。両端の点はタイルの縁)
    /shade/{z}/{x}/{y}.png    地形の陰影(標高から計算した、半透明の白黒の画像)
    /img/{層}/{z}/{x}/{y}     地面の絵(国土地理院の地図タイル。層は config の imagery)
    /plateau/…                PLATEAU の建物(fetch_plateau.py で保存した 3D Tiles)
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

from common.geo import plateau
from common.geo import terrain as tr
from common.geo.geoid import Geoid

HERE = Path(__file__).resolve().parent
CESIUM = HERE / "viewer" / "node_modules" / "cesium" / "Build" / "Cesium"
JAPAN = (122.0, 20.0, 154.0, 46.0)          # 地形と地面の絵を出す範囲(西, 南, 東, 北)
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

    def layers_json(self) -> dict:
        root = self.cache / "plateau"
        cities = sorted(p.name for p in root.iterdir() if (p / "tileset.json").is_file()) if root.is_dir() else []
        return {"plateau": cities, "imagery": {k: {"min_zoom": v["min_zoom"], "max_zoom": v["max_zoom"]} for k, v in self.cfg["imagery"].items()},
                "terrain": {"min_zoom": self.min_zoom, "max_zoom": self.cfg["terrain"]["max_zoom"], "grid": GRID, "bounds": list(JAPAN)},
                "credits": [tr.ATTRIBUTION, "ジオイド2011(国土地理院)", "地理院タイル(https://maps.gsi.go.jp/development/ichiran.html)", plateau.ATTRIBUTION + " を加工して作成"],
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
    ap.add_argument("--offline", action="store_true", help="通信しない。保存していないデータは 503 を返す")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    if not CESIUM.is_dir():
        raise SystemExit("CesiumJS が無い。viewer フォルダで npm install を実行する")
    ThreadingHTTPServer.request_queue_size = 256      # 同時に届く要求を取りこぼさない
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(World(cfg, args.offline)))
    print(f"http://127.0.0.1:{args.port}/  ({'通信しない' if args.offline else '足りないデータは取りに行く'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
