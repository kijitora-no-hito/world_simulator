"""国土地理院の標高タイル(PNG)を取得して、標高の格子にする。

- タイルは XYZ 方式(Web メルカトル、256×256 画素)。場所は経度・緯度かタイル番号で指定する。
- 取得したタイルはローカルに保存し、2 回目からは通信しない(配信元に負荷をかけない・同じ絵を再現できる)。
- 標高モデルは細かい順に重ねる(既定は DEM5A → DEM5B → DEM5C → DEM10B)。細かいモデルに値が無い画素を、次のモデルで埋める。

出典の表示が必要: 「出典：国土地理院(地理院タイル)」。加工した場合はその旨も書く。
標高の符号化は https://maps.gsi.go.jp/development/demtile.html による。
"""

from __future__ import annotations

import io
import math
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

TILE = 256
URL = "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.png"
# 標高モデルと、配信されているいちばん細かいズーム。細かい順。
LAYERS: dict[str, int] = {"dem5a_png": 15, "dem5b_png": 15, "dem5c_png": 15, "dem_png": 14}
ATTRIBUTION = "出典：国土地理院(地理院タイル 標高タイルを加工して作成)"
USER_AGENT = "world_simulator-geo3d/0.1"

Fetcher = Callable[[str, int, int, int], bytes | None]


def decode_gsi_png(rgb: np.ndarray) -> np.ndarray:
    """標高タイルの RGB(…×3、0〜255)を標高 [m] に直す。値が無い画素は NaN。

    x = 65536 R + 256 G + B として、x < 2^23 なら 0.01 x、x = 2^23 なら無効、x > 2^23 なら 0.01 (x − 2^24)。
    """
    v = rgb[..., :3].astype(np.int64)
    x = v[..., 0] * 65536 + v[..., 1] * 256 + v[..., 2]
    h = np.where(x < 2**23, x, x - 2**24).astype(np.float64) * 0.01
    h[x == 2**23] = np.nan
    return h


def lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[float, float]:
    """経度・緯度 [度] を、ズーム z のタイル座標(小数つき。整数部がタイル番号)に直す。"""
    n = 2.0**z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def tile_to_lonlat(x: float, y: float, z: int) -> tuple[float, float]:
    """タイル座標(小数つき)を、経度・緯度 [度] に直す。タイルの左上の角が (x, y) の整数値。"""
    n = 2.0**z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    return lon, lat


def meters_per_pixel(lat: float, z: int) -> float:
    """緯度 lat でのタイル 1 画素の地上の長さ [m]。"""
    return 2.0 * math.pi * 6378137.0 * math.cos(math.radians(lat)) / (TILE * 2.0**z)


class TileStore:
    """標高タイルの保管庫。無ければ取得して保存する。

    root の下に {layer}/{z}/{x}/{y}.png で置く。配信元に無いタイル(404)は、空のファイル .none を置いて覚える。
    delay は、通信したあとに空ける秒数(配信元への配慮)。fetch を与えると通信の代わりに使う(テスト用)。
    """

    def __init__(self, root: Path, delay: float = 0.25, fetch: Fetcher | None = None, timeout: float = 30.0):
        self.root, self.delay, self.timeout = Path(root), delay, timeout
        self._fetch = fetch or self._download
        self.requests = 0

    def _download(self, layer: str, z: int, x: int, y: int) -> bytes | None:
        req = urllib.request.Request(URL.format(layer=layer, z=z, x=x, y=y), headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        finally:
            time.sleep(self.delay)

    def png(self, layer: str, z: int, x: int, y: int) -> bytes | None:
        """タイルの PNG。配信元に無ければ None。"""
        path = self.root / layer / str(z) / str(x) / f"{y}.png"
        if path.is_file():
            return path.read_bytes()
        missing = path.with_suffix(".none")
        if missing.is_file():
            return None
        data = self._fetch(layer, z, x, y)
        self.requests += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        if data is None:
            missing.touch()
        else:
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")      # 書きかけを、ほかのスレッドに読ませない
            tmp.write_bytes(data)
            os.replace(tmp, path)
        return data

    def tile(self, layer: str, z: int, x: int, y: int) -> np.ndarray | None:
        """1 枚のタイルの標高 [m](256×256、値の無い画素は NaN)。配信元に無ければ None。"""
        from PIL import Image

        data = self.png(layer, z, x, y)
        if data is None:
            return None
        return decode_gsi_png(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")))

    def tile_any(self, layer: str, z: int, x: int, y: int) -> np.ndarray | None:
        """tile と同じ。ただし、配信されているより細かいズームでは、親のタイルの該当する部分を引き伸ばして返す。"""
        top = LAYERS.get(layer, z)
        if z <= top:
            return self.tile(layer, z, x, y)
        k = 2 ** (z - top)
        parent = self.tile(layer, top, x // k, y // k)
        if parent is None:
            return None
        pad = np.pad(parent, 1, mode="edge")             # 端の外は、端の値で延ばす
        size = TILE / k
        px = (x % k) * size + (np.arange(TILE) + 0.5) / k - 0.5 + 1.0
        py = (y % k) * size + (np.arange(TILE) + 0.5) / k - 0.5 + 1.0
        ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
        u, v = (px - ix)[None, :], (py - iy)[:, None]
        a, b = pad[np.ix_(iy, ix)], pad[np.ix_(iy, ix + 1)]
        c, d = pad[np.ix_(iy + 1, ix)], pad[np.ix_(iy + 1, ix + 1)]
        return (1 - u) * (1 - v) * a + u * (1 - v) * b + (1 - u) * v * c + u * v * d

    def best_tile(self, z: int, x: int, y: int, layers: tuple[str, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """細かいモデルから順に重ねた 1 枚。戻り値は (標高、どのモデルで埋めたかの番号。埋まらなければ −1)。

        配信されているより細かいズームも受け付ける(親のタイルを引き伸ばす)。
        """
        names = list(layers or tuple(LAYERS))
        out = np.full((TILE, TILE), np.nan)
        src = np.full((TILE, TILE), -1, np.int8)
        for k, name in enumerate(names):
            if not np.isnan(out).any():
                break
            h = self.tile_any(name, z, x, y)
            if h is None:
                continue
            fill = np.isnan(out) & ~np.isnan(h)
            out[fill] = h[fill]
            src[fill] = k
        return out, src

    def mosaic(self, west: float, south: float, east: float, north: float, z: int,
               layers: tuple[str, ...] | None = None) -> dict:
        """範囲(経度・緯度)を覆うタイルをつないだ標高の格子。

        戻り値: {"height": 標高 [m](行は北から南)、"source": モデルの番号、"layers": モデルの名前、
                 "bounds": つないだ格子の (西, 南, 東, 北) [度]、"z": ズーム、"tiles": (x0, y0, x1, y1)}。
        格子は Web メルカトルの等間隔で、緯度の向きは等間隔ではない。
        """
        if not (west < east and south < north):
            raise ValueError("範囲は west < east、south < north で与える")
        fx0, fy0 = lonlat_to_tile(west, north, z)
        fx1, fy1 = lonlat_to_tile(east, south, z)
        x0, y0, x1, y1 = int(fx0), int(fy0), int(fx1), int(fy1)
        names = tuple(layers or tuple(LAYERS))
        height = np.full(((y1 - y0 + 1) * TILE, (x1 - x0 + 1) * TILE), np.nan)
        source = np.full(height.shape, -1, np.int8)
        for ty in range(y0, y1 + 1):
            for tx in range(x0, x1 + 1):
                h, s = self.best_tile(z, tx, ty, names)
                r, c = (ty - y0) * TILE, (tx - x0) * TILE
                height[r:r + TILE, c:c + TILE] = h
                source[r:r + TILE, c:c + TILE] = s
        w, n = tile_to_lonlat(x0, y0, z)
        e, s_ = tile_to_lonlat(x1 + 1, y1 + 1, z)
        return {"height": height, "source": source, "layers": names, "bounds": (w, s_, e, n), "z": z, "tiles": (x0, y0, x1, y1)}
