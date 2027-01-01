"""ジオイド高(標高 0 m の面が、地球楕円体からどれだけ上にあるか)を、ジオイドの格子データから引く。

標高タイルの値は標高(ジオイドからの高さ)、PLATEAU の建物や 3D の地球は楕円体からの高さなので、
地形と建物を重ねるには 標高 + ジオイド高 に直す必要がある(東京で約 37 m)。

格子は「日本のジオイド2011」(国土地理院)を PROJ 向けに変換した GeoTIFF(PROJ-data の jp_gsi_gsigeo2011.tif、CC BY 4.0、
「測量法に基づく国土地理院長承認(使用)R 2JHs 501」)。1 回だけ取得して保存し、あとは手元で引く。pyproj が要る。
格子の外(陸から離れた海など)は、全球のジオイド EGM96(米国 NGA、PROJ-data の us_nga_egm96_15.tif)で埋める。それも無ければ 0。
国土地理院の計算サービスの値(2025 年からの新しいジオイド)とは 0.1 m ほど違う。
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

GRID_URL = "https://cdn.proj.org/jp_gsi_gsigeo2011.tif"
WORLD_URL = "https://cdn.proj.org/us_nga_egm96_15.tif"
ATTRIBUTION = "ジオイド高: 日本のジオイド2011(国土地理院)。PROJ-data の格子(CC BY 4.0、測量法に基づく国土地理院長承認(使用)R 2JHs 501)"
USER_AGENT = "world_simulator-geo3d/0.1"

Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]


def fetch_grid(path: Path, url: str = GRID_URL) -> Path:
    """ジオイドの格子のファイルを path に置く(あれば何もしない)。"""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as res:
            data = res.read()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


def grid_sampler(path: Path) -> Sampler:
    """格子のファイルから、(経度, 緯度) の配列 → ジオイド高の配列 を返す関数を作る。格子の外は inf か NaN になる。"""
    from pyproj import Transformer

    tf = Transformer.from_pipeline(f"+proj=vgridshift +grids={Path(path).resolve().as_posix()} +multiplier=1")

    def sample(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        # 標高 0 の点を楕円体からの高さに直すと、ジオイド高になる
        _, _, z = tf.transform(np.radians(lon), np.radians(lat), np.zeros_like(lon, dtype=float), radians=True)
        return np.asarray(z, dtype=float)

    return sample


class Geoid:
    """ジオイド高を引く。folder に格子のファイルを置く(無ければ取得する)。samples を与えると、その関数を順に使う(テスト用)。"""

    def __init__(self, folder: Path | None = None, samples: list[Sampler] | None = None, download: bool = True):
        if samples is None:
            if folder is None:
                raise ValueError("folder か samples のどちらかを与える")
            samples = []
            for url in (GRID_URL, WORLD_URL):
                path = Path(folder) / url.rsplit("/", 1)[1]
                if download:
                    fetch_grid(path, url)
                elif not path.is_file():
                    raise FileNotFoundError(f"ジオイドの格子が無い: {path}")
                samples.append(grid_sampler(path))
        self._samples = samples

    def heights(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """経度・緯度 [度] の配列に対するジオイド高 [m]。格子の外は 0。"""
        lon, lat = np.broadcast_arrays(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        x, y = lon.ravel(), lat.ravel()
        out = np.full(x.shape, np.nan)
        for sample in self._samples:                     # 先の格子に値が無い点を、次の格子で埋める
            todo = ~np.isfinite(out)
            if not todo.any():
                break
            out[todo] = np.asarray(sample(x[todo], y[todo]), dtype=float)
        return np.where(np.isfinite(out), out, 0.0).reshape(lon.shape)

    def height(self, lon: float, lat: float) -> float:
        """1 点のジオイド高 [m]。"""
        return float(self.heights(np.array([lon]), np.array([lat]))[0])
