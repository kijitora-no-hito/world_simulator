"""common.geo.terrain のテスト(通信はしない。作り物のタイルで確かめる)。"""

import io

import numpy as np
import pytest

from common.geo import terrain as tr


def encode(h: np.ndarray) -> np.ndarray:
    """標高 [m](NaN は無効)を、標高タイルの RGB にする(テスト用の逆変換)。"""
    x = np.where(np.isnan(h), 2**23, np.round(np.nan_to_num(h) * 100).astype(np.int64) % 2**24)
    return np.stack([x // 65536, x // 256 % 256, x % 256], axis=-1).astype(np.uint8)


def png(h: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(encode(h)).save(buf, format="PNG")
    return buf.getvalue()


def test_decode_follows_the_published_encoding():
    rgb = np.array([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [128, 0, 0], [255, 255, 255], [5, 194, 144]]], np.uint8)
    h = tr.decode_gsi_png(rgb)[0]
    assert h[0] == 0.0 and h[1] == pytest.approx(0.01) and h[2] == pytest.approx(2.56)
    assert np.isnan(h[3])                            # (128, 0, 0) は無効値
    assert h[4] == pytest.approx(-0.01)              # 2^23 より大きい値は負の標高
    assert h[5] == pytest.approx(3774.88)              # 5·65536 + 194·256 + 144 = 377,488


def test_decode_round_trip():
    h = np.array([[-12.34, 0.0, 3776.24, np.nan]])
    out = tr.decode_gsi_png(encode(h))
    assert np.allclose(out[0, :3], h[0, :3]) and np.isnan(out[0, 3])


def test_tile_coordinates():
    assert tr.lonlat_to_tile(0.0, 0.0, 1) == pytest.approx((1.0, 1.0))
    lon, lat = 138.7274, 35.3606
    x, y = tr.lonlat_to_tile(lon, lat, 14)
    assert 0 <= x < 2**14 and 0 <= y < 2**14
    assert tr.lonlat_to_tile(lon, lat, 15) == pytest.approx((2 * x, 2 * y))      # ズームが 1 上がると番号は 2 倍
    assert tr.tile_to_lonlat(x, y, 14) == pytest.approx((lon, lat))
    assert tr.meters_per_pixel(0.0, 0) == pytest.approx(156543.03, rel=1e-6)


def test_finer_model_wins_and_gaps_are_filled(tmp_path):
    fine = np.full((256, 256), 100.0)
    fine[:, 128:] = np.nan                            # 細かいモデルは左半分だけ
    coarse = np.full((256, 256), 50.0)
    calls = []

    def fetch(layer, z, x, y):
        calls.append(layer)
        return {"dem5a_png": png(fine), "dem_png": png(coarse)}.get(layer)

    store = tr.TileStore(tmp_path, delay=0.0, fetch=fetch)
    h, src = store.best_tile(14, 1, 2)
    assert (h[:, :128] == 100.0).all() and (h[:, 128:] == 50.0).all()
    assert (src[:, :128] == 0).all() and (src[:, 128:] == 3).all()
    n = len(calls)
    store.best_tile(14, 1, 2)                         # 2 回目は保存したものを使い、無いタイルも覚えている
    assert len(calls) == n


def test_mosaic_covers_the_range(tmp_path):
    def fetch(layer, z, x, y):
        return png(np.full((256, 256), float(x * 1000 + y))) if layer == "dem_png" else None

    store = tr.TileStore(tmp_path, delay=0.0, fetch=fetch)
    w, n = tr.tile_to_lonlat(10.5, 20.5, 6)
    e, s = tr.tile_to_lonlat(11.5, 21.5, 6)
    m = store.mosaic(w, s, e, n, 6)
    assert m["tiles"] == (10, 20, 11, 21) and m["height"].shape == (512, 512)
    assert m["height"][0, 0] == 10020.0 and m["height"][-1, -1] == 11021.0
    assert m["bounds"][0] <= w and m["bounds"][2] >= e and m["bounds"][1] <= s and m["bounds"][3] >= n
    with pytest.raises(ValueError):
        store.mosaic(e, s, w, n, 6)


def test_deeper_zoom_is_stretched_from_the_parent(tmp_path):
    ramp = np.tile(np.arange(256, dtype=float), (256, 1))           # 東へ 1 画素ごとに 1 m 上がる斜面
    calls = []

    def fetch(layer, z, x, y):
        calls.append((layer, z, x, y))
        return png(ramp) if (layer, z) == ("dem_png", 14) else None

    store = tr.TileStore(tmp_path, delay=0.0, fetch=fetch)
    h = store.tile_any("dem_png", 15, 21, 40)                        # 親 (10, 20) の右上の 4 分の 1
    assert ("dem_png", 14, 10, 20) in calls and h.shape == (256, 256)
    assert np.allclose(np.diff(h[0, 4:-4]), 0.5)                     # 傾きは半分(画素が半分の大きさ)
    assert h[0, 0] == pytest.approx(127.75) and h[0, -1] == pytest.approx(255.0)      # 右端の外は端の値
    both, src = store.best_tile(15, 21, 40)
    assert np.allclose(both, h) and (src == 3).all()


def test_geoid_falls_back_outside_the_first_grid():
    from common.geo.geoid import Geoid

    japan = lambda lon, lat: np.where(lon < 150, 10.0 * lon + lat, np.inf)      # noqa: E731
    world = lambda lon, lat: np.where(lon < 170, -5.0 + 0 * lon, np.nan)        # noqa: E731
    g = Geoid(samples=[japan, world])
    assert g.height(139.25, 35.25) == pytest.approx(1427.75)
    assert g.height(160.0, 35.0) == -5.0                             # 1 つめの格子の外は、2 つめで埋める
    assert g.height(175.0, 35.0) == 0.0                              # どちらにも無ければ 0
    out = g.heights(np.array([[139.0, 160.0]]), np.array([[35.0], [36.0]]))
    assert out.shape == (2, 2) and out[1, 0] == pytest.approx(1426.0) and out[0, 1] == -5.0


def test_plateau_mirror_saves_the_tree(tmp_path):
    import json

    from common.geo import plateau

    remote = {
        "https://api.example/3dtiles/x/tileset.json": {"asset": {"version": "1.0"}, "root": {"children": [{"content": {"uri": "https://assets.example/a/tileset.json"}}]}},
        "https://assets.example/a/tileset.json": {"asset": {"version": "1.0"}, "root": {"content": {"uri": "data/0.b3dm"}, "children": [{"content": {"uri": "data/1.b3dm"}}]}},
    }
    got = []

    def fetch(url):
        got.append(url)
        return json.dumps(remote[url]).encode() if url in remote else b"b3dm:" + url.encode()

    stat = plateau.mirror("https://api.example/3dtiles/x/tileset.json", tmp_path / "x", fetch, delay=0.0)
    assert stat == {"files": 4, "bytes": stat["bytes"], "downloaded": 4}
    top = json.loads((tmp_path / "x" / "tileset.json").read_text(encoding="utf-8"))
    assert top["root"]["children"][0]["content"]["uri"] == "sub0/tileset.json"
    assert (tmp_path / "x" / "sub0" / "data" / "1.b3dm").read_bytes() == b"b3dm:https://assets.example/a/data/1.b3dm"
    again = plateau.mirror("https://api.example/3dtiles/x/tileset.json", tmp_path / "x", fetch, delay=0.0)
    assert again["downloaded"] == 0 and again["files"] == 4 and len(got) == 4
