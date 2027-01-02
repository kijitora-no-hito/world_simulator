"""OpenStreetMap の建物の押し出し(通信もファイルも使わない)。"""

import json
import struct

import numpy as np
import pytest
import shapely

from common.geo import osm_buildings as ob


def test_height_follows_the_order_of_the_rules():
    assert ob.building_height({"height": "31.5 m", "building:levels": "3"}, 100.0) == (31.5, 0.0, "height")
    assert ob.building_height({"building:levels": "4"}, 100.0) == (12.0, 0.0, "levels")
    assert ob.building_height({"building": "house"}, 100.0) == (7.0, 0.0, "type")
    assert ob.building_height({"building": "apartments"}, 100.0)[0] == 12.0
    assert ob.building_height({"building": "garage"}, 100.0)[0] == 3.0
    small, large = ob.building_height({"building": "yes"}, 50.0), ob.building_height({"building": "yes"}, 5000.0)
    assert small[0] == 6.0 and large[0] == 10.0 and small[2] == "area"
    assert 6.0 < ob.building_height({"building": "yes"}, 300.0)[0] < 10.0
    assert ob.building_height({"height": "abc", "building": "yes"}, 50.0)[0] == 6.0          # 読めない高さは使わない


def test_min_height_lifts_the_bottom_but_never_above_the_top():
    assert ob.building_height({"height": "20", "min_height": "8"}, 100.0)[:2] == (20.0, 8.0)
    assert ob.building_height({"building:levels": "5", "building:min_level": "2"}, 100.0)[:2] == (15.0, 6.0)
    top, low, _ = ob.building_height({"height": "5", "min_height": "9"}, 100.0)
    assert low < top


def test_local_scale_is_about_91_km_per_degree_of_longitude_in_tokyo():
    kx, ky = ob.local_scale(35.68)
    assert kx == pytest.approx(90_400, rel=0.005) and ky == pytest.approx(110_950, rel=0.002)


def _square(lon: float, lat: float, side_m: float) -> shapely.Polygon:
    kx, ky = ob.local_scale(lat)
    dx, dy = side_m / kx, side_m / ky
    return shapely.Polygon([(lon, lat), (lon, lat + dy), (lon + dx, lat + dy), (lon + dx, lat)])          # わざと時計回り


def test_a_square_becomes_a_box_standing_on_the_lowest_ground():
    origin = (139.0, 35.0)
    ground = lambda lon, lat: 10.0 + (lon - origin[0]) * 1e4                       # noqa: E731  東へ行くほど高い地面
    mesh = ob.tile_mesh([(7, {"height": "20"}, _square(*origin, 10.0))], origin, ground)
    p, n, i = mesh["position"], mesh["normal"], mesh["index"]
    assert len(i) == 2 * 3 + 4 * 6 and len(p) == 6 + 16                            # 屋根は三角形 2 枚、壁は四角形 4 枚
    assert p[:, 2].max() == pytest.approx(30.0) and p[:, 2].min() == pytest.approx(9.0)      # 低い側の地面 10 m + 高さ 20 m、下は 1 m 伸ばす
    assert p[:, 0].min() == pytest.approx(0.0, abs=1e-3) and p[:, 0].max() == pytest.approx(10.0, abs=1e-3)
    tri = p[i.reshape(-1, 3)]
    face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    assert np.allclose(face, n[i.reshape(-1, 3)[:, 0]], atol=1e-5)                 # 面の向きと法線が合う(裏返っていない)
    centre = np.array([5.0, 5.0, 20.0])
    assert np.all(np.einsum("ij,ij->i", face, tri.mean(axis=1) - centre) > 0)      # どの面も外向き


def test_a_courtyard_gets_walls_too_and_tiny_shapes_are_dropped():
    origin = (139.0, 35.0)
    kx, ky = ob.local_scale(35.0)
    outer = _square(*origin, 30.0)
    hole = _square(origin[0] + 10 / kx, origin[1] + 10 / ky, 10.0)
    ring = shapely.Polygon(outer.exterior.coords, [hole.exterior.coords])
    mesh = ob.tile_mesh([(1, {}, ring), (2, {}, _square(*origin, 0.5))], origin, lambda lon, lat: np.zeros_like(lon))
    p, i = mesh["position"], mesh["index"]
    roof = p[i][p[i][:, 2] > 1.0]
    assert len(i) >= 8 * 6 + 8 * 3                                                  # 壁 8 枚 + 屋根
    tri = p[i.reshape(-1, 3)]
    top = tri[np.all(tri[:, :, 2] == tri[:, :, 2].max(), axis=1)]
    u, v = top[:, 1, :2] - top[:, 0, :2], top[:, 2, :2] - top[:, 0, :2]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    assert area == pytest.approx(800.0, rel=1e-3) and len(roof) > 0                 # 屋根は中庭を除いた 900 − 100 m²
    assert ob.tile_mesh([(2, {}, _square(*origin, 0.5))], origin, lambda lon, lat: np.zeros_like(lon)) is None


def test_glb_is_a_well_formed_binary_gltf_with_y_up():
    origin = (139.0, 35.0)
    mesh = ob.tile_mesh([(7, {"height": "20"}, _square(*origin, 10.0))], origin, lambda lon, lat: np.zeros_like(lon))
    data = ob.glb(mesh)
    magic, version, total = struct.unpack("<4sII", data[:12])
    assert (magic, version, total) == (b"glTF", 2, len(data))
    n = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + n])
    assert doc["buffers"][0]["byteLength"] == len(data) - 20 - n - 8
    assert doc["accessors"][0]["max"][1] == pytest.approx(20.0)                     # 高さは Y の軸
    assert doc["accessors"][0]["min"][2] == pytest.approx(-10.0, abs=1e-3)          # 北は −Z
    assert doc["accessors"][3]["count"] == len(mesh["index"])
