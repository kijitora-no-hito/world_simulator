"""木を置く計算(合成した写真で確かめる。通信もファイルも使わない)。"""

import numpy as np
import pytest

from common.geo import osm_features as of
from common.geo import vegetation as veg


def _photo(size: int = 200) -> tuple[np.ndarray, np.random.Generator]:
    """灰色の街に、ざらついた緑の四角(森)と、緑の丸(1 本の木)を置いた写真。"""
    rng = np.random.default_rng(1)
    photo = np.full((size, size, 3), 0.55) + rng.normal(0, 0.01, (size, size, 3))
    green = np.array([0.18, 0.38, 0.14])
    photo[20:100, 20:100] = green + rng.normal(0, 0.06, (80, 80, 1))
    yy, xx = np.mgrid[:size, :size]
    lone = (xx - 150) ** 2 + (yy - 150) ** 2 < 5**2
    photo[lone] = green + rng.normal(0, 0.06, (int(lone.sum()), 1))
    return np.clip(photo, 0, 1), rng


def test_trees_go_where_the_photo_is_green_and_nowhere_else():
    photo, rng = _photo()
    none = np.zeros(photo.shape[:2], bool)
    trees = veg.place_trees(photo, 1.0, np.zeros(photo.shape[:2], np.uint8), none, rng)
    in_forest = (trees.x > 15) & (trees.x < 105) & (trees.y > 15) & (trees.y < 105)
    near_lone = np.hypot(trees.x - 150, trees.y - 150) < 6
    assert in_forest.sum() > 100                                    # 80 m 四方の森に、4.5 m の格子で 300 本ほど(広葉樹は 3 割を捨てる)
    assert near_lone.sum() == 1                                     # 1 本だけの木は、1 本として見つかる
    assert np.all(in_forest | near_lone)                            # 灰色の所には置かない
    assert np.all((trees.height > 1) & (trees.height < 30) & (trees.radius > 0.5))
    assert np.all(trees.color[:, 1] > trees.color[:, 0]) and np.all(trees.color[:, 1] > trees.color[:, 2])      # 緑


def test_blocked_places_get_no_trees_and_the_result_is_repeatable():
    photo, _ = _photo()
    blocked = np.zeros(photo.shape[:2], bool)
    blocked[:, :60] = True                                          # 西の端は建物
    a = veg.place_trees(photo, 1.0, np.zeros(photo.shape[:2], np.uint8), blocked, np.random.default_rng(7))
    b = veg.place_trees(photo, 1.0, np.zeros(photo.shape[:2], np.uint8), blocked, np.random.default_rng(7))
    assert len(a) > 50 and np.all(a.x >= 60)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.height, b.height) and np.array_equal(a.kind, b.kind)


def test_mapped_trees_rows_and_hedges_are_always_placed():
    size = 100
    photo = np.full((size, size, 3), 0.55)
    zero, none = np.zeros((size, size), np.uint8), np.zeros((size, size), bool)
    trees = veg.place_trees(photo, 1.0, zero, none, np.random.default_rng(0),
                            fixed=[(10.0, 10.0, {"height": "22", "genus": "Ginkgo"})],
                            rows=[(np.array([[20.0, 50.0], [60.0, 50.0]]), {})], hedges=[np.array([[20.0, 80.0], [31.0, 80.0]])])
    ginkgo = np.hypot(trees.x - 10, trees.y - 10) < 0.1
    assert ginkgo.sum() == 1 and trees.height[ginkgo][0] == 22.0 and trees.kind[ginkgo][0] == veg.NARROW
    row = np.abs(trees.y - 50) < 0.1
    assert row.sum() == 5 and np.allclose(np.sort(trees.x[row]), [24, 32, 40, 48, 56])          # 8 m おき、端は半分の間隔から
    hedge = np.abs(trees.y - 80) < 0.1
    assert hedge.sum() == 10 and np.all(trees.kind[hedge] == veg.SHRUB)


def test_mesh_stands_each_tree_at_its_place_with_its_size():
    trees = veg.Trees(np.zeros(2), np.zeros(2), np.array([10.0, 20.0]), np.array([3.0, 2.0]), np.array([veg.BROAD, veg.CONIFER]),
                      np.tile([0.2, 0.4, 0.15], (2, 1)), np.array([0.1, 0.6]))
    mesh = veg.trees_mesh(np.array([0.0, 100.0]), np.array([0.0, 50.0]), np.array([5.0, 7.0]), trees)
    p = mesh["position"]
    first, second = p[p[:, 0] < 50], p[p[:, 0] > 50]
    assert first[:, 2].min() == pytest.approx(5.0, abs=0.01) and first[:, 2].max() < 15.01 and first[:, 2].max() > 12.0
    assert second[:, 2].max() == pytest.approx(27.0, abs=0.01)                                  # 針葉樹の頂点は、根元 + 高さ
    assert np.hypot(second[:, 0] - 100, second[:, 1] - 50).max() == pytest.approx(2.0, abs=0.01)
    assert mesh["index"].max() == len(p) - 1 and len(mesh["index"]) % 3 == 0
    assert veg.trees_mesh(np.zeros(0), np.zeros(0), np.zeros(0), veg.Trees(*([np.zeros(0)] * 4), np.zeros(0, int), np.zeros((0, 3)), np.zeros(0))) is None


def test_too_many_trees_are_thinned_and_the_crowns_grow():
    n = 500
    rng = np.random.default_rng(3)
    trees = veg.Trees(np.zeros(n), np.zeros(n), np.full(n, 10.0), np.full(n, 2.0), np.full(n, veg.SHRUB), np.tile([0.2, 0.4, 0.15], (n, 1)), rng.random(n))
    full = veg.trees_mesh(rng.random(n) * 100, rng.random(n) * 100, np.zeros(n), trees, light_from=10**9, max_trees=10**9)
    thin = veg.trees_mesh(rng.random(n) * 100, rng.random(n) * 100, np.zeros(n), trees, light_from=10**9, max_trees=125, rng=np.random.default_rng(0))
    assert len(thin["position"]) == len(full["position"]) // 4


def test_land_class_and_line_rules():
    assert veg.land_class({"landuse": "forest"}) == veg.FOREST and veg.land_class({"leisure": "park"}) == veg.PARK
    assert veg.land_class({"landuse": "farmland"}) == veg.OPEN and veg.land_class({"natural": "water"}) == 0
    assert of.line_width({"highway": "primary"}) == 13 and of.line_width({"highway": "residential", "lanes": "2"}) == 8.0
    assert of.line_width({"highway": "service", "width": "6.5"}) == 6.5 and of.line_width({"railway": "rail", "tracks": "2"}) == 9.0
    assert of.line_kind({"highway": "footway"}) == "foot" and of.line_kind({"highway": "platform"}) is None
    assert of.is_underground({"highway": "trunk", "tunnel": "yes"}) and of.is_underground({"railway": "subway", "layer": "-2"})
    assert not of.is_underground({"highway": "trunk", "bridge": "yes", "layer": "1"}) and of.is_bridge({"bridge": "viaduct"})


def test_leaf_type_of_the_area_decides_conifers():
    photo, _ = _photo()
    zero, none = np.zeros(photo.shape[:2], np.uint8), np.zeros(photo.shape[:2], bool)
    needle = veg.place_trees(photo, 1.0, zero, none, np.random.default_rng(5), leaf=np.full(photo.shape[:2], 0.92))
    unknown = veg.place_trees(photo, 1.0, zero, none, np.random.default_rng(5))
    assert np.mean(needle.kind == veg.CONIFER) > 0.8 and np.mean(unknown.kind == veg.CONIFER) < 0.1
