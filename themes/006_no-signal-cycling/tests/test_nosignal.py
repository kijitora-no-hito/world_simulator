"""テーマ006 の道路網の計算のテスト(小さな人工の道路網で確かめる)。"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from nosignal import network as nw  # noqa: E402
from nosignal.routes import write_gpx  # noqa: E402

RULE = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))["rideable"]


def make(xy, edges, signal=(), oneway=(), layers=None):
    """点の座標と辺から、小さな道路網を作る。oneway は一方通行の辺の番号。"""
    xy = np.asarray(xy, float)
    eu, ev = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    n, m = len(xy), len(edges)
    ebwd = np.ones(m, bool)
    ebwd[list(oneway)] = False
    elayer = np.zeros(m, int) if layers is None else np.asarray(layers)
    mask = np.zeros(n, dtype=np.int64)
    np.bitwise_or.at(mask, eu, 1 << (elayer + 8))
    np.bitwise_or.at(mask, ev, 1 << (elayer + 8))
    sig = np.zeros(n, bool)
    sig[list(signal)] = True
    return nw.Network(np.arange(n), xy[:, 0] * 1e-5, xy[:, 1] * 1e-5, xy[:, 0], xy[:, 1], eu, ev, np.hypot(*(xy[eu] - xy[ev]).T),
                      np.ones(m, bool), ebwd, np.zeros(m, int), elayer, [{"id": 1, "tags": {"highway": "residential"}}],
                      sig, np.zeros(n, bool), np.zeros(n, bool), mask)


def test_rideable_rules():
    assert nw.rideable({"highway": "residential"}, RULE)
    assert nw.rideable({"highway": "cycleway"}, RULE)
    assert not nw.rideable({"highway": "motorway"}, RULE)
    assert not nw.rideable({"highway": "footway"}, RULE)                       # 歩道は、自転車可と書かれていなければ走らない
    assert nw.rideable({"highway": "footway", "bicycle": "yes"}, RULE)
    assert not nw.rideable({"highway": "trunk", "bicycle": "no"}, RULE)
    assert not nw.rideable({"highway": "primary", "motor_road": "yes"}, RULE)
    assert not nw.rideable({"highway": "service", "service": "driveway"}, RULE)
    assert not nw.rideable({"highway": "residential", "access": "private"}, RULE)


def test_oneway_is_respected():
    assert nw.directions({"highway": "residential"}, RULE) == (True, True)
    assert nw.directions({"highway": "residential", "oneway": "yes"}, RULE) == (True, False)
    assert nw.directions({"highway": "residential", "oneway": "-1"}, RULE) == (False, True)
    assert nw.directions({"highway": "residential", "oneway": "yes", "oneway:bicycle": "no"}, RULE) == (True, True)


def test_signal_splits_the_network():
    """一直線の道の途中に信号があると、信号なしで行き来できる範囲は 2 つに分かれる。"""
    net = make([(0, 0), (100, 0), (200, 0), (300, 0), (400, 0)], [(0, 1), (1, 2), (2, 3), (3, 4)], signal=[2])
    blocked = nw.blocked_nodes(net, 0.0)
    lab, length = nw.components(net, nw.edge_mask(net, blocked))
    assert blocked.tolist() == [False, False, True, False, False]
    assert length[:2].tolist() == [100.0, 100.0] and lab[2] == -1 and lab[0] != lab[4]


def test_buffer_blocks_nearby_nodes_on_the_same_layer_only():
    """信号から 20 m 以内の点も信号ありとする。ただし立体交差(段が違う道)の点は除く。"""
    xy = [(0, 0), (15, 0), (100, 0), (0, 10), (50, 10)]
    net = make(xy, [(0, 1), (1, 2), (3, 4)], signal=[0], layers=[0, 0, 1])
    blocked = nw.blocked_nodes(net, 20.0)
    assert blocked.tolist() == [True, True, False, False, False]


def test_one_way_loop_is_one_component_and_dead_end_is_not():
    """一方通行の輪は行って戻れるので 1 つの範囲。一方通行で入るだけの行き止まりは範囲に入らない。"""
    xy = [(0, 0), (100, 0), (100, 100), (0, 100), (200, 0)]
    net = make(xy, [(0, 1), (1, 2), (2, 3), (3, 0), (1, 4)], oneway=[0, 1, 2, 3, 4])
    lab, length = nw.components(net, np.ones(5, bool))
    assert length[0] == 400.0 and lab[:4].tolist() == [0, 0, 0, 0] and lab[4] == -1
    path, d = nw.shortest(nw.directed_graph(net, np.ones(5, bool)), 1, 0)
    assert path == [1, 2, 3, 0] and d == 300.0                                  # 逆走せず、輪を回る


def test_fewest_signals_prefers_a_detour():
    """信号を通る近道より、信号のない遠回りを選ぶ。"""
    xy = [(0, 0), (100, 0), (200, 0), (0, 300), (200, 300)]
    net = make(xy, [(0, 1), (1, 2), (0, 3), (3, 4), (4, 2)], signal=[1])
    blocked = nw.blocked_nodes(net, 0.0)
    path = nw.fewest_signals(net, blocked, 0, 2, 100000.0)
    assert path == [0, 3, 4, 2] and nw.signal_count(blocked, path) == 0
    assert nw.signal_count(blocked, [0, 1, 2]) == 1


def test_gpx_is_well_formed(tmp_path):
    f = tmp_path / "r.gpx"
    write_gpx(f, "試し <1>", np.array([139.7, 139.71]), np.array([35.6, 35.61]), "説明 & 注意", [(139.7, 35.6, "踏切")])
    root = ET.parse(f).getroot()
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    assert len(root.findall(".//g:trkpt", ns)) == 2 and root.find("g:wpt/g:name", ns).text == "踏切"
    assert root.find("g:trk/g:name", ns).text == "試し <1>"


def test_tidy_loop_removes_spur_and_double_lap():
    """枝(行って戻るだけ)と 2 周めを取り除き、輪だけを残す。"""
    xy = [(0, 0), (100, 0), (100, 100), (0, 100), (200, 0)]
    net = make(xy, [(0, 1), (1, 2), (2, 3), (3, 0), (1, 4)])
    spur = nw.tidy_loop(net, [0, 1, 4, 1, 2, 3, 0])
    assert sorted(spur[:-1]) == [0, 1, 2, 3] and spur[0] == spur[-1]
    twice = nw.tidy_loop(net, [0, 1, 2, 3, 0, 1, 2, 3, 0])
    assert len(twice) == 5 and twice[0] == twice[-1]
