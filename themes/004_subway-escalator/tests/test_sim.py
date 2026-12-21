"""テーマ004 の計算の確認。"""

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))

import run  # noqa: E402
from station import scenarios as sc  # noqa: E402
from station.sim import Sim, effort_median, summarize  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))


def test_everyone_gets_out(cfg):
    """降りた人は全員、改札を出る(人数の保存)。"""
    for mode in sc.MODES:
        r = Sim(sc.make(cfg, mode, "base", 150), 5).run()
        assert r["finished"] and np.all(r["t_done"] > 0)
        assert np.all(r["t_top1"] <= r["t_top2"]) and np.all(r["t_top2"] <= r["t_done"])


def test_same_seed_same_result(cfg):
    a = summarize(Sim(sc.make(cfg, "walk_right", "base", 120), 7).run())
    b = summarize(Sim(sc.make(cfg, "walk_right", "base", 120), 7).run())
    assert a == b


def test_one_cell_one_person(cfg):
    """同じマスに 2 人いない。"""
    r = Sim(sc.make(cfg, "walk_right", "base", 200), 3, record=True).run()
    for snap in r["snaps"][::10]:
        on = snap[(snap[:, 0] >= 0) & (snap[:, 0] < 99)]
        assert len({tuple(x) for x in on.tolist()}) == len(on)


def test_nominal_capacity(cfg):
    """全部の段に 2 人ずつ乗れば、公称の 9,000 人/時(150 人/分)になる。1 段おきなら半分。"""
    esc = {"type": "escalator", "speed_mpm": 30, "lanes": 2}
    full = run.capacity(cfg, esc, "stand_both", 6, extra=lambda c: c["people"].__setitem__("adjacent_step_prob", 1.0))
    half = run.capacity(cfg, esc, "stand_both", 6, extra=lambda c: c["people"].__setitem__("adjacent_step_prob", 0.0))
    assert full == pytest.approx(150, rel=0.03)
    assert half == pytest.approx(75, rel=0.03)


def test_stairs_only_climbs_full_height(cfg):
    """全部階段なら、全員が 18 m を自分の足で上る。両側立ちでエスカレーターだけなら 0 m。"""
    r = Sim(sc.make(cfg, "walk_right", "stairs_only", 60), 1).run()
    S = cfg["station"]
    assert np.allclose(r["climbed"], S["rise1_m"] + S["rise2_m"], rtol=0.06)
    r = Sim(sc.make(cfg, "stand_both", "esc_for_stairs", 60), 1).run()
    assert np.all(r["climbed"] == 0)


def test_free_walk_share(cfg):
    """しんどさの中央値は、空いているとき歩く人が設定の割合になるように決まる。"""
    c = copy.deepcopy(cfg)
    c["trains"] = [{"side": 0, "t": 0.0, "alight": 2000}]
    sim = Sim(c, 1)
    med, crit = effort_median(c)
    share = np.mean([a.effort < crit for a in sim.agents])
    assert share == pytest.approx(c["people"]["effort"]["free_walk_share"], abs=0.03)


def test_moving_floor_carries_waiting_people(cfg):
    """⑥ 動く床の上で電車を待つ人は運ばれる。床が動かなければ運ばれない。"""
    wait = sc.with_waiting(16)
    assert Sim(sc.make(cfg, "walk_right", "through", 60, extra=wait), 1).run()["carried"] > 0
    assert Sim(sc.make(cfg, "walk_right", "base", 60, extra=wait), 1).run()["carried"] == 0
