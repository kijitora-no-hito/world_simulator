"""年間集計の検証: 極端な条件と再現性。"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from commute import evaluate as ev  # noqa: E402
from commute import modes as md  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    P = yaml.safe_load((HERE / "config" / "modes.yaml").read_text(encoding="utf-8"))
    for R in cfg["regions"].values():
        R["_work_days"] = cfg["commuter"]["work_days_per_year"]
    return cfg, P


def trips(cfg, P, key, seed=1, n=2400):
    R = cfg["regions"][key]
    days = md.make_days(R, n, np.random.default_rng(seed))
    return {m["id"]: md.MODELS[m["id"]](R, P, days, np.random.default_rng([seed, j])) for j, m in enumerate(cfg["modes"])}, days


def test_all_modes_run_in_all_regions(setup):
    cfg, P = setup
    for key in cfg["regions"]:
        ts, days = trips(cfg, P, key)
        for name, t in ts.items():
            if t.feasible:
                assert t.t_go.shape == (days.n,) and np.all(np.isfinite(t.t_go)) and np.all(t.t_go >= 0), name
                assert t.one_way or np.all(t.t_back >= 0), name


def test_same_seed_same_result(setup):
    cfg, P = setup
    a, _ = trips(cfg, P, "urban", seed=7)
    b, _ = trips(cfg, P, "urban", seed=7)
    assert np.array_equal(a["car"].t_go, b["car"].t_go) and np.array_equal(a["hitchhike"].t_go, b["hitchhike"].t_go)


def test_walk_time_is_distance_over_speed(setup):
    cfg, P = setup
    ts, _ = trips(cfg, P, "urban")
    assert ts["walk"].t_go[0] == pytest.approx(8.0 / 4.8 * 60.0)


def test_mountain_uphill_return_is_slower(setup):
    cfg, P = setup
    ts, _ = trips(cfg, P, "mountain")
    for name in ("walk", "bicycle", "horse", "ski"):
        assert ts[name].t_back.mean() > ts[name].t_go.mean(), name


def test_never_available_equals_fallback_plus_fixed(setup):
    # 1 日も使えない手段は、代わりの手段の成績に自分の固定費を足したものになる
    cfg, P = setup
    wd = cfg["commuter"]["work_days_per_year"]
    ts, days = trips(cfg, P, "rural")
    car = ts["car"]
    ghost = md.Trip(avail=np.zeros(days.n, bool), t_go=np.zeros(days.n), t_back=np.zeros(days.n), fixed={"x": 12345.0})
    a, b = ev.annual(ghost, car, P, wd), ev.annual(car, None, P, wd)
    assert a["go_mean"] == pytest.approx(b["go_mean"])
    assert ev.money(a) == pytest.approx(ev.money(b) + 12345.0)
    assert a["fatal"] == pytest.approx(b["fatal"])


def test_one_way_mode_returns_by_fallback(setup):
    cfg, P = setup
    wd = cfg["commuter"]["work_days_per_year"]
    ts, _ = trips(cfg, P, "mountain")
    a = ev.annual(ts["raft"], ts["car"], P, wd)
    assert a["back_mean"] == pytest.approx(ts["car"].t_back.mean())
    assert a["fb_share"] > 0.5


def test_pass_caps_fares(setup):
    cfg, P = setup
    wd = cfg["commuter"]["work_days_per_year"]
    ts, _ = trips(cfg, P, "urban")
    a = ev.annual(ts["train"], None, P, wd)
    assert a["cost_variable"] == pytest.approx(min(ts["train"].pass_year, 2 * wd * cfg["regions"]["urban"]["rail_fare_yen"]))


def test_health_reduction_is_capped(setup):
    _, P = setup
    assert ev.health_reduction({"walk_min": 1e9}, P["health"]) == pytest.approx(P["health"]["walk"]["cap"])
    assert ev.health_reduction({}, P["health"]) == 0.0
    # 週 168 分の徒歩で 11% 減(HEAT の基準点)
    assert ev.health_reduction({"walk_min": 168 * 52}, P["health"]) == pytest.approx(0.11)


def test_generalized_parts_sum(setup):
    cfg, P = setup
    ts, _ = trips(cfg, P, "urban")
    g = ev.generalized(ev.annual(ts["car"], None, P, 240), **cfg["valuation"]["central"])
    assert g["total"] == pytest.approx(sum(v for k, v in g.items() if k != "total"))


def test_effort_off_means_no_sweat_no_fatigue(setup):
    import copy
    cfg, P = setup
    P0 = copy.deepcopy(P)
    P0["effort"]["enabled"] = False
    on, _ = trips(cfg, P, "urban")
    off, _ = trips(cfg, P0, "urban")
    a_on, a_off = ev.annual(on["bicycle"], on["train"], P, 240), ev.annual(off["bicycle"], off["train"], P0, 240)
    assert a_off["effort_met_h"] == 0 and a_off["sweat_l"] == 0 and a_off["cost_sweat"] == 0
    assert a_on["effort_met_h"] > 0 and a_on["sweat_l"] > 0
    # 汗だくの日の着替えの分だけ、行きが長くなる
    assert a_on["go_mean"] >= a_off["go_mean"]
    # 座っているだけの手段は疲労を数えない
    assert ev.annual(on["taxi"], None, P, 240)["effort_met_h"] == 0


def test_fatigue_scales_with_coefficient(setup):
    cfg, P = setup
    ts, _ = trips(cfg, P, "urban")
    a = ev.annual(ts["walk"], None, P, 240)
    c = dict(cfg["valuation"]["central"])
    g0 = ev.generalized(a, **{**c, "fatigue_per_met_hour": 0.0})
    g1 = ev.generalized(a, **{**c, "fatigue_per_met_hour": 1.0})
    assert g0["疲労"] == 0
    # 徒歩は基準を 1 MET 超える想定なので、係数 1 なら疲労は「歩いた時間 × 時間価値」
    met_over = P["effort"]["met"]["walk"] - P["effort"]["ref_met"]
    hours = 240 * (float(ts["walk"].t_go.mean()) + float(ts["walk"].t_back.mean())) / 60
    assert g1["疲労"] == pytest.approx(c["time_yen_per_hour"] * met_over * hours, rel=0.02)
    assert g1["total"] - g0["total"] == pytest.approx(g1["疲労"])
