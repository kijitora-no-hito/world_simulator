"""テーマ005 の計算の確認。"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from humanoid import cost as C  # noqa: E402
from humanoid import energy as E  # noqa: E402
from humanoid import scale as S  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))


def test_energy_adds_up(cfg):
    """1 日の電力量は、状態ごとの電力 × 時間の和。予定に無い時間は待機になる。"""
    d = E.daily_kwh(cfg["robot"], cfg["schedules"]["home"], 66.5)
    assert sum(d["hours"].values()) == pytest.approx(24.0)
    assert d["total"] == pytest.approx(sum(d["power_w"][k] * d["hours"][k] for k in d["hours"]) / 1000)


def test_standalone_battery_is_self_consistent(cfg):
    """求めた電池を積んだ機体で 1 日動くと、ちょうどその電池(の使える分)を使い切る。"""
    r, sch = cfg["robot"], cfg["schedules"]["active24"]
    s = E.standalone_battery(r, sch)
    assert E.daily_kwh(r, sch, s["mass_kg"])["total"] == pytest.approx(s["battery_kwh"] * r["usable_fraction"], rel=1e-6)
    assert s["battery_kg"] > E.battery_mass(r, r["battery_kwh"])


def test_human_cot_gives_human_power(cfg):
    """移動コスト 0.2、60 kg、毎秒 1 m なら、歩く出力は約 118 W。"""
    assert E.human_daily(cfg["human"])["walk_w"] == pytest.approx(0.2 * 60 * 9.8)


def test_cost_scales_with_price_and_productivity(cfg):
    c = cfg["cost"]
    v = {k: c[k]["mid"] for k in C.KEYS}
    a = C.per_human_hour(c, 4.0, v)
    b = C.per_human_hour(c, 4.0, dict(v, productivity=v["productivity"] * 2))
    assert b["total"] == pytest.approx(a["total"] / 2)
    price = C.break_even_price(c, 4.0, 3000.0)
    assert C.per_human_hour(c, 4.0, dict(v, price_yen=price))["total"] == pytest.approx(3000.0)


def test_cost_sampling_is_reproducible(cfg):
    a = C.sample(cfg["cost"], 100, np.random.default_rng(1))
    b = C.sample(cfg["cost"], 100, np.random.default_rng(1))
    assert all(np.array_equal(a[k], b[k]) for k in C.KEYS)
    assert a["price_yen"].min() >= cfg["cost"]["price_yen"]["low"] and a["price_yen"].max() <= cfg["cost"]["price_yen"]["high"]


def test_square_cube_law(cfg):
    """長さを 2 倍にすると、質量は 8 倍、接地圧は 2 倍、上下の加速度は変わらない。"""
    g = cfg["giant"]
    a, b = S.scaled(g, 1.7), S.scaled(g, 3.4)
    assert b["mass_kg"] == pytest.approx(8 * a["mass_kg"])
    assert b["foot_pressure_kpa"] == pytest.approx(2 * a["foot_pressure_kpa"])
    assert b["accel_g"] == pytest.approx(a["accel_g"])
    assert a["stress_ratio"] == pytest.approx(1.0)


def test_tube_design_meets_both_limits(cfg):
    """設計した管は、たわみと強さの両方を満たす。作れない素材は、中実でも足りない。"""
    from humanoid import materials as M
    link = cfg["materials"]["link"]
    for m in cfg["materials"]["table"].values():
        d = M.design_link(link, m)
        if d["feasible"]:
            assert d["stress_mpa"] <= d["allow_mpa"] * 1.0001
            assert d["deflection_mm"] <= link["length_m"] / link["deflection_ratio"] * 1000 * 1.0001
            assert d["wall_mm"] >= link["min_wall_m"] * 1000 - 1e-9
        else:
            assert d["need_over_solid"] > 1.0


def test_town_no_failures_no_shortage(cfg):
    """故障せず、充電器も家にあれば、全部のロボットがいつも動け、予定をほぼこなす。まちの充電器は使われない。"""
    from humanoid import town
    r = town.simulate(cfg, 1, 0.02, mtbf_h=1e12, home_charger_share=1.0, days=3)
    assert r["availability"] == pytest.approx(1.0)
    assert r["failures_per_robot_year"] == 0
    assert r["kwh_public_share"] == 0 and r["queue_max"] == 0
    assert r["trip_done"] > 0.95


def test_town_counts_and_reproducibility(cfg):
    """どの時刻も、状態ごとの台数の合計はロボットの数。同じ種なら同じ結果。"""
    from humanoid import town
    a = town.simulate(cfg, 3, 0.02, days=3)
    b = town.simulate(cfg, 3, 0.02, days=3)
    assert (a["series"].sum(axis=1) == a["robots"]).all()
    assert a["task_done"] == b["task_done"] and a["failures_per_robot_year"] == b["failures_per_robot_year"]


def test_town_more_technicians_shorter_wait(cfg):
    """技術者を増やすと、修理の待ち時間は延びない。充電器を増やすと、充電の待ち時間は延びない。"""
    from humanoid import town
    few = town.simulate(cfg, 5, 0.1, technicians_per_1000=2.0, days=7)
    many = town.simulate(cfg, 5, 0.1, technicians_per_1000=40.0, days=7)
    assert many["repair_wait_h"] <= few["repair_wait_h"]
    lo = town.simulate(cfg, 5, 0.1, public_chargers_per_1000=5.0, days=7)
    hi = town.simulate(cfg, 5, 0.1, public_chargers_per_1000=200.0, days=7)
    assert hi["charger_wait_min"] <= lo["charger_wait_min"]


def test_giant_upkeep(cfg):
    """維持費は、等身大と同じ質量あたりの値段から決まり、内訳の和が合計になる。置き場所は、寝かせるほうが広い。"""
    gt = cfg["giant_town"]
    up = S.upkeep(cfg["robot"], cfg["cost"], gt, 800.0)
    assert up["price_yen"] == pytest.approx(up["yen_per_kg"] * gt["mass_kg"])
    assert up["total_yen_year"] == pytest.approx(up["maintenance_yen_year"] + up["depreciation_yen_year"] + up["electricity_yen_year"])
    assert up["electricity_yen_year"] == pytest.approx(800.0 * gt["walk_h_per_day"] * cfg["cost"]["days_per_year"] * cfg["cost"]["electricity_yen_per_kwh"])
    assert up["lie_m2"] > up["stand_m2"] > 0


def test_giant_breakthroughs(cfg):
    """重さの打ち消しは、足を着く力と、道が想定する車輪の力の比から決まる。"""
    b = {x["item"]: x for x in S.breakthroughs(cfg["giant"], cfg["giant_town"])}
    gt = cfg["giant_town"]
    force = gt["mass_kg"] * 9.8 / 1000 * gt["dynamic_factor"]
    assert b["重さの打ち消し(反重力)"]["factor"] == pytest.approx(force / gt["design_wheel_kn"])
    assert b["骨組みの素材"]["factor"] == pytest.approx(gt["height_m"] / cfg["giant"]["ref_height_m"])
