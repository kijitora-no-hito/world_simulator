"""物理モデルの検証: 解析解・保存則・極端な条件。"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from commute import physics as ph  # noqa: E402


def test_cannon_vacuum_matches_analytic_range():
    # 空気抵抗なしなら飛距離は v²·sin(2θ)/g
    for v, ang in ((30, 45), (50, 30), (20, 60)):
        r = ph.cannon_shot(v, ang, cda=0.0)
        assert r["range_m"] == pytest.approx(v * v * math.sin(math.radians(2 * ang)) / ph.G, rel=1e-3)
        assert r["time_s"] == pytest.approx(2 * v * math.sin(math.radians(ang)) / ph.G, rel=1e-3)


def test_cannon_drag_shortens_and_saturates():
    assert ph.cannon_best(60)["range_m"] < 60 * 60 / ph.G
    # 初速を 10 倍にしても、空気抵抗のせいで飛距離は 10 倍よりずっと小さい
    assert ph.cannon_best(1000)["range_m"] < 5 * ph.cannon_best(100)["range_m"]


def test_cannon_landing_speed_below_terminal():
    # 高く上がって落ちてくる速さは終端速度を超えない
    mass, cda = 70.0, 0.15
    vt = math.sqrt(2 * mass * ph.G / (ph.RHO0 * cda))
    assert ph.cannon_shot(500, 80, mass, cda)["v_land"] <= vt * 1.02


def test_cannon_required_v0_roundtrip():
    v = ph.cannon_required_v0(300.0)
    assert ph.cannon_best(v)["range_m"] == pytest.approx(300.0, rel=0.02)
    assert ph.cannon_required_v0(50_000.0) is None


def test_barrel_accel_roundtrip():
    assert ph.barrel_accel_g(ph.v0_from_accel(9.0, 10.0), 10.0) == pytest.approx(9.0)


def test_steady_speed_balances_power():
    v = ph.steady_speed(150.0, 85.0, 0.03, 0.006, 0.5)
    assert v * ph.resist_force(v, 85.0, 0.03, 0.006, 0.5) == pytest.approx(150.0, rel=1e-6)


def test_steady_speed_coasting_and_stall():
    # 出力 0: 下りは終端速度、平地と上りは進まない
    v = ph.steady_speed(0.0, 80.0, -0.10, 0.01, 0.5)
    assert v == pytest.approx(math.sqrt(80.0 * ph.G * 0.09 / (0.5 * ph.RHO0 * 0.5)), rel=1e-4)
    assert ph.steady_speed(0.0, 80.0, 0.0, 0.01, 0.5) == 0.0
    assert ph.steady_speed(0.0, 80.0, -0.005, 0.01, 0.5) == 0.0   # 坂が摩擦より緩い


def test_uphill_slower_than_downhill():
    up = ph.steady_speed(100.0, 85.0, 0.03, 0.006, 0.5)
    down = ph.steady_speed(100.0, 85.0, -0.03, 0.006, 0.5)
    assert up < ph.steady_speed(100.0, 85.0, 0.0, 0.006, 0.5) < down


def test_power_from_flat_speed_roundtrip():
    p = ph.power_from_flat_speed(5.0, 85.0, 0.006, 0.5)
    assert ph.steady_speed(p, 85.0, 0.0, 0.006, 0.5) == pytest.approx(5.0, rel=1e-6)


def test_ebike_assist_fades_out():
    p = ph.ebike_power(100.0)
    assert p(5 / 3.6) == pytest.approx(300.0)      # 時速 10 km 未満は人力の 2 倍を上乗せ
    assert p(17 / 3.6) == pytest.approx(200.0)
    assert p(24 / 3.6) == pytest.approx(100.0)     # 時速 24 km で補助は 0


def test_tobler():
    assert ph.tobler_walk_kmh(0.0, 4.8) == pytest.approx(4.8)
    assert ph.tobler_walk_kmh(0.2) < ph.tobler_walk_kmh(0.0) < ph.tobler_walk_kmh(-0.05)


def test_glide():
    assert ph.glide_distance(1050.0, 8.0, 10.0) == pytest.approx(8000.0)
    assert ph.glide_distance(1050.0, 8.0, 10.0, headwind=5.0) == pytest.approx(4000.0)
    assert ph.glide_distance(1050.0, 8.0, 10.0, headwind=12.0) == 0.0
    assert ph.required_drop(8000.0, 8.0) == pytest.approx(1050.0)


def test_manning():
    assert ph.manning_velocity(0.04, 1.0, 0.01) == pytest.approx(2.5)


def test_zipline_energy():
    # 摩擦も空気抵抗も無ければ、終点の速さは高低差だけで決まる
    r = ph.zipline_span(500.0, 50.0, 0.03, mu=0.0, cda=0.0)
    assert r["arrived"] and r["v_end"] == pytest.approx(math.sqrt(1.0 + 2 * ph.G * 50.0), rel=1e-3)
    # 高低差が無ければ、たるみを下っても登り返せない
    assert not ph.zipline_span(500.0, 0.0, 0.03)["arrived"]
    assert ph.zipline_span(500.0, 100.0, 0.03)["arrived"]


def test_hitch_wait():
    assert ph.hitch_wait_mean_min(600.0, 0.01) == pytest.approx(10.0)
    assert ph.hitch_wait_mean_min(0.0, 0.01) == math.inf


def test_heat_balance_rest_and_exercise():
    # 涼しい日に座っているだけなら汗は要らない
    rest = ph.heat_balance(1.2 * 1.163 * 70, 0.0, 15.0, 0.5, 0.6, 1.0)
    assert float(rest["sweat_g_h"]) == 0.0
    # 同じ運動なら、暑いほど・風が弱いほど・厚着なほど汗が増える
    base = float(ph.heat_balance(500.0, 100.0, 25.0, 5.0, 0.6, 0.5)["sweat_g_h"])
    assert base > 0
    assert float(ph.heat_balance(500.0, 100.0, 32.0, 5.0, 0.6, 0.5)["sweat_g_h"]) > base
    assert float(ph.heat_balance(500.0, 100.0, 25.0, 1.0, 0.6, 0.5)["sweat_g_h"]) > base
    assert float(ph.heat_balance(500.0, 100.0, 25.0, 5.0, 0.6, 1.2)["sweat_g_h"]) > base
    # 湿度が高いと蒸発の上限が下がり、ぬれ率が上がる
    dry, humid = (ph.heat_balance(500.0, 100.0, 30.0, 5.0, rh, 0.5) for rh in (0.3, 0.9))
    assert float(humid["e_max_w"]) < float(dry["e_max_w"]) and float(humid["wettedness"]) > float(dry["wettedness"])
    # 汗の量は、蒸発でまかなう熱 ÷ 蒸発熱(エネルギーの釣り合い)
    hb = ph.heat_balance(500.0, 100.0, 25.0, 5.0, 0.6, 0.5)
    assert float(hb["sweat_g_h"]) == pytest.approx(float(hb["e_req_w"]) * 3600 / ph.LATENT_J_PER_G)


def test_heat_balance_typical_sweat_rate():
    # 30 ℃ でのランニング(約 10 MET)は、実測でよく言われる 1 時間 0.5〜1.5 L の範囲に入る
    g = float(ph.heat_balance(9.8 * 1.163 * 70, 0.0, 30.0, 2.7, 0.6, 0.3)["sweat_g_h"])
    assert 500 < g < 1500


def test_clothing_clo():
    assert ph.clothing_clo(-5.0) == pytest.approx(1.2) and ph.clothing_clo(30.0) == pytest.approx(0.5)
    assert 0.5 < float(ph.clothing_clo(15.0)) < 1.2
