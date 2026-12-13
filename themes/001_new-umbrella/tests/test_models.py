"""モデルの妥当性確認: 解析解・保存則・極端な条件と比べる。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from umbrella import drops, flight, geometry, rain, structure, wetting  # noqa: E402


def test_drop_bins_sum_to_rain_rate():
    _, _, flux = rain.drop_bins(10.0)
    assert flux.sum() * 3.6e6 == pytest.approx(10.0)


def test_no_umbrella_no_wind_equals_plan_area():
    """傘なし・無風なら、受水量 = 雨量 × 上から見た投影面積。"""
    body = geometry.make_body()
    rates = wetting.wetting_rates(body, None, 0.0, 10.0)
    # 上から見えるのは胴の楕円(頭は胴の内側)と、胴からはみ出す靴の部分
    torso = np.pi * 0.12 * 0.21
    expected_min = torso * 10e-3 / 60 * 1e6  # mL/分
    assert rates["上半身"] == pytest.approx(expected_min, rel=0.05)
    assert rates["太もも"] == 0.0 and rates["すね"] == 0.0


def test_umbrella_keeps_dry_without_wind():
    body = geometry.make_body()
    umb = geometry.make_umbrella(0.5, 0.25)
    rates = wetting.wetting_rates(body, umb, 0.0, 10.0)
    assert rates["全身"] == 0.0


def test_wind_wets_legs_under_standard_umbrella():
    body = geometry.make_body()
    umb = geometry.make_umbrella(0.5, 0.25)
    assert wetting.wetting_rates(body, umb, 8.0, 10.0)["下半身"] > 0


def test_drop_reaches_terminal_velocity():
    """静止空気中に置いた雨粒は終端速度に達する。"""
    vt = 6.5
    still = lambda x, z: (np.zeros_like(x), np.zeros_like(x))
    res = drops.trace([-5.0], [50.0], [0.0], [0.0], vt, still, t_max=4.0, umbrella=False, record_every=1)
    (x1, z1), (x2, z2) = res.paths[-201], res.paths[-1]
    assert (z1[0] - z2[0]) / (200 * 5e-4) == pytest.approx(vt, rel=0.01)


def test_beam_fem_matches_cantilever():
    """片持ち梁の等分布荷重: 先端たわみ qL^4/8EI、根元モーメント qL^2/2。"""
    L, EI, q = 0.5, 2.0, 3.0
    # x=0 と微小距離の2点支持で固定端を近似する代わりに、張り出し梁の解析解と比べる
    a = 0.2
    s, w, m, r = structure.beam_fem(L, EI, [0.0, a], lambda x: q * np.ones_like(np.asarray(x, dtype=float)))
    overhang = L - a
    assert np.abs(m).max() == pytest.approx(q * overhang**2 / 2, rel=1e-3)
    # 張り出し梁の先端たわみ: q c^3 (4a + 3c)/(24EI) - q a^3 c/(24EI)
    c = overhang
    expected = q * c**3 * (4 * a + 3 * c) / (24 * EI) - q * a**3 * c / (24 * EI)
    assert abs(w[-1]) == pytest.approx(expected, rel=1e-3)
    assert r.sum() == pytest.approx(-q * L, rel=1e-6)


def test_hover_power_matches_momentum_theory():
    T, rho, A = 1000.0, 1.225, 2.0
    assert flight.rotor_power(T, rho, A, 0.0, 1.0, 1.0) == pytest.approx(T**1.5 / np.sqrt(2 * rho * A))


def test_isa_sea_level_and_tropopause():
    assert flight.isa(0)[0] == pytest.approx(1.225, rel=1e-3)
    assert flight.isa(11000)[0] == pytest.approx(0.3639, rel=1e-2)


@pytest.mark.parametrize("wind,vt", [(5.0, 9.0), (5.0, 3.0), (10.0, 6.0)])
def test_2d_straight_flux_matches_geometry(wind, vt):
    """一様風では、縁の下をくぐった雨粒だけが下半身に当たる(幾何学的に求まる)。"""
    low, _ = drops.lower_body_flux(wind, [vt], [1.0], drops.uniform_wind(wind))
    rim_x = drops.CANOPY_XC - drops.CANOPY_R
    z_max = min(drops.WAIST_Z, drops.CANOPY_RIM_Z - (drops.BODY_FRONT_X - rim_x) * vt / wind)
    assert low == pytest.approx(wind / vt * max(z_max, 0.0), rel=0.03)
