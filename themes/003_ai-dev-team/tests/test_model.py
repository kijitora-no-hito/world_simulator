"""開発シミュレーションの検証: 解析的に答えがわかる条件、収支、極端な条件、再現性。"""

import copy
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from devsim import model as M  # noqa: E402

SOLO = {"humans": 1, "ai_users": 0, "agents_per_user": 0}
IDEAL = {"process": {"skill_sigma": 0.0, "defects_per_h": 0.0, "conflict_rate": 0.0, "coordination": {"enabled": False}},
         "genre": {"wait_prob": 0.0, "redo_prob": 0.0}, "lifecycle": {"enabled": False}}


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))


def run(cfg, genre="ec", pm=6.0, existing=False, team=SOLO, seed=1, over=None):
    return M.Simulation(cfg, genre, pm, existing, team, seed, over).run()


@pytest.mark.parametrize("genre,existing", [("ec", False), ("enterprise", True), ("traffic", False), ("game", True)])
def test_ideal_solo_matches_nominal_size(cfg, genre, existing):
    """1 人・調整なし・欠陥なしなら、期間は名目の規模に一致する(1 時間刻みの丸めだけずれる)。"""
    r = run(cfg, genre, 6.0, existing, over=IDEAL)
    assert r["finished"]
    assert r["months"] == pytest.approx(6.0, abs=0.02)


def test_time_and_defects_are_conserved(cfg):
    r = run(cfg, "game", 12.0, True, {"humans": 4, "ai_users": 2, "agents_per_user": 3})
    assert sum(v for k, v in r.items() if k.startswith("h_")) == pytest.approx(r["hours"] * r["humans"])
    found = sum(r[f"n_found_{k}"] for k in ("check", "areview", "review", "verify", "accept"))
    assert r["n_defects"] == found + r["n_escaped"]
    assert r["n_escaped"] == r["latent_left"]


def test_same_seed_same_result(cfg):
    team = {"humans": 3, "ai_users": 3, "agents_per_user": 2}
    assert run(cfg, team=team, seed=7) == run(cfg, team=team, seed=7)
    assert run(cfg, team=team, seed=7)["hours"] != run(cfg, team=team, seed=8)["hours"]


def test_all_tasks_finish_with_many_agents(cfg):
    r = run(cfg, "enterprise", 12.0, True, {"humans": 1, "ai_users": 1, "agents_per_user": 50})
    assert r["finished"]


def test_coordination_overhead_grows_with_team(cfg):
    c = cfg["process"]["coordination"]
    vals = [M.coordination_overhead(n, c) for n in (1, 2, 5, 7, 8, 50, 400)]
    assert vals == sorted(vals)
    assert vals[-1] <= c["max"]


def test_agent_success_falls_with_task_length():
    p = [M.agent_success_prob(h, 8.0, 0.9) for h in (1, 4, 8, 16, 64)]
    assert p == sorted(p, reverse=True)
    assert p[2] == pytest.approx(0.5)


def test_useless_agent_is_worse_than_no_agent(cfg):
    """必ず失敗し、立て直しに実装と同じ手間がかかるエージェントは、使わないほうが速い。"""
    bad = {"ai": {"horizon_h": 1e-6, "rescue_ratio": 1.2, "spec_speedup": 1.0}, "genre": {"auto_share": 0.0}}   # 仕様と検証の助けは切って、実装だけを比べる
    a = run(cfg, pm=6.0, team={"humans": 1, "ai_users": 1, "agents_per_user": 1}, over=bad)
    b = run(cfg, pm=6.0)
    assert a["hours"] > b["hours"]


def test_perfect_agent_is_bounded_by_human_work(cfg):
    """エージェントが無限に速く、失敗しなくても、人がやる工程(仕様・確認など)の分は残る。"""
    over = copy.deepcopy(IDEAL)
    over["ai"] = {"agent_speed": 1e9, "horizon_h": 1e9, "spec_speedup": 1.0, "switch_cost": 0.0}
    r = run(cfg, "ec", 6.0, team={"humans": 1, "ai_users": 1, "agents_per_user": 8}, over=over)
    G, A, P = cfg["genres"]["ec"], cfg["ai"], cfg["process"]
    per_size_all = G["req_ratio"] + G["spec_ratio"] + 1.0 + P["review_ratio"] + G["test_ratio"]
    per_size_human = G["req_ratio"] + G["spec_ratio"] + A["steer_ratio"] + A["check_ratio"] + G["test_ratio"] * (1 - G["auto_share"])
    assert r["months"] == pytest.approx(6.0 * per_size_human / per_size_all, rel=0.03)


def test_requirements_cannot_be_rushed(cfg):
    """要件定義は顧客の都合で進む。人やエージェントを増やしても、決めた最短の期間より短くならない。"""
    floor = cfg["lifecycle"]["req_pace_coef"] * 12.0 ** (1 / 3)
    for team in (SOLO, {"humans": 6, "ai_users": 6, "agents_per_user": 4}):
        r = run(cfg, "enterprise", 12.0, team=team)
        assert r["req_months"] >= floor * 0.95


def test_longer_projects_get_more_change_requests(cfg):
    slow = run(cfg, "ec", 12.0, team=SOLO)
    fast = run(cfg, "ec", 12.0, team={"humans": 6, "ai_users": 0, "agents_per_user": 0})
    assert slow["months"] > fast["months"]
    assert slow["n_changes"] > fast["n_changes"]


def test_step_with_reduced_availability_is_slower_and_conserves_time(cfg):
    a = M.Simulation(cfg, "ec", 3.0, False, SOLO, 3)
    b = M.Simulation(cfg, "ec", 3.0, False, SOLO, 3)
    b.avail = [0.5]
    ra, rb = a.run(), b.run()
    assert rb["hours"] > ra["hours"] * 1.3
    assert sum(v for k, v in rb.items() if k.startswith("h_")) == pytest.approx(rb["hours"])


def test_selective_delegation_keeps_hard_tasks(cfg):
    """「選んで任せる」では、既存コードの難しい作業の一部を人が自分でやる。新規開発ではほぼ全部任せる。"""
    team = {"humans": 1, "ai_users": 1, "agents_per_user": 2}
    over = {"ai": {"select": True, "split": True}}
    old = run(cfg, "traffic", 6.0, True, team, over=over)
    new = run(cfg, "ec", 6.0, False, team, over=over)
    assert old["n_kept_by_human"] > new["n_kept_by_human"]


def test_manager_agent_takes_over_steering(cfg):
    """管理役のエージェントを置くと、人が指示に使う時間が減り、既定(置かない)の結果は変わらない。"""
    team = {"humans": 1, "ai_users": 1, "agents_per_user": 8}
    base = dict(cfg["styles"]["hierarchy"]["ai"])
    plain = run(cfg, "ec", 12.0, False, team, over={"ai": base})
    managed = run(cfg, "ec", 12.0, False, team, over={"ai": dict(cfg["styles"]["manager"]["ai"])})
    assert managed["finished"] and plain["finished"]
    assert managed["h_steer"] < plain["h_steer"] * 0.6
    assert run(cfg, "ec", 12.0, False, team, over={"ai": {**base, "manager": False}})["months"] == plain["months"]


def test_inhouse_has_no_customer_minimum(cfg):
    """自社開発(顧客の都合で決まる最短の期間が無い)では、要件定義と受入の期間が短くなる。"""
    I = cfg["inhouse"]
    team = {"humans": 4, "ai_users": 4, "agents_per_user": 2}
    client = run(cfg, "ec", 12.0, False, team)
    own = run(cfg, "ec", 12.0, False, team, over={"lifecycle": I["lifecycle"], "genre": I["genre"]})
    assert own["finished"]
    assert own["req_months"] < client["req_months"]
    assert own["accept_months"] < client["accept_months"]
    assert own["months"] < client["months"]


def test_incidents_lower_reputation(cfg):
    """納品後の不具合が 1 件表に出ると、評判が設定の倍率(rep_incident)だけ下がる。"""
    from devsim import business as Bz
    sb = Bz.SoloBusiness(cfg, "claude_steady", 7, Bz.solo_estimates(cfg, "claude_steady"))
    before = sb.reputation
    sb.incidents.append((0.0, 5.0))          # (起きる時刻, 対応にかかる時間)
    sb.step()
    assert sb.reputation == pytest.approx(before * cfg["business"]["solo"]["rep_incident"])
    assert sb.incident_left > 0


def test_manager_agents_are_part_of_the_pool(cfg):
    """管理役は手持ちのエージェントの内訳: 10 体なら 2 体が管理役で、作業役は 8 体。1 体では管理役を置けない。"""
    from devsim.model import Simulation, manager_count

    share = cfg["ai"]["manager_share"]
    assert manager_count(10, share) == 2 and manager_count(1, share) == 0 and manager_count(2, share) == 1
    ai = dict(cfg["styles"]["manager"]["ai"])
    sim = Simulation(cfg, "ec", 3.0, False, {"humans": 1, "ai_users": 1, "agents_per_user": 10}, 1, {"ai": ai})
    assert (sim.humans[0].managers, sim.humans[0].workers) == (2, 8) and sim.managed
    sim.record = True
    sim.run()
    assert all(len(f["agents"][0]) == 10 for f in sim.frames)
    assert any(x and x[0] == "manage" for f in sim.frames for x in f["agents"][0][8:])
    assert not any(x and x[0] == "manage" for f in sim.frames for x in f["agents"][0][:8])
    one = Simulation(cfg, "ec", 3.0, False, {"humans": 1, "ai_users": 1, "agents_per_user": 1}, 1, {"ai": ai})
    assert not one.managed and one.humans[0].workers == 1


def test_novice_applies_to_open_jobs_and_may_quit(cfg):
    """未経験から始める型: 講座の代金を最初に払う。応募が通らなければ受注はなく、決めた月数でやめる。通る確率 1 なら仕事が取れる。"""
    import copy

    from devsim.business import SoloBusiness, solo_estimates

    c = copy.deepcopy(cfg)
    A = c["business"]["solo"]["archetypes"]["novice_school"]
    est = solo_estimates(c, "novice_school", 1)
    A["crowd"]["win_rate"] = 0.0
    r = SoloBusiness(c, "novice_school", 1, est).run(12)
    assert r["won"] == 0 and r["quit_month"] == pytest.approx(A["crowd"]["give_up_months"]) and r["cash"][0] == -A["upfront_cost"]
    assert r["n_proposals"] == A["crowd"]["proposals_per_month"] * A["crowd"]["give_up_months"]
    assert r["total"] < -A["upfront_cost"] + 1 and sum(r["profit"][7:]) == 0          # やめたあとは、出ていくお金もない
    A["crowd"]["win_rate"] = 1.0 / A["reputation0"]
    r = SoloBusiness(c, "novice_school", 1, est).run(12)
    assert r["quit_month"] is None and r["delivered"] > 0 and r["first_win_month"] < 1.0
    assert r["reputation_end"] > A["reputation0"]
