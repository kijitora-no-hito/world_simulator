"""アニメーション用に、1 つの案件の経過(誰が何をしていたか・何が起きたか)を 1 時間ごとに記録する。"""

from __future__ import annotations

from .model import HOURS_PER_MONTH, Simulation


def record(cfg: dict, genre: str, pm: float, existing: bool, team: dict, seed: int, overrides: dict | None = None) -> dict:
    """案件を最後まで進め、経過を辞書で返す(JSON に保存できる)。計算は本編の分析と同じ Simulation。"""
    sim = Simulation(cfg, genre, pm, existing, team, seed, overrides)
    sim.record = True
    r = sim.run(max_hours=HOURS_PER_MONTH * 12 * cfg["max_years"])
    return {"genre": genre, "pm": pm, "existing": existing, "team": team, "seed": seed, "hours": r["hours"], "managers": sim.humans[0].managers,
            "frames": sim.frames, "events": [list(e) for e in sim.events],
            "tasks": [{"size": t.size, "by_agent": t.by_agent} for t in sim.tasks],
            "result": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in r.items()}}
