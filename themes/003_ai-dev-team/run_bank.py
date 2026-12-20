"""巨大なシステム(銀行の勘定系の刷新)を AI にやらせたらどうなるかの試算。

    python run_bank.py --calibrate      # 人だけで実在の事例と同じ工数になる「仕事の量」を探す(outputs/bank_calibrate.csv)
    python run_bank.py                  # 試算の本番(outputs/bank.csv、bank.json)
    python run_bank.py --quick          # 仕事の量を 1/10 にして動作を確かめる

分析と同じモデル(devsim)をそのまま巨大な規模で動かす。1 回の計算に数分〜数十分かかるので、条件ごとに 1 回だけ計算し、並列に回す。
設定は config/bank.yaml。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
OUT = HERE / "outputs"


def one(job: dict) -> dict:
    """条件 1 つを最後まで計算する(別プロセスで動く)。"""
    from devsim.model import HOURS_PER_MONTH, Simulation
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    t0 = time.time()
    n = job["humans"]
    team = {"humans": n, "ai_users": n if job["style"] else 0, "agents_per_user": job["agents"] if job["style"] else 0}
    over = {"ai": dict(cfg["styles"][job["style"]]["ai"])} if job["style"] else None
    sim = Simulation(cfg, job["genre"], float(job["nominal_pm"]), job["existing"], team, job["seed"], over)
    r = sim.run(max_hours=HOURS_PER_MONTH * 12 * job["max_years"])
    a = cfg["ai"]
    cost_human = r["human_pm"] * cfg["cost"]["human_yen_month"]
    cost_ai = team["ai_users"] * r["months"] * a["seat_yen_month"] + r["agent_hours"] * a["agent_hour_yen"]
    row = {**job, "finished": r["finished"], "months": r["months"], "req_months": r["req_months"], "dev_months": r["dev_months"] - r["req_months"],
           "accept_months": r["accept_months"], "human_pm": r["human_pm"], "tasks": r["tasks"], "changes": r["n_changes"], "escaped": r["n_escaped"],
           "defects": r["n_defects"], "overhead": r["overhead"], "idle_share": r["h_idle"] / (r["hours"] * n), "agent_hours": r["agent_hours"],
           "cost_human": cost_human, "cost_ai": cost_ai, "cost": cost_human + cost_ai, "seconds": time.time() - t0}
    print(f"  {job['label']}: {r['months']:.0f} か月、{r['human_pm']:,.0f} 人月、{'完了' if r['finished'] else '未完'}({row['seconds']:.0f} 秒)", flush=True)
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    B = yaml.safe_load((HERE / "config" / "bank.yaml").read_text(encoding="utf-8"))
    base = {"genre": B["genre"], "existing": B["existing"], "seed": B["seed"], "max_years": B["max_years"]}
    scale = 0.1 if args.quick else 1.0
    if args.calibrate:
        jobs = [{**base, "label": f"人だけ・仕事の量 {pm:,} 人月・{B['humans']:,} 人", "nominal_pm": pm * scale, "humans": max(2, int(B["humans"] * scale)), "style": None, "agents": 0}
                for pm in B["calibrate_nominal_pm"]]
        name = "bank_calibrate"
    else:
        jobs = [{**base, "label": c["name"], "key": c["key"], "nominal_pm": B["nominal_pm"] * scale, "humans": max(2, int(c["humans"] * scale)), "style": c.get("style"), "agents": c.get("agents", 0),
                 "existing": c.get("existing", B["existing"])} for c in B["cases"]]
        name = "bank"
    OUT.mkdir(exist_ok=True)
    with Pool(min(args.workers, len(jobs))) as pool:
        rows = pool.map(one, jobs)
    if args.quick:
        name += "_quick"
    write_csv(OUT / f"{name}.csv", rows)
    (OUT / f"{name}.json").write_text(json.dumps({"reference": B["reference"], "nominal_pm": B["nominal_pm"], "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT / (name + '.csv')}")


if __name__ == "__main__":
    main()
