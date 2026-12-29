"""ROS 2 の実験(ros2/run_experiments.sh)が出した CSV を読んで、まとめる。CSV が無ければ空を返す。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SENSORS = {"legs": "脚の動きだけ", "legs_imu": "+ 慣性センサー", "legs_imu_gnss": "+ 衛星測位", "all": "+ カメラでの地図との照合"}
ZONES = {"home": "家の中", "street": "道(開けた所)", "canyon": "道(建物の間)", "shop": "店の中"}


def read_run(path: Path) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {"t": np.array([float(r["t"]) for r in rows]), "zone": np.array([r["zone"] for r in rows]), "error": np.array([float(r["error_m"]) for r in rows]),
            "distance": np.array([float(r["distance_m"]) for r in rows]), "xy": np.array([[float(r["x"]), float(r["y"])] for r in rows]),
            "est": np.array([[float(r["x_est"]), float(r["y_est"])] for r in rows])}


def localization(out: Path) -> list[dict]:
    """センサーの組ごとの、位置の誤差。乱数の種ごとの値を平均する。"""
    rows = []
    for key, label in SENSORS.items():
        runs = [read_run(p) for p in sorted((out / "ros2").glob(f"loc_{key}_*.csv")) if p.stem[len(f"loc_{key}_"):].isdigit() and p.stat().st_size > 200]
        if not runs:
            continue
        mean = lambda f: float(np.mean([f(r) for r in runs]))      # noqa: E731
        row = {"sensors": key, "label": label, "runs": len(runs), "distance_m": mean(lambda r: r["distance"][-1]),
               "median_m": mean(lambda r: np.median(r["error"])), "p95_m": mean(lambda r: np.percentile(r["error"], 95)), "max_m": mean(lambda r: r["error"].max()),
               "final_m": mean(lambda r: r["error"][-1]), "over_1m": mean(lambda r: np.mean(r["error"] > 1.0)), "over_3m": mean(lambda r: np.mean(r["error"] > 3.0))}
        for z in ZONES:
            row[f"median_{z}"] = mean(lambda r, z=z: np.median(r["error"][r["zone"] == z]) if (r["zone"] == z).any() else np.nan)
        rows.append(row)
    return rows


def link(out: Path) -> list[dict]:
    """通信の条件ごとの、歩き終えるまでの時間と、止まっていた時間。"""
    path = out / "ros2" / "link.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))
    groups: dict[tuple, list[dict]] = {}
    for r in raw:
        groups.setdefault((r["mode"], float(r["delay_ms"]), float(r["loss"]), float(r["outage_per_min"])), []).append(r)
    rows = []
    for (mode, delay, loss, outage), rs in groups.items():
        m = lambda k: float(np.mean([float(r[k]) for r in rs]))      # noqa: E731
        rows.append({"mode": mode, "delay_ms": delay, "loss": loss, "outage_per_min": outage, "runs": len(rs), "time_s": m("time_s"), "wait_s": m("wait_s"),
                     "stops": m("stops"), "asked": m("asked"), "finished": m("finished"), "distance_m": m("distance_m")})
    base = next((r["time_s"] for r in rows if r["mode"] == "auto"), None)
    for r in rows:
        r["vs_auto"] = r["time_s"] / base if base else float("nan")
    return rows
