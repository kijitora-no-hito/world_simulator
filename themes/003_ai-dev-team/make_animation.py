"""動画の素材になるアニメーションを作る。

    python make_animation.py                 # 全部
    python make_animation.py --only office   # 工程のアニメーション(体制ごと)
    python make_animation.py --only stages   # 工程の紹介(1 件の作業が通る道すじ)
    python make_animation.py --only poc      # 開発対象の見本(4 ジャンル)
    python make_animation.py --only brooks   # 人を足す / エージェントを足す(run.py の出力が必要)
    python make_animation.py --preview 8     # 動画にせず、各 8 枚の静止画を outputs/anim/preview/ に出す

工程のアニメーションは、本編の分析と同じモデル(devsim)で 1 件の案件を計算し、その記録(outputs/anim/trace_*.json)から描く。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.plotting import setup_japanese_font  # noqa: E402
from common.video.encoder import VideoWriter, figure_to_rgb  # noqa: E402
from devsim import trace as T  # noqa: E402
from devviz.canvas import Canvas  # noqa: E402

OUT = HERE / "outputs" / "anim"


def load() -> tuple[dict, dict]:
    read = lambda n: yaml.safe_load((HERE / "config" / n).read_text(encoding="utf-8"))
    return read("default.yaml"), read("animation.yaml")


def team_of(cfg: dict, team_key: str, size_key: str) -> dict:
    t = cfg["teams"][team_key]
    n = t.get("humans", cfg["sizes"][size_key]["humans"])
    return {"humans": n, "ai_users": 0 if t["frac_ai"] <= 0 else max(1, round(n * t["frac_ai"])), "agents_per_user": t["agents"]}


def write(name: str, n_frames: int, draw, canvas: Canvas, an: dict, preview: int) -> None:
    """draw(canvas, i) を n_frames 回呼んで動画にする。preview > 0 なら、その枚数の静止画だけ出す。"""
    if preview:
        (OUT / "preview").mkdir(parents=True, exist_ok=True)
        for k in range(preview):
            i = int((k + 0.5) * n_frames / preview)
            draw(canvas, i).savefig(OUT / "preview" / f"{name}_{k:02d}.png", dpi=canvas.fig.dpi, facecolor=canvas.fig.get_facecolor())
        print(f"{name}: 静止画 {preview} 枚")
        return
    with VideoWriter(OUT / f"{name}.mp4", an["size"][0], an["size"][1], an["fps"]) as w:
        for i in range(n_frames):
            w.write(figure_to_rgb(draw(canvas, i)))
    print(f"{name}: {n_frames} フレーム({n_frames / an['fps']:.1f} 秒) → {OUT / (name + '.mp4')}", flush=True)


def do_office(cfg: dict, an: dict, canvas: Canvas, preview: int, cases: list[str] | None) -> None:
    from devviz.office import Office
    o = an["office"]
    traces = {}
    for case in o["cases"]:
        c = cfg["configs"][case["config"]]
        tr = T.record(cfg, o["genre"], cfg["sizes"][o["size_key"]]["pm"], o["existing"], team_of(cfg, c["team"], o["size_key"]),
                      cfg["seed"], {"ai": dict(cfg["styles"][c["style"]]["ai"])})
        (OUT / f"trace_{case['key']}.json").write_text(json.dumps(tr), encoding="utf-8")
        traces[case["key"]] = tr
        r = tr["result"]
        print(f"  記録 {case['key']}: {r['months']:.2f} か月、作業 {int(r['tasks'])} 件、残った欠陥 {int(r['n_escaped'])} 件")
    horizon = max(tr["hours"] for tr in traces.values())          # 時間の帯は、いちばん長い体制に合わせる(見比べられるように)
    for case in o["cases"]:
        if cases and case["key"] not in cases:
            continue
        off = Office(traces[case["key"]], case["title"], an["fps"], o["hours_per_second"], horizon)
        write(f"office_{case['key']}", off.n_frames, off.frame, canvas, an, preview)


def do_stages(cfg: dict, an: dict, canvas: Canvas, preview: int, cases=None) -> None:
    from devviz.stages import Stages
    st = Stages(cfg, an["fps"])
    write("stages", st.n_frames, st.frame, canvas, an, preview)


def do_poc(cfg: dict, an: dict, canvas: Canvas, preview: int, cases: list[str] | None) -> None:
    from devviz import poc
    p = an["poc"]
    n = int(p["seconds"] * an["fps"])
    shows = {k: cls(p["seed"], n, an["fps"]) for k, cls in poc.SHOWS.items()}
    for k, show in shows.items():
        (OUT / f"poc_{k}.json").write_text(json.dumps(show.summary(), ensure_ascii=False, indent=1), encoding="utf-8")
        if not cases or k in cases:
            write(f"poc_{k}", n, show.frame, canvas, an, preview)
    if not cases or "all" in cases:
        write("poc_all", n, lambda c, i: poc.four_up(c, shows, i), canvas, an, preview)


def do_brooks(cfg: dict, an: dict, canvas: Canvas, preview: int, cases=None) -> None:
    from devviz.brooks import Brooks
    b = Brooks(HERE / "outputs", an["fps"])       # run.py の出力(validate_brooks.csv、sweep_agents.csv)を読む
    write("brooks", b.n_frames, b.frame, canvas, an, preview)


STEPS = {"office": do_office, "stages": do_stages, "poc": do_poc, "brooks": do_brooks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STEPS))
    ap.add_argument("--cases", nargs="*", help="その中の一部だけ(office: human all solo / poc: traffic game ec enterprise all)")
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--size", nargs=2, type=int, help="出力の大きさ(例: 1920 1080)")
    args = ap.parse_args()
    cfg, an = load()
    if args.size:
        an["size"] = args.size
    setup_japanese_font()
    OUT.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(tuple(an["size"]))
    for name in args.only or list(STEPS):
        STEPS[name](cfg, an, canvas, args.preview, args.cases)


if __name__ == "__main__":
    main()
