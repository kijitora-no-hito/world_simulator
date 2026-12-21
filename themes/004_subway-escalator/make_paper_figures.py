r"""論文風のまとめ(paper/paper.html)に載せる図を、計算の記録と出力から作る。

    ..\..\.venv\Scripts\python make_paper_figures.py

駅の絵は動画と同じ描画(src/stationviz)。解説役・テロップは入れない。run.py の出力(record_*.npz、basic.csv、odds.csv)が要る。
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import report as rp  # noqa: E402
from common.report.plotting import plt, save_figure, setup_japanese_font  # noqa: E402
from station import risk  # noqa: E402
from stationviz.scene import PAPER, Record, View, proj  # noqa: E402

OUT = HERE / "outputs"
COLORS = rp.COLORS
SHORT = rp.SHORT


def view(ax, rec: Record, x0: float, span: float, t: float, y0: float = -2.0, lw: float = 1.3) -> View:
    box = ax.get_position()
    w, h = ax.figure.get_size_inches()
    v = View(ax, rec, (x0, x0 + span), (y0, y0 + span * (box.height * h) / (box.width * w)), person=1.0, lw=lw)
    v.update(t)
    return v


def station() -> None:
    """駅の全体(① の 75 秒後)と、階・設備の名前。"""
    r = Record(OUT / "record_1_walk_right.npz")
    total = r.x0[2] + r.length[2]
    fig = plt.figure(figsize=(12, 3.3), dpi=200, facecolor="white")
    ax = fig.add_axes([0.005, 0.02, 0.99, 0.96])
    view(ax, r, -4, total + 8, 75.0, y0=-5.0, lw=0.8)
    for s, x, y, z, dy in ((f"B4 ホーム(132 m、{r.n_pass} 人が降りる)", 25, r.width[0], 0, 2.0), ("B4→B3(6 m)\nエスカレーター 1 基 + 階段", r.xe[0] - 14, 0, 0, -5.5),
                           ("B3", r.x0[1] + 9, r.width[1], r.z[1], 6.0), ("B3→B2(12 m)\nエスカレーター 2 基 + 下り 1 基", r.xe[1] - 6, 0, r.z[1], -8.5), ("B2 改札", r.x0[2] + 7, r.width[2], r.z[2], 5.0)):
        px, py = proj(x, y, z)
        ax.text(float(px), float(py) + dy, s, fontsize=8.5, color="#26323a", ha="left", va="center")
    save_figure(fig, OUT / "paper_station.png", dpi=200)


def lanes() -> None:
    """乗り口の拡大: ① と ②(110 秒後)。"""
    fig = plt.figure(figsize=(7, 5.2), dpi=200, facecolor="white")
    for k, (name, label) in enumerate((("1_walk_right", "(a) ① 片側を空けて右を歩く(青 = 立つ、赤 = 歩く、緑 = 階段)"), ("2_stand_both", "(b) ② 両側とも立つ"))):
        r = Record(OUT / f"record_{name}.npz")
        ax = fig.add_axes([0.01, 0.52 - k * 0.5, 0.98, 0.43])
        view(ax, r, r.xe[0] - 12, 30.0, 110.0, y0=-1.0, lw=1.6)
        ax.set_title(label, fontsize=10, loc="left")
    save_figure(fig, OUT / "paper_lanes.png", dpi=200)


def combo() -> None:
    """二段カタパルト + ケーブルのリフト(60 秒後)。"""
    r = Record(OUT / "record_catapult_cable.npz")
    fig = plt.figure(figsize=(7, 3.2), dpi=200, facecolor="white")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    view(ax, r, r.xe[0] - 12, 44.0, 60.2, y0=-1.0, lw=1.4)
    save_figure(fig, OUT / "paper_combo.png", dpi=200)


def risks(cfg: dict) -> None:
    """1 日あたりのつまずく・転ぶ人。歩く人のつまずきやすさを、立つ人の 4 倍・2 倍・同じと置いた場合。"""
    n, N = cfg["trains"][0]["alight"], cfg["injury"]["daily_people"]
    basic = {r["case"]: r for r in rp.read(OUT, "basic.csv") if r["people"] == n}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for j, (m, hatch, label) in enumerate(((4, None, "歩く人は立つ人の 4 倍(本稿の設定)"), (2, "//", "2 倍"), (1, "..", "同じ"))):
        for k, (case, r) in enumerate(basic.items()):
            f, _ = risk.expected(r, cfg, walk_factor=m)
            ax.bar(k + (j - 1) * 0.27, f * N, 0.25, color=COLORS[case], alpha=1.0 - 0.3 * j, hatch=hatch, edgecolor="white", label=label if k == 0 else None)
            ax.text(k + (j - 1) * 0.27, f * N + 40, f"{f * N:,.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(basic)), [SHORT[c] for c in basic])
    ax.set_ylabel(f"つまずく・転ぶ人 [人/日]\n(1 日 {N // 10000} 万人)")
    ax.grid(axis="y", alpha=0.3)
    leg = ax.legend(fontsize=8, frameon=False)
    for h in leg.legend_handles:
        h.set_facecolor("#888888")
    save_figure(fig, OUT / "paper_risk.png", dpi=200)


def main() -> None:
    setup_japanese_font()
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    station()
    lanes()
    combo()
    risks(cfg)
    print("outputs/paper_*.png")


if __name__ == "__main__":
    main()
