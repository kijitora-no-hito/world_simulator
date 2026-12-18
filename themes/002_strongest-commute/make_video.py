"""テーマ002の動画を作る。run.py の出力(outputs/summary.json ほか)を読んで描画する。

使い方:
    python make_video.py --script        # 台本 script.md だけ書き出す
    python make_video.py --preview 60    # 60 フレームおきの静止画を outputs/preview/ に出すだけ
    python make_video.py --prepare       # 台本・3D の地形・解説役の連番を作る(Blender を使う)
    python make_video.py --scenes 2 3    # その場面だけ書き出す(並列に回せる。先に --prepare)
    python make_video.py --assemble      # 書き出し済みの場面をつなぎ、音声を付ける
    python make_video.py                 # 全部を順に(outputs/commute.mp4)
    python make_video.py --edition digest ...   # ダイジェスト版

画面とナレーションの数値はすべてシミュレーション出力から取っている。セリフの時刻は読み上げの長さから自動で決まる。
ナレーションは VOICEVOX エンジン(起動しておく)、BGM は config/video.local.yaml で指定した曲を使う。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from matplotlib import patheffects  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402

from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video.show import Line, Production, Scene, add_cli_arguments, run  # noqa: E402
from commute import physics as ph  # noqa: E402

OUT = HERE / "outputs"
W, H = 16.0, 9.0
SKY, GROUND, INK, GOLD, RED, GREEN, BLUE, GREY = "#34424f", "#20272e", "#f2f2f2", "#ffcf40", "#ff6b5e", "#6fe39a", "#4aa8ff", "#c7d0d8"
DARK = "#101418"
STROKE = [patheffects.withStroke(linewidth=6, foreground=DARK)]
PARTS = [("お金", "#4c78a8"), ("時間", "#f58518"), ("疲労", "#b279a2"), ("死亡リスク", "#e45756"), ("CO2", "#9d9d9d")]
REGION_SKY = {"urban": "#34424f", "suburb": "#3a4a55", "rural": "#3d5148", "mountain": "#33473f"}
TITLE = "最強の通勤手段を考える"


def smooth(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return float(x * x * (3 - 2 * x))


def man(yen: float) -> str:
    """金額の表記(万円・億円)。"""
    if yen >= 1e9:
        return f"{yen / 1e8:,.0f}億円"
    if yen >= 1e8:
        return f"{yen / 1e8:.1f}億円"
    return f"{yen / 1e4:,.0f}万円"


def say_man(yen: float) -> str:
    """読み上げ用(桁区切りなし)。"""
    return man(yen).replace(",", "")


def hm(minutes: float) -> str:
    return f"{minutes:.0f}分" if minutes < 90 else f"{int(minutes // 60)}時間{int(round(minutes % 60)):02d}分"


def say_hm(minutes: float) -> str:
    if minutes < 90:
        return f"{minutes:.0f}分"
    h, m = int(minutes // 60), int(round(minutes % 60 / 10) * 10)
    return f"{h}時間" + ("半" if m == 30 else f"{m}分" if m else "")


# ------------------------------------------------------------------ データ

def read_csv(name):
    with open(OUT / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class Data:
    def __init__(self):
        self.cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
        self.P = yaml.safe_load((HERE / "config" / "modes.yaml").read_text(encoding="utf-8"))
        self.video = yaml.safe_load((HERE / "config" / "video.yaml").read_text(encoding="utf-8"))
        local = HERE / "config" / "video.local.yaml"
        if local.exists():
            for key, val in (yaml.safe_load(local.read_text(encoding="utf-8")) or {}).items():
                self.video.setdefault(key, {}).update(val)
        rows = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        self.rows = {(r["region"], r["mode"]): r for r in rows}
        self.effect = {(r["region"], r["sweat_fatigue"]): r for r in read_csv("effort_effect.csv")}
        self.cannon = read_csv("cannon.csv")
        self.regions = self.cfg["regions"]
        self.name = {m["id"]: m["name"] for m in self.cfg["modes"]}
        self.central = self.cfg["valuation"]["central"]

    def r(self, region, mode):
        return self.rows[(region, mode)]

    def ranked(self, region, commute_only=True):
        """順位に入る手段を、換算合計の小さい順に。"""
        rs = [r for (reg, _), r in self.rows.items() if reg == region and r["feasible"] and not r["limited"]
              and (not commute_only or r["group"] != "no_commute")]
        return sorted(rs, key=lambda r: r["g_total"])

    def effect_names(self, region, label):
        e = self.effect[(region, label)]
        return [e[f"rank{j}"].rsplit(" ", 1)[0] for j in range(1, 6)]

    # 物理の小計算(run.py と同じ式・同じ設定)
    def glide_km(self):
        R, p = self.regions["mountain"], self.P["paraglider"]
        return min(ph.glide_distance(R["elevation_drop_m"], p["glide_ratio"], p["airspeed_ms"], 0.0, p["reserve_m"]) / 1000.0,
                   R["distance_km"] / R["detour_factor"])

    def zipline(self):
        R, p = self.regions["mountain"], self.P["zipline"]
        for s in np.arange(0.02, 0.40, 0.005):
            if ph.zipline_span(p["span_m"], p["span_m"] * s, p["sag_ratio"], p["mass_kg"], p["mu"], p["cda"])["arrived"]:
                return float(s), min(R["elevation_drop_m"] / s / 1000.0, R["distance_km"] / R["detour_factor"])
        return None, 0.0

    def raft_kmh(self):
        R, p = self.regions["mountain"], self.P["raft"]
        slope = R["elevation_drop_m"] / (R["distance_km"] * 1000.0 * R["river_len_factor"])
        return ph.manning_velocity(R["river_manning_n"], R["river_depth_m"], slope) * p["speed_vs_flow"] * 3.6

    def cannon_plan(self, region):
        R, p = self.regions[region], self.P["human_cannon"]
        v0 = ph.v0_from_accel(p["accel_g"], p["barrel_m"])
        shot = ph.cannon_best(v0, p["mass_kg"], p["cda"])
        return v0, shot, math.ceil(R["distance_km"] * 1000.0 / R["detour_factor"] / shot["range_m"])

    def wettedness(self, metabolic_w, work_w, temp, air_ms, rh):
        e, sw = self.P["effort"], self.P["effort"]["sweat"]
        clo = ph.clothing_clo(temp, sw["clo_cold_c"], sw["clo_hot_c"], sw["clo_cold"], sw["clo_hot"])
        return ph.heat_balance(metabolic_w, work_w, temp, air_ms, rh, clo, e["area_m2"], sw["skin_c"], sw["i_cl"])

    def exertion(self, kind):
        """(代謝 [W], 外への仕事 [W], 体に当たる風 [m/s])。モデルと同じ値。"""
        e = self.P["effort"]
        k = 1.163 * e["body_kg"]
        if kind == "walk":
            return e["met"]["walk"] * k, 0.0, self.P["walk"]["flat_kmh"] / 3.6
        if kind == "run":
            return e["met"]["run"] * k, 0.0, self.P["running"]["flat_kmh"] / 3.6
        p = self.P[kind]
        v = ph.steady_speed(p["power_w"] if kind == "bicycle" else ph.ebike_power(p["power_w"], p["motor_max_w"]), p["mass_kg"], 0.0, p["crr"], p["cda"])
        return max(p["power_w"] / e["cycling_efficiency"], e["met"]["cycle_min"] * k), p["power_w"], min(v, p["cap_kmh"] / 3.6)


# ------------------------------------------------------------------ 描画の部品

class Stage:
    def __init__(self):
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])

    def begin(self, sky=SKY, ground=1.6):
        ax = self.ax
        ax.cla()
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        ax.add_patch(Rectangle((-1, -1), W + 2, H + 2, color=sky, zorder=0))
        if ground:
            ax.add_patch(Rectangle((-1, -1), W + 2, ground + 1, color=GROUND, zorder=1))
        return ax

    def text(self, x, y, s, size=30, color=INK, ha="left", va="center", weight="bold", z=50, stroke=True, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z,
                            path_effects=STROKE if stroke else None, **kw)

    def telop(self, text, t, on, y=0.11, size=54, color=INK):
        pop = 1 + 0.25 * (1 - smooth(on, on + 0.18, t))
        self.ax.text(0.45 * W, y * H, text, ha="center", va="center", fontsize=size * pop, color=color, fontweight="bold", path_effects=STROKE, zorder=60)

    def panel(self, x, y, w, h, color="#101418", alpha=0.72, z=30):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.15", color=color, alpha=alpha, zorder=z, lw=0))

    def image(self, img, x, y, w, h, z=35):
        self.ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=z, interpolation="bilinear")
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)


def stick(ax, x, y, s=1.0, phase=0.0, color=INK, arm="swing", sit=False, lw=5, z=20, mood=0.0):
    """棒人間。足元が (x, y)。phase で手足を振る。sit は乗り物に座った姿勢。"""
    hip = (x, y + 0.75 * s) if not sit else (x, y + 0.45 * s)
    sh = (hip[0] + (0.08 * s if sit else 0), hip[1] + 0.5 * s)
    sw = 0.28 * s * math.sin(phase)
    kw = dict(color=color, lw=lw * s ** 0.5, solid_capstyle="round", zorder=z)
    if sit:
        ax.plot([hip[0], hip[0] + 0.3 * s, hip[0] + 0.3 * s], [hip[1], hip[1] + 0.02 * s, hip[1] - 0.35 * s], **kw)
    else:
        ax.plot([x + sw, hip[0], x - sw], [y, hip[1], y], **kw)
    ax.plot([hip[0], sh[0]], [hip[1], sh[1]], **kw)
    if arm == "up":
        ax.plot([sh[0] - 0.3 * s, sh[0], sh[0] + 0.3 * s], [sh[1] + 0.4 * s, sh[1], sh[1] + 0.4 * s], **kw)
    elif arm == "fwd":
        ax.plot([sh[0], sh[0] + 0.38 * s], [sh[1], sh[1] - 0.12 * s], **kw)
    elif arm == "thumb":
        ax.plot([sh[0], sh[0] + 0.42 * s, sh[0] + 0.42 * s], [sh[1], sh[1] + 0.05 * s, sh[1] + 0.2 * s], **kw)
    else:
        ax.plot([sh[0] - sw, sh[0], sh[0] + sw], [sh[1] - 0.4 * s, sh[1], sh[1] - 0.4 * s], **kw)
    head = (sh[0], sh[1] + 0.27 * s)
    ax.add_patch(Circle(head, 0.2 * s, fc=SKY, ec=color, lw=lw * s ** 0.5, zorder=z + 1))
    if mood:  # 口: 正なら笑顔、負ならへの字
        th = np.linspace(0.2, 0.8, 8) * math.pi
        ax.plot(head[0] + 0.09 * s * np.cos(th), head[1] - 0.06 * s - np.sign(mood) * 0.05 * s * (np.sin(th) - 1), color=color, lw=2, zorder=z + 2)
    return head


def sweat(ax, head, s, amount, t, z=25):
    """頭のまわりに汗のしずく。amount は 0〜1。"""
    for k in range(int(round(amount * 8))):
        ph_ = (t * 1.6 + k * 0.37) % 1.0
        ang = math.pi * (0.15 + 0.7 * ((k * 0.618) % 1.0))
        r = (0.28 + 0.45 * ph_) * s
        ax.add_patch(Ellipse((head[0] + r * math.cos(ang), head[1] + r * math.sin(ang) - 0.25 * ph_ * s), 0.07 * s, 0.11 * s, color=BLUE, alpha=1 - ph_, zorder=z))


def wheel(ax, x, y, r, phase=0.0, color=INK, z=18):
    ax.add_patch(Circle((x, y + r), r, fc="none", ec=color, lw=3.5, zorder=z))
    ax.plot([x - r * math.cos(phase), x + r * math.cos(phase)], [y + r - r * math.sin(phase), y + r + r * math.sin(phase)], color=color, lw=1.5, zorder=z)


def bike(ax, x, y, s=1.0, phase=0.0, color=INK, motor=False, rider=True, z=18):
    r = 0.28 * s
    wheel(ax, x - 0.42 * s, y, r, phase, color, z)
    wheel(ax, x + 0.42 * s, y, r, phase, color, z)
    ax.plot([x - 0.42 * s, x - 0.05 * s, x + 0.3 * s, x + 0.42 * s], [y + r, y + 0.62 * s, y + 0.7 * s, y + r], color=GOLD if motor else color, lw=3.5, zorder=z)
    if motor:
        ax.add_patch(Rectangle((x - 0.12 * s, y + 0.3 * s), 0.22 * s, 0.14 * s, color=GREEN, zorder=z))
    return stick(ax, x - 0.08 * s, y + 0.2 * s, s * 0.8, phase, color, arm="fwd", sit=True, z=z + 2) if rider else None


def car(ax, x, y, s=1.0, color=BLUE, phase=0.0, z=18):
    ax.add_patch(FancyBboxPatch((x - 0.8 * s, y + 0.18 * s), 1.6 * s, 0.38 * s, boxstyle="round,pad=0,rounding_size=0.08", color=color, zorder=z))
    ax.add_patch(Polygon([(x - 0.45 * s, y + 0.55 * s), (x - 0.28 * s, y + 0.85 * s), (x + 0.3 * s, y + 0.85 * s), (x + 0.52 * s, y + 0.55 * s)], color=color, zorder=z))
    ax.add_patch(Polygon([(x - 0.35 * s, y + 0.57 * s), (x - 0.23 * s, y + 0.79 * s), (x + 0.25 * s, y + 0.79 * s), (x + 0.4 * s, y + 0.57 * s)], color="#cfe8ff", zorder=z + 1))
    for dx in (-0.48, 0.48):
        ax.add_patch(Circle((x + dx * s, y + 0.17 * s), 0.17 * s, color=DARK, zorder=z + 2))


def box_vehicle(ax, x, y, s=1.0, color=GREEN, length=2.2, windows=4, rail=False, z=18):
    """バスや電車。"""
    ax.add_patch(FancyBboxPatch((x - length / 2 * s, y + 0.15 * s), length * s, 0.8 * s, boxstyle="round,pad=0,rounding_size=0.08", color=color, zorder=z))
    for k in range(windows):
        wx = x - length / 2 * s + (0.15 + k * (length - 0.3) / windows) * s
        ax.add_patch(Rectangle((wx, y + 0.55 * s), (length - 0.3) / windows * 0.75 * s, 0.28 * s, color="#cfe8ff", zorder=z + 1))
    for dx in (-length * 0.32, length * 0.32):
        ax.add_patch(Circle((x + dx * s, y + 0.14 * s), (0.1 if rail else 0.16) * s, color=DARK, zorder=z + 2))
    if rail:
        ax.plot([x - length * 0.8 * s, x + length * 0.8 * s], [y + 0.03 * s] * 2, color=GREY, lw=2, zorder=z - 1)


def moto(ax, x, y, s=1.0, phase=0.0, color=RED, z=18):
    for dx in (-0.45, 0.45):
        ax.add_patch(Circle((x + dx * s, y + 0.2 * s), 0.2 * s, fc=DARK, ec=INK, lw=2, zorder=z))
    ax.add_patch(Polygon([(x - 0.5 * s, y + 0.3 * s), (x + 0.1 * s, y + 0.3 * s), (x + 0.45 * s, y + 0.75 * s), (x + 0.3 * s, y + 0.75 * s), (x + 0.05 * s, y + 0.5 * s), (x - 0.5 * s, y + 0.5 * s)], color=color, zorder=z + 1))
    return stick(ax, x - 0.2 * s, y + 0.15 * s, s * 0.8, 0, INK, arm="fwd", sit=True, z=z + 2)


def scooter(ax, x, y, s=1.0, phase=0.0, electric=False, z=18):
    for dx in (-0.35, 0.35):
        ax.add_patch(Circle((x + dx * s, y + 0.09 * s), 0.09 * s, color=INK, zorder=z))
    ax.plot([x - 0.35 * s, x + 0.3 * s, x + 0.38 * s], [y + 0.12 * s, y + 0.12 * s, y + 1.0 * s], color=GREEN if electric else GREY, lw=4, zorder=z)
    return stick(ax, x - 0.05 * s, y + 0.14 * s, s * 0.85, 0 if electric else phase, INK, arm="fwd", z=z + 2)


def heli(ax, x, y, s=1.0, phase=0.0, z=18):
    ax.add_patch(Ellipse((x, y + 0.45 * s), 1.3 * s, 0.7 * s, color=GOLD, zorder=z))
    ax.add_patch(Ellipse((x + 0.25 * s, y + 0.5 * s), 0.55 * s, 0.4 * s, color="#cfe8ff", zorder=z + 1))
    ax.plot([x - 0.5 * s, x - 1.45 * s], [y + 0.5 * s, y + 0.65 * s], color=GOLD, lw=6, zorder=z)
    ax.plot([x, x], [y + 0.8 * s, y + 0.98 * s], color=INK, lw=3, zorder=z)
    span = 1.3 * s * abs(math.cos(phase))
    ax.plot([x - span, x + span], [y + 0.98 * s] * 2, color=INK, lw=4, zorder=z + 1)
    ax.plot([x - 0.5 * s, x + 0.5 * s], [y + 0.02 * s] * 2, color=INK, lw=3, zorder=z)


def horse(ax, x, y, s=1.0, phase=0.0, rider=True, z=18):
    brown = "#b9824f"
    ax.add_patch(Ellipse((x, y + 0.75 * s), 1.2 * s, 0.5 * s, color=brown, zorder=z))
    ax.add_patch(Polygon([(x + 0.4 * s, y + 0.85 * s), (x + 0.75 * s, y + 1.35 * s), (x + 0.95 * s, y + 1.2 * s), (x + 0.6 * s, y + 0.7 * s)], color=brown, zorder=z))
    ax.add_patch(Ellipse((x + 0.98 * s, y + 1.25 * s), 0.42 * s, 0.22 * s, angle=-25, color=brown, zorder=z))
    for k, dx in enumerate((-0.45, -0.3, 0.3, 0.45)):
        sw = 0.22 * s * math.sin(phase + k * 1.7)
        ax.plot([x + dx * s, x + dx * s + sw], [y + 0.6 * s, y], color=brown, lw=5, zorder=z - 1)
    ax.plot([x - 0.58 * s, x - 0.85 * s], [y + 0.85 * s, y + 0.45 * s], color="#6b4a2c", lw=4, zorder=z - 1)
    return stick(ax, x - 0.05 * s, y + 0.6 * s, s * 0.75, 0, INK, arm="fwd", sit=True, z=z + 2) if rider else None


def sled(ax, x, y, s=1.0, phase=0.0, z=18):
    for k in range(3):
        dx = x + (0.8 + k * 0.55) * s
        ax.add_patch(Ellipse((dx, y + 0.28 * s), 0.42 * s, 0.2 * s, color=GREY, zorder=z))
        ax.add_patch(Circle((dx + 0.24 * s, y + 0.38 * s), 0.1 * s, color=GREY, zorder=z))
        ax.plot([dx - 0.12 * s, dx - 0.12 * s + 0.08 * s * math.sin(phase + k)], [y + 0.2 * s, y], color=GREY, lw=3, zorder=z)
        ax.plot([dx + 0.12 * s, dx + 0.12 * s - 0.08 * s * math.sin(phase + k)], [y + 0.2 * s, y], color=GREY, lw=3, zorder=z)
    ax.plot([x - 0.5 * s, x + 0.35 * s, x + 0.5 * s], [y + 0.05 * s, y + 0.05 * s, y + 0.2 * s], color=GOLD, lw=4, zorder=z)
    ax.plot([x + 0.4 * s, x + 2.0 * s], [y + 0.25 * s] * 2, color=INK, lw=1.2, zorder=z - 1)
    return stick(ax, x - 0.25 * s, y + 0.08 * s, s * 0.8, 0, INK, arm="fwd", z=z + 2)


def canopy(ax, x, y, s=1.0, wing=False, color=RED, z=18):
    """パラシュート(丸)かパラグライダー(翼)にぶら下がった棒人間。(x, y) は足元。"""
    top = y + 2.3 * s
    if wing:
        th = np.linspace(0.25, 0.75, 20) * math.pi
        ax.plot(x + 1.5 * s * np.cos(th), top - 0.9 * s + 1.0 * s * np.sin(th), color=color, lw=9, solid_capstyle="round", zorder=z)
        ends = [(x + 1.5 * s * math.cos(a), top - 0.9 * s + 1.0 * s * math.sin(a)) for a in (0.3 * math.pi, 0.5 * math.pi, 0.7 * math.pi)]
    else:
        ax.add_patch(Wedge((x, top - 0.5 * s), 0.9 * s, 0, 180, color=color, zorder=z))
        ends = [(x - 0.85 * s, top - 0.5 * s), (x, top - 0.5 * s), (x + 0.85 * s, top - 0.5 * s)]
    for ex, ey in ends:
        ax.plot([ex, x], [ey, y + 1.0 * s], color=INK, lw=1.2, zorder=z)
    return stick(ax, x, y, s * 0.8, 0.5, INK, arm="up", z=z + 2)


def raft(ax, x, y, s=1.0, phase=0.0, z=18):
    ax.add_patch(FancyBboxPatch((x - 0.8 * s, y + 0.02 * s), 1.6 * s, 0.25 * s, boxstyle="round,pad=0,rounding_size=0.1", color=GOLD, zorder=z))
    return stick(ax, x, y + 0.1 * s, s * 0.8, 0, INK, arm="fwd", sit=True, z=z + 2)


def cannon(ax, x, y, s=1.0, angle=40.0, z=18):
    a = math.radians(angle)
    c, sn = math.cos(a), math.sin(a)
    L, wd = 1.5 * s, 0.22 * s
    base = np.array([x, y + 0.4 * s])
    pts = [base + [-wd * sn, wd * c], base + [L * c - wd * sn, L * sn + wd * c], base + [L * c + wd * sn, L * sn - wd * c], base + [wd * sn, -wd * c]]
    ax.add_patch(Polygon(pts, color="#5a6570", zorder=z))
    ax.add_patch(Circle((x, y + 0.3 * s), 0.3 * s, fc="#3b434b", ec=INK, lw=2, zorder=z + 1))
    return base + [L * c, L * sn]


def house(ax, x, y, s=1.0, z=10):
    ax.add_patch(Rectangle((x - 0.4 * s, y), 0.8 * s, 0.6 * s, color="#e8d9b0", zorder=z))
    ax.add_patch(Polygon([(x - 0.55 * s, y + 0.6 * s), (x, y + 1.05 * s), (x + 0.55 * s, y + 0.6 * s)], color="#c96f4a", zorder=z))


def office(ax, x, y, s=1.0, z=10):
    ax.add_patch(Rectangle((x - 0.4 * s, y), 0.8 * s, 1.5 * s, color="#8fa3b5", zorder=z))
    for i in range(3):
        for j in range(4):
            ax.add_patch(Rectangle((x - 0.3 * s + i * 0.22 * s, y + 0.15 * s + j * 0.32 * s), 0.14 * s, 0.18 * s, color="#ffe9a0", zorder=z + 1))


def draw_mode(ax, mode, x, y, s, phase, t=0.0):
    """手段ごとの絵。足元(車輪の接地点)が (x, y)。"""
    if mode in ("walk", "running", "hitchhike", "move_next_door"):
        return stick(ax, x, y, s, phase * (2 if mode == "running" else 1), arm="thumb" if mode == "hitchhike" else "swing")
    if mode in ("bicycle", "e_bike"):
        return bike(ax, x, y, s, phase, motor=mode == "e_bike")
    if mode == "motorcycle":
        return moto(ax, x, y, s, phase)
    if mode in ("car", "taxi"):
        return car(ax, x, y, s, GOLD if mode == "taxi" else BLUE)
    if mode == "bus":
        return box_vehicle(ax, x, y, s, GREEN, 2.0, 4)
    if mode == "train":
        return box_vehicle(ax, x, y, s, "#d8dde2", 2.6, 5, rail=True)
    if mode in ("kick_scooter", "e_scooter"):
        return scooter(ax, x, y, s, phase, electric=mode == "e_scooter")
    if mode == "horse":
        return horse(ax, x, y, s, phase)
    if mode == "helicopter":
        return heli(ax, x, y + 0.25 * s, s * 0.8, phase * 3)
    return stick(ax, x, y, s, phase)


# ------------------------------------------------------------------ 場面

RACE = ["train", "bicycle", "e_bike", "e_scooter", "motorcycle", "car", "bus", "walk"]


class Show:
    def __init__(self, edition):
        self.d = Data()
        self.st = Stage()
        self.edition = edition
        self.prod = None
        self.rng = np.random.default_rng(1)
        self.terrain = {}

    # ------------------------------------------------------------ 共通の部品

    def bars(self, region, t, t0, x0=4.7, y0=7.35, n=7, width=6.0, title=True, highlight=None):
        """換算合計の内訳つき横棒グラフ(上位 n 手段)。t0 から順に伸びる。"""
        d, st, ax = self.d, self.st, self.st.ax
        rs = d.ranked(region)[:n]
        R = d.regions[region]
        scale = width / max(sum(max(r[f"g_{k}"], 0) for k, _ in PARTS) for r in rs)
        if title:
            st.text(0.5, 8.45, f"{R['name']}(片道 {R['distance_km']:.0f} km)", 40, GOLD)
            st.text(15.5, 8.45, "1 年分の合計を円に換算(小さいほど良い)", 24, GREY, ha="right", weight="normal")
            st.text(15.5, 8.0, "合計は 運動の効果を引いたあと", 18, GREEN, ha="right", weight="normal")
            x = x0
            for k, col in PARTS[:4]:
                ax.add_patch(Rectangle((x, y0 + 0.42), 0.3, 0.22, color=col, zorder=40))
                st.text(x + 0.4, y0 + 0.53, k, 20, INK, weight="normal")
                x += 0.9 + 0.36 * len(k)
        for i, r in enumerate(rs):
            y = y0 - 0.2 - i * 0.72
            g = smooth(t0 + i * 0.18, t0 + 0.8 + i * 0.18, t)
            col = GOLD if (highlight == r["mode"] or (highlight is None and i == 0)) else INK
            st.text(x0 - 0.2, y, f"{i + 1}  {r['name']}", 27, col, ha="right")
            x = x0
            for k, c in PARTS:
                w = max(r[f"g_{k}"], 0) * scale * g
                ax.add_patch(Rectangle((x, y - 0.2), w, 0.4, color=c, zorder=40))
                x += w
            st.text(x + 0.15, y, man(r["g_total"] * g) if g > 0.02 else "", 26, col)

    def stat_card(self, x, y, title, items, w=5.6):
        """右側の数値カード。items は [(見出し, 値, 色)]。"""
        st = self.st
        st.panel(x, y - 0.75 * len(items) - 0.35, w, 0.75 * len(items) + 1.25)
        st.text(x + 0.3, y + 0.42, title, 34, GOLD)
        for i, (k, v, c) in enumerate(items):
            st.text(x + 0.3, y - 0.3 - i * 0.75, k, 23, GREY, weight="normal")
            st.text(x + w - 0.3, y - 0.3 - i * 0.75, v, 30, c, ha="right")

    def road(self, y=1.6, t=0.0, speed=0.0):
        """地面の破線(流れて見える)。"""
        ax = self.st.ax
        off = (t * speed) % 1.6
        for k in range(-1, 12):
            ax.plot([k * 1.6 - off, k * 1.6 - off + 0.8], [y - 0.5, y - 0.5], color="#4a545e", lw=4, zorder=2)

    # ------------------------------------------------------------ 0: 冒頭ダイジェスト

    DIGEST_CLIPS = [("urban", 0.35, 2.3), ("sweat", 0.3, 2.3), ("exotic", 0.2, 2.3), ("cannon", 0.55, 2.6), ("ranking", 0.25, 2.4)]

    def opening(self, t, c, T):
        st = self.st
        clip_t = t - c[1]
        acc = 0.0
        scenes = {s.name: s for s in self.prod.scenes}
        if clip_t >= 0 and t < c[4]:
            for name, frac, dur in self.DIGEST_CLIPS:
                if acc <= clip_t < acc + dur:
                    sc = scenes[name]
                    getattr(self, name)(sc.length * frac + clip_t - acc, sc.cues, sc.length)
                    ax = st.ax
                    flash = 1 - smooth(0, 0.18, clip_t - acc)
                    if flash > 0:
                        ax.add_patch(Rectangle((0, 0), W, H, color="#ffffff", alpha=0.7 * flash, zorder=70))
                    ax.add_patch(Rectangle((12.7, 8.1), 2.9, 0.65, color=RED, zorder=65))
                    st.text(14.15, 8.42, "ダイジェスト", 30, INK, ha="center", z=66)
                    return
                acc += dur
        ax = st.begin(sky="#263039")
        self.road(t=t, speed=3)
        for k, mode in enumerate(("walk", "bicycle", "car", "horse")):
            draw_mode(ax, mode, (2.5 + k * 3.3 + t * (0.4 + 0.25 * k)) % 15, 1.6, 1.2, t * 8, t)

    # ------------------------------------------------------------ 1: タイトル

    def title(self, t, c, T):
        st, ax = self.st, self.st.begin()
        self.road(t=t)
        house(ax, 1.6, 1.6, 1.8)
        office(ax, 11.4, 1.6, 1.8)
        x = 2.8 + 0.5 * t
        head = stick(ax, x, 1.6, 1.4, t * 7, mood=-1)
        st.text(x + 0.5, 3.9, "遠い……", 26, GREY, weight="normal")
        if t > c[0] + 0.8:
            st.text(6.6, 5.6, "徒歩 ・ 自転車 ・ 電車 ・ 車 ・ 馬 ・ ヘリコプター ・ 人間大砲 ……", 30, INK, ha="center")
            st.text(6.6, 4.9, "4 つの地域 × 23 の通勤手段を、1 年分の計算で比べる", 30, GREY, ha="center", weight="normal")

    # ------------------------------------------------------------ 2: ルール

    def rules(self, t, c, T):
        d, st, ax = self.d, self.st, self.st.begin(sky="#263039", ground=0)
        feats = {"urban": "渋滞・電車 4 分おき", "suburb": "職場は都心・電車 8 分おき", "rural": "道は空いている・バス 1 時間おき", "mountain": "標高差 400 m・川・雪 70 日"}
        if t < c[2]:
            st.text(0.6, 8.3, "舞台: 4 つの地域", 40, GOLD)
            for i, (key, R) in enumerate(d.regions.items()):
                y = 6.7 - i * 1.45
                g = smooth(c[0] + i * 0.35, c[0] + 0.6 + i * 0.35, t)
                L = R["distance_km"] / 20 * 6.0 * g
                drop = 0.5 * g if key == "mountain" else 0.0
                st.text(0.6, y + 0.3, R["name"], 34, INK)
                ax.plot([3.4, 3.4 + L], [y + drop, y], color=REGION_SKY[key], lw=26, solid_capstyle="round", zorder=5)
                ax.plot([3.4, 3.4 + L], [y + drop, y], color=GREY, lw=2, ls=(0, (6, 6)), zorder=6)
                house(ax, 3.4, y + drop, 0.8)
                if g > 0.95:
                    office(ax, 3.4 + L, y, 0.7)
                    st.text(3.4 + L + 0.6, y + 0.45, f"片道 {R['distance_km']:.0f} km", 30, GOLD)
                    st.text(3.4 + L + 0.6, y - 0.1, feats[key], 20, GREY, weight="normal")
            return
        st.text(0.6, 8.3, "評価: ぜんぶ「円」に直して足す", 40, GOLD)
        ce = d.central
        items = [("お金", "運賃・燃料・車体・罰金・医療費・洗濯", PARTS[0][1]), ("時間", f"1 時間 {ce['time_yen_per_hour']:,} 円(遅刻しない出発時刻で数える)", PARTS[1][1]),
                 ("汗と疲労", "体を動かす時間は重く数える。汗だくなら着替え", PARTS[2][1]), ("事故", f"命 1 人 {ce['vsl_yen'] / 1e8:.2f} 億円 × 死亡の確率", PARTS[3][1]),
                 ("運動の効果", "歩く・こぐ・走るぶんだけ 死亡率が下がる(マイナス)", GREEN)]
        for i, (k, v, col) in enumerate(items):
            g = smooth(c[2] + i * 0.3, c[2] + 0.5 + i * 0.3, t)
            if g <= 0:
                continue
            y = 7.0 - i * 0.95
            ax.add_patch(Rectangle((0.8, y - 0.3), 3.0 * g, 0.6, color=col, zorder=20))
            st.text(1.0, y, k, 28, DARK if col == GREEN else INK, stroke=False)
            st.text(4.1, y, v, 25, INK, weight="normal")
        if t >= c[3]:
            st.panel(2.0, 1.2, 9.6, 1.0, color=GOLD, alpha=0.95)
            st.text(6.8, 1.7, "合計 [万円/年] がいちばん小さい手段が 最強", 32, DARK, ha="center", stroke=False)

    # ------------------------------------------------------------ 3: 学会発表

    def slide(self, title, page):
        st, ax = self.st, self.st.begin(sky="#1b2228", ground=0)
        ax.add_patch(Rectangle((0.7, 1.75), 11.7, 6.75, color="#f5f5f0", zorder=5))
        ax.add_patch(Rectangle((0.7, 7.55), 11.7, 0.95, color="#2f5d8a", zorder=6))
        st.text(1.0, 8.02, title, 32, "#ffffff", stroke=False, z=7)
        st.text(12.2, 1.95, f"{page} / 7", 16, "#555555", ha="right", stroke=False, z=7, weight="normal")
        ax.add_patch(Rectangle((0, 0), W, 1.3, color="#11161a", zorder=4))
        return ax

    def ink(self, x, y, s, size=24, color="#1c2530", **kw):
        return self.st.text(x, y, s, size, color, stroke=False, z=8, **kw)

    def method(self, t, c, T):
        d, st = self.d, self.st
        i = max(self.prod.line_at(self.scene("method"), t), 0)
        cm = d.cfg["commuter"]
        if i == 0:
            self.slide("最強の通勤手段の数値的検討", 1)
            self.ink(6.55, 5.6, "4 地域 × 23 手段の 年間コストの比較", 34, ha="center")
            self.ink(6.55, 4.6, "○ずんだもん(ずんだ餅研究室)", 26, ha="center", weight="normal")
            self.ink(6.55, 3.3, "モンテカルロ計算 ・ 力のつり合い ・ 人体の熱収支 ・ 弾道計算", 25, "#2f5d8a", ha="center", weight="normal")
        elif i == 1:
            ax = self.slide(f"① 1 年分の通勤を {cm['sim_years']} 年ぶん計算する", 2)
            self.ink(1.1, 6.9, f"年 {cm['work_days_per_year']} 日 × {cm['sim_years']} 年。日ごとに 雨・雪・風・渋滞・電車の遅れ・気温 を乱数で決める(シード固定)", 22, weight="normal")
            z = np.load(OUT / "go_minutes_urban.npz")
            n = int(240 * smooth(c[1] + 0.3, c[1] + 4.0, t))
            for k, (mode, col) in enumerate((("train", "#2f5d8a"), ("car", "#d1495b"), ("bicycle", "#3a8f5a"))):
                y0 = 5.45 - k * 1.3
                v = z[mode][:240]
                self.ink(1.1, y0 + 0.45, d.name[mode], 22, col)
                self.ink(1.1, y0 - 0.05, f"平均 {v.mean():.0f} 分", 20, "#555555", weight="normal")
                xs = 3.2 + np.arange(n) * (8.8 / 240)
                ax.vlines(xs, y0 - 0.35, y0 - 0.35 + (v[:n] - 20) / 60 * 1.1, color=col, lw=1.6, zorder=8)
                ax.plot([3.2, 12.0], [y0 - 0.35] * 2, color="#888888", lw=1, zorder=8)
            self.ink(7.6, 2.02, "都市部の行きの所要時間(1 年分。棒 1 本が 1 日)", 21, "#555555", ha="center", weight="normal")
        elif i == 2:
            ax = self.slide("② 速さは 力のつり合いから", 3)
            self.ink(1.2, 6.6, r"$P = \left[\, m g\,(C_{rr} + s) + \frac{1}{2}\,\rho\, C_d A\, v^{2} \right] v$", 34)
            self.ink(1.2, 5.75, "P: こぐ出力  m: 質量  s: 坂の勾配  第 2 項: 空気抵抗。 v について解く", 22, "#555555", weight="normal")
            p = d.P["bicycle"]
            grades = np.linspace(-0.05, 0.08, 60)
            v = np.array([min(ph.steady_speed(p["power_w"], p["mass_kg"], g, p["crr"], p["cda"]) * 3.6, p["cap_kmh"]) for g in grades])
            show = int(60 * smooth(c[2] + 0.5, c[2] + 3.0, t))
            gx = 2.2 + (grades + 0.05) / 0.13 * 8.5
            ax.plot(gx[:show], 2.5 + v[:show] / 30 * 2.6, color="#d1495b", lw=4, zorder=8)
            ax.plot([2.2, 10.7], [2.5, 2.5], color="#333333", lw=1.5, zorder=8)
            ax.plot([2.2, 2.2], [2.5, 5.2], color="#333333", lw=1.5, zorder=8)
            for g in (-0.05, 0.0, 0.05):
                self.ink(2.2 + (g + 0.05) / 0.13 * 8.5, 2.25, f"{g:+.0%}", 19, "#555555", ha="center", weight="normal")
            self.ink(10.9, 2.5, "坂の勾配", 19, "#555555", weight="normal")
            self.ink(2.3, 5.2, f"自転車の速さ [km/h](出力 {p['power_w']} W)", 20, "#555555", weight="normal")
            v0 = float(np.interp(0.0, grades, v))
            self.ink(6.0, 2.5 + v0 / 30 * 2.6 + 0.35, f"平地 {v0:.0f} km/h", 21, "#d1495b")
        elif i == 3:
            ax = self.slide("③ 汗は 体の熱収支から", 4)
            self.ink(1.2, 6.75, r"$E_{req} = M - W - (C + R) - E_{res}$" + "      " + r"$w = E_{req}\,/\,E_{max}$", 30)
            self.ink(1.2, 6.05, "M: 代謝  W: 仕事  C+R: 服ごしの対流と放射  E_res: 呼吸。 w: 皮膚のぬれ率(1 で全身びしょぬれ)", 20, "#555555", weight="normal")
            temps = np.linspace(0, 35, 71)
            kinds = [("徒歩", "walk"), ("自転車", "bicycle"), ("電動アシスト", "e_bike"), ("ランニング", "run")]
            show = smooth(c[3] + 0.4, c[3] + 3.0, t)
            for k, (lab, kind) in enumerate(kinds):
                m_w, w_w, air = d.exertion(kind)
                wet = d.wettedness(m_w, w_w, temps, air, 0.65)["wettedness"]
                y0 = 4.9 - k * 0.72
                self.ink(3.1, y0 + 0.28, lab, 19, ha="right")
                nshow = int(len(temps) * show)
                ax.imshow(wet[None, :nshow], extent=(3.3, 3.3 + 8.0 * nshow / len(temps), y0, y0 + 0.56), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto", zorder=8)
            ax.set_xlim(0, W)
            ax.set_ylim(0, H)
            for tc in (0, 10, 20, 30):
                self.ink(3.3 + tc / 35 * 8.0, 2.5, f"{tc} ℃", 19, "#555555", ha="center", weight="normal")
            self.ink(11.5, 2.5, "気温", 19, "#555555", weight="normal")
            grad = np.linspace(0, 1, 50)[None, :]
            ax.imshow(grad, extent=(4.2, 7.2, 1.95, 2.12), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto", zorder=8)
            ax.set_xlim(0, W)
            ax.set_ylim(0, H)
            self.ink(4.1, 2.03, "乾いている", 17, "#555555", ha="right", weight="normal")
            self.ink(7.3, 2.03, "びしょぬれ(ぬれ率 1)   湿度 65%・服は気温に合わせる", 17, "#555555", weight="normal")
        elif i == 4:
            self.slide("④ 地形と 届く距離", 5)
            if self.terrain:
                k = int((t - c[4]) * self.prod.fps * 0.6) % len(self.terrain)
                st.image(plt.imread(self.terrain[k]), 1.2, 2.2, 8.0, 5.0, z=8)
            s, zk = d.zipline()
            self.ink(9.4, 6.5, "山間部(標高差 400 m)", 23)
            self.ink(9.4, 5.8, f"滑空 {d.glide_km():.1f} km", 25, "#d1495b")
            self.ink(9.4, 5.2, f"ジップライン {zk:.1f} km", 25, "#2f5d8a")
            self.ink(9.4, 4.6, f"(勾配 {s:.1%} 以上)", 20, "#555555", weight="normal")
            self.ink(9.4, 3.8, "高さは 6 倍に強調", 18, "#555555", weight="normal")
        elif i == 5:
            self.slide("⑤ 円に換算して足す", 6)
            ce = d.central
            self.ink(1.1, 6.5, "合計 = お金 + 時間 + 疲労 + 事故 − 運動の効果 + CO₂", 30)
            rows = [("時間", f"{ce['time_yen_per_hour']:,} 円/時(行きは 95% の日に間に合う出発時刻)"), ("疲労", f"運転より 1 MET きつい運動ごとに 時間を {ce['fatigue_per_met_hour']:g} 倍ぶん上乗せ"),
                    ("事故", f"死亡の確率 × {ce['vsl_yen'] / 1e8:.2f} 億円(国の事業評価の値)"), ("運動", "WHO の評価手法: 歩く・こぐ時間に応じて死亡率が下がる"),
                    ("CO₂", f"{ce['co2_yen_per_t']:,} 円/トン")]
            for k, (a, b) in enumerate(rows):
                self.ink(1.3, 5.5 - k * 0.68, a, 23, "#2f5d8a")
                self.ink(2.8, 5.5 - k * 0.68, b, 21, weight="normal")
        else:
            self.slide("⑥ 前提と限界", 7)
            notes = ["事故の確率: 徒歩・自転車・二輪・車は 英国の統計で代用(日本の手段別の値が見つからない)", "道路の速度・運賃・気象は 公的な統計。それ以外は 仮定の置き値が多い",
                     "汗: 日射と 信号待ちの無風は 入れていない。疲労の重みは 交通の研究の値からの概算", "楽しさ・荷物・服装・法的に許されるかは 点数に入れていない", "→ 順位は目安。前提は README と sources.md に書いた"]
            for k, s in enumerate(notes):
                self.ink(1.2, 6.6 - k * 0.85, ("" if s.startswith("→") else "・ ") + s, 20, "#d1495b" if s.startswith("→") else "#1c2530", weight="bold" if s.startswith("→") else "normal")

    def scene(self, name):
        return next(s for s in self.prod.scenes if s.name == name)

    # ------------------------------------------------------------ 4: 都市部(競争と結果)

    def urban(self, t, c, T):
        d, st = self.d, self.st
        if t >= c[4]:
            st.begin(sky="#263039", ground=0)
            self.bars("urban", t, c[4] + 0.2)
            return
        ax = st.begin(sky=REGION_SKY["urban"], ground=0)
        R = d.regions["urban"]
        st.text(0.5, 8.45, f"都市部(片道 {R['distance_km']:.0f} km)  玄関から職場まで", 36, GOLD)
        times = {m: d.r("urban", m)["go_mean"] for m in RACE}
        tmax = sorted(times.values())[-2] * 1.03
        sim = tmax * float(np.clip((t - c[1] - 0.4) / max(c[4] - 1.2 - c[1] - 0.4, 1e-6), 0, 1))
        st.text(15.5, 8.45, f"経過 {sim:3.0f} 分", 36, INK, ha="right")
        x0, x1 = 3.9, 11.0
        for i, m in enumerate(RACE):
            y = 7.05 - i * 0.82
            p = min(sim / times[m], 1.0)
            ax.plot([x0, x1], [y, y], color="#55616c", lw=2, zorder=3)
            st.text(x0 - 1.0, y + 0.3, d.name[m].replace("(125cc)", ""), 22, INK, ha="right")
            house(ax, x0 - 0.5, y, 0.5)
            office(ax, x1 + 0.5, y, 0.42)
            draw_mode(ax, m, x0 + (x1 - x0) * p, y, 0.52, t * 9 if p < 1 else 0, t)
            if p >= 1:
                st.text(x1 + 1.0, y + 0.3, f"{times[m]:.0f} 分", 24, GOLD)
            elif sim >= tmax:
                st.text(x1 + 1.0, y + 0.3, f"{times[m]:.0f} 分", 24, GREY)
        st.text(0.5, 0.42, "所要時間は 1 年の平均(待ち・乗り換え・駐車・着替えを含む)", 18, GREY, weight="normal")

    # ------------------------------------------------------------ 5: 汗と疲労

    def sweat(self, t, c, T):
        d, st = self.d, self.st
        R = d.regions["urban"]
        r = d.r("urban", "bicycle")
        if t >= c[4]:
            ax = st.begin(sky="#263039", ground=0)
            st.text(0.5, 8.45, "汗と疲労を 数えない / 数える(都市部の上位 5)", 36, GOLD)
            for j, (label, col) in enumerate((("数えない", GREY), ("数える", GOLD))):
                names = d.effect_names("urban", label)
                x = 0.9 + j * 6.1
                g = smooth(c[4] + j * 1.4, c[4] + 0.6 + j * 1.4, t)
                if g <= 0:
                    continue
                st.panel(x - 0.3, 2.3, 5.9, 5.4)
                st.text(x, 7.2, f"汗と疲労を{label}", 30, col)
                for k, nm in enumerate(names):
                    hot = nm in ("自転車", "電動アシスト自転車", "徒歩", "ランニング")
                    st.text(x + 0.2, 6.3 - k * 0.8, f"{k + 1} 位  {nm}", 28, RED if hot else INK)
            st.text(0.5, 1.75, "赤 = 体を動かす手段", 20, RED, weight="normal")
            return
        ax = st.begin(sky=REGION_SKY["urban"])
        month = int(np.clip((t - c[0]) / max(c[4] - c[0], 1e-6) * 12, 0, 11)) if t >= c[1] else 4
        temp = 0.5 * (R["temp_mean_c"][month] + R["temp_min_c"][month])
        m_w, w_w, air = d.exertion("bicycle")
        hb = d.wettedness(m_w, w_w, temp, air * R["signal_factor"], R["humidity_pct"][month] / 100)
        wet = float(hb["wettedness"])
        self.road(t=t, speed=5)
        head = bike(ax, 4.2, 1.6, 2.4, t * 9)
        if t >= c[1]:
            sweat(ax, head, 2.4, wet, t)
        st.text(0.5, 8.45, "自転車通勤(都市部)", 36, GOLD)
        if t >= c[1]:
            st.panel(0.5, 5.6, 6.2, 2.3)
            st.text(0.8, 7.45, f"{month + 1} 月の朝  {temp:4.1f} ℃", 30, INK)
            st.text(0.8, 6.75, f"皮膚のぬれ率 {wet:.2f}", 26, BLUE)
            ax.add_patch(Rectangle((0.8, 6.0), 5.6, 0.3, color="#00000066", zorder=40))
            ax.add_patch(Rectangle((0.8, 6.0), 5.6 * wet, 0.3, color=BLUE, zorder=41))
            th = d.P["effort"]["sweat"]["wet_threshold"]
            ax.plot([0.8 + 5.6 * th] * 2, [5.9, 6.4], color=INK, lw=3, zorder=42)
            st.text(0.8 + 5.6 * th, 5.75, "▲服がぬれる目安", 15, INK, ha="center", weight="normal")
        items = [("行き(平均)", f"{r['go_mean']:.0f} 分", INK), ("お金", man(r["cost_total"]) + "/年", GREEN)]
        if t >= c[1]:
            items.append(("1 年でかく汗", f"{r['sweat_l']:.0f} L", BLUE))
        if t >= c[2]:
            items.append(("汗だくで着く日", f"年 {r['sweaty_days']:.0f} 日", BLUE))
        if t >= c[3]:
            items.append(("疲労の換算", man(r["g_疲労"]) + "/年", PARTS[2][1]))
        self.stat_card(7.1, 7.3, "自転車の 1 年", items, w=5.3)

    # ------------------------------------------------------------ 6〜8: 地域ごとの結果

    def region(self, key, t, c, T):
        d, st = self.d, self.st
        ax = st.begin(sky="#263039", ground=0)
        self.bars(key, t, c[0] + 0.3)

    def suburb(self, t, c, T):
        self.region("suburb", t, c, T)

    def rural(self, t, c, T):
        self.region("rural", t, c, T)

    def mountain(self, t, c, T):
        self.region("mountain", t, c, T)

    # ------------------------------------------------------------ 9: 変わり種

    def card(self, region, mode, extra=()):
        d = self.d
        r = d.r(region, mode)
        rank = next((i + 1 for i, x in enumerate(d.ranked(region)) if x["mode"] == mode), None)
        n = len(d.ranked(region))
        items = [("行き(使えた日)", hm(r["go_main_mean"]), INK), ("使える日", f"{r['avail']:.0%}", INK if r["avail"] > 0.8 else RED),
                 ("お金", man(r["cost_total"]) + "/年", INK), ("換算合計", man(r["g_total"]) + "/年", GOLD)]
        items.append(("順位", f"{rank} 位 / {n}" if rank else "順位外(使える日が半分未満)", GREY))
        self.stat_card(6.5, 7.3, f"{d.name[mode]}({d.regions[region]['name']})", items + list(extra), w=5.9)

    def exotic(self, t, c, T):
        d, st = self.d, self.st
        i = max(self.prod.line_at(self.scene("exotic"), t), 0)
        lt = t - c[i]
        if i == 0:
            ax = st.begin()
            self.road(t=t, speed=4)
            horse(ax, 3.0, 1.6, 1.6, t * 9)
            heli(ax, 8.0, 5.0 + 0.2 * math.sin(t * 2), 1.5, t * 25)
            canopy(ax, 12.0, 3.5 - 0.3 * t, 1.2)
            st.text(7.0, 7.9, "ここからは 変わり種", 60, GOLD, ha="center")
        elif i in (1, 2):
            ax = st.begin(sky=REGION_SKY["suburb"])
            for k in range(7):
                office(ax, 0.8 + k * 1.0 - (t * 1.5) % 1.0, 1.6, 0.8 + 0.4 * ((k * 7) % 3))
            heli(ax, 3.6, 5.3 + 0.15 * math.sin(t * 3), 1.6, t * 25)
            r = d.r("suburb", "helicopter")
            self.card("suburb", "helicopter", [("運賃など", man(r["cost_variable"]) + "/年", RED)] if i == 2 else ())
        elif i in (3, 4):
            ax = st.begin(sky=REGION_SKY["mountain"])
            ax.add_patch(Polygon([(0, 1.6), (3, 5.5), (6, 2.5), (9, 6.2), (13, 1.6)], color="#2a3a33", zorder=2))
            self.road(t=0)
            stick(ax, 3.0, 1.6, 1.7, 0, arm="thumb", mood=-1 if i == 4 else 1)
            if i == 3 or (lt % 4.0) > 3.0:
                car(ax, (lt * 6) % 22 - 3, 1.2, 1.3)
            R = d.regions["mountain"]
            wait = ph.hitch_wait_mean_min(R["traffic_flow_veh_h"], d.P["hitchhike"]["pickup_prob"])
            extra = [("平均の待ち時間", hm(wait), RED)] if i == 4 else []
            self.card("mountain", "hitchhike", extra)
            if i == 4:
                st.text(3.0, 5.2, f"通る車は 1 時間に {R['traffic_flow_veh_h']} 台", 24, GREY, ha="center", weight="normal")
        elif i == 5:
            ax = st.begin(sky=REGION_SKY["rural"])
            self.road(t=t, speed=3)
            horse(ax, 3.2, 1.6, 2.0, t * 9)
            r = d.r("rural", "horse")
            self.card("rural", "horse", [("毎日の世話", f"{d.P['horse']['care_min_day']} 分", RED)])
        elif i in (6, 7):
            ax = st.begin(sky=REGION_SKY["mountain"], ground=0)
            R = d.regions["mountain"]
            air = R["distance_km"] / R["detour_factor"]
            x0, x1, y_top, y_bot = 1.0, 11.6, 6.2, 2.4
            ax.add_patch(Polygon([(x0 - 1, y_top), (x0, y_top), (x1, y_bot), (x1 + 1, y_bot), (x1 + 1, 0), (x0 - 1, 0)], color="#2a3a33", zorder=2))
            house(ax, x0 + 0.2, y_top - 0.06, 0.8)
            office(ax, x1 - 0.3, y_bot, 0.6)
            sx = lambda km: x0 + (x1 - x0) * km / air
            sy = lambda km: y_top + (y_bot - y_top) * km / air
            st.text(6.8, 8.4, f"山間部: 直線 {air:.1f} km で 標高差 {R['elevation_drop_m']:.0f} m(高さは強調)", 28, GOLD, ha="center")
            if i == 6:
                g_km = d.glide_km()
                p = smooth(0.3, 3.0, lt)
                gx, gy = sx(g_km * p), y_top + 0.9 - (0.9 + (y_top - sy(g_km))) * p
                ax.plot([x0 + 0.2, sx(g_km)], [y_top + 0.9, sy(g_km)], color=RED, lw=2, ls="--", zorder=5)
                canopy(ax, gx, gy - 0.2, 0.55, wing=True)
                st.text(sx(g_km), sy(g_km) - 0.55, f"ここまで {g_km:.1f} km", 24, RED, ha="center")
                st.text(sx((g_km + air) / 2), sy((g_km + air) / 2) + 0.8, f"残り {(air - g_km) * R['detour_factor']:.1f} km は 機材を背負って歩く", 24, INK, ha="center")
                need = ph.required_drop(air * 1000, d.P["paraglider"]["glide_ratio"], d.P["paraglider"]["reserve_m"])
                st.text(6.8, 7.6, f"全部を飛ぶには 標高差 {need:,.0f} m が必要", 24, GREY, ha="center", weight="normal")
            else:
                s, z_km = d.zipline()
                ax.plot([x0 + 0.2, sx(z_km)], [y_top + 0.5, sy(z_km) + 0.25], color=BLUE, lw=3, zorder=5)
                p = smooth(0.3, 3.0, lt)
                stick(ax, x0 + 0.2 + (sx(z_km) - x0 - 0.2) * p, y_top + 0.5 + (sy(z_km) + 0.25 - y_top - 0.5) * p - 0.95, 0.6, 0.4, arm="up")
                st.text(sx(z_km), sy(z_km) - 0.55, f"張れるのは {z_km:.1f} km", 24, BLUE, ha="center")
                st.text(6.8, 7.6, f"止まらずに着くには 勾配 {s:.1%} 以上(道の平均は {R['elevation_drop_m'] / (air * 1000):.1%})", 24, GREY, ha="center", weight="normal")
        elif i == 8:
            ax = st.begin(sky=REGION_SKY["mountain"], ground=0)
            ax.add_patch(Rectangle((0, 0), W, 2.2, color="#2b6f9e", zorder=2))
            xs = np.linspace(0, W, 80)
            ax.plot(xs, 2.2 + 0.08 * np.sin(xs * 3 - t * 4), color="#9fd3f5", lw=3, zorder=3)
            raft(ax, 3.2, 2.15 + 0.06 * math.sin(t * 4), 2.0)
            self.card("mountain", "raft", [("流れの速さ", f"時速 {d.raft_kmh():.1f} km", BLUE)])
        elif i == 9:
            ax = st.begin(sky=REGION_SKY["urban"])
            for k in range(6):
                office(ax, 0.8 + k * 1.0, 1.6, 0.8 + 0.4 * ((k * 7) % 3))
            canopy(ax, 3.3, 6.5 - 0.9 * lt, 1.3)
            R = d.regions["urban"]
            self.card("urban", "parachute", [("飛行場まで", f"車で {R['airfield_km']:.0f} km", RED)])
        else:
            ax = st.begin(sky="#5d6d78")
            ax.add_patch(Rectangle((0, 0), W, 1.6, color="#e6edf2", zorder=2))
            sled(ax, 1.5 + (t * 0.8) % 2, 1.6, 1.4, t * 12)
            for k in range(30):
                ax.add_patch(Circle(((k * 2.7 + t * 0.7) % W, (k * 1.9 - t * 1.3) % H), 0.05, color="#ffffff", zorder=4))
            r = d.r("mountain", "dog_sled")
            self.stat_card(6.5, 7.3, "犬ぞり・スキー(山間部)", [("使える日(雪の日)", f"{r['avail']:.0%}", RED), ("犬ぞりのお金", man(r["cost_total"]) + "/年", INK),
                                                         ("スキー", "坂がゆるくて 滑らない", GREY)], w=5.9)

    # ------------------------------------------------------------ 10: 人間大砲

    def cannon(self, t, c, T):
        d, st = self.d, self.st
        v0, shot, n = d.cannon_plan("urban")
        r = d.r("urban", "human_cannon")
        if c[1] <= t < c[2]:
            ax = st.begin(sky="#263039", ground=0)
            st.text(0.5, 8.45, "人間大砲: 初速と飛距離", 36, GOLD)
            v = np.array([float(x["v0_ms"]) for x in d.cannon])
            rng_m, vac = np.array([float(x["range_m"]) for x in d.cannon]), np.array([float(x["vacuum_range_m"]) for x in d.cannon])
            lx = lambda a: 2.0 + (np.log10(a) - 1.3) / (3.9 - 1.3) * 10.5
            ly = lambda a: 1.6 + (np.log10(a) - 1.5) / (7 - 1.5) * 6.0
            show = max(2, int(len(v) * smooth(c[1] + 0.2, c[1] + 3.0, t)))
            ax.plot(lx(v), ly(vac), color=GREY, lw=2, ls="--", zorder=5)
            ax.plot(lx(v[:show]), ly(rng_m[:show]), color=RED, lw=5, marker="o", zorder=6)
            st.text(lx(v[-1]) - 0.2, ly(vac[-1]) - 0.1, "真空なら", 20, GREY, ha="right", weight="normal")
            for km in (8, 20):
                ax.plot([2.0, 12.5], [ly(km * 1000)] * 2, color=GOLD, lw=1.5, zorder=4)
                st.text(12.6, ly(km * 1000), f"通勤 {km} km", 20, GOLD)
            for a in (30, 100, 1000, 8000):
                st.text(lx(a), 1.25, f"{a:,}", 18, GREY, ha="center", weight="normal")
            st.text(7.2, 0.8, "初速 [m/s]", 20, GREY, ha="center", weight="normal")
            ax.plot([2.0, 12.5], [1.6, 1.6], color=GREY, lw=1.5)
            if show == len(v):
                st.text(lx(v[-1]), ly(rng_m[-1]) + 0.45, f"頭打ち {rng_m.max() / 1000:.1f} km", 28, RED, ha="right")
            return
        ax = st.begin(sky=REGION_SKY["urban"])
        st.text(0.5, 8.45, "人間大砲(都市部)", 36, GOLD)
        if t < c[3]:
            cyc = (t % 2.4) / 2.4
            tip = cannon(ax, 2.0, 1.6, 2.0, 44)
            ax.add_patch(Rectangle((9.9, 1.6), 0.12, 1.5, color=GREY, zorder=5))
            ax.add_patch(Rectangle((11.6, 1.6), 0.12, 1.5, color=GREY, zorder=5))
            ax.plot([9.9, 11.7], [3.0, 3.0], color=INK, lw=2, ls=":", zorder=5)
            if t >= c[0] + 0.5:
                p = smooth(0.15, 0.8, cyc)
                x = tip[0] + (10.8 - tip[0]) * p
                y = tip[1] + (3.2 - tip[1]) * p + 4.2 * 4 * p * (1 - p) * 0.55
                if cyc > 0.15:
                    stick(ax, x, y - 0.5, 0.9, 0.6, arm="up")
                if 0.13 < cyc < 0.3:
                    ax.add_patch(Circle(tuple(tip), 0.5 * (1 - (cyc - 0.13) / 0.17) + 0.1, color=GOLD, alpha=0.8, zorder=30))
            if t >= c[2]:
                st.text(6.5, 7.3, f"加速度 {d.P['human_cannon']['accel_g']} G・砲身 {d.P['human_cannon']['barrel_m']} m → 初速 {v0:.0f} m/s", 28, INK, ha="center")
                st.text(6.5, 6.5, f"1 発で飛べるのは {shot['range_m']:.0f} m", 40, RED, ha="center")
            return
        R = d.regions["urban"]
        cols = 11
        k_now = int(n * smooth(c[3] + 0.2, c[4] - 0.3 if len(c) > 4 else T - 0.5, t))
        for k in range(n):
            x, y = 0.9 + (k % cols) * 1.05, 6.55 - (k // cols) * 1.08
            cannon(ax, x, y, 0.5, 44, z=10)
            if k < k_now:
                th = np.linspace(0, 1, 12)
                ax.plot(x + 0.35 + 0.7 * th, y + 0.55 + 0.9 * th * (1 - th), color=GOLD, lw=1.5, zorder=9)
        if k_now < n:
            x, y = 1.0 + (k_now % cols) * 1.05, 6.6 - (k_now // cols) * 1.5
            stick(ax, x + 0.6, y + 0.75, 0.35, 0.5, arm="up", z=30)
        st.text(6.5, 7.75, f"8 km に {n} 門を乗り継ぐ(装填と網から降りる時間を含めて {hm(r['go_main_mean'])})", 27, INK, ha="center")
        if len(c) > 4 and t >= c[4]:
            st.panel(0.8, 0.55, 11.4, 1.5, color=RED, alpha=0.92, z=45)
            st.text(6.5, 1.55, f"死亡の期待値 年 {r['fatal']:.1f} 回 ・ 換算合計 {man(r['g_total'])}/年", 32, INK, ha="center")
            st.text(6.5, 0.9, "※死亡率は 出典をたどれない伝聞からの概算(棒人間は無事です)", 18, INK, ha="center", weight="normal")

    # ------------------------------------------------------------ 11: 通勤しない

    def nocommute(self, t, c, T):
        d, st = self.d, self.st
        ax = st.begin(sky="#263039", ground=0)
        st.text(0.5, 8.45, "反則技: 通勤しない", 36, GOLD)
        regs = list(d.regions)
        st.text(4.2, 7.35, "地域", 22, GREY, ha="right", weight="normal")
        for j, lab in enumerate(("在宅勤務", "職場の隣に引っ越す", "通勤する手段の 1 位")):
            st.text(4.8 + j * 2.9, 7.35, lab, 20, GREY, weight="normal")
        for i, key in enumerate(regs):
            y = 6.4 - i * 1.0
            best = d.ranked(key)[0]
            st.text(4.2, y, d.regions[key]["name"], 28, INK, ha="right")
            if t >= c[1]:
                st.text(4.8, y, man(d.r(key, "remote_work")["g_total"]), 30, GREEN)
            if t >= c[2]:
                nd = d.r(key, "move_next_door")["g_total"]
                st.text(7.7, y, man(nd), 30, GREEN if nd < best["g_total"] else INK)
            st.text(10.6, y, f"{man(best['g_total'])}", 30, INK)
            st.text(10.6, y - 0.38, best["name"], 17, GREY, weight="normal")
        house(ax, 1.6, 0.7, 1.3)
        stick(ax, 3.1, 0.7, 1.0, 0, arm="up", mood=1)
        st.text(4.6, 1.0, "在宅勤務は 光熱費の増加だけを数えた。仕事の中身や住まいの広さは入れていない", 17, GREY, weight="normal")

    # ------------------------------------------------------------ 12: まとめ

    def ranking(self, t, c, T):
        d, st = self.d, self.st
        ax = st.begin(sky="#263039", ground=0)
        st.text(0.5, 8.45, "結果: 通勤する手段の 上位 3(換算合計 [万円/年])", 34, GOLD)
        for i, key in enumerate(d.regions):
            y = 7.2 - i * 1.15
            g = smooth(c[0] + i * 0.3, c[0] + 0.5 + i * 0.3, t)
            if g <= 0:
                continue
            R = d.regions[key]
            st.text(0.6, y, f"{R['name']}", 30, INK)
            st.text(0.6, y - 0.42, f"片道 {R['distance_km']:.0f} km", 18, GREY, weight="normal")
            for j, r in enumerate(d.ranked(key)[:3]):
                st.text(3.2 + j * 3.15, y, f"{j + 1}. {r['name'].replace('(125cc)', '')}", 27 if j == 0 else 23, GOLD if j == 0 else INK)
                st.text(3.2 + j * 3.15, y - 0.42, man(r["g_total"]), 19, GREY, weight="normal")
        st.text(7.2, 1.42, "※簡易モデルによる計算です。事故率は英国の統計の代用、仮定の値も多く、順位は目安です。", 18, GREY, ha="center", weight="normal")
        st.text(7.2, 1.05, "変わり種の手段が 法的に許されるかは 点数に入れていません。まねをしないでください。", 18, GREY, ha="center", weight="normal")
        v = d.video
        credit = "　".join(x for x in ((v.get("bgm") or {}).get("credit") if (v.get("bgm") or {}).get("body") else None, "音声：" + v["narration"]["credit"], (v.get("character") or {}).get("credit")) if x)
        st.text(7.2, 0.6, credit, 19, INK, ha="center", weight="normal")

    # ------------------------------------------------------------ フレーム

    def frame(self, sc, t, index):
        getattr(self, sc.name)(t, sc.cues, sc.length)
        st = self.st
        i = self.prod.line_at(sc, t)
        ch = self.d.video.get("character") or {}
        path = self.prod.narrator_frame(index)
        if path is not None:
            box = OffsetImage(plt.imread(path), zoom=72 / 100 * ch["scale_3d"], resample=True)
            st.ax.add_artist(AnnotationBbox(box, (ch["x_3d"], -0.01), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=58))
        if i >= 0 and sc.lines[i].telop:
            ln = sc.lines[i]
            if sc.name == "opening" and ln.size < 80:
                st.ax.add_patch(Rectangle((0, ln.y * H - 0.55), W, 1.1, color=DARK, alpha=0.75, zorder=59))
            st.telop(ln.telop, t, sc.cues[i], y=ln.y, size=ln.size, color=ln.color or INK)
        return st.fig


# ------------------------------------------------------------------ セリフ

def build_scenes(show: Show, edition: str) -> list[Scene]:
    """場面とセリフ。数値は計算結果から埋める。"""
    d = show.d
    L = Line
    top = {k: d.ranked(k) for k in d.regions}
    nm = lambda r: r["name"].replace("(125cc)", "")
    S = []

    def add(name, title, note, lines, **kw):
        S.append(Scene(name, title, note, lines, getattr(show, name), **kw))

    if edition == "full":
        add("opening", "冒頭ダイジェスト", "「今回のダイジェスト」の札のあと、本編の見どころを 2 秒ずつ早見せする(都市部の競争 → 汗だくの自転車 → 変わり種 → 人間大砲 → 結果の表)。右上に「ダイジェスト」の表示。",
            [L("今回のダイジェスト", "まずは、今回のダイジェストなのだ！", "cheer", "joy", size=88, color=GOLD, y=0.6),
             L("徒歩から人間大砲まで 23 の通勤手段を", "徒歩から人間大砲まで、23の通勤手段を、", "point", "smile", size=48, hold=4.6),
             L("時間・お金・事故・汗と疲れで採点して", "時間、お金、事故、汗と疲れで採点して、", "point", "joy", size=48, hold=3.6),
             L("最強の通勤手段を決める", "最強の通勤手段を決めるのだ。", "cheer", "star", size=48, hold=3.7),
             L("本編スタート", "それでは、本編なのだ！", "hips", "smile", size=88, color=GOLD, y=0.6)])
    add("title", "タイトル", "家から職場へとぼとぼ歩く棒人間。「遠い……」。手段の名前が並ぶ。",
        [L("最強の通勤手段はどれだ？", "最強の通勤手段は、どれなのだ？", "hips", "smile", size=84, color=GOLD, y=0.74),
         L("ずんだもんが シミュレーションで検証してみるのだ！", "ずんだもんが、シミュレーションで検証してみるのだ！", "cheer", "joy", size=46, y=0.74)])
    dist = sorted({R["distance_km"] for R in d.regions.values()})
    add("rules", "ルール", "前半: 4 つの地域の道のりを帯で表示(都市部・郊外都市・田舎・山間部。山間部は坂)。後半: 評価の項目(お金・時間・汗と疲労・事故・運動の効果)を色つきの札で並べ、「合計がいちばん小さい手段が最強」。",
        [L("", "舞台は、都市部、郊外、田舎、山間部の4つ。", "point", "smile"),
         L("", f"片道{dist[0]:.0f}キロから{dist[-1]:.0f}キロを、1年間通うのだ。", "idle", "smile", hold=2.5),
         L("", "時間もお金も事故も、汗や疲れも、ぜんぶ円に直して足すのだ。", "idea", "smile", hold=4.0),
         L("", "合計がいちばん小さい手段が、最強なのだ。", "hips", "joy")])
    if edition == "full":
        cm = d.cfg["commuter"]
        add("method", "学会発表(計算方法の解説)", "講演会場。スライドが映り、ずんだもんが発表する。①題目 ②1 年分の通勤(電車・車・自転車の毎日の所要時間が棒で並ぶ)③速さの式と、坂の勾配ごとの自転車の速さのグラフ ④汗の熱収支の式と、気温 × 手段のぬれ率のカラーマップ ⑤山間部の地形の 3D CG(道・川・滑空とジップラインが届く範囲)⑥換算式 ⑦前提と限界。",
            [L("", "ここで、どうやって調べたかを発表するのだ。", "hips", "smile"),
             L("", f"雨や雪、渋滞、電車の遅れをサイコロで決めて、{cm['sim_years']}年ぶんの通勤を計算したのだ。", "point", "smile", hold=5.5),
             L("", "自転車や馬の速さは、こぐ力と、坂と、空気抵抗のつり合いから出すのだ。", "point", "joy", hold=5.0),
             L("", "汗は、体の熱の出入りから計算するのだ。暑いほど、びしょびしょなのだ。", "point", "smile", hold=5.5),
             L("", "山からの滑空やジップラインが、どこまで届くかも計算したのだ。", "point", "smile", hold=4.5),
             L("", f"最後に、時間は1時間{d.central['time_yen_per_hour']}円、命は{d.central['vsl_yen'] / 1e8:.0f}億円として、ぜんぶ足すのだ。", "idea", "smile", hold=5.0),
             L("", "ただし、事故の確率はイギリスの統計の借り物で、仮定の数字も多いのだ。順位は目安なのだ。", "shrug", "trouble", hold=6.0)])
    # 都市部
    race = sorted(RACE, key=lambda m: d.r("urban", m)["go_mean"])
    fast, R = race[0], d.regions["urban"]
    u = top["urban"]
    gap_u = u[1]["g_total"] - u[0]["g_total"]
    if u[0]["mode"] == "e_scooter":
        # 電動キックボードが 1 位のとき: 交通ルールを守る前提と、差が反則金の何回ぶんかを添える
        ticket = d.P["e_scooter"]["ticket_yen"]
        n_ticket = math.ceil(gap_u / ticket)
        close = [L("前提: 交通ルールを 完璧に守る", "ただしこれは、交通ルールを完璧に守る前提なのだ。", "think", "jito", size=46, y=0.2, hold=4.0),
                 L(f"2 位 {nm(u[1])}との差は {man(gap_u)}(反則金 {n_ticket} 回ぶん)", f"2位の{nm(u[1])}との差は、{say_man(gap_u)}。反則金なら{n_ticket}回ぶんなのだ。事故や反則金で、簡単に順位がひっくり返るのだ。", "shrug", "trouble", size=42, y=0.2, hold=7.0)]
        esc_path = OUT / "escooter_risk.csv"                 # 電動キックボードの事故率を振った計算(run.py の出力)
        if esc_path.is_file():
            import csv
            with open(esc_path, encoding="utf-8-sig", newline="") as f:
                high = [e for e in csv.DictReader(f) if e["region"] == "urban"][-1]      # いちばん高く置いた場合
            if high["e_scooter_rank"] not in ("", "1"):
                first = high["rank1"].rsplit(" ", 1)[0]
                close.append(L(f"事故率を高めに見ると 1 位は{first}", f"それに、電動キックボードの事故率は、調べた資料によって、幅が大きいのだ。高めに見ると、1位は{first}に入れ替わるのだ。", "think", "jito", size=42, y=0.2, hold=7.5))
    elif gap_u < 0.05 * u[0]["g_total"]:
        close = [L(f"2 位 {nm(u[1])}とは {man(gap_u)}の僅差", f"ただし、2位の{nm(u[1])}との差は、{say_man(gap_u)}しかないのだ。前提しだいで入れ替わるのだ。", "shrug", "trouble", size=46, y=0.2, hold=5.0)]
    else:
        close = [L(f"2 位 {nm(u[1])}、3 位 {nm(u[2])}", f"2位は{nm(u[1])}、3位は{nm(u[2])}なのだ。", "idle", "smile", size=46, y=0.2)]
    if u[0]["mode"] != "e_scooter" and u[1]["mode"] == "e_scooter" and (OUT / "escooter_risk.csv").is_file():
        # 電動キックボードが 2 位のとき: 事故率を高めに置いていること、低めに置けば 1 位になることを添える(run.py の出力から)
        import csv
        with open(OUT / "escooter_risk.csv", encoding="utf-8-sig", newline="") as f:
            cases = [e for e in csv.DictReader(f) if e["region"] == "urban"]
        if any(e["e_scooter_rank"] == "1" for e in cases):
            close.append(L("電動キックボードは 事故率を高めに見て 2 位", "電動キックボードは、こがなくていいので、速くて楽なのだ。でも、事故が多いのだ。事故率は、調べた資料で幅が大きくて、高めに見ると2位。低めに見れば、1位になるのだ。", "think", "jito", size=42, y=0.2, hold=9.0))
    add("urban", "都市部", f"前半: 8 手段が玄関から職場まで競争(レーンごとに手段の絵が進み、着くと所要時間が出る。時間は 1 年の平均)。後半: 換算合計の上位 7 手段の横棒グラフ(お金・時間・疲労・死亡リスクの色分け)。",
        [L("", f"まずは都市部。片道{R['distance_km']:.0f}キロなのだ。", "point", "smile"),
         L("よーい、どん！", "よーい、どん！ 玄関から職場までの時間で競争なのだ。", "cheer", "joy", hold=4.0),
         L(f"{d.name[fast]}が {d.r('urban', fast)['go_mean']:.0f} 分で到着", f"いちばん速いのは{d.name[fast]}、{d.r('urban', fast)['go_mean']:.0f}分なのだ。", "point", "surprise", hold=3.5),
         L(f"車は渋滞で 平均時速 {R['road_speed_kmh']:.0f} km", f"車は渋滞で、時速{R['road_speed_kmh']:.0f}キロしか出ないのだ。", "shrug", "trouble", hold=3.5),
         L(f"都市部の 1 位: {nm(u[0])}", f"ぜんぶ円に直すと、1位は{nm(u[0])}。年{say_man(u[0]['g_total'])}ぶんなのだ。", "point", "joy", size=50, y=0.2, hold=4.5),
         *close])
    # 汗と疲労
    b = d.r("urban", "bicycle")
    w0, w1 = d.effect_names("urban", "数えない"), d.effect_names("urban", "数える")
    rank_b = next((i + 1 for i, x in enumerate(u) if x["mode"] == "bicycle"), None)
    flip = (L("汗と疲労を数えるかどうかで 順位が変わる", f"汗と疲れを数えなければ、1位は{w0[0]}。数えると、{w1[0]}に入れ替わって、自転車は{rank_b}位なのだ。", "surprise", "surprise", size=44, y=0.13, hold=6.0)
            if w0[0] != w1[0] else L("汗と疲労を数えても 1 位は変わらない", f"汗と疲れを数えても、1位は{w1[0]}のままなのだ。", "hips", "smile", size=44, y=0.13, hold=5.0))
    add("sweat", "汗と疲労", "自転車をこぐ棒人間。月が 1 月から 12 月へ進み、朝の気温と皮膚のぬれ率のメーターが動く。夏は汗のしずくが飛ぶ。右に自転車の 1 年の数値(所要時間・お金・汗の量・汗だくの日数・疲労の換算)。最後に、汗と疲労を数えない場合と数える場合の上位 5 を左右に並べる。",
        [L("自転車は 速くて 安くて 健康にいい", "自転車は、速くて安くて、健康にもいいのだ。", "point", "joy", size=48),
         L(f"でも夏は汗だく。1 年で {b['sweat_l']:.0f} L", f"でも夏は汗だく。1年でかく汗は、{b['sweat_l']:.0f}リットルなのだ。", "surprise", "panic", size=48, hold=4.0),
         L(f"汗だくで職場に着く日: 年 {b['sweaty_days']:.0f} 日", "汗だくで着いた日は、着替えの時間と洗濯代がかかるのだ。", "shrug", "trouble", size=46, hold=4.0),
         L("こぐ疲れも 時間のコストに上乗せ", "こぐ疲れも、時間のコストに上乗せするのだ。", "think", "jito", size=46, hold=3.5),
         flip])
    # 郊外・田舎・山間部
    feats = {"suburb": "職場は都心なのだ。", "rural": "道は空いているけれど、バスは1時間に1本なのだ。", "mountain": "標高差400メートルの山道なのだ。"}
    poses = {"suburb": ("point", "smile"), "rural": ("idle", "smile"), "mountain": ("point", "surprise")}
    if edition == "full":
        for key in ("suburb", "rural", "mountain"):
            R, rk = d.regions[key], top[key]
            gap = rk[1]["g_total"] - rk[0]["g_total"]
            add(key, R["name"], f"{R['name']}の換算合計の上位 7 手段の横棒グラフ。右下に 1 位の手段の絵。",
                [L("", f"{R['name']}は、片道{R['distance_km']:.0f}キロ。{feats[key]}", *poses[key], hold=4.0),
                 L(f"{R['name']}の 1 位: {nm(rk[0])}", f"1位は{nm(rk[0])}。年{say_man(rk[0]['g_total'])}ぶんなのだ。", "point", "joy", size=50, y=0.2, hold=3.5),
                 L(f"2 位 {nm(rk[1])}(差は {man(gap)})", f"2位は{nm(rk[1])}。差は{say_man(gap)}なのだ。", "idle", "smile", size=46, y=0.2)])
        # 変わり種
        h = d.r("suburb", "helicopter")
        fastest = min((r for r in top["suburb"]), key=lambda r: r["go_p95"])["mode"] == "helicopter"
        Rm = d.regions["mountain"]
        wait = ph.hitch_wait_mean_min(Rm["traffic_flow_veh_h"], d.P["hitchhike"]["pickup_prob"])
        ho = d.r("rural", "horse")
        s, z_km = d.zipline()
        rf, pc = d.r("mountain", "raft"), d.r("urban", "parachute")
        ds = d.r("mountain", "dog_sled")
        cheap = min(top["mountain"], key=lambda r: r["cost_total"])["mode"] == "hitchhike"
        add("exotic", "変わり種", "変わり種の手段を 1 つずつ。左に絵(ヘリコプター、道ばたで親指を立てる棒人間、馬、山の断面と滑空の届く範囲、ジップライン、川下り、パラシュート、犬ぞり)、右に数値カード(行きの時間・使える日・お金・換算合計・順位)。",
            [L("", "ここからは、変わり種の通勤なのだ！", "cheer", "star"),
             L(f"ヘリコプター: 行き {h['go_main_mean']:.0f} 分" + ("で最速" if fastest else ""), f"ヘリコプター。郊外から{h['go_main_mean']:.0f}分。" + ("文句なしの最速なのだ。" if fastest else "さすがに速いのだ。"), "point", "star", size=46, hold=3.5),
             L(f"ただし 年 {man(h['cost_total'])}", f"ただし、お値段は年{say_man(h['cost_total'])}なのだ。", "surprise", "panic", size=50, color=RED, hold=3.5),
             L("ヒッチハイク: お金は" + ("最安" if cheap else "ほぼゼロ"), "ヒッチハイクは、お金がほとんどかからないのだ。", "point", "joy", size=46, hold=3.0),
             L(f"山間部では 平均 {hm(wait)}待ち", f"でも山間部では、車が通らなくて、平均{say_hm(wait)}待ちなのだ。", "shrug", "trouble", size=50, color=RED, hold=4.0),
             L(f"馬: 毎日の世話 {d.P['horse']['care_min_day']} 分・年 {man(ho['cost_total'])}", f"馬は、毎日の世話に{d.P['horse']['care_min_day']}分。えさ代などで、年{say_man(ho['cost_total'])}なのだ。", "think", "jito", size=44, hold=4.5),
             L("", f"パラグライダーは、標高差{Rm['elevation_drop_m']:.0f}メートルでは、{d.glide_km():.1f}キロしか飛べないのだ。残りは、機材を背負って歩くのだ。", "shrug", "trouble", hold=6.0),
             L("", f"ジップラインは、坂がゆるいと途中で止まるのだ。張れるのは{z_km:.1f}キロまでなのだ。", "point", "trouble", hold=5.0),
             L(f"川下り: 行きだけで {hm(rf['go_main_mean'])}", f"いかだの川下りは、流れが時速{d.raft_kmh():.1f}キロ。行きだけで{say_hm(rf['go_main_mean'])}かかるのだ。", "idle", "trouble", size=46, hold=5.0),
             L(f"パラシュート: まず飛行場まで {d.regions['urban']['airfield_km']:.0f} km", f"パラシュートは、まず飛行場まで車で{d.regions['urban']['airfield_km']:.0f}キロ。本末転倒なのだ。", "think", "jito", size=44, hold=4.5),
             L(f"犬ぞり・スキー: 使えるのは雪の日だけ(年 {ds['avail']:.0%})", "犬ぞりとスキーは、雪の日しか使えないのだ。", "cold", "pale", size=44, hold=4.0)])
    # 人間大砲
    v0, shot, n = d.cannon_plan("urban")
    hc = d.r("urban", "human_cannon")
    rmax = max(float(x["range_m"]) for x in d.cannon) / 1000
    lines = [L("人間大砲", "そして、人間大砲なのだ！", "cheer", "star", size=84, color=GOLD, y=0.62, hold=2.6),
             L(f"どれだけ速く撃っても {rmax:.1f} km で頭打ち", f"空気抵抗のせいで、どれだけ速く撃ち出しても、{rmax:.1f}キロで頭打ちなのだ。", "point", "surprise", size=44, y=0.05, hold=5.0),
             L("", f"しかも、人が耐えられる加速では、1発{shot['range_m']:.0f}メートルしか飛ばないのだ。", "shrug", "trouble", hold=4.5),
             L("", f"8キロ進むのに、{n}門の大砲を乗り継いで、{say_hm(hc['go_main_mean'])}かかるのだ。", "think", "jito", hold=5.0)]
    if edition == "full":
        lines.append(L("", f"計算上は、1年に{hc['fatal']:.1f}回、命を落とすのだ。やってはいけないのだ。", "surprise", "panic", hold=5.0))
    add("cannon", "人間大砲", "大砲から棒人間が撃ち出されて網に入る。続いて初速と飛距離のグラフ(空気抵抗ありは頭打ち、真空なら伸び続ける)。1 発の飛距離の表示。最後に、乗り継ぐ大砲を並べた図と、死亡の期待値(棒人間が担当。ずんだもんは解説のみ)。", lines)
    if edition == "full":
        rw = d.r("urban", "remote_work")
        wins = all(d.r(k, "move_next_door")["g_total"] < top[k][0]["g_total"] for k in d.regions)
        add("nocommute", "通勤しない", "4 地域の表: 在宅勤務、職場の隣に引っ越す、通勤する手段の 1 位の換算合計を並べる。",
            [L("", "最後に、反則技なのだ。", "idea", "star"),
             L(f"在宅勤務: 年 {man(rw['g_total'])}", f"在宅勤務は、光熱費だけ。年{say_man(rw['g_total'])}なのだ。", "cheer", "joy", size=50, y=0.25, hold=3.5),
             L("職場の隣に引っ越す", "職場の隣に引っ越すのも、家賃が上がるぶんを払って、" + ("どの地域でも通勤より安いのだ。" if wins else "かなり強いのだ。"), "point", "smile", size=50, y=0.25, hold=4.5)])
    add("ranking", "まとめ", "4 地域の、通勤する手段の上位 3 と換算合計の表。最後に注意書きとクレジット。",
        [L("", "結果は、このとおりなのだ。", "point", "smile", hold=4.0),
         (L("結論：最強の通勤は「通勤しない」", "結論。最強の通勤は、通勤しないことなのだ！", "cheer", "joy", size=60, color=GOLD, y=0.27, hold=4.0) if edition == "full" else
          L(f"ちなみに 在宅勤務なら 年 {man(d.r('urban', 'remote_work')['g_total'])}", f"ちなみに、在宅勤務なら年{say_man(d.r('urban', 'remote_work')['g_total'])}。最強の通勤は、通勤しないことなのだ！", "cheer", "joy", size=54, color=GOLD, y=0.27, hold=5.0)),
         L("数字は目安。前提は概要欄のリンクから", "数字は目安なのだ。前提と計算は、ぜんぶ公開しているのだ。", "hips", "smile", size=40, y=0.27, hold=4.5)], tail=2.5)
    return S


# ------------------------------------------------------------------ 3D の地形

def render_terrain(show: Show) -> None:
    """山間部の地形(道・川・滑空とジップラインが届く範囲)を 3D で描いた連番を作る。設定が同じなら再利用する。"""
    d = show.d
    cfg = d.video["terrain3d"]
    R = d.regions["mountain"]
    air = R["distance_km"] / R["detour_factor"]
    s, z_km = d.zipline()
    g_km = d.glide_km()
    sig = hashlib.sha1(json.dumps([cfg, air, R["elevation_drop_m"], s, z_km, g_km, 3]).encode()).hexdigest()
    out = OUT / "terrain3d"
    out.mkdir(exist_ok=True)
    frames = [out / f"{k:04d}.png" for k in range(cfg["frames"])]
    stamp = out / "signature.txt"
    if not (stamp.exists() and stamp.read_text() == sig and frames[-1].exists()):
        print(f"  3D の地形を描画中({cfg['frames']} フレーム)…", flush=True)
        ex = cfg["vertical_exaggeration"]
        x = np.linspace(0, air, 70)
        y = np.linspace(-2.5, 2.5, 40)
        X, Y = np.meshgrid(x, y)
        base = R["elevation_drop_m"] / 1000 * (1 - X / air)
        Z = (base + 0.12 * np.abs(Y) ** 1.5 + 0.03 * np.sin(X * 2.1) * np.cos(Y * 1.7)) * ex
        fig = plt.figure(figsize=(cfg["size"][0] / 100, cfg["size"][1] / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1], projection="3d")
        for k, path in enumerate(frames):
            ax.cla()
            ax.plot_surface(X, Y, Z, cmap="YlGn_r", linewidth=0, antialiased=True, alpha=0.95, rstride=1, cstride=1)
            ax.plot(x, 0 * x, (R["elevation_drop_m"] / 1000 * (1 - x / air)) * ex + 0.02, color="#2b6f9e", lw=3, zorder=10)           # 川
            ry = 0.9 + 0.5 * np.sin(x * 2.4)
            ax.plot(x, ry, (R["elevation_drop_m"] / 1000 * (1 - x / air) + 0.12 * np.abs(ry) ** 1.5) * ex + 0.03, color="#444444", lw=2.5, zorder=10)  # 道
            z0 = (R["elevation_drop_m"] / 1000 + 0.12 * 0.9 ** 1.5) * ex
            gx = np.linspace(0, g_km, 20)
            ax.plot(gx, 0.9 - 0.6 * gx / max(g_km, 1e-6), z0 + 0.25 - (z0 + 0.25 - (R["elevation_drop_m"] / 1000 * (1 - g_km / air)) * ex) * gx / g_km, color="#d1495b", lw=3.5, ls="--", zorder=12)
            zx = np.linspace(0, z_km, 20)
            ax.plot(zx, 0.9 + 0 * zx, z0 + 0.08 - s * zx * ex, color="#2f5d8a", lw=3.5, zorder=12)
            ax.set_box_aspect((air, 5, 3.2), zoom=1.75)
            ax.set_facecolor("#f5f5f0")
            ax.view_init(elev=24, azim=-125 + 40 * math.sin(2 * math.pi * k / cfg["frames"]))
            ax.set_axis_off()
            fig.savefig(path, dpi=100, facecolor="#f5f5f0")
        plt.close(fig)
        stamp.write_text(sig)
    show.terrain = frames


EDITIONS = {"full": {"label": "フル版", "out": "commute.mp4", "script": "script.md"},
            "digest": {"label": "ダイジェスト版", "out": "commute_digest.mp4", "script": "script_digest.md"}}


def make_production(edition: str) -> tuple[Show, Production]:
    show = Show(edition)
    ed = EDITIONS[edition]
    prod = Production(HERE, show.d.video, build_scenes(show, edition), TITLE, key=edition, label=ed["label"], out_name=ed["out"], script_name=ed["script"])
    show.prod = prod
    return show, prod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, list(EDITIONS))
    args = ap.parse_args()
    setup_japanese_font()
    plt.rcParams["font.weight"] = "bold"
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show, prod = make_production(args.edition)
    if not args.script and args.edition == "full":
        render_terrain(show)
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
