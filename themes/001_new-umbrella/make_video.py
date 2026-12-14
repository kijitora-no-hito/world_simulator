"""テーマ001の動画を作る。run.py の出力(outputs/*.csv, *.npz)を読んで描画する。

使い方:
    python make_video.py                 # outputs/umbrella.mp4 (1920x1080, 30fps, ナレーションと BGM つき)
    python make_video.py --preview 60    # 60フレームおきの静止画を outputs/preview/ に出すだけ
    python make_video.py --audio-only    # 映像は作り直さず、音声だけ作り直して付け直す
    python make_video.py --script        # 台本 script.md だけ書き出す
    python make_video.py --prepare       # 台本・3D CG・解説役の連番だけ作る(Blender を使う)
    python make_video.py --scenes 2 3    # その場面だけ書き出す(outputs/segments/)
    python make_video.py --assemble      # 書き出し済みの場面をつなぎ、音声を付ける
    python make_video.py --edition digest   # ダイジェスト版(レビュー前の構成)。上の各オプションと併用できる

画面とナレーションの数値はすべてシミュレーション出力から取っている。雨粒の位置の乱数は見た目だけのもので、シード固定。
ナレーションは VOICEVOX エンジン(起動しておく)、BGM は config/video.local.yaml で指定した曲を使う。
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from matplotlib import patheffects  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video import audio  # noqa: E402
from common.video.sprite import load_sprite  # noqa: E402
from common.video.encoder import VideoWriter, figure_to_rgb, find_ffmpeg, transcode  # noqa: E402
from umbrella import airjet, drops, flight, flow, geometry, rain, structure, wetting  # noqa: E402
from umbrella.rain import G  # noqa: E402

OUT = HERE / "outputs"
XL, YL = (-4.2, 3.8), (-0.55, 3.95)
SKY, GROUND, INK, RAIN, GOLD, RED, GREEN, BLUE = "#34424f", "#20272e", "#f2f2f2", "#a8d4ff", "#ffcf40", "#ff6b5e", "#6fe39a", "#4aa8ff"
STROKE = [patheffects.withStroke(linewidth=6, foreground="#101418")]


# ------------------------------------------------------------------ データ

def read_csv(name):
    with open(OUT / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class Data:
    def __init__(self):
        self.cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
        self.video = yaml.safe_load((HERE / "config" / "video.yaml").read_text(encoding="utf-8"))
        local = HERE / "config" / "video.local.yaml"
        if local.exists():
            for key, val in (yaml.safe_load(local.read_text(encoding="utf-8")) or {}).items():
                self.video.setdefault(key, {}).update(val)
        self.wet = read_csv("wetting.csv")
        self.jet = read_csv("airjet.csv")
        self.fly = read_csv("flight.csv")
        self.skirt = read_csv("skirt_sweep.csv")
        self.coat = read_csv("raincoat.csv")
        self.coat_frames = np.load(OUT / "raincoat_frames.npz")
        self.shapes = self.cfg["wetting"]["shapes"]
        self.limit = self.cfg["structure"]["hold_force_limit_n"]
        self.flow_rows = read_csv("flow_effect.csv")
        z = np.load(OUT / "flow_field.npz")
        self.flow = {k: (float(z[k]) if z[k].ndim == 0 and k != "signature" else z[k]) for k in ("u", "w", "solid", "dx", "x_origin", "reynolds")}

    def lower(self, shape, wind, tilt="best"):
        """下半身の受水量 [mL/分] を風速で線形補間する。"""
        rows = [r for r in self.wet if r["shape"] == shape and (r["best"] == "True" if tilt == "best" else float(r["tilt"]) == tilt)]
        return float(np.interp(wind, [float(r["wind"]) for r in rows], [float(r["下半身"]) for r in rows]))

    def lower_by_tilt(self, shape, wind, tilt):
        rows = sorted((float(r["tilt"]), float(r["下半身"])) for r in self.wet if r["shape"] == shape and float(r["wind"]) == wind)
        return float(np.interp(tilt, [a for a, _ in rows], [b for _, b in rows]))

    def force(self, shape, wind):
        return float(structure.hold_force(self.shapes[shape], wind, 0.0, self.cfg["structure"]))

    def jet_row(self, wind, width, speed):
        cand = [r for r in self.jet if float(r["wind"]) == wind and float(r["slot_width"]) == width and float(r["jet_speed"]) == speed]
        return min(cand, key=lambda r: float(r["lower_ratio"]))

    def fly_row(self, top, dia):
        return next(r for r in self.fly if float(r["top_m"]) == top and float(r["diameter"]) == dia)


# ------------------------------------------------------------------ 描画の部品

def smooth(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return float(x * x * (3 - 2 * x))


def blend(c0, c1, f):
    a = np.array([int(c0[i : i + 2], 16) for i in (1, 3, 5)])
    b = np.array([int(c1[i : i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple(np.round(a + (b - a) * np.clip(f, 0, 1)).astype(int))


class Stage:
    def __init__(self):
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])

    def begin(self, sky=SKY, ground=True, shake=0.0, rng=None):
        ax = self.ax
        ax.cla()
        dx = dy = 0.0
        if shake and rng is not None:
            dx, dy = rng.uniform(-shake, shake, 2)
        ax.set_xlim(XL[0] + dx, XL[1] + dx)
        ax.set_ylim(YL[0] + dy, YL[1] + dy)
        ax.axis("off")
        ax.add_patch(Rectangle((XL[0] - 1, YL[0] - 1), 10, 7, color=sky, zorder=0))
        if ground:
            ax.add_patch(Rectangle((XL[0] - 1, YL[0] - 1), 10, 1 - YL[0], color=GROUND, zorder=1))
        return ax

    def image(self, img, extent, zorder=30):
        """画像を世界座標の範囲 (x0, x1, y0, y1) に置く。"""
        xl, yl = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.imshow(img, extent=extent, aspect="auto", zorder=zorder, interpolation="bilinear")
        self.ax.set_xlim(xl)
        self.ax.set_ylim(yl)

    def telop(self, text, t, on, off, y=0.11, size=58, color=INK):
        if not (on <= t < off):
            return
        pop = 1 + 0.25 * (1 - smooth(on, on + 0.18, t))
        self.ax.text(0.47, y, text, transform=self.ax.transAxes, ha="center", va="center", fontsize=size * pop, color=color,
                     fontweight="bold", path_effects=STROKE, zorder=50)

    def label(self, x, y, text, size=30, color=INK, ha="left", weight="bold"):
        self.ax.text(x, y, text, transform=self.ax.transAxes, ha=ha, va="center", fontsize=size, color=color, fontweight=weight,
                     path_effects=STROKE, zorder=50)

    def bar(self, x, y, w, h, frac, color, marker=None):
        ax = self.ax
        ax.add_patch(Rectangle((x, y), w, h, transform=ax.transAxes, color="#00000055", zorder=48))
        ax.add_patch(Rectangle((x, y), w * np.clip(frac, 0, 1), h, transform=ax.transAxes, color=color, zorder=49))
        if marker is not None:
            mx = x + w * np.clip(marker, 0, 1)
            ax.plot([mx, mx], [y - 0.008, y + h + 0.008], transform=ax.transAxes, color=INK, lw=3, zorder=50)

    def hud(self, wind, lower=None, ref=None, force=None, limit=None, scale=90.0):
        self.label(0.035, 0.93, f"風速 {wind:4.1f} m/s", 40)
        if lower is not None:
            self.label(0.035, 0.855, f"下半身の濡れ  {lower:4.1f} mL/分", 32, RAIN)
            self.bar(0.035, 0.80, 0.30, 0.022, lower / scale, BLUE, None if ref is None else ref / scale)
            if ref is not None:
                self.label(0.035 + 0.30 * min(ref / scale, 1), 0.775, "▲傘なし", 18, INK, ha="center", weight="normal")
        if force is not None:
            over = force > limit
            self.label(0.035, 0.705, f"手にかかる力  {force:4.0f} N", 32, RED if over else GREEN)
            self.bar(0.035, 0.65, 0.30, 0.022, force / 120, RED if over else GREEN, limit / 120)
            self.label(0.035 + 0.30 * limit / 120, 0.625, f"▲片手の目安 {limit:g}N", 18, INK, ha="center", weight="normal")


def person(ax, x=0.0, y=0.0, angle=0.0, mood=0.0, leg_wet=0.0, hand=(-0.15, 1.15), frozen=False, coat=None, zorder=20):
    """棒人間。mood: 0=笑顔 〜 1=しょんぼり。angle は足元まわりの回転 [rad]。"""
    c, s = np.cos(angle), np.sin(angle)

    def tr(px, py):
        px, py = np.asarray(px, float), np.asarray(py, float)
        return x + px * c - py * s, y + px * s + py * c

    body = "#bfe6ff" if frozen else INK
    leg = blend("#f2f2f2", "#2f8dff", leg_wet)
    for lx in (-0.11, 0.11):
        ax.plot(*tr([lx, 0.0], [0.0, 0.85]), color=leg, lw=11, solid_capstyle="round", zorder=zorder)
    ax.plot(*tr([0, 0], [0.85, 1.42]), color=body, lw=13, solid_capstyle="round", zorder=zorder)
    ax.plot(*tr([0, hand[0]], [1.33, hand[1]]), color=body, lw=8, solid_capstyle="round", zorder=zorder + 1)
    hx, hy = tr(0, 1.6)
    ax.add_patch(Circle((float(hx), float(hy)), 0.15, color=body, zorder=zorder))
    for ex in (-0.095, -0.025):
        ax.plot(*tr([ex], [1.63]), "o", color="#20272e", ms=5, zorder=zorder + 2)
    mx = np.linspace(-0.11, -0.01, 9)
    k = 0.035 * (1 - 2 * mood)
    my = 1.545 - k * (1 - ((mx + 0.06) / 0.05) ** 2)
    ax.plot(*tr(mx, my), color="#20272e", lw=3, zorder=zorder + 2)
    if coat is not None:
        for pts in coat:
            ax.plot(*tr(pts[:, 0], pts[:, 1]), color=GREEN, lw=7, solid_capstyle="round", zorder=zorder + 3)


def umbrella_lines(shape, tilt_deg=0.0, hand=(-0.15, 1.15), shaft=0.85):
    """傘の2次元断面。戻り値: (傘布の折れ線, カーテンの折れ線リスト, 柄の線分)。"""
    R, H = shape["R"], shape["H"]
    rho = (R**2 + H**2) / (2 * H)
    a = np.linspace(-np.arccos(1 - H / rho), np.arccos(1 - H / rho), 25)
    px = rho * np.sin(a) * np.where(a < 0, 1 + shape.get("stretch", 0.0), 1.0)
    pz = shaft - rho * (1 - np.cos(a))
    skirts = []
    L = shape.get("skirt_length", 0.0)
    if L > 0:
        skirts.append(np.array([[px[0], pz[0]], [px[0], pz[0] - L]]))
        if not shape.get("skirt_windward_only", True):
            skirts.append(np.array([[px[-1], pz[-1]], [px[-1], pz[-1] - L]]))
    th = np.radians(tilt_deg)

    def rot(p):
        p = np.asarray(p, float)
        return np.stack([p[:, 0] * np.cos(th) - p[:, 1] * np.sin(th) + hand[0], p[:, 0] * np.sin(th) + p[:, 1] * np.cos(th) + hand[1]], axis=1)

    return rot(np.stack([px, pz], axis=1)), [rot(s) for s in skirts], rot(np.array([[0, 0], [0, shaft]]))


def draw_umbrella(ax, lines, offset=(0.0, 0.0), angle=0.0, color=GOLD):
    canopy, skirts, shaft = lines
    c, s = np.cos(angle), np.sin(angle)

    def tr(p):
        return offset[0] + p[:, 0] * c - p[:, 1] * s, offset[1] + p[:, 0] * s + p[:, 1] * c

    ax.plot(*tr(shaft), color="#c9c9c9", lw=4, zorder=18)
    ax.plot(*tr(canopy), color=color, lw=8, solid_capstyle="round", zorder=19)
    for sk in skirts:
        ax.plot(*tr(sk), color="#d8f1ff", lw=4, alpha=0.75, zorder=19)


def segments_of(lines, offset=(0.0, 0.0)):
    canopy, skirts, _ = lines
    segs = [np.stack([canopy[:-1], canopy[1:]], axis=1)] + [np.stack([s[:-1], s[1:]], axis=1) for s in skirts]
    return np.concatenate(segs) + np.asarray(offset)


class Rain:
    """見た目用の雨粒。直進(風速, -終端速度)か、気流場の中の抗力つき運動で動かす。"""

    VT = np.array([4.8, 6.2, 7.2, 7.9])

    def __init__(self, n, rng):
        self.rng = rng
        self.pos = np.stack([rng.uniform(XL[0] - 3, XL[1], n), rng.uniform(0, YL[1] + 0.5, n)], axis=1)
        self.vt = rng.choice(self.VT, n, p=[0.35, 0.3, 0.2, 0.15])
        self.vel = np.stack([np.zeros(n), -self.vt], axis=1)
        self.splash = []

    def _respawn(self, idx, wind):
        k = idx.sum()
        if k == 0:
            return
        top = YL[1] + 0.3
        reach = top * max(wind, 0) / self.VT.min()
        self.pos[idx] = np.stack([self.rng.uniform(XL[0] - reach - 0.5, XL[1] + 0.5, k), top + self.rng.uniform(0, 0.4, k)], axis=1)
        self.vel[idx] = np.stack([np.full(k, wind), -self.vt[idx]], axis=1)

    def step(self, dt, wind, segs=None, body_x=None, air_fn=None, sub=1):
        h = dt / sub
        for _ in range(sub):
            if air_fn is None:
                self.vel = np.stack([np.full(len(self.vt), float(wind)), -self.vt], axis=1)
            else:
                ux, uz = air_fn(self.pos[:, 0], self.pos[:, 1])
                rel = np.hypot(ux - self.vel[:, 0], uz - self.vel[:, 1])
                k = G / self.vt**2
                damp = 1 / (1 + k * rel * h)
                self.vel = np.stack([(self.vel[:, 0] + k * rel * ux * h) * damp, (self.vel[:, 1] + (k * rel * uz - G) * h) * damp], axis=1)
            new = self.pos + self.vel * h
            dead = new[:, 1] <= 0
            if segs is not None and len(segs):
                dead |= _hits(self.pos, new, segs)
            if body_x is not None:
                inside = (np.abs(new[:, 0] - body_x) < 0.12) & (new[:, 1] < 1.72) & ~dead
                for p in new[inside][:6]:
                    self.splash.append([p[0], p[1], 0.25])
                dead |= inside
            dead |= new[:, 0] > XL[1] + 1.0
            self.pos = new
            self._respawn(dead, wind)

    def draw(self, ax, dt):
        tail = self.pos - self.vel * 0.016
        ax.add_collection(LineCollection(np.stack([tail, self.pos], axis=1), colors=RAIN, linewidths=2.2, alpha=0.85, zorder=10))
        if self.splash:
            sp = np.array(self.splash)
            ax.scatter(sp[:, 0], sp[:, 1], s=60 * sp[:, 2] / 0.25, color="#ffffff", alpha=0.7, zorder=25, linewidths=0)
            self.splash = [[x, y, life - dt] for x, y, life in self.splash if life - dt > 0][-80:]


def _hits(p0, p1, segs):
    """線分 p0→p1 (N本) が障害物の線分 (M本) と交わるか。"""
    a, b = segs[:, 0], segs[:, 1]
    r = (p1 - p0)[:, None, :]
    s = (b - a)[None, :, :]
    qp = a[None] - p0[:, None, :]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    den = cross(r, s)
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    t = cross(qp, s) / den
    u = cross(qp, r) / den
    return (ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).any(1)


# ------------------------------------------------------------------ 場面

# 場面ごとの長さ [秒] と、セリフ(テロップ+ナレーション)の開始時刻
ALL_SCENES = [
    ("opening", 20.8, [0.1, 2.7, 6.8, 11.0, 13.4, 18.3]),
    ("title", 7.6, [0.6, 3.7]),
    ("standard", 12.0, [0.3, 3.4, 6.2, 10.4]),
    ("method", 33.8, [0.4, 3.9, 11.8, 18.2, 24.8]),
    ("tilt", 8.2, [0.4, 4.3, 6.6]),
    ("capsule", 13.3, [0.3, 3.2, 6.7, 10.7]),
    ("skirt", 9.9, [0.3, 3.7, 7.2]),
    ("jet", 13.7, [0.2, 2.4, 5.9, 10.0]),
    ("flying", 25.4, [0.2, 2.8, 6.3, 9.7, 13.7, 16.5, 19.8, 23.2]),
    ("raincoat", 17.0, [0.1, 3.4, 7.4, 10.0, 12.1, 14.6]),
    ("ranking", 16.0, [0.4, 4.0]),
]
# 台本(script.md)に載せる場面の題と映像の説明
NOTES = {
    "opening": ("冒頭ダイジェスト", "「今回のダイジェスト」の札のあと、本編の見どころを 2 秒ずつ早見せする(濡れる標準傘 → 電柱にぶつかる → カプセル傘ごと吹き飛ぶ → 空気噴射 → 雲の上へ → レインコート展開 → 結果のグラフ)。右上に「ダイジェスト」の表示。最後に「本編スタート」の札。"),
    "title": ("タイトル", "雨の中、標準傘をさした棒人間。無風。"),
    "standard": ("ふつうの傘", "傘をまっすぐ持ったまま風速が 0→10 m/s に上がる。雨が斜めになり、脚が青く(濡れて)いく。左上に風速と下半身の濡れのメーター。表情がしょんぼりしていく。"),
    "method": ("学会発表(計算方法の解説)", "講演会場。スライドが映り、ずんだもんが指し示しながら発表する。①題目 ②雨粒の運動方程式と雨の角度(風速で角度が変わる図)③濡れ方の計算を3D CGで(人体と傘のメッシュに雨が当たり、濡れる面が青くなる。カメラが回り込む)④気流の計算(格子ボルツマン法の式、流速のカラーマップの上を雨粒が流れる)と近似の前提。"),
    "tilt": ("傾けてみる", "風速 10 m/s。傘を風上へ 60° まで傾ける。濡れのメーターが下がる。前が見えないまま左から電柱が近づき、ぶつかって「ゴッ」。"),
    "capsule": ("全身カプセル傘", "全周にカーテンを垂らした傘。風速が上がっても濡れはほぼゼロ。一方「手にかかる力」のメーターが片手の目安を超えて赤くなり、人ごと右へ吹き飛ばされて画面外へ。"),
    "skirt": ("風上スカート傘", "風上側だけカーテンを垂らした傘。濡れは減るが、力のメーターは赤。腕がぷるぷる震える。"),
    "jet": ("空気噴射傘", "風速 5 m/s。傘の縁から風上へ噴流。前半は細い噴流(雨粒は素通り)、後半は太い噴流(雨粒が押し返される)。背中の電池が大きくなり、人が重みで沈む。雨粒の動きは噴流モデルの計算そのもの。"),
    "flying": ("飛ぶ傘", "前半: 傘の上で小さなローターが回り、吹き下ろしで雨が叩きつけられ、少し跳ねるだけ。後半: 直径 5 m のローターと巨大な電池で上昇(早送り)。雨 → 雲の中 → 雲の上の青空と太陽。高度・気温・空気の濃さを表示。氷点下で人が青く凍る。"),
    "raincoat": ("下半身レインコート", "風速 10 m/s。腰から緑の布がスロー再生で落ちて脚を覆い、脚の青が消える(布の動きは展開シミュレーションの結果)。続いて後ろ側の布が風でめくれ上がり、足首で留めた状態に切り替わる。"),
    "ranking": ("まとめ", "風速 10 m/s での下半身の受水量を横棒グラフで順に表示。各方式の一言メモ(手にかかる力など)。最後に注意書きとクレジット。"),
}
# 各対策の冒頭に入れる導入(コメント反映): 場面名 -> (テロップ, ナレーション)
INTRO_LEN = 2.6
INTRO = {
    "tilt": ("対策① 傘を風上に傾ける", "対策を思いついたのだ！"),
    "capsule": ("対策② 全身をカーテンで囲む", "次の対策を思いついたのだ！"),
    "skirt": ("対策③ 風上だけカーテンを付ける", "それなら、こうするのだ！"),
    "jet": ("対策④ 空気で雨を吹き飛ばす", "いいことを思いついたのだ！"),
    "flying": ("対策⑤ 雲の上まで飛ぶ", "もっとすごい対策を思いついたのだ！"),
    "raincoat": ("対策⑥ 脚だけ覆う", "ひらめいたのだ！"),
}
INTRO_ACT = ("idea", "star")
# セリフごとの解説役の (ポーズ, 表情)。名前は common/video/narrator_zundamon.json にある
ACT = {
    "opening": [("cheer", "joy"), ("shrug", "trouble"), ("point", "smile"), ("cheer", "star"), ("point", "joy"), ("hips", "smile")],
    "title": [("hips", "smile"), ("cheer", "joy")],
    "standard": [("point", "smile"), ("idle", "surprise"), ("surprise", "surprise"), ("think", "jito")],
    "method": [("hips", "smile"), ("point", "smile"), ("point", "joy"), ("point", "smile"), ("shrug", "trouble")],
    "tilt": [("point", "smile"), ("shrug", "trouble"), ("surprise", "panic")],
    "capsule": [("cheer", "joy"), ("point", "trouble"), ("shrug", "trouble"), ("think", "jito")],
    "skirt": [("point", "smile"), ("shrug", "trouble"), ("think", "jito")],
    "jet": [("cheer", "star"), ("shrug", "jito"), ("point", "trouble"), ("surprise", "panic")],
    "flying": [("cheer", "star"), ("point", "surprise"), ("surprise", "panic"), ("point", "smile"), ("shrug", "trouble"), ("cheer", "joy"), ("hips", "star"), ("cold", "pale")],
    "raincoat": [("idea", "smile"), ("point", "joy"), ("hips", "smile"), ("shrug", "trouble"), ("idea", "smile"), ("cheer", "joy")],
    "ranking": [("point", "smile"), ("cheer", "joy")],
}
# 3D が使えないときの立ち絵(common/zundamon_png の zunmonNNN.png の番号)
ZUNDA = {
    "opening": [7, 9, 20, 37, 29, 2], "title": [30, 29], "standard": [2, 9, 9, 19], "method": [19, 20, 20, 20, 19], "tilt": [20, 20, 9], "capsule": [5, 5, 12, 16], "skirt": [33, 9, 16],
    "jet": [29, 20, 24, 23], "flying": [37, 37, 9, 20, 12, 18, 2, 21], "raincoat": [29, 4, 35, 9, 30, 4], "ranking": [19, 7],
}
# 場面の右上に出す「どの計算の結果か」の表示
TAG = {
    "standard": "計算: 雨粒の直進モデル(3次元)",
    "tilt": "計算: 雨粒の直進モデル(3次元)",
    "capsule": "計算: 雨粒の直進モデル + 風荷重(抗力係数)",
    "skirt": "計算: 雨粒の直進モデル + 風荷重(抗力係数)",
    "jet": "計算: 平面噴流モデル + 雨粒の運動方程式",
    "flying": "計算: ローターの運動量理論 + 標準大気",
    "raincoat": "計算: 布の質点モデル(2次元)",
}
CUES = {name: cues for name, _, cues in ALL_SCENES}
LOCAL_LENGTH = {name: T for name, T, _ in ALL_SCENES}

# 動画の版。full = 本編(冒頭ダイジェスト・学会発表・各対策の導入つき)、digest = レビュー前の構成の短い版
EDITIONS = {
    "full": {"skip": [], "intro": True, "drop": {}, "length": {}, "chorus": True, "out": "umbrella.mp4", "script": "script.md", "label": "フル版"},
    "digest": {"skip": ["opening", "method"], "intro": False, "drop": {"title": [1], "flying": [6]}, "length": {"ranking": 11.0}, "chorus": False,
               "out": "umbrella_digest.mp4", "script": "script_digest.md", "label": "ダイジェスト版"},
}
ED, SCENES, OFFSET, LENGTH = {}, [], {}, {}


def gaps(name):
    """この版で省くセリフの区間 [(開始, 終了)](場面ローカルの時刻)。"""
    cues = CUES[name]
    return [(cues[i], cues[i + 1] if i + 1 < len(cues) else LOCAL_LENGTH[name]) for i in ED["drop"].get(name, [])]


def to_full(name, t):
    """省いた区間を飛ばして、版の中の時刻 → 場面本来の時刻。"""
    for g0, g1 in gaps(name):
        if t >= g0:
            t += g1 - g0
    return t


def to_edit(name, t):
    """場面本来の時刻 → 版の中の時刻。"""
    return t - sum(g1 - g0 for g0, g1 in gaps(name) if g1 <= t)


def configure(edition):
    """版を選び、場面の一覧・導入の長さ・場面の長さを決める。"""
    ED.clear()
    ED.update(EDITIONS[edition], key=edition)
    SCENES[:] = [sc for sc in ALL_SCENES if sc[0] not in ED["skip"]]
    OFFSET.clear()
    LENGTH.clear()
    for name, T, _ in SCENES:
        OFFSET[name] = INTRO_LEN if (ED["intro"] and name in INTRO) else 0.0
        body = ED["length"].get(name, T) - sum(g1 - g0 for g0, g1 in gaps(name))
        LENGTH[name] = body + OFFSET[name]


def lines_of(name):
    """場面のセリフ一覧 [(場面内の時刻, キー, (ポーズ, 表情), 立ち絵番号)]。導入があれば先頭に入る。"""
    out = []
    if OFFSET[name] > 0:
        out.append((0.2, (name, "intro"), INTRO_ACT, 29))
    for i, cue in enumerate(CUES[name]):
        if i not in ED["drop"].get(name, []):
            out.append((to_edit(name, cue) + OFFSET[name], (name, i), ACT[name][i], ZUNDA[name][i]))
    return out


class Show:
    def __init__(self):
        self.d = Data()
        self.fps = self.d.video["fps"]
        self.dt = 1 / self.fps
        self.st = Stage()
        self.rng = np.random.default_rng(1)
        self.rain = Rain(650, self.rng)
        self.none10 = self.d.lower("none", 10)
        self.voice = {}     # (場面, 番号) -> ナレーション文
        self.telops = {}    # (場面, 番号) -> テロップ文
        self.talk = {}      # (場面, 番号) -> ナレーションの長さ [秒]
        self.mute = False   # True の間は say() を無視する(冒頭ダイジェストで他の場面を借りるとき)
        self.pending = []
        self.name = None

    def say(self, i, telop, voice, size=58, color=INK, y=0.11):
        """セリフ i を登録する。テロップは次のセリフが始まるまで表示する(時刻は場面ローカル)。"""
        if self.mute or i in ED["drop"].get(self.name, []):
            return
        cues = CUES[self.name]
        self.voice[(self.name, i)] = voice
        self.telops[(self.name, i)] = telop
        self.pending.append((telop, cues[i], cues[i + 1] if i + 1 < len(cues) else LOCAL_LENGTH[self.name], y, size, color))

    def frame(self, name, t, frame_index=None):
        """場面 name の時刻 t(導入を含む)を描く。導入の間は本編の最初の状態で止めておく。"""
        self.name = name
        self.pending = []
        off = OFFSET[name]
        local = to_full(name, max(t - off, 0.0)) if t >= off else t - off
        getattr(self, name)(max(local, 0.0), LOCAL_LENGTH[name])
        if off > 0:
            telop, voice = INTRO[name]
            self.voice[(name, "intro")] = voice
            self.telops[(name, "intro")] = telop
            if local < 0:
                self.st.ax.add_patch(Rectangle((0, 0.52), 1, 0.2, transform=self.st.ax.transAxes, color="#101418", alpha=0.6 * smooth(0, 0.2, t) * (1 - smooth(off - 0.25, off, t)), zorder=45))
                self.st.telop(telop, t, 0.1, off - 0.1, y=0.62, size=76, color=GOLD)
        if name in TAG and local >= 0:
            self.st.label(0.965, 0.865, TAG[name], 21, "#c7d0d8", ha="right", weight="normal")
        self.character(name, t, frame_index)
        for telop, on, off_t, y, size, color in self.pending:
            self.st.telop(telop, local, on, off_t, y=y, size=size, color=color)

    def character(self, name, t, frame_index=None):
        """画面右下に解説役を出す。3D の連番があればそれを、無ければ立ち絵を使う。"""
        ch = self.d.video.get("character") or {}
        ax = self.st.ax
        if ch.get("mode") == "3d" and frame_index is not None:
            step = ch["frame_step"]
            path = OUT / f"narrator_{ED['key']}" / f"{frame_index // step * step:05d}.png"
            if path.exists():
                img = plt.imread(path)
                scale = ch.get("scene_scale_3d", {}).get(name, ch["scale_3d"])
                box = OffsetImage(img, zoom=72 / 100 * scale, resample=True)
                ax.add_artist(AnnotationBbox(box, (ch.get("scene_x_3d", {}).get(name, ch["x_3d"]), -0.01), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=40))
                return
        if not ch.get("dir"):
            return
        lines = lines_of(name)
        times = [x[0] for x in lines]
        i = max(0, int(np.searchsorted(times, t, side="right")) - 1)
        _, key, _, number = lines[i]
        path = (HERE / ch["dir"] / ch["pattern"].format(number)).resolve()
        if not path.exists():
            return
        height = ch.get("scene_height", {}).get(name, ch["height"])
        img = load_sprite(str(path), int(height * 1080) * 2)
        local = t - times[i]
        talking = 0 <= local < self.talk.get(key, 0.0)
        bob, pop = 0.0, 1.0   # 上下に弾ませない(視聴の邪魔になるため)
        box = OffsetImage(img, zoom=0.5 * 72 / 100 * pop, resample=True)
        ax.add_artist(AnnotationBbox(box, (0.995, -0.015 + bob), xycoords="axes fraction", box_alignment=(1, 0), frameon=False, pad=0, zorder=40))

    # 冒頭ダイジェスト: 本編の見どころを短くつなぐ
    DIGEST_CLIPS = [("standard", 7.0, 2.1), ("tilt", 5.6, 2.1), ("capsule", 6.4, 2.1), ("jet", 6.5, 2.1), ("flying", 15.4, 2.4), ("raincoat", 4.0, 2.2), ("ranking", 2.0, 2.6)]

    def opening(self, t, T):
        st = self.st
        c = CUES["opening"]
        self.say(0, "今回のダイジェスト", "まずは、今回のダイジェストなのだ！", size=92, color=GOLD, y=0.6)
        self.say(1, "風が吹くと 傘をさしていても脚が濡れる", "風が吹くと、傘をさしていても脚が濡れるのだ。", size=50)
        self.say(2, "全身を囲んだり 空気で吹き飛ばしたり", "全身を囲んだり、空気で吹き飛ばしたり、", size=50)
        self.say(3, "空を飛んだりして", "空を飛んだりして、", size=50)
        self.say(4, "いちばん濡れない方法を探した", "いちばん濡れない方法を探したのだ。", size=50)
        self.say(5, "本編スタート", "それでは、本編なのだ！", size=92, color=GOLD, y=0.6)
        clip_t = t - c[1]
        acc = 0.0
        for scene, start, dur in self.DIGEST_CLIPS:
            if acc <= clip_t < acc + dur:
                self.mute = True
                getattr(self, scene)(start + clip_t - acc, LOCAL_LENGTH[scene])
                self.mute = False
                ax = st.ax
                flash = 1 - smooth(0, 0.18, clip_t - acc)   # 切り替えの一瞬だけ白く光る
                if flash > 0:
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#ffffff", alpha=0.7 * flash, zorder=60))
                ax.add_patch(Rectangle((0.80, 0.905), 0.18, 0.07, transform=ax.transAxes, color=RED, zorder=47))
                st.label(0.89, 0.94, "ダイジェスト", 30, INK, ha="center")
                return
            acc += dur
        ax = st.begin(sky="#263039")
        self.rain.step(self.dt, 3, None, None)
        self.rain.draw(ax, self.dt)

    # 0: タイトル
    def title(self, t, T):
        st, ax = self.st, self.st.begin()
        self.say(0, "その傘、ほんとうに最適？", "その傘、ほんとうに最適なのだ？", size=92, color=GOLD, y=0.62)
        self.say(1, "ずんだもんが 物理シミュレーションで検証してみるのだ！", "ずんだもんが、シミュレーションで検証してみるのだ！", size=48, y=0.62)
        lines = umbrella_lines(self.d.shapes["standard"])
        self.rain.step(self.dt, 0, segments_of(lines), 0.0)
        self.rain.draw(ax, self.dt)
        draw_umbrella(ax, lines)
        person(ax)
        st.telop("風の日に 下半身が濡れない傘を探す", t, 1.4, T, y=0.47, size=40)

    # 1: 標準傘
    def standard(self, t, T):
        d, st, ax = self.d, self.st, self.st.begin()
        c = CUES["standard"]
        wind = 10 * smooth(2.5, 9.0, t)
        low, ref = d.lower("standard", wind, tilt=0), d.lower("none", wind)
        same = abs(d.lower("standard", 6, tilt=0) - d.lower("none", 6)) < 0.05
        self.say(0, "ふつうの傘。無風なら完璧", "ふつうの傘。無風なら完璧なのだ。")
        self.say(1, "風が出てきた……", "おや、風が出てきたのだ。")
        if same:
            self.say(2, "風速6m/sで 傘なしと同じだけ濡れる", "風速6メートルで、傘なしと同じだけ濡れるのだ！", color=RED)
        else:
            self.say(2, "風が強いと 脚はほとんど守れない", "風が強いと、脚はほとんど守れないのだ。", color=RED)
        self.say(3, "傘とは。", "傘とは。", size=84)
        lines = umbrella_lines(d.shapes["standard"])
        self.rain.step(self.dt, wind, segments_of(lines), 0.0)
        self.rain.draw(ax, self.dt)
        draw_umbrella(ax, lines)
        person(ax, mood=low / 60, leg_wet=low / self.none10)
        st.hud(wind, low, ref)

    # 学会発表: どんな計算をしたか
    def method(self, t, T):
        d, st = self.d, self.st
        ax = st.begin(sky="#161a1f", ground=False)
        c = CUES["method"]
        ratios = []
        for wind in sorted({r["wind"] for r in d.flow_rows}):
            rr = [r for r in d.flow_rows if r["wind"] == wind]
            ratios.append(sum(float(r["with_flow"]) for r in rr) / sum(float(r["straight"]) for r in rr))
        self.say(0, "", "ここで、どうやって調べたかを発表するのだ。")
        self.say(1, "", "雨粒は、重力と空気抵抗がつりあう速さで落ちるのだ。風があると、そのぶん斜めに飛んでくるのだ。")
        self.say(2, "", "体の表面を細かく分けて、雨が傘に遮られるかを、一枚ずつ調べたのだ。")
        self.say(3, "", "傘のまわりの空気の流れは、格子ボルツマン法という数値流体解析で計算したのだ。")
        self.say(4, "", "ただし、二次元の近似なのだ。雨粒がまっすぐ飛ぶ計算は、気流を入れた計算より、濡れを多めに見積もるのだ。")
        page = max(0, int(np.searchsorted(c, t, side="right")) - 1)
        slide = min(page, 3)
        X0, X1, Y0, Y1 = -4.0, 1.85, 0.2, 3.72
        paper, ink, green = "#f6f4ec", "#1c2530", "#2d5a3d"
        ax.add_patch(Rectangle((X0 - 0.04, Y0 - 0.04), X1 - X0 + 0.08, Y1 - Y0 + 0.08, color="#000000", zorder=2))
        ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, color=paper, zorder=3))
        ax.add_patch(Rectangle((X0, Y1 - 0.3), X1 - X0, 0.3, color=green, zorder=4))
        ax.text(X0 + 0.12, Y1 - 0.15, "第1回 かさ学会　一般講演 Z-01", fontsize=20, color="#ffffff", va="center", zorder=5)
        ax.text(X1 - 0.12, Y0 + 0.12, f"{slide + 1} / 4", fontsize=18, color="#6b7682", ha="right", va="center", zorder=5)

        def text(x, y, s_, size=30, color=ink, ha="left", weight="bold"):
            ax.text(x, y, s_, fontsize=size, color=color, ha=ha, va="center", fontweight=weight, zorder=6)

        if slide == 0:
            text(-1.07, 2.75, "風雨下における下半身の濡れに関する", 40, ha="center")
            text(-1.07, 2.25, "数値的検討", 54, green, ha="center")
            text(-1.07, 1.45, "○ ずんだもん", 34, ha="center")
            text(-1.07, 0.85, "キーワード：傘、雨粒、数値流体解析、ズボン", 24, "#6b7682", ha="center", weight="normal")
        elif slide == 1:
            vt = float(rain.terminal_velocity(2.0))
            text(X0 + 0.2, 3.12, "1. 雨粒の運動", 36, green)
            text(X0 + 0.25, 2.5, r"$m\,\frac{d\mathbf{v}}{dt} = m\mathbf{g} - \frac{1}{2}\rho\,C_d A\,|\mathbf{v}-\mathbf{u}|\,(\mathbf{v}-\mathbf{u})$", 34)
            text(X0 + 0.25, 2.02, "重力", 22, "#6b7682", weight="normal")
            text(X0 + 1.9, 2.02, "空気抵抗(v: 雨粒の速度、u: 風速)", 22, "#6b7682", weight="normal")
            text(X0 + 0.25, 1.5, f"つりあう速さ(終端速度)  $v_t$ ≈ {vt:.1f} m/s  (直径 2 mm)", 26)
            text(X0 + 0.25, 1.05, r"雨の角度  $\tan\theta = U\,/\,v_t$", 28)
            text(X0 + 0.25, 0.55, "近似：風は一様、雨粒は直進する", 24, RED)
            U = 10 * smooth(c[1] + 1.0, c[2] - 1.0, t)
            th = np.arctan2(U, vt)
            ox, oy = 0.7, 1.9
            for k in range(-3, 4):  # 傾いていく雨の線
                bx = ox + 0.22 * k
                ax.plot([bx - 0.75 * np.sin(th), bx + 0.75 * np.sin(th)], [oy + 0.75 * np.cos(th), oy - 0.75 * np.cos(th)], color=BLUE, lw=3, zorder=6)
            ax.annotate("", xy=(ox + 0.6 * U / 10, oy + 1.0), xytext=(ox - 0.6, oy + 1.0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=4), zorder=7)
            text(ox, oy + 1.22, f"風 U = {U:.1f} m/s", 22, RED, ha="center")
            text(ox, oy - 1.05, f"θ = {np.degrees(th):.0f}°", 30, BLUE, ha="center")
        elif slide == 2:
            text(X0 + 0.2, 3.12, "2. 濡れ方の計算(3次元)", 36, green)
            n3d = len(glob.glob(str(OUT / "wet3d" / "*.png")))
            ax.add_patch(Rectangle((X0 + 0.15, 0.42), 3.3, 2.45, color="#2b3743", zorder=5))
            if n3d:
                st.image(plt.imread(OUT / "wet3d" / f"{int((t - c[2]) * self.fps) % n3d:04d}.png"), (X0 + 0.15, X0 + 3.45, 0.56, 2.72), zorder=6)
            bx = X0 + 3.58
            text(bx, 2.7, f"体の表面を {d.wet3d_tris:,} 枚の", 20)
            text(bx, 2.42, "三角形に分ける", 20)
            text(bx, 1.98, "雨の来る方向へ線を伸ばし", 20)
            text(bx, 1.7, "傘に遮られなければ「濡れる」", 20)
            text(bx, 1.25, "■ 青 = 雨が当たる面", 21, BLUE)
            text(bx, 0.8, f"条件：風速 {d.video['wet3d']['wind']:g} m/s・標準傘", 20, "#6b7682", weight="normal")
        else:
            fl = d.flow
            text(X0 + 0.2, 3.12, "3. 気流の計算(格子ボルツマン法)", 36, green)
            ix0, ix1, iy0, iy1 = X0 + 0.15, X0 + 3.0, 1.2, 2.72
            st.image(self.flow_image(), (ix0, ix1, iy0, iy1), zorder=6)
            for k, (px, pz) in enumerate(self.flow_paths()):  # カラーマップの上を流れる雨粒
                i = int((t - c[3]) * 0.3 / 0.005) % len(px)
                sel = (px[i] > -3) & (px[i] < 3) & (pz[i] > 0.02) & (pz[i] < 3.2)
                ax.scatter(ix0 + (px[i][sel] + 3) / 6 * (ix1 - ix0), iy0 + pz[i][sel] / 3.2 * (iy1 - iy0), s=12 if k else 6, color="#ffffff" if k else "#ffd0d0", zorder=7, linewidths=0)
            text(ix0, 0.98, "色：風の速さ(黄 = 速い、紺 = 遅い)", 17, "#6b7682", weight="normal")
            text(ix0, 0.72, "白い点：雨粒(大きい粒と小さい粒)", 17, "#6b7682", weight="normal")
            bx = X0 + 3.12
            text(bx, 2.58, r"$f_i(\mathbf{x}+\mathbf{c}_i,\,t+1) = f_i - \frac{1}{\tau}\,(f_i - f_i^{eq})$", 21)
            text(bx, 2.26, "空気を「粒の集団」として格子の上で動かす", 16, "#6b7682", weight="normal")
            if page >= 4:
                text(bx, 1.86, "近似の前提", 23, RED)
                text(bx, 1.56, "・2次元(人と傘が無限に長い壁)", 18)
                text(bx, 1.28, f"・レイノルズ数 約{fl['reynolds']:.0f}(実際は約 3×10⁵)", 18)
                text(bx, 1.0, f"・気流を入れると濡れは {min(ratios) * 100:.0f}〜{max(ratios) * 100:.0f}% に", 18)
                text(bx, 0.72, "　→ 直進モデルは多めの見積もり", 18, RED)

    def flow_image(self):
        """流速のカラーマップ(固体は黒)。x = -3〜3 m、高さ 0〜3.2 m。"""
        if not hasattr(self, "_flow_img"):
            fl = self.d.flow
            speed = np.hypot(fl["u"], fl["w"])
            i0, i1 = int((fl["x_origin"] - 3) / fl["dx"]), int((fl["x_origin"] + 3) / fl["dx"])
            j1 = int(3.2 / fl["dx"])
            img = plt.cm.viridis(np.clip(speed[i0:i1, :j1] / 1.5, 0, 1))
            img[fl["solid"][i0:i1, :j1]] = (0.05, 0.05, 0.05, 1.0)
            self._flow_img = np.transpose(img, (1, 0, 2))[::-1]
        return self._flow_img

    def flow_paths(self):
        """気流の中を流れる雨粒の軌道(小さい粒と大きい粒)。"""
        if not hasattr(self, "_flow_paths"):
            wind = 5.0
            fn = flow.field_air_fn(self.d.flow, wind)
            self._flow_paths = []
            for dia in (0.7, 3.0):
                vt = float(rain.terminal_velocity(dia))
                rng = np.random.default_rng(int(dia * 10))
                x0 = -2.95 - rng.uniform(0, 2.2, 260)   # 風上の少し外から順に入ってくる
                zz = rng.uniform(0.2, 3.4, 260) + (x0 + 2.95) * -vt / wind
                res = drops.trace(x0, zz, np.full_like(x0, wind), np.full_like(x0, -vt), vt, fn, record_every=10, x_end=3.0, t_max=2.5)
                self._flow_paths.append((np.array([q[0] for q in res.paths]), np.array([q[1] for q in res.paths])))
        return self._flow_paths

    # 2: 傾ける
    def tilt(self, t, T):
        d, st = self.d, self.st
        c = CUES["tilt"]
        hit_t = c[2] - 0.1
        bonk = t > hit_t
        ax = st.begin(shake=0.05 if hit_t < t < hit_t + 0.5 else 0, rng=self.rng)
        cut = 100 * (1 - d.lower("standard", 10) / d.lower("none", 10))
        self.say(0, f"風上に60°傾ければ {cut:.0f}% 減る", f"風上に傾ければ、{cut:.0f}パーセント減るのだ。")
        self.say(1, "ただし 前が見えない", "ただし、前が見えないのだ。")
        self.say(2, "（電柱は計算に入っていません）", "いたっ。", size=40)
        tilt = 60 * smooth(0.4, 2.4, t)
        low = d.lower_by_tilt("standard", 10, tilt)
        lines = umbrella_lines(d.shapes["standard"], tilt)
        self.rain.step(self.dt, 10, segments_of(lines), 0.0)
        self.rain.draw(ax, self.dt)
        speed = (4.4 - 1.02) / (hit_t - c[1])
        pole_x = min(-4.4 + speed * max(t - c[1], 0), -1.02)
        ax.add_patch(Rectangle((pole_x - 0.07, 0), 0.14, 3.2, color="#8c979f", zorder=15))
        ax.add_patch(Rectangle((pole_x - 0.07, 3.1), 0.6, 0.12, color="#8c979f", zorder=15))
        draw_umbrella(ax, lines)
        person(ax, mood=1.0 if bonk else low / 60, leg_wet=low / self.none10)
        st.hud(10, low, d.lower("none", 10))
        if bonk:
            ax.text(pole_x + 0.2, 2.2, "ゴッ", fontsize=110, color=GOLD, fontweight="bold", rotation=-12, path_effects=STROKE, zorder=60)

    # 3: 全身カプセル
    def capsule(self, t, T):
        d, st, ax = self.d, self.st, self.st.begin()
        c = CUES["capsule"]
        f10 = d.force("fullbody", 10)
        lim = 10 * np.sqrt(d.limit / f10)
        self.say(0, "全身をカーテンで囲む。ほぼ濡れない！", "全身を囲めば、ほぼ濡れないのだ！", color=GREEN)
        self.say(1, f"……が、風を受ける力は {f10:.0f}N", f"でも、風を受ける力は{f10:.0f}ニュートン。")
        self.say(2, f"約{f10 / 9.81:.0f}kgの荷物を片手で持つのと同じ", f"{f10 / 9.81:.0f}キロの荷物を、片手で持つのと同じなのだ。", size=50)
        self.say(3, f"持てるのは風速{lim:.0f}m/sまで。必要な日に使えない", "必要な日に、使えないのだ。", size=50, color=RED)
        wind = 10 * smooth(0.5, 5.5, t)
        low, force = d.lower("fullbody", wind), d.force("fullbody", wind)
        fly = max(t - c[2], 0)
        x = 2.2 * fly**2
        ang = -0.9 * min(fly, 1.6)
        lines = umbrella_lines(d.shapes["fullbody"])
        near = fly < 0.5
        self.rain.step(self.dt, wind, segments_of(lines, (x, 0.25 * fly)) if near else None, x if near else None)
        self.rain.draw(ax, self.dt)
        draw_umbrella(ax, lines, offset=(x, 0.35 * fly), angle=ang)
        person(ax, x=x, y=0.35 * fly, angle=ang, mood=1.0 if fly > 0 else 0.0, leg_wet=low / self.none10)
        st.hud(wind, low, d.lower("none", wind), force, d.limit)
        if c[2] <= t < c[3]:  # 「11kg の荷物を片手で」のイメージ図(メーターの下に出す)
            kg = f10 / 9.81
            g = smooth(c[2], c[2] + 0.3, t)
            dip = 0.05 * np.sin((t - c[2]) * 14) * np.exp(-(t - c[2]))
            ax.add_patch(Rectangle((-4.0, 0.08), 2.35, 2.05, color="#101418", alpha=0.8 * g, zorder=30))
            person(ax, x=-3.4, y=0.15, mood=1.0, hand=(0.42, 1.28 - dip), zorder=31)
            ax.plot([-2.98, -2.98], [1.43 - dip, 1.2 - dip], color="#c9c9c9", lw=4, zorder=31)
            ax.add_patch(Rectangle((-3.27, 0.6 - dip), 0.58, 0.62, color="#e9dcc0", zorder=32))
            ax.text(-2.98, 0.98 - dip, "米", ha="center", va="center", fontsize=30, color="#7a4a1e", fontweight="bold", zorder=33)
            ax.text(-2.98, 0.75 - dip, f"{kg:.0f}kg", ha="center", va="center", fontsize=24, color="#7a4a1e", fontweight="bold", zorder=33)
            ax.text(-2.2, 1.55, f"{f10:.0f} N\n≒ {kg:.0f} kg", ha="center", va="center", fontsize=28, color=RED, fontweight="bold", path_effects=STROKE, zorder=33)

    # 4: 風上スカート
    def skirt(self, t, T):
        d, st = self.d, self.st
        ax = st.begin()
        c = CUES["skirt"]
        low, force = d.lower("skirt", 10), d.force("skirt", 10)
        ratio = low / d.lower("standard", 10)
        half = next(r for r in d.skirt if float(r["length"]) == 0.5)
        self.say(0, f"風上だけカーテン。濡れは標準傘の{ratio * 100:.0f}%", "風上だけカーテンにすると、濡れは半分。", color=GREEN)
        self.say(1, f"でも {force:.0f}N。腕がもたない", f"でも{force:.0f}ニュートン。腕がもたないのだ。", color=RED)
        self.say(2, f"カーテンを半分にすると {float(half['hold_10']):.0f}N、でも濡れは{float(half['lower_10']):.0f}mL/分に逆戻り", "短くすると、また濡れるのだ。", size=40)
        wob = 0.03 * np.sin(t * 38) * smooth(c[1] - 1.0, c[1] + 0.5, t)
        hand = (-0.15 + wob, 1.15 + 0.6 * wob)
        lines = umbrella_lines(d.shapes["skirt"], 15, hand=hand)
        self.rain.step(self.dt, 10, segments_of(lines), 0.0)
        self.rain.draw(ax, self.dt)
        draw_umbrella(ax, lines)
        person(ax, mood=0.3 + 0.7 * smooth(c[1] - 1.0, c[1] + 1.0, t), leg_wet=low / self.none10, hand=hand)
        st.hud(10, low, d.lower("none", 10), force, d.limit)

    # 5: 空気噴射
    def jet(self, t, T):
        d, st, ax = self.d, self.st, self.st.begin()
        c = CUES["jet"]
        thin = d.jet_row(5, 0.005, 80)
        thick = d.jet_row(5, 0.05, 40)
        dryers = float(thick["power_w"]) / 1200
        self.say(0, "空気で雨を吹き飛ばす傘！", "空気で雨を吹き飛ばすのだ！", color=GOLD)
        self.say(1, f"細く速い噴流 {float(thin['power_w']) / 1000:.1f}kW → 雨粒は気にせず直進", "細い噴流では、雨粒は気にせず直進。", size=48)
        self.say(2, f"太い噴流にすると効く。ただし {float(thick['power_w']) / 1000:.0f}kW（ドライヤー{dryers:.0f}台分）", f"太くすると効くけど、ドライヤー{dryers:.0f}台分の電力なのだ。", size=44)
        self.say(3, f"30分で電池{float(thick['battery_kg']):.0f}kg、反力{float(thick['thrust_n']):.0f}N", f"電池は{float(thick['battery_kg']):.0f}キロ。反動で傘が飛んでいくのだ。", size=50, color=RED)
        phase2 = t > c[2]
        row = thick if phase2 else thin
        width, speed, ang = float(row["slot_width"]), float(row["jet_speed"]), float(row["angle"])
        on = smooth(0.4, 1.0, t)
        lines = umbrella_lines(d.shapes["standard"])
        fn = airjet.jet_air_fn(5.0, speed * on, ang, width)
        self.rain.step(self.dt, 5, segments_of(lines), 0.0, air_fn=fn, sub=10)
        self.rain.draw(ax, self.dt)
        # 噴流の見た目(速度場のモデルと同じ広がり: 半値幅 = 0.1×距離)
        nz = np.array(airjet.NOZZLE)
        e = np.array([-np.sin(np.radians(ang)), -np.cos(np.radians(ang))])
        nrm = np.array([e[1], -e[0]])
        for off in np.linspace(-1, 1, 7):
            sd = np.linspace(0, 1.6, 12)
            jit = 0.02 * np.sin(t * 30 + off * 5 + sd * 9)
            pts = nz + np.outer(sd, e) + np.outer(off * (width / 2 + 0.1 * sd) + jit, nrm)
            ax.plot(pts[:, 0], pts[:, 1], color="#ffffff", lw=3 if phase2 else 1.5, alpha=0.35 * on, zorder=12)
        kg = float(row["battery_kg"])
        size = 0.09 * kg ** (1 / 3) * (0.3 + 0.7 * smooth(c[2], c[2] + 1.0, t) if phase2 else 1.0)
        ax.add_patch(Rectangle((0.12, 1.4 - size * 2), size * 1.6, size * 2, color="#3b8f5a", zorder=21))
        ax.text(0.12 + size * 0.8, 1.4 - size, f"電池\n{kg:.0f}kg", ha="center", va="center", fontsize=20 if phase2 else 13, color=INK, fontweight="bold", zorder=22)
        draw_umbrella(ax, lines)
        person(ax, y=-0.12 * smooth(c[2] + 1.0, c[2] + 2.0, t) if phase2 else 0, mood=0.8,
               leg_wet=float(row["lower_ratio"]) * d.lower("standard", 5, tilt=0) / self.none10)
        st.label(0.035, 0.93, "風速  5.0 m/s", 40)
        st.label(0.035, 0.855, f"噴射 {speed:.0f} m/s・スリット {width * 1000:.0f} mm", 32, GOLD)
        st.label(0.035, 0.79, f"電力 {float(row['power_w']) / 1000:.1f} kW", 32, RED)
        st.label(0.035, 0.725, f"下半身の濡れ  噴射なしの {float(row['lower_ratio']) * 100:.0f}%", 32, RAIN)

    # 6: 飛ぶ傘
    def flying(self, t, T):
        d, st = self.d, self.st
        c = CUES["flying"]
        small = d.fly_row(50, 1.0)
        big = d.fly_row(4000, 5.0)
        storm = d.fly_row(12000, 5.0)
        down = float(small["downwash_ms"])
        top = float(big["top_m"])
        top_temp = flight.isa(top)[1] - 273.15
        self.say(0, "もう飛んで 雲の上へ行こう", "もう飛んで、雲の上へ行くのだ！", color=GOLD)
        self.say(1, f"傘サイズ(直径1m)のローターで浮くには {float(small['hover_kw']):.0f}kW", f"傘サイズのローターだと、{float(small['hover_kw']):.0f}キロワット。", size=48)
        self.say(2, f"吹き下ろし {down:.0f}m/s。台風並みの風を自分に浴びる", "台風並みの風を、自分に浴びるのだ。", size=48, color=RED)
        self.say(3, f"雲の上({top:,.0f}m)まで行けたのは 直径5mの機体だけ", "雲の上まで行けたのは、直径5メートルの機体だけ。", size=46)
        self.say(4, f"電池 {float(big['battery_kg']):.0f}kg。実際の所要時間は約{float(big['time_min']):.0f}分", f"電池だけで{float(big['battery_kg']):.0f}キロなのだ。", size=46)
        self.say(5, "雲の上は晴れ。傘、いらない。", "雲の上は晴れ。傘、いらないのだ。", size=72, color=GOLD)
        self.say(6, "「地球は青かった」 ── ずんだもん", "地球は、青かったのだ。", size=64, color=GOLD)
        self.say(7, f"気温 {top_temp:.0f}℃。空気は地上の{flight.isa(top)[0] / flight.isa(0)[0] * 100:.0f}%", "しかも、寒いのだ。", size=50)
        if t < c[3] - 0.2:
            ax = st.begin(shake=0.02, rng=self.rng)
            lines = umbrella_lines(d.shapes["standard"])
            fn = lambda x, z: (np.zeros_like(x), np.where((np.abs(x + 0.15) < 0.6) & (z < 2.0), -down, 0.0))
            self.rain.step(self.dt, 0, segments_of(lines), 0.0, air_fn=fn, sub=6)
            self.rain.draw(ax, self.dt)
            hop = 0.25 * abs(np.sin(t * 5)) * smooth(0.5, 1.5, t)
            draw_umbrella(ax, lines, offset=(0, hop))
            w = 0.5 * np.cos(t * 40)
            ax.plot([-0.15 - w, -0.15 + w], [2.07 + hop] * 2, color=INK, lw=7, zorder=22)
            for xx in np.linspace(-0.6, 0.3, 7):
                yy = 1.7 - ((t * 6 + xx * 3) % 1.6)
                ax.plot([xx, xx], [yy + hop, yy - 0.25 + hop], color="#ffffff", lw=2, alpha=0.5, zorder=12)
            person(ax, y=hop, mood=0.6)
            return
        alt = top * smooth(c[3] + 0.2, c[5] - 0.3, t)
        rho, temp = flight.isa(alt)
        base = 1500.0  # 雲底の高さ(見た目用の設定)
        in_cloud = base < alt < top - 150
        above = alt >= top - 150
        sky = blend(SKY, "#8d99a3", smooth(base - 300, base + 200, alt))
        if above:
            sky = blend("#8d99a3", "#3f8fe0", smooth(top - 150, top, alt))
        ax = st.begin(sky=sky, ground=alt < 5)
        if alt < base:
            self.rain.step(self.dt, 0, None, None)
            self.rain.draw(ax, self.dt)
        for i in range(14):  # 流れていく雲
            cy = ((i * 0.71 - alt / 120) % 6.0) - 1.0
            cx = XL[0] + ((i * 2.37) % 8.0)
            if in_cloud or (above and cy < 0.4):
                ax.add_patch(Circle((cx, cy if in_cloud else -0.6 + 0.2 * np.sin(i)), 0.9, color="#c9d1d8", alpha=0.55, zorder=5))
        if above:
            ax.add_patch(Circle((2.6, 3.2), 0.45, color="#ffe27a", zorder=4))
        ax.plot([-2.65, 2.35], [2.12, 2.12], color=INK, lw=8, alpha=0.5 + 0.5 * abs(np.cos(t * 30)), zorder=22)
        draw_umbrella(ax, umbrella_lines(d.shapes["standard"]))
        ax.add_patch(Rectangle((0.1, 0.5), 0.5, 0.95, color="#3b8f5a", zorder=19))
        ax.text(0.35, 0.97, f"電池\n{float(big['battery_kg']):.0f}kg", ha="center", va="center", fontsize=17, color=INK, fontweight="bold", zorder=22)
        person(ax, mood=1.0 if above else 0.4, frozen=temp < 273.15 - 5)
        st.label(0.035, 0.93, f"高度 {alt:5.0f} m", 40)
        st.label(0.035, 0.855, f"気温 {temp - 273.15:4.0f} ℃   空気の濃さ {rho / flight.isa(0)[0] * 100:.0f}%", 32, RAIN)
        st.label(0.035, 0.79, f"ローター直径 5 m ・総重量 {float(big['mass_kg']):.0f} kg", 32, GOLD)
        if not above:
            st.label(0.965, 0.93, "早送り", 28, INK, ha="right")
        st.telop(f"（※高度{top:,.0f}mでは 地球は丸く見えません）", t, c[6] + 0.8, c[7], y=0.21, size=32)
        if storm["feasible"] != "True":
            st.telop("※積乱雲(12,000m)の上は どの機体でも計算が成立しませんでした", t, c[7], T, y=0.21, size=34)

    # 7: 下半身レインコート
    def raincoat(self, t, T):
        d, st, ax = self.d, self.st, self.st.begin()
        c = CUES["raincoat"]
        wind = 10
        dep = next(float(r["deploy_time"]) for r in d.coat if float(r["wind"]) == 10 and r["case"].startswith("風上側") and float(r["hem_kg_per_m"]) == 0.1)
        base, final = d.lower("standard", wind), d.lower("coat", wind)
        self.say(0, "発想を変える。濡れるのが脚なら、脚だけ覆えばいい", "発想を変えるのだ。脚だけ覆えばいいのだ。", size=44)
        self.say(1, f"腰のベルトから布を落とすだけ。展開 {dep:.2f}秒", f"腰から布を落とすだけ。{dep:.2f}秒で展開。", size=50, color=GREEN)
        self.say(2, "風が布を脚に押しつけてくれる。手は疲れない", "風が、脚に押しつけてくれるのだ。", size=46)
        self.say(3, "ただし後ろ側は めくれる", "ただし後ろは、めくれる。", size=50, color=RED)
        self.say(4, "→ 足首で留めれば解決", "足首で留めれば解決なのだ。", size=50, color=GREEN)
        self.say(5, f"下半身の濡れ {final:.1f}mL/分。濡れるのは靴だけ", "濡れるのは、靴だけなのだ。", size=50, color=GREEN)
        lines = umbrella_lines(d.shapes["standard"], 60)
        slow_mo = c[1] <= t < c[2]
        slow = 0.25 if slow_mo else 1.0
        self.rain.step(slow * self.dt, wind, segments_of(lines), 0.0)
        self.rain.draw(ax, slow * self.dt)
        dt_rec = float(d.coat_frames["t"][1] - d.coat_frames["t"][0])
        front = d.coat_frames["10|風上側(体の前)|0.1"]
        back_key = next(k for k in d.coat_frames.files if k.startswith("10|風下側・風が直接") and k.endswith("|0.1"))
        back = d.coat_frames[back_key]
        sim_t = (t - c[1]) * 0.25 if t < c[2] else 10.0
        coat = None
        if t >= c[1]:
            coat = [front[min(int(sim_t / dt_rec), len(front) - 1)]]
            if c[3] <= t < c[4]:
                coat.append(back[min(int((t - c[3]) / dt_rec), len(back) - 1)])
            elif t >= c[4]:  # 足首で留めた状態
                coat.append(np.array([[0.09, 0.85], [0.1, 0.05]]))
        deployed = smooth(c[1], c[1] + dep / 0.25, t)
        low = base + (final - base) * deployed
        draw_umbrella(ax, lines)
        person(ax, mood=0.9 * (1 - deployed), leg_wet=low / self.none10, coat=coat)
        st.hud(wind, low, d.lower("none", wind), d.force("standard", wind), d.limit)
        if slow_mo:
            st.label(0.965, 0.93, "スロー再生 ×1/4", 28, INK, ha="right")

    # 8: まとめ
    def ranking(self, t, T):
        d, st = self.d, self.st
        ax = st.begin(sky="#263039", ground=False)
        c = CUES["ranking"]
        self.say(0, "", "風速10メートルでの結果は、このとおり。")
        self.say(1, "結論：傘を変えるより、ズボンを守れ。", "結論。傘を変えるより、ズボンを守るのだ！", size=66, color=GOLD, y=0.17)
        items = [("傘なし", "none", "#8a96a3"), ("深型ドーム傘", "dome", "#8a96a3"), ("標準傘(60°傾ける)", "standard", INK), ("大型傘", "large", INK),
                 ("風上スカート傘", "skirt", GOLD), ("標準傘+下半身レインコート", "coat", GREEN), ("全身カプセル傘", "fullbody", GOLD)]
        notes = {"skirt": f"手に {d.force('skirt', 10):.0f}N", "fullbody": f"手に {d.force('fullbody', 10):.0f}N（持てない）", "coat": "手の負担は標準傘のまま", "standard": "前が見えない", "dome": "傾けられない"}
        vals = sorted(((d.lower(k, 10), lab, k, col) for lab, k, col in items), reverse=True)
        st.label(0.5, 0.93, "風速10m/s・雨量10mm/h で下半身が受ける水量 [mL/分]", 36, INK, ha="center")
        for i, (v, lab, k, col) in enumerate(vals):
            y = 0.82 - i * 0.08
            g = smooth(0.3 + i * 0.25, 1.3 + i * 0.25, t)
            st.label(0.33, y, lab, 28, col, ha="right")
            ax.add_patch(Rectangle((0.35, y - 0.024), 0.42 * v / 80 * g + 0.002, 0.048, transform=ax.transAxes, color=col, zorder=49))
            st.label(0.36 + 0.42 * v / 80 * g, y, f"{v * g:.1f}", 28, col)
            if k in notes and g > 0.99:
                st.label(0.45 + 0.42 * v / 80, y, notes[k], 22, "#c7d0d8", weight="normal")
        st.label(0.43, 0.095, "※簡易モデルによる計算です。突風・地面の跳ね返り・歩行は入っていません。", 19, "#c7d0d8", ha="center", weight="normal")
        st.label(0.43, 0.065, "空気噴射と飛行の数値は有利な仮定での見積もりです。", 19, "#c7d0d8", ha="center", weight="normal")
        ch = d.video.get("character") or {}
        credit = "　".join(x for x in (d.video["bgm"].get("credit") if d.video["bgm"].get("body") else None, "音声：" + d.video["narration"]["credit"], ch.get("credit")) if x)
        st.label(0.43, 0.028, credit, 20, INK, ha="center", weight="normal")


# ------------------------------------------------------------------ 音声と書き出し

def narration_clips(show, starts):
    """全セリフを読み上げ、(動画全体での開始時刻, 音声) の一覧を返す。次のセリフに食い込むときは警告する。"""
    nar = show.d.video["narration"]
    clips = []
    for name, _, _ in SCENES:
        lines = lines_of(name)
        for k, (t, key, _, _) in enumerate(lines):
            clip = audio.voicevox(show.voice[key], nar["speaker"], OUT / "audio" / "voice", speed=nar["speed"], base_url=nar["base_url"])
            dur = len(clip) / audio.RATE
            show.talk[key] = dur
            limit = lines[k + 1][0] if k + 1 < len(lines) else LENGTH[name]
            if t + dur > limit:
                print(f"  警告: {key} のナレーション({dur:.2f}s)が次のセリフに {t + dur - limit:.2f}s 食い込む")
            clips.append((starts[name] + t, clip))
    return clips


def build_audio(show, starts, total, clips):
    """ナレーションと BGM を混ぜて WAV にする。まとめの場面からは曲のサビに切り替える。"""
    v = show.d.video
    nar, bgm_cfg = v["narration"], v["bgm"]
    bgm = None
    if bgm_cfg.get("body"):
        bgm = audio.build_bgm(total, bgm_cfg["body"], bgm_cfg.get("intro"), fade_out=bgm_cfg["fade_out"])
        if ED["chorus"] and bgm_cfg.get("chorus_source") and bgm_cfg.get("chorus_start") is not None:
            at = starts[bgm_cfg["chorus_scene"]]
            song = audio.decode(bgm_cfg["chorus_source"])
            i0, n = int(bgm_cfg["chorus_start"] * audio.RATE), int((total - at) * audio.RATE)
            chorus = song[i0 : i0 + n].copy() * bgm_cfg["chorus_boost"]
            fo = int(bgm_cfg["fade_out"] * audio.RATE)
            chorus[-fo:] *= np.linspace(1, 0, fo)[:, None]
            j, x = int(at * audio.RATE), int(bgm_cfg["chorus_crossfade"] * audio.RATE)
            ramp = np.linspace(0, 1, x)[:, None]
            bgm[j : j + x] = bgm[j : j + x] * (1 - ramp) + chorus[:x] * ramp
            bgm[j + x : j + len(chorus)] = chorus[x:]
    else:
        print("  BGM なし(config/video.local.yaml に bgm.body を指定すると付く)")
    mixed = audio.mix(total, clips, bgm, bgm_gain=bgm_cfg["gain"], duck_gain=bgm_cfg["duck_gain"], voice_gain=nar["gain"])
    wav = audio.write_wav(OUT / "audio" / "mix.wav", mixed)
    if v.get("loudness_lufs") is not None:
        r = audio.normalize_loudness(wav, v["loudness_lufs"])
        print(f"  音量: {r['before']:.1f} → {r['after']:.1f} LUFS")
    return wav


def find_blender(cfg):
    path = cfg.get("blender")
    if path and Path(path).exists():
        return path
    hits = sorted(glob.glob(str(HERE.parents[1] / "tools" / "blender-*" / "blender.exe")))
    return hits[-1] if hits else None


def render_wet3d(show):
    """濡れ方の計算結果(人体・傘のメッシュと雨の線)を Blender で 3D CG の連番にする。"""
    d = show.d
    w3, ch = d.video["wet3d"], d.video.get("character") or {}
    wc, rc = d.cfg["wetting"], d.cfg["rain"]
    body = geometry.make_body()
    d.wet3d_tris = len(body.tris)
    blender = find_blender(ch)
    if not blender:
        print("  3D CG は作れない(Blender が無い)")
        return
    hand = d.cfg["person"]["hand"]
    sh = wc["shapes"]["standard"]
    umb = geometry.make_umbrella(hand=hand, shaft_length=wc["shaft_length"], tilt_deg=0, **sh)
    _, flux = wetting.wetting_rates(body, umb, w3["wind"], rc["rate_mm_h"], rc["d_min_mm"], rc["d_max_mm"], rc["n_bins"], return_facets=True)
    f = np.clip(flux / max(flux.max(), 1e-12), 0, 1)[:, None] ** 0.6
    colors = np.array([0.93, 0.93, 0.93]) * (1 - f) + np.array([0.10, 0.45, 1.0]) * f
    vt = float(rain.terminal_velocity(w3["drop_mm"]))
    vel = np.array([w3["wind"], 0.0, -vt])
    direction = vel / np.linalg.norm(vel)
    rng = np.random.default_rng(3)
    n = w3["n_streaks"]
    target = np.stack([rng.uniform(-2.5, 2.0, n), rng.uniform(-1.6, 1.6, n), np.zeros(n)], axis=1)  # 遮るものが無ければ着く地面の点
    top = 4.2
    starts = target - direction * (top / -direction[2])
    hit = np.minimum(wetting.first_hit(starts, direction, np.concatenate([body.tris, umb])), top / -direction[2])
    scene = {
        "size": w3["size"], "fps": show.fps, "n_frames": w3["frames"],
        "body": {"tris": body.tris.round(4).tolist(), "colors": colors.round(3).tolist()},
        "umbrella": {"tris": umb.round(4).tolist(), "color": [1.0, 0.78, 0.2]},
        "shaft": [hand, [hand[0], hand[1], hand[2] + wc["shaft_length"]]],
        "rain": {"starts": starts.round(4).tolist(), "ends": (starts + direction * hit[:, None]).round(4).tolist(), "phase": rng.uniform(0, 1, n).round(4).tolist(),
                 "speed": float(np.linalg.norm(vel)), "slow": w3["slow"], "streak": 0.22},
        "camera": w3["camera"],
    }
    out = OUT / "wet3d"
    out.mkdir(exist_ok=True)
    script = HERE / "blender_wet3d.py"
    text = json.dumps(scene)
    sig = hashlib.sha1((text + script.read_text(encoding="utf-8")).encode()).hexdigest()
    stamp = out / "signature.txt"
    if stamp.exists() and stamp.read_text() == sig and (out / f"{w3['frames'] - 1:04d}.png").exists():
        print("  3D CG: 同じ設定の描画結果を再利用")
        return
    for old in out.glob("*.png"):
        old.unlink()
    (out / "scene.json").write_text(text, encoding="utf-8")
    print(f"  3D CG を描画中({w3['frames']} フレーム)…", flush=True)
    res = subprocess.run([blender, "-b", "--python", str(script), "--", str(out / "scene.json"), str(out)], capture_output=True, text=True, errors="replace")
    if not (out / f"{w3['frames'] - 1:04d}.png").exists():
        print(res.stdout[-1500:], res.stderr[-1500:])
        raise RuntimeError("Blender での 3D CG の描画に失敗した")
    stamp.write_text(sig)


def render_narrator(show, starts, total, clips):
    """解説役の3Dモデルを、セリフのタイムラインに合わせて連番 PNG に描画する(設定が同じなら再利用)。"""
    ch = show.d.video.get("character") or {}
    if ch.get("mode") != "3d":
        return
    blender, model = find_blender(ch), (HERE / ch["model"]).resolve()
    if not blender or not model.exists():
        print("  3D の解説役は使えない(Blender かモデルが無い)。立ち絵で代用する")
        return
    fps, step = show.fps, ch["frame_step"]
    n = int(round(total * fps))
    # 口の開き = ナレーションの音量(フレームごとの実効値)
    voice = np.zeros(int(total * audio.RATE) + audio.RATE)
    for t, clip in clips:
        i = int(t * audio.RATE)
        voice[i : i + len(clip)] += clip[: len(voice) - i].mean(axis=1)
    hop = audio.RATE // fps
    rms = np.sqrt(np.array([np.mean(voice[i * hop : (i + 1) * hop] ** 2) for i in range(n)]))
    mouth = np.clip(rms / (np.percentile(rms[rms > 0], 85) + 1e-9), 0, 1)
    cues = [{"t": starts[name] + t, "pose": act[0], "expr": act[1]} for name, _, _ in SCENES for t, _, act, _ in lines_of(name)]
    tl = {"fps": fps, "size": ch["size_3d"], "frames": list(range(0, n, step)), "cues": cues, "mouth": [round(float(m), 3) for m in mouth]}
    out = OUT / f"narrator_{ED['key']}"
    out.mkdir(exist_ok=True)
    rig = (HERE / ch["rig"]).resolve()
    script = HERE.parents[1] / "common" / "video" / "blender_narrator.py"
    sig = hashlib.sha1((json.dumps(tl) + rig.read_text(encoding="utf-8") + script.read_text(encoding="utf-8")).encode()).hexdigest()
    stamp = out / "signature.txt"
    if stamp.exists() and stamp.read_text() == sig and (out / f"{tl['frames'][-1]:05d}.png").exists():
        print("  3D の解説役: 同じ設定の描画結果を再利用")
        return
    for f in out.glob("*.png"):
        f.unlink()
    (out / "timeline.json").write_text(json.dumps(tl), encoding="utf-8")
    print(f"  3D の解説役を描画中({len(tl['frames'])} フレーム)…", flush=True)
    res = subprocess.run([blender, "-b", "--python", str(script), "--", str(model), str(rig), str(out / "timeline.json"), str(out)], capture_output=True, text=True, errors="replace")
    if not (out / f"{tl['frames'][-1]:05d}.png").exists():
        print(res.stdout[-1500:], res.stderr[-1500:])
        raise RuntimeError("Blender での解説役の描画に失敗した")
    stamp.write_text(sig)


def _read_comments(path):
    """既存の台本からコメント欄の中身を読む(書き直しても消えないように)。場面のコメントは場面の題で覚える。"""
    rows, scenes, overall = {}, {}, []
    if not path.exists():
        return rows, scenes, ""
    in_overall = False
    ncol, title = 6, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 全体へのコメント"):
            in_overall = True
        elif in_overall:
            overall.append(line)
        elif line.startswith("## ") and ". " in line:
            title = line.split(". ", 1)[1].rsplit("(", 1)[0].strip()
        elif line.startswith("| 番号 "):
            ncol = line.strip().strip("|").count("|") + 1
        elif line.startswith("| ") and line.count("|") >= 6:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if "-" in cells[0] and cells[0][0].isdigit() and title:
                rows[(title, cells[ncol - 2])] = "|".join(cells[ncol - 1:]).strip()  # 題 + ナレーション文で覚える
        elif line.startswith("場面") and "へのコメント:" in line and title:
            scenes[title] = line.split("へのコメント:", 1)[1].strip()
    return rows, scenes, "\n".join(overall).strip()


def write_script(show, starts, total, seed=None):
    """台本(場面・時刻・テロップ・ナレーション・コメント欄)を書き出す。既存のコメントは引き継ぐ。"""
    v = show.d.video
    path = HERE / ED["script"]
    row_c, scene_c, overall = seed or _read_comments(path)
    mmss = lambda x: f"{int(x // 60)}:{x % 60:04.1f}"
    md = [f"# 台本: 新しい傘を考える({ED['label']})", "",
          f"`python make_video.py --edition {ED['key']} --script` が動画スクリプトから書き出したもの。数値はシミュレーション出力から埋め込んでいる。", "",
          "**レビューの書き方**: 表の「コメント」列、各場面の「場面 N へのコメント:」の行、末尾の「全体へのコメント」に書き込む。",
          "コメントは台本を書き出し直しても残る。テロップやナレーションの列を直接書き換えても動画には反映されない(書き出し直すと元に戻る)。", "",
          f"- 長さ: {mmss(total)}({total:.1f} 秒)、1920×1080、{show.fps} fps",
          f"- ナレーション: {v['narration']['credit']}(話速 {v['narration']['speed']:g})",
          "- 解説役: 画面右下に3Dのずんだもん。表の「ポーズ・表情」列の名前は `common/video/narrator_zundamon.json` のもの",
          f"- BGM: {v['bgm']['credit'] if v['bgm'].get('body') else 'なし'}"
          + (f"({Path(v['bgm']['body']).name}。イントロ → 本体を長さに合わせて繰り返し、最後 {v['bgm']['fade_out']:g} 秒でフェードアウト。ナレーション中は音量を下げる"
             + (f"。まとめの場面からは曲の {v['bgm'].get('chorus_start')} 秒目(サビと推定)に切り替える" if ED["chorus"] else "") + ")" if v['bgm'].get('body') else ""),
          ""]
    for n, (name, T, cues) in enumerate(SCENES):
        title, note = NOTES[name]
        md += [f"## {n}. {title}({mmss(starts[name])} 〜 {mmss(starts[name] + LENGTH[name])})", "", f"映像: {note}", "",
               f"場面 {n} へのコメント: {scene_c.get(title, '')}".rstrip() + " ", "",
               "| 番号 | 時刻 | ポーズ・表情 | テロップ | ナレーション | コメント |", "|---|---|---|---|---|---|"]
        for i, (t, key, act, _) in enumerate(lines_of(name)):
            md.append(f"| {n}-{i} | {mmss(starts[name] + t)} | {act[0]}・{act[1]} | {show.telops[key] or '(なし)'} | {show.voice[key]} | {row_c.get((title, show.voice[key]), '')} |")
        md.append("")
    md += ["## 全体へのコメント", "", overall or "(BGM の選曲・音量、話者、テンポ、長さ、絵柄など、全体について自由に)", ""]
    path.write_text("\n".join(md), encoding="utf-8")
    print(f"台本: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", type=int, default=0, help="N フレームおきに PNG を出す(動画は作らない)")
    ap.add_argument("--audio-only", action="store_true", help="映像を作り直さず音声だけ付け直す")
    ap.add_argument("--scenes", nargs="*", type=int, help="この番号の場面だけ書き出す(0始まり。つなぎと音声は --assemble で)")
    ap.add_argument("--prepare", action="store_true", help="台本・3D CG・解説役の連番だけ作る")
    ap.add_argument("--assemble", action="store_true", help="書き出し済みの場面をつなぎ、音声を付ける")
    ap.add_argument("--script", action="store_true", help="台本 script.md だけ書き出す")
    ap.add_argument("--edition", choices=list(EDITIONS), default="full", help="full = 本編、digest = レビュー前の構成の短い版")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    configure(args.edition)
    args.out = args.out or str(OUT / ED["out"])
    setup_japanese_font()
    plt.rcParams["font.weight"] = "bold"
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 数式フォントに太字が無いという警告を出さない
    show = Show()
    fps = show.fps
    render_wet3d(show)
    starts, total = {}, 0.0
    for name, _, _ in SCENES:
        starts[name] = total
        total += int(LENGTH[name] * fps) / fps
    for name, _, _ in SCENES:  # セリフを集める(描画はするが捨てる)
        show.frame(name, 0.0)
    show.rng = np.random.default_rng(1)
    show.rain = Rain(650, show.rng)
    clips = None
    try:  # 解説役の口や動きに使うので、先に読み上げておく
        clips = narration_clips(show, starts)
    except RuntimeError as e:
        if not (args.script or args.preview):
            raise
        print(f"  {e}(台本・プレビューは続行)")
    write_script(show, starts, total, seed=getattr(args, "seed_comments", None))
    if args.script:
        return
    if clips is not None and not args.audio_only:
        render_narrator(show, starts, total, clips)

    if args.prepare:
        return
    silent = OUT / f"umbrella_{ED['key']}_silent.mp4"
    seg_dir = OUT / f"segments_{ED['key']}"
    seg_dir.mkdir(exist_ok=True)
    if args.preview:
        (OUT / "preview").mkdir(exist_ok=True)
    segments = [seg_dir / f"{i:02d}_{name}.mp4" for i, (name, _, _) in enumerate(SCENES)]
    if not (args.audio_only or args.assemble):
        index = 0
        for i, (name, _, _) in enumerate(SCENES):
            count = int(LENGTH[name] * fps)
            if args.scenes and i not in args.scenes:
                index += count
                continue
            show.rng = np.random.default_rng(100 + i)   # 場面ごとに独立(一部だけ書き出し直しても同じ絵になる)
            show.rain = Rain(650, show.rng)
            writer = None if args.preview else VideoWriter(segments[i], 1920, 1080, fps)
            for f in range(count):
                show.frame(name, f / fps, index)
                if writer:
                    writer.write(figure_to_rgb(show.st.fig))
                elif f % args.preview == args.preview // 2:
                    show.st.fig.savefig(OUT / "preview" / f"{i}_{name}_{f:04d}.png", dpi=50)
                index += 1
            if writer:
                writer.close()
            print(f"[{i}] {name}: {count} フレーム", flush=True)
    if args.preview or args.scenes:
        return
    if not args.audio_only:
        missing = [seg.name for seg in segments if not seg.exists()]
        if missing:
            raise SystemExit(f"書き出していない場面がある: {missing}")
        listing = seg_dir / "list.txt"
        listing.write_text("".join(f"file '{seg.name}'\n" for seg in segments), encoding="utf-8")
        subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(silent)], check=True)
    wav = build_audio(show, starts, total, clips)
    audio.mux(silent, wav, args.out)
    small = transcode(args.out, Path(args.out).with_name(Path(args.out).stem + "_720p.mp4"))
    print(f"動画: {args.out} ({total:.1f}秒) / 共有用: {small}")


if __name__ == "__main__":
    main()
