"""3D 地図のカメラの道筋。要所(キー)の並びから、フレームごとのカメラの位置を決める。

カメラは「見る点(経度・緯度・高さ)」と、そこからの「距離・向き・見下ろす角度」で表す。
キーのあいだは、行き過ぎない 3 次の補間(PCHIP)でつなぐ。距離は対数で補間する(寄るときに、見かけの速さがそろう)。
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

FIELDS = ("lon", "lat", "alt", "range", "heading", "pitch")
DEFAULTS = {"alt": 0.0, "heading": 0.0, "pitch": -30.0}


def _smooth(u: np.ndarray) -> np.ndarray:
    """0〜1 を、始めと終わりがゆっくりな 0〜1 に直す(smootherstep)。"""
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def camera_frames(keys: list[dict], fps: float, ease: bool = True) -> list[dict]:
    """キーの並びから、フレームごとのカメラを返す。

    keys の各要素は {"t": 秒, "lon", "lat", "range", (任意) "alt", "heading", "pitch"}。t は増える順。
    向き(heading、度)は近い回り方でつなぐ(350 → 10 は 20 度の回転)。ease が真なら、全体の始めと終わりをゆっくりにする。
    返すのは {"index", "t", "lon", "lat", "alt", "range", "heading", "pitch"} の並びで、枚数は round(長さ × fps) + 1。
    """
    if len(keys) < 2:
        raise ValueError("キーは 2 つ以上要る")
    t = np.array([float(k["t"]) for k in keys])
    if np.any(np.diff(t) <= 0):
        raise ValueError("キーの t は増える順に並べる")
    values = {}
    for name in FIELDS:
        try:
            v = np.array([float(k.get(name, DEFAULTS[name]) if name in DEFAULTS else k[name]) for k in keys])
        except KeyError:
            raise ValueError(f"キーに {name} が無い") from None
        if name == "heading":
            v = np.degrees(np.unwrap(np.radians(v)))
        if name == "range":
            if np.any(v <= 0):
                raise ValueError("range は正の数")
            v = np.log(v)
        values[name] = PchipInterpolator(t, v)
    duration = t[-1] - t[0]
    n = int(round(duration * fps)) + 1
    u = np.arange(n) / max(n - 1, 1)
    when = t[0] + duration * (_smooth(u) if ease else u)
    frames = []
    for i in range(n):
        f = {"index": i, "t": round(float(i / fps), 6)}
        for name in FIELDS:
            v = float(values[name](when[i]))
            f[name] = round(float(np.exp(v)) if name == "range" else v % 360.0 if name == "heading" else v, 9)
        frames.append(f)
    return frames
