"""雨のモデル: 雨粒の終端速度と粒径分布。"""

from __future__ import annotations

import numpy as np

G = 9.81
RHO_AIR = 1.2


def terminal_velocity(d_mm):
    """雨粒の終端速度 [m/s]。Atlas et al. (1973) の近似式。d_mm は直径 [mm]。"""
    return np.maximum(9.65 - 10.3 * np.exp(-0.6 * np.asarray(d_mm, dtype=float)), 0.1)


def drop_bins(rate_mm_h: float, d_min: float = 0.4, d_max: float = 5.0, n: int = 8):
    """Marshall-Palmer 分布を粒径ビンに分ける。

    戻り値: (直径[mm], 終端速度[m/s], 各ビンの鉛直フラックス[m/s])。
    フラックスの合計は雨量 rate_mm_h に一致するよう正規化する。
    """
    edges = np.linspace(d_min, d_max, n + 1)
    d = 0.5 * (edges[1:] + edges[:-1])
    lam = 4.1 * rate_mm_h ** -0.21
    vt = terminal_velocity(d)
    w = np.exp(-lam * d) * d**3 * vt
    w /= w.sum()
    return d, vt, w * rate_mm_h / 3.6e6
