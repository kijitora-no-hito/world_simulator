r"""標高タイルの取得と復号の動作確認。設定の範囲(富士山のまわり)を取得し、陰影図を描く。

    ..\.venv\Scripts\python check_terrain.py

出力は cache/check_<名前>.png。取得したタイルは cache/gsi/ に残る(2 回目は通信しない)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from common.geo import terrain as tr
from common.report.plotting import plt, setup_japanese_font

HERE = Path(__file__).resolve().parent


def main() -> None:
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    ck, tc = cfg["check"], cfg["terrain"]
    cache = HERE / cfg["cache"]
    store = tr.TileStore(cache / "gsi", delay=tc["delay_s"])
    m = store.mosaic(*ck["bounds"], ck["zoom"], tuple(tc["layers"]))
    h = m["height"]
    lat = (m["bounds"][1] + m["bounds"][3]) / 2
    step = tr.meters_per_pixel(lat, m["z"])
    print(f"タイル {m['tiles']}、格子 {h.shape[1]}×{h.shape[0]}、1 画素 {step:.1f} m、通信 {store.requests} 回")
    print(f"標高 {np.nanmin(h):.1f}〜{np.nanmax(h):.1f} m、値なし {np.isnan(h).mean() * 100:.2f}%")
    for k, name in enumerate(m["layers"]):
        print(f"  {name}: {np.mean(m['source'] == k) * 100:.1f}%")
    lo, hi = ck["expect_max_m"]
    ok = lo <= np.nanmax(h) <= hi
    print("最高点の確認:", "合っている" if ok else f"外れている(期待 {lo}〜{hi} m)")

    setup_japanese_font()
    gy, gx = np.gradient(np.nan_to_num(h, nan=0.0), step)
    shade = np.clip(0.5 + 0.9 * (-gx * 0.7 + gy * 0.7) / np.sqrt(1 + gx**2 + gy**2), 0, 1)      # 北西からの光
    fig, ax = plt.subplots(figsize=(8, 8 * h.shape[0] / h.shape[1]), dpi=120)
    w, s, e, n = m["bounds"]
    ax.imshow(h, cmap="terrain", extent=(w, e, s, n), aspect="auto")
    ax.imshow(shade, cmap="gray", extent=(w, e, s, n), aspect="auto", alpha=0.45)
    ax.set_title(f"標高タイルの確認({ck['name']}、ズーム {m['z']}、最高点 {np.nanmax(h):.0f} m)")
    fig.text(0.99, 0.01, tr.ATTRIBUTION, ha="right", va="bottom", fontsize=8)
    out = cache / f"check_{ck['name']}.png"
    fig.savefig(out)
    print(out)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
