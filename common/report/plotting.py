"""matplotlib の共通設定(日本語フォント、保存)。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

_JP_FONTS = ["Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP", "IPAexGothic", "Hiragino Sans"]


def setup_japanese_font() -> str | None:
    """日本語が表示できるフォントを探して matplotlib に設定する。見つかったフォント名を返す。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _JP_FONTS:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def save_figure(fig, path: str | Path, dpi: int = 150) -> Path:
    """図を保存して閉じる。親フォルダが無ければ作る。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
