"""立ち絵などの透過 PNG を動画用に読み込む。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # 公式配布の立ち絵は非常に大きい


@lru_cache(maxsize=64)
def load_sprite(path: str | Path, height_px: int) -> np.ndarray:
    """透過 PNG を読み、余白を切り落として高さ height_px に縮小した RGBA 配列 (uint8) を返す。"""
    img = Image.open(path).convert("RGBA")
    box = img.getchannel("A").getbbox()
    if box:
        img = img.crop(box)
    width = max(1, round(img.width * height_px / img.height))
    return np.asarray(img.resize((width, height_px), Image.LANCZOS))
