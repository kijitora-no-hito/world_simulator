r"""PLATEAU の建物(3D Tiles)を手元に保存する。

    ..\.venv\Scripts\python fetch_plateau.py                          # config の plateau.specs を保存
    ..\.venv\Scripts\python fetch_plateau.py 13104-bldg-lod1-latest   # 指定したものを保存

保存先は cache/plateau/<指定>/。保存済みのファイルは取り直さない。
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from common.geo import plateau

HERE = Path(__file__).resolve().parent


def main() -> None:
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    for spec in sys.argv[1:] or cfg["plateau"]["specs"]:
        stat = plateau.fetch_city(spec, HERE / cfg["cache"] / "plateau")
        print(f"{spec}: {stat['files']} ファイル、{stat['bytes'] / 1e6:.1f} MB(今回取得 {stat['downloaded']})")


if __name__ == "__main__":
    main()
