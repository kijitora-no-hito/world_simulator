r"""OpenStreetMap の建物を、.osm.pbf から抜き出して手元に保存する(1 回だけ。数分〜数十分かかる)。

    ..\.venv\Scripts\python build_osm.py                           # config の osm.pbf 全体
    ..\.venv\Scripts\python build_osm.py --bbox 139.6 35.6 139.9 35.8   # 範囲(西 南 東 北)の中だけ(試し用)
    ..\.venv\Scripts\python build_osm.py --only features             # 建物以外の地物だけ作り直す

.osm.pbf は Geofabrik(https://download.geofabrik.de/asia/japan.html)の切り出しを自分で取ってきて、config の osm.pbf に場所を書く。
できるのは cache/osm/buildings.sqlite(git 管理外。配らない)。出典: © OpenStreetMap contributors(ODbL)。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from common.geo import osm_buildings as ob
from common.geo import osm_features as of

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--only", choices=["buildings", "features"], help="建物だけ、または建物以外の地物(緑地・水面・木・道路・線路)だけ")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / args.config).read_text(encoding="utf-8"))
    pbf = (HERE / cfg["osm"]["pbf"]).resolve()
    if not pbf.is_file():
        raise SystemExit(f".osm.pbf が無い: {cfg['osm']['pbf']}(Geofabrik から取ってきて、config の osm.pbf に場所を書く)")
    bbox = tuple(args.bbox) if args.bbox else None
    if args.only != "features":
        db = HERE / cfg["cache"] / "osm" / "buildings.sqlite"
        t0 = time.time()
        print(f"{pbf.name} から建物を抜き出す …")
        stats = ob.build_database(pbf, db, bbox=bbox)
        n = max(stats["buildings"], 1)
        print(f"建物 {stats['buildings']:,} 件(高さのタグあり {stats['with_height'] / n:.1%}、階数のタグあり {stats['with_levels'] / n:.1%}、"
              f"輪郭が壊れていて捨てた {stats['broken']:,})、境界 {stats['boundaries']:,} 件、{time.time() - t0:.0f} 秒")
        print(f"→ {db.relative_to(HERE)}  {db.stat().st_size / 1e6:.0f} MB")
    if args.only != "buildings":
        db = HERE / cfg["cache"] / "osm" / "features.sqlite"
        t0 = time.time()
        print(f"{pbf.name} から緑地・水面・木・道路・線路を抜き出す …")
        stats = of.build_database(pbf, db, bbox=bbox)
        print(f"緑地 {stats['green']:,}、水面 {stats['water']:,}、木 {stats['tree']:,}、線 {stats['line']:,}(タイルごとに切って {stats['rows']:,} 行、"
              f"読めずに捨てた {stats['broken']:,})、{time.time() - t0:.0f} 秒")
        print(f"→ {db.relative_to(HERE)}  {db.stat().st_size / 1e6:.0f} MB")

if __name__ == "__main__":
    main()
