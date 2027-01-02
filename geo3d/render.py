r"""カメラの道筋(shots/*.yaml)を、連番の画像と動画にする。serve.py を起動しておく。

    ..\.venv\Scripts\python render.py shots/tokyo_station.yaml                 # 全部のフレーム → cache/shots/<名前>/frame_00000.png …
    ..\.venv\Scripts\python render.py shots/tokyo_station.yaml --frames 0 30   # 0〜30 枚目だけ(途中からの作り直し)
    ..\.venv\Scripts\python render.py shots/tokyo_station.yaml --every 30      # 30 枚おき(道筋の下見)
    ..\.venv\Scripts\python render.py shots/tokyo_station.yaml --encode        # 撮らずに、ある連番を mp4 にするだけ

1 枚ごとにカメラを置き、データの読み込みが終わるのを待ってから撮るので、実時間では動かない(1 枚 1〜数秒)。
同じ道筋・同じ手元のデータからは、同じ絵が出る。絵には出典の表示(国土地理院、PLATEAU、OpenStreetMap)が入る。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.parse
from pathlib import Path

import numpy as np
import yaml

from common.geo.camera import camera_frames

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shot", help="道筋のファイル(shots/*.yaml)")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--server", default="http://127.0.0.1:8137", help="serve.py の場所")
    ap.add_argument("--out", help="書き出し先(既定は cache/shots/<名前>)")
    ap.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"), help="この範囲のフレームだけ撮る(両端を含む)")
    ap.add_argument("--every", type=int, default=1, help="何枚おきに撮るか")
    ap.add_argument("--encode", action="store_true", help="撮らずに、連番を mp4 にするだけ")
    ap.add_argument("--no-video", action="store_true", help="mp4 を作らない")
    ap.add_argument("--settle", type=int, default=4, help="読み込みのあと待つフレーム数")
    args = ap.parse_args()

    cfg = yaml.safe_load((HERE / args.config).read_text(encoding="utf-8"))
    shot = yaml.safe_load(Path(args.shot).read_text(encoding="utf-8"))
    width, height = shot.get("size", [1920, 1080])
    fps = shot.get("fps", 30)
    frames = camera_frames(shot["keys"], fps, ease=shot.get("ease", True))
    out = (Path(args.out) if args.out else HERE / cfg["cache"] / "shots" / shot["name"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames.json").write_text(json.dumps(frames, indent=1), encoding="utf-8")           # どのカメラで撮ったかの記録

    if not args.encode:
        first, last = args.frames or (0, len(frames) - 1)
        todo = [f for f in frames if first <= f["index"] <= last and (f["index"] - first) % args.every == 0]
        query = {**shot.get("view", {}), "ui": 0, "strict": 1, "settle": args.settle, **{k: todo[0][k] for k in ("lon", "lat", "alt", "range", "heading", "pitch")}}
        job = {"url": f"{args.server}/?{urllib.parse.urlencode(query)}", "width": width, "height": height, "out_dir": str(out),
               "timeout_s": 900, "frames": todo}
        job_path = out / "job.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        t0 = time.time()
        print(f"{shot['name']}: {len(todo)} 枚を撮る({width}×{height}、全 {len(frames)} 枚、{fps} fps)→ {out}")
        subprocess.run(["node", "render.js", str(job_path)], cwd=HERE / "viewer", check=True)
        print(f"撮り終えた: {time.time() - t0:.0f} 秒(1 枚 {(time.time() - t0) / max(len(todo), 1):.1f} 秒)")

    if args.no_video or args.every != 1:
        return
    missing = [f["index"] for f in frames if not (out / f"frame_{f['index']:05d}.png").is_file()]
    if missing:
        print(f"連番がそろっていないので、mp4 は作らない(無いフレーム {len(missing)} 枚、最初は {missing[0]})")
        return
    from PIL import Image

    from common.video.encoder import VideoWriter

    video = out / f"{shot['name']}.mp4"
    with VideoWriter(video, width, height, fps=fps) as w:
        for f in frames:
            w.write(np.asarray(Image.open(out / f"frame_{f['index']:05d}.png").convert("RGB")))
    print(f"→ {video}  {video.stat().st_size / 1e6:.1f} MB、{len(frames) / fps:.1f} 秒")


if __name__ == "__main__":
    main()
