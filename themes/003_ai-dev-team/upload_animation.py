"""アニメーションの素材を 1 本につなぎ、確認用として YouTube に非公開でアップロードする。

    python upload_animation.py --dry-run   # つないで、送る内容を表示するだけ
    python upload_animation.py             # アップロード(非公開)

素材は make_animation.py が outputs/anim/ に書き出したもの。音は入っていない。公開する動画ではなく、絵柄と動きの確認用。
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from common.video.encoder import find_ffmpeg

HERE = Path(__file__).resolve().parent
ANIM = HERE / "outputs" / "anim"
CLIPS = [("stages", "工程の紹介(作業 1 件が通る道すじ)"), ("office_human", "工程のアニメーション: 人だけ 2 人"),
         ("office_all", "工程のアニメーション: 2 人 + エージェント 4 体"), ("office_solo", "工程のアニメーション: 1 人 + エージェント 10 体"),
         ("brooks", "人を足す / エージェントを足す"), ("poc_all", "開発対象の見本(4 つ並べたもの)"),
         ("poc_enterprise", "見本: 業務基幹システム"), ("poc_ec", "見本: EC サイト"), ("poc_physics", "見本: 物理シミュレーション"), ("poc_game", "見本: ゲーム")]
TITLE = "【確認用】AI エージェントで開発は速くなるのか アニメーション素材(音なし)"


def seconds(path: Path) -> float:
    ff = Path(find_ffmpeg())
    probe = str(ff.with_name("ffprobe" + ff.suffix))
    out = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return float(json.loads(out.stdout)["format"]["duration"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    missing = [k for k, _ in CLIPS if not (ANIM / f"{k}.mp4").exists()]
    if missing:
        raise SystemExit(f"素材が無い(make_animation.py を先に実行する): {missing}")
    listing = ANIM / "review_list.txt"
    listing.write_text("".join(f"file '{k}.mp4'\n" for k, _ in CLIPS), encoding="utf-8")
    video = ANIM / "review_all.mp4"
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(video)], check=True)
    t, chapters = 0.0, []
    for k, name in CLIPS:
        chapters.append(f"{int(t // 60)}:{int(t % 60):02d} {name}")
        t += seconds(ANIM / f"{k}.mp4")
    description = "\n".join(["動画の素材の確認用。音は入っていない。", "",
                             "工程のアニメーションは、開発チームのシミュレーションを 1 回計算した記録から描いたもの(平均ではなく 1 回の例)。",
                             "工程の紹介は説明用の絵。開発対象の見本は、ジャンルを伝えるための小さなプログラム。", "", *chapters])
    print(f"タイトル: {TITLE}\n動画: {video.name}({t:.0f} 秒、{video.stat().st_size / 1e6:.1f} MB)\n{description}")
    if args.dry_run:
        print("(dry-run: アップロードしていない)")
        return
    from common.video import youtube
    service = youtube.get_service()
    print(f"チャンネル: {youtube.my_channel(service)['title']}")
    r = youtube.upload_video(service, video, TITLE, description, ["シミュレーション"], progress=lambda f: print(f"  {f * 100:.0f}%", flush=True))
    print(f"アップロード完了: {r['url']}  公開設定: {r['privacy']}\n  確認: https://studio.youtube.com/video/{r['id']}/edit")


if __name__ == "__main__":
    main()
