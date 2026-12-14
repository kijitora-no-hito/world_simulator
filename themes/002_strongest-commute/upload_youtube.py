"""テーマ002の動画を YouTube に非公開でアップロードする。

    python upload_youtube.py --edition full --dry-run   # 何を送るか表示するだけ
    python upload_youtube.py --edition full             # フル版をアップロード(非公開)
    python upload_youtube.py --edition digest           # ダイジェスト版
    python upload_youtube.py --edition short            # 縦型ショート

タイトル・概要欄・タグは youtube.md から読む。概要欄に「★」(未記入の箇所)が残っていると止まる。
公開への切り替えは YouTube Studio で行う。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common.video import youtube

HERE = Path(__file__).resolve().parent
EDITIONS = {
    "full": {"section": "フル版", "video": "outputs/commute.mp4", "thumbnail": "outputs/thumbnail.png"},
    "digest": {"section": "ダイジェスト版", "video": "outputs/commute_digest.mp4", "thumbnail": "outputs/thumbnail_digest.png"},
    "short": {"section": "縦型ショート", "video": "outputs/commute_short.mp4", "thumbnail": "outputs/no_thumbnail.png"},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edition", choices=list(EDITIONS), required=True)
    ap.add_argument("--dry-run", action="store_true", help="アップロードせず、送る内容とチャンネルを表示する")
    args = ap.parse_args()
    ed = EDITIONS[args.edition]
    post = youtube.parse_post_text(HERE / "youtube.md", ed["section"], fallback_section="フル版")
    video, thumb = HERE / ed["video"], HERE / ed["thumbnail"]
    if not video.exists():
        raise SystemExit(f"動画が無い: {video}")
    if "★" in post["description"] or "★" in post["title"]:
        raise SystemExit("youtube.md に未記入の箇所(★)が残っている。埋めるか行を消してから実行する")
    service = youtube.get_service()
    channel = youtube.my_channel(service)
    print(f"チャンネル: {channel['title']} ({channel['handle']})")
    print(f"タイトル: {post['title']}")
    print(f"概要欄: {len(post['description'])} 文字 / タグ: {len(post['tags'])} 個")
    print(f"動画: {video.name} ({video.stat().st_size / 1e6:.0f} MB) / サムネイル: {thumb.name if thumb.exists() else 'なし'}")
    if args.dry_run:
        print("(dry-run: アップロードしていない)")
        return
    result = youtube.upload_video(service, video, post["title"], post["description"], post["tags"],
                                  thumbnail=thumb if thumb.exists() else None, progress=lambda f: print(f"  {f * 100:.0f}%", flush=True))
    print(f"アップロード完了: {result['url']}  公開設定: {result['privacy']}  サムネイル: {'設定済み' if result['thumbnail'] else '未設定'}")
    if "thumbnail_error" in result:
        print(f"  サムネイルの設定に失敗: {result['thumbnail_error']}")
    print(f"  確認・公開: https://studio.youtube.com/video/{result['id']}/edit")


if __name__ == "__main__":
    main()
