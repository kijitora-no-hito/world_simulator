"""テーマ006の動画(前編と縦型ショート)を YouTube に非公開でアップロードする。

    python upload_youtube.py --dry-run   # 何を送るか表示するだけ
    python upload_youtube.py             # 前編をアップロード(非公開)
    python upload_youtube.py --edition short   # 縦型ショート(概要欄の {本編} は、登録済みの本編の URL に置き換える)
    python upload_youtube.py --again     # 登録済みでも、もう一度アップロードする(新しい動画になる)
    python upload_youtube.py --update    # 登録済みの動画の概要欄を、youtube.md の内容に書き換える(題名・公開設定はそのまま)

タイトル・概要欄・タグは youtube.md から読む。登録した動画の ID は youtube_ids.json に書く。
公開への切り替えは YouTube Studio で行う。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.video import youtube

HERE = Path(__file__).resolve().parent
IDS = HERE / "youtube_ids.json"
EDITIONS = {"full": ("前編", "outputs/no_signal_cycling_part1.mp4", "outputs/thumbnail.png"),
            "short": ("縦型ショート", "outputs/no_signal_cycling_short.mp4", "outputs/no_thumbnail.png")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edition", choices=list(EDITIONS), default="full")
    ap.add_argument("--dry-run", action="store_true", help="アップロードせず、送る内容とチャンネルを表示する")
    ap.add_argument("--update", action="store_true", help="登録済みの動画の概要欄を書き換える")
    ap.add_argument("--again", action="store_true", help="登録済みでも、もう一度アップロードする")
    args = ap.parse_args()
    ids = json.loads(IDS.read_text(encoding="utf-8")) if IDS.exists() else {}
    if args.update:
        service = youtube.get_service(token_path=youtube.SECRETS / "youtube_token_edit.json", scopes=youtube.EDIT_SCOPES)
        for key, vid in ids.items():
            text = youtube.parse_post_text(HERE / "youtube.md", EDITIONS[key][0], fallback_section="前編")["description"].replace("{本編}", f"https://youtu.be/{ids.get('full', '')}")
            youtube.update_description(service, vid, text)
            print(f"概要欄を書き換えた: {key} https://youtu.be/{vid}")
        return
    key = args.edition
    SECTION, VIDEO, THUMBNAIL = EDITIONS[key]
    if key in ids and not (args.again or args.dry_run):
        raise SystemExit(f"登録済み: https://youtu.be/{ids[key]}(もう一度上げるなら --again)")
    post = youtube.parse_post_text(HERE / "youtube.md", SECTION, fallback_section="前編")
    if "{本編}" in post["description"]:
        if "full" not in ids:
            raise SystemExit("本編がまだ登録されていない(概要欄の {本編} を埋められない)")
        post["description"] = post["description"].replace("{本編}", f"https://youtu.be/{ids['full']}")
    video, thumb = HERE / VIDEO, HERE / THUMBNAIL
    if not video.exists():
        raise SystemExit(f"動画が無い: {video}")
    if "★" in post["description"] or "★" in post["title"]:
        raise SystemExit("youtube.md に未記入の箇所(★)が残っている。埋めるか行を消してから実行する")
    service = youtube.get_service()
    channel = youtube.my_channel(service)
    print(f"チャンネル: {channel['title']} ({channel['handle']})")
    print(f"タイトル: {post['title']}({len(post['title'])} 文字)")
    print(f"概要欄: {len(post['description'])} 文字({len(post['description'].encode('utf-8'))} バイト)/ タグ: {len(post['tags'])} 個")
    print(f"動画: {video.name} ({video.stat().st_size / 1e6:.0f} MB) / サムネイル: {thumb.name if thumb.exists() else 'なし'}")
    if args.dry_run:
        print("(dry-run: アップロードしていない)")
        return
    result = youtube.upload_video(service, video, post["title"], post["description"], post["tags"],
                                  thumbnail=thumb if thumb.exists() else None, progress=lambda f: print(f"  {f * 100:.0f}%", flush=True))
    ids[key] = result["id"]
    IDS.write_text(json.dumps(ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"アップロード完了: {result['url']}  公開設定: {result['privacy']}  サムネイル: {'設定済み' if result['thumbnail'] else '未設定'}")
    if "thumbnail_error" in result:
        print(f"  サムネイルの設定に失敗: {result['thumbnail_error']}")
    print(f"  確認・公開: https://studio.youtube.com/video/{result['id']}/edit")


if __name__ == "__main__":
    main()
