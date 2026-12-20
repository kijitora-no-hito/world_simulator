"""テーマ003の動画を YouTube に非公開でアップロードする。

    python upload_youtube.py --edition part1 --dry-run   # 何を送るか表示するだけ
    python upload_youtube.py --edition part1             # 前編をアップロード(非公開)
    python upload_youtube.py --edition part2 / extra     # 後編 / 番外編
    python upload_youtube.py --edition short1 / short2 / shortx   # 縦型ショート(前編・後編・番外編)
    python upload_youtube.py --update                    # 登録済みの動画の概要欄を、リンク入りのものに書き換える

タイトル・概要欄・タグは youtube.md から読む。概要欄の {前編}・{後編}・{番外編} は、登録済みの動画の URL に置き換える
(未登録なら「(準備中)」。3 本とも登録してから --update で書き換える)。登録した動画の ID は youtube_ids.json に書く。
公開への切り替えは YouTube Studio で行う。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.video import youtube

HERE = Path(__file__).resolve().parent
IDS = HERE / "youtube_ids.json"
EDITIONS = {
    "part1": {"section": "前編", "video": "outputs/ai_dev_team_1.mp4", "thumbnail": "outputs/thumbnail_1.png"},
    "part2": {"section": "後編", "video": "outputs/ai_dev_team_2.mp4", "thumbnail": "outputs/thumbnail_2.png"},
    "extra": {"section": "番外編", "video": "outputs/ai_dev_team_x.mp4", "thumbnail": "outputs/thumbnail_x.png"},
    "short1": {"section": "前編のショート", "video": "outputs/ai_dev_team_short1.mp4", "thumbnail": "outputs/thumbnail_short1.png", "tags": "前編"},
    "short2": {"section": "後編のショート", "video": "outputs/ai_dev_team_short2.mp4", "thumbnail": "outputs/thumbnail_short2.png", "tags": "後編"},
    "shortx": {"section": "番外編のショート", "video": "outputs/ai_dev_team_shortx.mp4", "thumbnail": "outputs/thumbnail_shortx.png", "tags": "番外編"},
}
LINKS = {"{前編}": "part1", "{後編}": "part2", "{番外編}": "extra"}


def load_ids() -> dict:
    return json.loads(IDS.read_text(encoding="utf-8")) if IDS.exists() else {}


def post_text(edition: str, ids: dict) -> dict:
    """youtube.md の節を読み、ほかの動画へのリンクを埋める。"""
    ed = EDITIONS[edition]
    post = youtube.parse_post_text(HERE / "youtube.md", ed["section"], fallback_section=ed.get("tags"))
    for mark, key in LINKS.items():
        post["description"] = post["description"].replace(mark, f"https://youtu.be/{ids[key]}" if key in ids else "(準備中)")
    if "★" in post["description"] or "★" in post["title"]:
        raise SystemExit("youtube.md に未記入の箇所(★)が残っている。埋めるか行を消してから実行する")
    return post


def update_all() -> None:
    """登録済みの動画の概要欄を書き換える(題名・タグ・公開設定はそのまま)。初回はブラウザで許可が要る。"""
    ids = load_ids()
    service = youtube.get_service(token_path=youtube.SECRETS / "youtube_token_edit.json", scopes=youtube.EDIT_SCOPES)
    for edition, vid in ids.items():
        youtube.update_description(service, vid, post_text(edition, ids)["description"])
        print(f"概要欄を書き換えた: {edition} https://youtu.be/{vid}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edition", choices=list(EDITIONS))
    ap.add_argument("--dry-run", action="store_true", help="アップロードせず、送る内容とチャンネルを表示する")
    ap.add_argument("--update", action="store_true", help="登録済みの動画の概要欄を書き換える")
    ap.add_argument("--again", action="store_true", help="登録済みの版を、もう一度アップロードする(新しい動画になる)")
    args = ap.parse_args()
    if args.update:
        update_all()
        return
    if not args.edition:
        ap.error("--edition か --update を指定する")
    ed, ids = EDITIONS[args.edition], load_ids()
    if args.edition in ids and not (args.again or args.dry_run):
        raise SystemExit(f"登録済み: https://youtu.be/{ids[args.edition]}(もう一度上げるなら --again)")
    post = post_text(args.edition, ids)
    video, thumb = HERE / ed["video"], HERE / ed["thumbnail"]
    if not video.exists():
        raise SystemExit(f"動画が無い: {video}")
    service = youtube.get_service()
    channel = youtube.my_channel(service)
    print(f"チャンネル: {channel['title']} ({channel['handle']})")
    print(f"タイトル: {post['title']}")
    print(f"概要欄: {len(post['description'])} 文字({len(post['description'].encode('utf-8'))} バイト)/ タグ: {len(post['tags'])} 個 / 準備中のリンク: {post['description'].count('(準備中)')}")
    print(f"動画: {video.name} ({video.stat().st_size / 1e6:.0f} MB) / サムネイル: {thumb.name if thumb.exists() else 'なし'}")
    if args.dry_run:
        print("(dry-run: アップロードしていない)")
        return
    result = youtube.upload_video(service, video, post["title"], post["description"], post["tags"],
                                  thumbnail=thumb if thumb.exists() else None, progress=lambda f: print(f"  {f * 100:.0f}%", flush=True))
    ids[args.edition] = result["id"]
    IDS.write_text(json.dumps(ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"アップロード完了: {result['url']}  公開設定: {result['privacy']}  サムネイル: {'設定済み' if result['thumbnail'] else '未設定'}")
    if "thumbnail_error" in result:
        print(f"  サムネイルの設定に失敗: {result['thumbnail_error']}")
    print(f"  確認・公開: https://studio.youtube.com/video/{result['id']}/edit")


if __name__ == "__main__":
    main()
