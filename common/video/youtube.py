"""YouTube への動画アップロード(YouTube Data API v3)。

認証情報(OAuth クライアントの JSON)とトークンはリポジトリ直下の secrets/ に置く(git 管理外)。
初回はブラウザが開くので、チャンネルを持つ Google アカウントで許可する。
審査を受けていない API プロジェクトからの動画は非公開に固定されるため、常に非公開で登録し、公開は YouTube Studio で人が行う。
"""

from __future__ import annotations

import re
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly"]
EDIT_SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]   # 公開済みの動画の概要欄などを書き換えるときだけ使う(別のトークンに保存する)
SECRETS = Path(__file__).resolve().parents[2] / "secrets"


def get_service(client_json: Path = SECRETS / "youtube_client.json", token_path: Path = SECRETS / "youtube_token.json", scopes: list[str] | None = None):
    """認証して API クライアントを返す。トークンがあれば再利用し、無ければブラウザで許可を求める。

    scopes を省くとアップロードと読み取りの権限(SCOPES)。概要欄の書き換えには EDIT_SCOPES と、別の token_path を渡す。
    """
    scopes = scopes or SCOPES
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                creds = None  # 期限切れ(テスト中のアプリは 7 日)。許可し直す
        if not creds or not creds.valid:
            flow = InstalledAppFlow.from_client_secrets_file(str(client_json), scopes)
            creds = flow.run_local_server(port=0, prompt="consent", authorization_prompt_message="ブラウザで許可してください: {url}")
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=creds)


def my_channel(service) -> dict:
    """許可したアカウントのチャンネル(id, title, customUrl)。"""
    items = service.channels().list(part="snippet", mine=True).execute().get("items", [])
    if not items:
        raise RuntimeError("このアカウントには YouTube チャンネルが無い")
    sn = items[0]["snippet"]
    return {"id": items[0]["id"], "title": sn["title"], "handle": sn.get("customUrl", "")}


def upload_video(service, video: Path, title: str, description: str, tags: list[str], category_id: str = "28",
                 thumbnail: Path | None = None, language: str = "ja", progress=None) -> dict:
    """動画を非公開でアップロードし、サムネイルを設定する。戻り値: {"id", "url", "privacy", "thumbnail"}。

    category_id 28 = 科学と技術。子ども向けではない設定にする。
    """
    if len(title) > 100:
        raise ValueError("タイトルは 100 文字まで")
    if len(description.encode("utf-8")) > 5000:
        raise ValueError("概要欄は 5000 バイトまで")
    body = {
        "snippet": {"title": title, "description": description, "tags": tags, "categoryId": category_id,
                    "defaultLanguage": language, "defaultAudioLanguage": language},
        "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(str(video), chunksize=8 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    request = service.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status and progress:
            progress(status.progress())
    result = {"id": response["id"], "url": f"https://youtu.be/{response['id']}", "privacy": response["status"]["privacyStatus"], "thumbnail": False}
    if thumbnail:
        try:
            service.thumbnails().set(videoId=response["id"], media_body=MediaFileUpload(str(thumbnail))).execute()
            result["thumbnail"] = True
        except Exception as e:  # チャンネルの電話番号確認が済んでいないと失敗する
            result["thumbnail_error"] = str(e)[:300]
    return result


def parse_post_text(path: Path, section: str, fallback_section: str | None = None) -> dict:
    """投稿用テキスト(youtube.md)から、節 section のタイトル・概要欄・タグを取り出す。

    形式: 「## 節名」の下に「### タイトル」「### 概要欄」「### タグ」があり、それぞれの中身は ``` で囲む。
    タグの節にコードブロックが無ければ fallback_section のタグを使う。
    """
    text = path.read_text(encoding="utf-8")

    def block(sec, name):
        m = re.search(rf"^## {re.escape(sec)}\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
        if not m:
            raise ValueError(f"節が無い: {sec}")
        b = re.search(rf"^### {re.escape(name)}\s*$(.*?)(?=^### |\Z)", m.group(1), re.M | re.S)
        if not b:
            return None
        c = re.search(r"```\n(.*?)\n```", b.group(1), re.S)
        return c.group(1) if c else None

    tags = block(section, "タグ") or (block(fallback_section, "タグ") if fallback_section else None) or ""
    out = {"title": (block(section, "タイトル") or "").strip(), "description": block(section, "概要欄") or "",
           "tags": [t.strip() for t in tags.split(",") if t.strip()]}
    if not out["title"] or not out["description"]:
        raise ValueError(f"タイトルか概要欄が無い: {section}")
    return out


def insert_block(description: str, block: str, before: str) -> str:
    """概要欄の、before で始まる最初の行の前に block(と空行)を入れる。block の 1 行目がすでにあれば何もしない。

    before の行が無ければ ValueError。
    """
    if block.split("\n")[0] in description:
        return description
    lines = description.split("\n")
    for i, line in enumerate(lines):
        if line.startswith(before):
            return "\n".join(lines[:i] + block.rstrip("\n").split("\n") + [""] + lines[i:])
    raise ValueError(f"概要欄に「{before}」の行が無い")


def update_description(service, video_id: str, description: str) -> dict:
    """登録済みの動画の概要欄だけを書き換える(題名・タグ・公開設定はそのまま)。EDIT_SCOPES で認証した service が要る。"""
    if len(description.encode("utf-8")) > 5000:
        raise ValueError("概要欄は 5000 バイトまで")
    items = service.videos().list(part="snippet", id=video_id).execute().get("items", [])
    if not items:
        raise ValueError(f"動画が無い: {video_id}")
    old = items[0]["snippet"]
    snippet = {k: old[k] for k in ("title", "categoryId", "tags", "defaultLanguage", "defaultAudioLanguage") if k in old}
    snippet["description"] = description
    return service.videos().update(part="snippet", body={"id": video_id, "snippet": snippet}).execute()
