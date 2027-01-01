"""PLATEAU(国土交通省の 3D 都市モデル)の建物の 3D Tiles を、市区町村ごとに手元へ保存する。

配信の入口(tileset.json)からたどれるファイルをすべて保存し、手元の入口(tileset.json)を書く。
保存するのは 3D のモデル(3D Tiles)だけで、もとの CityGML は扱わない。
出典の表示が必要: 「出典：国土交通省 PLATEAU ウェブサイト」。加工した場合はその旨も書く。
配信は試験的な運用なので、描画には保存したものを使う。
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

CATALOG = "https://api.plateauview.mlit.go.jp/datacatalog/3dtiles/{spec}/tileset.json"
ATTRIBUTION = "出典：国土交通省 PLATEAU ウェブサイト(https://www.mlit.go.jp/plateau/)"
USER_AGENT = "world_simulator-geo3d/0.1"

Fetcher = Callable[[str], bytes]


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as res:
        return res.read()


def _contents(node: dict) -> list[dict]:
    """タイルの木から、中身(content)の辞書をすべて集める。"""
    out = [node[k] for k in ("content",) if k in node] + list(node.get("contents", []))
    for child in node.get("children", []):
        out += _contents(child)
    return out


def _uri(content: dict) -> str:
    return content.get("uri") or content.get("url") or ""


def mirror(url: str, folder: Path, fetch: Fetcher = _download, delay: float = 0.1, _seen: set | None = None) -> dict:
    """url の tileset.json と、そこからたどれるファイルを folder に保存する。

    相対の参照は同じ並びのまま保存する。別の場所を指す絶対の参照(入れ子の tileset.json)は、
    sub0、sub1、… のフォルダに保存して、参照を書き換える。保存済みのファイルは取り直さない。
    戻り値: {"files": 保存してあるファイルの数, "bytes": その合計, "downloaded": 今回取得した数}。
    """
    seen = set() if _seen is None else _seen
    folder.mkdir(parents=True, exist_ok=True)
    stat = {"files": 0, "bytes": 0, "downloaded": 0}

    def get(u: str, path: Path) -> bytes:
        if path.is_file():
            data = path.read_bytes()
        else:
            data = fetch(u)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            stat["downloaded"] += 1
            time.sleep(delay)
        stat["files"] += 1
        stat["bytes"] += len(data)
        return data

    raw = folder / "tileset.source.json"                # 配信のままの入口(取り直しを避けるために残す)
    tileset = json.loads(get(url, raw).decode("utf-8"))
    sub = 0
    for content in _contents(tileset["root"]):
        ref = _uri(content)
        if not ref:
            continue
        target = urllib.parse.urljoin(url, ref)
        if target in seen:
            continue
        seen.add(target)
        absolute = bool(urllib.parse.urlparse(ref).scheme)
        if urllib.parse.urlparse(target).path.endswith(".json"):        # 入れ子の tileset
            name = f"sub{sub}" if absolute else str(Path(ref).parent)
            sub += absolute
            inner = mirror(target, folder / name, fetch, delay, seen)
            for k in stat:
                stat[k] += inner[k]
            local = f"{name}/tileset.json" if name not in ("", ".") else "tileset.json"
        else:
            if absolute:
                local = f"abs{sub}/{Path(urllib.parse.urlparse(target).path).name}"
                sub += 1
            else:
                local = ref
            get(target, folder / urllib.parse.unquote(local.split("?")[0]))
        content["uri" if "uri" in content else "url"] = local
    (folder / "tileset.json").write_text(json.dumps(tileset, ensure_ascii=False), encoding="utf-8")
    return stat


def fetch_city(spec: str, cache: Path, fetch: Fetcher = _download, delay: float = 0.1) -> dict:
    """配信の指定 spec(例 "13101-bldg-lod1-latest" = 千代田区の箱型の建物)を cache/spec/ に保存する。"""
    return mirror(CATALOG.format(spec=spec), Path(cache) / spec, fetch, delay)
