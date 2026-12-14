"""リモートでレビューするためのページ(HTML 1 枚)を作る。

    python review_page.py     # outputs/review.html

台本(script.md / script_digest.md / script_short.md)を読み、動画プレーヤーと台本の表を並べる。
時刻を押すと動画がその位置へ飛ぶ。動画の URL は outputs/review_assets.json(版の名前 → URL)から読む。
ページは非公開の Artifact として公開し、コメントはその画面のコメント機能で付ける。
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
EDITIONS = [("full", "フル版", "script.md"), ("digest", "ダイジェスト版", "script_digest.md"), ("short", "縦型ショート", "script_short.md")]

STYLE = """
/* レイアウト: 上に使い方、版の切り替え、左に動画(追従)、右に台本の表。狭い画面では縦に積む */
:root { --bg:#f6f7f4; --panel:#ffffff; --fg:#1d2420; --muted:#5f6b64; --line:#d9ded8; --accent:#2f7d4f; --accent-fg:#ffffff; --mark:#fff3c4; --time:#1f5f8a;
  --font: "Hiragino Sans", "Yu Gothic UI", "Meiryo", "Noto Sans JP", system-ui, sans-serif; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#161b18; --panel:#1f2622; --fg:#e9eee9; --muted:#9aa79f; --line:#333d37; --accent:#6fd39a; --accent-fg:#0f1a14; --mark:#4a4320; --time:#8cc8f0; color-scheme: dark } }
:root[data-theme="dark"] { --bg:#161b18; --panel:#1f2622; --fg:#e9eee9; --muted:#9aa79f; --line:#333d37; --accent:#6fd39a; --accent-fg:#0f1a14; --mark:#4a4320; --time:#8cc8f0; color-scheme: dark }
body { background: var(--bg); color: var(--fg); font-family: var(--font); font-size: 15px; line-height: 1.7; }
.wrap { max-width: 1180px; margin: 0 auto; padding-block: 20px 60px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size: 1.5rem; margin: 0 0 4px; text-wrap: balance; }
h2 { font-size: 1.05rem; margin: 0 0 6px; text-wrap: balance; }
.lead { color: var(--muted); margin: 0 0 16px; }
.how { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; margin-bottom: 18px; }
.how ol { margin: 6px 0 0; padding-left: 1.3em; }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.tabs button { font: inherit; padding: 6px 14px; border-radius: 999px; border: 1px solid var(--line); background: var(--panel); color: var(--fg); cursor: pointer; }
.tabs button[aria-selected="true"] { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); font-weight: 700; }
.tabs button:focus-visible, .t:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.edition { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 20px; align-items: start; }
.edition.short { grid-template-columns: minmax(0, 3fr) minmax(0, 8fr); }
.player { position: sticky; top: calc(env(safe-area-inset-top, 0px) + 8px); min-width: 0; }
.player video { width: 100%; max-height: 78vh; background: #000; border-radius: 8px; display: block; }
.meta { color: var(--muted); font-size: 0.85rem; margin: 6px 0 0; }
.script { min-width: 0; display: flex; flex-direction: column; gap: 14px; }
.scene { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.note { color: var(--muted); font-size: 0.88rem; margin: 0 0 8px; }
.kept { background: var(--mark); border-radius: 4px; padding: 2px 6px; font-size: 0.88rem; margin: 0 0 8px; }
.rows { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
td { border-top: 1px solid var(--line); padding: 6px 6px; vertical-align: top; }
td.n { color: var(--muted); white-space: nowrap; font-variant-numeric: tabular-nums; }
.t { font: inherit; font-variant-numeric: tabular-nums; color: var(--time); background: none; border: 0; padding: 0; cursor: pointer; text-decoration: underline; white-space: nowrap; }
td.telop { color: var(--muted); min-width: 7em; }
@media (max-width: 760px) { .edition, .edition.short { grid-template-columns: minmax(0, 1fr); } .player { position: static; } .edition.short .player video { max-height: 60vh; width: auto; max-width: 100%; margin: 0 auto; } }
"""

SCRIPT = """
const tabs = document.querySelectorAll('.tabs button');
function show(key) {
  tabs.forEach(b => b.setAttribute('aria-selected', b.dataset.key === key ? 'true' : 'false'));
  document.querySelectorAll('.edition').forEach(e => { e.hidden = e.dataset.key !== key; if (e.hidden) { const v = e.querySelector('video'); if (v) v.pause(); } });
  try { localStorage.setItem('review-tab', key); } catch (e) {}
}
tabs.forEach(b => b.addEventListener('click', () => show(b.dataset.key)));
document.querySelectorAll('.t').forEach(b => b.addEventListener('click', () => {
  const v = b.closest('.edition').querySelector('video');
  if (v) { v.currentTime = parseFloat(b.dataset.s); v.play().catch(() => {}); }
}));
let first = 'full';
try { first = localStorage.getItem('review-tab') || 'full'; } catch (e) {}
show(document.querySelector('.tabs button[data-key="' + first + '"]') ? first : 'full');
"""


def seconds(mmss: str) -> float:
    m, s = mmss.split(":")
    return int(m) * 60 + float(s)


def parse(path: Path) -> dict:
    """台本の Markdown から、長さと場面(題、時刻、映像の説明、セリフの行、既存のコメント)を取り出す。"""
    out = {"length": "", "scenes": [], "overall": ""}
    scene, in_overall = None, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("- 長さ:"):
            out["length"] = line[2:].strip()
        elif line.startswith("## 全体へのコメント"):
            in_overall = True
        elif in_overall:
            if line.strip() and not line.startswith("("):
                out["overall"] += line.strip() + " "
        elif m := re.match(r"## (\d+)\. (.+)\(([\d:.]+) 〜 ([\d:.]+)\)", line):
            scene = {"n": m.group(1), "title": m.group(2), "start": m.group(3), "end": m.group(4), "note": "", "comment": "", "rows": []}
            out["scenes"].append(scene)
        elif scene is not None and line.startswith("映像:"):
            scene["note"] = line[3:].strip()
        elif scene is not None and "へのコメント:" in line and line.startswith("場面"):
            scene["comment"] = line.split("へのコメント:", 1)[1].strip()
        elif scene is not None and line.startswith("| ") and re.match(r"\| \d+-\d+ ", line):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            scene["rows"].append({"id": c[0], "time": c[1], "telop": c[3], "voice": c[4], "comment": "|".join(c[5:]).strip()})
    return out


def build() -> str:
    urls = {}
    p = OUT / "review_assets.json"
    if p.exists():
        urls = json.loads(p.read_text(encoding="utf-8"))
    e = html.escape
    parts = ['<meta name="claude:viewport-fit-sides" content="cover">', "<title>通勤動画レビュー</title>", f"<style>{STYLE}</style>", '<div class="wrap">',
             "<h1>最強の通勤手段を考える 動画レビュー</h1>",
             '<p class="lead">フル版・ダイジェスト版・縦型ショートの第 3 稿(音量を調整。フル版とダイジェスト版にも音声が入りました)。数値はすべてシミュレーションの出力から埋めています。</p>',
             '<div class="how"><h2>コメントの付け方</h2><ol>'
             "<li>画面のコメント機能で、直したいセリフの行や場面の説明を選んでコメントを書く。</li>"
             "<li>コメントを「Claude に送る」にすると、作業中のセッションに届く。まとめて送っても、1 件ずつでもよい。</li>"
             "<li>時刻を押すと、動画がその位置から再生される。BGM・テンポなど全体への意見は、このボックスにコメントする。</li>"
             "</ol></div>",
             '<div class="tabs" role="tablist">' + "".join(f'<button type="button" role="tab" data-key="{k}" id="tab-{k}">{e(label)}</button>' for k, label, _ in EDITIONS) + "</div>"]
    for key, label, name in EDITIONS:
        path = HERE / name
        if not path.exists():
            continue
        sc = parse(path)
        video = (f'<video controls preload="metadata" playsinline src="{e(urls[key])}"></video>' if urls.get(key)
                 else '<p class="note">動画はまだ置いていません。</p>')
        parts.append(f'<section class="edition {key}" data-key="{key}"><div class="player">{video}<p class="meta">{e(label)} ・ {e(sc["length"])}</p></div><div class="script">')
        for s in sc["scenes"]:
            parts.append(f'<div class="scene"><h2>{e(s["n"])}. {e(s["title"])} <button type="button" class="t" data-s="{seconds(s["start"])}">{e(s["start"])}</button> 〜 {e(s["end"])}</h2>'
                         f'<p class="note">映像: {e(s["note"])}</p>')
            if s["comment"]:
                parts.append(f'<p class="kept">台本に書かれたコメント: {e(s["comment"])}</p>')
            parts.append('<div class="rows"><table>')
            for r in s["rows"]:
                kept = f'<div class="kept">コメント: {e(r["comment"])}</div>' if r["comment"] else ""
                parts.append(f'<tr><td class="n">{e(r["id"])}</td><td><button type="button" class="t" data-s="{seconds(r["time"])}">{e(r["time"])}</button></td>'
                             f'<td class="telop">{e(r["telop"])}</td><td>{e(r["voice"])}{kept}</td></tr>')
            parts.append("</table></div></div>")
        if sc["overall"]:
            parts.append(f'<div class="scene"><h2>全体へのコメント(台本より)</h2><p>{e(sc["overall"])}</p></div>')
        parts.append("</div></section>")
    parts += ["</div>", f"<script>{SCRIPT}</script>"]
    return "\n".join(parts)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "review.html").write_text(build(), encoding="utf-8")
    print(OUT / "review.html")
