"""論文風のドキュメント(A4・二段組み、IEEE の会議論文の書式を模したもの)を HTML から PDF にする。

    python -m common.report.paper themes/003_ai-dev-team/paper/paper.html

原稿は HTML の断片で書く(テーマの paper/paper.html)。使う要素:

    <p class="conf">学会名・講演番号(1 ページ目の上の余白に小さく出す。無くてもよい)</p>
    <h1>題名</h1>
    <p class="author">著者</p>  <p class="affil">所属など</p>
    <div class="abstract">概要</div>  <div class="keywords">キーワード</div>
    <h2>節</h2>  <h3>小節</h3>  <p>本文</p>
    <figure><img src="../outputs/fig.png"><figcaption>説明</figcaption></figure>   (class="wide" で二段ぶち抜き)
    <table><caption>題</caption>…</table>                                         (class="wide" で二段ぶち抜き)
    <div class="eq">式<span>(1)</span></div>
    <h2 class="nonum">参考文献</h2>  <ol class="refs"><li>…</li></ol>

節・図・表・文献の番号は自動的に振る(節は I, II, …、小節は A, B, …、表は I, II, …)。
画像は原稿のファイルからの相対パスで書き、HTML に埋め込む(PDF だけで完結する)。

ページへの割り付けは、HTML に埋め込むスクリプト(paper_layout.js)がブラウザの中で行う。左の段を下まで埋めてから
右の段へ進み、二段ぶち抜きの図表はページの上に置き、各ページの下にページ番号を入れる。
(CSS の段組みは、二段ぶち抜きの図表の前後でページに空白ができるので使わない。)
PDF 化には Chrome か Edge のヘッドレスモードを使う。IEEE の公式テンプレートではない。
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CSS = """
@page { size: A4; margin: 0; }
* { box-sizing: border-box; }
html { font-size: 9.2pt; }
body { margin: 0; font-family: "Times New Roman", "Yu Mincho", "YuMincho", "BIZ UDMincho", "MS Mincho", serif; line-height: 1.5; color: #000;
       text-align: justify; }
.page { width: 210mm; height: 296.5mm; padding: 19mm 15mm 10mm; display: flex; flex-direction: column; overflow: hidden; break-after: page; background: #fff; position: relative; }
.page:last-child { break-after: auto; }
.top { flex: none; }
.cols { flex: 1 1 0; min-height: 0; display: flex; gap: 6mm; }
.col { flex: 1 1 0; min-width: 0; height: 100%; overflow: hidden; }
.foot { flex: none; height: 12mm; padding-top: 5.5mm; text-align: center; font-size: 9pt; line-height: 1; }
#src { width: 87mm; }
.probe { height: 3.4em; }
.front { text-align: center; margin-bottom: 5mm; }
.conf { position: absolute; top: 9mm; left: 15mm; right: 15mm; font-size: 8.5pt; margin: 0; text-indent: 0; text-align: left; letter-spacing: 0.04em; }
h1 { font-size: 21pt; font-weight: normal; line-height: 1.3; margin: 0 0 4mm; }
.author { font-size: 11.5pt; margin: 0; }
.affil { font-size: 9pt; margin: 1mm 0 0; }
.abstract, .keywords { font-weight: bold; font-size: 8.8pt; margin: 0 0 1.5mm; text-indent: 1em; }
.abstract::before { content: "概要—"; font-style: italic; }
.keywords::before { content: "キーワード—"; font-style: italic; }
h2 { font-size: 9.6pt; font-weight: normal; text-align: center; margin: 4mm 0 1.5mm; letter-spacing: 0.06em; }
h3 { font-size: 9.2pt; font-weight: normal; font-style: italic; margin: 2.5mm 0 1mm; text-align: left; }
p { margin: 0; text-indent: 1em; }
ul, ol { margin: 1mm 0 1mm 0; padding-left: 1.6em; }
li { margin: 0; }
figure { margin: 3mm 0; text-align: center; }
figure img { max-width: 100%; }
figcaption { font-size: 8pt; text-align: left; line-height: 1.35; margin-top: 1mm; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0; font-size: 7.8pt; line-height: 1.3; text-align: left; }
caption { font-size: 8pt; text-align: center; margin-bottom: 1mm; caption-side: top; }
caption .num { display: block; }
th, td { padding: 0.6mm 1mm; vertical-align: top; }
thead th { border-top: 0.9pt solid #000; border-bottom: 0.5pt solid #000; font-weight: bold; }
tbody tr:last-child td { border-bottom: 0.9pt solid #000; }
td.n, th.n { text-align: right; white-space: nowrap; }
.top figure, .top table { margin: 0 0 4mm; }
figure.wide img { max-width: 80%; }
figure.small img { max-width: 72%; }
.col > :first-child { margin-top: 0; }
.eq { display: flex; justify-content: center; align-items: center; margin: 1.5mm 0; font-family: "Times New Roman", "Cambria Math", serif; font-size: 10pt; text-align: center; position: relative; }
.eq span:last-child { position: absolute; right: 0; }
.eq i, p i.v, td i.v { font-style: italic; }
.note { font-size: 7.6pt; line-height: 1.35; border-top: 0.5pt solid #000; margin-top: 3mm; padding-top: 1mm; text-indent: 0; }
ol.refs { font-size: 7.8pt; line-height: 1.35; list-style: none; padding-left: 0; text-align: left; }
ol.refs li { padding-left: 2.2em; text-indent: -2.2em; overflow-wrap: anywhere; }
ol.refs .num { display: inline-block; width: 2.2em; text-indent: 0; }
code { font-family: Consolas, monospace; font-size: 0.9em; }
sub, sup { line-height: 0; }
.cont-head { text-align-last: justify; }
.cont-tail { text-indent: 0; }
.cont-tail::before { content: none; }
.note.cont-tail { border-top: none; margin-top: 0; padding-top: 0; }
@media screen { body { background: #777; } .page { margin: 6mm auto; } }
"""

BROWSERS = ("chrome", "msedge", "chromium", "google-chrome",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")

LAYOUT_JS = Path(__file__).with_name("paper_layout.js")


def find_browser() -> str | None:
    """PDF 化に使えるブラウザ(Chrome か Edge)の場所。無ければ None。"""
    for name in BROWSERS:
        path = shutil.which(name) or (name if Path(name).is_file() else None)
        if path:
            return path
    return None


def roman(n: int) -> str:
    """ローマ数字(I, II, III, IV, …)。"""
    out = ""
    for value, sym in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= value:
            out, n = out + sym, n - value
    return out


def number(source: str) -> str:
    """節(I, II, …)・小節(A, B, …)・図(1, 2, …)・表(I, II, …)・参考文献([1], [2], …)に番号を入れる。

    class="nonum" の h2 には番号を付けない。
    """
    count = {"sec": 0, "sub": 0, "fig": 0, "tab": 0}

    def head(m: re.Match) -> str:
        tag, attrs = m.group(1), m.group(2)
        if tag == "h2":
            count["sub"] = 0
            if "nonum" in attrs:
                return m.group(0)
            count["sec"] += 1
            label = f"{roman(count['sec'])}.&ensp;"
        elif tag == "h3":
            count["sub"] += 1
            label = f"{chr(64 + count['sub'])}.&ensp;"
        elif tag == "figcaption":
            count["fig"] += 1
            label = f"図 {count['fig']}.&ensp;"
        else:
            count["tab"] += 1
            label = f"表 {roman(count['tab'])}"
        return f'{m.group(0)}<span class="num">{label}</span>'

    def refs(m: re.Match) -> str:
        n = iter(range(1, 10000))
        return re.sub(r"<li\b[^>]*>", lambda li: f'{li.group(0)}<span class="num">[{next(n)}]</span>', m.group(0))

    out = re.sub(r"<(h2|h3|figcaption|caption)\b([^>]*)>", head, source)
    return re.sub(r'<ol\b[^>]*class="[^"]*\brefs\b[^"]*"[^>]*>.*?</ol>', refs, out, flags=re.S)


def _embed_images(html: str, base: Path) -> str:
    """<img src="相対パス"> を data URI に置き換える。ファイルが無ければ FileNotFoundError。"""
    def repl(m: re.Match) -> str:
        src = m.group(2)
        if src.startswith(("data:", "http:", "https:")):
            return m.group(0)
        path = (base / src).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"図が無い: {path}(先にテーマの run.py を実行する)")
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        return f'{m.group(1)}data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}{m.group(3)}'
    return re.sub(r'(<img[^>]*\ssrc=")([^"]+)(")', repl, html)


def build_html(source: str, base: Path) -> str:
    """原稿(HTML の断片)を、書式つきの 1 つの HTML 文書にする。

    題名・著者・所属(概要か最初の h2 より前にある h1 と p.author・p.affil)は 1 ページ目の上に二段ぶち抜きで置き、
    残りを二段組みにする。ページへの割り付けは、埋め込んだスクリプトがブラウザの中で行う。
    """
    m = re.search(r"<div class=\"abstract\"|<h2", source)
    cut = m.start() if m else 0
    front, body = source[:cut], number(source[cut:])
    t = re.search(r"<h1[^>]*>(.*?)</h1>", front, re.S)
    title = re.sub(r"<[^>]+>", "", t.group(1)).strip() if t else "paper"
    return ('<!doctype html>\n<html lang="ja"><head><meta charset="utf-8">'
            f"<title>{title}</title><style>{CSS}</style></head><body>"
            f'<div class="front">{_embed_images(front, base)}</div><div id="src">{_embed_images(body, base)}</div><div id="pages"></div>'
            f"<script>{LAYOUT_JS.read_text(encoding='utf-8')}</script></body></html>\n")


def html_to_pdf(html_path: Path, pdf_path: Path, browser: str | None = None) -> Path:
    """HTML を PDF にする(ヘッドレスのブラウザで印刷)。ブラウザが無ければ RuntimeError。"""
    browser = browser or find_browser()
    if not browser:
        raise RuntimeError("Chrome か Edge が見つからない。HTML をブラウザで開いて PDF に印刷する")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", "--virtual-time-budget=20000",
                        f"--print-to-pdf={pdf_path.resolve()}", html_path.resolve().as_uri()], check=True, capture_output=True, timeout=180)
    if not pdf_path.is_file():
        raise RuntimeError(f"PDF が作られなかった: {pdf_path}")
    return pdf_path


def build(source_path: Path, out_dir: Path | None = None, name: str = "paper", pdf: bool = True) -> Path:
    """原稿から HTML と PDF を作り、PDF(pdf=False なら HTML)の場所を返す。出力先の既定は、原稿の隣の ../outputs。"""
    source_path = Path(source_path)
    out_dir = Path(out_dir) if out_dir else source_path.parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"{name}.html"
    html_path.write_text(build_html(source_path.read_text(encoding="utf-8"), source_path.parent), encoding="utf-8")
    return html_to_pdf(html_path, out_dir / f"{name}.pdf") if pdf else html_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="原稿(HTML の断片)")
    ap.add_argument("--out", type=Path, help="出力先のフォルダ(既定は 原稿の隣の ../outputs)")
    ap.add_argument("--name", default="paper", help="出力ファイルの名前(拡張子なし)")
    ap.add_argument("--html-only", action="store_true", help="PDF を作らない")
    args = ap.parse_args()
    print(build(args.source, args.out, args.name, pdf=not args.html_only))


if __name__ == "__main__":
    main()
