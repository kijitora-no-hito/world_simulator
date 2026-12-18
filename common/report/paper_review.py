"""論文風のドキュメントの原稿(paper/paper.html)から、レビュー用の Markdown を書き出す。

    python -m common.report.paper_review themes/003_ai-dev-team/paper/paper.html

原稿の隣に review.md ができる。段落・式・図・表・参考文献ごとに番号と「コメント:」の行が付く。
コメントは書き出し直しても残る(段落の文、図と表は説明文で覚える)。原稿が変わって行き先が無くなったコメントは、
末尾の「原稿から消えた箇所へのコメント」に移す。review.md の本文を書き換えても PDF には反映されない。
"""

from __future__ import annotations

import argparse
import html as htmllib
import re
from pathlib import Path

_BLOCK = re.compile(r"<(h1|h2|h3|p|div|figure|table|ol|ul)\b([^>]*)>(.*?)</\1>", re.S)
_ID = re.compile(r"^\*\*\[(.+?)\]\*\* ?(.*)$")
ORPHANS = "## 原稿から消えた箇所へのコメント"
OVERALL = "## 全体へのコメント"
OVERALL_HINT = "(構成、長さ、言い回し、図表の選び方、結論の強さなど、全体について自由に)"


def _roman(n: int) -> str:
    out = ""
    for value, sym in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= value:
            out, n = out + sym, n - value
    return out


def _inline(text: str, br: str = " ") -> str:
    """段落の中の HTML を、1 行の Markdown にする(斜体は *、上付き・下付きは HTML のまま)。"""
    s = re.sub(r"<br\s*/?>", "\x00", text)
    s = re.sub(r"<i\b[^>]*>(.*?)</i>", r"*\1*", s, flags=re.S)
    s = re.sub(r"<b\b[^>]*>(.*?)</b>", r"**\1**", s, flags=re.S)
    s = re.sub(r"<code\b[^>]*>(.*?)</code>", r"`\1`", s, flags=re.S)
    s = re.sub(r"</?(?!su[bp]\b)[a-z][^>]*>", "", s)
    s = htmllib.unescape(s.replace("&emsp;", "  ").replace("&lt;", "&amp;lt;"))
    return re.sub(r"\s+", " ", s).strip().replace("\x00", br)


def _table(body: str) -> list[str]:
    rows = []
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", body, re.S):
        cells = []
        for attrs, cell in re.findall(r"<t[hd]\b([^>]*)>(.*?)</t[hd]>", tr, re.S):
            span = re.search(r'colspan="(\d+)"', attrs)
            cells += [_inline(cell, "<br>").replace("|", "\\|")] + [""] * (int(span.group(1)) - 1 if span else 0)
        rows.append(cells)
    if not rows:
        return []
    width = max(len(r) for r in rows)
    lines = ["| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows]
    return [lines[0], "|" + "---|" * width] + lines[1:]


def parse_blocks(source: str) -> list[dict]:
    """原稿を、見出しとレビューの単位(段落・式・図・表・文献)の並びにする。

    見出しは {"heading": Markdown の行}、それ以外は {"id": 番号, "text": 1 行目(コメントを覚える鍵), "extra": 続きの行}。
    """
    out: list[dict] = []
    sec = sub = par = fig = tab = 0
    in_sec = False

    def add(ident: str, text: str, extra: list[str] | None = None) -> None:
        out.append({"id": ident, "text": text, "extra": extra or []})

    for m in _BLOCK.finditer(source):
        tag, attrs, body = m.groups()
        cls = (re.search(r'class="([^"]*)"', attrs) or [None, ""])[1].split()
        if tag == "h1":
            add("題名", _inline(body))
        elif tag == "h2":
            in_sec, sub, par = True, 0, 0
            if "nonum" in cls:
                out.append({"heading": f"## {_inline(body)}"})
            else:
                sec += 1
                out.append({"heading": f"## {_roman(sec)}. {_inline(body)}"})
        elif tag == "h3":
            sub, par = sub + 1, 0
            out.append({"heading": f"### {chr(64 + sub)}. {_inline(body)}"})
        elif tag == "figure":
            fig += 1
            cap = re.search(r"<figcaption\b[^>]*>(.*?)</figcaption>", body, re.S)
            src = re.search(r'<img[^>]*\ssrc="([^"]+)"', body)
            add(f"図 {fig}", _inline(cap.group(1)) if cap else "", [f"![図 {fig}]({src.group(1)})"] if src else [])
        elif tag == "table":
            tab += 1
            cap = re.search(r"<caption\b[^>]*>(.*?)</caption>", body, re.S)
            add(f"表 {_roman(tab)}", _inline(cap.group(1)) if cap else "", _table(body))
        elif tag in ("ol", "ul"):
            for n, li in enumerate(re.findall(r"<li\b[^>]*>(.*?)</li>", body, re.S), 1):
                add(f"文献 {n}" if "refs" in cls else f"箇条 {n}", _inline(li))
        elif "eq" in cls:
            spans = re.findall(r"<span\b[^>]*>(.*?)</span>", body, re.S)
            num = _inline(spans[-1]) if len(spans) > 1 else ""
            add(f"式 {num}".strip(), _inline(" ".join(spans[:-1]) if len(spans) > 1 else body))
        else:
            name = next((label for key, label in (("conf", "学会名"), ("author", "著者"), ("affil", "所属"), ("abstract", "概要"), ("keywords", "キーワード"),
                                                   ("note", "注記")) if key in cls), None)
            if name is None:
                par += 1
                head = (_roman(sec) if in_sec and sec else "前付") + (f"-{chr(64 + sub)}" if sub else "")
                name = f"{head}-{par}"
            add(name, _inline(body, " / "))
    return out


def read_comments(text: str) -> tuple[dict[str, str], str]:
    """既存のレビュー用 Markdown から、コメント(鍵は各単位の 1 行目)と全体へのコメントを読む。"""
    comments: dict[str, str] = {}
    lines = text.splitlines()
    key, i = None, 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(OVERALL):
            overall = "\n".join(lines[i + 1:]).strip()
            return comments, "" if overall == OVERALL_HINT else overall
        m = _ID.match(line)
        if m:
            key = m.group(2).strip()
        elif line.startswith("コメント:") and key is not None:
            body = [line.split(":", 1)[1].strip()]
            while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith(("#", "**[")):
                i += 1
                body.append(lines[i].rstrip())
            comment = "\n".join(body).strip()
            if comment:
                comments[key] = comment
            key = None
        i += 1
    return comments, ""


def to_review_md(source: str, old: str = "", command: str = "python -m common.report.paper_review <paper.html>") -> str:
    """原稿(HTML の断片)をレビュー用の Markdown にする。old(前回の Markdown)のコメントは引き継ぐ。"""
    comments, overall = read_comments(old)
    blocks = parse_blocks(source)
    title = next((b["text"] for b in blocks if b.get("id") == "題名"), "paper")
    md = [f"# レビュー用: {title}", "",
          f"`{command}` が原稿(`paper.html`)から書き出したもの。", "",
          "**レビューの書き方**: 各段落・式・図・表・文献の下の「コメント:」の行と、末尾の「全体へのコメント」に書き込む。",
          "コメントは書き出し直しても残る。本文を直接書き換えても PDF には反映されない(書き出し直すと元に戻る)。",
          "`[II-A-1]` のような番号は、節・小節・段落の順番。", ""]
    used = set()
    for b in blocks:
        if "heading" in b:
            md += [b["heading"], ""]
            continue
        used.add(b["text"])
        md += [f"**[{b['id']}]** {b['text']}", ""]
        if b["extra"]:
            md += b["extra"] + [""]
        md += [f"コメント: {comments.get(b['text'], '')}", ""]
    orphans = [(k, c) for k, c in comments.items() if k not in used]
    if orphans:
        md += [ORPHANS, "", "原稿を直したので、元の箇所が無くなったコメント。用が済んだらコメントを消すと、次の書き出しでこの欄から消える。", ""]
        for k, c in orphans:
            md += [f"**[旧]** {k}", "", f"コメント: {c}", ""]
    md += [OVERALL, "", overall or OVERALL_HINT, ""]
    return "\n".join(md)


def write_review(source_path: Path, review_path: Path | None = None) -> Path:
    """原稿の隣(既定は review.md。paper_2.html なら review_2.md)にレビュー用の Markdown を書き出す。既存のコメントは引き継ぐ。"""
    source_path = Path(source_path)
    review_path = Path(review_path) if review_path else source_path.with_name(source_path.stem.replace("paper", "review", 1) + ".md")
    old = review_path.read_text(encoding="utf-8") if review_path.exists() else ""
    command = f"python -m common.report.paper_review {source_path.as_posix()}"
    review_path.write_text(to_review_md(source_path.read_text(encoding="utf-8"), old, command), encoding="utf-8")
    return review_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, nargs="+", help="原稿(HTML の断片)。複数可")
    args = ap.parse_args()
    for source in args.source:
        print(write_review(source))


if __name__ == "__main__":
    main()
