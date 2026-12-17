"""common.report.paper のテスト。"""

import base64

import pytest

from common.report import paper

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")
SRC = ('<h1>題名 <b>A</b></h1><p class="author">著者</p><div class="abstract">概要</div><h2>はじめに</h2><p>本文</p>'
       '<figure><img src="fig.png"><figcaption>図</figcaption></figure>')


def test_build_html_splits_front_and_embeds_images(tmp_path):
    (tmp_path / "fig.png").write_bytes(PNG)
    html = paper.build_html(SRC, tmp_path)
    assert "<title>題名 A</title>" in html
    front, body = html.split('<div id="src">')
    assert "<h1>" in front and 'class="author"' in front
    assert 'class="abstract"' in body and "<h2>" in body
    assert 'src="data:image/png;base64,' in body and "fig.png" not in body
    assert '<div id="pages"></div><script>' in body and "function layout()" in body


def test_number_sections_figures_tables_refs():
    src = ('<h2>一</h2><h3>a</h3><h3>b</h3><h2>二</h2><h3>c</h3><figure><figcaption>図</figcaption></figure>'
           '<table><caption>表</caption></table><table class="wide"><caption>表2</caption></table>'
           '<h2 class="nonum">参考文献</h2><ol class="refs"><li>x</li><li>y</li></ol>')
    out = paper.number(src)
    assert '<h2><span class="num">I.&ensp;</span>一' in out and '<h2><span class="num">II.&ensp;</span>二' in out
    assert '<h3><span class="num">B.&ensp;</span>b' in out and '<h3><span class="num">A.&ensp;</span>c' in out
    assert '<figcaption><span class="num">図 1.&ensp;</span>図' in out
    assert '<caption><span class="num">表 I</span>表<' in out and '<caption><span class="num">表 II</span>表2' in out
    assert '<h2 class="nonum">参考文献' in out
    assert '<li><span class="num">[1]</span>x</li><li><span class="num">[2]</span>y</li>' in out


def test_missing_image_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        paper.build_html(SRC, tmp_path)


def test_build_writes_html(tmp_path):
    src = tmp_path / "paper" / "paper.html"
    src.parent.mkdir()
    (src.parent / "fig.png").write_bytes(PNG)
    src.write_text(SRC, encoding="utf-8")
    out = paper.build(src, pdf=False)
    assert out == tmp_path / "outputs" / "paper.html" and out.is_file()


@pytest.mark.skipif(paper.find_browser() is None, reason="Chrome か Edge が無い")
def test_pdf_is_created(tmp_path):
    src = tmp_path / "paper" / "paper.html"
    src.parent.mkdir()
    (src.parent / "fig.png").write_bytes(PNG)
    src.write_text(SRC, encoding="utf-8")
    out = paper.build(src)
    assert out.read_bytes()[:5] == b"%PDF-"
