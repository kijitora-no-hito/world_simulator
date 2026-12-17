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
    front, body = html.split('<div class="body">')
    assert "<h1>" in front and 'class="author"' in front
    assert 'class="abstract"' in body and "<h2>" in body
    assert 'src="data:image/png;base64,' in body and "fig.png" not in body
    assert "column-count: 2" in html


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
