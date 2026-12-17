"""common.report.paper_review のテスト。"""

from common.report import paper_review as pr

SRC = ('<h1>題名<br>副題</h1><p class="author">著者</p><div class="abstract">概要の文</div>'
       '<h2>はじめに</h2><p>最初の段落 <i>x</i><sub>1</sub></p><p>次の段落</p>'
       '<h2>モデル</h2><h3>式</h3><p>式の説明</p><div class="eq"><span><i>y</i> = 2<i>x</i></span><span>(1)</span></div>'
       '<figure class="wide"><img src="../outputs/a.png"><figcaption>図の説明</figcaption></figure>'
       '<table><caption>表の題</caption><thead><tr><th>名</th><th class="n">値<br>単位</th></tr></thead>'
       '<tbody><tr><td>a|b</td><td class="n">1</td></tr><tr><td class="n" colspan="2">計</td></tr></tbody></table>'
       '<h2 class="nonum">参考文献</h2><ol class="refs"><li>文献その 1</li><li>文献その 2</li></ol><p class="note">注記の文</p>')


def test_blocks_are_numbered():
    md = pr.to_review_md(SRC)
    assert "# レビュー用: 題名 副題" in md
    assert "**[概要]** 概要の文" in md
    assert "## I. はじめに" in md and "## II. モデル" in md and "### A. 式" in md and "## 参考文献" in md
    assert "**[I-1]** 最初の段落 *x*<sub>1</sub>" in md and "**[I-2]** 次の段落" in md
    assert "**[II-A-1]** 式の説明" in md
    assert "**[式 (1)]** *y* = 2*x*" in md
    assert "**[図 1]** 図の説明" in md and "![図 1](../outputs/a.png)" in md
    assert "**[表 I]** 表の題" in md
    assert "| 名 | 値<br>単位 |\n|---|---|\n| a\\|b | 1 |\n| 計 |  |" in md
    assert "**[文献 2]** 文献その 2" in md and "**[注記]** 注記の文" in md
    assert md.count("コメント: ") == md.count("**[")


def test_comments_survive_a_rewrite():
    md = pr.to_review_md(SRC)
    md = md.replace("**[I-2]** 次の段落\n\nコメント: ", "**[I-2]** 次の段落\n\nコメント: ここは短く\n二行目")
    md = md.replace("**[表 I]** 表の題", "**[表 I]** 表の題", 1).replace(pr.OVERALL_HINT, "全体は良い")
    md = md.replace("| 計 |  |\n\nコメント: ", "| 計 |  |\n\nコメント: 単位を書く")
    again = pr.to_review_md(SRC.replace("<p>最初の段落", "<p>前に足した段落</p><p>最初の段落"), md)
    assert "**[I-3]** 次の段落\n\nコメント: ここは短く\n二行目\n" in again
    assert "コメント: 単位を書く" in again and again.rstrip().endswith("全体は良い")
    assert pr.ORPHANS not in again
    assert pr.to_review_md(SRC, pr.to_review_md(SRC)) == pr.to_review_md(SRC)


def test_comment_on_a_removed_paragraph_is_kept():
    md = pr.to_review_md(SRC).replace("**[I-2]** 次の段落\n\nコメント: ", "**[I-2]** 次の段落\n\nコメント: 要らない")
    again = pr.to_review_md(SRC.replace("<p>次の段落</p>", ""), md)
    assert pr.ORPHANS in again and "**[旧]** 次の段落\n\nコメント: 要らない" in again
    assert pr.to_review_md(SRC.replace("<p>次の段落</p>", ""), again) == again
