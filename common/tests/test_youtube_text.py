"""common.video.youtube の、通信をしない部分のテスト。"""

import pytest

pytest.importorskip("googleapiclient")

from common.video.youtube import insert_block  # noqa: E402

DESC = "説明\n\n▼ ソースコード\nhttps://example.com/repo\n\n▼ クレジット\n音楽"
BLOCK = "▼ 論文\nhttps://example.com/paper.pdf"


def test_insert_block_before_marker():
    out = insert_block(DESC, BLOCK, "▼ ソースコード")
    assert out == "説明\n\n▼ 論文\nhttps://example.com/paper.pdf\n\n▼ ソースコード\nhttps://example.com/repo\n\n▼ クレジット\n音楽"


def test_insert_block_is_idempotent():
    once = insert_block(DESC, BLOCK, "▼ ソースコード")
    assert insert_block(once, BLOCK, "▼ ソースコード") == once


def test_insert_block_needs_marker():
    with pytest.raises(ValueError):
        insert_block("説明だけ", BLOCK, "▼ ソースコード")
