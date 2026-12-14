"""動画の枠組み(common.video.show)の検証。VOICEVOX も Blender も使わない範囲。"""

from common.video.show import Line, Production, Scene, estimate_seconds, read_comments

VIDEO = {"fps": 30, "narration": {"speaker": 3, "speed": 1.0, "gain": 1.0, "credit": "VOICEVOX:テスト", "base_url": "http://127.0.0.1:9"}}


def make(tmp_path):
    scenes = [Scene("a", "はじめ", "絵の説明", [Line("文字1", "こんにちは。"), Line("文字2", "さようなら。", hold=5.0)], lambda t, c, T: None),
              Scene("b", "おわり", "絵の説明2", [Line("", "まとめ。")], lambda t, c, T: None)]
    return Production(tmp_path, VIDEO, scenes, "テスト")


def test_timing_without_voicevox(tmp_path):
    p = make(tmp_path)
    p.time_lines()
    a, b = p.scenes
    assert not p.spoken
    assert a.cues[0] == a.lead
    assert a.cues[1] - a.cues[0] == estimate_seconds("こんにちは。", 1.0) + 0.35
    # hold を指定したセリフは、その秒数だけ場面が続く
    assert a.length >= a.cues[1] + 5.0
    assert b.start == a.length and abs(p.total - (a.length + b.length)) < 1e-9
    # 場面の長さはフレームの整数倍
    assert abs(a.length * 30 - round(a.length * 30)) < 1e-9
    assert p.line_at(a, 0.0) == -1 and p.line_at(a, a.cues[0] + 0.01) == 0 and p.line_at(a, a.length) == 1


def test_script_keeps_comments(tmp_path):
    p = make(tmp_path)
    p.time_lines()
    path = p.write_script()
    text = path.read_text(encoding="utf-8")
    text = text.replace("| さようなら。 |  |", "| さようなら。 | ここを短く |").replace("場面 1 へのコメント: ", "場面 1 へのコメント: 絵を明るく")
    text = text.replace("(BGM の選曲・音量、話者、テンポ、長さ、絵柄など、全体について自由に)", "全体に速い")
    path.write_text(text, encoding="utf-8")
    rows, scenes, overall = read_comments(path)
    assert rows[("はじめ", "さようなら。")] == "ここを短く" and scenes["おわり"] == "絵を明るく" and overall == "全体に速い"
    again = make(tmp_path)
    again.time_lines()
    out = again.write_script().read_text(encoding="utf-8")
    assert "ここを短く" in out and "絵を明るく" in out and "全体に速い" in out
