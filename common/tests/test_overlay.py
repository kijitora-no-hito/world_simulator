"""common.video.overlay の確認。"""

import matplotlib

matplotlib.use("Agg")

from common.video.overlay import OverlayShow  # noqa: E402


def test_overlay_parts_are_cleared_each_frame():
    """上に重ねた部品は clear() で消える。舞台は 1 回だけ作られ、出番でないものは隠れる。"""
    show = OverlayShow({"fps": 30})
    show.text(100, 100, "a")
    show.rect(0, 0, 50, 50, "#fff", r=5)
    show.line([0, 1], [0, 1])
    show.band("テロップ")
    assert len(show.tmp) >= 5
    show.clear()
    assert show.tmp == [] and not show.ov.texts and not show.ov.patches

    built = []

    def build(name):
        def f():
            built.append(name)
            return {"axes": [show.fig.add_axes([0.1, 0.1, 0.5, 0.5])]}
        return f

    a = show.stage("a", build("a"))
    b = show.stage("b", build("b"))
    show.stage("a", build("a"))
    assert built == ["a", "b"]
    assert a["axes"][0].get_visible() and not b["axes"][0].get_visible()
    show.hide_stages()
    assert not a["axes"][0].get_visible()
