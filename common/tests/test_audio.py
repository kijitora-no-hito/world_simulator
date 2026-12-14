"""音量をそろえる処理のテスト(ffmpeg が要る)。"""

import numpy as np
import pytest

from common.video import audio
from common.video.encoder import find_ffmpeg


def _has_ffmpeg() -> bool:
    try:
        find_ffmpeg()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_ffmpeg(), reason="ffmpeg が無い")
def test_normalize_loudness_reaches_target(tmp_path):
    t = np.arange(audio.RATE * 5) / audio.RATE
    tone = (0.02 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wav = audio.write_wav(tmp_path / "tone.wav", np.stack([tone, tone], axis=1))
    r = audio.normalize_loudness(wav, target_lufs=-16.0)
    assert r["before"] < -30
    assert abs(r["after"] - (-16.0)) < 0.5
    assert abs(audio.measure_loudness(wav) - r["after"]) < 0.1
