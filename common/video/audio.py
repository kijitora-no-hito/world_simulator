"""動画の音声: VOICEVOX のナレーション、BGM のループ、ミックス、動画への多重化。

音声は float32 のステレオ配列 (サンプル数, 2) で扱う。デコードとエンコードは ffmpeg に任せる。
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np

from .encoder import find_ffmpeg

RATE = 48000


def decode(path: str | Path, rate: int = RATE) -> np.ndarray:
    """音声ファイルを float32 ステレオ配列に読み込む。"""
    cmd = [find_ffmpeg(), "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(rate), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def write_wav(path: str | Path, audio: np.ndarray, rate: int = RATE) -> Path:
    """float32 ステレオ配列を 16bit WAV で書き出す。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def voicevox(text: str, speaker: int, cache_dir: str | Path, speed: float = 1.0, pitch: float = 0.0,
             intonation: float = 1.0, base_url: str = "http://127.0.0.1:50021") -> np.ndarray:
    """VOICEVOX エンジンで text を読み上げる。同じ条件の結果は cache_dir に保存して再利用する。"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(json.dumps([text, speaker, speed, pitch, intonation], ensure_ascii=False).encode()).hexdigest()[:16]
    wav = cache_dir / f"{key}.wav"
    if not wav.exists():
        q = urllib.parse.urlencode({"text": text, "speaker": speaker})
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{base_url}/audio_query?{q}", method="POST"), timeout=30) as r:
                query = json.load(r)
        except OSError as e:
            raise RuntimeError(f"VOICEVOX エンジンに接続できない ({base_url})。VOICEVOX を起動しておく。") from e
        query.update(speedScale=speed, pitchScale=pitch, intonationScale=intonation, prePhonemeLength=0.05, postPhonemeLength=0.05)
        req = urllib.request.Request(f"{base_url}/synthesis?speaker={speaker}", data=json.dumps(query).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            wav.write_bytes(r.read())
    return decode(wav)


def build_bgm(duration: float, body: str | Path, intro: str | Path | None = None, fade_in: float = 0.3, fade_out: float = 3.0) -> np.ndarray:
    """イントロ → 本体 → 本体 … とつないで duration 秒の BGM を作る。最後はフェードアウト。"""
    n = int(duration * RATE)
    parts = [decode(intro)] if intro else []
    loop = decode(body)
    total = sum(len(p) for p in parts)
    while total < n:
        parts.append(loop)
        total += len(loop)
    out = np.concatenate(parts)[:n].copy()
    fi, fo = int(fade_in * RATE), int(fade_out * RATE)
    out[:fi] *= np.linspace(0, 1, fi)[:, None]
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return out


def mix(duration: float, clips: list[tuple[float, np.ndarray]], bgm: np.ndarray | None = None,
        bgm_gain: float = 0.25, duck_gain: float = 0.10, voice_gain: float = 1.0, ramp: float = 0.25) -> np.ndarray:
    """ナレーションを時刻に置き、BGM を重ねる。ナレーション中は BGM を duck_gain まで下げる。"""
    n = int(duration * RATE)
    voice = np.zeros((n, 2), dtype=np.float32)
    talking = np.zeros(n, dtype=np.float32)
    for t, clip in clips:
        i = int(t * RATE)
        seg = clip[: max(0, n - i)]
        voice[i : i + len(seg)] += seg * voice_gain
        talking[max(0, i - int(0.1 * RATE)) : i + len(seg) + int(0.15 * RATE)] = 1.0
    out = voice
    if bgm is not None:
        k = max(int(ramp * RATE), 1)
        csum = np.concatenate([[0.0], np.cumsum(talking, dtype=np.float64)])  # 移動平均(ダッキングの出入りをなだらかに)
        lo = np.clip(np.arange(n) - k // 2, 0, n)
        hi = np.clip(np.arange(n) + k - k // 2, 0, n)
        env = ((csum[hi] - csum[lo]) / k).astype(np.float32)
        gain = bgm_gain + (duck_gain - bgm_gain) * env
        out = voice + bgm[:n] * gain[:, None]
    peak = np.abs(out).max()
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out


def measure_loudness(path: str | Path) -> float:
    """音声(または動画の音声)の全体の音量を LUFS(EBU R128 の Integrated)で測る。"""
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    hits = re.findall(r"^\s+I:\s+(-?[\d.]+) LUFS", r.stderr, flags=re.M)
    if not hits:
        raise RuntimeError("音量を測れなかった")
    return float(hits[-1])


def normalize_loudness(wav: str | Path, target_lufs: float = -16.0, peak_db: float = -1.5) -> dict:
    """WAV の全体の音量を target_lufs にそろえる(上書き)。

    全体に同じ倍率を掛けるので、声と BGM のバランスは変わらない。持ち上げて peak_db を超える山だけリミッターで抑える。
    戻り値は {"before": 元の LUFS, "after": 処理後の LUFS, "gain_db": 掛けた倍率}。
    """
    wav = Path(wav)
    before = measure_loudness(wav)
    gain = target_lufs - before
    tmp = wav.with_name(wav.stem + "_norm.wav")
    limit = 10 ** (peak_db / 20)
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-i", str(wav), "-af",
                    f"volume={gain:.2f}dB,alimiter=limit={limit:.4f}:level=disabled:attack=5:release=50", "-ar", str(RATE), "-c:a", "pcm_s16le", str(tmp)], check=True)
    tmp.replace(wav)
    return {"before": before, "after": measure_loudness(wav), "gain_db": gain}


def mux(video: str | Path, audio_wav: str | Path, out: str | Path) -> Path:
    """映像(再エンコードなし)に音声を AAC で付ける。"""
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio_wav), "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    return Path(out)


def find_chorus(path: str | Path, length: float = 20.0, hop: float = 0.5) -> list[dict]:
    """曲のサビらしい区間の候補を返す(スコアの高い順)。

    「音量が大きく、同じ和音の並びが曲の中で何度も繰り返される区間」をサビとみなす推定で、確実ではない。
    戻り値の各要素: {"start": 開始秒, "score", "loudness": 曲全体に対する音量比, "repeats": 繰り返し回数}。
    """
    x = decode(path, 22050).mean(axis=1)
    rate, n_fft = 22050, 4096
    step = int(hop * rate)
    frames = np.stack([x[i : i + n_fft] * np.hanning(n_fft) for i in range(0, len(x) - n_fft, step)])
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / rate)
    band = (freqs > 80) & (freqs < 4000)
    pitch = np.round(12 * np.log2(freqs[band] / 440.0)).astype(int) % 12
    chroma = np.stack([spec[:, band][:, pitch == k].sum(axis=1) for k in range(12)], axis=1)
    chroma /= np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-12
    rms = np.sqrt(spec.sum(axis=1))
    rms /= np.median(rms) + 1e-12
    n = int(length / hop)
    m = len(chroma) - n
    sim = chroma @ chroma.T
    # 区間どうしの類似度 = 対角方向の平均
    seg = np.zeros((m, m))
    for k in range(n):
        seg += sim[k : k + m, k : k + m]
    seg /= n
    out = []
    for s in range(m):
        others = seg[s].copy()
        others[max(0, s - n) : s + n] = 0  # 自分自身と重なる区間は除く
        peaks = [j for j in range(1, m - 1) if others[j] > 0.9 and others[j] >= others[j - 1] and others[j] >= others[j + 1]]
        loud = float(rms[s : s + n].mean())
        out.append({"start": s * hop, "score": loud * (1 + len(peaks)), "loudness": loud, "repeats": len(peaks)})
    out.sort(key=lambda r: -r["score"])
    picked = []
    for r in out:  # 近い候補はまとめる
        if all(abs(r["start"] - p["start"]) > length * 0.5 for p in picked):
            picked.append(r)
        if len(picked) == 6:
            break
    return picked
