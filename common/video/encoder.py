"""ffmpeg へフレームを流し込んで動画を書き出す。"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def find_ffmpeg() -> str:
    """ffmpeg の実行ファイルを探す。環境変数 FFMPEG_PATH、PATH、winget のインストール先の順。"""
    env = os.environ.get("FFMPEG_PATH")
    if env and Path(env).exists():
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", "")
    hits = sorted(glob.glob(os.path.join(local, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin", "ffmpeg.exe")))
    if hits:
        return hits[-1]
    raise FileNotFoundError("ffmpeg が見つからない。インストールするか FFMPEG_PATH を設定する。")


class VideoWriter:
    """RGB フレーム(uint8, H×W×3)を順に受け取り H.264 の mp4 にする。with 文で使う。"""

    def __init__(self, path: str | Path, width: int, height: int, fps: int = 30, crf: int = 18, preset: str = "medium"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (height, width, 3)
        cmd = [
            find_ffmpeg(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:a", "aac", "-b:a", "128k", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", preset,
            "-movflags", "+faststart", str(self.path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.size:
            raise ValueError(f"フレームの形 {frame.shape} が {self.size} と違う")
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg がエラーで終了した")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.proc.kill()


def figure_to_rgb(fig) -> np.ndarray:
    """matplotlib の図を描画して RGB 配列にする。"""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3]


def transcode(src: str | Path, dst: str | Path, height: int = 720, crf: int = 28) -> Path:
    """共有用に解像度と画質を落とした mp4 を作る(音声は残す)。"""
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src), "-vf", f"scale=-2:{height}",
           "-c:a", "aac", "-b:a", "128k", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    return Path(dst)
