"""台本から動画を組み立てる共通の枠組み。

テーマ側は「場面(Scene)」と「セリフ(Line)」を並べ、場面ごとの描画関数を渡す。この枠組みが次を受け持つ。

- セリフを VOICEVOX で読み上げ、その長さから各セリフの開始時刻と場面の長さを決める
- 台本(Markdown)を書き出す。ユーザーが書いたコメント欄は、書き出し直しても残す
- 解説役の 3D モデルを、セリフに合わせた連番 PNG に描画する(Blender)
- 場面ごとに映像を書き出し、つないで、ナレーションと BGM を付ける

描画そのもの(何をどう描くか)はテーマ側の仕事で、ここには入れない。
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio
from .encoder import VideoWriter, figure_to_rgb, find_ffmpeg, transcode

REPO = Path(__file__).resolve().parents[2]


@dataclass
class Line:
    """セリフ 1 つ。telop は画面の文字、voice は読み上げる文、pose・expr は解説役のポーズと表情の名前。"""
    telop: str
    voice: str
    pose: str = "idle"
    expr: str = "smile"
    size: int = 54
    color: str | None = None
    y: float = 0.11
    hold: float = 0.0     # このセリフに最低これだけの秒数を取る(映像を見せる間)
    gap: float = 0.35     # 読み終わってから次のセリフまでの間


@dataclass
class Scene:
    """場面 1 つ。draw(t, cues, T) は場面内の時刻 t の絵を描く。cues は各セリフの開始時刻、T は場面の長さ。"""
    name: str
    title: str
    note: str
    lines: list[Line]
    draw: Callable[[float, list[float], float], None]
    lead: float = 0.3     # 最初のセリフまでの間
    tail: float = 0.6     # 最後のセリフのあとの間
    cues: list[float] = field(default_factory=list)
    length: float = 0.0
    start: float = 0.0


def estimate_seconds(text: str, speed: float) -> float:
    """VOICEVOX が使えないときの、読み上げ時間の見積もり(1 文字 0.13 秒)。"""
    return (0.3 + 0.13 * len(text)) / speed


def find_blender(cfg: dict) -> str | None:
    """設定の blender、なければ tools/ のポータブル版を探す。"""
    path = cfg.get("blender")
    if path and Path(path).exists():
        return path
    hits = sorted(glob.glob(str(REPO / "tools" / "blender-*" / "blender.exe")))
    return hits[-1] if hits else None


def read_comments(path: Path) -> tuple[dict, dict, str]:
    """既存の台本からコメント欄を読む。行のコメントは(場面の題, ナレーション文)、場面のコメントは題で覚える。"""
    rows, scenes, overall = {}, {}, []
    if not path.exists():
        return rows, scenes, ""
    in_overall, ncol, title = False, 6, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 全体へのコメント"):
            in_overall = True
        elif in_overall:
            overall.append(line)
        elif line.startswith("## ") and ". " in line:
            title = line.split(". ", 1)[1].rsplit("(", 1)[0].strip()
        elif line.startswith("| 番号 "):
            ncol = line.strip().strip("|").count("|") + 1
        elif line.startswith("| ") and line.count("|") >= 6:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if "-" in cells[0] and cells[0][0].isdigit() and title:
                rows[(title, cells[ncol - 2])] = "|".join(cells[ncol - 1:]).strip()
        elif line.startswith("場面") and "へのコメント:" in line and title:
            scenes[title] = line.split("へのコメント:", 1)[1].strip()
    return rows, scenes, "\n".join(overall).strip()


class Production:
    """動画 1 本(1 つの版)の組み立て。"""

    def __init__(self, here: Path, video_cfg: dict, scenes: list[Scene], title: str, key: str = "full", label: str = "フル版",
                 out_name: str = "video.mp4", script_name: str = "script.md", size: tuple[int, int] = (1920, 1080),
                 command: str | None = None):
        self.here, self.out = Path(here), Path(here) / "outputs"
        self.v, self.scenes, self.title, self.key, self.label = video_cfg, scenes, title, key, label
        self.out_path, self.script_path = self.out / out_name, Path(here) / script_name
        self.fps, self.size = video_cfg["fps"], size
        self.command = command or f"make_video.py --edition {key}"   # 台本の冒頭に書く、書き出しのコマンド
        self.clips: dict[tuple[str, int], np.ndarray] = {}
        self.spoken = False     # 実際に読み上げた音声があるか
        self.total = 0.0

    # ---------------------------------------------------------------- 時刻

    def time_lines(self) -> None:
        """全セリフを読み上げ(できなければ長さを見積もり)、セリフの開始時刻と場面の長さを決める。"""
        nar = self.v["narration"]
        ok = True
        total = 0.0
        for sc in self.scenes:
            t, sc.cues = sc.lead, []
            for i, ln in enumerate(sc.lines):
                dur = None
                if ok:
                    try:
                        clip = audio.voicevox(ln.voice, nar["speaker"], self.out / "audio" / "voice", speed=nar["speed"], base_url=nar["base_url"])
                        self.clips[(sc.name, i)] = clip
                        dur = len(clip) / audio.RATE
                    except RuntimeError as e:
                        ok = False
                        print(f"  {e} 長さは見積もりで代用する")
                if dur is None:
                    dur = estimate_seconds(ln.voice, nar["speed"])
                sc.cues.append(t)
                t += max(dur + ln.gap, ln.hold)
            sc.length = int((t + sc.tail) * self.fps) / self.fps
            sc.start = total
            total += sc.length
        self.spoken, self.total = ok, total

    def line_at(self, sc: Scene, t: float) -> int:
        """場面内の時刻 t に話しているセリフの番号(最初のセリフより前は -1)。"""
        return int(np.searchsorted(sc.cues, t, side="right")) - 1

    def all_clips(self) -> list[tuple[float, np.ndarray]]:
        return [(sc.start + sc.cues[i], self.clips[(sc.name, i)]) for sc in self.scenes for i in range(len(sc.lines)) if (sc.name, i) in self.clips]

    # ---------------------------------------------------------------- 台本

    def write_script(self, header: list[str] | None = None) -> Path:
        """台本(場面・時刻・テロップ・ナレーション・コメント欄)を書き出す。既存のコメントは引き継ぐ。"""
        v = self.v
        row_c, scene_c, overall = read_comments(self.script_path)
        mmss = lambda x: f"{int(x // 60)}:{x % 60:04.1f}"
        bgm = v.get("bgm") or {}
        md = [f"# 台本: {self.title}({self.label})", "",
              f"`python {self.command} --script` が動画スクリプトから書き出したもの。数値はシミュレーション出力から埋め込んでいる。", "",
              "**レビューの書き方**: 表の「コメント」列、各場面の「場面 N へのコメント:」の行、末尾の「全体へのコメント」に書き込む。",
              "コメントは台本を書き出し直しても残る。テロップやナレーションの列を直接書き換えても動画には反映されない(書き出し直すと元に戻る)。", "",
              f"- 長さ: {mmss(self.total)}({self.total:.1f} 秒)、{self.size[0]}×{self.size[1]}、{self.fps} fps"
              + ("" if self.spoken else "(VOICEVOX が起動していないので見積もり)"),
              f"- ナレーション: {v['narration']['credit']}(話速 {v['narration']['speed']:g})",
              "- 解説役: 3Dのずんだもん。表の「ポーズ・表情」列の名前は `common/video/narrator_zundamon.json` のもの",
              f"- BGM: {bgm.get('credit') if bgm.get('body') else 'なし'}" + (f"({Path(bgm['body']).name})" if bgm.get("body") else "")]
        md += (header or []) + [""]
        for n, sc in enumerate(self.scenes):
            md += [f"## {n}. {sc.title}({mmss(sc.start)} 〜 {mmss(sc.start + sc.length)})", "", f"映像: {sc.note}", "",
                   f"場面 {n} へのコメント: {scene_c.get(sc.title, '')}".rstrip() + " ", "",
                   "| 番号 | 時刻 | ポーズ・表情 | テロップ | ナレーション | コメント |", "|---|---|---|---|---|---|"]
            for i, ln in enumerate(sc.lines):
                md.append(f"| {n}-{i} | {mmss(sc.start + sc.cues[i])} | {ln.pose}・{ln.expr} | {ln.telop or '(なし)'} | {ln.voice} | {row_c.get((sc.title, ln.voice), '')} |")
            md.append("")
        md += ["## 全体へのコメント", "", overall or "(BGM の選曲・音量、話者、テンポ、長さ、絵柄など、全体について自由に)", ""]
        self.script_path.write_text("\n".join(md), encoding="utf-8")
        print(f"台本: {self.script_path}")
        return self.script_path

    # ---------------------------------------------------------------- 解説役

    def narrator_dir(self) -> Path:
        return self.out / f"narrator_{self.key}"

    def narrator_frame(self, frame_index: int) -> Path | None:
        """動画全体でのフレーム番号に対応する、解説役の連番 PNG(無ければ None)。"""
        step = (self.v.get("character") or {}).get("frame_step", 1)
        path = self.narrator_dir() / f"{frame_index // step * step:05d}.png"
        return path if path.exists() else None

    def render_narrator(self) -> None:
        """解説役の 3D モデルを、セリフのタイムラインに合わせて連番 PNG に描画する(設定が同じなら再利用)。"""
        ch = self.v.get("character") or {}
        if ch.get("mode") != "3d" or not self.spoken:
            return
        blender, model = find_blender(ch), (self.here / ch["model"]).resolve()
        if not blender or not model.exists():
            print("  3D の解説役は使えない(Blender かモデルが無い)")
            return
        fps, step = self.fps, ch["frame_step"]
        n = int(round(self.total * fps))
        voice = np.zeros(int(self.total * audio.RATE) + audio.RATE)
        for t, clip in self.all_clips():
            i = int(t * audio.RATE)
            voice[i : i + len(clip)] += clip[: len(voice) - i].mean(axis=1)
        hop = audio.RATE // fps
        rms = np.sqrt(np.array([np.mean(voice[i * hop : (i + 1) * hop] ** 2) for i in range(n)]))
        mouth = np.clip(rms / (np.percentile(rms[rms > 0], 85) + 1e-9), 0, 1)
        cues = [{"t": sc.start + sc.cues[i], "pose": ln.pose, "expr": ln.expr} for sc in self.scenes for i, ln in enumerate(sc.lines)]
        tl = {"fps": fps, "size": ch["size_3d"], "frames": list(range(0, n, step)), "cues": cues, "mouth": [round(float(m), 3) for m in mouth]}
        out = self.narrator_dir()
        out.mkdir(parents=True, exist_ok=True)
        rig = (self.here / ch["rig"]).resolve()
        script = REPO / "common" / "video" / "blender_narrator.py"
        sig = hashlib.sha1((json.dumps(tl) + rig.read_text(encoding="utf-8") + script.read_text(encoding="utf-8")).encode()).hexdigest()
        stamp = out / "signature.txt"
        if stamp.exists() and stamp.read_text() == sig and (out / f"{tl['frames'][-1]:05d}.png").exists():
            print("  3D の解説役: 同じ設定の描画結果を再利用")
            return
        for f in out.glob("*.png"):
            f.unlink()
        (out / "timeline.json").write_text(json.dumps(tl), encoding="utf-8")
        print(f"  3D の解説役を描画中({len(tl['frames'])} フレーム)…", flush=True)
        res = subprocess.run([blender, "-b", "--python", str(script), "--", str(model), str(rig), str(out / "timeline.json"), str(out)],
                             capture_output=True, text=True, errors="replace")
        if not (out / f"{tl['frames'][-1]:05d}.png").exists():
            print(res.stdout[-1500:], res.stderr[-1500:])
            raise RuntimeError("Blender での解説役の描画に失敗した")
        stamp.write_text(sig)

    # ---------------------------------------------------------------- 音声

    def build_audio(self) -> Path:
        """ナレーションと BGM を混ぜて WAV にする。"""
        nar, bgm_cfg = self.v["narration"], self.v.get("bgm") or {}
        bgm = None
        if bgm_cfg.get("body"):
            bgm = audio.build_bgm(self.total, bgm_cfg["body"], bgm_cfg.get("intro"), fade_out=bgm_cfg["fade_out"])
        else:
            print("  BGM なし(config/video.local.yaml に bgm.body を指定すると付く)")
        mixed = audio.mix(self.total, self.all_clips(), bgm, bgm_gain=bgm_cfg.get("gain", 0.2), duck_gain=bgm_cfg.get("duck_gain", 0.07), voice_gain=nar["gain"])
        wav = audio.write_wav(self.out / "audio" / f"mix_{self.key}.wav", mixed)
        if self.v.get("loudness_lufs") is not None:  # 仕上げの全体の音量(設定が無ければ何もしない)
            r = audio.normalize_loudness(wav, self.v["loudness_lufs"])
            print(f"  音量: {r['before']:.1f} → {r['after']:.1f} LUFS")
        return wav

    # ---------------------------------------------------------------- 映像

    def segment_path(self, i: int) -> Path:
        return self.out / f"segments_{self.key}" / f"{i:02d}_{self.scenes[i].name}.mp4"

    def render(self, frame: Callable[[Scene, float, int], object], only: list[int] | None = None, preview: int = 0,
               before_scene: Callable[[int, Scene], None] | None = None) -> None:
        """場面ごとに映像を書き出す。frame(場面, 場面内の時刻, 全体のフレーム番号) は描いた Figure を返す。

        preview > 0 のときは動画を作らず、その間隔のフレームだけ PNG で outputs/preview/ に出す。
        """
        self.segment_path(0).parent.mkdir(parents=True, exist_ok=True)
        if preview:
            (self.out / "preview").mkdir(exist_ok=True)
        index = 0
        for i, sc in enumerate(self.scenes):
            count = int(round(sc.length * self.fps))
            if only and i not in only:
                index += count
                continue
            if before_scene:
                before_scene(i, sc)
            writer = None if preview else VideoWriter(self.segment_path(i), self.size[0], self.size[1], self.fps)
            for f in range(count):
                if writer:
                    writer.write(figure_to_rgb(frame(sc, f / self.fps, index)))
                elif f % preview == preview // 2:
                    frame(sc, f / self.fps, index).savefig(self.out / "preview" / f"{self.key}_{i:02d}_{sc.name}_{f:04d}.png", dpi=50)
                index += 1
            if writer:
                writer.close()
            print(f"[{i}] {sc.name}: {count} フレーム", flush=True)

    def assemble(self, audio_only: bool = False) -> Path:
        """書き出し済みの場面をつなぎ、音声を付ける。"""
        silent = self.out / f"{self.out_path.stem}_silent.mp4"
        if not audio_only:
            segs = [self.segment_path(i) for i in range(len(self.scenes))]
            missing = [s.name for s in segs if not s.exists()]
            if missing:
                raise SystemExit(f"書き出していない場面がある: {missing}")
            listing = segs[0].parent / "list.txt"
            listing.write_text("".join(f"file '{s.name}'\n" for s in segs), encoding="utf-8")
            subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(silent)], check=True)
        audio.mux(silent, self.build_audio(), self.out_path)
        small = transcode(self.out_path, self.out_path.with_name(self.out_path.stem + "_720p.mp4"))
        print(f"動画: {self.out_path} ({self.total:.1f}秒) / 共有用: {small}")
        return self.out_path


def add_cli_arguments(ap: argparse.ArgumentParser, editions: list[str]) -> None:
    """make_video.py に共通の引数。"""
    ap.add_argument("--preview", type=int, default=0, help="N フレームおきに PNG を出す(動画は作らない)")
    ap.add_argument("--audio-only", action="store_true", help="映像を作り直さず音声だけ付け直す")
    ap.add_argument("--scenes", nargs="*", type=int, help="この番号の場面だけ書き出す(0 始まり。つなぎと音声は --assemble で)")
    ap.add_argument("--prepare", action="store_true", help="台本と解説役の連番だけ作る")
    ap.add_argument("--assemble", action="store_true", help="書き出し済みの場面をつなぎ、音声を付ける")
    ap.add_argument("--script", action="store_true", help="台本だけ書き出す")
    ap.add_argument("--edition", choices=editions, default=editions[0])


def run(prod: Production, args: argparse.Namespace, frame: Callable[[Scene, float, int], object],
        before_scene: Callable[[int, Scene], None] | None = None, header: list[str] | None = None) -> None:
    """引数に従って、台本 → 解説役 → 場面の書き出し → つなぎ を進める。"""
    prod.time_lines()
    prod.write_script(header)
    if args.script:
        return
    if not (args.audio_only or args.preview):
        prod.render_narrator()
    if args.prepare:
        return
    if not (args.audio_only or args.assemble):
        prod.render(frame, only=args.scenes, preview=args.preview, before_scene=before_scene)
    if args.preview or args.scenes:
        return
    prod.assemble(audio_only=args.audio_only)
