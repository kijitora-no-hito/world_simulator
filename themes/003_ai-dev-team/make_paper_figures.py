"""論文風のまとめ(paper/paper.html)に載せる図を、動画(前編)の「計算のしかた」の場面から切り出す。

共通のモデルの図(作業の流れ、式の形)は、前編(1 人の開発者の話)の学会発表風の場面にある。
どのセリフでどのスライドが出るかは make_video.py の METHOD_SLIDES で決まるので、スライドの番号から探す。

    ..\\..\\.venv\\Scripts\\python make_paper_figures.py

動画と同じ描画(make_video.py の Show.method)で、図の部分だけを outputs/ に保存する。解説役・テロップは入れない。
    paper_flow.png          作業 1 件の状態の移り変わり
    paper_model_plots.png   モデルの式の形(やり遂げる確率、工程のあとに残る欠陥、調整の割合)を横に並べたもの
    paper_bank_phases.png   番外編の論文(paper/paper_x.html)用。銀行の試算の期間の内訳(outputs/bank.csv から描く)

run.py と run_bank.py の出力が要る。セリフの時刻を決めるので、VOICEVOX を起動しておく
(--bank-only なら、銀行の図だけを描く。VOICEVOX は要らない)。
"""

from __future__ import annotations

import argparse
import csv
import io
import logging

import matplotlib.pyplot as plt

from PIL import Image

import make_video as mv
from common.report.plotting import setup_japanese_font

# スライドの番号(make_video.py の Show.method の k)→ 切り出す範囲(動画の画面の座標。左下が原点、1920 × 1080)
EDITION = "part1"
FLOW = (1, (130, 255, 1385, 390))
PLOTS = [(2, (905, 345, 1455, 845)), (3, (925, 325, 1455, 805)), (4, (975, 485, 1455, 845))]


def line_of(slide: int) -> int:
    """スライド slide が出ている最後のセリフの番号(その版の「計算のしかた」の場面の中で)。"""
    slides = mv.METHOD_SLIDES[EDITION]
    if slide not in slides:
        raise SystemExit(f"{EDITION} の「計算のしかた」の場面に、スライド {slide} がない(make_video.py の METHOD_SLIDES を確かめる)")
    return len(slides) - 1 - slides[::-1].index(slide)


def still(show, sc, k: int) -> Image.Image:
    """場面のセリフ k の最後の状態(グラフが出そろった状態)を、解説役とテロップ抜きで描く。"""
    t = sc.cues[k + 1] - 0.1
    show._scene, show._t, show.telop = sc, t, ""
    show.method(t, sc.cues, sc.length)
    buf = io.BytesIO()
    show.c.fig.savefig(buf, format="png", dpi=100)
    return Image.open(buf).convert("RGB")


def crop(im: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = box
    sx, sy = im.width / 1920, im.height / 1080
    return im.crop((int(x0 * sx), int((1080 - y1) * sy), int(x1 * sx), int((1080 - y0) * sy)))


BANK_NAMES = {"human": "人だけ 4,000 人", "all": "4,000 人 全員 AI\n(全部任せて全部確認)", "all_full": "4,000 人 全員 AI\n(工夫した進め方)",
              "half_full": "2,000 人 全員 AI\n(同上)", "quarter_full": "1,000 人 全員 AI\n(同上)", "tenth_full": "400 人 全員 AI\n(同上。未完)"}


def bank_figure() -> None:
    """銀行の試算の期間の内訳(要件定義・開発・受入試験)を、outputs/bank.csv から横棒で描く。"""
    with open(mv.OUT / "bank.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(4.6, 3.1), dpi=260)
    for i, r in enumerate(rows):
        left = 0.0
        for key, color in (("req_months", "#7a8fa6"), ("dev_months", "#2d5a3d"), ("accept_months", "#c9a24b")):
            v = float(r[key])
            ax.barh(i, v, left=left, color=color, height=0.62)
            left += v
        ax.text(left + 8, i, f"{left:.0f} か月" + ("" if r["finished"] == "True" else "(打ち切り)"), va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [BANK_NAMES[r["key"]] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1150)
    ax.set_xticks(range(0, 801, 200))
    ax.set_xlabel("期間 [月]")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#7a8fa6", "#2d5a3d", "#c9a24b")], labels=["要件定義", "開発", "受入試験"],
              loc="lower right", bbox_to_anchor=(1.0, 0.18), fontsize=9, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(mv.OUT / "paper_bank_phases.png")
    plt.close(fig)
    print(mv.OUT / "paper_bank_phases.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank-only", action="store_true", help="銀行の図だけを描く(VOICEVOX は要らない)")
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    if (mv.OUT / "bank.csv").is_file():
        bank_figure()
    if args.bank_only:
        return
    show, prod = mv.make_production(EDITION)
    prod.time_lines()
    sc = next(s for s in prod.scenes if s.name == "method")
    slide, box = FLOW
    crop(still(show, sc, line_of(slide)), box).save(mv.OUT / "paper_flow.png")
    parts = [crop(still(show, sc, line_of(slide)), box) for slide, box in PLOTS]
    gap, height = 30, max(p.height for p in parts)
    sheet = Image.new("RGB", (sum(p.width for p in parts) + gap * (len(parts) - 1), height), "#f6f4ec")
    x = 0
    for p in parts:
        sheet.paste(p, (x, (height - p.height) // 2))
        x += p.width + gap
    sheet.save(mv.OUT / "paper_model_plots.png")
    print(mv.OUT / "paper_flow.png")
    print(mv.OUT / "paper_model_plots.png")


if __name__ == "__main__":
    main()
