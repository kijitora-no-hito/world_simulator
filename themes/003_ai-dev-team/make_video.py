"""テーマ003の動画を作る。run.py の出力(outputs/steps.json ほか)を読んで描画する。

使い方:
    python make_video.py --script        # 台本 script.md だけ書き出す
    python make_video.py --preview 90    # 90 フレームおきの静止画を outputs/preview/ に出すだけ
    python make_video.py --prepare       # 台本と解説役の連番を作る(Blender を使う)
    python make_video.py --scenes 2 3    # その場面だけ書き出す(並列に回せる。先に --prepare)
    python make_video.py --assemble      # 書き出し済みの場面をつなぎ、音声を付ける
    python make_video.py                 # 全部を順に(前編: 1 人で請け負う開発者の 3 年間。outputs/ai_dev_team_1.mp4)
    python make_video.py --edition part2 ...   # 後編(チームの比較。outputs/ai_dev_team_2.mp4)

画面とナレーションの数値はすべて計算の出力から取っている。工程のアニメーションは、分析と同じモデルで 1 件の案件を計算した記録。
ナレーションは VOICEVOX エンジン(起動しておく)、BGM は config/video.local.yaml で指定した曲を使う。
"""

from __future__ import annotations

import argparse
import json
import math
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402

from common.report.plotting import plt, setup_japanese_font  # noqa: E402
from common.video.show import Line, Production, Scene, add_cli_arguments, run  # noqa: E402
from devsim import trace as T  # noqa: E402
from devviz import poc, product  # noqa: E402
from devviz.brooks import Brooks  # noqa: E402
from devviz.canvas import CUSTOMER, INK, PEOPLE, Canvas, person, robot, smooth  # noqa: E402
from devviz.office import Office  # noqa: E402
from devviz.stages import Stages  # noqa: E402

OUT = HERE / "outputs"
TITLE = "AI エージェントで開発は速くなるのか"
CONFERENCE = {"part1": "第1回 AI開発学会　一般講演 Z-03", "part2": "第1回 AI開発学会　一般講演 Z-04",
              "extra": "第1回 AI開発学会　一般講演 Z-05"}      # 学会発表風の場面の、スライドの上の帯(論文 paper/paper*.html の学会名と同じ)
CONF_GREEN = "#2d5a3d"
TEAL, RED, GREY, GOLD = "#1f9e8f", "#d1495b", "#6b6759", "#c9a227"
CASES = [("human", "human", "人だけ(2 人)"), ("all", "all", "2 人 + エージェント 4 体"), ("solo", "solo_manager", "1 人 + エージェント 10 体(うち管理役 {m} 体)")]     # 3 つ目は、10 体の一部を管理役にする体制(レビューでの指摘: 人が 10 体を直接見るのは不自然)
SOLO_COLORS = {"human_small": "#7f7f7f", "claude_steady": "#3182bd", "claude_full_steady": "#5aa469", "claude_fast_big": RED, "claude_fast": "#e07b39"}
SIMPLE_AGENTS = ('エージェントの仕組みは、単純にした', '実際の AI エージェントには、サブエージェントなどの賢い仕組みがある。ここでは作業役と管理役の 2 種類だけ')   # 断り書き(ユーザーの指示)
FLASH = 2.2                                                 # グラフの前に型の表を見せる秒数
FAST_DEF = "爆速 = AI を多用して納期を短縮しつつ、案件を並列して受ける"
CAPTION_SCENES = ("stages", "office_human", "office_all", "office_solo", "brooks_people", "brooks_agents", "recap")   # テロップを見出しの位置に出す場面
OWN_BAND = ("results", "manager", "inhouse", "by_condition", "bank", "biz", "novice", "types", "steady", "fast_small", "bigjob", "big_money", "honest", "p2_opening")   # 場面の中でテロップの帯を描く場面


def team_of(cfg: dict, team_key: str, size_key: str) -> dict:
    t = cfg["teams"][team_key]
    n = t.get("humans", cfg["sizes"][size_key]["humans"])
    return {"humans": n, "ai_users": 0 if t["frac_ai"] <= 0 else max(1, round(n * t["frac_ai"])), "agents_per_user": t["agents"]}


def man(yen: float) -> str:
    return f"{yen / 1e4:,.0f} 万円"


def say_man(yen: float) -> str:
    return f"{round(yen / 1e4)}万円"


def mean_if(grid: list[dict], config: str, existing: bool, **cond) -> float:
    """grid(run.py の出力)から、条件に合う行の速さの平均。"""
    return float(np.mean([r["speedup"] for r in grid if r["config"] == config and r["existing"] == existing and all(r[k] == v for k, v in cond.items())]))


# 学会の場面(method): セリフの番号 → スライドの番号。前編は表題・モデルの概要・失敗の確率・欠陥・顧客の都合・前提、
# 後編は条件の数(概要)・管理役と自社開発・費用(セリフ 2 つ)・実測との突き合わせ
METHOD_SLIDES = {"part1": (0, 1, 2, 3, 4, 5, 8), "part2": (1, 5, 6, 6, 7)}
KEYS = ("all", "all_oracle", "all_docs", "all_final", "all_full", "solo", "solo_oracle", "solo_full", "solo_manager", "solo_manager_full")


class Data:
    """計算の出力と、工程のアニメーション用の記録。"""

    def __init__(self):
        read = lambda n: yaml.safe_load((HERE / "config" / n).read_text(encoding="utf-8"))
        self.cfg, self.video = read("default.yaml"), read("video.yaml")
        local = HERE / "config" / "video.local.yaml"
        if local.exists():
            for k, v in (read("video.local.yaml") or {}).items():
                self.video[k] = {**self.video.get(k, {}), **v} if isinstance(v, dict) else v
        self.steps = json.loads((OUT / "steps.json").read_text(encoding="utf-8"))
        cfg, o = self.cfg, self.video["office"]
        self.traces = {}
        for key, config, _ in CASES:                             # 分析と同じモデルで 1 回ずつ計算(乱数は設定のシード)
            c = cfg["configs"][config]
            self.traces[key] = T.record(cfg, o["genre"], cfg["sizes"][o["size_key"]]["pm"], o["existing"], team_of(cfg, c["team"], o["size_key"]),
                                        cfg["seed"], {"ai": dict(cfg["styles"][c["style"]]["ai"])})
        self.horizon = max(tr["hours"] for tr in self.traces.values())
        grid = self.steps["grid"]
        mean = lambda ck, ex, key: float(np.mean([r[key] for r in grid if r["config"] == ck and r["existing"] == ex]))
        self.speed = {ck: (mean(ck, False, "speedup"), mean(ck, True, "speedup")) for ck in KEYS}
        self.escaped = {ck: float(np.mean([r["escaped_ratio"] for r in grid if r["config"] == ck])) for ck in KEYS}
        self.cost = {ck: (mean(ck, False, "cost_ratio"), mean(ck, True, "cost_ratio")) for ck in KEYS}       # 開発の費用(人件費 + AI の料金)。人だけ = 1
        self.ai_fee_share = {ck: float(np.mean([r["cost_ai"] / r["cost"] for r in grid if r["config"] == ck])) for ck in KEYS}
        inh = self.steps.get("inhouse") or []                    # 自社開発(顧客がいない場合)。速さは、自社開発の人だけのチーム = 1
        self.inhouse = {ck: tuple(float(np.mean([r["speedup"] for r in inh if r["config"] == ck and r["existing"] == ex])) for ex in (False, True))
                        for ck in {r["config"] for r in inh}}
        self.solo = self.steps["solo"]
        self.n_mgr = self.traces["solo"]["managers"]            # 1 人 + 10 体の体制で、管理役にしたエージェントの数
        self.arch = {k: a for k, a in self.solo["archetypes"].items() if a.get("group") != "novice"}     # 経験者の型(人脈・知名度があり、最初から仕事が来る)
        self.novice = {k: a for k, a in self.solo["archetypes"].items() if a.get("group") == "novice"}   # 未経験から始める型(別枠)
        G, Z = cfg["genres"], cfg["sizes"]
        self.by_genre = {g: (mean_if(grid, "all", False, genre=g), mean_if(grid, "all", True, genre=g)) for g in G}
        self.by_size = {ck: {z: (mean_if(grid, ck, False, size=z), mean_if(grid, ck, True, size=z)) for z in Z} for ck in ("all", "solo", "solo_manager")}
        self._big = None
        bank = OUT / "bank.json"                                 # run_bank.py の出力(あれば前編に試算の場面を入れる)
        self.bank, self.bank_ref = None, None
        if bank.exists():
            b = json.loads(bank.read_text(encoding="utf-8"))
            self.bank, self.bank_ref = {r["key"]: r for r in b["rows"]}, b["reference"]
        cal = self.steps["calibrate"]
        self.cal = {ex: (min(r["change_naive"] for r in cal if r["existing"] == ex), max(r["change_naive"] for r in cal if r["existing"] == ex)) for ex in (False, True)}

    def big_trace(self) -> dict:
        """30 人月の EC サイトを、1 人 + 10 体(爆速の進め方)がこの仕事だけに専念して作る 1 回の計算の記録(前編用)。"""
        if self._big is None:
            cfg = self.cfg
            arch = cfg["business"]["solo"]["archetypes"]["claude_fast_big"]
            ai = {**cfg["styles"][arch["style"]]["ai"], **arch.get("ai_over", {})}
            pm = next(p["pm"] for p in arch["phases"] if "pm" in p) if any("pm" in p for p in arch["phases"]) else 30
            self._big = T.record(cfg, cfg["business"]["solo"]["genre"], pm, False, {"humans": 1, "ai_users": 1, "agents_per_user": arch["agents"]}, cfg["seed"], {"ai": ai})
        return self._big

    def months(self, key: str) -> float:
        return self.traces[key]["hours"] / 160.0

    def busy(self, key: str) -> float:
        fr = self.traces[key]["frames"]
        return sum(sum(1 for a in per if a) for f in fr for per in f["agents"]) / len(fr)

    def escaped_n(self, key: str) -> int:
        return int(self.traces[key]["result"]["n_escaped"])


class Show:
    def __init__(self, edition: str = "part1"):
        self.edition = edition
        self._t = 0.0
        self.d = Data()
        self.c = Canvas((1920, 1080))
        self.fps = self.d.video["fps"]
        self.prod: Production | None = None
        self.telop = ""
        self._office: dict = {}
        self._poc: dict = {}
        self.stages_anim = Stages(self.d.cfg, self.fps)
        self.brooks = Brooks(OUT, self.fps)

    # ------------------------------------------------------------ 部品

    def band(self, text: str, y: float = 78, px: float = 46, x: float = 760, color: str = "#ffffff", bg: str = INK) -> None:
        """画面下のテロップ(帯)。"""
        if not text:
            return
        px = min(px, 1380 / (len(text) + 1))
        w = px * (len(text) + 1.5)
        self.c.rrect(x - w / 2, y - px * 0.95, w, px * 1.9, bg, r=px * 0.5, alpha=0.92)
        self.c.text(x, y, text, px, color, weight="bold")

    def head(self, text: str, sub: str = "") -> None:
        self.c.text(40, 1036, text, 44, INK, ha="left", weight="bold")
        if sub:
            self.c.text(1880, 1040, sub, 22, GREY, ha="right")

    def office(self, key: str, anim_seconds: float, hold: float) -> Office:
        if key not in self._office:
            tr = self.d.traces[key]
            title = next(t for k, _, t in CASES if k == key).format(m=tr.get("managers", 0))
            self._office[key] = Office(tr, title, self.fps, len(tr["frames"]) / anim_seconds, self.d.horizon, hold)
        return self._office[key]

    def pocs(self, seconds: float) -> dict:
        if not self._poc:
            n = int(seconds * self.fps) + 2
            self._poc = {k: cls(20261218, n, self.fps) for k, cls in poc.SHOWS.items()}
        return self._poc

    # ------------------------------------------------------------ 場面

    def _office_scene(self, key, t, cues, T_):
        off = self.office(key, cues[-1], T_ - cues[-1] + 1.0)   # 最後のセリフの頭で検収になるように、時間の進み方を決める
        off.caption = self.telop or None
        off.frame(self.c, int(t * self.fps))

    def office_human(self, t, cues, T_):
        self._office_scene("human", t, cues, T_)

    def office_all(self, t, cues, T_):
        self._office_scene("all", t, cues, T_)

    def office_solo(self, t, cues, T_):
        self._office_scene("solo", t, cues, T_)

    def sns(self, t, cues, T_):
        """導入: 解説役が SNS で「AI で爆速開発」の投稿を見かける。投稿は架空のもの(実在の人・サービスをまねない)。"""
        c = self.c
        c.begin("#d6dee7")
        k = max(0, self.prod.line_at(self._scene, t))
        c.rrect(170, 150, 1180, 880, "#ffffff", "#c9d1da", 2, 26)
        c.text(210, 985, "タイムライン", 34, INK, ha="left", weight="bold")
        c.text(1310, 985, "※ 画面の投稿は架空のもの", 22, GREY, ha="right")
        c.line([170, 1350], [948, 948], "#dfe5ec", 2)
        posts = [("#e07b39", "速", "AIすごい速報", "たった今", 0.0,
                  ["【衝撃】AI エージェントを 10 体並べたら、", "3 か月かかる開発が 3 日で終わった……!", "もう開発は 1 人でいい。まだ人力で消耗してるの?", "#爆速開発 #神アプデ"], (1280, 5400, 21000)),
                 ("#3182bd", "億", "ひとり開発で不労所得", "3 分前", cues[1] + 2.2 if len(cues) > 1 else 3.0,
                  ["エージェントに任せて寝てるだけで納品完了。", "1 人で月 10 件請ければ、年収は……(以下略)"], (310, 1900, 8800))]
        y = 900
        for color, mark, name, when, t0, body, counts in posts:
            a = smooth((t - t0) / 0.6)
            h = 150 + 56 * len(body)
            if a > 0.02:
                c.circle(250, y - 46, 38, color, alpha=a)
                c.text(250, y - 46, mark, 38, "#ffffff", weight="bold", alpha=a)
                c.text(310, y - 30, name, 32, INK, ha="left", weight="bold", alpha=a)
                c.text(310 + 34 * len(name) + 20, y - 30, when, 24, GREY, ha="left", alpha=a)
                for n, row in enumerate(body):
                    tag = row.startswith("#")
                    c.text(310, y - 92 - n * 56, row, 36 if not tag else 30, "#2b6cb0" if tag else INK, ha="left", weight="normal" if tag else "bold", alpha=a)
                grow = 0.35 + 0.65 * smooth((t - t0) / max(T_ - t0, 1.0))
                for n, (label, v) in enumerate(zip(("返信", "拡散", "いいね"), counts)):
                    c.text(330 + n * 300, y - h + 30, f"{label} {int(v * grow):,}", 26, RED if n == 2 else GREY, ha="left", weight="bold" if n == 2 else "normal", alpha=a)
                c.line([200, 1320], [y - h - 6, y - h - 6], "#dfe5ec", 2, alpha=a)
            y -= h + 40
        if k >= 2:      # 「でも、本当に?」
            c.rrect(172, 152, 1176, 794, "#ffffff", r=24, alpha=0.78)      # 投稿を薄くして、札を目立たせる
            c.rrect(300, 470, 920, 170, "#fff3c4", "#c9a227", 4, 24)
            c.text(760, 555, "本当に 大儲けできる?  → 検証する", 50, INK, weight="bold")

    def _three(self, focus: int, title: str, sub: str, done: int = -1, foot: str = "") -> None:
        """3 本の動画の案内。focus 番目の札を目立たせ、done 番目には「この動画」の印を付ける。"""
        c = self.c
        c.begin()
        self.head(title, sub)
        cards = [("前編", "1 人で爆速開発を やってみたら", ["1 人で請け負う開発者の", "3 年間のお金"], "#e07b39"),
                 ("後編", "チームの開発は 速くなるのか", ["人と AI エージェントの", "チームを比べる"], TEAL),
                 ("番外編", "ものすごく大きな 開発で試算", ["銀行の巨大なシステムに", "AI エージェントを使ったら"], "#7768ae")]
        for n, (label, name, body, col) in enumerate(cards):
            x, on = 70 + n * 470, focus in (n, 3)
            c.rrect(x, 330, 430, 520, "#ffffff", col if on else "#c9c5b8", 6 if on else 2, 24, alpha=1.0 if on else 0.55)
            c.rrect(x, 760, 430, 90, col, r=24, alpha=1.0 if on else 0.45)
            c.rect(x, 760, 430, 40, col, alpha=1.0 if on else 0.45)
            c.text(x + 215, 806, label, 44, "#ffffff", weight="bold")
            a, b = name.rsplit(" ", 1)
            c.text(x + 215, 670, a, 36, INK if on else GREY, weight="bold")
            c.text(x + 215, 615, b, 36, INK if on else GREY, weight="bold")
            for m, row in enumerate(body):
                c.text(x + 215, 500 - m * 44, row, 27, GREY)
            if n == done:
                c.text(x + 215, 375, "この動画", 30, "#ffffff", box=col, weight="bold")
            if n < 2:
                c.text(x + 450, 590, "▶", 30, "#b9b5a8")
        if foot:
            c.text(760, 250, foot, 30, INK, weight="bold")

    def plan(self, t, cues, T_):
        k = max(0, self.prod.line_at(self._scene, t))
        self._three(0, "この動画は 3 本立て", "見たいところからどうぞ", done=0, foot="後編・番外編は 概要欄のリンクから")

    def manager(self, t, cues, T_):
        """エージェントにエージェントを管理させる方式(1 人 + 10 体)。"""
        d = self.d
        k = self.prod.line_at(self._scene, t)
        esc = lambda ck: (f"残存バグ {d.escaped[ck]:.1f} 倍", RED)
        self._bars("管理役を置かずに、人が 10 体を直接見たら", "人だけのチーム = 1。管理役の効き方の設定値は仮定",
                   [("1 人 + 10 体(管理役なし。人が 10 体に直接指示)", esc("solo"), d.speed["solo"], 1),
                    (f"1 人 + 10 体(うち管理役 {d.n_mgr} 体)", esc("solo_manager"), d.speed["solo_manager"], 0),
                    ("1 人 + 10 体(管理役 + 資料づくりも AI + 人は最終確認だけ)", esc("solo_manager_full"), d.speed["solo_manager_full"], 2),
                    ("全員 AI のチーム(資料づくりも AI + 人は最終確認だけ)", esc("all_full"), d.speed["all_full"], 3)], k, cues, t, x0=860, sx=290)

    def inhouse(self, t, cues, T_):
        """自社開発(顧客がいない場合)。"""
        d = self.d
        k = self.prod.line_at(self._scene, t)
        was = lambda ck: (f"顧客がいる場合: 新規 {d.speed[ck][0]:.2f} 倍・既存 {d.speed[ck][1]:.2f} 倍", GREY)
        self._bars("自社開発なら", "自社開発の人だけのチーム = 1。顧客の都合の最短期間と回答待ちを無くした計算",
                   [("全員 AI(全部任せて全部確認)", was("all"), d.inhouse["all"], 1),
                    ("全員 AI(資料づくりも AI + 人は最終確認だけ)", was("all_full"), d.inhouse["all_full"], 2),
                    (f"1 人 + 10 体(うち管理役 {d.n_mgr} 体)", was("solo_manager"), d.inhouse["solo_manager"], 3),
                    ("1 人 + 10 体(管理役 + 資料づくりも AI + 人は最終確認だけ)", was("solo_manager_full"), d.inhouse["solo_manager_full"], 3)], k, cues, t, x0=860, sx=290)

    def opening(self, t, cues, T_):
        off = self.office("solo_open", T_ * 0.98, 1.0) if "solo_open" in self._office else None
        if off is None:
            tr = self.d.traces["solo"]
            off = self._office["solo_open"] = Office(tr, "1 人 + エージェント 10 体", self.fps, len(tr["frames"]) / (T_ * 0.98), self.d.horizon, 1.0)
        off.caption = None
        off.frame(self.c, int(t * self.fps))
        self.c.rect(0, 0, 1920, 1080, "#dde4df", alpha=0.35)
        self.c.text(1880, 960, "ダイジェスト", 30, "#ffffff", ha="right", box=RED, weight="bold")

    def title(self, t, cues, T_):
        c = self.c
        c.begin()
        c.text(760, 760, TITLE, 72, INK, weight="bold")
        c.text(760, 650, {"part1": "前編: 1 人で請け負う開発者の 3 年間", "part2": "後編: 人と AI エージェントの開発チームを比べる", "extra": "番外編: 銀行の巨大システムを AI にやらせたら"}[self.edition], 50, INK, weight="bold")
        c.rrect(120, 250, 1280, 30, "#c3cbc5", r=14)
        person(c, 230, 280, 1.5, CUSTOMER, "talk", t * 1.5, tie=True)
        person(c, 480, 280, 1.5, PEOPLE[0], "work", t * 2)
        person(c, 700, 280, 1.5, PEOPLE[1], "think", t * 2 + 0.4)
        for k in range(4):
            robot(c, 930 + k * 135, 280, 1.5, PEOPLE[k // 2], "work" if (int(t * 0.7) + k) % 3 else "idle", t * 2.5 + k * 0.3, tool=(None, "magnifier", "check", "wrench")[k])

    def genres(self, t, cues, T_):
        c = self.c
        c.begin()
        shows = self.pocs(T_)
        i = int(t * self.fps)
        k = self.prod.line_at(self._scene, t)
        keys = list(poc.SHOWS)
        if 1 <= k <= 4:
            g = self.d.cfg["genres"][keys[k - 1]]
            self.head(g["name"], f"設定値(実装 = 100): 要件定義 {g['req_ratio'] * 100:.0f}・設計 {g['spec_ratio'] * 100:.0f}・検証 {g['test_ratio'] * 100:.0f} / 検証を任せられる割合 {g['auto_share'] * 100:.0f}%")
            shows[keys[k - 1]].draw(poc.View(c, 40, 170, 1.5), i)
        else:
            self.head("開発するものは 4 種類", "画面は、ジャンルを伝えるための見本(分析で扱う案件そのものではない)")
            for n, key in enumerate(keys):
                shows[key].draw(poc.View(c, 40 + (n % 2) * 725, 170 + (1 - n // 2) * 408, 0.755), i)

    def stages(self, t, cues, T_):
        k = max(0, min(len(cues) - 1, int(np.searchsorted(cues, t, side="right")) - 1))
        end = cues[k + 1] if k + 1 < len(cues) else T_
        self.stages_anim.frame_at(self.c, k, min(1.0, max(0.0, (t - cues[k]) / (end - cues[k]))), t, self.telop or None)

    def _slide(self, title: str, rows: list[tuple[str, str]], note: str = "", conf: bool = False, page: str = "") -> None:
        c = self.c
        self._paper(title, "", page=page, conf=conf)
        for n, (a, b) in enumerate(rows):
            y = 800 - n * (640 / max(len(rows), 4))
            c.text(130, y, a, 40, INK, ha="left", weight="bold")
            if b:
                c.text(130, y - 52, b, 29, GREY, ha="left")
        if note:
            c.text(120, 224, note, 22, GREY, ha="left")

    def _table(self, title: str, rows: list[tuple[str, str, str, int]], k: int, note: str = "") -> None:
        """前提を並べるスライド。rows: (項目, 値, 根拠, 何番目のセリフから出すか)。"""
        c = self.c
        c.begin("#34424f")
        c.rrect(70, 190, 1400, 800, "#ffffff", r=20)
        c.rect(70, 880, 1400, 8, TEAL)
        c.text(120, 936, title, 50, INK, ha="left", weight="bold")
        step = 620 / max(len(rows), 4)
        for n, (name, value, basis, at) in enumerate(rows):
            if k < at:
                continue
            y = 810 - n * step
            c.text(130, y, name, 34, INK, ha="left", weight="bold")
            c.text(1420, y, value, 38, TEAL, ha="right", weight="bold")
            if basis:
                c.text(130, y - 50, basis, 26, GREY, ha="left")
            if n < len(rows) - 1:
                c.line([130, 1420], [y - 86, y - 86], "#e3dfd2", 1.5)
        if note:
            c.text(120, 224, note, 22, GREY, ha="left")

    def _price_rows(self, at: int = 0) -> list[tuple[str, str, str, int]]:
        """人件費と AI の料金の単価(設定値)と根拠。"""
        cfg = self.d.cfg
        ai = cfg["ai"]
        return [("人件費", f"技術者 1 人月 {cfg['cost']['human_yen_month'] / 1e4:.0f} 万円", "JUAS ソフトウェアメトリックス調査 2025。役割や熟練度では分けず、一律", at),
                ("AI の料金(席)", f"使う人 1 人あたり 月 {ai['seat_yen_month']:,} 円", "Claude の Team プレミアム席 月 125 ドルを、1 ドル 150 円で換算", at),
                ("AI の料金(従量)", f"人の実装 1 時間ぶんの仕事で {ai['agent_hour_yen'] / ai['agent_speed']:.0f} 円", "1 人 + 16 体で C コンパイラを作った事例(約 2 万ドル)から換算。事例 1 つからの値で、仮定を含む", at)]

    def cost(self, t, cues, T_):
        """後編: 費用の比(結果)。単価と式は、学会の場面(method)で見せる。"""
        d = self.d
        k = max(0, self.prod.line_at(self._scene, t))
        row = lambda name, ck, at: (name, f"新規 {d.cost[ck][0]:.2f} 倍・既存 {d.cost[ck][1]:.2f} 倍", f"このうち AI の料金は {d.ai_fee_share[ck] * 100:.0f}%(残りは人件費)", at)
        self._table("結果: 開発の費用(人だけのチーム = 1)", [row("全員 AI(全部任せて全部確認)", "all", 0), row("全員 AI(資料も AI + 人は最終確認)", "all_full", 0),
                                                   row("1 人 + 10 体(同じ進め方)", "solo_full", 0),
                                                   ("従量料金の単価は 事例 1 つからの換算", "", "失敗のやり直しや検査役の分も数えているが、使い方によってはもっとかかる。単価を振った計算はしていない", 1)], k,
                    "費用 = 人件費 + AI の料金。要件定義から検収まで。ジャンル 4 種 × 規模 3 種の平均。1 人 + 10 体は安いが、期間は長い")

    def money(self, t, cues, T_):
        """前編: お金の前提と、3 年間の AI の料金。"""
        d = self.d
        so, ai, ar = d.cfg["business"]["solo"], d.cfg["ai"], d.arch
        k = 1                                                    # セリフは 1 つ。表は最初から全部出す
        fee = lambda key: f"{ar[key]['name'].replace('Claude', 'AI')}: 入金 {man(ar[key]['cash_med'])}・AI {man(ar[key]['ai_cost_med'])}"
        self._table("お金の前提", [("請負の金額", f"見積もりの 1 人月あたり {so['price_per_pm'] / 1e4:.0f} 万円", "フリーランスの月額単価 77〜81 万円(2026 年の調査)から。爆速の人は 2 割引き", 0),
                               ("手取り", "入金 − AI の料金", "生活費・経費・税金は引いていない", 1),
                               ("AI の料金", f"月 {ai['seat_yen_month']:,} 円 + 実装 1 時間ぶん {ai['agent_hour_yen'] / ai['agent_speed']:.0f} 円", "開発のモデルと同じ。従量の単価は、事例 1 つからの換算(仮定を含む)", 1),
                               ("不具合対応の金額", f"対応の時間 × 1 時間 {so['price_per_pm'] / 160:,.0f} 円", "請負の単価(1 人月の金額 ÷ 160 時間)。手取りから引いた額を、別に見せる", 1),
                               ("3 年間の合計(中央値)", "", fee("claude_steady") + " / " + fee("claude_fast_big").replace("爆速・30 人月の仕事にも手を出す", "爆速・30 人月も"), 1)], k,
                    "出典は概要欄のリンク先(sources.md)。設定値は config/default.yaml")

    def x_cost(self, t, cues, T_):
        """番外編: 費用の内訳(人件費と AI の料金)。"""
        d = self.d
        B, ref = d.bank, d.bank_ref
        k = max(0, self.prod.line_at(self._scene, t))
        oku = lambda v: f"{v / 1e8:,.0f} 億円"
        row = lambda key, name, at: (name, f"人 {oku(B[key]['cost_human'])} + AI {oku(B[key]['cost_ai'])}", f"AI の料金は 費用の {B[key]['cost_ai'] / B[key]['cost'] * 100:.1f}%", at)
        self._table("費用の内訳と前提", [("人件費の単価", f"1 人月 {d.cfg['cost']['human_yen_month'] / 1e4:.0f} 万円", f"JUAS ソフトウェアメトリックス調査 2025。実例を割り戻すと 1 人月 約 {ref['cost_yen'] / ref['human_pm'] / 1e4:.0f} 万円(報道の数字から)", 0),
                                  ("人だけ 4000 人", f"人 {oku(B['human']['cost_human'])}", "", 0),
                                  row("all_full", "4000 人 全員 AI(工夫した進め方)", 1), row("half_full", "2000 人 全員 AI(同じ進め方)", 1)], k,
                    f"AI の料金 = 席(1 人 月 {d.cfg['ai']['seat_yen_month']:,} 円)+ 従量(実装 1 時間ぶん {d.cfg['ai']['agent_hour_yen'] / d.cfg['ai']['agent_speed']:.0f} 円。事例 1 つからの換算)")

    def x_defects(self, t, cues, T_):
        """番外編: 混入した欠陥と、残存バグの件数。"""
        B = self.d.bank
        k = max(0, self.prod.line_at(self._scene, t))
        man_ = lambda v: f"{v / 1e4:,.0f} 万件" if v >= 1e5 else f"{v / 1e4:,.1f} 万件"
        row = lambda key, name, at: (name, f"混入 {man_(B[key]['defects'])} → 残存 {man_(B[key]['escaped'])}", f"作業 100 件あたりの残存 {100 * B[key]['escaped'] / B[key]['tasks']:.1f} 件", at)
        self._table("欠陥の件数", [row("human", "人だけ 4000 人", 0), row("all", "4000 人 全員 AI(全部任せて全部確認)", 1),
                                 row("all_full", "4000 人 全員 AI(工夫した進め方)", 2), row("half_full", "2000 人 全員 AI(同じ進め方)", 2)], k,
                    "混入 = 実装で入り込んだ欠陥。残存 = どの工程でも見つからず、納品後に残る欠陥。条件ごとに 1 回の計算")

    def x_system(self, t, cues, T_):
        """番外編: 銀行の勘定系のイメージと、巨大になる理由。数値は出さない(一般的な説明)。"""
        c = self.c
        k = max(0, self.prod.line_at(self._scene, t))
        c.begin()
        self.head("銀行の勘定系とは", "一般的な説明の絵。特定の銀行のシステムを表すものではない")
        cx, cy = 470, 560
        around = [("ATM", 175, 850), ("支店の窓口", 470, 900), ("ネットバンキング", 765, 850), ("ほかの銀行との決済", 800, 560),
                  ("口座振替・給与振込", 765, 270), ("行内のほかのシステム", 470, 220), ("融資・外国為替", 175, 270), ("コンビニ・提携先", 150, 560)]
        if k >= 1:
            for n, (name, x, y) in enumerate(around):
                a = smooth((t - cues[1] - n * 0.35) / 0.5)
                if a > 0.02:
                    c.line([cx, x], [cy, y], "#9aa3ad", 3, alpha=a)
                    c.rrect(x - 145, y - 34, 290, 68, "#ffffff", "#7a8fa6", 2.5, 14, alpha=a)
                    c.text(x, y, name, 25, INK, weight="bold", alpha=a)
        c.rrect(cx - 170, cy - 110, 340, 220, "#2d5a3d", r=22)
        c.text(cx, cy + 60, "勘定系", 50, "#ffffff", weight="bold")
        c.text(cx, cy, "口座の元帳", 30, "#ffffff", weight="bold")
        c.text(cx, cy - 50, "預金・振込・融資", 26, "#d7e6da")
        why = [(1, "つながる先が多い", "決めること・確かめることが増える"), (2, "止められない・1 円も間違えられない", "確かめる量がとても多くなる"),
               (2, "商品・手続きの種類が多い", "何十年ぶんの決まりごとが積み重なっている"), (3, "いま動いているシステムからの移し替え", "口座のデータを移し、切り替える")]
        c.text(960, 940, "なぜ巨大になるのか", 36, INK, ha="left", weight="bold")
        for n, (at, head, sub) in enumerate(why):
            if k < at:
                continue
            y = 850 - n * 130
            c.circle(985, y, 20, TEAL)
            c.text(985, y, str(n + 1), 26, "#ffffff", weight="bold")
            c.text(1025, y, head, 29, INK, ha="left", weight="bold")
            c.text(1025, y - 44, sub, 23, GREY, ha="left")
        if k >= 3:
            c.rrect(950, 215, 540, 100, "#fff3c4", "#c9a227", 2.5, 14)
            c.text(970, 285, "このモデルに入れているのは", 23, INK, ha="left", weight="bold")
            c.text(970, 245, "仕事の量と、既存のシステムがあること だけ", 23, INK, ha="left")

    def _paper(self, title: str, tag: str, note: str = "", page: str = "", conf: bool = True) -> None:
        """スライドの枠。conf=True は学会発表風(暗い会場、生成りの紙、上に学会名の帯。テーマ001 の学会の場面と同じ作り)。"""
        c = self.c
        if conf:
            c.begin("#161a1f")
            c.rect(64, 184, 1412, 812, "#000000")
            c.rect(70, 190, 1400, 800, "#f6f4ec")
            c.rect(70, 944, 1400, 46, CONF_GREEN)
            c.text(96, 967, CONFERENCE[self.edition], 24, "#ffffff", ha="left")
            if page:
                c.text(1444, 967, page, 22, "#ffffff", ha="right")
            if title:
                c.text(120, 892, title, 46, CONF_GREEN, ha="left", weight="bold")
            if tag:
                c.text(1430, 896, tag, 22, GREY, ha="right")
        else:
            c.begin("#34424f")
            c.rrect(70, 190, 1400, 800, "#ffffff", r=20)
            c.rect(70, 880, 1400, 8, TEAL)
            c.text(120, 936, title, 50, INK, ha="left", weight="bold")
            if tag:
                c.text(1430, 940, tag, 24, GREY, ha="right")
        if note:
            c.text(120, 224, note, 22, GREY, ha="left")

    def _axes(self, x0, y0, w, h, xt, yt, xlabel, ylabel, title=""):
        """小さなグラフの枠。xt・yt は (0〜1 の位置, 目盛りの文字) の並び。"""
        c = self.c
        c.rect(x0, y0, w, h, "#f7f5ee")
        for u, lab in xt:
            c.line([x0 + w * u, x0 + w * u], [y0, y0 + h], "#dedad0", 1.2)
            c.text(x0 + w * u, y0 - 20, lab, 21, GREY)
        for u, lab in yt:
            c.line([x0, x0 + w], [y0 + h * u, y0 + h * u], "#dedad0", 1.2)
            c.text(x0 - 12, y0 + h * u, lab, 21, GREY, ha="right")
        c.line([x0, x0, x0 + w], [y0 + h, y0, y0], INK, 2)
        c.text(x0 + w / 2, y0 - 52, xlabel, 23, INK)
        c.text(x0, y0 + h + 22, ylabel, 23, INK, ha="left")
        if title:
            c.text(x0 + w / 2, y0 + h + 62, title, 26, INK, weight="bold")

    def _bullets(self, rows, x=120, y=800, step=128, px=33):
        for n, (a, b) in enumerate(rows):
            self.c.text(x, y - n * step, a, px, INK, ha="left", weight="bold")
            if b:
                self.c.text(x, y - n * step - 46, b, 24, GREY, ha="left")

    def method(self, t, cues, T_):
        from devsim.model import agent_success_prob, coordination_overhead
        d, cfg, c = self.d, self.d.cfg, self.c
        P, A, Lc, G = cfg["process"], cfg["ai"], cfg["lifecycle"], cfg["genres"]
        line = max(0, self.prod.line_at(self._scene, t))
        slides = METHOD_SLIDES[self.edition]
        k = slides[min(line, len(slides) - 1)]                      # セリフの番号 → スライドの番号
        first = slides.index(k)                                     # そのスライドの最初のセリフ
        order = sorted(set(slides))
        no = order.index(k) + (0 if 0 in order else 1)              # スライドの見出しの番号(表題は 0)
        g = smooth((t - cues[first]) / 1.5)                         # グラフを左から描いていく
        cn, ce = d.cal[False], d.cal[True]
        page = f"{order.index(k) + 1} / {len(order)}"
        if k == 0:
            self._paper("", "", page=page)
            c.text(770, 740, "AI エージェントを用いて 1 人で開発を請け負う開発者の収支に関する", 40, INK, weight="bold")
            c.text(770, 630, "数値的検討", 76, CONF_GREEN, weight="bold")
            c.text(770, 470, "○ ずんだもん", 40, INK, weight="bold")
            c.text(770, 330, "キーワード：マルチエージェントシミュレーション、請負、納期、欠陥、評判", 26, GREY)
        elif k == 1:
            self._paper(f"{no}. モデルの概要", "マルチエージェントシミュレーション", page=page, note="設定値は config/default.yaml、根拠は sources.md(概要欄のリンク先)")
            self._bullets([("1 ステップ = 人の稼働 1 時間", "人とエージェントが、待ち行列の作業を取り合って進める"),
                           ("人: 下流の仕事から先に片づける", "手が空いたら、エージェントに指示を出す。最後に新しい仕様に手を付ける"),
                           ("エージェント: 人の指示で動き、人の確認を待つ", f"人の 1 時間のあいだに、{A['agent_speed']:g} 時間ぶんの実装を進める"),
                           (f"{len(cfg['configs'])} 通りの体制・進め方 × 規模 3 × ジャンル 4 × 新規 / 既存", f"乱数だけを変えて {cfg['n_seeds']} 回ずつ。同じ設定からは同じ結果が出る")], y=806, step=118)
            x0, y0, w, h = 1010, 590, 400, 180                      # 作業 1 件の大きさの分布
            lo, hi = math.log(P["task_min_h"]), math.log(P["task_max_h"])
            self._axes(x0, y0, w, h, [((math.log(v) - lo) / (hi - lo), f"{v:g}") for v in (1, 8, 80)], [], "作業 1 件の実装時間 [時間]", "", "作業の大きさ: 対数正規分布")
            us = np.linspace(0, g, 80)
            pdf = np.exp(-((lo + (hi - lo) * us - math.log(P["task_median_h"])) ** 2) / (2 * P["task_sigma"] ** 2))
            c.line(list(x0 + w * us), list(y0 + h * 0.92 * pdf), TEAL, 4)
            c.text(x0 + w * (math.log(P["task_median_h"]) - lo) / (hi - lo), y0 + h * 0.5, f"中央値 {P['task_median_h']:g} 時間", 22, TEAL, weight="bold")
            names = ["仕様・設計", "実装", "確認", "レビュー", "検証", "完了"]
            for n, name in enumerate(names):                         # 作業 1 件の状態の移り変わり
                x = 150 + n * 205
                c.rrect(x, 268, 160, 60, "#e3f1ef" if n < 5 else "#e6f3e6", INK, 2, 12)
                c.text(x + 80, 298, name, 26, INK, weight="bold")
                if n < 5:
                    c.poly([(x + 168, 310), (x + 168, 286), (x + 196, 298)], "#8a8678")
            c.line([150 + 4 * 205 + 80, 150 + 4 * 205 + 80, 150 + 205 + 80, 150 + 205 + 80], [334, 356, 356, 334], RED, 3)
            c.poly([(150 + 205 + 70, 338), (150 + 205 + 90, 338), (150 + 205 + 80, 326)], RED)
            c.text(150 + 2.5 * 205 + 80, 376, "欠陥が見つかると 手直し", 23, RED, weight="bold")
        elif k == 2:
            self._paper(f"{no}. エージェントが失敗する確率", "モデルの式", page=page, note="形は METR の「やり遂げられる作業の長さ」の報告から。h50 の値は仮定")
            c.text(480, 760, r"$p(L)=\frac{1}{1+(L/h_{50})^{s}}$", 64, INK)
            self._bullets([(f"p: 人の助けなしに やり遂げる確率", f"h50 = {A['horizon_h']:g} 時間(50% でやり遂げられる長さ)、s = {A['horizon_slope']:g}"),
                           ("L: エージェントにとっての作業の長さ", f"実装時間 × ジャンルの倍率({min(v['novelty'] for v in G.values()):g}〜{max(v['novelty'] for v in G.values()):g})× 既存コードの倍率"),
                           ("失敗したら 人が立て直す", f"立て直しの手間 = 実装時間の {A['rescue_ratio'] * 100:.0f}%")], y=600, step=120)
            x0, y0, w, h = 990, 420, 420, 360
            lo, hi = math.log(1.0), math.log(80.0)
            self._axes(x0, y0, w, h, [((math.log(v) - lo) / (hi - lo), f"{v:g}") for v in (1, 8, 80)], [(v, f"{v * 100:.0f}%") for v in (0, 0.5, 1.0)], "作業の長さ L [時間]", "やり遂げる確率 p")
            us = np.linspace(0, g, 80)
            c.line(list(x0 + w * us), [y0 + h * agent_success_prob(math.exp(lo + (hi - lo) * u), A["horizon_h"], A["horizon_slope"]) for u in us], TEAL, 4)
            if g > 0.6:
                c.circle(x0 + w * (math.log(A["horizon_h"]) - lo) / (hi - lo), y0 + h * 0.5, 9, RED)
                c.text(x0 + w * (math.log(A["horizon_h"]) - lo) / (hi - lo) + 16, y0 + h * 0.5 + 26, f"{A['horizon_h']:g} 時間で 50%", 23, RED, ha="left", weight="bold")
        elif k == 3:
            ec = G["ec"]
            self._paper(f"{no}. 欠陥の混入と発見", "モデルの式", page=page, note="右の図は式から求めた期待値(EC サイト・新規・全部任せて全部確認)。混入率は文献の幅が広く、中ほどに置いた仮定")
            c.text(120, 780, "混入", 30, INK, ha="left", weight="bold")
            c.text(480, 780, r"$n \sim \mathrm{Poisson}(\lambda L)$", 54, INK)
            c.text(120, 720, f"λ = {P['defects_per_h']:g} 件 / 実装 1 時間。L: 実装時間", 24, GREY, ha="left")
            c.text(120, 684, f"エージェントが書くと {A['defect_factor']:g} 倍、既存のコードでは {cfg['existing']['defect_factor']:g} 倍", 24, GREY, ha="left")
            c.text(120, 610, "発見", 30, INK, ha="left", weight="bold")
            c.text(480, 610, r"$k \sim \mathrm{Binomial}(n,\ q)$", 54, INK)
            c.text(120, 550, f"q: 持ち主の確認 {A['check_find']:g}、相互レビュー {P['review_find']:g}", 24, GREY, ha="left")
            c.text(120, 514, f"検証 {ec['test_find']:g}、顧客の受入試験 {Lc['accept_find']:g}", 24, GREY, ha="left")
            c.text(120, 440, "見つからなかった分が「残存バグ」", 33, RED, ha="left", weight="bold")
            c.text(120, 394, "納品のあとで見つかり、保守の手間になる", 24, GREY, ha="left")
            lam = P["defects_per_h"] * P["task_median_h"]
            human = [lam, lam, lam * (1 - P["review_find"])]
            agent = [lam * A["defect_factor"], lam * A["defect_factor"] * (1 - A["check_find"])]
            agent.append(agent[-1] * (1 - P["review_find"]))
            for v in (human, agent):
                v.append(v[-1] * (1 - ec["test_find"]))
                v.append(v[-1] * (1 - Lc["accept_find"]))
            x0, y0, w, h = 990, 400, 430, 340
            top = 3.0
            self._axes(x0, y0, w, h, [((n + 0.5) / 5, lab) for n, lab in enumerate(("実装", "確認", "レビュー", "検証", "受入"))], [(v / top, f"{v:g}") for v in (0, 1, 2, 3)], "この工程のあとに残る欠陥", f"{P['task_median_h']:g} 時間の作業 1 件に残る欠陥 [件]")
            for n in range(5):
                if g * 5 < n + 0.5:
                    break
                xc = x0 + w * (n + 0.5) / 5
                c.rect(xc - 34, y0, 30, h * human[n] / top, "#8a8678")
                c.rect(xc + 4, y0, 30, h * agent[n] / top, TEAL)
            c.rect(x0 + 190, y0 + h - 30, 22, 18, "#8a8678")
            c.text(x0 + 220, y0 + h - 21, "人が実装", 21, INK, ha="left")
            c.rect(x0 + 190, y0 + h - 62, 22, 18, TEAL)
            c.text(x0 + 220, y0 + h - 53, "エージェントが実装", 21, INK, ha="left")
        elif k == 4:
            C = P["coordination"]
            self._paper(f"{no}. 調整の手間と、顧客の都合", "モデルの式", page=page, note="調整の係数は仮定(人だけのチームの期間と工数が、COCOMO II・JUAS の式に近くなることを確かめた)")
            c.text(120, 790, "調整(会議・連絡)に取られる時間の割合", 30, INK, ha="left", weight="bold")
            c.text(130, 716, rf"$c(n)={C['base']:.2f}+{C['per_member']:.2f}\,(g-1)+{C['per_level']:.2f}\,\ell$", 46, INK, ha="left")
            c.text(120, 652, f"n: 人数、g: 同じ組の人数(最大 {C['group_size']} 人)、ℓ: 組織の階層の段数。上限 {C['max'] * 100:.0f}%", 24, GREY, ha="left")
            c.text(120, 548, "顧客と進める工程の、最短の期間", 30, INK, ha="left", weight="bold")
            c.text(130, 474, rf"$T_{{req}}={Lc['req_pace_coef']:g}\,E^{{1/3}},\quad T_{{acc}}={Lc['accept_coef']:g}\,E^{{1/3}}$", 46, INK, ha="left")
            c.text(120, 410, "E: 仕事の量 [人月]、T: 要件定義・受入試験の期間 [月]。JUAS の標準工期 3.23 × E^(1/3) の 20%・16%", 24, GREY, ha="left")
            c.text(120, 320, f"開発中は、仕様変更で 毎月 {Lc['change_rate_month'] * 100:g}% ずつ作業が増える", 30, INK, ha="left", weight="bold")
            x0, y0, w, h = 1060, 560, 350, 220
            lo, hi = 0.0, math.log(4000.0)
            self._axes(x0, y0, w, h, [((math.log(v) - lo) / (hi - lo), f"{v:g}") for v in (1, 7, 49, 4000)], [(v / 0.6, f"{v * 100:.0f}%") for v in (0, 0.3, 0.6)], "人数 n", "調整の割合 c(n)")
            ns = sorted({int(round(math.exp(u))) for u in np.linspace(lo, lo + (hi - lo) * g, 120)})
            c.line([x0 + w * (math.log(n) - lo) / (hi - lo) for n in ns], [y0 + h * coordination_overhead(n, C) / 0.6 for n in ns], TEAL, 4)
        elif k == 5:
            solo_ed = self.edition == "part1"                        # 前編では自社開発を扱わないので、管理役だけ
            self._paper(f"{no}. エージェントの管理" + ("" if solo_ed else "と、自社開発"), "モデルの式", page=page,
                        note="管理役の効き方は仮定(数値の資料は見つからなかった)" if solo_ed else "管理役の効き方と、自社開発の置き方は仮定。実際の AI エージェントにあるサブエージェントなどの賢い仕組みは、単純にして表した")
            self._bullets([("管理役のエージェント: 作業役への指示・やり直し・一次の点検を受け持つ", f"エージェントの {A['manager_share'] * 100:.0f}% を管理役にする(10 体なら {d.n_mgr} 体)。指示の {A['manager_steer'] * 100:.0f}% を肩代わり。失敗の {A['manager_retry'] * 100:.0f}% を見つけて、やり直させる"),
                           ("管理役にも、手間と害がある", f"管理役自身の作業 = 実装の {A['manager_overhead'] * 100:.0f}%。伝言で意図がずれて、作り直しが +{A['manager_redo'] * 100:.0f}%"),
                           ("人に残るのは、仕様を決めることと、最後に確かめること", "ここが律速のままなら、エージェントを増やしても速くならない"),
                           SIMPLE_AGENTS if solo_ed else ("自社開発: 顧客の都合で決まる最短の期間と、回答待ちを無くす", "T_req = T_acc = 0。要件を決める作業・仕様変更・公開の作業は残す")], y=806, step=124)
        elif k == 6:
            self._paper(f"{no}. 工数と費用", "モデルの式", page=page, note="出典は概要欄のリンク先(sources.md)。設定値は config/default.yaml。従量料金の単価を振った計算はしていない")
            c.text(120, 808, "工数", 30, INK, ha="left", weight="bold")
            c.text(250, 808, r"$E=\sum h\,/\,160$", 44, INK, ha="left")
            c.text(700, 808, "人が働いた時間 h の合計 [人月]。待ち時間と会議も含む", 23, GREY, ha="left")
            c.text(120, 716, "費用", 30, INK, ha="left", weight="bold")
            c.text(250, 716, r"$C=c_h\,E\;+\;c_s\,n_{AI}\,T\;+\;c_u\,H$", 44, INK, ha="left")
            c.text(850, 716, "人件費 + AI の料金(席 + 従量)", 26, CONF_GREEN, ha="left", weight="bold")
            c.text(120, 656, "n_AI: AI を使う人数、T: 期間 [月]、H: エージェントが進めた実装の量(人の時間に換算)", 23, GREY, ha="left")
            c.line([120, 1420], [616, 616], "#d8d4c6", 1.5)
            names = (r"$c_h$  人件費", r"$c_s$  AI の料金(席)", r"$c_u$  AI の料金(従量)")
            for n, (_, value, basis, _) in enumerate(self._price_rows()):
                if n == 2 and line < first + 1:
                    break                                            # 従量料金は 2 つ目のセリフで出す
                y = 560 - n * 112
                c.text(130, y, names[n], 32, INK, ha="left", weight="bold")
                c.text(1420, y, value, 34, TEAL, ha="right", weight="bold")
                c.text(130, y - 44, basis, 23, GREY, ha="left")
        elif k == 7:
            self._slide(f"{no}. 実測との突き合わせ", [("開発者 1 人が AI を 1 体使ったときの、時間の変化", "開発の作業だけ。新規の値が実測の範囲に入るように、係数を選んだ"),
                                      (f"新規・小さな仕事   {cn[0]:+.0f}% 〜 {cn[1]:+.0f}%", "実測: −21%(Google の社内実験)、−56%(Copilot で HTTP サーバーを書く課題)"),
                                      (f"既存の大きなコード   {ce[0]:+.0f}% 〜 {ce[1]:+.0f}%", "実測: +19%(METR 2025。経験者・100 万行超のリポジトリ)" + ("" if min(ce) <= 19 <= max(ce) else "。範囲の外で、モデルは AI に甘い可能性")),
                                      ("既存のコードでは、実測の「遅くなった」を再現できていない" if max(ce) < 19 else "1 人あたりの効き方は「合わせた」もの", "")],
                        "出典は概要欄のリンク先(sources.md)", conf=True, page=page)
        else:
            self._slide(f"{no}. 近似の前提", [("設定値の半分以上は、根拠の薄い仮定", "ジャンルの違い、立て直しの手間、管理役の効き方、自社開発の置き方 など"),
                                     ("結果はモデルの振る舞いで、実測ではない", ""),
                                     ("実在の事例の速さは再現できていない", "1 人 + 16 体で 2 週間に 10 万行、という事例より 13〜15 倍遅い"),
                                     ("AI の能力は 2026 年時点の値で固定", "")], conf=True, page=page)

    def p2_method(self, t, cues, T_):
        """前編: 仕事の出入りの計算のしかた。"""
        cfg = self.d.cfg
        A = cfg["business"]["solo"]["archetypes"]
        st, fa = A["claude_steady"]["quote"], A["claude_fast"]["quote"]
        self._paper("仕事の出入りの計算", "開発のモデル + 仕事の出入り", "設定値は config/default.yaml。解約・評判・営業の係数は仮定")
        so = cfg["business"]["solo"]
        self._bullets([("いまの開発のモデルを、案件ごとに 1 つずつ動かす", "1 ステップ = 1 時間。1 人の時間を、営業・かけ持ちの案件・納品後の不具合の対応で分け合う"),
                       ("納期の約束", f"堅実: 自分の実績 × {st['buffer']:g}   /   爆速: 標準工期の 1/{fa['speedup']:g}"),
                       ("評判(次の仕事の取りやすさ)", f"納期どおり × {so['rep_ontime']:g}、遅延 × {so['rep_late']:g}、解約 × {so['rep_cancel']:g}、納品後の不具合 1 件 × {so['rep_incident']:g}"),
                       ("不具合対応の金額 = 対応の時間 × 1 時間あたりの請負の単価", f"1 人月 {so['price_per_pm'] / 1e4:.0f} 万円 ÷ 160 時間 = {so['price_per_pm'] / 160:,.0f} 円。手取りから引いた額も見せる"),
                       (f"3 年間を {cfg['solo_seeds']} 回くり返して、中央値を見る", "月ごとに、入金と AI の料金を記録する")], y=806, step=112)
        self.c.text(1150, 702, r"$T_{std}=3.23\,E^{1/3}$", 46, INK)
        self.c.text(1150, 646, "標準工期 [月](JUAS)。E: 仕事の量 [人月]", 22, GREY)

    def x_method(self, t, cues, T_):
        """番外編の計算のしかた。"""
        d = self.d
        B, ref, Lc, C = d.bank, d.bank_ref, d.cfg["lifecycle"], d.cfg["process"]["coordination"]
        h = B["human"]
        self._paper("計算のしかた", "マルチエージェントシミュレーション(前編と同じモデル)", "条件ごとに 1 回だけの計算(乱数によるばらつきは見ていない)。設定値は config/bank.yaml")
        self._bullets([("前編と同じモデルを、そのまま巨大な規模で動かす", f"1 ステップ = 人の稼働 1 時間。作業は約 {h['tasks'] / 1e4:.0f} 万件。業務基幹システム・既存のコードあり"),
                       ("仕事の量は、実例に合うように決めた", f"人だけ 4000 人で {h['months']:.0f} か月・{h['human_pm'] / 1e4:.1f} 万人月になる量(実例は {ref['months']} か月・{ref['human_pm'] / 1e4:.0f} 万人月)"),
                       ("人が多いと、調整に時間を取られる", f"4000 人では、時間の {h['overhead'] * 100:.0f}% が会議と連絡"),
                       ("顧客の都合と、仕様変更", f"要件定義と受入試験には最短の期間がある。開発中は毎月 {Lc['change_rate_month'] * 100:g}% ずつ作業が増える")], y=806, step=124)
        self.c.text(1110, 584, rf"$c(n)={C['base']:.2f}+{C['per_member']:.2f}\,(g-1)+{C['per_level']:.2f}\,\ell$", 36, INK)
        self.c.text(1110, 478, rf"$T_{{req}}={Lc['req_pace_coef']:g}\,E^{{1/3}},\ \ T_{{acc}}={Lc['accept_coef']:g}\,E^{{1/3}}$", 36, INK)

    # ------------------------------------------------------------ 棒グラフ(後編: チームの比較)

    def _bars(self, title, sub, rows, k, cues, t, x0=640, sx=400):
        """rows: (名前, 補足, (新規, 既存), 何番目のセリフから出すか)。"""
        c = self.c
        c.begin()
        self.head(title, sub)
        c.line([x0 + sx, x0 + sx], [250, 900], INK, 2.5)
        c.text(x0 + sx, 925, "人だけ = 1", 24, INK, weight="bold")
        for m in (0.5, 1.5):
            c.line([x0 + sx * m, x0 + sx * m], [250, 900], "#d5d1c4", 1.5)
            c.text(x0 + sx * m, 925, f"{m:g}", 22, GREY)
        step = 600 / max(len(rows), 4)
        for n, (name, note, vals, at) in enumerate(rows):
            y = 810 - n * step
            c.text(x0 - 20, y + 20, name, 27, INK, ha="right", weight="bold")
            if k < at:
                continue
            if note:
                c.text(x0 - 20, y - 26, note[0], 24, note[1], ha="right", weight="bold")
            g = smooth((t - cues[min(at, len(cues) - 1)]) / 0.8)
            for j, (val, col, lab) in enumerate(zip(vals, (TEAL, "#8fbf9f"), ("新規", "既存"))):
                yy = y + 22 - j * 48
                c.rrect(x0, yy - 19, max(4, sx * val * g), 38, col, r=6)
                c.text(x0 + sx * val * g + 12, yy, f"{lab} {val:.2f} 倍", 26, INK, ha="left", weight="bold")
        self.band(self.telop)

    def results(self, t, cues, T_):
        d = self.d
        k = self.prod.line_at(self._scene, t)
        esc = lambda ck: ((f"残存バグ {d.escaped[ck]:.1f} 倍", RED) if k >= 5 else None)
        self._bars("速さ(人だけのチーム = 1)", "ジャンル 4 種 × 規模 3 種の平均。要件定義から検収まで",
                   [("全員 AI(全部任せて全部確認)", esc("all"), d.speed["all"], 1), ("全員 AI(検証の仕組みを先に作る)", esc("all_oracle"), d.speed["all_oracle"], 2),
                    ("全員 AI(資料づくりも AI + 人は最終確認だけ)", esc("all_full"), d.speed["all_full"], 3),
                    (f"1 人 + 10 体(うち管理役 {d.n_mgr} 体)", esc("solo_manager"), d.speed["solo_manager"], 4), ("1 人 + 10 体(管理役 + 全員 AI と同じ工夫)", esc("solo_manager_full"), d.speed["solo_manager_full"], 4)], k, cues, t, x0=760, sx=340)

    def bank(self, t, cues, T_):
        """銀行の巨大システムの試算(run_bank.py の出力)。期間を 要件定義・開発・受入 に分けた横棒と、工数・費用。"""
        c, d = self.c, self.d
        B, ref = d.bank, d.bank_ref
        k = self.prod.line_at(self._scene, t)
        c.begin()
        self.head("巨大なシステムで試算: 銀行の勘定系の作り直し", "業務基幹・既存あり。条件ごとに 1 回の計算。人数は最初から最後まで一定")
        c.text(40, 968, f"参考にした実例({ref['name']}): 延べ {ref['human_pm'] / 1e4:.0f} 万人月・{ref['months']} か月・{ref['cost_yen'] / 1e8:,.0f} 億円前後(報道による)", 24, GREY, ha="left")
        rows = [("human", "人だけ 4000 人", 1), ("all", "4000 人 全員 AI\n(全部任せて全部確認)", 2), ("all_full", "4000 人 全員 AI\n(資料も AI + 人は最終確認)", 3),
                ("half_full", "2000 人 全員 AI(同じ進め方)", 4), ("quarter_full", "1000 人 全員 AI(同じ進め方)", 5), ("tenth_full", "400 人 全員 AI(同じ進め方)", 5)]
        x0, span, w = 470, 300.0, 640            # 300 か月ぶんを w の幅に描く
        for y_ in (10, 20):
            xx = x0 + w * y_ * 12 / span
            c.line([xx, xx], [250, 905], "#d5d1c4", 1.5)
            c.text(xx, 925, f"{y_} 年", 22, GREY)
        for n, (key, name, at) in enumerate(rows):
            y = 850 - n * 108
            c.text(x0 - 16, y, name, 24, INK, ha="right", weight="bold")
            if k < at:
                continue
            r = B[key]
            g = smooth((t - cues[min(at, len(cues) - 1)]) / 1.0)
            x = x0
            for seg, col in (("req_months", GOLD), ("dev_months", "#5aa469"), ("accept_months", "#7768ae")):
                ww = min(w * r[seg] / span * g, x0 + w + 60 - x)
                if ww > 0:
                    c.rect(x, y - 24, ww, 48, col)
                    x += ww
            if not r["finished"]:
                c.text(x + 14, y, "60 年でも終わらない", 27, RED, ha="left", weight="bold")
            else:
                c.text(x + 14, y + 13, f"{r['months']:.0f} か月({r['months'] / 12:.1f} 年)", 26, INK, ha="left", weight="bold")
                c.text(x + 14, y - 17, f"{r['human_pm'] / 1e4:.1f} 万人月・{r['cost'] / 1e8:,.0f} 億円", 22, GREY, ha="left")
        for n, (name, col) in enumerate((("要件定義", GOLD), ("開発", "#5aa469"), ("受入試験・納品", "#7768ae"))):
            c.rect(470 + n * 190, 216, 26, 20, col)
            c.text(504 + n * 190, 226, name, 21, GREY, ha="left")
        self.band(self.telop)

    def by_condition(self, t, cues, T_):
        d = self.d
        k = self.prod.line_at(self._scene, t)
        if k < 3:
            G = d.cfg["genres"]
            rows = [(G[g]["name"], (f"検証を任せられる割合 {G[g]['auto_share'] * 100:.0f}%", GREY), d.by_genre[g], 0) for g in G]
            self._bars("ジャンルごとの速さ(全員 AI・全部任せて全部確認)", "規模 3 種の平均。業務基幹以外のジャンルの設定値は仮定", rows, k, cues, t)
        else:
            S = d.cfg["sizes"]
            rows = [(f"{S[s]['name']}・全員 AI", None, d.by_size["all"][s], 3) for s in S] + [(f"{S[s]['name']}・1 人 + 10 体(うち管理役 {d.n_mgr} 体)", None, d.by_size["solo_manager"][s], 3) for s in S]
            self._bars("規模ごとの速さ", "ジャンル 4 種の平均。進め方の工夫は入れていない", rows, k, cues, t)

    def _brooks_scene(self, part, plan, t, cues, T_):
        k = max(0, min(len(cues) - 1, int(np.searchsorted(cues, t, side="right")) - 1))
        end = cues[k + 1] if k + 1 < len(cues) else T_
        steps = plan[k]
        p = min(0.999, max(0.0, (t - cues[k]) / (end - cues[k])))
        j = int(p * len(steps))
        self.brooks.frame_at(self.c, part, steps[j], p * len(steps) - j, t, self.telop or None)

    def brooks_people(self, t, cues, T_):
        self._brooks_scene("people", [[0, 1, 2], [3, 4, 5], [6, 7]], t, cues, T_)

    def brooks_agents(self, t, cues, T_):
        self._brooks_scene("agents", [[0, 1], [2, 3, 4, 5, 6, 7], [7], [7]], t, cues, T_)

    # ------------------------------------------------------------ 前編: 1 人で請け負う開発者

    def _money(self, shown: dict, title="手取りの累計(3 年)", peak=False, note="") -> None:
        """手取りの累計の折れ線。shown は 型 → 何か月目まで描くか。"""
        c, d = self.c, self.d
        c.begin()
        self.head(title, f"EC サイトの請負。{d.solo['n']} 回の中央値")
        x0, x1, y0, y1 = 150, 1130, 230, 880
        top = max(max(a["cum_med"]) for a in d.arch.values()) * 1.08
        low = min(min(min(a["cum_med"]) for a in d.arch.values()) * 1.3, -top * 0.04)
        X = lambda m: x0 + (x1 - x0) * m / 36
        Y = lambda v: y0 + (y1 - y0) * (v - low) / (top - low)
        c.rect(x0, y0, x1 - x0, y1 - y0, "#ffffff", "#cfcabb", 1.5)
        for v in range(0, int(top), 5_000_000):
            c.line([x0, x1], [Y(v), Y(v)], "#e3dfd2" if v else INK, 1 if v else 1.5)
            c.text(x0 - 12, Y(v), f"{v / 1e4:,.0f}", 21, GREY, ha="right")
        c.text(x0, y1 + 24, "万円", 21, GREY, ha="left")
        for m in (12, 24, 36):
            c.line([X(m), X(m)], [y0, y1], "#e3dfd2", 1)
            c.text(X(m), y0 - 26, f"{m // 12} 年", 22, GREY)
        labels = []                                             # 線の右端に出す名前と金額(近いものは重ならないように上下へずらす)
        A = d.cfg["business"]["solo"]["archetypes"]
        size = lambda key: "{:g}〜{:g} 人月".format(min(A[key]["phases"][0]["sizes"]), max(A[key]["phases"][0]["sizes"]))
        big_from, big_pm = int(A["claude_fast_big"]["big"]["from_month"]), A["claude_fast_big"]["big"]["pm"]
        what = {"human_small": "エージェントなし",
                "claude_steady": f"エージェント {A['claude_steady']['agents']} 体・人が直接指示",
                "claude_full_steady": f"エージェント {A['claude_full_steady']['agents']} 体・管理役に任せる",
                "claude_fast": f"納期を 1/{A['claude_fast']['quote']['speedup']:g} に短縮・{A['claude_fast']['phases'][0]['parallel']} 件を並列・{size('claude_fast')}",
                "claude_fast_big": f"同じ進め方で、{big_from} か月目に {big_pm} 人月も受ける"}
        happy_until = int(d.arch["claude_fast_big"]["peak3_month_med"])      # 手取りが山になる時期まで万歳
        for key, upto in shown.items():
            a = d.arch[key]
            n = int(upto)
            if n < 1:
                continue
            hot = key in ("claude_fast_big", "claude_fast")
            xs, ys = [X(0)] + [X(m + 1) for m in range(n)], [Y(0)] + [Y(v) for v in a["cum_med"][:n]]
            c.line(xs, ys, SOLO_COLORS[key], 5 if hot else 3.5)
            c.circle(xs[-1], ys[-1], 8, SOLO_COLORS[key])
            if key == "claude_fast_big" and n >= big_from and "claude_fast" in shown:      # 2 本の爆速の線が分かれるところ
                bx, by = X(big_from), Y(a["cum_med"][big_from - 1])
                c.line([bx, bx], [by, y1 - 150], SOLO_COLORS[key], 1.5, ls="--")
                c.circle(bx, by, 7, SOLO_COLORS[key])
                c.text(bx, y1 - 128, f"{big_from} か月目: {big_pm} 人月を受注", 23, SOLO_COLORS[key], ha="left", weight="bold")
            if n >= 36:
                labels.append([Y(a["cum_med"][-1]), f"{a['name']}  {man(a['total_med'])}", SOLO_COLORS[key], what[key]])
            elif key == "claude_fast_big":
                person(c, xs[-1] + 40, ys[-1] + 10, 0.9, PEOPLE[5], "cheer" if n <= happy_until else "slump", self._t * 2, face="smile" if n <= happy_until else "tired")
        labels.sort(key=lambda r: -r[0])
        for i in range(1, len(labels)):
            labels[i][0] = min(labels[i][0], labels[i - 1][0] - 58)
        for y, text, col, sub_ in labels:                       # 名前と金額の下に、その型がほかと何が違うかを 1 行で添える
            c.text(x1 + 14, y, text, 23, col, ha="left", weight="bold")
            c.text(x1 + 14, y - 27, sub_, 19, GREY, ha="left")
        if peak:
            big = d.arch["claude_fast_big"]
            m = int(big["peak3_month_med"])
            c.text(X(m), Y(big["cum_med"][m - 1]) + 215, f"{m} か月目ごろ: 月 {big['peak3_med'] / 1e4:.0f} 万円!", 30, "#ffffff", box=RED, weight="bold")
            c.text(X(m), Y(big["cum_med"][m - 1]) + 168, "(入金が重なった 3 か月の平均)", 21, GREY)
        if note:
            c.text(x0 + 20, y1 - 30, note, 23, GREY, ha="left")
        self.band(self.telop)

    def _progress(self, t, cues, T_, delay: float = 0.0):
        """いまのセリフの番号と、そのセリフの中での進み具合(0〜1)。delay 秒たってから進み始める。"""
        k = max(0, self.prod.line_at(self._scene, t))
        end = cues[k + 1] if k + 1 < len(cues) else T_
        return k, min(1.0, max(0.0, (t - cues[k] - delay) / max(end - cues[k] - 0.8 - delay, 0.5)))

    def novice(self, t, cues, T_):
        """未経験から始める人(経験者とは別枠): 手取りの累計と、1 件も取れずにやめた割合。"""
        c, d = self.c, self.d
        sc, sm = d.novice["novice_school"], d.novice["novice_small"]
        A = d.cfg["business"]["solo"]["archetypes"]["novice_small"]
        k, p = self._progress(t, cues, T_)
        c.begin()
        self.head("未経験から始めたら", f"実績も人脈もない人が、公募の小さな仕事に応募する場合。{d.solo['n']} 回の計算。応募の通りやすさは仮定")
        x0, x1, y0, y1 = 150, 900, 250, 860
        series = [("novice_small", sm["cum_med"], "#2a7f9e", 2), ("novice_school", sc["cum_med_stay"] or sc["cum_med"], "#b07d00", 1)]
        top = max(max(v) for _, v, _, _ in series) * 1.15
        low = min(min(min(v) for _, v, _, _ in series), -sc["upfront_cost"]) * 1.7
        X = lambda m: x0 + (x1 - x0) * m / 36
        Y = lambda v: y0 + (y1 - y0) * (v - low) / (top - low)
        c.rect(x0, y0, x1 - x0, y1 - y0, "#ffffff", "#cfcabb", 1.5)
        step = 500_000 if top < 4e6 else 1_000_000
        for v in range(int(low // step) * step, int(top), step):
            if v < low:
                continue
            c.line([x0, x1], [Y(v), Y(v)], "#e3dfd2" if v else INK, 1 if v else 1.5)
            c.text(x0 - 12, Y(v), f"{v / 1e4:,.0f}", 21, GREY, ha="right")
        c.text(x0, y1 + 24, "手取りの累計(万円)", 21, GREY, ha="left")
        for m in (12, 24, 36):
            c.line([X(m), X(m)], [y0, y1], "#e3dfd2", 1)
            c.text(X(m), y0 - 26, f"{m // 12} 年", 22, GREY)
        for key, cum, col, at in series:
            if k < at:
                continue
            n = max(1, int(36 * p)) if k == at else 36
            xs, ys = [X(0)] + [X(m + 1) for m in range(n)], [Y(0 if key == "novice_small" else -sc["upfront_cost"])] + [Y(v) for v in cum[:n]]
            c.line(xs, ys, col, 4)
            c.circle(xs[-1], ys[-1], 8, col)
        if k >= 1:                                               # 1 件も取れずにやめた人: 講座の代金ぶんの赤字のまま
            q = sc["total_med_quit"] if sc["total_med_quit"] is not None else -sc["upfront_cost"]
            c.line([X(0), X(36)], [Y(q), Y(q)], RED, 3)
            c.text(X(36) - 10, Y(q) - 26, f"1 件も取れずにやめた人  {man(q)}", 22, RED, ha="right", weight="bold")
        xr = 960
        price = lambda z: z * A["solo_over"]["price_per_pm"] / 1e4
        c.text(xr, 850, f"仕事は 1 件 {price(A['phases'][0]['sizes'][0]):.0f}〜{price(A['phases'][-1]['sizes'][-1]):.0f} 万円(ランディングページなど)", 27, INK, ha="left", weight="bold")
        c.text(xr, 808, "予算の大きい会社の仕事には 届かない、と置いた", 23, GREY, ha="left")
        if k >= 1:
            c.rrect(xr - 14, 560, 560, 200, "#fbf3dc", "#b07d00", 2.5, 16)
            c.text(xr, 724, f"高額の講座から始める(最初に {man(sc['upfront_cost'])} 払う)", 26, "#8a6200", ha="left", weight="bold")
            c.text(xr, 672, f"{sc['p_quit'] * 100:.0f}% が 1 件も取れず 半年でやめた", 34, RED, ha="left", weight="bold")
            c.text(xr, 622, f"続けた人の 3 年の手取り  {man(sc['total_med_stay'])}" if sc["total_med_stay"] is not None else "", 27, INK, ha="left", weight="bold")
            c.text(xr, 584, "見せられる実績が無いぶん、応募が通りにくい(仮定)", 21, GREY, ha="left")
        if k >= 2:
            c.rrect(xr - 14, 330, 560, 200, "#e3f1f6", "#2a7f9e", 2.5, 16)
            c.text(xr, 494, "講座に払わず、細かい仕事を続ける", 26, "#1f6079", ha="left", weight="bold")
            c.text(xr, 442, f"3 年の手取り  {man(sm['total_med'])}", 34, INK, ha="left", weight="bold")
            c.text(xr, 392, f"3 年目でも 月 {sm['last12_med'] / 1e4:.0f} 万円・納品 {sm['delivered']:.0f} 件", 27, INK, ha="left", weight="bold")
            c.text(xr, 354, f"応募は {sm['proposals']:.0f} 件。時間の {sm['hours_share']['sales'] * 100:.0f}% が応募", 21, GREY, ha="left")
        if k >= 3:
            c.text(xr, 270, "※ 応募の通りやすさ・評判の上がり方は仮定。結果は前提しだい", 22, RED, ha="left", weight="bold")
        self.band(self.telop)

    def p2_opening(self, t, cues, T_):
        p = min(1.0, t / (T_ * 0.9))
        self._t, self.telop = t, ""
        self._money({"claude_fast_big": 36 * p}, peak=p > 0.5)
        self.c.text(1880, 960, "ダイジェスト", 30, "#ffffff", ha="right", box=RED, weight="bold")

    def recap(self, t, cues, T_):
        self._brooks_scene("agents", [[2, 3, 4, 5, 6], [6]], t, cues, T_)

    def biz(self, t, cues, T_):
        c, d = self.c, self.d
        so, sales = d.cfg["business"]["solo"], d.cfg["business"]["sales"]
        k0, _ = self._progress(t, cues, T_)
        k = max(0, k0 - 2)                                       # 最初の 2 つのセリフは前置き(ここからは経験者の話)
        c.begin()
        self.head("経験者が 1 人で請け負う場合の、仕事の流れ", "経験・人脈・知名度がある人。EC サイトの請負")
        boxes = [("営業", f"提案が通るのは {sales['win_rate'] * 100:.0f}%", "#e8e4d8", 0), ("開発", "要件定義 → 開発 → 受入試験", "#e6f3e6", 0),
                 ("検収・入金", f"1 人月ぶんで {so['price_per_pm'] / 1e4:.0f} 万円", "#e3f1ef", 0), ("保守", f"{so['warranty_months']} か月は無償で直す", "#f7ecd9", 1)]
        xs = [210, 560, 910, 1260]
        for n, (name, note, col, at) in enumerate(boxes):
            on = k == at or (k == 0)
            c.rrect(xs[n] - 150, 560, 300, 260, col, INK if on else "#cfcabb", 4 if on else 1.5, 20)
            c.text(xs[n], 784, name, 40, INK, weight="bold")
            c.text(xs[n], 588, note, 23, INK if on else GREY)
            if n < 3:
                c.poly([(xs[n] + 160, 710), (xs[n] + 160, 670), (xs[n] + 196, 690)], "#8a8678")
        c.line([1260, 1260, 210, 210], [555, 500, 500, 555], "#8a8678", 3)
        c.poly([(196, 550), (224, 550), (210, 566)], "#8a8678")
        c.text(735, 474, "次の仕事へ(評判がよいと取りやすく、遅延・解約・納品後の不具合で取りにくくなる)", 22, GREY)
        at = 3 if k >= 1 else (0 if k0 <= 1 else min(2, int((t - cues[2]) / 3.2)))        # 営業 → 開発 → 検収、2 つ目のセリフで保守
        person(c, xs[at] + 20, 618, 0.85, PEOPLE[0], "talk" if at in (0, 2) else "work", t * 2, face="tired" if k >= 1 else "smile")
        person(c, xs[0] - 80, 618, 0.8, CUSTOMER, "idle", t, tie=True, alpha=1.0 if at == 0 else 0.3)
        if k >= 1:
            c.rrect(330, 250, 820, 170, "#fff1ef", RED, 3, 18)
            c.text(740, 372, f"約束した納期の {1 + so['cancel_grace']:g} 倍を過ぎると", 34, INK, weight="bold")
            c.text(740, 316, f"毎月 {so['cancel_prob_month'] * 100:.0f}% の確率で解約・入金なし", 38, RED, weight="bold")
            c.text(740, 270, "(仮定。数値の資料は見つからなかった)", 22, GREY)
        self.band(self.telop)

    def types(self, t, cues, T_):
        k, _ = self._progress(t, cues, T_)
        self._types_table(t, k)

    def _flash(self, t, cues, k: int, key: str) -> bool:
        """グラフの線を伸ばす前に、型の表を一瞬見せて、これから伸ばす型に印を付ける。表を描いたら True。"""
        if t - cues[k] < FLASH:                               # 場面の頭(最初のセリフの前の間)も表にする
            self._types_table(t, 4, mark=key)
            return True
        return False

    def _types_table(self, t, k: int, mark: str | None = None) -> None:
        """経験者の 5 つの型を、全部並べて見せる(どこが違うかを 1 枚で)。k 列目まで出す。mark の型に印を付ける。"""
        c, d = self.c, self.d
        A = d.cfg["business"]["solo"]["archetypes"]
        keys = ("human_small", "claude_steady", "claude_full_steady", "claude_fast", "claude_fast_big")
        hu, st, fu, fa, bg = (A[k_] for k_ in keys)
        c.begin()
        self.head("比べるのは 5 つの型", FAST_DEF)
        mgr = f"(管理役 {d.n_mgr})"
        size = lambda a_: "{:g}〜{:g} 人月".format(min(a_["phases"][0]["sizes"]), max(a_["phases"][0]["sizes"]))
        par = lambda a_: f"{a_['phases'][0]['parallel']} 件"
        fastq = f"標準工期の 1/{fa['quote']['speedup']:g}"
        rows = [("エージェント", "なし", f"{st['agents']} 体", f"{fu['agents']} 体{mgr}", f"{fa['agents']} 体{mgr}", f"{bg['agents']} 体{mgr}"),
                ("仕様・設計", "人が書く", "半分を任せる", "半分を任せる", "丸投げ", "丸投げ"),
                ("管理のしかた", "—", "人が指示する", "管理役に任せる", "管理役に任せる", "管理役に任せる"),
                ("成果の確認", "—", "全部読む + 検査役", "全部読む + 検査役", f"{fa['ai_over']['rigor'] * 100:.0f}% だけ", f"{bg['ai_over']['rigor'] * 100:.0f}% だけ"),
                ("納期の約束", f"実績 × {hu['quote']['buffer']:g}", f"実績 × {st['quote']['buffer']:g}", f"実績 × {fu['quote']['buffer']:g}", fastq, fastq),
                ("値段", "標準", "標準", "標準", f"{(1 - fa['price_factor']) * 100:.0f}% 引き", f"{(1 - bg['price_factor']) * 100:.0f}% 引き"),
                ("並列で受ける数", par(hu), par(st), par(fu), par(fa), par(bg)),
                ("受ける仕事", size(hu), size(st), size(fu), size(fa), f"+ {bg['big']['from_month']} か月目に {bg['big']['pm']} 人月")]
        hot = {(3, 1), (3, 3), (3, 4), (4, 1), (4, 3), (4, 4), (4, 7)}          # 赤で見せる欄(列, 行)
        tints = ("#ececec", "#e3ecf7", "#e6f3e6", "#fff1ef", "#fde3df")
        for j, key in enumerate(keys):
            x, on = 401 + 240 * j, k >= j
            c.rrect(x - 116, 250, 232, 660, tints[j] if on else "#e9ece9", r=18)
            if key == mark:                                     # これからグラフに線を伸ばす型
                c.rrect(x - 116, 250, 232, 660, "none", SOLO_COLORS[key], 7, 18)
                c.text(x, 940, "▼ 次はこの型", 28, "#ffffff", box=SOLO_COLORS[key], weight="bold")
            n1, n2 = A[key]["name"].split("・", 1)
            ink = INK if on else "#b9b5a8"
            c.text(x, 874, n1, 32, ink, weight="bold")
            if len(n2) <= 9:
                c.text(x, 834, n2, 23, ink, weight="bold")
            else:                                               # 長い名前は 2 行に分ける
                cut = n2.index("にも") + 2
                c.text(x, 838, n2[:cut], 21, ink, weight="bold")
                c.text(x, 812, n2[cut:], 21, ink, weight="bold")
            pi = (0, 0, 2, 5, 5)[j]
            n_r = A[key].get("agents", 0)
            person(c, x - 88 if n_r else x, 712, 0.7, PEOPLE[pi], "work", t * 2, alpha=1.0 if on else 0.3)
            for r in range(n_r):
                small = n_r > 4
                robot(c, x - 45 + r * (15 if small else 48), 715, 0.2 if small else 0.42, PEOPLE[pi], "work" if r < 2 else "idle", t * 2.5 + r * 0.3, alpha=1.0 if on else 0.3)
        for n, row in enumerate(rows):
            y = 648 - n * 51
            c.text(270, y, row[0], 24, INK, ha="right", weight="bold")
            for j in range(5):
                if k >= j:
                    red = (j, n) in hot
                    c.text(401 + 240 * j, y, row[1 + j], 21 if len(row[1 + j]) > 9 else 25, RED if red else INK, weight="bold" if red else "normal")
        self.band(self.telop)

    def steady(self, t, cues, T_):
        k, p = self._progress(t, cues, T_, FLASH)
        self._t = t
        if k <= 1 and self._flash(t, cues, k, ("human_small", "claude_steady")[k]):
            return
        self._money({"human_small": 36 * p if k == 0 else 36, "claude_steady": 0 if k == 0 else (36 * p if k == 1 else 36)})

    def fast_small(self, t, cues, T_):
        c, d = self.c, self.d
        k, p = self._progress(t, cues, T_)
        self._t = t
        if k == 0:
            k, p = self._progress(t, cues, T_, FLASH)
            if self._flash(t, cues, 0, "claude_fast"):
                return
        self._money({"human_small": 36, "claude_steady": 36, "claude_fast": 36 * p if k == 0 else 36})
        f, s = d.arch["claude_fast"], d.arch["claude_steady"]
        if k >= 1:
            c.rrect(1150, 240, 330, 250, "#ffffff", "#cfcabb", 1.5, 16)
            c.text(1170, 455, "爆速・納期は標準の半分", 22, RED, ha="left", weight="bold")
            c.text(1170, 410, f"納品 {f['delivered']:.0f} 件(うち遅延 {f['late']:.0f} 件)", 23, INK, ha="left")
            c.text(1170, 368, f"解約 {f['cancelled']:.1f} 件", 23, INK, ha="left")
            if k >= 2:
                c.text(1170, 318, f"納品後の不具合 {f['incidents']:.0f} 件", 23, RED, ha="left", weight="bold")
                c.text(1170, 278, f"(堅実な人は {s['incidents']:.0f} 件)", 21, GREY, ha="left")

    def bigjob(self, t, cues, T_):
        c, d = self.c, self.d
        tr = d.big_trace()
        so = d.cfg["business"]["solo"]
        claimed = d.solo["big_alone"][0]["claimed_months"]
        cancel_from = claimed * (1 + so["cancel_grace"])
        total = tr["hours"] / 160.0
        k, p = self._progress(t, cues, T_)
        # 時間は戻さない(完成より先へは行かない)
        plan = [(0.0, claimed), (claimed, claimed), (claimed, total), (total, total)]         # セリフ: 受注して作り始める → 約束の納期 → 完成まで → チームなら
        a, b = plan[min(k, len(plan) - 1)]
        m = a + (b - a) * p
        hi = min(len(tr["frames"]) - 1, int(m * 160))
        fr = tr["frames"][hi]
        c.begin()
        self.head("30 人月の EC サイトを 1 人 + エージェント 10 体で", "この仕事だけに専念した 1 回の計算の例。欠陥の見た目は説明のための絵")
        x0, x1 = 40, 1880
        span = max(total, 20.0) * 1.03
        X = lambda mm: x0 + (x1 - x0) * mm / span
        c.rrect(x0, 950, x1 - x0, 22, "#c3cbc5", r=10)
        c.rect(x0, 950, X(m) - x0, 22, TEAL if m <= claimed else (GOLD if m <= cancel_from else RED))
        near = abs(X(total) - X(cancel_from)) < 420                 # 解約の線と完成の線が近いときは、ラベルを左右に振り分ける
        first = "right" if total >= cancel_from else "left"
        for mm, name, col, ha in ((claimed, f"約束の納期 {claimed:.0f} か月", INK, "center"), (cancel_from, "ここから解約されうる", RED, first if near else "center"),
                                  (total, f"完成 {total:.0f} か月", TEAL, ("left" if first == "right" else "right") if near else "center")):
            c.line([X(mm), X(mm)], [940, 985], col, 3)
            c.text(X(mm) + {"center": 0, "left": 10, "right": -10}[ha], 922, name, 23, col, ha=ha, weight="bold")
        product.draw(poc.View(c, 40, 235, 1.16), product.parts_from_tasks(fr["stage"], fr["latent"]), "作っている EC サイト(30 人月)")
        done = sum(1 for s in fr["stage"] if s == "done")
        busy = sum(1 for per in fr["agents"] for x in per if x)
        c.text(1200, 830, f"{m:.1f} か月目", 60, INK, ha="left", weight="bold")
        c.text(1200, 750, f"できた作業  {100 * done / len(fr['stage']):.0f}%", 40, INK, ha="left", weight="bold")
        c.text(1200, 690, f"残っている欠陥  {sum(fr['latent'])} 件", 34, RED, ha="left", weight="bold")
        c.text(1200, 636, f"動いているエージェント  {busy} / 10 体", 28, TEAL, ha="left", weight="bold")
        # 受注額(設定の単価 × 人月 × 値引き)。入金は納品のときだけ
        arch = so["archetypes"]["claude_fast_big"]
        pm, unit, fac = arch["big"]["pm"], so["price_per_pm"] / 1e4, arch.get("price_factor", 1.0)
        c.rrect(1580, 668, 300, 200, "#fbf3e6", GOLD, 3, 16)
        c.text(1730, 836, "受注額", 23, INK)
        c.text(1730, 786, f"{pm * unit * fac:,.0f} 万円", 40, INK, weight="bold")
        c.text(1730, 738, f"{pm:.0f} 人月 × {unit:.0f} 万円 × {fac:g}", 20, INK)
        c.text(1730, 700, "入金は納品のとき。解約なら 0 円", 16, RED, weight="bold")
        late = m > claimed + 0.05
        person(c, 1290, 415, 0.95, CUSTOMER, "idle" if not late else ("talk" if m <= cancel_from else "slump"), t * 1.5, tie=True, face="smile" if not late else "tired")
        person(c, 1430, 415, 0.95, PEOPLE[5], "work", t * 2, face="smile" if not late else "tired")
        if late and m < total - 0.05:
            from devviz.canvas import bubble
            bubble(c, 1290, 540, "まだですか?" if m <= cancel_from else "解約を考えます", 24)
        if k >= 3:
            team = d.solo["big_alone"][6]
            c.rrect(1190, 232, 320, 160, "#e3f1ef", TEAL, 3, 16)
            c.text(1350, 360, "同じ仕事を", 23, INK)
            c.text(1350, 318, team["team"].split("(")[0].replace("Claude", "AI"), 27, INK, weight="bold")
            c.text(1350, 268, f"{team['months']:.0f} か月", 42, TEAL, weight="bold")
        self.band(self.telop, y=150)

    def big_money(self, t, cues, T_):
        k, p = self._progress(t, cues, T_)
        self._t = t
        if k == 0:
            k, p = self._progress(t, cues, T_, FLASH)
            if self._flash(t, cues, 0, "claude_fast_big"):
                return
        pm = min(30.0, float(self.d.arch["claude_fast_big"]["peak3_month_med"]))      # 手取りが山になる時期(計算結果)
        self._money({"human_small": 36, "claude_steady": 36, "claude_fast": 36, "claude_fast_big": {0: pm * p, 1: pm + (30 - pm) * p}.get(k, 36 if k > 2 else 30 + 6 * p)}, peak=(k == 0 and p >= 0.98) or k == 1)     # 札は、線が山に届いてから
        if k >= 3:                                              # 中央値の線は「解約された回」。納品できた回と、解約の仮定を外した試算を並べる
            c, big = self.c, self.d.arch["claude_fast_big"]
            n, tot = big["big_n"], big["big_total_med"]
            free = self.d.solo["no_cancel"]["claude_fast_big"]["total_med"]
            c.rrect(1140, 232, 350, 268, "#ffffff", RED, 2.5, 16)
            c.text(1158, 470, f"{self.d.cfg['business']['solo']['archetypes']['claude_fast_big']['big']['pm']} 人月の仕事の結末({self.d.solo['n']} 回)", 22, RED, ha="left", weight="bold")
            c.text(1158, 426, f"解約された {n['解約']} 回", 23, INK, ha="left")
            c.text(1474, 426, man(tot["解約"]), 25, INK, ha="right", weight="bold")
            c.text(1158, 384, f"納品できた {n['検収']} 回", 23, INK, ha="left")
            c.text(1474, 384, man(tot["検収"]), 25, TEAL, ha="right", weight="bold")
            c.line([1158, 1474], [356, 356], "#d8d4c6", 1.5)
            c.text(1158, 326, "解約なしの試算", 21, GREY, ha="left")
            c.text(1474, 326, man(free), 23, GREY, ha="right", weight="bold")
            c.text(1158, 268, "※ 解約の条件は仮定。結論はこれしだい", 18, RED, ha="left", weight="bold")

    def honest(self, t, cues, T_):
        k, p = self._progress(t, cues, T_)
        self._t = t
        if k == 0:
            k, p = self._progress(t, cues, T_, FLASH)
            if self._flash(t, cues, 0, "claude_full_steady"):
                return
        self._money({"human_small": 36, "claude_steady": 36, "claude_fast": 36, "claude_fast_big": 36, "claude_full_steady": 36 * p if k == 0 else 36})

    def incident_cost(self, t, cues, T_):
        """前編: 納品後の不具合対応に使った時間を金額に直して、手取りから引く。"""
        d = self.d
        k = max(0, self.prod.line_at(self._scene, t))
        rate = d.cfg["business"]["solo"]["price_per_pm"] / 160.0
        row = lambda key, at: (d.arch[key]["name"], f"{man(d.arch[key]['total_med'])} → {man(d.arch[key]['net_after_incident_med'])}",
                               f"不具合対応 {d.arch[key]['incident_hours_med']:,.0f} 時間 × {rate:,.0f} 円 = {man(d.arch[key]['incident_cost_med'])}", at)
        self._table("不具合対応の金額を引くと", [row("human_small", 0), row("claude_steady", 0), row("claude_fast", 0), row("claude_full_steady", 0), row("claude_fast_big", 0)], k,
                    "時間はすでに手取りを減らしているので、二重に数える面がある(無償で直した仕事の値段を見るための数字)。60 回の中央値")

    def caveat(self, t, cues, T_):
        self._slide("注意: お金の計算は、開発のモデルよりも仮定が多い", [("解約の条件・評判・営業の手間は、仮定", "数値の資料が見つからなかった"),
                                                 ("契約は請負(完成してから入金)だけ", "時間で払う契約(準委任)なら、遅れた損は顧客の側に移る"),
                                                 ("不具合が評判に響く強さは、仮定", "不具合 1 件で評判が 5% 下がると置いた。丸投げの害は、作り直しと欠陥の増加だけ"),
                                                 ("人は学習しない", "遅延が続いても、約束のしかたを変えない"),
                                                 ("残業・体調・値引き交渉などは入れていない", "")])

    def p2_ending(self, t, cues, T_):
        d = self.d
        if self.prod.line_at(self._scene, t) == 5:               # 続きの案内
            self._three(1, "この動画は 3 本立て", "3 本とも、同じ開発のモデルを使っている", done=0, foot="次: 後編。同じモデルで、チームの開発が速くなるかを比べる(概要欄のリンクから)")
            return
        ar = d.arch
        sm, sc = d.novice["novice_small"], d.novice["novice_school"]
        self._summary([("未経験からは、細かい仕事が続く(前提しだい)", f"3 年の手取り {man(sm['total_med'])}。高額の講座から始めた人の {sc['p_quit'] * 100:.0f}% は、1 件も取れずにやめた"),
                       ("経験者なら、AI を使うと稼ぎは増える", f"3 年の手取り: 人だけ {man(ar['human_small']['total_med'])} → AI 併用・堅実 {man(ar['claude_steady']['total_med'])}"),
                       ("爆速(納期を短縮して並列で受ける)より、堅実な AI 活用", f"AI フル活用・堅実 {man(ar['claude_full_steady']['total_med'])}・遅延ゼロ / 爆速 {man(ar['claude_fast']['total_med'])}・検収 {ar['claude_fast']['delivered']:.0f} 件のうち {ar['claude_fast']['late']:.0f} 件が遅延"),
                       ("1 人で大きな仕事は 賭けになる(解約の仮定しだい)", f"30 人月は {ar['claude_fast_big']['big_fate']['解約'] * 100:.0f}% が解約({man(ar['claude_fast_big']['big_total_med']['解約'])})。納品できた {ar['claude_fast_big']['big_fate']['検収'] * 100:.0f}% は {man(ar['claude_fast_big']['big_total_med']['検収'])}")], t, credit_at=6)

    def _summary(self, rows, t, credit_at: int | None = None):
        c, d = self.c, self.d
        c.begin()
        k = self.prod.line_at(self._scene, t)
        if credit_at is not None and k >= credit_at:             # 途中に別の絵(次の動画の案内)をはさんだ場合、最後のセリフでまとめに戻る
            k = len(rows) + 1
        c.text(760, 940, "まとめ", 64, INK, weight="bold")
        for n, (head, sub) in enumerate(rows):
            if k < n + 1:
                continue
            y = (780 - n * 150) if len(rows) <= 3 else (800 - n * 115)
            c.circle(110, y, 22, TEAL)
            c.text(110, y, str(n + 1), 28, "#ffffff", weight="bold")
            c.text(160, y, head, 40, INK, ha="left", weight="bold")
            c.text(160, y - 52, sub, 27, GREY, ha="left")
        if k >= len(rows) + 1:
            c.text(760, 330, "※ 仮定の多いモデルの結果です。実測ではありません。前提・計算・出典は概要欄のリンクから。", 24, GREY)
            c.text(760, 282, "参考: ウィキペディア日本語版「人月の神話」(F. ブルックス『人月の神話』の解説)", 21, GREY)
            v = d.video
            credit = "　".join(x for x in ((v.get("bgm") or {}).get("credit") if (v.get("bgm") or {}).get("body") else None, "音声：" + v["narration"]["credit"], (v.get("character") or {}).get("credit")) if x)
            c.text(760, 220, credit, 26, INK, weight="bold")

    def x_ending(self, t, cues, T_):
        B = self.d.bank
        h, a, f, half = B["human"], B["all"], B["all_full"], B["half_full"]
        self._summary([("進め方を変えなければ、ほとんど速くならない", f"人だけ {h['months']:.0f} か月 → 全員 AI(全部任せて全部確認){a['months']:.0f} か月"),
                       ("顧客と決める工程は、AI では縮まない", f"進め方を工夫して {f['months']:.0f} か月。うち {f['req_months'] + f['accept_months']:.0f} か月が要件定義と受入試験"),
                       ("人を半分にはできる。10 分の 1 にはできない", f"2000 人で {half['months']:.0f} か月・費用 {half['cost'] / h['cost'] * 100:.0f}%。400 人では 60 年でも終わらない")], t)

    def ending(self, t, cues, T_):
        d = self.d
        k = self.prod.line_at(self._scene, t)
        if k == 4:                                               # 3 本のうちのどれだったか、次は何か
            self._three(2, "この動画は 3 本立て", "3 本とも、同じ開発のモデルを使っている", done=1, foot="次: 番外編。銀行の巨大なシステムで試算する(概要欄のリンクから)")
            return
        a, o = d.speed["all"], d.speed["all_full"]
        S = d.cfg["sizes"]
        self._summary([("AI エージェントで開発は速くなる。ただし、人の判断が追いつく範囲まで", f"全員 AI で 新規 {a[0]:.1f} 倍・既存 {a[1]:.1f} 倍"),
                       ("エージェントの数より、進め方", f"資料づくりも検査も任せて、人は最終確認だけ: 新規 {o[0]:.1f} 倍・既存 {o[1]:.1f} 倍"),
                       ("大きな仕事ほど、1 人では回らない", "1 人 + 10 体の速さ: " + "、".join(f"{S[s]['name']} {d.by_size['solo_manager'][s][0]:.2f} 倍" for s in S))], t, credit_at=5)

    # ------------------------------------------------------------ フレーム

    def frame(self, sc, t, index):
        i = self.prod.line_at(sc, t)
        ln = sc.lines[i] if i >= 0 else None
        self.telop = ln.telop if ln else ""
        self._scene = sc
        self._t = t
        getattr(self, sc.name)(t, sc.cues, sc.length)
        ch = self.d.video.get("character") or {}
        path = self.prod.narrator_frame(index)
        if path is not None:
            box = OffsetImage(plt.imread(path), zoom=72 / 100 * ch["scale_3d"], resample=True)
            self.c.z += 1
            self.c.ax.add_artist(AnnotationBbox(box, (ch["x_3d"], -0.01), xycoords="axes fraction", box_alignment=(0.5, 0), frameon=False, pad=0, zorder=self.c.z))
        if ln and ln.telop and (sc.name not in CAPTION_SCENES + OWN_BAND or sc.name == "p2_opening"):
            if sc.name in ("opening", "p2_opening"):
                self.band(ln.telop, y=540, px=ln.size, bg=RED if ln.color else INK)
            else:
                self.band(ln.telop, px=ln.size)
        return self.c.fig


# ------------------------------------------------------------------ セリフ

def build_scenes(show: Show, edition: str) -> list[Scene]:
    """場面とセリフ。数値は計算結果から埋める。"""
    d = show.d
    L = Line
    S: list[Scene] = []

    def add(name, title, note, lines, **kw):
        S.append(Scene(name, title, note, lines, getattr(show, name), **kw))

    if edition == "part1":
        build_solo(show, add)
        return S
    if edition == "extra":
        if not d.bank:
            raise SystemExit("outputs/bank.json が無い。先に run_bank.py を実行する")
        add("title", "タイトル", "題名と、顧客・開発者・エージェントが並ぶ絵。",
            [L("番外編: 銀行の巨大システムを AI にやらせたら", "番外編なのだ。銀行の巨大なシステム開発を、AIにやらせたら、どれくらい効率化できるのか。試算してみるのだ！", "cheer", "joy")], lead=3.5)
        add("x_system", "銀行の勘定系とは(なぜ巨大になるのか)", "中央に「勘定系」(口座の元帳。預金・為替・融資)の箱。まわりに、ATM・支店の窓口・インターネットバンキング・ほかの銀行との決済・口座振替や給与振込・行内のほかのシステムがつながる絵。右に、巨大になる理由が順に出る。最後に、モデルに入れているものの注記。",
            [L("", "まず、銀行の勘定系とは何か。口座の残高と、お金の出入りを記録する、銀行の中心のシステムなのだ。預金、振込、融資を受け持つのだ。", "point", "smile", hold=10.0),
             L("", "ATMも、窓口も、ネットバンキングも、ほかの銀行との決済も、全部ここにつながるのだ。つながる先が多いほど、決めることと、確かめることが増えるのだ。", "idea", "smile", hold=10.5),
             L("", "しかも、止められないし、1円も間違えられないのだ。商品や手続きの種類も多くて、何十年も積み重なった決まりごとがあるのだ。だから、確かめる量が、ものすごく多くなるのだ。", "think", "jito", hold=12.0),
             L("", "作り直すときは、いま動いているシステムから、口座のデータを移し替える必要もあるのだ。ただし、このモデルに入れているのは、仕事の量と、既存のシステムがあること、だけなのだ。", "shrug", "trouble", hold=12.0)])
        add("x_method", "学会発表(計算方法の解説)", "スライド 1 枚: 前編と同じモデルを巨大な規模で動かすこと、仕事の量の決め方、調整の式、顧客の都合の式。",
            [L("", "計算のしかたなのだ。前編と同じモデルを、そのまま大きくして動かすのだ。仕事の量は、人だけ4000人で計算したときに、実例と同じくらいの期間と工数になるように決めたのだ。", "hips", "smile", hold=12.0)])
        add_bank_scene(show, add, first="題材は、銀行の勘定系の作り直し。")
        hf, hu, ai_ = d.bank["half_full"], d.bank["human"], d.cfg["ai"]
        add("x_cost", "費用の内訳と前提", "スライド 1 枚: 人件費の単価と根拠、体制ごとの費用の内訳(人件費 + AI の料金)。",
            [L("", f"費用の内訳なのだ。人件費は、1人月{d.cfg['cost']['human_yen_month'] / 1e4:.0f}万円で計算したのだ。実例の金額を人月で割った単価と、ほぼ同じなのだ。", "point", "smile", hold=8.0),
             L("", f"AIの料金も入れてあるのだ。2000人の場合で{hf['cost_ai'] / 1e8:.0f}億円。大きな金額だけど、費用全体の{hf['cost_ai'] / hf['cost'] * 100:.0f}パーセントで、ほとんどは人件費なのだ。", "idea", "smile", hold=9.0)])
        man_ = lambda v: f"{v / 1e4:.0f}万件" if v >= 1e5 else f"{v / 1e4:.1f}万件"
        al, fl = d.bank["all"], d.bank["all_full"]
        add("x_defects", "欠陥の件数", "スライド 1 枚: 体制ごとに、作っている間に混入した欠陥の件数と、どの工程でも見つからずに残存バグの件数。",
            [L("", f"不具合の数も見るのだ。人だけ4000人では、作っている間に{man_(hu['defects'])}の欠陥が入り込んで、そのうち{man_(hu['escaped'])}が、見つからないまま残るのだ。", "point", "smile", hold=10.0),
             L("", f"全員がAIを使って、全部任せて確かめるだけだと、入り込む欠陥は{man_(al['defects'])}に増えて、残るのも{man_(al['escaped'])}に増えるのだ。", "shrug", "trouble", hold=9.0),
             L("", f"進め方を工夫すると、残るのは{man_(fl['escaped'])}。" + ("人だけのときより、少なくなるのだ。" if fl["escaped"] < hu["escaped"] else "人だけのときより、多いままなのだ。") + f"2000人でも{man_(hf['escaped'])}なのだ。検査役のエージェントと、検証の仕組みが効いているのだ。", "idea", "smile", hold=11.0)])
        add("x_ending", "まとめ", "まとめの 3 行が順に出る。最後に注意書き・クレジット。",
            [L("", "まとめなのだ。", "hips", "smile"),
             L("", "AIを使っても、進め方を変えなければ、ほとんど速くならないのだ。", "point", "smile", hold=5.0),
             L("", "お客さんと決める工程は、AIでは縮まないのだ。", "idea", "smile", hold=4.5),
             L("", "そして、人を半分にはできても、10分の1にはできないのだ。", "hips", "jito", hold=5.0),
             L("", "1回ずつの計算で、仮定だらけの試算なのだ。目安として見てほしいのだ。", "shrug", "smile", hold=6.0)], tail=2.5)
        return S
    a, o, so, fu = d.speed["all"], d.speed["all_oracle"], d.speed["solo"], d.speed["all_full"]
    sm, smf = d.speed["solo_manager"], d.speed["solo_manager_full"]
    nm = d.n_mgr
    busy_solo = d.busy("solo")
    busy_s = f"{busy_solo:.1f}" if busy_solo >= 0.1 else f"{busy_solo:.2f}"
    G, Z = d.cfg["genres"], d.cfg["sizes"]
    add("opening", "冒頭ダイジェスト", "1 人 + エージェント 10 体の工程アニメーションを早回しで流し、その上に大きなテロップ。",
        [L("今回のダイジェスト", "まずは、今回のダイジェストなのだ！", "cheer", "joy", size=80, color="red"),
         L("エージェントを 10 体使えば 開発は 10 倍速い?", "AIエージェントを10体使えば、開発は10倍速くなるのか？", "think", "smile", size=56, hold=4.2),
         L(f"同時に動いていたのは 平均 {busy_s} 体", f"計算してみたら、同時に動いていたのは、平均たったの{busy_s}体だったのだ。", "surprise", "surprise", size=56, hold=4.8),
         L("本編スタート", "それでは、本編なのだ！", "hips", "smile", size=80, color="red")], lead=3.5)
    add("title", "タイトル", "題名と、顧客・開発者・エージェントが並ぶ絵。",
        [L("", "AIエージェントで開発は速くなるのか。後編なのだ。", "hips", "smile"),
         L("後編: 人と AI エージェントの開発チームを比べる", "前編では、1人で請け負う開発者を見たのだ。今回は、同じモデルで、チームの開発を比べてみるのだ！", "cheer", "joy")])
    add("genres", "開発するもの", "4 つのジャンルの見本(その場で動いている小さなプログラム)を 4 つ並べたあと、1 つずつ大きく見せる。見出しの右に、そのジャンルの設定値(実装を 100 としたときの要件定義・設計・検証の量と、検証をエージェントに任せられる割合)。",
        [L("開発するものは 4 種類。ジャンルで作業の中身が違う", "開発するものは、4種類。ジャンルで、作業の中身が違うのだ。", "point", "smile"),
         L("業務基幹システム: 顧客と決めることが多い", "業務基幹システムは、お客さんと決めることが多いのだ。", "point", "smile", hold=4.5),
         L(f"EC サイト: 検証の {G['ec']['auto_share'] * 100:.0f}% を エージェントに任せられる", f"ECサイトは確かめやすくて、検証の{G['ec']['auto_share'] * 100:.0f}パーセントを、エージェントに任せられるのだ。", "point", "joy", hold=4.5),
         L("交通シミュレーション: 文献や物理法則と比べて 確かめられる", "交通シミュレーションのような、工学的なシミュレーションは、モデルが文献でだいたい決まっていて、論文や物理法則と比べて、確かめられるのだ。", "think", "smile", hold=4.5),
         L(f"ゲーム: 任せられる検証は {G['game']['auto_share'] * 100:.0f}% だけ", f"ゲームは、面白いかどうかを機械では判定しにくくて、任せられる検証は{G['game']['auto_share'] * 100:.0f}パーセントだけなのだ。", "idea", "joy", hold=4.5)])
    ai = d.cfg["ai"]
    add("stages", "工程の紹介", "作業 1 件が営業から保守まで誰の手を通るか。顧客・開発者・エージェント・検査役・ほかの開発者が並び、札が受け渡される。右に、作っている商品のページ。欠陥が残っていると値段や在庫が赤くおかしくなり、見つかるたびに直る。下にその工程の設定値。",
        [L("作業 1 件が通る道すじ: まず営業", "作業1件が通る道すじなのだ。まず営業。", "point", "smile", hold=2.8),
         L("要件定義は 顧客の都合より速くならない", "要件定義は、お客さんの都合より、速くはならないのだ。", "idle", "smile", hold=2.8),
         L("仕様と設計は 人が決める", "仕様と設計は、人が決めて、", "think", "smile", hold=2.6),
         L("エージェントに作業を渡す", "エージェントに渡すのだ。", "point", "joy", hold=2.6),
         L(f"仮定: エージェントの速さは 人の {ai['agent_speed']:g} 倍", f"エージェントは速いのだ。このモデルでは、人の{ai['agent_speed']:g}倍の速さで作業する、と仮定したのだ。でも、長い作業ほど失敗しやすいのだ。", "idea", "smile", hold=2.8),
         L("行き詰まったら 人が立て直す", "行き詰まったら、人が立て直すのだ。できたものには、欠陥がまぎれているのだ。", "shrug", "trouble", hold=2.8),
         L("検査役のエージェントが 先に見る", "検査役のエージェントが見て、", "point", "smile", hold=2.8),
         L("指示した人が 確かめる", "指示した人が確かめて、", "idle", "smile", hold=2.8),
         L("ほかの人も 読んで確かめる", "ほかの人も確かめて、", "idle", "smile", hold=2.8),
         L("動かして確かめる", "動かして確かめるのだ。", "point", "smile", hold=2.8),
         L("受入試験も 顧客の都合で進む", "受入試験も、お客さんの都合で進むのだ。", "idle", "smile", hold=2.8),
         L("納品", "そして納品。", "cheer", "joy", hold=2.6),
         L("見つけきれなかった欠陥が あとで出てくる", "でも、見つけきれなかった欠陥が、あとで出てくるのだ。", "shrug", "trouble", hold=4.0)])
    add("method", "学会発表(計算方法の解説)", "学会発表風のスライド 4 枚(暗い会場に生成りのスライド、上に学会名の帯とページ番号)。モデルの本体は前編で発表済みなので、ここでは残りだけ(管理役は前編でも使っていて、ここで中身をもう一度見せる): 1. モデルの概要(比べる条件の数) → 2. エージェントの管理と自社開発(管理役の係数、自社開発の置き方) → 3. 工数と費用(式、人件費と AI の料金の単価と根拠) → 4. 実測との突き合わせ。",
        [L("", "計算のモデルは、前編で発表したものと同じなのだ。ここでは、前編で話さなかったところだけ、手短に話すのだ。", "hips", "smile", hold=7.0),
         L("", "エージェントにエージェントを管理させる方式は、前編と同じで、5体に1体を管理役にするのだ。実際のAIエージェントの賢い仕組みは、単純にして表したのだ。後編では、お客さんがいない自社開発も、計算に入れたのだ。効き方は、どちらも仮定なのだ。", "idea", "smile", hold=10.0),
         L("", f"費用は、人件費と、AIの料金の合計なのだ。人件費は、技術者1人月{d.cfg['cost']['human_yen_month'] / 1e4:.0f}万円。", "point", "smile", hold=6.5),
         L("", f"AIの料金は、1人あたり月{d.cfg['ai']['seat_yen_month'] / 1e4:g}万円の席の料金と、使った分の料金。使った分の単価は、ひとつの事例から換算した値で、仮定を含むのだ。", "idea", "smile", hold=8.0),
         L("", "1人がAIを1体使ったときの効き方は、新しく作る仕事では、実際の研究の数字に合わせてあるのだ。" + ("でも、既存の大きなコードでは、かえって遅くなった、という実測を再現できていないのだ。そのぶん、AIに甘い結果かもしれないのだ。" if max(d.cal[True]) < 19 else ""), "point", "smile", hold=6.0)])
    mh, ma, ms = d.months("human"), d.months("all"), d.months("solo")
    add("office_human", "工程のアニメーション: 人だけ 2 人", "3 人月の EC サイトを人だけ 2 人で進めた 1 回の計算の記録。上に工程(顧客 → 仕様・設計 → 実装 → 確認・レビュー → 検証 → 完了)、作業の札が流れ、人が工程の間を動く。下に、作っている EC サイトの画面(残っている欠陥が赤く見える)。",
        [L("EC サイト(3 人月)を例に、人だけ 2 人で作る", "ここからは、3人月のECサイトを例に、チームの動きを見るのだ。まずは、人だけ2人。", "point", "smile", hold=6.0),
         L("札が左から右へ流れる。下が できていくソフト", "作業の札が、左から右へ流れるのだ。下の画面が、できていくソフトなのだ。", "point", "smile", hold=7.0),
         L("赤いところが まだ残っている欠陥", "赤いところが、まだ残っている欠陥なのだ。レビューや検証で見つけて、直していくのだ。", "idea", "smile", hold=7.0),
         L(f"検収まで {mh:.1f} か月。残った欠陥 {d.escaped_n('human')} 件", f"検収まで{mh:.1f}か月。残った欠陥は、{d.escaped_n('human')}件なのだ。", "hips", "smile", hold=4.0)])
    add("office_all", "工程のアニメーション: 2 人 + エージェント 4 体", "同じ案件を、2 人がエージェントを 2 体ずつ使って進めた記録。実装はエージェントが行い、人は指示・確認・立て直しに回る。",
        [L("2 人が エージェントを 2 体ずつ使う", "次は、2人が、エージェントを2体ずつ使うのだ。", "point", "smile", hold=6.0),
         L("実装はエージェント。人は指示と確認", "実装はエージェントがやって、人は、指示と確認に回るのだ。", "point", "joy", hold=7.0),
         L("エージェントが失敗すると 人が立て直す", "エージェントが失敗すると、人が立て直しに入るのだ。", "shrug", "trouble", hold=7.0),
         L(f"人だけより早い。ただし平均では 欠陥が {d.escaped['all']:.1f} 倍", f"検収まで{ma:.1f}か月で、人だけより早いのだ。ただし、平均では、残存バグが{d.escaped['all']:.1f}倍に増えたのだ。", "think", "jito", hold=6.5)])
    add("office_solo", "工程のアニメーション: 1 人 + エージェント 10 体", f"同じ案件を、1 人がエージェント 10 体を使って進めた記録。10 体のうち {nm} 体は管理役(待機所の上の段、黄色の帯)で、作業役への指示・やり直し・点検を受け持つ。エージェントはほとんど待機所で目を閉じている。",
        [L(f"1 人で エージェント 10 体({nm} 体は管理役)", f"最後は、1人でエージェント10体なのだ。10体のうち{nm}体は管理役で、作業役のエージェントに、指示を出すのだ。", "point", "smile", hold=6.0),
         L("エージェントは ほとんど待機所で寝ている", "それでも、エージェントは、ほとんど待機所で寝ているのだ。", "surprise", "surprise", hold=7.0),
         L(f"同時に動いていたのは 平均 {busy_s} 体", f"エージェントは一瞬で作り終えて、人が仕様を決めるのと、確認するのを待っているのだ。同時に動いていたのは、管理役を入れても、平均{busy_s}体だったのだ。", "shrug", "trouble", hold=8.0),
         L(f"検収まで {ms:.1f} か月。残った欠陥 {d.escaped_n('solo')} 件", f"検収まで{ms:.1f}か月。残った欠陥は{d.escaped_n('solo')}件なのだ。" + ("この小さな案件では、人だけ2人より、早く終わったのだ。" if ms < mh - 0.05 else ""), "shrug", "jito", hold=5.0)])
    add("results", "結果: 体制ごとの速さ", "横棒グラフ。人だけのチームを 1 とした速さ(新規 / 既存)を、全員 AI・検証の仕組みを先に作る・資料づくりも AI + 人は最終確認だけ・1 人 + 10 体の順に出す。最後に残存バグの倍率。",
        [L("全部の条件の平均(人だけ = 1)", "全部の条件の平均なのだ。人だけのチームを、1とするのだ。", "point", "smile", hold=4.0),
         L(f"全員 AI: 新規 {a[0]:.1f} 倍・既存 {a[1]:.1f} 倍", f"全員がAIを使うと、新規で{a[0]:.1f}倍。でも、既存のソフトでは{a[1]:.1f}倍で、ほとんど変わらないのだ。", "idea", "smile", hold=6.0),
         L(f"検証の仕組みを先に作る: {o[0]:.1f} 倍・{o[1]:.1f} 倍", f"検証の仕組みを先に作ると、{o[0]:.1f}倍と{o[1]:.1f}倍。", "cheer", "joy", hold=4.5),
         L(f"資料づくりも AI + 人は最終確認だけ: {fu[0]:.1f} 倍・{fu[1]:.1f} 倍", f"さらに、打ち合わせの資料づくりもAIに手伝わせて、確認用のエージェントに結合試験まで任せて、人は最終確認だけにすると、{fu[0]:.1f}倍と{fu[1]:.1f}倍なのだ。", "idea", "star", hold=9.0),
         L(f"1 人 + 10 体: {sm[0]:.1f} 倍(同じ工夫をしても {smf[0]:.1f} 倍)", f"1人と10体は{sm[0]:.1f}倍。同じ工夫をしても{smf[0]:.1f}倍で、チームには並ばなかったのだ。", "shrug", "trouble", hold=6.0),
         L(f"残存バグ: 全部任せると {d.escaped['all']:.1f} 倍・検査も任せると {d.escaped['all_full']:.1f} 倍", f"残存バグは、全部任せると{d.escaped['all']:.1f}倍。検査用のエージェントと検証の仕組みを入れると、{d.escaped['all_full']:.1f}倍なのだ。", "think", "jito", hold=7.0)])
    add("manager", "結果: 管理役を置かずに、人が 10 体を直接見たら", "横棒グラフ。1 人 + 10 体について、管理役を置いた場合(ここまでの体制)→ 管理役を置かずに人が 10 体に直接指示する場合 → 管理役 + 資料づくりも AI + 人は最終確認だけ の順に出し、最後に全員 AI のチームと比べる。棒の左に残存バグの倍率。",
        [L("管理役を置かずに 人が 10 体に直接指示したら?", f"1人と10体では、{nm}体を管理役にして、指示とやり直しと点検を任せていたのだ。では、管理役を置かずに、人が10体に直接指示したら、どうなるか。", "think", "smile", hold=8.0),
         L(f"管理役なし: 新規 {so[0]:.1f} 倍・既存 {so[1]:.1f} 倍(管理役ありは {sm[0]:.1f} 倍・{sm[1]:.1f} 倍)", f"管理役なしだと、新規で{so[0]:.1f}倍、既存で{so[1]:.1f}倍。管理役を置いたときの{sm[0]:.1f}倍と{sm[1]:.1f}倍" + ("より、遅いのだ。" if sm[0] > so[0] + 0.05 else "と、ほとんど変わらなかったのだ。"), "idea", "smile", hold=8.0),
         L(f"管理役 + 進め方の工夫: {smf[0]:.1f} 倍・{smf[1]:.1f} 倍", f"管理役を置いて、進め方の工夫も全部入れると、{smf[0]:.1f}倍と{smf[1]:.1f}倍なのだ。", "point", "joy", hold=5.5),
         L(f"全員 AI のチームは {fu[0]:.1f} 倍・{fu[1]:.1f} 倍", (f"でも、全員がAIを使うチームの{fu[0]:.1f}倍には、届かなかったのだ。" if smf[0] < fu[0] else f"全員がAIを使うチームの{fu[0]:.1f}倍に、並んだのだ。") + "仕様を決めるのと、最後に確かめるのは、人のままだからなのだ。管理役の効き方は、仮定で置いた数字なのだ。", "shrug", "trouble", hold=9.0)])
    ia, iaf, iso, ism = d.inhouse["all"], d.inhouse["all_full"], d.inhouse["solo_manager"], d.inhouse["solo_manager_full"]
    more = iaf[0] > fu[0] + 0.05
    add("inhouse", "結果: 自社開発なら", "横棒グラフ。顧客がいない自社開発(顧客の都合で決まる最短の期間と回答待ちを無くした計算)での速さ。自社開発の人だけのチームを 1 とする。棒の左に、顧客がいる場合の同じ体制の速さ。",
        [L("お客さんがいない 自社開発なら?", "ここまでは、お客さんから請け負う開発だったのだ。では、お客さんの都合が入らない、自社開発ならどうなるか。", "think", "smile", hold=7.5),
         L(f"全員 AI: 新規 {ia[0]:.1f} 倍・既存 {ia[1]:.1f} 倍", f"全員がAIを使うと、新規で{ia[0]:.1f}倍、既存で{ia[1]:.1f}倍。", "point", "smile", hold=5.0),
         L(f"資料づくりも AI + 人は最終確認だけ: {iaf[0]:.1f} 倍・{iaf[1]:.1f} 倍", f"進め方を工夫すると、{iaf[0]:.1f}倍と{iaf[1]:.1f}倍。" + (f"お客さんがいるときの{fu[0]:.1f}倍より、大きく効くのだ。お客さんを待つ時間が無いぶん、速くなった分が、そのまま期間に出るのだ。" if more else f"お客さんがいるときの{fu[0]:.1f}倍と、あまり変わらなかったのだ。"), "idea", "star", hold=10.0),
         L(f"1 人 + 10 体: {iso[0]:.1f} 倍(進め方を工夫して {ism[0]:.1f} 倍)", f"1人と10体は{iso[0]:.1f}倍。進め方の工夫を全部入れて、{ism[0]:.1f}倍なのだ。自社開発でも、" + ("1人では、チームに届かなかったのだ。" if ism[0] < iaf[0] else "1人で、チームに並んだのだ。"), "shrug", "trouble", hold=9.0)])
    order = sorted(G, key=lambda g: -d.by_genre[g][0])
    best, worst = order[0], order[-1]
    sz = list(Z)
    add("by_condition", "結果: ジャンルごと・規模ごと", "横棒グラフ。前半はジャンル 4 種の速さ(全員 AI、新規 / 既存)。後半は規模 3 種の速さ(全員 AI と 1 人 + 10 体)。",
        [L("ジャンルごとの差は 小さかった", "最初の4つのジャンルごとに見ると、差は小さかったのだ。", "point", "smile", hold=4.5),
         L(f"{G[best]['name']} {d.by_genre[best][0]:.2f} 倍 〜 {G[worst]['name']} {d.by_genre[worst][0]:.2f} 倍", f"いちばん効いたのは{G[best]['name']}で{d.by_genre[best][0]:.2f}倍、効かなかったのは{G[worst]['name']}で{d.by_genre[worst][0]:.2f}倍。" + WHY_SLOW[worst], "idea", "smile", hold=8.0),
         L("ジャンルの違いは 仮定で置いた数字が多い", "ただし、ジャンルの違いは、仮定で置いた数字が多いのだ。", "shrug", "trouble", hold=4.5),
         L(f"1 人 + 10 体: {Z[sz[0]]['name']} {d.by_size['solo_manager'][sz[0]][0]:.2f} 倍 → {Z[sz[-1]]['name']} {d.by_size['solo_manager'][sz[-1]][0]:.2f} 倍", f"大きく効いたのは、規模なのだ。1人と10体は、{Z[sz[0]]['name']}なら{d.by_size['solo_manager'][sz[0]][0]:.2f}倍。でも、{Z[sz[-1]]['name']}では{d.by_size['solo_manager'][sz[-1]][0]:.2f}倍。大きな仕事ほど、1人では回らないのだ。", "surprise", "surprise", hold=9.5)])
    P, A = show.brooks.people, show.brooks.agents
    by_n = {p["n"]: p for p in P}
    an, ao, am = A["naive"][-1], A["oracle"][-1], A["manager"][-1]
    sat = next(r["n"] for r in A["naive"] if r["n"] and r["months"] <= an["months"] * 1.02)      # 期間がこれ以上縮まなくなるエージェントの数
    add("brooks_people", "人月の神話: 人を足す", "人が輪になり、全員どうしを結ぶ連絡の線が増えていく(1 → 2 → 3 → 5 → 8 → 12 → 20 → 40 人)。右に期間・工数と、期間のグラフ。",
        [L("人月の神話: 人を増やすと 連絡の経路が一気に増える", "なぜか。人月の神話の話なのだ。人を増やすと、連絡の経路が、一気に増えるのだ。", "idea", "smile", hold=6.0),
         L(f"1 人で {by_n[1]['months']:.0f} か月 → 12 人で {by_n[12]['months']:.1f} か月", f"30人月の仕事は、1人で{by_n[1]['months']:.0f}か月。12人なら{by_n[12]['months']:.1f}か月。", "point", "smile", hold=6.5),
         L(f"40 人でも {by_n[40]['months']:.1f} か月。工数は {by_n[40]['pm'] / by_n[1]['pm']:.1f} 倍", f"でも、40人にしても{by_n[40]['months']:.1f}か月で、工数は{by_n[40]['pm'] / by_n[1]['pm']:.1f}倍にふくらむのだ。", "shrug", "trouble", hold=6.0)])
    add("brooks_agents", "人月の神話: エージェントを足す", "1 人のまわりにエージェントが増えていく(0 → 10 体)。人が直接指示する場合、連絡の線はすべて 1 人に集まる。エージェントはほとんど目を閉じている。右に期間のグラフ(全部任せて全部確認・管理役を置く・検証の仕組みを先に作る)。",
        [L("では エージェントを増やすと?", "では、エージェントを増やすとどうなるか。", "think", "smile", hold=4.0),
         L(f"{sat} 体で頭打ち。{an['n']} 体でも {an['months']:.1f} か月", f"たった{sat}体で頭打ち。{an['n']}体にしても、{an['months']:.1f}か月のままなのだ。", "surprise", "surprise", hold=7.5),
         L("連絡の線は 全部 1 人に集まる", "連絡の線は、全部1人に集まるのだ。増やした分は、人の頭に跳ね返るのだ。", "shrug", "trouble", hold=6.0),
         L(f"効くのは数より進め方: 管理役を置いて {am['months']:.1f} か月・検証の仕組みで {ao['months']:.1f} か月", f"効くのは、数より進め方。管理役のエージェントを置くと{am['months']:.1f}か月。検証の仕組みを先に作ると、{ao['months']:.1f}か月になるのだ。", "idea", "joy", hold=7.5)])
    if BANK_IN_PART1:
        add_bank_scene(show, add)
    add("cost", "結果: 開発の費用", "表 1 枚: 開発の費用の比(人だけ = 1)と、そのうち AI の料金の割合。単価と式は、学会発表の場面で見せている。",
        [L("", f"費用でも比べてみるのだ。全員がAIを使うチームは、新規で人だけの{d.cost['all'][0]:.2f}倍、既存では{d.cost['all'][1]:.2f}倍。このうちAIの料金は、{d.ai_fee_share['all'] * 100:.0f}パーセントほどなのだ。", "idea", "smile", hold=9.0),
         L("", "ただし、AIを使った分の料金は、使い方によっては、もっとかかるのだ。", "shrug", "trouble", hold=6.0)])
    add("ending", "まとめ", "まとめの 3 行が順に出る。次に 3 本立ての札に切り替わり、番外編を示す。最後にまとめへ戻り、注意書き・参考にした記事・クレジット。",
        [L("", "まとめなのだ。", "hips", "smile"),
         L("", "AIエージェントで開発は速くなる。でも、人の判断が追いつく範囲までなのだ。", "point", "smile", hold=5.5),
         L("", "大事なのは、エージェントの数より、進め方。", "idea", "joy", hold=4.0),
         L("", "そして、大きな仕事ほど、1人では回らないのだ。", "hips", "jito", hold=4.0),
         L("", "3つ目の番外編では、同じモデルで、銀行の巨大なシステムを試算するのだ。概要欄から飛べるのだ。", "idea", "joy", hold=7.5),
         L("", "数字は、仮定の多いモデルの結果なのだ。目安として見てほしいのだ。", "cheer", "smile", hold=6.0)], tail=2.5)
    return S


def add_bank_scene(show: Show, add, first: str = "最後に、巨大なシステムで試算してみたのだ。銀行の勘定系の作り直し。") -> None:
    """銀行の巨大システムの試算(run_bank.py の出力があるときだけ入れる)。"""
    d, L = show.d, Line
    if not d.bank:
        return
    B, ref = d.bank, d.bank_ref
    h, a, f, half, q = B["human"], B["all"], B["all_full"], B["half_full"], B["quarter_full"]
    oku = lambda r: f"{round(r['cost'] / 1e8, -1):.0f}億円"
    add("bank", "巨大なシステムで試算(銀行の勘定系)", "横棒グラフ。体制ごとの期間を 要件定義・開発・受入 に色分けし、右に工数と費用。人だけ 4000 人 → 全員 AI → 進め方を工夫 → 2000 人 → 1000 人・400 人 の順に出す。",
        [L(f"実例: 延べ {ref['human_pm'] / 1e4:.0f} 万人月・約 8 年・4000 億円台半ば", first + f"実例では、のべ{ref['human_pm'] / 1e4:.0f}万人月、8年、4000億円台半ばと言われる規模なのだ。", "point", "smile", hold=9.5),
         L(f"人だけ 4000 人: {h['months']:.0f} か月・{h['human_pm'] / 1e4:.0f} 万人月(実例に近い)", f"人だけ4000人で計算すると、{h['months']:.0f}か月、{h['human_pm'] / 1e4:.0f}万人月。実例に近い数字になったのだ。", "idea", "smile", hold=7.0),
         L(f"全員 AI・全部任せて全部確認: {a['months']:.0f} か月(ほぼ変わらない)", f"全員がAIを使っても、全部任せて確かめるだけだと、{a['months']:.0f}か月。ほとんど変わらないのだ。", "shrug", "trouble", hold=6.5),
         L(f"進め方を工夫: {f['months']:.0f} か月。要件定義と受入の {f['req_months'] + f['accept_months']:.0f} か月は縮まない", f"進め方を工夫すると、{f['months']:.0f}か月。でも、そのうち{f['req_months'] + f['accept_months']:.0f}か月は、要件定義と受入試験。お客さんの都合で、短くならないのだ。", "think", "smile", hold=9.0),
         L(f"人を半分の 2000 人に: 同じ {half['months']:.0f} か月で 費用は {half['cost'] / h['cost'] * 100:.0f}%", f"面白いのは、人を半分の2000人にしたとき。人だけ4000人とほぼ同じ{half['months']:.0f}か月で終わって、費用は{oku(h)}から{oku(half)}に、半分になるのだ。", "surprise", "star", hold=10.0),
         L(f"1000 人では {q['months'] / 12:.0f} 年。400 人では 60 年でも終わらない", f"でも、1000人まで減らすと{q['months'] / 12:.0f}年。400人では、60年たっても終わらなかったのだ。仕様変更が入る速さに、追いつけなくなるのだ。", "surprise", "pale", hold=9.5),
         L("人を半分にはできる。10 分の 1 にはできない(このモデルでは)", "AIで、人を半分にはできる。でも、10分の1にはできない。それが、このモデルの答えなのだ。1回ずつの計算で、仮定だらけの試算なのだ。", "hips", "jito", hold=9.0)])


def build_solo(show: Show, add) -> None:
    """前編: 1 人で請け負う開発者の 3 年間。導入(SNS の投稿・3 本立ての案内)と、開発のモデルの学会発表もここに入れる。"""
    d = show.d
    L = Line
    ar = d.arch
    big, steady, human, honest, fast = ar["claude_fast_big"], ar["claude_steady"], ar["human_small"], ar["claude_full_steady"], ar["claude_fast"]
    so, sales = d.cfg["business"]["solo"], d.cfg["business"]["sales"]
    A = so["archetypes"]
    alone, team = d.solo["big_alone"][0], d.solo["big_alone"][6]
    cancel = big["big_fate"]["解約"]
    peak_m, peak = int(big["peak3_month_med"]), round(big["peak3_med"] / 1e4)
    an = show.brooks.agents["naive"][-1]
    sat = next(r["n"] for r in show.brooks.agents["naive"] if r["n"] and r["months"] <= an["months"] * 1.02)
    tr = d.big_trace()
    total = tr["hours"] / 160.0
    at_due = tr["frames"][int(alone["claimed_months"] * 160)]["stage"]
    pct_due = 100 * sum(1 for s in at_due if s == "done") / len(at_due)
    add("sns", "導入: SNS で見かけた投稿", "SNS のタイムライン風の画面(投稿は架空のもの)。「AI エージェントを 10 体並べたら 3 か月の開発が 3 日で終わった」という投稿が流れ、返信・拡散・いいねの数が増えていく。途中で 2 つ目の投稿。最後に「本当に大儲けできる? → 検証する」の札。",
        [L("SNS で すごい投稿を見つけた", "SNSを見ていたら、すごい投稿が流れてきたのだ。", "idle", "smile", hold=3.5),
         L("AI エージェントで 爆速開発!?", "AIエージェントで爆速開発？すごいのだ！ずんだもんも真似して、大儲けするのだ！", "cheer", "star", hold=6.0),
         L("", "……でも、本当に大儲けできそうか、まずはシミュレーションで検証するのだ。", "think", "smile", hold=5.0)], lead=3.5)
    add("plan", "この動画の案内(3 本立て)", "3 枚の札(前編・後編・番外編)が並ぶ。前編に「この動画」の印。下に「後編・番外編は概要欄のリンクから」。",
        [L("", "この動画は、3本立ての前編なのだ。1人で開発を請け負う人の、3年間を計算するのだ。後編と番外編は、概要欄から飛べるのだ。", "point", "smile")])
    add("p2_opening", "冒頭ダイジェスト", "「爆速で 30 人月に手を出す人」の手取りの累計グラフが伸びていく。",
        [L(f"爆速開発で 月 {peak} 万円!", f"まずはダイジェスト。AIエージェントで爆速開発、月{peak}万円！", "cheer", "star", size=56),
         L("その人の 3 年後は?", "そう言っていた人の、3年後を計算してみたのだ。", "think", "jito", size=56)])
    add("title", "タイトル", "題名と、顧客・開発者・エージェントが並ぶ絵。",
        [L("前編: 1 人で請け負う開発者の 3 年間", "AIエージェントで開発は速くなるのか。前編は、1人で請け負う開発者の、3年間なのだ！", "cheer", "joy")])
    sc_, sm_ = d.novice["novice_school"], d.novice["novice_small"]
    nv = A["novice_small"]
    yen = lambda z: z * nv["solo_over"]["price_per_pm"] / 1e4
    add("novice", "未経験から始めたら", "未経験から始める人の、手取りの累計の折れ線(3 年)。右に、高額の講座から始めた人(1 件も取れずにやめた割合)と、講座に払わず細かい仕事を続ける人の数字。最後に、前提しだいという注記。",
        [L(f"未経験から: 1 件 {yen(nv['phases'][0]['sizes'][0]):.0f}〜{yen(nv['phases'][-1]['sizes'][-1]):.0f} 万円の仕事に応募する", "まず、未経験から始めたら。実績も人脈もないから、1件数万円の小さな仕事に、応募するのだ。", "think", "smile", hold=6.0),
         L(f"高額の講座から: {sc_['p_quit'] * 100:.0f}% が 1 件も取れずにやめた", f"{say_man(sc_['upfront_cost'])}の講座に払って始めた人は、{sc_['p_quit'] * 100:.0f}パーセントが、1件も取れずに、半年でやめたのだ。", "shrug", "pale", hold=6.5),
         L(f"細かい仕事を続ける: 3 年で {man(sm_['total_med'])}・3 年目も 月 {sm_['last12_med'] / 1e4:.0f} 万円", f"講座に払わず続けた人は、3年で{say_man(sm_['total_med'])}。3年目でも、月{sm_['last12_med'] / 1e4:.0f}万円なのだ。", "shrug", "trouble", hold=6.5),
         L("予算の大きい仕事には届かない(仮定)。結果は前提しだい", "予算の大きい仕事には届かない、と置いたのだ。ここは仮定で、結果は、前提しだいなのだ。", "think", "jito")])
    add("biz", "仕事の流れと前提", "営業 → 開発 → 検収・入金 → 保守 の流れ図。見出しに、ここからは経験者(開発や営業の経験・人脈・知名度がある人)の話であること。最初の 2 つのセリフは前置き(「SNS で目立つのはこういう人の発信が多い」は作者の見立てで、計算やデータから出したものではない)。開発者が営業から検収まで移動し、最後のセリフで保守へ。解約の条件(仮定)を赤枠で出す。",
        [L("ここからは 経験と人脈がある人の話(例外的に仕事が取れる)", "ここからは、別の人の話。開発や営業の経験があって、人脈づくりが上手だったり、経営者の知り合いが多い人は、例外的に、最初から仕事が取れるのだ。", "point", "smile"),
         L("SNS で目立つのは こういう人の発信が多い", "SNSで目立つ爆速開発の話は、こういう人の発信が多いのだ。", "idea", "jito"),
         L("1〜3 人月の仕事を かけ持ち。入金は検収のあと", "1人月から3人月の、ECサイトの開発を、かけ持ちで請け負うのだ。入金は、検収のあと。", "point", "smile", hold=7.0),
         L(f"納期の {1 + so['cancel_grace']:g} 倍を過ぎると 毎月 {so['cancel_prob_month'] * 100:.0f}% で解約(仮定)", f"約束した納期の{1 + so['cancel_grace']:g}倍を過ぎると、毎月{so['cancel_prob_month'] * 100:.0f}パーセントの確率で解約されて、入金なし、と仮定したのだ。", "think", "jito")])
    fa, st = A["claude_fast"], A["claude_steady"]
    add("types", "比べる型: 進め方と納期の約束", "経験者の 5 つの型(人だけ・堅実 / AI 併用・堅実 / AI フル活用・堅実 / 爆速・納期は標準の半分 / 爆速・30 人月の仕事にも手を出す)を全部並べた表(エージェントの数、仕様、管理のしかた、確認、納期の約束、値段、並列で受ける数、受ける仕事)。右上に爆速の定義。上に開発者とエージェントの絵。",
        [L("比べるのは 5 つの型。まず 人だけ・堅実", "比べるのは、5つの型なのだ。1つ目は、AIを使わない、人だけの堅実な人。", "point", "smile"),
         L(f"AI 併用・堅実: {st['agents']} 体・全部確かめる・納期は実績 × {st['quote']['buffer']:g}", f"2つ目は、AIを併用する、堅実な人。エージェント{st['agents']}体で、できたものは、全部確かめるのだ。", "idle", "smile"),
         L(f"AI フル活用・堅実: {A['claude_full_steady']['agents']} 体(うち管理役 {d.n_mgr} 体)・全部確かめる・納期は正直", f"3つ目は、AIをフル活用する、堅実な人。エージェント{A['claude_full_steady']['agents']}体で、{d.n_mgr}体は管理役。全部確かめて、納期は正直に言うのだ。", "point", "joy"),
         L("爆速: AI を多用して納期を短縮しつつ 案件を並列して受ける", "4つ目が、爆速の人。AIを多用して、納期を短縮しつつ、案件を並列して受けるのだ。仕様は丸投げ、確認は4分の1で、納期は標準の半分。", "idea", "joy"),
         L(f"5 つ目: 爆速のまま {A['claude_fast_big']['big']['from_month']} か月目に {A['claude_fast_big']['big']['pm']} 人月の仕事も受ける", f"5つ目は、爆速のまま、{A['claude_fast_big']['big']['from_month']}か月目に、{A['claude_fast_big']['big']['pm']}人月の仕事にも、手を出す人なのだ。", "point", "smile")])
    add("method", "学会発表(開発のモデル)", "学会発表風のスライド 7 枚(暗い会場に生成りのスライド、上に学会名の帯とページ番号): 表題 → 1. モデルの概要(作業の大きさの分布、状態の移り変わり) → 2. エージェントが失敗する確率(式とグラフ) → 3. 欠陥の混入と発見(式と、残る欠陥の棒グラフ) → 4. 調整の手間と顧客の都合(式とグラフ) → 5. エージェントの管理(管理役の係数。実際の AI エージェントのサブエージェントなどの仕組みは単純にした、という断り書き) → 6. 近似の前提。費用・実測との突き合わせのスライドは後編。",
        [L("", "計算の方法を、手短に発表するのだ。", "hips", "smile"),
         L("", f"人とエージェントが作業を取り合う様子を、1時間きざみで計算するのだ。エージェントの速さは、人の{d.cfg['ai']['agent_speed']:g}倍。", "point", "smile"),
         L("", "エージェントは、作業が長いほど、失敗しやすいのだ。", "point", "smile", hold=4.5),
         L("", "欠陥は、実装した時間に比例して、まぎれ込むのだ。", "idea", "smile", hold=4.5),
         L("", "要件定義と受入試験は、お客さんの都合で、最短の期間が決まるのだ。", "think", "smile"),
         L("", f"{fa['agents']}体の型では、{d.n_mgr}体を管理役にするのだ。実際のAIエージェントには、サブエージェントのような賢い仕組みがあるけれど、ここでは、単純な仕組みで計算したのだ。", "idea", "smile"),
         L("", "設定の半分以上は仮定で、結果は、実測ではないのだ。", "shrug", "trouble")])
    add("p2_method", "学会発表(仕事の出入りの計算)", "スライド 1 枚: 開発のモデルを案件ごとに動かすこと、納期の約束の式、評判の変わり方(納期・遅延・解約・納品後の不具合)、不具合対応の金額の数え方、くり返しの回数。",
        [L("", f"このモデルを、案件ごとに動かすのだ。納期を守ると評判が上がって、遅延や不具合で下がるのだ。3年間を、{d.cfg['solo_seeds']}回くり返すのだ。", "hips", "smile")])
    add("steady", "堅実な 2 人", "手取りの累計の折れ線グラフ(3 年)。線を伸ばす前に、型の表を一瞬見せて印を付ける。人だけ・堅実 → AI 併用・堅実 の順に伸びる。",
        [L(f"人だけ・堅実: 3 年で {man(human['total_med'])}", f"人だけで堅実にやると、3年の手取りは{say_man(human['total_med'])}。", "point", "smile", hold=6.5),
         L(f"AI 併用・堅実: {man(steady['total_med'])}(遅延・解約なし)", f"AIを併用すると、{say_man(steady['total_med'])}。{steady['total_med'] / human['total_med']:.1f}倍で、遅延も解約も、ゼロなのだ。", "cheer", "joy", hold=7.0)])
    add("fast_small", "爆速の人(納期は標準の半分)", "同じグラフに「爆速・納期は標準の半分」の線が加わる。右に、納品・遅延・解約・納品後の不具合の件数。受ける仕事の大きさは、堅実な人と同じ 1〜3 人月。",
        [L(f"爆速・納期は標準の半分: {man(fast['total_med'])}", f"爆速の人は、3年で{say_man(fast['total_med'])}。" + ("人だけで堅実にやるより、少ないのだ。" if fast["total_med"] < human["total_med"] else "AIを併用して堅実にやる人と、ほぼ同じなのだ。" if abs(fast["total_med"] / steady["total_med"] - 1) < 0.05
           else "AIを併用して堅実にやる人には、届かないのだ。" if fast["total_med"] < steady["total_med"] else "堅実な人より、多くなったのだ。"), "surprise", "surprise", hold=7.5),
         L(f"納品 {fast['delivered']:.0f} 件のうち 遅延 {fast['late']:.0f} 件。{fast['p_any_cancel'] * 100:.0f}% が解約を経験", f"でも、{fast['delivered']:.0f}件のうち{fast['late']:.0f}件が遅延。要件定義と受入試験は、お客さんの都合で進むから、作るのが速くても、約束の期間を、使い切るのだ。", "shrug", "trouble"),
         L(f"納品後の不具合 {fast['incidents']:.0f} 件(堅実は {steady['incidents']:.0f} 件)", f"確認を省いたぶん、納品後の不具合は{fast['incidents']:.0f}件。堅実な人の{steady['incidents']:.0f}件より多くて、評判も下がるのだ。", "shrug", "pale")])
    add("bigjob", "30 人月の仕事に手を出す", "30 人月の EC サイトを 1 人 + 10 体で作る 1 回の計算の記録。左に、作っている EC サイトの画面(部品が埋まっていき、残っている欠陥が赤く見える)。上に時間の帯(約束の納期・解約されうる時期・完成)。右に月数・できた割合・残っている欠陥・顧客と開発者。",
        [L(f"半年後 30 人月の仕事を受注。約束は {alone['claimed_months']:.0f} か月", f"爆速の人が、半年後に、30人月の仕事を受注。約束は{alone['claimed_months']:.0f}か月で、1人と10体で、作り始めるのだ。", "point", "smile", hold=8.0),
         L(f"約束の {alone['claimed_months']:.0f} か月。できたのは {pct_due:.0f}%", f"約束の{alone['claimed_months']:.0f}か月。できているのは、まだ{pct_due:.0f}パーセント。", "surprise", "pale"),
         L(f"完成は {total:.0f} か月目。{cancel * 100:.0f}% がその前に解約", f"この仕事だけに専念しても、終わるのは{total:.0f}か月目。{cancel * 100:.0f}パーセントが、その前に解約されたのだ。", "shrug", "pale", hold=8.0),
         L(f"同じ仕事を {team['team'].split('(')[0].strip().replace('Claude', 'AI')} なら {team['months']:.0f} か月", f"AIを使う4人のチームなら、{team['months']:.0f}か月。1人で受ける大きさでは、なかったのだ。", "idea", "smile")])
    add("big_money", "お金の流れ", "手取りの累計グラフに「爆速・30 人月の仕事にも手を出す」の線が伸びる。線の先に人の絵(手取りが山になる時期まで万歳、そのあとうなだれる)。最後に、30 人月の仕事の結末ごとの手取り(解約された回・納品できた回)と、解約が無いとした試算の札。",
        [L(f"{peak_m} か月目ごろ 月 {peak} 万円!", f"お金の流れを見るのだ。{peak_m}か月目ごろには、月{peak}万円！　でもこれは、入金が重なった、3か月の平均なのだ。", "cheer", "star", hold=8.5),
         L("大きな仕事の間は 入金がなく AI の料金だけが出ていく", "大きな仕事の間は、入金がなくて、AIの料金だけが出ていくのだ。", "shrug", "trouble"),
         L(f"3 年で {man(big['total_med'])}(人だけ・堅実の {big['total_med'] / human['total_med'] * 100:.0f}%)", f"3年で{say_man(big['total_med'])}。人だけで堅実にやった人" + ("の、およそ半分なのだ。" if big["total_med"] < 0.6 * human["total_med"] else "より、少ないのだ。" if big["total_med"] < human["total_med"] else "より、多いのだ。"), "shrug", "pale"),
         L(f"納品できた {big['big_n']['検収']} 回は {man(big['big_total_med']['検収'])}。解約の仮定しだい", f"ただし、これは、解約された人の話。{d.solo['n']}回のうち、納品までこぎつけた{big['big_n']['検収']}回は、{say_man(big['big_total_med']['検収'])}で、いちばん多いのだ。解約の条件は仮定で、結論は、この仮定しだいなのだ。", "think", "jito", hold=11.0)])
    top = honest["total_med"] >= max(a_["total_med"] for a_ in ar.values()) - 1e-9
    add("honest", "爆速にそそのかされず、堅実に AI を使い込むと", "同じグラフに「AI フル活用・堅実」の線が加わる。エージェント 10 体(うち管理役 2 体)を使うが、仕様は半分まで・成果は全部確かめる・納期は正直に言う型。",
        [L(f"AI フル活用・堅実: {man(honest['total_med'])}・遅延も解約もゼロ", f"堅実にAIを使い込んだ人は、3年で{say_man(honest['total_med'])}。遅延も解約も、ゼロで、" + ("5つの型のなかで、いちばん多いのだ。" if top else f"爆速の人の{say_man(fast['total_med'])}には、届かなかったのだ。"), "idea", "joy", hold=9.0),
         L(f"納品後の不具合は {honest['incidents']:.0f} 件(爆速は {fast['incidents']:.0f} 件)", f"納品後の不具合も{honest['incidents']:.0f}件で、爆速の人の{fast['incidents']:.0f}件より、少ないのだ。", "point", "smile")])
    net = lambda a_: a_["net_after_incident_med"]
    add("incident_cost", "不具合対応の金額を引くと", "スライド 1 枚: 型ごとに、納品後の不具合対応に使った時間を請負の単価(1 時間 5,000 円)で金額に直し、手取りから引いた額。",
        [L("", f"納品後の不具合対応を、1時間{so['price_per_pm'] / 160:,.0f}円で数えて引くと、爆速の人は{say_man(net(fast))}。" + ("堅実な人たちより、少なくなるのだ。" if net(fast) < min(net(steady), net(honest)) else "堅実な人と、同じくらいなのだ。"), "shrug", "trouble", hold=9.0)])
    add("money", "お金の前提", "スライド 1 枚: 請負の金額、手取りの定義、AI の料金の単価と根拠、不具合対応の金額の数え方、3 年間の入金と AI の料金。",
        [L("", f"お金の前提なのだ。請負は、1人月{so['price_per_pm'] / 1e4:.0f}万円。手取りは、入金からAIの料金を引いたもので、生活費や税金は、引いていないのだ。", "point", "smile", hold=9.0)])
    add("caveat", "注意", "スライド 1 枚: お金の計算の仮定(解約の条件・評判・営業、契約の形、人は学習しない など)。",
        [L("", "注意なのだ。解約の条件や評判、営業の手間は、資料がなくて、仮定で置いたのだ。契約も、請負だけ。目安として見てほしいのだ。", "shrug", "trouble", hold=10.0)])
    add("p2_ending", "まとめ", "まとめの 4 行が順に出る。次に 3 本立ての札に切り替わり、続きの後編を示す。最後にまとめへ戻り、注意書き・参考にした資料・クレジット。",
        [L("", "まとめなのだ。", "hips", "smile"),
         L("", "未経験から始めると、細かい仕事が続くのだ。", "shrug", "trouble"),
         L("", "経験と人脈がある人なら、AIで、稼ぎは増えるのだ。", "point", "joy"),
         L("", "でも、爆速より、堅実に。できない納期は、約束しないのだ。", "hips", "jito"),
         L("", "1人で大きな仕事を受けるのは、賭けになるのだ。受けるなら、チームで。", "idea", "smile"),
         L("", "続きの後編では、チームの開発が速くなるのかを、比べるのだ。概要欄から飛べるのだ。", "idea", "joy"),
         L("", "数字は、仮定の多いモデルの結果なのだ。前提と計算は、公開しているのだ。", "cheer", "smile")], tail=2.5)


# ジャンルごとの速さで、いちばん効かなかったジャンルの理由(セリフ)
WHY_SLOW = {"enterprise": "お客さんと決めることが多いぶん、人の仕事が残るのだ。", "game": "面白いかどうかを機械で確かめにくいぶん、人の仕事が残るのだ。",
            "traffic": "妥当かどうかの判断が、人に残るのだ。", "ec": "人の仕事が残るのだ。"}

BANK_IN_PART1 = False       # True にすると、銀行の試算を番外編ではなく前編のまとめの前に入れる

EDITIONS = {"extra": {"label": "番外編", "out": "ai_dev_team_x.mp4", "script": "script_x.md", "title": TITLE + " 番外編: 銀行の巨大システムを AI にやらせたら"},
            "part1": {"label": "前編", "out": "ai_dev_team_1.mp4", "script": "script.md", "title": TITLE + " 前編: 1 人で爆速開発を請け負ったら"},
            "part2": {"label": "後編", "out": "ai_dev_team_2.mp4", "script": "script_2.md", "title": TITLE + " 後編: チームの開発は速くなるのか"}}


def make_production(edition: str) -> tuple[Show, Production]:
    show = Show(edition)
    ed = EDITIONS[edition]
    prod = Production(HERE, show.d.video, build_scenes(show, edition), ed["title"], key=edition, label=ed["label"], out_name=ed["out"], script_name=ed["script"],
                      command=f"make_video.py --edition {edition}")
    show.prod = prod
    return show, prod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_arguments(ap, ["part1", "part2", "extra"])
    args = ap.parse_args()
    setup_japanese_font()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    show, prod = make_production(args.edition)
    run(prod, args, show.frame)


if __name__ == "__main__":
    main()
