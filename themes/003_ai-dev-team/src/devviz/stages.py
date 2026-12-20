"""工程の紹介: 作業 1 件が、営業から保守まで、誰の手を通るかを順に見せる。

これは計算結果ではなく、モデルの説明のための絵。各工程の下に出す数字は config/default.yaml の値をそのまま表示する。
札に付く欠陥の数は例で、計算した値ではない(画面にもそう書く)。
"""

from __future__ import annotations

from . import product
from .poc import View
from .canvas import CUSTOMER, INK, PEOPLE, Canvas, bubble, bug, card, lerp, person, robot, smooth

TEAL = "#1f9e8f"
POS = {"cust": 170, "owner": 460, "agent": 770, "inspector": 1000, "peer": 1230}
FLOOR = 440


def build(cfg: dict) -> list[dict]:
    """工程の一覧。who = 動く登場人物、at = 札を持っている者、bugs = 札に残っている欠陥の数(例)。"""
    a, p, L, b, g = cfg["ai"], cfg["process"], cfg["lifecycle"], cfg["business"], cfg["genres"]["ec"]
    s, m = b["sales"], b["maintenance"]
    pc = lambda x: f"{x * 100:.0f}%"
    return [
        dict(name="営業", text="提案と見積もりを出して、仕事を取る", param=f"1 件の受注に {s['base_h']:g} 時間 + 仕事の量の {s['frac_of_work'] * 100:g}%。受注率 {pc(s['win_rate'])}",
             who={"cust": "talk", "owner": "talk"}, at="none", bugs=0, say=("owner", "こう作ります")),
        dict(name="要件定義", text="何を作るかを顧客と決める。顧客の都合より速くは進まない", param=f"期間は {L['req_pace_coef']:g} × 人月^(1/3) か月より短くならない",
             who={"cust": "talk", "owner": "think"}, at="cust", bugs=0, say=("cust", "こういうものが欲しい")),
        dict(name="仕様・設計", text="人が作り方を決める", param=f"AI に手伝わせると {a['spec_speedup']:g} 倍の速さ",
             who={"owner": "think"}, at="owner", bugs=0, say=None),
        dict(name="指示", text="エージェントに作業を渡す", param=f"人の手間: 実装時間の {pc(a['steer_ratio'])}",
             who={"owner": "talk", "agent": "idle"}, at="agent", bugs=0, say=("owner", "これをお願い")),
        dict(name="実装(エージェント)", text="エージェントが作る。速いが、長い作業ほど失敗しやすい", param=f"仮定: 速さは人の {a['agent_speed']:g} 倍(人の稼働 1 時間のあいだに {a['agent_speed']:g} 時間ぶん進む)。{a['horizon_h']:g} 時間ぶんの作業をやり遂げる確率は 50%",
             who={"agent": "work"}, at="agent", bugs=0, say=None),
        dict(name="失敗 → 立て直し", text="エージェントが行き詰まると、人が引き取って立て直す", param=f"人の手間: 実装時間の {pc(a['rescue_ratio'])}",
             who={"agent": "fail", "owner": "work"}, at="owner", bugs=4, say=None, tired=True),
        dict(name="検査役のエージェント", text="別のエージェントが先に目を通す(置く進め方のときだけ)", param=f"欠陥の {pc(a['areview_find'])} を見つける",
             who={"inspector": "work"}, at="inspector", bugs=3, say=None),
        dict(name="持ち主の確認", text="指示した人が、できあがりを確かめる", param=f"人の手間: 実装時間の {pc(a['check_ratio'])}。欠陥の {pc(a['check_find'])} を見つける",
             who={"owner": "think"}, at="owner", bugs=2, say=None),
        dict(name="相互レビュー", text="ほかの人が読んで確かめる", param=f"実装時間の {pc(p['review_ratio'])}(エージェントが書いたものは {a['review_factor']:g} 倍)。欠陥の {pc(p['review_find'])} を見つける",
             who={"peer": "think"}, at="peer", bugs=1, say=None),
        dict(name="検証", text="動かして確かめる。機械にできる分はエージェント、残りは人", param=f"EC サイトでは {pc(g['auto_share'])} をエージェントに任せられる",
             who={"agent": "work", "peer": "work"}, at="peer", bugs=1, say=None, tool="check"),
        dict(name="受入試験", text="顧客が確かめる。ここも顧客の都合で進む", param=f"期間は {L['accept_coef']:g} × 人月^(1/3) か月。残った欠陥の {pc(L['accept_find'])} が見つかる",
             who={"cust": "think"}, at="cust", bugs=1, say=None),
        dict(name="納品", text="引き渡しと、使い始めの手伝い", param=f"実装時間の {pc(L['deliver_ratio'])}(その {pc(L['deliver_ai_share'])} は AI に任せられる)",
             who={"owner": "talk", "cust": "cheer"}, at="cust", bugs=1, say=("owner", "できました")),
        dict(name="保守", text="納品のあとで見つかった欠陥を直す。機能の追加も続く", param=f"{m['years']:g} 年間。残存バグ 1 件の対応に {m['incident_h']:g} 時間",
             who={"cust": "slump", "owner": "work"}, at="owner", bugs=1, say=("cust", "値段がおかしい…"), tired=True),
    ]


class Stages:
    def __init__(self, cfg: dict, fps: int = 30, seconds_each: float = 4.5):
        self.steps, self.fps = build(cfg), fps
        self.each = int(seconds_each * fps)
        self.n_frames = self.each * len(self.steps)

    def _card_xy(self, at: str) -> tuple[float, float]:
        if at == "none":
            return POS["owner"], FLOOR + 800
        return POS[at] + (84 if at in ("cust", "owner", "peer") else 0), FLOOR + (105 if at in ("cust", "owner", "peer") else 215)

    def frame(self, c: Canvas, f: int):
        f = min(f, self.n_frames - 1)
        return self.frame_at(c, f // self.each, (f % self.each) / self.each, f / self.fps)

    def frame_at(self, c: Canvas, k: int, u: float, sec: float, title: str | None = None):
        """k 番目の工程の、進み具合 u(0〜1)の絵。右下は解説役のために空けてある。"""
        st, prev = self.steps[k], self.steps[max(k - 1, 0)]
        c.begin()
        c.text(40, 1036, title or "作業 1 件が通る道すじ", 44, INK, ha="left", weight="bold")
        c.text(1880, 1040, "モデルの説明のための絵(欠陥の数と見た目は例)", 22, "#6b6759", ha="right")
        n = len(self.steps)
        xs = [110 + i * (1700 / (n - 1)) for i in range(n)]
        c.line([xs[0], xs[-1]], [940, 940], "#cfcabb", 5)
        c.line([xs[0], lerp(xs[max(k - 1, 0)], xs[k], smooth(u * 4))], [940, 940], TEAL, 5)
        short = {"検査役のエージェント": "検査役", "持ち主の確認": "確認"}
        for i, s in enumerate(self.steps):
            now = i == k
            c.circle(xs[i], 940, 15 if now else 9, TEAL if i <= k else "#ffffff", INK, 1.5)
            c.text(xs[i], 898 - (26 if i % 2 else 0), short.get(s["name"], s["name"].split("(")[0].split(" →")[0]), 19 if not now else 22,
                   INK if i <= k else "#8a8678", weight="bold" if now else "normal")
        c.rrect(60, FLOOR - 30, 1290, 34, "#c3cbc5", r=14)
        who = st["who"]
        dim = lambda key: 1.0 if key in who else 0.28
        person(c, POS["cust"], FLOOR, 1.35, CUSTOMER, who.get("cust", "idle"), sec * 1.5, dim("cust"), tie=True, face="tired" if who.get("cust") == "slump" else "smile")
        c.text(POS["cust"], FLOOR - 58, "顧客", 24, INK, alpha=dim("cust"))
        person(c, POS["owner"], FLOOR, 1.35, PEOPLE[0], who.get("owner", "idle"), sec * 2, dim("owner"), face="tired" if st.get("tired") else "smile")
        c.text(POS["owner"], FLOOR - 58, "開発者(持ち主)", 24, INK, alpha=dim("owner"))
        robot(c, POS["agent"], FLOOR, 1.5, PEOPLE[0], who.get("agent", "idle"), sec * 2.5, dim("agent"), tool=st.get("tool") if "agent" in who else None)
        c.text(POS["agent"], FLOOR - 58, "エージェント", 24, INK, alpha=dim("agent"))
        robot(c, POS["inspector"], FLOOR, 1.25, PEOPLE[0], who.get("inspector", "idle"), sec * 2.5 + 0.4, dim("inspector"), tool="magnifier")
        c.text(POS["inspector"], FLOOR - 58, "検査役", 24, INK, alpha=dim("inspector"))
        person(c, POS["peer"], FLOOR, 1.35, PEOPLE[1], who.get("peer", "idle"), sec * 2 + 0.5, dim("peer"))
        c.text(POS["peer"], FLOOR - 58, "ほかの開発者", 24, INK, alpha=dim("peer"))
        # 札(前の工程の持ち主から、いまの持ち主へ動く)と、いま残っている欠陥の数
        (xa, ya), (xb, yb) = self._card_xy(prev["at"]), self._card_xy(st["at"])
        m = smooth(u * 3.2)
        x, y = lerp(xa, xb, m), lerp(ya, yb, m) + 60 * (1 - (2 * m - 1) ** 2) * (1 if (xa != xb) else 0)
        if st["bugs"] > prev["bugs"]:
            nb = st["bugs"] if u > 0.45 else prev["bugs"]
        elif st["bugs"] < prev["bugs"]:
            nb = st["bugs"] if u > 0.5 else prev["bugs"]
        else:
            nb = st["bugs"]
        if st["at"] != "none" or prev["at"] != "none":
            card(c, x, y, 90, "", "#d6efe9" if st["name"] in ("納品",) else "#fff6c9", INK, 2.5)
            for i in range(nb):
                bug(c, x - 30 + i * 22, y + 56, 9)
            if st["bugs"] < prev["bugs"] and 0.5 < u < 0.9:       # 見つけた欠陥が飛んでいく
                v = (u - 0.5) / 0.4
                bug(c, x - 30 + st["bugs"] * 22 + 70 * v, y + 56 + 80 * v, 9, 1 - v)
                c.text(x + 100, y + 140, "見つけた", 24, "#d1495b", weight="bold", alpha=1 - v)
        if st["say"] and 0.15 < u < 0.9:
            key, words = st["say"]
            bubble(c, POS[key], FLOOR + 200, words, 28)
        # 作っているものの画面(欠陥が残っていると、値段や在庫がおかしくなる)
        state = "none" if k < 4 else ("done" if k >= 11 else "wip")
        product.draw_item(View(c, 1390, 500, 0.51), state, nb)
        # 説明
        c.rrect(40, 30, 1440, 310, "#ffffff", "#cfcabb", 1.5, 22)
        c.text(80, 284, f"{k + 1} / {n}", 26, "#8a8678", ha="left")
        c.text(190, 282, st["name"], 52, INK, ha="left", weight="bold")
        c.text(80, 190, st["text"], 32, INK, ha="left")
        c.text(80, 100, "モデルの値  " + st["param"], 26, TEAL, ha="left", weight="bold")
        return c.fig
