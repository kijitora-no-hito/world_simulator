"""開発対象の見本: 4 つのジャンルを、それぞれ小さな「実際に動くもの」で見せる。

どれもこのファイルの中で本当に計算している(車の列の追従、落ち物ゲームの自動プレイ、店の注文、受注から入金までの伝票)。
ただし本編の分析で扱う「3 人月の EC サイト」などを作ったものではなく、ジャンルの雰囲気を伝えるための見本。
画面の数字は、その場の計算の値。
"""

from __future__ import annotations

import math

import numpy as np

from .canvas import INK, PEOPLE, Canvas

LW, LH = 960, 540        # 見本 1 つの画面(この中の座標で描き、全画面なら 2 倍、4 つ並べるなら等倍にする)
TEAL = "#1f9e8f"


class View:
    """Canvas の一部に、拡大・平行移動して描く。"""

    def __init__(self, c: Canvas, ox: float, oy: float, k: float):
        self.c, self.ox, self.oy, self.k = c, ox, oy, k

    def X(self, x):
        return self.ox + np.asarray(x) * self.k

    def Y(self, y):
        return self.oy + np.asarray(y) * self.k

    def rect(self, x, y, w, h, fc, ec="none", lw=0.0, alpha=1.0):
        self.c.rect(self.X(x), self.Y(y), w * self.k, h * self.k, fc, ec, lw * self.k, alpha)

    def rrect(self, x, y, w, h, fc, ec="none", lw=0.0, r=6.0, alpha=1.0):
        self.c.rrect(float(self.X(x)), float(self.Y(y)), w * self.k, h * self.k, fc, ec, lw * self.k, r * self.k, alpha)

    def circle(self, x, y, r, fc, ec="none", lw=0.0, alpha=1.0):
        self.c.circle(self.X(x), self.Y(y), r * self.k, fc, ec, lw * self.k, alpha)

    def poly(self, pts, fc, ec="none", lw=0.0, alpha=1.0):
        self.c.poly([(self.X(x), self.Y(y)) for x, y in pts], fc, ec, lw * self.k, alpha)

    def line(self, xs, ys, color=INK, lw=1.5, alpha=1.0):
        self.c.line(self.X(xs), self.Y(ys), color, lw * self.k, alpha)

    def text(self, x, y, s, px=16, color=INK, ha="center", va="center", weight="normal", alpha=1.0, box=None):
        self.c.text(self.X(x), self.Y(y), s, px * self.k, color, ha, va, weight, alpha, box)


def window(v: View, title: str, genre: str, color: str) -> None:
    """見本の外枠(アプリの窓のような見た目)。中身は x 20〜940、y 20〜470 に描く。"""
    v.rrect(8, 8, LW - 16, LH - 16, "#ffffff", "#b9b5a8", 1.5, 12)
    v.rrect(8, LH - 62, LW - 16, 54, color, "none", 0, 12)
    v.rect(8, LH - 62, LW - 16, 20, color)
    v.text(28, LH - 35, genre, 22, "#ffffff", ha="left", weight="bold")
    v.text(LW - 28, LH - 35, title, 17, "#ffffff", ha="right")


class Show:
    """見本 1 つ。作った時点で全フレームぶんを計算し終え、frame / draw は描くだけ。"""
    genre = title = ""
    color = INK

    def frame(self, c: Canvas, i: int):
        c.begin()
        self.draw(View(c, 0, 0, 2.0), i)
        return c.fig

    def summary(self) -> dict:
        return {}


# ============================================================ 交通シミュレーション

class Traffic(Show):
    """環状の道路を走る車の列(最適速度モデル)。各車は、前の車との車間から決まる「出したい速さ」に近づくように加減速する。

        dv/dt = a (V(h) − v),   V(h) = tanh(h − 2) + tanh(2)

    文献(Bando ほか 1995)によれば、一様な流れは a < 2 V'(h) のとき不安定になり、渋滞の波が自然に生じる。
    見本では、この条件を満たす設定で計算し、文献どおり渋滞が生じることを右のグラフで確かめる。
    """
    genre, title, color = "交通シミュレーション", "環状の道路を走る車の列(最適速度モデル)", "#5b6fb5"
    N, A = 30, 1.0
    CENTER, RADIUS = (320, 245), 175

    @staticmethod
    def V(h):
        return np.tanh(h - 2.0) + math.tanh(2.0)

    def __init__(self, seed: int, n_frames: int, fps: int):
        rng = np.random.default_rng(seed)
        n, length = self.N, 2.0 * self.N                         # 平均の車間 h = 2
        x = np.arange(n) * 2.0 + rng.normal(0, 0.05, n)
        v = np.full(n, float(self.V(2.0)))
        dt, sub = 0.05, 8
        self.X, self.S, self.stat = [], [], []
        self.h_min = float("inf")
        for _ in range(n_frames):
            for _ in range(sub):
                h = (np.roll(x, -1) - x) % length
                v = np.maximum(v + self.A * (self.V(h) - v) * dt, 0.0)
                x = (x + v * dt) % length
                self.h_min = min(self.h_min, float(h.min()))
            self.X.append(x / length)
            self.S.append(v.copy())
            self.stat.append((v.min(), v.mean(), v.max()))
        self.stat = np.array(self.stat)
        self.v_uniform = float(self.V(2.0))
        self.v_top = 2.0 * math.tanh(2.0)                         # 車間が十分に広いときの速さ
        self.slope2 = 2.0                                         # 2 V'(h) = 2 sech²(h − 2)。h = 2 では 2
        self.fps = fps

    def summary(self) -> dict:
        return {"cars": self.N, "min_headway": self.h_min, "speed_spread_end": float(self.stat[-1, 2] - self.stat[-1, 0])}

    def draw(self, v: View, i: int) -> None:
        from matplotlib import cm
        window(v, self.title, self.genre, self.color)
        cx, cy = self.CENTER
        R = self.RADIUS
        th = np.linspace(0, 2 * math.pi, 120)
        for rr, col, lw in ((R, "#3b414c", 30), (R, "#e9e6da", 1.2)):
            v.line(cx + rr * np.cos(th), cy + rr * np.sin(th), col, lw)
        ang = 2 * math.pi * self.X[i]
        for a_, s in zip(ang, self.S[i]):
            v.circle(cx + R * math.cos(a_), cy + R * math.sin(a_), 10.5, cm.RdYlGn(0.08 + 0.84 * min(1.0, s / self.v_top)), "#ffffff", 0.8)
        v.text(cx, cy + 12, f"{self.N} 台", 26, INK, weight="bold")
        v.text(cx, cy - 20, "赤いほど遅い", 14, "#6b6759")
        # 右: 文献の条件との突き合わせ(検証)
        x0, x1, y0, y1 = 640, 920, 170, 370
        v.text(x0, 440, "検証: 文献の条件どおりに渋滞が生じるか", 16, INK, ha="left", weight="bold")
        v.text(x0, 412, f"条件 a < 2V'(h): a = {self.A:g}、2V'(h) = {self.slope2:g} → 生じるはず", 13, "#6b6759", ha="left")
        v.rect(x0, y0, x1 - x0, y1 - y0, "#f7f6f1", "#b9b5a8", 1)
        t = np.arange(i + 1)
        xs = x0 + (x1 - x0) * t / (len(self.stat) - 1)
        top = self.v_top * 1.05
        for k_, (col, lw) in enumerate((("#d1495b", 1.6), (INK, 2.2), ("#3a8f5a", 1.6))):
            v.line(xs, y0 + (y1 - y0) * self.stat[: i + 1, k_] / top, col, lw)
        yu = y0 + (y1 - y0) * self.v_uniform / top
        v.line([x0, x1], [yu, yu], "#8a8676", 1.0)
        v.text(x1 - 4, yu + 10, "一様な流れの速さ", 11, "#8a8676", ha="right")
        for n_, (col, name) in enumerate((("#3a8f5a", "最も速い車"), (INK, "平均"), ("#d1495b", "最も遅い車"))):
            v.text(x0 + (0, 100, 160)[n_], 388, "━ " + name, 12, col, ha="left", weight="bold")
        spread = self.stat[i, 2] - self.stat[i, 0]
        v.text(x0, 136, f"速さのばらつき  {spread:.2f}", 20, INK, ha="left", weight="bold")
        v.text(x0, 106, "渋滞が生じている" if spread > 0.3 else "まだ一様に流れている", 16, "#d1495b" if spread > 0.3 else "#3a8f5a", ha="left", weight="bold")
        v.text(x0, 76, f"時刻 {i * 0.4:5.1f}(無次元)  車の数は保存", 14, "#6b6759", ha="left")
        v.text(x0, 50, "式と条件: Bando ほか (1995)", 13, "#6b6759", ha="left")


# ============================================================ ゲーム

class Game(Show):
    genre, title, color = "ゲーム", "落ちてくる星を集め、岩をよける(自動プレイ)", "#c0563f"
    BOX = (30, 40, 560, 420)

    def __init__(self, seed: int, n_frames: int, fps: int):
        rng = np.random.default_rng(seed + 1)
        bx, by, bw, bh = self.BOX
        dt, speed = 1.0 / fps, 250.0
        px, score, lives, missed, objs, next_spawn, flash = bx + bw / 2, 0, 3, 0, [], 0.3, 0.0
        self.S = []
        for f in range(n_frames):
            t = f * dt
            level = 1 + int(t // 4)
            fall = 120 + 22 * level
            if t >= next_spawn:
                objs.append([rng.uniform(bx + 24, bx + bw - 24), by + bh - 10, "rock" if rng.random() < 0.3 else "star"])
                next_spawn = t + rng.uniform(0.35, 0.8) / (1 + 0.12 * level)
            # 自動プレイ: 間に合う星のうち、いちばん早く落ちてくるものへ向かう。岩が近くに落ちそうなら離れる
            target = None
            for x, y, kind in sorted(objs, key=lambda o: o[1]):
                if kind == "star" and abs(x - px) <= speed * (y - by - 30) / fall + 26:
                    target = x
                    break
            move = 0.0 if target is None else float(np.clip(target - px, -speed * dt, speed * dt))
            for x, y, kind in objs:
                if kind == "rock" and (y - by - 30) / fall < 0.45 and abs(x - (px + move)) < 46:
                    away = 1.0 if px >= x else -1.0
                    if px + away * 50 < bx + 20 or px + away * 50 > bx + bw - 20:
                        away = -away
                    move = away * speed * dt
            px = float(np.clip(px + move, bx + 22, bx + bw - 22))
            keep = []
            for o in objs:
                o[1] -= fall * dt
                if o[1] <= by + 44:
                    if abs(o[0] - px) < 34:
                        if o[2] == "star":
                            score += 1
                        else:
                            lives -= 1
                            flash = 0.5
                    elif o[2] == "star":
                        missed += 1
                    continue
                keep.append(o)
            objs = keep
            flash = max(0.0, flash - dt)
            if lives <= 0:                                       # 3 回当たったら最初から
                lives, objs = 3, []
            self.S.append((px, [tuple(o) for o in objs], score, lives, missed, level, flash))

    def summary(self) -> dict:
        _, _, score, _, missed, level, _ = self.S[-1]
        return {"score": score, "missed_stars": missed, "level": level}

    def draw(self, v: View, i: int) -> None:
        window(v, self.title, self.genre, self.color)
        bx, by, bw, bh = self.BOX
        px, objs, score, lives, missed, level, flash = self.S[i]
        v.rect(bx, by, bw, bh, "#1b2440", INK, 2)
        rng = np.random.default_rng(5)
        for _ in range(40):                                      # 背景の小さな星(飾り)
            v.circle(bx + rng.uniform(5, bw - 5), by + rng.uniform(40, bh - 5), rng.uniform(0.8, 1.8), "#5c6a99")
        v.rect(bx, by, bw, 26, "#2f5d50")
        for x, y, kind in objs:
            if kind == "star":
                pts = [(x + (15 if k % 2 == 0 else 6.5) * math.sin(k * math.pi / 5), y + (15 if k % 2 == 0 else 6.5) * math.cos(k * math.pi / 5)) for k in range(10)]
                v.poly(pts, "#ffd84d", "#8a6d00", 1)
            else:
                pts = [(x + 16 * math.cos(a) * (0.8 + 0.2 * math.cos(3 * a)), y + 16 * math.sin(a) * (0.85 + 0.15 * math.sin(2 * a))) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
                v.poly(pts, "#8a8f98", "#3b3f46", 1.2)
        body = "#ff8a80" if flash > 0 and int(flash * 20) % 2 == 0 else "#7fd6c2"
        v.rrect(px - 22, by + 22, 44, 36, body, INK, 1.5, 10)     # 自機(かごを持った丸い生き物)
        v.circle(px - 8, by + 44, 3, INK); v.circle(px + 8, by + 44, 3, INK)
        v.poly([(px - 28, by + 62), (px + 28, by + 62), (px + 20, by + 50), (px - 20, by + 50)], "#c9a227", INK, 1.2)
        v.text(640, 420, "スコア", 18, "#6b6759", ha="left")
        v.text(920, 414, f"{score}", 54, INK, ha="right", weight="bold")
        v.text(640, 330, "残り", 18, "#6b6759", ha="left")
        for k in range(3):
            v.circle(790 + k * 48, 330, 15, "#d1495b" if k < lives else "#e3dfd2", INK, 1.2)
        v.text(640, 250, "レベル", 18, "#6b6759", ha="left")
        v.text(920, 250, f"{level}", 34, INK, ha="right", weight="bold")
        v.text(640, 180, "取りこぼした星", 18, "#6b6759", ha="left")
        v.text(920, 180, f"{missed}", 34, INK, ha="right", weight="bold")
        v.text(640, 80, "遊んで面白いかは、機械では判定しにくい", 15, self.color, ha="left", weight="bold")


# ============================================================ EC サイト

class Shop(Show):
    genre, title, color = "EC サイト", "商品を見て、カゴに入れて、注文する", "#2f8f83"
    ITEMS = [("りんご", 120, "#d1495b"), ("パン", 260, "#c9a227"), ("コーヒー豆", 980, "#7a5230"), ("ノート", 180, "#3d7dca"),
             ("えんぴつ", 90, "#e07b39"), ("マグカップ", 1200, "#7768ae"), ("くつした", 550, "#5aa469"), ("ぼうし", 2400, "#b565a7")]

    def __init__(self, seed: int, n_frames: int, fps: int):
        rng = np.random.default_rng(seed + 2)
        dt = 1.0 / fps
        n = len(self.ITEMS)
        stock = [int(x) for x in rng.integers(2, 7, n)]
        restock_at = [None] * n
        shoppers, orders, sales, n_orders, dropped, next_in, sid = [], [], 0, 0, 0, 0.2, 0
        self.S = []
        for f in range(n_frames):
            t = f * dt
            if t >= next_in:
                sid += 1
                shoppers.append({"id": sid, "item": int(rng.integers(n)), "until": t + rng.uniform(0.5, 1.1), "left": int(rng.integers(1, 4)), "cart": []})
                next_in = t + rng.exponential(0.42)
            for k in range(n):
                if restock_at[k] is not None and t >= restock_at[k]:
                    stock[k], restock_at[k] = stock[k] + 5, None
            keep = []
            for s in shoppers:
                if t < s["until"]:
                    keep.append(s)
                    continue
                k = s["item"]
                if stock[k] - sum(1 for o in shoppers for c in o["cart"] if c == k) > 0 and rng.random() < 0.55:
                    s["cart"].append(k)
                s["left"] -= 1
                if s["left"] > 0:
                    s["item"], s["until"] = int(rng.integers(n)), t + rng.uniform(0.5, 1.1)
                    keep.append(s)
                elif s["cart"] and rng.random() < 0.7:            # 注文: 在庫を引き、売上に足す
                    amount = 0
                    for k in s["cart"]:
                        stock[k] -= 1
                        amount += self.ITEMS[k][1]
                        if stock[k] == 0 and restock_at[k] is None:
                            restock_at[k] = t + 2.5
                    n_orders += 1
                    sales += amount
                    orders.append((n_orders, len(s["cart"]), amount, t))
                elif s["cart"]:
                    dropped += 1
            shoppers = keep
            self.S.append((list(stock), [(s["id"], s["item"], len(s["cart"])) for s in shoppers], orders[-6:], sales, n_orders, dropped))
        self.fps = fps

    def summary(self) -> dict:
        return {"orders": self.S[-1][4], "sales_yen": self.S[-1][3], "abandoned_carts": self.S[-1][5]}

    def draw(self, v: View, i: int) -> None:
        window(v, self.title, self.genre, self.color)
        stock, shoppers, orders, sales, n_orders, dropped = self.S[i]
        v.rrect(24, 430, 590, 34, "#f1efe8", "#cfcabb", 1, 17)
        v.text(44, 447, "https://shop.example/  (見本の店)", 15, "#6b6759", ha="left")
        for k, (name, price, col) in enumerate(self.ITEMS):
            x, y = 24 + (k % 4) * 149, 232 - (k // 4) * 200
            here = [s for s in shoppers if s[1] == k]
            v.rrect(x, y, 140, 186, "#ffffff", TEAL if here else "#cfcabb", 3 if here else 1, 10)
            v.rrect(x + 12, y + 84, 116, 90, "#f7f6f1", r=8)
            v.circle(x + 70, y + 129, 30, col, alpha=1.0 if stock[k] else 0.25)
            v.text(x + 12, y + 62, name, 17, INK, ha="left", weight="bold")
            v.text(x + 12, y + 38, f"¥{price:,}", 16, INK, ha="left")
            if stock[k]:
                v.text(x + 12, y + 15, f"在庫 {stock[k]}", 13, "#6b6759", ha="left")
            else:
                v.text(x + 70, y + 129, "売り切れ", 17, "#ffffff", box="#d1495b", weight="bold")
            for n_, (sid, _, cart) in enumerate(here[:4]):       # いま見ている客(丸)と、カゴの中の数
                cx = x + 122 - n_ * 26
                v.circle(cx, y + 20, 10, PEOPLE[sid % len(PEOPLE)], INK, 1)
                if cart:
                    v.text(cx, y + 20, str(cart), 12, "#ffffff", weight="bold")
        v.text(640, 440, "注文", 18, "#6b6759", ha="left")
        for n_, (no, items, amount, t0) in enumerate(reversed(orders)):
            fresh = (i / self.fps - t0) < 0.6
            v.rrect(640, 386 - n_ * 40, 280, 34, "#e3f1ef" if fresh else "#f7f6f1", r=6)
            v.text(652, 403 - n_ * 40, f"#{no:03d}  {items} 点", 15, INK, ha="left")
            v.text(908, 403 - n_ * 40, f"¥{amount:,}", 15, INK, ha="right", weight="bold")
        v.text(640, 132, "売上", 18, "#6b6759", ha="left")
        v.text(920, 128, f"¥{sales:,}", 34, INK, ha="right", weight="bold")
        v.text(640, 84, f"注文 {n_orders} 件", 17, INK, ha="left")
        v.text(920, 84, f"買わずに帰った {dropped} 人", 17, "#6b6759", ha="right")
        v.text(640, 46, "丸は、いま商品を見ている客", 14, "#6b6759", ha="left")


# ============================================================ 業務基幹システム

class Backoffice(Show):
    genre, title, color = "業務基幹システム", "受注から入金まで、伝票が部署を回る", "#6b5b95"
    STEPS = ["受注", "在庫引当", "出荷", "請求", "入金"]
    PRICE, DAY = 3000, 0.7             # 単価 [円]、1 日 = 0.7 秒

    def __init__(self, seed: int, n_frames: int, fps: int):
        rng = np.random.default_rng(seed + 3)
        dt = 1.0 / fps / self.DAY                                  # 1 フレーム = 何日か
        stock, on_order, slips, next_in, day_f = 30, [], [], 0.1, 0.0
        closing, last_close = 5, 0
        self.S, self.stock_hist = [], []
        for f in range(n_frames):
            day_f = f * dt
            if day_f >= next_in:
                slips.append({"id": len(slips) + 1, "qty": int(rng.integers(1, 6)), "stage": 0, "since": day_f, "due": day_f + 0.5})
                next_in = day_f + rng.exponential(0.45)
            for o in [o for o in on_order if day_f >= o[0]]:      # 発注した分が届く
                stock += o[1]
                on_order.remove(o)
            if stock + sum(q for _, q in on_order) < 15:          # 発注点を割ったら発注(3 日で届く)
                on_order.append((day_f + 3.0, 40))
            close_now = int(day_f) // closing > last_close         # 締め日: 出荷済みの伝票をまとめて請求する
            if close_now:
                last_close = int(day_f) // closing
            for s in slips:
                st = s["stage"]
                if st == 0 and day_f >= s["due"]:
                    s.update(stage=1, since=day_f)
                elif st == 1 and stock >= s["qty"]:               # 在庫が足りるまで待つ
                    stock -= s["qty"]
                    s.update(stage=2, since=day_f, due=day_f + 1.0)
                elif st == 2 and day_f >= s["due"] and day_f - s["since"] >= 1.0:
                    s["shipped"] = True
                    if close_now:
                        s.update(stage=3, since=day_f, due=day_f + rng.uniform(2.0, 5.0))
                elif st == 3 and day_f >= s["due"]:
                    s.update(stage=4, since=day_f)
            ar = sum(s["qty"] for s in slips if s["stage"] == 3) * self.PRICE
            paid = sum(s["qty"] for s in slips if s["stage"] == 4) * self.PRICE
            self.stock_hist.append(stock)
            self.S.append((day_f, stock, [(s["id"], s["stage"], s["since"], s["qty"]) for s in slips], ar, paid, bool(on_order), close_now))
        self.closing = closing
        self.close_frames = [f for f, s in enumerate(self.S) if s[6]]

    def summary(self) -> dict:
        day, stock, slips, ar, paid, _, _ = self.S[-1]
        return {"days": day, "orders": len(slips), "paid_yen": paid, "receivable_yen": ar, "stock": stock, "stock_min": int(min(self.stock_hist))}

    def draw(self, v: View, i: int) -> None:
        window(v, self.title, self.genre, self.color)
        day, stock, slips, ar, paid, ordering, _ = self.S[i]
        xs = [110 + k * 185 for k in range(5)]
        for k, name in enumerate(self.STEPS):
            v.rrect(xs[k] - 80, 228, 160, 208, "#f3f0f8", "#b9b5a8", 1, 10)
            v.text(xs[k], 416, name, 19, INK, weight="bold")
            if k < 4:
                v.poly([(xs[k] + 84, 345), (xs[k] + 84, 325), (xs[k] + 100, 335)], "#8a8678")
            v.text(xs[k], 244, f"{sum(1 for s in slips if s[1] == k)} 件", 14, "#6b6759")
        count = [0] * 5
        for sid, st, since, qty in slips:                         # 伝票: 入金済みは新しい 12 枚だけ見せる
            if st == 4 and sum(1 for s in slips if s[1] == 4 and s[0] > sid) >= 12:
                continue
            n_ = count[st]; count[st] += 1
            if n_ >= 12:
                continue
            tx, ty = xs[st] - 54 + (n_ % 4) * 36, 376 - (n_ // 4) * 44
            u = min(1.0, (day - since) / 0.35)
            if st > 0 and u < 1:                                  # 前の部署から移ってくる
                tx = xs[st - 1] + (tx - xs[st - 1]) * u * u * (3 - 2 * u)
            late = st == 1 and day - since > 0.6
            v.rect(tx - 14, ty - 18, 28, 36, "#ffe3e0" if late else "#ffffff", "#d1495b" if late else INK, 1)
            v.text(tx, ty + 6, f"{sid}", 10, INK)
            v.text(tx, ty - 8, f"×{qty}", 9, "#6b6759")
        closing_flash = any(0 <= i - f < 18 for f in self.close_frames)
        v.text(30, 456, f"{int(day) + 1} 日目", 20, INK, ha="left", weight="bold")
        v.text(140, 455, f"締め日は {self.closing} 日ごと" + ("  ← 締め: まとめて請求" if closing_flash else ""), 15, "#d1495b" if closing_flash else "#6b6759", ha="left",
               weight="bold" if closing_flash else "normal")
        # 下: 在庫の推移と、お金
        x0, x1, y0, y1 = 30, 480, 40, 180
        v.text(x0, 200, f"在庫  {stock} 個" + ("(発注中)" if ordering else ""), 17, INK, ha="left", weight="bold")
        v.rect(x0, y0, x1 - x0, y1 - y0, "#f7f6f1", "#b9b5a8", 1)
        h = np.array(self.stock_hist[: i + 1], dtype=float)
        v.line(x0 + (x1 - x0) * np.arange(i + 1) / (len(self.S) - 1), y0 + (y1 - y0) * h / 75.0, self.color, 2)
        v.line([x0, x1], [y0 + (y1 - y0) * 15 / 75.0] * 2, "#d1495b", 1, 0.6)
        v.text(x1 - 4, y0 + (y1 - y0) * 15 / 75.0 + 9, "発注点", 11, "#d1495b", ha="right")
        v.text(540, 170, "売掛金(請求済み・未入金)", 15, "#6b6759", ha="left")
        v.text(920, 138, f"¥{ar:,}", 28, INK, ha="right", weight="bold")
        v.text(540, 90, "入金の累計", 15, "#6b6759", ha="left")
        v.text(920, 58, f"¥{paid:,}", 28, INK, ha="right", weight="bold")


SHOWS = {"enterprise": Backoffice, "ec": Shop, "traffic": Traffic, "game": Game}


def four_up(c: Canvas, shows: dict, i: int):
    """4 つの見本を 1 画面に並べる。"""
    c.begin()
    for k, key in enumerate(SHOWS):
        shows[key].draw(View(c, (k % 2) * 960, (1 - k // 2) * 540, 1.0), i)
    return c.fig
