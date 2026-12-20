"""開発対象のソフトのイメージ図: 作っている EC サイトの画面と、そこに出る欠陥。

画面は 8 つの商品の枠と 9 つの機能でできていて、作業が進むと部品が埋まる。欠陥が残っている部品は、
値段がマイナスになる・在庫がマイナスになる・画像が出ない・文字が化ける、などの形で赤く見せる。
どの部品にいくつ欠陥があるかは呼び出し側(計算の記録)が決める。欠陥の「見た目」は説明のための絵で、
モデルは欠陥の中身(どんな不具合か)までは計算していない。
"""

from __future__ import annotations

from .canvas import INK
from .poc import LH, LW, Shop, View, window

RED = "#d1495b"
FEATURES = [("検索", "0 件しか出ない"), ("会員登録", "登録できない"), ("ログイン", "入れない"), ("カゴ", "数が合わない"), ("注文", "二重に注文"),
            ("支払い", "金額がずれる"), ("配送", "住所が消える"), ("在庫管理", "在庫がマイナス"), ("メール通知", "届かない")]
N_PARTS = len(Shop.ITEMS) + len(FEATURES)
COLOR = "#2f8f83"


def parts_from_tasks(stages: list[str], latent: list[int]) -> list[dict]:
    """作業ごとの工程と残っている欠陥の数から、部品ごとの状態を作る(作業 k は部品 k % 17 に対応させる)。"""
    parts = [{"state": "none", "bugs": 0, "n": 0, "done": 0} for _ in range(N_PARTS)]
    for k, s in enumerate(stages):
        p = parts[k % N_PARTS]
        p["n"] += 1
        p["done"] += s == "done"
        if s not in ("new", "spec", "wait"):
            p["state"] = "wip"
            p["bugs"] += latent[k]
    for p in parts:
        if p["n"] and p["done"] == p["n"]:
            p["state"] = "done"
    return parts


def _bug(v: View, x: float, y: float, r: float = 8.0, n: int = 1) -> None:
    for k in (-0.6, 0.0, 0.6):
        v.line([x - r * 1.5, x + r * 1.5], [y + r * k - r * 0.2, y + r * k + r * 0.2], INK, 1.0)
    v.circle(x, y, r, RED, INK, 1.0)
    if n > 1:
        v.text(x, y, str(n), r * 1.3, "#ffffff", weight="bold")


def draw(v: View, parts: list[dict], title: str = "作っている EC サイト", note: str = "赤 = まだ残っている欠陥") -> None:
    """parts は N_PARTS 個の {"state": none / wip / done, "bugs": 残っている欠陥の数}。"""
    window(v, note, title, COLOR)
    v.rrect(24, 430, 590, 34, "#f1efe8", "#cfcabb", 1, 17)
    v.text(44, 447, "https://shop.example/", 15, "#6b6759", ha="left")
    for k, (name, price, col) in enumerate(Shop.ITEMS):
        p = parts[k]
        x, y = 24 + (k % 4) * 149, 232 - (k // 4) * 200
        if p["state"] == "none":
            v.rrect(x, y, 140, 186, "#faf9f5", "#dedad0", 1, 10)
            continue
        a = 1.0 if p["state"] == "done" else 0.5
        b = p["bugs"]
        v.rrect(x, y, 140, 186, "#fff1ef" if b else "#ffffff", RED if b else "#cfcabb", 3 if b else 1, 10)
        v.rrect(x + 12, y + 84, 116, 90, "#f7f6f1", r=8, alpha=a)
        if b >= 3:                                              # 画像が出ない
            v.line([x + 40, x + 100], [y + 104, y + 154], RED, 3)
            v.line([x + 40, x + 100], [y + 154, y + 104], RED, 3)
        else:
            v.circle(x + 70, y + 129, 30, col, alpha=a)
        v.text(x + 12, y + 62, "縺ゅ>縺?繧" if b >= 4 else name, 17, RED if b >= 4 else INK, ha="left", weight="bold", alpha=a)
        v.text(x + 12, y + 38, f"¥-{price:,}" if b >= 1 else f"¥{price:,}", 16, RED if b >= 1 else INK, ha="left", weight="bold" if b >= 1 else "normal", alpha=a)
        v.text(x + 12, y + 15, "在庫 -3" if b >= 2 else "在庫 5", 13, RED if b >= 2 else "#6b6759", ha="left", weight="bold" if b >= 2 else "normal", alpha=a)
        if p["state"] == "wip":
            v.text(x + 128, y + 15, "作成中", 12, "#8a8678", ha="right")
        if b:
            _bug(v, x + 126, y + 172, 9, b)
    v.text(640, 446, "機能", 16, "#6b6759", ha="left")
    for k, (name, symptom) in enumerate(FEATURES):
        p = parts[len(Shop.ITEMS) + k]
        y = 392 - k * 41
        if p["state"] == "none":
            v.rrect(640, y, 280, 35, "#faf9f5", "#dedad0", 1, 6)
            continue
        a = 1.0 if p["state"] == "done" else 0.5
        b = p["bugs"]
        v.rrect(640, y, 280, 35, "#fff1ef" if b else "#eef6f4", RED if b else "#cfcabb", 2.5 if b else 1, 6)
        v.text(654, y + 17, name, 15, INK, ha="left", weight="bold", alpha=a)
        if b:
            v.text(890, y + 17, symptom, 14, RED, ha="right", weight="bold")
            _bug(v, 906, y + 17, 8, b)
        else:
            v.text(906, y + 17, "作成中" if p["state"] == "wip" else "OK", 13, "#8a8678" if p["state"] == "wip" else COLOR, ha="right", weight="bold")


def draw_item(v: View, state: str, bugs: int) -> None:
    """商品 1 つのページを大きく描く(工程の紹介用)。欠陥の数に応じて、値段・在庫・画像・名前の順におかしくなる。"""
    window(v, "赤 = 残っている欠陥", "作っているもの: 商品のページ", COLOR)
    if state == "none":
        v.rrect(60, 60, LW - 120, 390, "#faf9f5", "#dedad0", 2, 14)
        v.text(LW / 2, 255, "まだ何もない", 34, "#b9b5a8")
        return
    a = 1.0 if state == "done" else 0.55
    name, price, col = Shop.ITEMS[0]
    v.rrect(60, 80, 380, 370, "#f7f6f1", RED if bugs >= 3 else "#cfcabb", 4 if bugs >= 3 else 1, 14)
    if bugs >= 3:
        v.line([150, 350], [170, 360], RED, 8)
        v.line([150, 350], [360, 170], RED, 8)
        v.text(250, 110, "画像が出ない", 26, RED, weight="bold")
    else:
        v.circle(250, 265, 120, col, alpha=a)
    v.text(490, 400, "縺ゅ>縺?繧薙＃" if bugs >= 4 else name, 60, RED if bugs >= 4 else INK, ha="left", weight="bold", alpha=a)
    v.text(490, 300, f"¥-{price}" if bugs >= 1 else f"¥{price}", 64, RED if bugs >= 1 else INK, ha="left", weight="bold", alpha=a)
    v.text(490, 220, "在庫 -3 個" if bugs >= 2 else "在庫 5 個", 34, RED if bugs >= 2 else "#6b6759", ha="left", weight="bold" if bugs >= 2 else "normal", alpha=a)
    v.rrect(490, 90, 380, 80, COLOR, r=14, alpha=a)
    v.text(680, 130, "カゴに入れる" if state == "done" else "作成中", 34, "#ffffff", weight="bold")
    for i in range(bugs):
        _bug(v, 880 - i * 44, 420, 15)


__all__ = ["draw", "parts_from_tasks", "N_PARTS", "LW", "LH"]
