"""転倒と怪我の見込み。

- 転ぶ(つまずく)確率は、装置を 1 回使うごとの値(config の injury.fall_prob)。
- 転んだときに、救急搬送されるほどの怪我をする確率は、そのときの勢いを「落下の高さ」に直して決める。
    高さ h = 速さ² ÷ 2g + 転げ落ちる高さ
    ふつうの勢い(h が 1 m 未満): エスカレーターに立っていて転んだ場合の確率 × (h ÷ そのときの h)   … 勢いに比例
    大きな勢い(h が 1 m 以上):   (h − 1 m) ÷ 3 m(4 m で必ず怪我)
  立っていて転んだ場合の確率は、都内の救急搬送の人数(2023 年、約 1,400 人)に桁を合わせた値で、利用の回数の見積もりに左右される。
"""

from __future__ import annotations

G = 9.8
KINDS = ("stand", "walk", "stairs", "ride")


def fall_height(cfg: dict, key: str, v: float) -> float:
    return v * v / (2 * G) + cfg["injury"]["tumble_height_m"].get(key, 0.0)


def injury_prob(cfg: dict, key: str, v: float) -> float:
    """転んだときに、救急搬送されるほどの怪我をする確率。"""
    J = cfg["injury"]
    h = fall_height(cfg, key, v)
    h_stand = fall_height(cfg, "stand", J["stand_speed_ms"])
    return max(J["severe_per_fall_stand"] * h / h_stand, min(1.0, max(0.0, (h - J["severe_from_m"]) / (J["severe_sure_m"] - J["severe_from_m"]))))


def speeds(cfg: dict) -> dict:
    climb = cfg["people"]["climb_speed"]["mean"]
    belt = cfg["injury"]["stand_speed_ms"]
    return {"stand": belt, "walk": belt + climb, "stairs": climb, "cable": belt}


def expected(row: dict, cfg: dict, layout: str = "base", walk_factor: float | None = None) -> tuple[float, float]:
    """乗り方の内訳(run.py の出力の share1_*・share2_*)から、1 人あたりの「転ぶ回数」と「救急搬送されるほどの怪我」の見込みを求める。

    walk_factor を与えると、歩く人の転ぶ確率を「立つ人の walk_factor 倍」に置き換える(感度を見るため)。
    """
    J, v = cfg["injury"], speeds(cfg)
    pf = dict(J["fall_prob"])
    if walk_factor is not None:
        pf["walk"] = pf["stand"] * walk_factor
    falls = hurt = 0.0
    for b in (1, 2):
        for kind in ("stand", "walk", "stairs"):
            key = "cable" if ("cable" in layout and kind == "stand") else kind
            n = row[f"share{b}_{kind}"]
            falls += n * pf[key]
            hurt += n * pf[key] * injury_prob(cfg, key, v[key])
    if "catapult" in layout:                      # 乗った人は、着地を 2 回する
        for land in row["land_ms"]:
            falls += row["share1_ride"] * pf["catapult"]
            hurt += row["share1_ride"] * pf["catapult"] * injury_prob(cfg, "catapult", land)
    return falls, hurt
