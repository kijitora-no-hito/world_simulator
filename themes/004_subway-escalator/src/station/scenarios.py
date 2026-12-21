"""検討する案(乗り方・設備の構成)を、設定の書き換えとして定義する。"""

from __future__ import annotations

import copy
import math

G = 9.8

MODES = {"walk_right": "①片側を空けて右を歩く", "stand_both": "②両側とも立つ", "walk_both": "③両側とも歩く"}


def _stairs_only(c: dict) -> None:
    """④エスカレーターをやめて、同じ幅の階段にする(下りの 1 基は下りのまま)。"""
    for key in ("bank1", "bank2"):
        c[key] = [d if d.get("direction") == "down" else {"type": "stairs", "lanes": d["lanes"]} for d in c[key]]


def _less_down(c: dict) -> None:
    """⑤下りの 2 列を 1 列に減らし、空いた 1 列を上りのエスカレーターにする。"""
    down = c["bank2"].pop()
    c["bank2"] += [{"type": "escalator", "speed_mpm": down["speed_mpm"], "lanes": 1, "mode": "single"}, {"type": "none", "lanes": 1, "label": "下り(1 列)"}]


def _through(c: dict) -> None:
    """⑥ホームの床から B2 の途中まで、動く床とエスカレーターでひと続きにする(B3→B2 の普通の速さの 1 基の位置を通る)。"""
    c["floor_belt"] = {"speed_mpm": c["bank1"][0]["speed_mpm"], "length_m": 60.0}
    c["station"]["through_into_b2_m"] = 8.0
    c["bank1"][0] = dict(c["bank1"][0], through=0)
    c["bank2"][0] = {"type": "none", "lanes": c["bank2"][0]["lanes"]}


def _all_fast(c: dict, mpm: float) -> None:
    for key in ("bank1", "bank2"):
        for d in c[key]:
            if d["type"] == "escalator":
                d["speed_mpm"] = mpm


def _reverse_down(c: dict) -> None:
    for d in c["bank2"]:
        d.pop("direction", None)


def _split(c: dict) -> None:
    """B3→B2 の 2 基を、立つ専用と歩く専用に分ける。"""
    c["bank2"][0]["mode"], c["bank2"][1]["mode"] = "stand_both", "walk_both"


def _wide(c: dict) -> None:
    for key in ("bank1", "bank2"):
        for d in c[key]:
            if d["type"] == "escalator" and d.get("direction") != "down":
                d["lanes"] = 3


def _escalator_for_stairs(c: dict) -> None:
    c["bank1"][1] = {"type": "escalator", "speed_mpm": 30, "lanes": 2}


def _carrier(spec_of):
    """上りのエスカレーターを、まとめて運ぶ装置に置き換える。spec_of(高さ) が装置の設定を返す。"""
    def f(c: dict) -> None:
        for key, rise in (("bank1", c["station"]["rise1_m"]), ("bank2", c["station"]["rise2_m"])):
            c[key] = [dict(spec_of(rise), lanes=d["lanes"]) if d["type"] == "escalator" and d.get("direction") != "down" else d for d in c[key]]
    return f


def paternoster(rise: float) -> dict:
    """循環式のエレベーター(パターノスター)。箱は止まらずに回り続け、2 人ずつ乗る。速さ 0.3 m/s、箱の間隔 3.5 m。"""
    return {"type": "paternoster", "label": "循環式エレベーター", "batch": 2, "period_s": 3.5 / 0.3, "ride_s": rise / 0.3}


def big_lift(rise: float) -> dict:
    """大型エレベーター 2 台(1 台 24 人)。往復 = 昇降 2 回 + 乗り降り。エスカレーター 1 基ぶんの場所に 2 台は入らないが、甘めに置く。"""
    cycle = 2 * (rise / 1.5 + 4.0) + 2 * 20.0          # 速さ 1.5 m/s、加減速で 4 秒、乗り降り各 20 秒
    return {"type": "lift", "label": "大型エレベーター", "batch": 24, "period_s": cycle / 2, "ride_s": rise / 1.5 + 4.0, "board_headway_s": 0.5}


def _catapult(c: dict) -> None:
    """二段カタパルト。B4 の 1 台目で B3 へ飛び、着地点に置いた 2 台目でそのまま B2 へ飛ぶ。

    放物線のいちばん高い所(上下の速さ 0)で上の階に着くように撃つ。横の速さは残る。空気抵抗は無視。
    ほぼ途切れずに 1 秒に 1 人を撃ち出せるとする。着地のたびに一定の確率で転ぶ(config の injury)。
    """
    S = c["station"]
    tan = math.tan(math.radians(S["incline_deg"]))
    dx = [S["rise1_m"] / tan + 2.0, S["b3"]["length_m"] - 3.0 + S["rise2_m"] / tan + 2.0]      # 横に飛ぶ距離(2 台目は B3 の端から 3 m)
    t = [math.sqrt(2 * S[f"rise{k}_m"] / G) for k in (1, 2)]
    spec = {"type": "catapult", "label": "二段カタパルト", "lanes": 2, "batch": 1, "period_s": 1.0, "pause_s": 0.3, "ride_s": t[0] + 0.3 + t[1], "through": 0, "board_headway_s": 0.5,
            "flight_s": t, "dx_m": dx, "land_ms": [dx[k] / t[k] for k in (0, 1)], "launch_ms": [math.hypot(dx[k] / t[k], G * t[k]) for k in (0, 1)]}
    c["bank1"][0] = spec
    c["bank2"][0] = {"type": "none", "lanes": c["bank2"][0]["lanes"]}


def _cable(c: dict) -> None:
    """ケーブルのリフト。動くケーブルの取っ手に手でぶら下がって上る。運ぶ能力は、立って乗るエスカレーターと同じと置く。"""
    for key in ("bank1", "bank2"):
        c[key] = [dict(d, type="cable", label="ケーブルのリフト") if d["type"] == "escalator" and d.get("direction") != "down" else d for d in c[key]]


def _catapult_cable(c: dict) -> None:
    """斬新な案: エスカレーターの位置に二段カタパルト、階段と残りのエスカレーターの位置にケーブルのリフトを置く(階段は無くなる)。"""
    _catapult(c)
    c["bank1"][1] = {"type": "cable", "speed_mpm": 30, "lanes": c["bank1"][1]["lanes"], "label": "ケーブルのリフト"}
    c["bank2"] = [dict(d, type="cable", label="ケーブルのリフト") if d["type"] == "escalator" and d.get("direction") != "down" else d for d in c["bank2"]]


# 構成(設備の案)。apply が None なら基本の構成
LAYOUTS = {
    "base": ("基本(エスカレーター + 階段)", None),
    "stairs_only": ("④エスカレーターをやめて全部階段", _stairs_only),
    "less_down": ("⑤下りを 1 列に減らして上りを 1 列増やす", _less_down),
    "through": ("⑥ホームから B2 の途中まで動く床でつなぐ", _through),
    "fast40": ("全部を高速(40 m/分)にする", lambda c: _all_fast(c, 40)),
    "fast45": ("全部を 45 m/分にする(法令の上限)", lambda c: _all_fast(c, 45)),
    "reverse": ("下りを上りに切り替える(上り 3 基)", _reverse_down),
    "wide": ("エスカレーターを 3 人幅にする", _wide),
    "esc_for_stairs": ("B4→B3 の階段もエスカレーターにする", _escalator_for_stairs),
}
# 乗り方に関係しない、斬新な代替案
ODDS = {
    "paternoster": ("循環式エレベーター(パターノスター)", _carrier(paternoster)),
    "big_lift": ("大型エレベーター(24 人乗り × 2 台)", _carrier(big_lift)),
    "catapult_cable": ("二段カタパルト + ケーブルのリフト", _catapult_cable),
}
# 乗り方の工夫(②や①に足すもの)
TWEAKS = {
    "pack": ("②両側とも立ち、前の人のすぐ後ろに詰めて乗る", "stand_both", lambda c: c["people"].__setitem__("adjacent_step_prob", 1.0)),
    "gap": ("②両側とも立ち、1 段ずつ空けて乗る", "stand_both", lambda c: c["people"].__setitem__("adjacent_step_prob", 0.0)),
    "split": ("B3→B2 を立つ専用と歩く専用に分ける", "walk_right", _split),
}


def make(cfg: dict, mode: str = "walk_right", layout: str = "base", alight: int | None = None, trains: int = 1, offset_s: float = 0.0, extra=None) -> dict:
    """基本の設定から、乗り方・構成・降りる人数を変えた設定を作る。"""
    c = copy.deepcopy(cfg)
    c["escalator_mode"] = mode
    table = {**LAYOUTS, **ODDS}
    if table[layout][1] is not None:
        table[layout][1](c)
    for key in ("bank1", "bank2"):          # 1 列だけのエスカレーターは、歩く列にも立つ列にも分けられない
        for d in c[key]:
            if d.get("mode") == "single":
                d["mode"] = "walk_both" if mode == "walk_both" else "stand_both"
    n = alight if alight is not None else c["trains"][0]["alight"]
    c["trains"] = [{"side": k % 2, "t": k * offset_s, "alight": n} for k in range(trains)]
    if extra is not None:
        extra(c)
    return c


def with_waiting(per_door: int):
    """列車を 2 番線に着け、向かいの 1 番線のドアごとに per_door 人が次の電車を待っている状態にする。"""
    def f(c: dict) -> None:
        c["trains"][0]["side"] = 1
        c["waiting"] = {"per_door": per_door, "sides": [0]}
    return f
