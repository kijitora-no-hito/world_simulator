"""空中写真と OpenStreetMap から、木を 1 本ずつ置いて 3D の形にする。

別のアプリ diorama_maker の作り方(bake/Vegetation.kt・TreeProtos.kt)を移したもの:
    1. 写真の画素ごとに「樹冠かどうか」を色(緑み・色相・明るさ・ざらつき)で決める。しきい値は土地の分類(森・公園・草地・その他)で変える。
    2. 樹冠の密な所を「森」とし、4.5 m の格子を揺らして木を置く。
    3. 森の外(街路樹・庭木・公園)は、樹冠のかたまりの中心を探して 1 本ずつ置く。
    4. OpenStreetMap の木(natural=tree)・並木(tree_row)・生け垣(hedge)は、そのまま置く。
    5. 木の色は、その場所の写真の色から決める。

もとのアプリと違う所(ここでの簡略化):
    - 写真の色の補正は、明るさの幅を広げるだけ(色かぶりの補正はしない)。しきい値はもとの値のまま。
    - 森の木どうしの最小間隔の確認はしない(格子で置くので、ほぼ保たれる)。
    - 森の中の小さな穴(幅 20 m ほどまで)を埋めて、そこにも木を置く。
    - 森の木が 1 タイルの上限を超えるときは、格子を粗くして樹冠を太らせる(無作為に間引くと、跡がまだらに空く)。
    - 「緑」とみなす色相を青緑(215 度)まで広げている(同じく、色かぶりを補正していないぶんの手当て)。
    - 色からの針葉樹の判定を 0.05 倍に弱め、木の色を葉の緑へ 4 割寄せている(写真の色かぶりを補正していないぶんの手当て)。
    - 乱数は numpy のもの(タイルの番号から種を決めるので、同じタイルからは同じ結果)。
    - 木の形は、遠景用の軽い形と、いちばん軽い形の 2 段だけ。1 タイルの本数が多いと、軽い形にし、さらに多いと間引いて樹冠を太らせる。

木の位置と高さは写真からの推定で、測ったものではない。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

BROAD, CONIFER, NARROW, PINE, SHRUB = 0, 1, 2, 3, 4
FOREST, SCRUB, PARK, OPEN = 1, 2, 3, 4                      # 土地の分類(0 はその他)
TRUNK_RGB = np.array([0.36, 0.28, 0.20])


def land_class(tags: dict) -> int:
    """緑地の面のタグから、土地の分類を返す(0 = どれでもない)。"""
    lu, na, le = tags.get("landuse"), tags.get("natural"), tags.get("leisure")
    if lu == "forest" or na == "wood":
        return FOREST
    if na in ("scrub", "heath"):
        return SCRUB
    if le in ("park", "garden") or lu in ("cemetery", "orchard"):
        return PARK
    if lu or le in ("pitch", "golf_course") or na == "grassland":
        return OPEN
    return 0


SPECIES = (                                                  # (名前の一部, 形, 高さ [m], 樹冠の半径 ÷ 高さ)
    (("ginkgo", "イチョウ"), NARROW, 14.0, 0.22),
    (("cryptomeria", "chamaecyparis", "abies", "picea", "スギ", "ヒノキ", "モミ", "トウヒ"), CONIFER, 20.0, 0.16),
    (("pinus", "マツ"), PINE, 10.0, 0.40),
    (("larix", "populus", "metasequoia", "カラマツ", "ポプラ", "メタセコイア"), NARROW, 18.0, 0.16),
    (("prunus", "cerasus", "サクラ"), BROAD, 8.0, 0.60),
    (("zelkova", "ケヤキ"), BROAD, 16.0, 0.42),
    (("platanus", "liriodendron", "cinnamomum", "プラタナス", "ユリノキ", "クス"), BROAD, 13.0, 0.40),
)


def species_default(tags: dict) -> tuple[int, float, float]:
    """木のタグから (形, 高さ, 半径 ÷ 高さ) の既定値を返す。"""
    text = " ".join(str(tags.get(k, "")) for k in ("genus", "species", "taxon", "species:ja")).lower()
    for names, kind, height, ratio in SPECIES:
        if any(n.lower() in text for n in names):
            return kind, height, ratio
    if tags.get("leaf_type") == "needleleaved":
        return CONIFER, 15.0, 0.18
    return BROAD, 9.0, 0.38


def grade(photo: np.ndarray) -> np.ndarray:
    """写真(0〜1 の RGB)の明るさの幅を広げる。明るさの 0.5%〜99.5% の位置を 0〜1 に伸ばす(伸ばすのは 1.3 倍まで)。"""
    lum = photo @ np.array([0.299, 0.587, 0.114])
    lo, hi = np.percentile(lum, [0.5, 99.5])
    gain = min(1.0 / max(hi - lo, 1e-3), 1.3)
    return np.clip((photo - lo) * gain, 0.0, 1.0)


def _hue_sat(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """色相 [度] と彩度(HSV)。"""
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    d = mx - mn
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    safe = np.where(d > 1e-9, d, 1.0)
    hue = np.where(mx == r, ((g - b) / safe) % 6.0, np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0)) * 60.0
    return np.where(d > 1e-9, hue, 0.0), np.where(mx > 1e-9, d / np.where(mx > 1e-9, mx, 1.0), 0.0)


# 「緑」とみなす色相の上限 [度]。もとのアプリは 165(写真の色かぶりを補正したあとの値)。ここでは補正していないので、
# 国土地理院の写真の山の森は、日陰の斜面を中心に 4 割以上の画素が 165〜220(青緑)に出て、木が置かれなかった(高尾山で確認)。
# 青緑まで緑に入れる。水面・建物・道路は別に除いている。
GREEN_HUE_MAX = 215.0


def canopy_mask(photo: np.ndarray, classes: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """画素ごとに、樹冠かどうか。photo は補正後の写真、classes は土地の分類、blocked は建物・道路・水面など木を置かない所。"""
    r, g, b = photo[..., 0], photo[..., 1], photo[..., 2]
    exg = 2.0 * g - r - b
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    hue, sat = _hue_sat(photo)
    mean = ndimage.uniform_filter(lum, 5)
    std = np.sqrt(np.maximum(ndimage.uniform_filter(lum * lum, 5) - mean * mean, 0.0))
    green = (hue >= 60) & (hue <= GREEN_HUE_MAX)
    autumn = (hue >= 12) & (hue <= 58) & (sat > 0.22)
    forest = (((exg > -0.03) & green) | autumn | ((lum < 0.16) & (sat > 0.08))) & (std > 0.010) & (lum < 0.62)
    park = (((exg > 0.025) & green) | autumn) & (std > 0.028) & (lum < 0.50)
    open_ = (exg > 0.06) & green & (std > 0.05) & (lum < 0.36)
    other = (((exg > 0.025) & green) | (autumn & (std > 0.05))) & (std > 0.026) & (lum < 0.55)
    raw = np.where(classes == FOREST, forest, np.where(classes == PARK, park, np.where(classes == OPEN, open_, other))) & ~blocked
    return ndimage.uniform_filter(raw.astype(np.float32), 3) > 0.42


def _conifer_probability(rgb: np.ndarray) -> np.ndarray:
    """写真の色から、針葉樹である確率(紅葉は低く、暗くて青みのある緑は高く)。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    p = np.where(r > 0.95 * g, 0.08, np.where(((b - r) > -0.015) & (lum < 0.30), 0.8, np.where(lum < 0.22, 0.55, 0.2)))
    return p * CONIFER_TRUST


# 色からの針葉樹の判定を、どれだけ信じるか。もとのアプリは写真の色かぶりを補正してから判定するが、ここでは補正していないので、
# 国土地理院の写真(暗くて青みがかる)では都心の公園まで針葉樹だらけになった。絵を見て 0.05 倍に弱めた(置き値。色だけからは、針葉樹は多くて 4%)。
# そのぶん、スギ・ヒノキの山も、OpenStreetMap の面に leaf_type が無ければ広葉樹で出る。
CONIFER_TRUST = 0.05
# 森の格子を粗くしたときの、樹冠の半径 ÷ 格子の間隔(の下限)。揺らした格子の隙間が埋まる太さとして、樹冠の覆う割合を測って決めた置き値。
COARSE_CROWN = 0.95
LEAF_TYPE_P = {"needleleaved": 0.92, "broadleaved": 0.08, "mixed": 0.5}      # 緑地の面の leaf_type → 針葉樹の確率


def tree_color(rgb: np.ndarray) -> np.ndarray:
    """その場所の写真の色(n×3)から、木の色を決める。灰色っぽければ緑へ寄せ、青い影は緑に置き換え、明るさを 0.20〜0.42 に収める。"""
    rgb = np.array(rgb, float)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    _, sat = _hue_sat(rgb)
    dull = sat < 0.12
    rgb[dull] = rgb[dull] * 0.5 + lum[dull, None] * 0.45 * np.array([0.85, 1.15, 0.7])
    shadow = rgb[:, 2] > 0.92 * rgb[:, 1]
    q = np.clip(lum / 0.30, 0.6, 1.4)
    rgb[shadow] = rgb[shadow] * 0.35 + 0.65 * np.array([0.25, 0.33, 0.17]) * q[shadow, None]
    lum = np.maximum(rgb @ np.array([0.299, 0.587, 0.114]), 1e-6)
    rgb = rgb * (np.clip(lum, 0.20, 0.42) / lum)[:, None] * 1.05
    # ここでの足し算: 写真の青みが残って木が青緑に沈むので、同じ明るさの葉の緑へ 4 割寄せ、全体を少し明るくする(絵を見て決めた置き値)
    leaf = np.array([0.30, 0.42, 0.18])
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    rgb = 0.6 * rgb + 0.4 * leaf * (lum / (leaf @ np.array([0.299, 0.587, 0.114])))[:, None]
    return np.clip(rgb * 1.2, 0.0, 1.0)


@dataclass
class Trees:
    """置いた木。位置は画素の座標(列 x、行 y。小数つき)。"""
    x: np.ndarray
    y: np.ndarray
    height: np.ndarray         # [m]
    radius: np.ndarray         # 樹冠の半径 [m]
    kind: np.ndarray           # BROAD・CONIFER・NARROW・PINE・SHRUB
    color: np.ndarray          # n×3(0〜1)
    seed: np.ndarray           # 0〜1(向きと形のばらつき)

    def __len__(self) -> int:
        return len(self.x)


def _smoothstep(a: float, b: float, v: np.ndarray) -> np.ndarray:
    t = np.clip((v - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def place_trees(photo: np.ndarray, cell_m: float, classes: np.ndarray, blocked: np.ndarray, rng: np.random.Generator,
                fixed: list[tuple[float, float, dict]] | None = None, rows: list[tuple[np.ndarray, dict]] | None = None,
                hedges: list[np.ndarray] | None = None, elevation: np.ndarray | None = None, leaf: np.ndarray | None = None,
                forest_budget: int = 18000) -> Trees:
    """木を置く。

    photo は写真(0〜1 の RGB、補正前でよい)、cell_m は 1 画素の長さ [m]、classes は土地の分類、blocked は木を置かない所。
    fixed は OpenStreetMap の木 (列, 行, タグ)、rows は並木の折れ線(画素の座標の n×2)とタグ、hedges は生け垣の折れ線。
    elevation を与えると、標高 1,500 m より上で針葉樹を増やす。leaf は、緑地の面の leaf_type から決めた針葉樹の確率(分からない所は NaN)。
    forest_budget は森に置く木の本数の上限。超えるときは格子を粗くして樹冠を太らせ、覆う面積を保つ(本数と樹冠の大きさは現実と離れる)。
    """
    photo = grade(photo)
    h, w = classes.shape
    canopy = canopy_mask(photo, classes, blocked)
    lum = photo @ np.array([0.299, 0.587, 0.114])
    box = max(int(round(13.0 / cell_m)) | 1, 3)
    density = ndimage.uniform_filter(canopy.astype(np.float32), box)
    forest = (density > 0.55) | ((classes == FOREST) & (density > 0.22))
    # ここでの足し算: 森の中の小さな穴(幅 20 m ほどまで)は、木が無いのではなく、影や暗さで樹冠と判定できなかった所とみなして埋める。
    # 埋めないと、山の森が現実よりまばらに出た(高尾山で確認)。建物・道路・水面は blocked で別に除く。
    k = max(int(round(10.0 / cell_m)), 1)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    closed = ndimage.binary_closing(np.pad(forest, k, mode="edge"), structure=xx * xx + yy * yy <= k * k)[k:-k, k:-k]
    filled = closed & ~forest
    forest = closed
    to_canopy = ndimage.distance_transform_edt(~canopy) * cell_m            # 樹冠の外で、樹冠までの距離
    in_canopy = ndimage.distance_transform_edt(canopy) * cell_m             # 樹冠の中で、縁までの距離
    in_forest = ndimage.distance_transform_edt(forest) * cell_m
    blur = ndimage.uniform_filter(photo, (3, 3, 1))
    conifer_p = _conifer_probability(blur)
    if leaf is not None:
        conifer_p = np.where(np.isnan(leaf), conifer_p, leaf)
    out: list[tuple] = []                                                   # (x, y, 高さ, 半径, 形)

    # 森: 4.5 m の格子を揺らして置く。本数が上限を超えるなら、格子を粗くする(あとから無作為に間引くと、跡がまだらに空いて
    # 山の森が現実よりまばらに見えた。高尾山で確認)
    room = float((forest & ~blocked).sum()) * cell_m * cell_m
    coarse = 0.7 * room / 4.5**2 > forest_budget
    step_m = math.sqrt(room / forest_budget) if coarse else 4.5
    step = step_m / cell_m
    gx, gy = np.meshgrid(np.arange(int(w / step) + 1), np.arange(int(h / step) + 1))
    px = (gx + 0.15 + 0.7 * rng.random(gx.shape)) * step
    py = (gy + 0.15 + 0.7 * rng.random(gy.shape)) * step
    ok = (px < w) & (py < h)
    px, py = px[ok], py[ok]
    ix, iy = px.astype(int), py.astype(int)
    ok = forest[iy, ix] & ((to_canopy[iy, ix] <= 1.5) | filled[iy, ix]) & ~blocked[iy, ix]
    px, py, ix, iy = px[ok], py[ok], ix[ok], iy[ok]
    p = conifer_p[iy, ix].copy()
    high = elevation[iy, ix] > 1500.0 if elevation is not None else np.zeros(len(px), bool)
    p[high] += 0.35
    conifer = rng.random(len(px)) < p
    keep = conifer | (rng.random(len(px)) >= 0.30) | coarse                 # 広葉樹は 3 割を捨てる(格子を粗くしたときは捨てない)
    edge = 0.68 + 0.32 * _smoothstep(0.0, 12.0, in_forest[iy, ix])
    u1, u2, u3 = rng.random(len(px)), rng.random(len(px)), rng.random(len(px))
    height = np.where(conifer, (18.0 + 10.0 * u1) * edge, (10.0 + 8.0 * u1) * edge)
    radius = np.where(conifer, height * 0.11 + 0.7, 4.5 * (0.72 + 0.25 * u2))
    if coarse:                                                              # 隣の木と樹冠が重なる太さにする
        radius = np.maximum(radius, step_m * (COARSE_CROWN + 0.2 * u2))
    kind = np.where(conifer, np.where(high & (u3 < 0.4), NARROW, CONIFER), BROAD)
    out += list(zip(px[keep], py[keep], height[keep], radius[keep], kind[keep]))

    # OpenStreetMap の木・並木・生け垣(重なりを調べずに置く)
    marked: list[tuple[float, float]] = []
    for x, y, tags in fixed or []:
        k, hh, ratio = species_default(tags)
        t = _meters(tags.get("height"))
        hh = t if t is not None and 1.0 <= t <= 60.0 else hh
        d = _meters(tags.get("diameter_crown"))
        out.append((x, y, hh, d / 2.0 if d else hh * ratio, k))
        marked.append((x, y))
    for line, tags in rows or []:
        k, hh, ratio = species_default(tags)
        t = _meters(tags.get("height"))
        for x, y in _along(line, 8.0 / cell_m, 4.0 / cell_m):
            tall = t if t is not None and 1.0 <= t <= 60.0 else hh * (0.85 + 0.30 * rng.random())
            out.append((x, y, tall, tall * ratio, k))
            marked.append((x, y))
    for line in hedges or []:
        out += [(x, y, 1.3, 0.7, SHRUB) for x, y in _along(line, 1.1 / cell_m, 0.55 / cell_m)]

    # 森の外: 樹冠のかたまりの中心を探す
    score = np.where(canopy & ~forest, 1.25 - lum, 0.0)
    score = ndimage.uniform_filter(ndimage.uniform_filter(score, 3), 3)
    win = 2 * int(round(2.5 / cell_m)) + 1
    peak = (score == ndimage.maximum_filter(score, win)) & (score >= 0.42) & (in_canopy >= 1.2)
    cy, cx = np.nonzero(peak)
    order = np.argsort(-in_canopy[cy, cx], kind="stable")
    cell = 8.0 / cell_m
    taken: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for x, y in marked:
        taken.setdefault((int(x // cell), int(y // cell)), []).append((x, y, 3.5 / 0.85))
    for i in order:
        x, y = float(cx[i]) + 0.5, float(cy[i]) + 0.5
        r = float(np.clip(in_canopy[cy[i], cx[i]] * 1.1, 2.0, 8.0))
        key = (int(x // cell), int(y // cell))
        near = [t for dx in (-1, 0, 1) for dy in (-1, 0, 1) for t in taken.get((key[0] + dx, key[1] + dy), [])]
        if any(math.hypot(x - tx, y - ty) * cell_m < 0.85 * max(r, tr_) for tx, ty, tr_ in near):
            continue
        taken.setdefault(key, []).append((x, y, r))
        conifer = rng.random() < conifer_p[cy[i], cx[i]] and rng.random() < 1.0 / 3.0
        height = min(r * (2.2 + 0.8 * rng.random()) * (1.5 if conifer else 1.0), 25.0)
        k = CONIFER if conifer else NARROW if (r < 2.4 and rng.random() < 0.30) else BROAD
        out.append((x, y, height, max(1.6, 0.8 * r) if conifer else r, k))

    # やぶ
    step = 2.5 / cell_m
    gx, gy = np.meshgrid(np.arange(int(w / step) + 1), np.arange(int(h / step) + 1))
    px = gx * step + rng.random(gx.shape) * 2.0 / cell_m
    py = gy * step + rng.random(gy.shape) * 2.0 / cell_m
    ok = (px < w) & (py < h)
    px, py = px[ok], py[ok]
    ok = (classes[py.astype(int), px.astype(int)] == SCRUB) & canopy[py.astype(int), px.astype(int)] & ~forest[py.astype(int), px.astype(int)]
    out += [(x, y, 1.8 + 1.8 * rng.random(), 1.1 + 0.8 * rng.random(), SHRUB) for x, y in zip(px[ok], py[ok])]

    if not out:
        z = np.zeros(0)
        return Trees(z, z, z, z, z.astype(int), np.zeros((0, 3)), z)
    a = np.array(out, float)
    inside = (a[:, 0] >= 0) & (a[:, 0] < w) & (a[:, 1] >= 0) & (a[:, 1] < h)
    a = a[inside]
    ix, iy = a[:, 0].astype(int), a[:, 1].astype(int)
    return Trees(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4].astype(int), tree_color(blur[iy, ix]), rng.random(len(a)))


def _meters(text) -> float | None:
    try:
        return float(str(text).split()[0].rstrip("m"))
    except (ValueError, IndexError):
        return None


def _along(line: np.ndarray, step: float, first: float) -> list[tuple[float, float]]:
    """折れ線(n×2)の上に、first から step おきの点を並べる。"""
    seg = np.hypot(*np.diff(line, axis=0).T)
    total = float(seg.sum())
    if total <= first:
        return []
    at = np.arange(first, total, step)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return list(zip(np.interp(at, cum, line[:, 0]), np.interp(at, cum, line[:, 1])))


# ---- 木の形 ----

def _icosphere(subdivide: int) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + 5.0**0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(subdivide):
        verts, cache, faces = list(v), {}, []

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(faces)
    return v, f


def _blob(center: tuple[float, float, float], radii: tuple[float, float, float], subdivide: int, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ゆがめた球(葉のかたまり)。座標は (横 x, 高さ y, 横 z)。返すのは (頂点, 法線, 明るさ, 三角形)。"""
    v, f = _icosphere(subdivide)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    bump = 1.0 + 0.13 * np.sin(5.1 * x + 1.7 * s) * np.cos(4.3 * z + s) + 0.07 * np.sin(7.3 * y + 2.3 * s)
    pos = v * bump[:, None] * np.array(radii) + np.array(center)
    normal = v / np.array(radii)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return pos, normal, np.clip(0.3 + 0.7 * (y * 0.5 + 0.5), 0.3, 1.0), f


def _cone(y0: float, y1: float, r0: float, sides: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a = np.arange(sides) * 2.0 * np.pi / sides
    ring = np.column_stack([r0 * np.cos(a), np.full(sides, y0), r0 * np.sin(a)])
    pos = np.vstack([ring, [[0.0, y1, 0.0]]])
    slope = r0 / max(y1 - y0, 1e-6)
    normal = np.vstack([np.column_stack([np.cos(a), np.full(sides, slope), np.sin(a)]), [[0.0, 1.0, 0.0]]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    f = np.array([[i, sides, (i + 1) % sides] for i in range(sides)])
    return pos, normal, np.concatenate([np.full(sides, 0.55), [1.0]]), f


def _trunk(top: float, r0: float, r1: float, sides: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a = np.arange(sides) * 2.0 * np.pi / sides
    low = np.column_stack([r0 * np.cos(a), np.zeros(sides), r0 * np.sin(a)])
    high = np.column_stack([r1 * np.cos(a), np.full(sides, top), r1 * np.sin(a)])
    normal = np.column_stack([np.cos(a), np.zeros(sides), np.sin(a)])
    f = np.array([t for i in range(sides) for t in ([i, sides + i, (i + 1) % sides], [(i + 1) % sides, sides + i, sides + (i + 1) % sides])])
    return np.vstack([low, high]), np.vstack([normal, normal]), np.full(2 * sides, -1.0), f


def _merge(parts: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos, nrm, ao, idx, n = [], [], [], [], 0
    for p, q, a, f in parts:
        pos.append(p)
        nrm.append(q)
        ao.append(a)
        idx.append(f + n)
        n += len(p)
    return np.vstack(pos), np.vstack(nrm), np.concatenate(ao), np.vstack(idx)


def prototype(kind: int, light: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """木の原形。半径 1・高さ 1 の大きさで、(頂点, 法線, 明るさ, 三角形) を返す。明るさが負の頂点は幹。light はいちばん軽い形。"""
    if kind == CONIFER:
        if light:
            return _merge([_cone(0.12, 1.0, 1.0, 6)])
        return _merge([_trunk(0.35, 0.09, 0.06, 5), _cone(0.20, 0.72, 1.0, 8), _cone(0.50, 1.0, 0.66, 8)])
    if kind == NARROW:
        if light:
            return _merge([_blob((0, 0.58, 0), (0.8, 0.42, 0.8), 0, 0.3)])
        return _merge([_trunk(0.4, 0.09, 0.06, 5), _blob((0, 0.55, 0), (0.85, 0.30, 0.85), 1, 0.3), _blob((0, 0.82, 0), (0.55, 0.18, 0.55), 0, 1.1)])
    if kind == PINE:
        if light:
            return _merge([_trunk(0.8, 0.06, 0.04, 4), _blob((0, 0.8, 0), (1.0, 0.16, 1.0), 0, 0.7)])
        return _merge([_trunk(0.82, 0.07, 0.045, 5), _blob((0, 0.84, 0), (0.8, 0.13, 0.8), 1, 0.7), _blob((0.35, 0.72, 0.1), (0.6, 0.1, 0.55), 0, 1.9),
                       _blob((-0.3, 0.66, -0.2), (0.55, 0.1, 0.5), 0, 2.6)])
    if kind == SHRUB:
        return _merge([_blob((0, 0.5, 0), (1.0, 0.5, 1.0), 0 if light else 1, 0.5)])
    if light:
        return _merge([_blob((0, 0.62, 0), (1.0, 0.34, 1.0), 0, 0.2)])
    ring = [_blob((0.5 * math.cos(a), 0.56 + 0.05 * math.sin(3 * a), 0.5 * math.sin(a)), (0.5, 0.17, 0.5), 0, a) for a in (0.4, 2.5, 4.6)]
    return _merge([_trunk(0.6, 0.07, 0.045, 5), _blob((0, 0.66, 0), (0.9, 0.2, 0.82), 1, 0.2), _blob((0, 0.80, 0), (0.55, 0.14, 0.5), 0, 1.4), *ring])


def trees_mesh(east: np.ndarray, north: np.ndarray, base: np.ndarray, trees: Trees, light_from: int = 3000, max_trees: int = 24000,
               rng: np.random.Generator | None = None) -> dict[str, np.ndarray] | None:
    """木を 3D の形にまとめる。east・north・base は、木ごとの位置 [m] と根元の高さ [m]。

    本数が light_from を超えたら、いちばん軽い形にする。max_trees を超えたら間引き、樹冠を太らせて覆う面積を保つ。
    返すのは osm_buildings.glb に渡せる形(座標は 東・北・上)。木が無ければ None。
    """
    n = len(trees)
    if n == 0:
        return None
    pick = np.arange(n)
    grow = 1.0
    if n > max_trees:
        pick = np.sort((rng or np.random.default_rng(0)).choice(n, max_trees, replace=False))
        grow = math.sqrt(n / max_trees)
    light = len(pick) > light_from
    pos, nrm, col, idx, count = [], [], [], [], 0
    for kind in (BROAD, CONIFER, NARROW, PINE, SHRUB):
        sel = pick[trees.kind[pick] == kind]
        if len(sel) == 0:
            continue
        p, q, ao, f = prototype(kind, light)
        ang = trees.seed[sel] * 2.0 * np.pi
        c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
        r, hgt = (trees.radius[sel] * grow)[:, None], trees.height[sel][:, None]
        x, z = p[None, :, 0] * c - p[None, :, 2] * s, p[None, :, 0] * s + p[None, :, 2] * c
        world = np.stack([east[sel][:, None] + x * r, north[sel][:, None] + z * r, base[sel][:, None] + p[None, :, 1] * hgt], axis=-1)
        nx, nz = q[None, :, 0] * c - q[None, :, 2] * s, q[None, :, 0] * s + q[None, :, 2] * c
        normal = np.stack([nx, nz, np.broadcast_to(q[None, :, 1], nx.shape)], axis=-1)
        leaf = trees.color[sel][:, None, :] * (0.7 + 0.3 * np.maximum(ao, 0.0))[None, :, None] * (0.88 + 0.24 * trees.seed[sel])[:, None, None]
        color = np.where((ao < 0)[None, :, None], TRUNK_RGB[None, None, :], leaf)
        pos.append(world.reshape(-1, 3))
        nrm.append(normal.reshape(-1, 3))
        col.append(color.reshape(-1, 3))
        idx.append((count + np.arange(len(sel))[:, None, None] * len(p) + f[None, :, :]).reshape(-1))
        count += len(sel) * len(p)
    return {"position": np.concatenate(pos).astype(np.float32), "normal": np.concatenate(nrm).astype(np.float32),
            "color": np.clip(np.concatenate(col) * 255.0, 0, 255).astype(np.uint8), "index": np.concatenate(idx).astype(np.uint32)}
