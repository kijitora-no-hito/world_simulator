# テーマ006: 信号なしでどこまでサイクリングできるか(東京 23 区)

状態: **データ作成と候補のルートまで**(2026-12-31)。動画は前編(ルートの作成と提案)と後編(実際に走った検証)の 2 本の予定。

## 確かめたいこと(仮説)

東京 23 区の中で、信号を 1 つも通らずに、自転車でどこまで走れるか。

- OpenStreetMap(OSM)の道路と信号のデータから「信号なしで走れる道」を抜き出し、つながっている範囲を求める。
- その範囲の中で、いちばん遠くまで行けるルート、範囲どうしを少ない信号でつないだルートを作り、GPX にする。
- 机上のルートが本当に信号なしで走れるかは、実際に走って確かめる(後編)。**地図のデータで言えるのは「OSM の上では信号の点を通らない」ことまで**である。

## データ

- OpenStreetMap の関東の切り出し(Geofabrik、`kanto-latest.osm.pbf`、2026-12-29 時点)。© OpenStreetMap contributors、ライセンスは ODbL。
  `data/` に置く(git 管理外)。取得先は `config/default.yaml` の `source.url`。
- 23 区の境界は、同じデータの行政界(admin_level=7)。

## モデル(何を数え、何を捨てたか)

| 項目 | 決め方 |
|---|---|
| 走れる道 | 車道(trunk〜residential・service)と自転車道。歩道・歩行者道は「自転車可」と書かれたものだけ。自動車専用・自転車不可・私有地・敷地内の通路は除く |
| 一方通行 | 守る。「自転車を除く」と書かれた道(`oneway:bicycle=no` など)だけ逆向きに走る。**書かれていない「自転車を除く」は拾えない**ので、控えめな側に倒れる |
| 信号 | 車両用の信号(`highway=traffic_signals`)と、信号つきの横断歩道(`crossing=traffic_signals`)の点 |
| 信号の近く | 信号の点から 20 m 以内の点も「信号あり」とする(同じ高さの道だけ。立体交差は除く)。OSM では信号を停止線の位置に置く描き方があり、交わる道の側に信号の点が無いことがあるため。半径 0・10・20・30 m の感度を出す |
| 範囲 | 一方通行を守って、どの 2 点の間も行って戻れる点の集まり(強連結成分) |
| 2 通りの決め方 | 「信号だけ避ける」(信号のない交差点なら幹線も横切る)と、「信号も、幹線(国道・主要な都道)の平面横断も避ける」 |

数えるだけで、通行は妨げないもの: 踏切、車止め、信号のない交差点で幹線(trunk・primary・secondary)に触れる回数、曲がり角(45 度より大きい向きの変化)。

## 結果(第 1 版)

走れる道は 23 区で 17,207 km、信号の点は 26,840。

| 信号からの半径 | 決め方 | 信号なしの道 | いちばん広い範囲 | 2 番目 |
|---|---|---|---|---|
| 0 m | 信号だけ避ける | 15,951 km | 7,327 km | 1,356 km |
| 20 m | 信号だけ避ける | 14,784 km | 3,161 km | 1,178 km |
| 20 m | 幹線の横断も避ける | 14,103 km | 594 km | 526 km |
| 30 m | 信号だけ避ける | 14,314 km | 2,735 km | 799 km |

候補のルート(信号からの半径 20 m。`outputs/routes/` に GPX と地図):

| ルート | 長さ | 直線 | 信号 | 踏切 | 幹線に触れる | 曲がり角 |
|---|---|---|---|---|---|---|
| 荒川の両岸を 1 周(`strict_08_long`) | 37.3 km | 0 km | 0 | 0 | 0 | 7 |
| 荒川の河口 → 足立区の北の端(`loose_02_far`) | 29.3 km | 19.5 km | 0 | 0 | 4 | 39 |
| 新宿区 → 練馬区の西の端(`loose_01_far`) | 21.2 km | 14.8 km | 0 | 9 | 12 | 166 |
| 23 区を南から北へ、信号が最少(`cross_south_north`) | 54.4 km | 31.7 km | 5 | 16 | 33 | 433 |
| 23 区を西から東へ、信号が最少(`cross_west_east`) | 53.3 km | 32.8 km | 4 | 12 | 34 | 311 |

## 各区から荒川の自転車道へ(第 2 版)

荒川の自転車道だけなら信号なしで長く走れるが、すでに有名で、それだけでは地味である。そこで、23 区の各区役所から荒川の自転車道まで、
信号がいちばん少ないルートを求めた(`run.py --step arakawa`。出力は `outputs/arakawa/` の GPX と地図、`outputs/map_arakawa.png`、`outputs/arakawa.csv`)。

- 決め方は「信号も、幹線の平面横断も避ける」。幹線(国道・主要な都道)は、信号のある交差点でだけ横切る。幹線の上は走らない。
- 信号の数をまず最小にし、その中で走りやすい道(細い路地を割り増しした長さが短い道)を選ぶ。一方通行を守るので、行きと帰りは別のルートになる。
- 出発点は OSM の区役所(amenity=townhall)。練馬区は本庁舎が見つからず、近くの分館の位置を使った。
- 「往復」は、行き → 荒川の自転車道を走って帰りの出発点へ → 帰り、をつないだもの。

| 区 | 行きの信号 | 行き km | 帰りの信号 | 帰り km | 往復 km | 往復の信号 | GPX(往復) |
|---|---|---|---|---|---|---|---|
| 千代田区 | 10 | 15.1 | 13 | 17.0 | 35.2 | 23 | [01_千代田区_round.gpx](routes/arakawa/01_%E5%8D%83%E4%BB%A3%E7%94%B0%E5%8C%BA_round.gpx) |
| 中央区 | 13 | 16.9 | 10 | 12.8 | 34.9 | 23 | [02_中央区_round.gpx](routes/arakawa/02_%E4%B8%AD%E5%A4%AE%E5%8C%BA_round.gpx) |
| 港区 | 17 | 19.9 | 14 | 15.8 | 40.9 | 31 | [03_港区_round.gpx](routes/arakawa/03_%E6%B8%AF%E5%8C%BA_round.gpx) |
| 新宿区 | 7 | 19.8 | 8 | 19.4 | 39.1 | 15 | [04_新宿区_round.gpx](routes/arakawa/04_%E6%96%B0%E5%AE%BF%E5%8C%BA_round.gpx) |
| 文京区 | 8 | 13.0 | 6 | 14.4 | 27.4 | 14 | [05_文京区_round.gpx](routes/arakawa/05_%E6%96%87%E4%BA%AC%E5%8C%BA_round.gpx) |
| 台東区 | 7 | 8.9 | 7 | 9.8 | 18.6 | 14 | [06_台東区_round.gpx](routes/arakawa/06_%E5%8F%B0%E6%9D%B1%E5%8C%BA_round.gpx) |
| 墨田区 | 3 | 6.3 | 4 | 6.2 | 12.5 | 7 | [07_墨田区_round.gpx](routes/arakawa/07_%E5%A2%A8%E7%94%B0%E5%8C%BA_round.gpx) |
| 江東区 | 5 | 13.3 | 5 | 6.7 | 25.1 | 10 | [08_江東区_round.gpx](routes/arakawa/08_%E6%B1%9F%E6%9D%B1%E5%8C%BA_round.gpx) |
| 品川区 | 13 | 36.1 | 13 | 39.6 | 75.7 | 26 | [09_品川区_round.gpx](routes/arakawa/09_%E5%93%81%E5%B7%9D%E5%8C%BA_round.gpx) |
| 目黒区 | 11 | 27.5 | 11 | 31.7 | 59.2 | 22 | [10_目黒区_round.gpx](routes/arakawa/10_%E7%9B%AE%E9%BB%92%E5%8C%BA_round.gpx) |
| 大田区 | 14 | 38.6 | 14 | 42.6 | 81.2 | 28 | [11_大田区_round.gpx](routes/arakawa/11_%E5%A4%A7%E7%94%B0%E5%8C%BA_round.gpx) |
| 世田谷区 | 10 | 26.6 | 10 | 26.2 | 52.8 | 20 | [12_世田谷区_round.gpx](routes/arakawa/12_%E4%B8%96%E7%94%B0%E8%B0%B7%E5%8C%BA_round.gpx) |
| 渋谷区 | 10 | 24.1 | 12 | 23.9 | 48.0 | 22 | [13_渋谷区_round.gpx](routes/arakawa/13_%E6%B8%8B%E8%B0%B7%E5%8C%BA_round.gpx) |
| 中野区 | 6 | 15.8 | 6 | 15.2 | 31.0 | 12 | [14_中野区_round.gpx](routes/arakawa/14_%E4%B8%AD%E9%87%8E%E5%8C%BA_round.gpx) |
| 杉並区 | 6 | 18.6 | 6 | 18.3 | 36.9 | 12 | [15_杉並区_round.gpx](routes/arakawa/15_%E6%9D%89%E4%B8%A6%E5%8C%BA_round.gpx) |
| 豊島区 | 6 | 12.3 | 5 | 11.2 | 23.5 | 11 | [16_豊島区_round.gpx](routes/arakawa/16_%E8%B1%8A%E5%B3%B6%E5%8C%BA_round.gpx) |
| 北区 | 2 | 5.4 | 2 | 4.6 | 9.9 | 4 | [17_北区_round.gpx](routes/arakawa/17_%E5%8C%97%E5%8C%BA_round.gpx) |
| 荒川区 | 4 | 7.6 | 4 | 7.8 | 15.4 | 8 | [18_荒川区_round.gpx](routes/arakawa/18_%E8%8D%92%E5%B7%9D%E5%8C%BA_round.gpx) |
| 板橋区 | 3 | 8.0 | 3 | 7.0 | 15.1 | 6 | [19_板橋区_round.gpx](routes/arakawa/19_%E6%9D%BF%E6%A9%8B%E5%8C%BA_round.gpx) |
| 練馬区 | 5 | 14.8 | 5 | 14.3 | 29.1 | 10 | [20_練馬区_round.gpx](routes/arakawa/20_%E7%B7%B4%E9%A6%AC%E5%8C%BA_round.gpx) |
| 足立区 | 2 | 3.8 | 2 | 4.0 | 7.8 | 4 | [21_足立区_round.gpx](routes/arakawa/21_%E8%B6%B3%E7%AB%8B%E5%8C%BA_round.gpx) |
| 葛飾区 | 5 | 5.6 | 5 | 5.3 | 10.8 | 10 | [22_葛飾区_round.gpx](routes/arakawa/22_%E8%91%9B%E9%A3%BE%E5%8C%BA_round.gpx) |
| 江戸川区 | 7 | 9.0 | 6 | 8.4 | 17.4 | 13 | [23_江戸川区_round.gpx](routes/arakawa/23_%E6%B1%9F%E6%88%B8%E5%B7%9D%E5%8C%BA_round.gpx) |

GPX は、各区役所から荒川の自転車道へ行って戻るルート(`routes/arakawa/`)。信号・踏切・信号のない交差点で幹線に触れる所を、通過点として入れてある。
地図のデータから作ったルートで、道路交通法に沿っているかは確かめていない。走るときは、現地の標識と交通ルールを優先すること。

周回ルート(`run.py --step loops`、`outputs/loops/`)は、信号なしで行き来できる範囲ごとに 1 本ずつ作る試作。
堤防の上の道と川べりの道をつなぐ連絡路が OSM では歩道として描かれているので、周回では、範囲のすぐそばの歩道を「自転車を降りて押して歩く区間」として使えるようにした(使った距離を出す)。

## 走るコースと、ブラウザで見る地図

- 実際に走るコースは杉並区役所から(`run.py --step course`、`outputs/course/`)。行き → 荒川の自転車道を下流へ走って折り返す → 帰り。
  荒川を片道 0・10・20 km 走る 3 通り(全長 36.9・56.9・76.9 km、どれも信号 12 か所、踏切 10 か所)。通過点(信号・踏切など)の表も出す。
- **実際に走るのは「荒川に着いたら戻る」36.9 km**(`routes/suginami_arakawa_round.gpx`)。荒川の自転車道は信号なしで走れるので、着いてからは好きなだけ距離を延ばせる(信号の数は変わらない)。
- ブラウザで見る地図は `make_webmap.py` → `outputs/webmap/index.html`。国土地理院の地図の上に、信号なしで行き来できる範囲の色分け、
  荒川まで信号いくつの色分け、各区役所 ↔ 荒川のルート、走るコースを重ねて切り替える。地図のライブラリ(Leaflet)と地図タイルをネットから読む。

## 動画(前編: ルートの作成と提案)

- `make_video.py`(約 5 分半、11 場面。台本は `script.md`)。後編は、実際に走った検証。
- 地図は、計算の出力から先に画像に焼いておく(`make_video.py --assets` → `outputs/video/`、`src/nosignalviz/assets.py`)。動画ではその上にルート・印・数値を重ねる。
  画面の数値・地図・ルートは、すべて `run.py` の出力から作る。
- 「計算の方法」の図は、実際の道路網の一部(約 460 m × 300 m)。場所は図が分かりやすい所を選んだだけで、`config/video.yaml` の `method_example`。
- 信号で止まる自転車の絵と、荒川を走る自転車の絵は、説明のための模式図(自作の図形)。
- 動画の中で、「このルートは地図のデータから作ったもので、道路交通法に沿っているかは不明。実際に走るときは注意」と伝えている(場面「注意」)。
- 縦型ショートは `make_short.py`(約 51 秒、4 場面。台本は `script_short.md`)、サムネイルは `make_thumbnail.py`(横 1280×720 と縦 1080×1920)。
- 論文風のまとめは `paper/paper.html` → `papers/006_no-signal-cycling.pdf`(4 ページ。図は `make_paper_figures.py`、レビュー用は `paper/review.md`)。
- 投稿の文面は `youtube.md`、投稿は `upload_youtube.py`(非公開で登録する。`--edition short` でショート。登録した ID は `youtube_ids.json`)。

## 限界

- OSM の信号は描き漏れがありうる。描かれていない信号は通ってしまう。
- 一時停止の標識は OSM にほとんど描かれていないので、数えていない。信号がなくても止まる場所は多い。
- 中央分離帯・右折禁止・指定方向外進行禁止などの規制は、ほぼ拾えていない。「信号のない交差点で幹線を横切る」は、現地では渡れない・渡ってはいけないことがある。
- 道の種別 `service` は、公道の細い路地と私道が混ざっている。私道に入るルートになっていないかは、走る前に地図で確かめる。
- 道の幅・路面・交通量・坂は見ていない。最短の道を選ぶので、住宅地の細い道を何度も曲がるルートになる。
- 「いちばん遠い 2 点」は近似(凸包の頂点の総当たりと、遠い点を探す掃き出しの繰り返し)。

## 使い方

```
# OSM のデータ(534 MB)を data/ に置く(config/default.yaml の source.url)
..\..\.venv\Scripts\python run.py                 # 切り出し(約 4 分)→ 道路網 → ルート・GPX・地図
..\..\.venv\Scripts\python run.py --step routes   # ルートだけ作り直す(routes / loops / arakawa)
..\..\.venv\Scripts\python -m pytest tests

# 動画(VOICEVOX を起動しておく。BGM の場所は config/video.local.yaml)
..\..\.venv\Scripts\python make_video.py --assets       # 地図の画像を焼く(約 2 分)
..\..\.venv\Scripts\python make_video.py --prepare      # 台本と解説役の連番
..\..\.venv\Scripts\python make_video.py --scenes 0 1 2 # 場面ごとに書き出す(並列可)
..\..\.venv\Scripts\python make_video.py --assemble     # つないで音声を付ける
..\..\.venv\Scripts\python make_short.py            # 縦型ショート
..\..\.venv\Scripts\python make_thumbnail.py        # サムネイル
```

追加で要るパッケージ: `osmium`(pyosmium)、`shapely`。

## 出典・クレジット

- 道路データ: © OpenStreetMap contributors(ODbL)。切り出しは Geofabrik。
- ブラウザの地図: Leaflet 1.9.4(BSD-2-Clause)、背景は国土地理院の地図タイル(地理院タイル: 淡色地図・標準地図・写真)。
- 動画: 音楽：魔王魂、VOICEVOX:ずんだもん、キャラクター：ずんだもん(3D モデルは非営利目的の利用。曲と素材はこのリポジトリに含めない)。
