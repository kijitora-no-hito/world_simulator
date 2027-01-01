# geo3d: データ・道具の出どころと利用条件(調査メモ)

調査日 2027-01-01。ウェブの一次情報を読んだ結果。【未確認】は一次情報で裏づけが取れていない点、【解釈】は条文の読み方で、権利者に確かめていない点。

## 国土地理院の地形

### 標高タイル

`https://cyberjapandata.gsi.go.jp/xyz/{層}/{z}/{x}/{y}.png`(256×256 画素)

| 層 | ズーム | もとのデータ | 範囲 |
|---|---|---|---|
| `dem_png`(DEM10B) | 1〜14 | 地形図の等高線、約 10 m | 日本全域 |
| `dem5a_png`(DEM5A) | 1〜15 | 航空レーザ、約 5 m | 一部 |
| `dem5b_png`(DEM5B) | 1〜15 | 写真測量、約 5 m | 都市のまわりなど |
| `dem5c_png`(DEM5C) | 1〜15 | 写真測量、約 5 m | 一部の島など |
| `dem1a_png`(DEM1A) | 1〜17 | 航空レーザ、約 1 m | 一部 |
| `demgm_png` | 0〜8 | 地球地図 | 全球 |

- 一覧: https://maps.gsi.go.jp/development/ichiran.html 、説明: https://maps.gsi.go.jp/development/hyokochi.html
- 符号化: x = 65536 R + 256 G + B。x < 2^23 なら標高 0.01 x [m]、x = 2^23(R,G,B = 128,0,0)は値なし、x > 2^23 なら 0.01 (x − 2^24)。https://maps.gsi.go.jp/development/demtile.html
- 5 m 系は全国を覆わない。細かい順に重ねて、無い所を 10 m で埋める。
- 文字形式(`dem/…txt`)は更新が止まっている。PNG を使う。

### 利用条件

- 国土地理院コンテンツ利用規約(公共データ利用規約 PDL1.0)。https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html
- 標高タイルは、一覧で「基本測量成果以外で、出典の記載のみで利用可能なもの」に入っている。申請は不要。
- 動画: 「TV 番組や動画配信で利用する場合は、申請不要」。https://www.gsi.go.jp/common/000223838.pdf
- 出典の書き方: 「出典：国土地理院ウェブサイト(URL)」または「地理院タイル」。加工したらその旨。国土地理院が作ったように見せない。
- まとめて・自動で取得することを禁じる規定、回数の上限は見つからなかった【未確認】。明示の許可も無い。間隔を空けて取り、保存して使う。
- 収益化: 申請が要る使い方に限り、広告で利益を得ると「営利目的」の扱いになる。https://www.gsi.go.jp/LAW/2930-qa.html

### 基盤地図情報の数値標高モデル(まとめて入手する方法)

- https://service.gsi.go.jp/kiban/ 。利用者登録が要る。形式は GML。
- こちらは基本測量成果。これから作った座標つきのデータ(タイルも含む)を不特定多数に出すには、測量法 29 条・30 条の申請の対象になる。申請は無料、7〜14 日ほど。
- 標高タイルを変換して作ったタイルを公開する場合にどちらの扱いになるかは、国土地理院に確かめていない【解釈】。

### 空中写真タイル(地面の絵の候補)

- `https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg`。出典の記載のみ。
- 場所により追加の表示が要る(例「GRUS画像(© Axelspace)」)。使う範囲の備考欄を見る。

## PLATEAU(国土交通省の 3D 都市モデル)

- 条件: PDL1.0・CC BY 4.0・ODC BY・ODbL のどれでも使える。手続き不要、商用可。https://www.mlit.go.jp/plateau/site-policy/
- 出典の例: 「出典：国土交通省 PLATEAUウェブサイト(URL)」。加工したらその旨。
- 範囲: 建物の 3D Tiles があるのは 313 市区町村・45 都道府県(2027-01-01 にデータカタログを数えた値)。全国ではない。
- 形式: CityGML(標準)、3D Tiles、MVT。建物は LOD1(箱型)と LOD2(屋根の形つき)が大半。
- 大きさ: CityGML の全部で約 1,491 GB。建物の 3D Tiles は LOD1 約 17 GB、LOD2 約 34 GB(年度違いの重複を含む合計)。
- 都市ごとの例外の有無は確かめられていない【未確認】。

### 公式の配信

- 説明: https://docs.plateauview.mlit.go.jp/
- 建物: `https://api.plateauview.mlit.go.jp/datacatalog/3dtiles/{指定}/tileset.json`(例 `13101-bldg-lod1-latest`)
- 地形(quantized-mesh、全国): `https://tile.plateauview.mlit.go.jp/terrain`。表示「PLATEAU | 国土地理院」と承認番号「R3JHs 778」が要る。
- 無償だが試験的な運用で、保証が無く、予告なく変わる。本番の描画には使わず、手元に保存する。

### 変換の道具

| 道具 | ライセンス | 用途 |
|---|---|---|
| PLATEAU GIS Converter(`nusamai`) | MIT | CityGML → 3D Tiles・glTF・OBJ・MVT など。https://github.com/Project-PLATEAU/PLATEAU-GIS-Converter |
| citygml-tools | Apache-2.0 | https://github.com/citygml4j/citygml-tools |
| plateaukit | MIT | Python から扱う。https://github.com/ozekik/plateaukit |

## OpenStreetMap の建物

- 動画・画像: 「© OpenStreetMap contributors」と https://www.openstreetmap.org/copyright 。動画では、画面の隅・クレジット・概要欄のどれかでよい(URL を入れる)。https://osmfoundation.org/wiki/Licence/Attribution_Guidelines
- データを配る場合: ODbL で配る。作った 3D のタイルがこれに当たるかは明文が無いので、当たるものとして扱う【解釈】。
- 高さのタグ: `height`、`building:levels`、`min_height`。日本では、高さ・階数のタグがある建物はそれぞれ 5% 弱(二次情報)。無い建物は階数 × 約 3 m か既定値で決める。
- OpenStreetMap には PLATEAU から取り込んだ建物が入っている所がある。2 つを重ねると同じ建物が二重になる。https://wiki.openstreetmap.org/wiki/MLIT_PLATEAU/imports_outline

### 混ぜてよいか

- 地形と建物は別の種類の層なので、建物側の条件は地形に及ばない。
- PLATEAU の建物と OpenStreetMap の建物は同じ種類の層。「PLATEAU の無い所を OpenStreetMap で埋める」ように組み合わせたデータを配ると、ODbL の条件がかかる可能性が高い【解釈】。https://osmfoundation.org/wiki/Licence/Community_Guidelines/Horizontal_Map_Layers_-_Guideline
- このリポジトリでは、合成したデータを配らない(手順だけを配る)ことで、この問題を避ける。

## 表示の仕組みの候補

| 候補 | ライセンス | 地形 | 3D Tiles の建物 | 向き・不向き |
|---|---|---|---|---|
| CesiumJS | Apache-2.0(有料の Cesium ion は不要) | quantized-mesh。高さを関数で渡す方法もある | 読める | PLATEAU の建物がそのまま載る。自由に飛び回れる |
| MapLibre GL JS | BSD-3-Clause | 標高の画像タイル(変換が要る) | 読めない(three.js を足す) | 軽い。建物は輪郭の押し出しが本筋 |
| deck.gl | MIT | 標高の画像タイル(前処理が要る) | 読める | |
| Blender | GPL(本体) | 自前で面を作る | glTF・OBJ に直して読む | 絵がきれいで、毎回同じ絵が出る。1 カットずつ作る用途 |

- ブラウザで動画用の連番を毎回同じに出せるかは、まだ試していない【未確認】。小さい範囲で試す。
- Blender のアドオン(BlenderGIS、Blosm)は GPL。コードを取り込むとこのリポジトリも GPL になるので、取り込まない。

## 参考になる既存のもの

- PLATEAU の配信(上記)。地形と建物がすでに配られている。
- Mapterhorn: 国土地理院の標高モデルを組み込んだ地形タイル(測量法の承認番号つき)。コードは BSD-3-Clause。タイルの利用条件は【未確認】。https://mapterhorn.com/data-access
- PLATEAU VIEW 5.0 / Re:Earth: Apache-2.0。クラウド前提で、1 台の PC には重い。
- 国土地理院 + PLATEAU + OpenStreetMap を全国で 1 つにまとめた公開のものは、見つからなかった。
