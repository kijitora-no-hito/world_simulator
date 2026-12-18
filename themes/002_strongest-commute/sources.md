# 002 出典と確からしさ

`config/default.yaml` と `config/modes.yaml` の値の根拠。調査日は 2026-12-13(汗と疲労は 2026-12-14)。

印の意味: **[一次]** 官公庁・事業者・論文の本文で確認した。**[二次]** 記事や検索結果の要約で確認した(原典は未読)。**[仮定]** 根拠になる資料が見つからず、置いた値。設定ファイルの各行にも同じ印を付けている。

## 見つからなかったもの(結果への影響が大きい順)

1. **日本の、手段別・距離あたりの死亡率と負傷率。** 英国運輸省の値(2005〜2014 年平均)で代用した。負傷率は死亡率の定数倍という仮定。
2. **道路の所要時間の日ごとのばらつき。** 仮定(対数正規、標準偏差 0.08〜0.15)。遅刻しない出発時刻(95% 値)に効く。
3. **日本でのヒッチハイクの待ち時間。** 体験談の「平均約 1 時間」に合わせて確率を置いた。
4. **人間大砲の死亡率。** 「演者約 50 人のうち 30 人以上が死亡」は一次の出典をたどれない伝聞。1 発あたりに直すときの「1 人 1,000 発」は仮定。
5. **馬の時間あたり死亡率、電動でないキックボードの事故率、犬ぞり・スキー・ジップラインの事故率。** 仮定。電動キックボードは 2026-12 に調べ直した(下の表)。日本の距離あたりの値は見つからなかった。
6. **JR の距離帯別の定期代、私鉄・バスの定期代、地方のバス運賃。** 運賃に対する比を 1 例から流用した。
7. **車の車検・任意保険・減価償却、125cc の維持費、自転車の価格、駐車場相場(郊外・地方)。** 仮定または民間記事。
8. **朝の風が弱い日の割合、山の斜面の風。** 平地の観測所の平均風速から分布を仮定した。
9. **日本での降下 1 回の料金、馬の購入価格と獣医費、山間部の家賃。**
10. **疲労を金額に直す日本の調査、運動中の皮膚温の代表値、「汗だく」の基準。** 疲労は英国・スウェーデンの時間評価の研究に合うよう係数を置いた。汗だくのしきい値(ぬれ率 0.5 を超える汗が片道 100 g)と着替え 10 分・洗濯 50 円は仮定。

## 道路・鉄道・バス

| 項目 | 値 | 出典 | 印 |
|---|---|---|---|
| 混雑時旅行速度(一般道路計) | 東京都特別区 13.9、全国 平地部 34.9、山地部 36.6、長野県 山地部 35.1 km/h | 令和3年度 全国道路・街路交通情勢調査 表5 https://www.mlit.go.jp/road/census/r3/data/pdf/syuukei05.pdf | 一次(行の読み取りは要照合) |
| 電車の遅延 | 東京圏 46 路線平均、平日 20 日中 10.0 日で遅延証明書(10 分以下 6.3、10〜30 分 3.0、30 分超 0.5) | 国交省 遅延の「見える化」令和6年度 https://www.mlit.go.jp/report/press/content/001995846.pdf | 一次 |
| 混雑率 | 東京圏 143%(令和7年度) | https://www.mlit.go.jp/report/press/tetsudo04_hh_000139.html | 一次 |
| 電車の表定速度 | 都心 20 km 圏の朝 32.1〜48.7 km/h | https://trafficnews.jp/post/96479/2 | 二次 |
| バスの速度 | 都営バス平均 10.5 km/h(令和6年度)、幹線系統 12〜13 km/h | 東京都交通局 事業概要(抜粋で確認)、https://busmagazine.bestcarweb.jp/feature/column/194944 | 二次 |
| JR 運賃 | IC 7〜10 km 220 円、16〜20 km 341 円(2026-03-14 改定) | https://www.jreast.co.jp/2026unchin-kaitei/assets/pdf/pamphlet.pdf | 二次 |
| 定期代の比 | 横浜〜東京 6 か月 79,650 円、IC 528 円 | https://www.watch.impress.co.jp/docs/topic/2091214.html | 二次 |
| タクシー(東京) | 初乗り 1.0 km 500 円、232 m ごと 100 円、低速時 85 秒ごと 100 円 | https://taxi-tokyo.or.jp/call/pricelist.html | 一次 |
| タクシー(長野) | 初乗り 1.06 km 700 円、200 m ごと 100 円 | https://wwwtb.mlit.go.jp/hokushin/content/000379664.pdf | 一次 |
| 歩行速度 | 日常 1.30 m/s(日本人 8,429 人) | https://pmc.ncbi.nlm.nih.gov/articles/PMC7496516 | 二次 |
| 自転車の速度 | 都市部の車道 約 14.5 km/h | 土木学会 2011 http://library.jsce.or.jp/jsce/open/00039/201105_no43/pdf/375.pdf | 二次 |

## 費用

| 項目 | 値 | 出典 | 印 |
|---|---|---|---|
| ガソリン | 171.8 円/L(2026-12-07) | 資源エネルギー庁 石油製品価格調査 https://www.enecho.meti.go.jp/statistics/petroleum_and_lpgas/pl007/docx/261209.docx | 一次 |
| 燃費 | 新車 WLTC 平均 19.89 km/L | 国交省 自動車燃費一覧 https://www.mlit.go.jp/jidosha/jidosha_tk10_000050.html | 一次 |
| 自動車税 | 1.0〜1.5 L 30,500 円 | https://www.pref.tochigi.lg.jp/b58/documents/20260331155150.pdf | 一次 |
| 月極駐車場 | 23 区 3〜4 万円 | https://financial-field.com/living/entry-241692 | 二次 |
| 125cc の車体 | PCX 379,500 円 | https://young-machine.com/2025/01/16/611975/ | 二次 |
| 電動アシスト車 | 出荷単価 約 10.8 万円(2025) | 自転車産業振興協会 統計 | 二次 |
| 電動キックボード | 7〜20 万円 | https://pricey.jp/web/articles/2494 | 二次 |
| 馬の預託料 | 月 7〜19 万円、装蹄 13,000〜25,000 円/回 | https://www.palomino.co.jp/45deposit/ ほか乗馬クラブの料金表 | 二次 |
| 犬の飼育費 | 1 頭 年 413,416 円(2025) | アニコム調査 https://webtan.impress.co.jp/n/2026/03/18/52335 | 二次 |
| パラグライダー機材 | 一式 30〜60 万円、JHF 登録 7,000 円/年 | https://greenfield.style/article/2154/ 、https://nishitokyo-para.jp/course/license/ | 二次 |
| ヘリコプター R44 | 198,000 円/時(税込 217,800)、回送 180,000 円/時 | https://www.j-flight.jp/airfare/ | 一次 |
| スカイダイビング | AFF 講習 914,695 円 | https://www.skydivefujioka.jp/inquire_jp/jump_training_explanatory.html | 一次 |
| パックラフト | 949 ドル、約 2.5 kg | https://kokopelli.com/products/rogue-lite | 二次 |
| ジップライン | ワイヤー 1〜2 ドル/ft、簡易な 1 本 1〜1.5 万ドル | https://www.challengedesign.com/news/how-much-does-it-cost-to-install-a-commercial-zipline/ | 二次(低) |
| 在宅勤務の光熱費 | 100〜200 円/日 | https://keisan-tool.com/telework ほか | 二次 |
| 家賃 | 23 区ワンルーム平均 9.3 万円 | https://livingkyo.com/6743/ | 二次 |

## 事故・健康・金額換算

| 項目 | 値 | 出典 | 印 |
|---|---|---|---|
| 手段別の死亡率(代用) | 10 億人 km あたり 二輪 86、歩行 28、自転車 26、乗用車 2、バス・鉄道はほぼ 0 | 英国運輸省 Transport Statistics Great Britain 2014(2005〜2014 年平均) https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/389592/tsgb-2014.pdf | 二次 |
| 電動キックボードの死亡率 | シェア車両で 10 億回の利用あたり 78〜100 人。自転車は 21〜257 人 | NACTO・ITF の推計。UC Berkeley SafeTREC "Cross-Country Comparison of Micromobility Safety"(2023)https://safetrec.berkeley.edu/sites/default/files/cscrsfinalreport_meiqingli_050123.pdf に引用 | 二次(検索の要約で確認) |
| 電動キックボードと自転車の比較 | 1 回の利用あたりの死亡の危険は自転車と変わらない。ほかの研究では自転車の 4 倍まで | OECD/ITF "Safer Micromobility"(2024)https://www.itf-oecd.org/sites/default/files/docs/safer-micromobility.pdf | 二次(検索の要約で確認。本文は取得できなかった) |
| シェアの電動キックボードの負傷と利用量 | 治療を要した負傷 100 万回の利用あたり 7.1 件(電動自転車は 11.1 件)。2024 年に 3.12 億回・5.62 億 km(1 回 1.8 km。距離あたりにすると 100 万 km あたり 3.9 件) | Micro-Mobility for Europe "Incident Data 2024" https://micromobilityforeurope.eu/incident-data-2024-2/ (事業者 5 社の集計。EU27 ほか) | 一次(事業者の自己申告) |
| 電動キックボードの負傷(救急外来) | 100 万 km あたり 89 件。自転車は約 8 件(オスロ、2019 年夏。軽傷を含む。貸し出しが始まった年の値) | ノルウェー交通経済研究所 TØI 報告 1748/2020 | 二次(検索の要約で確認。報告そのものは読んでいない) |
| 電動キックボードの負傷の重さ | 負傷のうち死亡は 1% 未満。死亡事故の 8 割以上は自動車との衝突 | 欧州委員会 European Road Safety Observatory "Thematic Report: Personal Mobility Devices"(2024 年 12 月) | 一次 |
| 日本の件数 | 特定小型原動機付自転車の人身事故 2024 年 338 件、死者 1 人、負傷 350 人。走行距離は公表されておらず、率は出せない | 警察庁の集計の報道(日経ビジネス https://business.nikkei.com/atcl/gen/19/00109/020300309/ ほか) | 二次 |
| 傷害 1 人の損失 | 人的損失 56.5 万円 | 内閣府 令和4年度 交通事故の被害・損失の経済的分析 https://www8.cao.go.jp/koutu/chou-ken/r04/pdf/file3.pdf | 一次 |
| 反則告知 | 2025 年 3,868,607 件、免許保有 81,742,303 人 | 令和8年 交通安全白書 https://www8.cao.go.jp/koutu/taisaku/r08kou_haku/zenbun/genkyo/h1/h1b1s2_5.html | 一次 |
| 反則金 | 普通車 信号無視 9,000 円など | 警視庁 https://www.keishicho.metro.tokyo.lg.jp/menkyo/torishimari/tetsuzuki/hansoku.html | 一次 |
| 乗馬の負傷 | 約 1 件/1,000 騎乗時間 | https://pmc.ncbi.nlm.nih.gov/articles/PMC4125461 | 二次 |
| パラグライダー | 死亡 1.4/10 万フライト、重傷 20/10 万 | ポーツマス大 2019 https://researchportal.port.ac.uk/en/publications/quantifying-risk-in-air-sports-flying-activity-and-incident-rates/ | 二次 |
| ヘリコプター | 死亡事故 0.63 件/10 万飛行時間(米国 2020〜24) | https://verticalavi.org/vai-daily/us-helicopter-industry-enjoys-record-safe-year-in-2024/ | 二次 |
| スカイダイビング | 死亡 0.23〜0.46/10 万回(2023〜25) | USPA https://uspa.org/Find/FAQs/Safety | 二次 |
| 急流下り | 個人 2.25 人/10 万利用日(1994〜98、米国) | American Whitewater https://www.americanwhitewater.org/content/Wiki/stewardship:risk | 二次 |
| ランニングの負傷 | 7.7 件/1,000 時間 | Videbaek 2015 https://pmc.ncbi.nlm.nih.gov/articles/PMC4473093/ | 二次 |
| 人間大砲の死者 | 「約 50 人中 30 人以上」 | https://chicagoreader.com/news-politics/the-straight-dope-802/ | 伝聞 |
| 運動の効果 | 徒歩 相対リスク 0.89/週 168 分(上限 30%)、自転車 0.90/週 100 分(上限 45%) | WHO HEAT v4.2 https://heat4.heatwalkingcycling.org/ | 二次 |
| ランニング | 全死因 27〜30% 減 | https://pubmed.ncbi.nlm.nih.gov/25082581/ 、https://bjsm.bmj.com/content/54/15/898.info | 二次 |
| 40〜44 歳の死亡率 | 93.7/10 万(2023) | 厚労省 人口動態統計 https://www.mhlw.go.jp/toukei/saikin/hw/jinkou/geppo/nengai24/dl/h5.pdf | 一次(要目視確認) |
| 時間の価値 | 乗用車 43.74 円/分・台 | 国交省 費用便益分析マニュアル 令和7年8月 https://www.mlit.go.jp/road/ir/ir-hyouka/ben-eki_2.pdf | 一次 |
| 命の価値 | 死亡の人的損失 6.01 億円(旧 2.26 億円、別前提 10.77 億円) | 公共事業評価の技術指針 令和6年9月 https://www.nilim.go.jp/lab/peg/img/file2300.pdf 、内閣府 https://www8.cao.go.jp/koutu/chou-ken/r04/pdf/youshi.pdf | 一次 |
| CO2 | 自家用乗用車 125、バス 57、鉄道 17 g/人km(2024 年度) | https://www.mlit.go.jp/sogoseisaku/environment/sosei_environment_tk_000007.html | 一次 |

## 物理

| 項目 | 値 | 出典 | 印 |
|---|---|---|---|
| 人間大砲の記録 | 59.43 m(2018)、砲身 約 10.4 m、射出 約 9 G | ギネス https://www.guinnessworldrecords.com/world-records/68721-human-cannonball-farthest-distance 、https://entertainment.howstuffworks.com/arts/circus-arts/human-cannonball.htm | 二次 |
| 加速度の耐性 | 0.1 秒の衝撃で 頭方向 20〜25 G、胸背方向 45 G | NATO RTO-EN-HFM-113 https://publications.sto.nato.int/publications/STO%20Educational%20Notes/RTO-EN-HFM-113/EN-HFM-113-06.pdf | 一次 |
| 頭から飛ぶ人体の抗力 | Cd 0.7 × 0.18 m² | https://en.wikipedia.org/wiki/Speed_skydiving | 二次 |
| パラグライダー | 滑空比 9〜9.3、トリム 37〜38 km/h、初級者の風の上限 5.4 m/s | https://flybubble.com/blog/speed-to-fly-basics 、https://www.paraglidingsanfrancisco.com/operating-limitations-for-ushpa-p2-novice-paragliding-pilots | 二次 |
| 降下 | 終端速度 約 55 m/s、開傘後 4.3〜4.9 m/s | FAI https://fai.org/node/24646 、https://www.fxcguardian.com/product/mc-4-parachute-system/ | 二次 |
| 川の粗度係数 | 山地流路 0.030〜0.050 | https://www.jstage.jst.go.jp/article/sabo/65/1/65_62/_pdf | 二次 |
| ジップライン | 軸受の摩擦係数 0.01。世界最長 2.83 km | https://www.nepalcableways.com.np/zipline-engineering/ 、https://www.nationalgeographic.com/travel/article/things-to-do-worlds-longest-zipline | 二次 |
| 雪とスキーの摩擦 | 0.005〜0.035 | https://www.frontiersin.org/articles/10.3389/fspor.2022.844883 | 二次 |
| 馬の速度 | 常歩 約 7、速歩 約 13 km/h | https://en.wikipedia.org/wiki/Horse_gait | 二次 |
| 犬ぞりの速度 | 8〜19 km/h、長距離の平均 約 13 km/h | https://www.nps.gov/dena/learn/education/upload/Sled-Dogs-of-Denali.pdf | 二次 |
| 気象 | 東京・長野・高山の平年値(1991〜2020) | 気象庁 https://www.data.jma.go.jp/stats/etrn/ | 一次 |

## 汗と疲労

| 項目 | 値 | 出典 | 印 |
|---|---|---|---|
| 徒歩の時間の重み(車内の時間 = 1) | 平均 1.68(都市の通勤 1.64)。推奨 2 | Wardman (2004) Public transport values of time, Transport Policy 11(4) https://eprints.whiterose.ac.uk/3393/ | 一次 |
| 同上(世界 52 か国の再集計) | 1.5〜1.75(2 倍は過大) | Wardman ほか (2026) Transp. Res. A 207:104925 https://eprints.whiterose.ac.uk/id/eprint/239301/ | 一次 |
| 同上(英国の公的な指針) | 徒歩・自転車でのアクセスと待ち時間は 2 倍 | DfT TAG Unit A1.3(2026 年 5 月版)4.4.1 | 一次 |
| 同上(日本) | 駅構内の水平歩行は乗車の約 1.25 倍、上り階段 1.65 倍。乗換時間は約 2 倍 | 国土交通省 鉄道プロジェクトの評価手法マニュアル https://www.mlit.go.jp/common/000224631.pdf | 一次 |
| 自転車の時間の重み | 施設の無い道路で他手段の「ほぼ 3 倍」 | Wardman, Tight, Page (2007) Transp. Res. A 41(4) https://eprints.whiterose.ac.uk/2448/ | 一次 |
| 同上 | 車道 15.9、自転車道 10.5、代替手段 8.7 ユーロ/時(1.8 倍と 1.2 倍) | Börjesson & Eliasson (2012)。確認したのはワーキングペーパー版 CTS 2011:22 | 一次 |
| 電車の混雑の不快 | 混雑率 100〜150% で 乗車時間 × (0.0828R − 0.0558)。モデルには入れていない | 鉄道プロジェクトの評価手法マニュアル 表 1.11 | 一次 |
| 運動の強さ(MET) | 歩行 3.5、ランニング 9.3、運転 2.0、乗車 1.3、オートバイ 2.8、乗馬 3.8〜5.8、犬ぞり 7.5、クロスカントリースキー 6.8〜8.5、カヌー 2.8、18 kg を背負う歩行 4.8、固定自転車 90〜100 W で 6.0 | Compendium of Physical Activities 2024 https://pacompendium.com/ | 一次 |
| キックボードの強さ | 時速 8.4 km で 5.0 MET | Kijima ほか (2007) J Physiol Anthropol 26(4)(抄録) | 二次 |
| 自転車こぎの総効率 | 20.4〜21.9% | Hopker ほか (2009) Int J Sports Med 30(12) https://kar.kent.ac.uk/36044/ | 一次 |
| 対流熱伝達率 | 8.3 v^0.6 W/m²K(0.2 < v < 4 m/s)。自転車の速さは範囲の外 | ASHRAE Handbook Fundamentals 2017 第 9 章 Table 6 | 一次(オンライン版を要約で読んだ。数式の画像は未確認) |
| Lewis の関係、服の透湿効率 | 16.5 K/kPa、室内着の平均 0.34 | 同上 | 同上 |
| 皮膚のぬれ率 | 0.25 を超えて快適なことはまれ。持続的な活動の実用上限 0.5 | 同上 | 同上 |
| 気温・湿度 | 東京・長野・高山の月別平年値(平均気温、日最低気温、相対湿度) | 気象庁 https://www.data.jma.go.jp/stats/etrn/view/nml_sfc_ym.php | 一次 |

疲労の係数の決め方: 「運転(2.0 MET)より 1 MET きつい運動 1 時間 = 時間の 0.4 倍ぶんの上乗せ」とすると、徒歩(3.5 MET)の時間が 1.6 倍、自転車(100 W、6.1 MET)が 2.6 倍になる。上の研究の値(徒歩 1.5〜2.0、自転車 1.8〜3)の範囲に入るように選んだ。強さに比例させるのはこのモデルの仮定で、研究がそう示しているわけではない。0.2 と 0.6 でも計算して順位を比べている。

確認できなかったもの: 「ぬれ率の快適限界 w < 0.0012M + 0.15」(講義ノートに載っているだけで、原典と ASHRAE への掲載は未確認。使っていない)、電動キックボードの MET(1.6〜2.1 という値を見たが出典を特定できず。運転より軽いとして疲労 0 にした)、朝夕の気温の決め方(朝は日平均と日最低の中間、夕方は日平均とした。仮定)。

## 法的な扱い

条文は e-Gov 法令検索(https://laws.e-gov.go.jp/)の現行条文で 2026-12-13 に確認した。法律の助言ではない。

| 手段 | 扱い | 根拠 | 確からしさ |
|---|---|---|---|
| 馬 | 軽車両。車道の左側端を通る。酒酔い運転は 5 年以下の拘禁刑又は 100 万円以下の罰金 | 道路交通法 2 条 1 項 11 号イ、17 条、18 条、65 条、117 条の 2 | 高 |
| 馬を飼う | 知事の指定区域では許可が要る(東京都の多摩地域の指定区域では 1 頭から) | 化製場等に関する法律 9 条 | 自治体で違う |
| 犬ぞり | そりは軽車両。犬の係留を定める条例との関係は公的な見解が見つからない | 道路交通法 2 条 1 項 11 号イ | 不明 |
| キックボード | 交通のひんぱんな道路では禁止行為に当たる場合がある。5 万円以下の罰金 | 道路交通法 76 条 4 項 3 号、120 条 1 項 10 号。福岡県警の資料 | 当てはめは場面による |
| 電動キックボード | 特定小型原動機付自転車。16 歳以上、最高時速 20 km、自賠責必須、ヘルメットは努力義務 | 道路交通法 64 条の 2、施行規則 1 条の 2 の 2 | 高 |
| 電動キックボードの反則金 | 信号無視(赤色等)6,000 円、通行区分違反 6,000 円、指定場所一時不停止等 5,000 円、歩道徐行等義務違反 3,000 円、携帯電話使用等 12,000 円 | 警視庁「特定小型原動機付自転車(電動キックボード等)」 https://www.keishicho.metro.tokyo.lg.jp/kotsu/jikoboshi/electric_mobility/electric_kickboard.html (2026-12-14 確認) | 高 |
| 自転車 | 2026 年 4 月 1 日から反則金(16 歳以上)。信号無視 6,000 円、携帯電話 12,000 円など | 道路交通法施行令 別表第六 | 高 |
| パラシュート降下 | 国土交通大臣の許可が要る。無許可は 50 万円以下の罰金 | 航空法 90 条、150 条 7 号 | 高 |
| ヘリコプター | 空港等以外での離着陸は許可が要る。最低安全高度の規定あり。違反は 50 万円以下の罰金 | 航空法 79 条、81 条、154 条 | 高 |
| パラグライダー | 免許や機体登録の規定は無いが、空港周辺などの空域では許可か通報が要る。市街地への着陸の適否は未確認 | 航空法 134 条の 3 | 空域の規制は高 |
| 川下り | 個人の利用は原則自由。通航を制限する水域や条例がありうる | 河川法 28 条、施行令 16 条の 2 | 個別の川は不明 |
| ヒッチハイク | 禁じる条文は見つからなかった。高速道路への歩行者の立入りは禁止 | 高速自動車国道法 17 条、道路交通法 76 条 4 項 2 号 | 公的な見解は未確認 |
| 人間大砲 | 直接扱う法令は見つからなかった(火薬類取締法、高圧ガス保安法、道路使用許可などが関係しうる) | – | 不明 |
| ジップライン | 道路や川の上に張るには占用などの許可、他人の土地の上は所有者の承諾が要る | 道路法 32 条、河川法 24・26 条、民法 207 条 | 索道に当たるかは不明 |
| スキー | 公道を滑ることの扱いは公的な見解が見つからない(北海道の施行細則に該当の号は無かった) | 道路交通法 76 条 4 項 | 不明 |
| 通勤災害(労災) | 「通常用いられる交通方法」は一般に合理的とされる。変わった手段の認定例は見つからなかった | 労災保険法 7 条 2 項、労働局の解説 | 不明 |
