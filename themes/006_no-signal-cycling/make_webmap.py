"""ブラウザで見る地図を作る(outputs/webmap/index.html)。

    python make_webmap.py     # run.py の network・arakawa・course の出力が要る

背景は国土地理院の地図タイル。その上に、次を重ねて切り替える。
- 信号なしで行き来できる範囲(道を範囲ごとに色分けした画像)
- 荒川の自転車道まで信号いくつで行けるか(道を信号の数で色分けした画像)
- 各区役所 ↔ 荒川の自転車道のルート(行き・帰り)、実際に走るコース、信号・踏切の位置

道は数が多い(約 70 万本の線分)ので、線のまま渡さず、画像にして重ねる。画像は Web メルカトルの座標で描く。
地図のライブラリ(Leaflet)と地図タイルはネットから読むので、見るにはネット接続が要る。
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.plotting import plt  # noqa: E402
from nosignal import network as nw  # noqa: E402
from nosignal.routes import RouteInfo  # noqa: E402

OUT = HERE / "outputs"
WEB = OUT / "webmap"
PX = 7000                      # 画像の横幅 [画素](23 区の東西 約 35 km → 1 画素 約 5 m)
TOP = 12                       # 信号の数の色分けの上限


def merc(lat: np.ndarray) -> np.ndarray:
    """緯度(度)を Web メルカトルの縦の座標に直す。"""
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def render(net, edges: np.ndarray, colors: np.ndarray, bounds: tuple, path: Path, lw: float = 0.9) -> None:
    """辺を色つきの線で描いた、背景が透明の画像を書く。bounds は (西, 南, 東, 北)。"""
    west, south, east, north = bounds
    y0, y1 = merc(np.array([south, north]))
    height = PX * (y1 - y0) / np.radians(east - west)
    fig = plt.figure(figsize=(PX / 100, height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    my = merc(net.lat)
    lon = np.radians(net.lon)
    seg = np.stack([np.c_[lon[net.eu[edges]], my[net.eu[edges]]], np.c_[lon[net.ev[edges]], my[net.ev[edges]]]], axis=1)
    ax.add_collection(LineCollection(seg, colors=colors, linewidths=lw, capstyle="round"))
    ax.set_xlim(np.radians(west), np.radians(east))
    ax.set_ylim(y0, y1)
    ax.axis("off")
    fig.savefig(path, dpi=100, transparent=True)
    plt.close(fig)
    from PIL import Image                                   # 色数を減らして軽くする(透明は残す)
    Image.MAX_IMAGE_PIXELS = None
    Image.open(path).quantize(colors=96, method=Image.Quantize.FASTOCTREE).save(path, optimize=True)


def hexes(cols: np.ndarray) -> list[str]:
    return ["#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c[:3]) for c in cols]


def main() -> None:
    cfg = yaml.safe_load((HERE / "config" / "default.yaml").read_text(encoding="utf-8"))
    WEB.mkdir(parents=True, exist_ok=True)
    with open(OUT / "network.pkl", "rb") as f:
        net = pickle.load(f)
    with open(OUT / "arakawa.pkl", "rb") as f:
        routes = pickle.load(f)
    pad = 0.004
    bounds = (float(net.lon.min() - pad), float(net.lat.min() - pad), float(net.lon.max() + pad), float(net.lat.max() + pad))

    # 画像 1: 信号なしで行き来できる範囲(信号も、幹線の平面横断も避ける決め方)
    var = cfg["variants"][cfg["arakawa"]["variant"]]
    zone = nw.blocked_nodes(net, cfg["signal"]["buffer_m"])
    ride = nw.edge_mask(net, zone | nw.nodes_on(net, var["avoid_major"]))
    lab, length = nw.components(net, ride)
    e = np.flatnonzero(ride & (lab[net.eu] == lab[net.ev]) & (lab[net.eu] >= 0))
    c = lab[net.eu[e]]
    pal = plt.cm.tab20(np.arange(20) / 19.0)
    n_col = 60                                                  # 道の長い順に 60 の範囲まで色を付ける(色は 20 色の繰り返し)
    col = np.where((c < n_col)[:, None], pal[c % 20], np.array([0.45, 0.47, 0.47, 1.0]))
    render(net, e, col, bounds, WEB / "areas.png")

    # 画像 2: 荒川の自転車道まで信号いくつ
    count = np.load(OUT / "arakawa_signals_to.npy")
    e2 = np.flatnonzero(~net.ewalk & np.isfinite(count[net.eu]) & np.isfinite(count[net.ev]))
    k = np.clip(np.maximum(count[net.eu[e2]], count[net.ev[e2]]), 0, TOP).astype(int)
    heat = plt.cm.YlOrRd(np.linspace(0.08, 1.0, TOP + 1))
    heat[0] = (0.16, 0.62, 0.35, 1.0)
    render(net, e2, heat[k], bounds, WEB / "signals.png")

    # 線: ルート
    info = RouteInfo(net, cfg["caution"]["major"], zone)

    def feature(path: list[int], props: dict) -> dict:
        st = info.stats(path)
        pts = [{"kind": kind, "lat": round(la, 6), "lon": round(lo, 6)} for lo, la, kind in st["waypoints"] if kind in ("信号", "踏切", "幹線(信号なし)")]
        return {"coords": [[round(float(net.lat[i]), 6), round(float(net.lon[i]), 6)] for i in path],
                "km": round(st["length_km"], 1), "signals": nw.signal_count(zone, path), "crossings": st["level_crossings"],
                "turns": st["turns"], "points": pts, **props}

    ward_routes = []
    for no, name in enumerate(cfg["area"]["wards"], 1):
        for tag, label in (("to", "行き"), ("from", "帰り")):
            key = f"{no:02d}_{name}_{tag}"
            if key in routes:
                ward_routes.append(feature(routes[key], {"ward": name, "dir": label}))
    courses = []
    course_csv = OUT / "course.csv"
    if course_csv.is_file():
        import xml.etree.ElementTree as ET
        ns = {"g": "http://www.topografix.com/GPX/1/1"}
        for row in csv.DictReader(open(course_csv, encoding="utf-8")):
            root = ET.parse(OUT / "course" / f"{row['key']}.gpx").getroot()
            coords = [[float(p.get("lat")), float(p.get("lon"))] for p in root.findall(".//g:trkpt", ns)]
            pts = [{"kind": w.find("g:name", ns).text, "lat": float(w.get("lat")), "lon": float(w.get("lon"))} for w in root.findall("g:wpt", ns)]
            courses.append({"name": root.find("g:trk/g:name", ns).text, "coords": coords, "km": round(float(row["length_km"]), 1), "signals": int(row["signals"]),
                            "crossings": int(row["level_crossings"]), "turns": int(row["turns"]), "river_km": int(row["river_km"]),
                            "points": [p for p in pts if p["kind"] in ("信号", "踏切", "幹線(信号なし)", "車止め")]})

    ext = json.loads((OUT / "extract_info.json").read_text(encoding="utf-8"))
    data = {"bounds": [[bounds[1], bounds[0]], [bounds[3], bounds[2]]], "ward_routes": ward_routes, "courses": courses,
            "heat": hexes(heat), "top": TOP, "osm_date": ext.get("osm_timestamp", "")[:10],
            "buffer_m": cfg["signal"]["buffer_m"], "areas": [round(float(v / 1e3)) for v in length[:12]]}
    (WEB / "data.js").write_text("const DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    (WEB / "index.html").write_text(PAGE, encoding="utf-8")
    print(WEB / "index.html")
    for f in sorted(WEB.iterdir()):
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")


PAGE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>信号なしでどこまでサイクリングできるか(東京 23 区)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
  html, body { height: 100%; margin: 0; font-family: "Yu Gothic UI", "Hiragino Sans", "Noto Sans JP", sans-serif; }
  #map { height: 100%; background: #dde4df; }
  .panel { background: rgba(255,255,255,0.94); padding: 10px 12px; border-radius: 8px; box-shadow: 0 1px 6px rgba(0,0,0,0.3); font-size: 13px; line-height: 1.5; max-width: 320px; }
  .panel h1 { font-size: 15px; margin: 0 0 4px; }
  .panel p { margin: 4px 0; color: #33414d; }
  .sw { display: inline-block; width: 22px; height: 6px; margin-right: 5px; vertical-align: middle; border-radius: 2px; }
  .dot { display: inline-block; width: 10px; height: 10px; margin-right: 5px; border-radius: 50%; vertical-align: middle; border: 1.5px solid #fff; box-shadow: 0 0 0 1px #555; }
  .scale span { display: inline-block; width: 13px; height: 10px; }
  label.op { display: block; margin-top: 6px; }
  input[type=range] { width: 150px; vertical-align: middle; }
  .note { font-size: 11.5px; color: #55616b; }
</style>
</head>
<body>
<div id="map"></div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="data.js"></script>
<script>
const q = new URLSearchParams(location.search);       // ?lat=35.7&lon=139.64&z=15 で、その場所から開く
const map = L.map('map', { preferCanvas: true }).setView([parseFloat(q.get('lat')) || 35.705, parseFloat(q.get('lon')) || 139.74], parseInt(q.get('z')) || 12);
// 背景は国土地理院の地図タイル。OpenStreetMap の標準のタイルは、パソコンの中のファイルから開くと(参照元が付かないので)拒否される。
const GSI = '<a href="https://maps.gsi.go.jp/development/ichiran.html">地理院タイル</a>';
const ROAD = '道路データ &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';
const gsi = (id, ext) => L.tileLayer('https://cyberjapandata.gsi.go.jp/xyz/' + id + '/{z}/{x}/{y}.' + ext,
  { maxZoom: 19, maxNativeZoom: 18, minZoom: 5, attribution: GSI + ' | ' + ROAD });
const bases = { '地理院地図(淡色)': gsi('pale', 'png'), '地理院地図(標準)': gsi('std', 'png'), '写真': gsi('seamlessphoto', 'jpg') };
bases['地理院地図(淡色)'].addTo(map);
if (location.protocol.startsWith('http'))                // Web サーバーから開いたときだけ、OpenStreetMap の地図も選べる
  bases['OpenStreetMap'] = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: ROAD });
map.createPane('img'); map.getPane('img').style.zIndex = 350;
const areas = L.imageOverlay('areas.png', DATA.bounds, { opacity: 0.75, pane: 'img' }).addTo(map);
const signals = L.imageOverlay('signals.png', DATA.bounds, { opacity: 0.75, pane: 'img' });

const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const heat = n => DATA.heat[Math.min(n, DATA.top)];
const MARK = { '信号': '#d2452d', '踏切': '#7a4fb5', '幹線(信号なし)': '#b3661a', '車止め': '#3d8f4e' };

function routeLayer(list, style, title) {
  const g = L.layerGroup();
  for (const r of list) {
    const line = L.polyline(r.coords, style(r));
    line.bindPopup('<b>' + esc(title(r)) + '</b><br>' + r.km + ' km、信号 ' + r.signals + '、踏切 ' + r.crossings + '、曲がり角 ' + r.turns);
    line.on('mouseover', () => line.setStyle({ weight: style(r).weight + 3 }));
    line.on('mouseout', () => line.setStyle({ weight: style(r).weight }));
    g.addLayer(line);
  }
  return g;
}
function pointLayer(list) {
  const g = L.layerGroup();
  for (const r of list) for (const p of r.points)
    g.addLayer(L.circleMarker([p.lat, p.lon], { radius: 5, color: '#fff', weight: 1.5, fillColor: MARK[p.kind] || '#333', fillOpacity: 1 }).bindPopup(esc(p.kind)));
  return g;
}
const go = DATA.ward_routes.filter(r => r.dir === '行き'), back = DATA.ward_routes.filter(r => r.dir === '帰り');
const goLayer = routeLayer(go, r => ({ color: '#1c2530', weight: 3, opacity: 0.9 }), r => r.ward + '役所 → 荒川の自転車道').addTo(map);
const backLayer = routeLayer(back, r => ({ color: '#6b3fa0', weight: 3, opacity: 0.85, dashArray: '6 5' }), r => '荒川の自転車道 → ' + r.ward + '役所');
const starts = L.layerGroup();
for (const r of go) {
  const m = L.circleMarker(r.coords[0], { radius: 9, color: '#1c2530', weight: 2, fillColor: heat(r.signals), fillOpacity: 1 });
  m.bindTooltip(r.ward + ' ' + r.signals, { permanent: true, direction: 'top', offset: [0, -8] });
  m.bindPopup('<b>' + esc(r.ward) + '役所</b><br>荒川の自転車道まで ' + r.km + ' km、信号 ' + r.signals);
  starts.addLayer(m);
}
starts.addTo(map);
const overlays = {
  '信号なしで行き来できる範囲(色分け)': areas,
  '荒川まで信号いくつ(色分け)': signals,
  '各区役所 → 荒川(行き)': goLayer,
  '荒川 → 各区役所(帰り)': backLayer,
  '区役所(数字は荒川までの信号の数)': starts,
};
const courseColors = ['#0b7fd6', '#e0531f', '#2a9d3c'];
DATA.courses.forEach((c, i) => {
  const g = L.layerGroup([routeLayer([c], r => ({ color: courseColors[i % 3], weight: 5, opacity: 0.9 }), r => r.name), pointLayer([c])]);
  overlays['走るコース: 荒川を片道 ' + c.river_km + ' km(全長 ' + c.km + ' km、信号 ' + c.signals + ')'] = g;
  if (i === 0) g.addTo(map);
});
L.control.layers(bases, overlays, { collapsed: false, position: 'topright' }).addTo(map);
L.control.scale({ imperial: false }).addTo(map);

const info = L.control({ position: 'bottomleft' });
info.onAdd = () => {
  const d = L.DomUtil.create('div', 'panel');
  let scale = '';
  for (let k = 0; k <= DATA.top; k++) scale += '<span style="background:' + DATA.heat[k] + '" title="信号 ' + k + '"></span>';
  d.innerHTML =
    '<h1>信号なしでどこまでサイクリングできるか</h1>' +
    '<p><b>色分けの範囲</b>: 同じ色の道どうしは、信号を通らず、幹線(国道・主要な都道)も平面で横切らずに行き来できる。灰色は小さな範囲。</p>' +
    '<p><b>荒川まで信号いくつ</b>: <span class="scale">' + scale + '</span><br><span class="note">左から 0, 1, 2 … ' + DATA.top + ' 以上</span></p>' +
    '<p><span class="dot" style="background:#d2452d"></span>信号 <span class="dot" style="background:#7a4fb5"></span>踏切 ' +
    '<span class="dot" style="background:#b3661a"></span>信号のない準幹線 <span class="dot" style="background:#3d8f4e"></span>車止め</p>' +
    '<label class="op">色分けの濃さ <input id="op" type="range" min="0" max="100" value="75"></label>' +
    '<p class="note">道路データ: OpenStreetMap(' + esc(DATA.osm_date) + ' 時点)。信号の点から ' + DATA.buffer_m + ' m 以内は「信号あり」とした。' +
    '地図の上で信号の点を通らない、というだけで、現地の規制(一時停止・中央分離帯・私道)は拾えていない。走る前に現地の標識を確かめること。</p>';
  L.DomEvent.disableClickPropagation(d);
  L.DomEvent.disableScrollPropagation(d);
  return d;
};
info.addTo(map);
document.getElementById('op').addEventListener('input', ev => {
  const v = ev.target.value / 100;
  areas.setOpacity(v); signals.setOpacity(v);
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
