"""テーマ001「新しい傘を考える」実行入口。

使い方:
    python run.py                 # 全ステップを実行
    python run.py --only wetting  # 一部だけ実行 (wetting / flow / airjet / flight / structure / skirt / raincoat)

結果は outputs/ に CSV・図・report.md として出力する。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common.report.markdown import md_table  # noqa: E402
from common.report.plotting import plt, save_figure, setup_japanese_font  # noqa: E402
from umbrella import airjet, drops, flight, flow, geometry, rain, raincoat, structure, wetting  # noqa: E402

OUT = HERE / "outputs"


def write_csv(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ 濡れ方

def step_wetting(cfg):
    wc, rc = cfg["wetting"], cfg["rain"]
    body = geometry.make_body()
    kw = dict(rate_mm_h=rc["rate_mm_h"], d_min=rc["d_min_mm"], d_max=rc["d_max_mm"], n_bins=rc["n_bins"])
    hand = cfg["person"]["hand"]
    rows = []
    for wind in wc["wind_speeds"]:
        rel = wind + cfg["person"]["walk_speed"]
        r = wetting.wetting_rates(body, None, rel, **kw)
        rows.append({"shape": "none", "label": "傘なし", "wind": wind, "tilt": 0, "best": True, **r})
        for key, sh in wc["shapes"].items():
            cands = []
            for tilt in [t for t in wc["tilts_deg"] if t <= sh["max_tilt"]]:
                umb = geometry.make_umbrella(hand=hand, shaft_length=wc["shaft_length"], tilt_deg=tilt, **sh)
                cands.append((tilt, wetting.wetting_rates(body, umb, rel, **kw)))
            best_tilt = min(cands, key=lambda c: c[1]["全身"])[0]
            for tilt, r in cands:
                rows.append({"shape": key, "label": sh["label"], "wind": wind, "tilt": tilt, "best": tilt == best_tilt, **r})
                if key == "standard" and tilt == best_tilt:
                    coat = dict(r)
                    coat["太もも"] = coat["すね"] = 0.0  # 腰〜足首をレインコートが覆う(靴は露出)
                    coat["下半身"] = coat["足(靴)"]
                    coat["全身"] = coat["上半身"] + coat["下半身"]
                    rows.append({"shape": "coat", "label": "標準傘+下半身レインコート", "wind": wind, "tilt": tilt, "best": True, **coat})
    write_csv("wetting.csv", rows)

    best = [r for r in rows if r["best"]]
    labels = list(dict.fromkeys(r["label"] for r in best))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, part in zip(axes, ("下半身", "上半身")):
        for lab in labels:
            rr = [r for r in best if r["label"] == lab]
            ax.plot([r["wind"] for r in rr], [r[part] for r in rr], marker="o", label=lab, ls="--" if lab == "傘なし" else "-")
        ax.set_xlabel("風速 [m/s]")
        ax.set_ylabel(f"{part}の受水量 [mL/分]")
        ax.set_title(f"{part}(雨量 {rc['rate_mm_h']:g} mm/h、傘は最適な傾き)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    save_figure(fig, OUT / "wetting_vs_wind.png")

    # 濡れる場所の図(横から見た図)
    wind_show = 6
    keys = ["standard", "large", "dome", "skirt", "fullbody"]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 5), sharey=True)
    vmax = None
    for ax, key in zip(axes, keys):
        sh = wc["shapes"][key]
        tilt = next(r["tilt"] for r in best if r["shape"] == key and r["wind"] == wind_show)
        umb = geometry.make_umbrella(hand=hand, shaft_length=wc["shaft_length"], tilt_deg=tilt, **sh)
        _, ff = wetting.wetting_rates(body, umb, wind_show + cfg["person"]["walk_speed"], return_facets=True, **kw)
        vmax = vmax or max(ff.max(), 1e-12) * 3.6e6
        front = np.abs(umb.mean(1)[:, 1]) < 0.08
        uc = umb.mean(1)[front]
        ax.scatter(uc[:, 0], uc[:, 2], s=3, c="gray")
        order = np.argsort(ff)
        sc = ax.scatter(body.centroids[order, 0], body.centroids[order, 2], s=6, c=ff[order] * 3.6e6, cmap="Blues", vmin=0, vmax=vmax, edgecolors="none")
        ax.scatter(body.centroids[ff == 0, 0], body.centroids[ff == 0, 2], s=2, c="#dddddd")
        ax.set_title(f"{sh['label']}\n傾き {tilt}°", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-1.3, 0.8)
        ax.set_xlabel("x [m]  (風 →)")
    axes[0].set_ylabel("高さ [m]")
    fig.colorbar(sc, ax=axes, label="面に当たる雨 [mm/h]", shrink=0.7)
    fig.suptitle(f"濡れる場所(風速 {wind_show} m/s、横から見た図)")
    save_figure(fig, OUT / "wetting_map.png")

    md = ["## 1. 濡れ方(3次元・雨粒直進モデル)", "", f"雨量 {rc['rate_mm_h']:g} mm/h。傘は候補角度のうち全身の受水量が最小になる傾き。数値は下半身の受水量 [mL/分](カッコ内は傾き)。", ""]
    winds = wc["wind_speeds"]
    table = []
    for lab in labels:
        rr = {r["wind"]: r for r in best if r["label"] == lab}
        table.append([lab] + [f"{rr[w]['下半身']:.1f} ({rr[w]['tilt']}°)" if lab != "傘なし" else f"{rr[w]['下半身']:.1f}" for w in winds])
    md.append(md_table(["形状"] + [f"{w} m/s" for w in winds], table))
    md += ["", "上半身の受水量 [mL/分]:", ""]
    table = []
    for lab in labels:
        rr = {r["wind"]: r for r in best if r["label"] == lab}
        table.append([lab] + [f"{rr[w]['上半身']:.1f}" for w in winds])
    md.append(md_table(["形状"] + [f"{w} m/s" for w in winds], table))
    md += ["", "傾けない場合(0°)の標準傘の下半身受水量 [mL/分]:", ""]
    rr = {r["wind"]: r for r in rows if r["shape"] == "standard" and r["tilt"] == 0}
    md.append(md_table([f"{w} m/s" for w in winds], [[f"{rr[w]['下半身']:.1f}" for w in winds]]))
    md += ["", "![](wetting_vs_wind.png)", "", "![](wetting_map.png)", ""]
    return "\n".join(md)


# ------------------------------------------------------------------ 気流

def step_flow(cfg):
    fc, rc = cfg["flow"], cfg["rain"]
    d, vts, fluxes = rain.drop_bins(rc["rate_mm_h"], rc["d_min_mm"], rc["d_max_mm"], rc["n_bins"])
    sim_keys = ("nx", "ny", "height_m", "x_origin_m", "u_lattice", "tau", "steps", "average_from")
    signature = repr([fc[k] for k in sim_keys])
    cache = OUT / "flow_field.npz"
    field = None
    if cache.exists():
        z = np.load(cache)
        if "signature" in z and str(z["signature"]) == signature:
            field = {"u": z["u"], "w": z["w"], "solid": z["solid"], "dx": float(z["dx"]), "x_origin": float(z["x_origin"]), "reynolds": float(z["reynolds"])}
            print("  LBM: 同じ設定の計算結果を再利用")
    if field is None:
        t0 = time.time()
        field = flow.simulate(*[fc[k] for k in sim_keys], progress=lambda s, n: print(f"  LBM {s}/{n}", flush=True))
        print(f"  LBM 完了 {time.time() - t0:.0f}s, Re={field['reynolds']:.0f}")
        np.savez_compressed(cache, signature=signature, **field)

    rows = []
    for wind in fc["wind_speeds"]:
        for di, vt, f in zip(d, vts, fluxes):
            straight, _ = drops.lower_body_flux(wind, [vt], [f], drops.uniform_wind(wind))
            curved, _ = drops.lower_body_flux(wind, [vt], [f], flow.field_air_fn(field, wind))
            rows.append({"wind": wind, "d_mm": di, "vt": vt, "stokes": vt / rain.G * wind / (2 * drops.CANOPY_R), "straight": straight, "with_flow": curved})
    write_csv("flow_effect.csv", rows)

    # 図: 流速分布と雨粒の軌道
    wind = fc["wind_speeds"][0]
    nx, ny = field["u"].shape
    xs = np.arange(nx) * field["dx"] - field["x_origin"]
    zs = np.arange(ny) * field["dx"]
    speed = np.hypot(field["u"], field["w"])
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.pcolormesh(xs, zs, np.ma.masked_where(field["solid"], speed).T, cmap="viridis", vmin=0, vmax=1.5, shading="auto")
    ax.streamplot(xs, zs, field["u"].T, field["w"].T, color="white", linewidth=0.5, density=1.2, arrowsize=0.6)
    ax.contourf(xs, zs, field["solid"].T.astype(float), levels=[0.5, 1.5], colors=["black"])
    for vt, color, lab in ((rain.terminal_velocity(0.6), "#ffcc66", "0.6 mm"), (rain.terminal_velocity(3.0), "#ff6666", "3 mm")):
        z0 = np.linspace(1.0, 6.0, 26)
        x0 = np.full_like(z0, -2.9)
        for fn, ls in ((flow.field_air_fn(field, wind), "-"), (drops.uniform_wind(wind), ":")):
            res = drops.trace(x0, z0, np.full_like(z0, wind), np.full_like(z0, -vt), vt, fn, record_every=20, x_end=1.5)
            px = np.array([p[0] for p in res.paths])
            pz = np.array([p[1] for p in res.paths])
            ax.plot(px, pz, color=color, lw=0.7, ls=ls)
        ax.plot([], [], color=color, label=f"雨粒 {lab}(実線: 気流あり / 点線: 直進)")
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 3.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]  (風 →)")
    ax.set_ylabel("高さ [m]")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"傘と人のまわりの気流(2次元LBM, Re≈{field['reynolds']:.0f}, 風速 {wind} m/s)")
    fig.colorbar(im, ax=ax, label="流速 / 風速", shrink=0.7)
    save_figure(fig, OUT / "flow_field.png")

    md = ["## 2. 気流が雨粒の軌道に与える影響(2次元LBM)", "",
          f"格子 {fc['nx']}×{fc['ny']}、レイノルズ数 約{field['reynolds']:.0f}(実際は約 3×10^5。流れ場は定性的)。",
          "下半身正面に当たる水量を「雨粒は直進」と「気流で曲がる」で比較した(比 = 気流あり / 直進)。", ""]
    table = []
    for wind in fc["wind_speeds"]:
        rr = [r for r in rows if r["wind"] == wind]
        tot_s, tot_f = sum(r["straight"] for r in rr), sum(r["with_flow"] for r in rr)
        for r in rr:
            ratio = f"{r['with_flow'] / r['straight']:.2f}" if r["straight"] > 0 else "–"
            table.append([wind, f"{r['d_mm']:.2f}", f"{r['vt']:.1f}", f"{r['stokes']:.1f}", ratio])
        table.append([wind, "**全粒径**", "", "", f"**{tot_f / tot_s:.2f}**"])
    md.append(md_table(["風速 [m/s]", "粒径 [mm]", "終端速度 [m/s]", "ストークス数", "比"], table))
    md += ["", "![](flow_field.png)", ""]
    return "\n".join(md)


# ------------------------------------------------------------------ 空気噴射

def step_airjet(cfg):
    ac, rc = cfg["airjet"], cfg["rain"]
    d, vts, fluxes = rain.drop_bins(rc["rate_mm_h"], rc["d_min_mm"], rc["d_max_mm"], rc["n_bins"])
    rows = airjet.scan(ac, vts, fluxes)
    write_csv("airjet.csv", rows)

    def best_rows(wind, width):
        out = []
        for uj in ac["jet_speeds"]:
            cand = [r for r in rows if r["wind"] == wind and r["slot_width"] == width and r["jet_speed"] == uj]
            out.append(min(cand, key=lambda r: r["lower_ratio"]))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for wind, ls in zip(ac["wind_speeds"], ("-", "--")):
        for width in ac["slot_widths"]:
            br = best_rows(wind, width)
            lab = f"風速 {wind} m/s・スリット {width * 1000:g} mm"
            axes[0].plot([r["jet_speed"] for r in br], [100 * r["lower_ratio"] for r in br], marker="o", ls=ls, label=lab)
            axes[1].plot([max(r["power_w"], 1) for r in br], [100 * r["lower_ratio"] for r in br], marker="o", ls=ls, label=lab)
    axes[0].set_xlabel("噴射速度 [m/s]")
    axes[1].set_xlabel("電力 [W]")
    axes[1].set_xscale("log")
    axes[0].set_ylabel("下半身の受水量(噴射なし=100%)")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
        ax.set_ylim(0, 105)
    axes[0].legend(fontsize=8)
    fig.suptitle("空気噴射の効果(各条件で最も効く噴射角)")
    save_figure(fig, OUT / "airjet_scan.png")

    # 軌道の図(太いスリットで最も強い噴射)
    wind, width, uj = ac["wind_speeds"][0], ac["slot_widths"][-1], 40
    ang = min((r for r in rows if r["wind"] == wind and r["slot_width"] == width and r["jet_speed"] == uj), key=lambda r: r["lower_ratio"])["angle"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (speed, title) in zip(axes, ((0, "噴射なし"), (uj, f"噴射 {uj} m/s・スリット {width * 1000:g} mm・角度 {ang}°"))):
        fn = airjet.jet_air_fn(wind, speed, ang, width)
        for vt, color, lab in ((rain.terminal_velocity(1.0), "#3388cc", "1 mm"), (rain.terminal_velocity(3.0), "#cc4444", "3 mm")):
            z0 = np.linspace(0.3, 9.0, 60)
            x0 = np.full_like(z0, -3.0)
            res = drops.trace(x0, z0, np.full_like(z0, wind), np.full_like(z0, -vt), vt, fn, record_every=10)
            ax.plot(np.array([p[0] for p in res.paths]), np.array([p[1] for p in res.paths]), color=color, lw=0.6)
            ax.plot([], [], color=color, label=f"雨粒 {lab}")
        xx = np.linspace(drops.CANOPY_XC - drops.CANOPY_R, drops.CANOPY_XC + drops.CANOPY_R, 50)
        ax.plot(xx, drops.canopy_z(xx), "k", lw=2)
        ax.plot([drops.BODY_FRONT_X] * 2, [0, drops.BODY_HEIGHT], "k", lw=4)
        ax.set_xlim(-3, 0.6)
        ax.set_ylim(0, 2.6)
        ax.set_aspect("equal")
        ax.set_title(f"{title}(風速 {wind} m/s)", fontsize=10)
        ax.set_xlabel("x [m]  (風 →)")
    axes[0].set_ylabel("高さ [m]")
    axes[0].legend(fontsize=8)
    save_figure(fig, OUT / "airjet_paths.png")

    md = ["## 3. 空気噴射(エアカーテン)傘", "",
          f"スリット長 {ac['slot_length']:g} m(風上側半周)、総合効率 {ac['fan_efficiency']:g}。"
          f"電池は {ac['use_minutes']} 分使用・{ac['battery_wh_per_kg']} Wh/kg。各条件で最も効く噴射角(0°=真下、90°=水平に風上向き)の結果。", ""]
    table = []
    for wind in ac["wind_speeds"]:
        for width in ac["slot_widths"]:
            for b in best_rows(wind, width):
                if b["jet_speed"] == 0:
                    continue
                table.append([wind, f"{width * 1000:g}", b["jet_speed"], b["angle"], f"{100 * b['lower_ratio']:.0f}%", f"{b['power_w']:.0f}", f"{b['battery_kg']:.2f}", f"{b['thrust_n']:.0f}"])
    md.append(md_table(["風速 [m/s]", "スリット幅 [mm]", "噴射速度 [m/s]", "最適角 [°]", "下半身受水量(噴射なし=100%)", "電力 [W]", "電池 [kg]", "反力 [N]"], table))
    md += ["", "雨粒が分裂し始める相対風速(We=12)の目安: " + "、".join(f"{dd:g} mm → {airjet.weber_breakup_speed(dd):.0f} m/s" for dd in (1.0, 2.0, 4.0)) + "。",
           "", "![](airjet_scan.png)", "", "![](airjet_paths.png)", ""]
    return "\n".join(md)


# ------------------------------------------------------------------ 飛ぶ傘

def step_flight(cfg):
    fc = cfg["flight"]
    rows = []
    for key, m in fc["missions"].items():
        for dia in fc["rotor_diameters"]:
            r = flight.size_vehicle(dia, m["top_m"], fc)
            rows.append({"mission": m["label"], **r})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv("flight.csv", [{k: r.get(k, "") for k in keys} for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in fc["missions"].values():
        rr = [r for r in rows if r["mission"] == m["label"] and r["feasible"]]
        if rr:
            axes[0].plot([r["diameter"] for r in rr], [r["mass_kg"] for r in rr], marker="o", label=m["label"])
            axes[1].plot([r["diameter"] for r in rr], [r["peak_kw"] for r in rr], marker="o", label=m["label"])
    for ax, yl in zip(axes, ("総重量 [kg](人 70kg 込み)", "最大電力 [kW]")):
        ax.set_xlabel("ローター直径 [m]")
        ax.set_ylabel(yl)
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.axvline(1.0, color="gray", ls=":")
    axes[0].legend(fontsize=8)
    axes[0].set_title("飛ぶ傘の成立重量(点が無い条件は成立せず)")
    axes[1].set_title("必要電力")
    save_figure(fig, OUT / "flight_sizing.png")

    md = ["## 4. 飛ぶ傘(推力で雲の上へ)", "",
          f"人 {fc['payload_kg']:g} kg、電池 {fc['battery_wh_per_kg']} Wh/kg、上昇 {fc['climb_rate']:g} m/s、巡航 {fc['cruise_distance_m'] / 1000:g} km。「不成立」は電池を積むほど重くなって発散する条件。", ""]
    table = []
    for r in rows:
        if r["feasible"]:
            table.append([r["mission"], f"{r['diameter']:g}", f"{r['mass_kg']:.0f}", f"{r['battery_kg']:.0f}", f"{r['hover_kw']:.0f}", f"{r['peak_kw']:.0f}",
                          f"{r['energy_kwh']:.1f}", f"{r['time_min']:.0f}", f"{r['downwash_ms']:.0f}", f"{r['c_rate']:.1f}"])
        else:
            table.append([r["mission"], f"{r['diameter']:g}", "不成立", "–", "–", "–", "–", "–", "–", "–"])
    md.append(md_table(["ミッション", "直径 [m]", "総重量 [kg]", "電池 [kg]", "地上ホバー [kW]", "最大 [kW]", "消費 [kWh]", "所要 [分]", "吹き下ろし [m/s]", "放電率 [C]"], table))
    tops = ", ".join(f"{m['top_m']} m: {flight.isa(m['top_m'])[1] - 273.15:.0f}℃・空気密度 {100 * flight.isa(m['top_m'])[0] / flight.isa(0)[0]:.0f}%" for m in fc["missions"].values())
    md += ["", f"標準大気での高度条件 — {tops}。", "", "![](flight_sizing.png)", ""]
    return "\n".join(md)


# ------------------------------------------------------------------ 構造

def step_structure(cfg):
    sc = cfg["structure"]
    shapes = cfg["wetting"]["shapes"]
    limit = sc["hold_force_limit_n"]
    rows = []
    for key, sh in shapes.items():
        L = structure.rib_length_of(sh)
        f10 = structure.hold_force(sh, 10.0, 0.0, sc)
        g10 = structure.gust_force(sh, 10.0, sc)
        row = {"shape": sh["label"], "rib_length": L, "hold_10": f10, "gust_10": g10,
               "wind_hold_limit": 10 * np.sqrt(limit / f10), "wind_gust_limit": 10 * np.sqrt(limit / g10)}
        for mk, mat in sc["rib_materials"].items():
            row[f"fail_{mk}"] = structure.failure_wind(L, sc["n_ribs"], sc["stretcher_joint_ratio"], mat, sc["cp_concave"])
            row[f"ribs_g_{mk}"] = 1000 * sc["n_ribs"] * L * np.pi * mat["d"] ** 2 / 4 * mat["density"]
        rows.append(row)
    write_csv("structure.csv", rows)

    winds = np.linspace(0, 20, 81)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, sh in shapes.items():
        axes[0].plot(winds, [structure.hold_force(sh, w, 0.0, sc) for w in winds], label=sh["label"])
        axes[1].plot(winds, [structure.gust_force(sh, w, sc) for w in winds], label=sh["label"])
    for ax, title in zip(axes, ("通常時に手にかかる力(直立)", "突風を内側に受けたとき(最悪ケース)")):
        ax.axhline(limit, color="gray", ls=":")
        ax.text(0.3, limit * 1.1, f"片手で持てる目安 {limit} N", fontsize=8, color="gray")
        ax.set_xlabel("風速 [m/s]")
        ax.set_ylabel("力 [N]")
        ax.set_title(title)
        ax.set_yscale("log")
        ax.set_ylim(1, 2000)
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    save_figure(fig, OUT / "structure_force.png")

    mats = sc["rib_materials"]
    md = ["## 5. 風荷重と骨の強度", "",
          f"骨 {sc['n_ribs']} 本、受け骨接合位置は骨長の {sc['stretcher_joint_ratio']:g}。骨の破損風速は内側に風を受けた最悪ケース(圧力係数 {sc['cp_concave']:g})で、生地の膜張力を無視した厳しめの値。"
          f"持てる限界は片手 {limit} N を目安とした風速。", ""]
    table = [[r["shape"], f"{r['rib_length']:.2f}", f"{r['hold_10']:.0f}", f"{r['gust_10']:.0f}", f"{r['wind_hold_limit']:.0f}", f"{r['wind_gust_limit']:.0f}"]
             + [f"{r[f'fail_{mk}']:.0f}" for mk in mats] for r in rows]
    md.append(md_table(["形状", "骨長 [m]", "通常の力 @10m/s [N]", "突風時の力 @10m/s [N]", "持てる限界風速・通常 [m/s]", "同・突風 [m/s]"]
                       + [f"骨破損風速 {m['label']} [m/s]" for m in mats.values()], table))
    r0 = rows[0]
    md += ["", "標準傘の骨 8 本の質量: " + "、".join(f"{m['label']} {r0[f'ribs_g_{mk}']:.0f} g" for mk, m in mats.items()) + "。", "", "![](structure_force.png)", ""]
    return "\n".join(md)


# ------------------------------------------------------------------ 追加検討

def step_skirt(cfg):
    """風上スカート傘: カーテンを短くすると濡れ方と風荷重がどう変わるか。"""
    kc, wc, rc, sc = cfg["skirt_sweep"], cfg["wetting"], cfg["rain"], cfg["structure"]
    body = geometry.make_body()
    kw = dict(rate_mm_h=rc["rate_mm_h"], d_min=rc["d_min_mm"], d_max=rc["d_max_mm"], n_bins=rc["n_bins"])
    base = wc["shapes"]["skirt"]
    limit = sc["hold_force_limit_n"]
    rows = []
    for length in kc["lengths"]:
        sh = {**base, "skirt_length": length}
        row = {"length": length}
        for wind in kc["wind_speeds"]:
            cands = []
            for tilt in kc["tilts_deg"]:
                umb = geometry.make_umbrella(hand=cfg["person"]["hand"], shaft_length=wc["shaft_length"], tilt_deg=tilt, **sh)
                cands.append(wetting.wetting_rates(body, umb, wind, **kw))
            b = min(cands, key=lambda r: r["全身"])
            row[f"lower_{wind}"] = b["下半身"]
            row[f"upper_{wind}"] = b["上半身"]
        f10 = structure.hold_force(sh, 10.0, 0.0, sc)
        row["hold_10"] = f10
        row["wind_limit"] = 10 * np.sqrt(limit / f10)
        rows.append(row)
    write_csv("skirt_sweep.csv", rows)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for wind in kc["wind_speeds"]:
        ax.plot([r["hold_10"] for r in rows], [r[f"lower_{wind}"] for r in rows], marker="o", label=f"風速 {wind} m/s")
        for r in rows:
            ax.annotate(f"{r['length']:g} m", (r["hold_10"], r[f"lower_{wind}"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axvline(limit, color="gray", ls=":")
    ax.text(limit + 1, ax.get_ylim()[1] * 0.95, f"片手の目安 {limit} N", fontsize=8, color="gray", va="top")
    ax.set_xlabel("手にかかる力 @10 m/s [N]")
    ax.set_ylabel("下半身の受水量 [mL/分]")
    ax.set_title("風上スカート傘: カーテンの長さと、濡れ・風荷重のトレードオフ")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, OUT / "skirt_sweep.png")

    winds = kc["wind_speeds"]
    md = ["## 6. 風上スカート傘の風荷重を下げる(カーテン長さ)", "",
          "カーテンを短くしたときの下半身受水量 [mL/分] と、手にかかる力。", ""]
    md.append(md_table(["カーテン長さ [m]"] + [f"下半身 @{w} m/s" for w in winds] + ["力 @10 m/s [N]", "持てる限界風速 [m/s]"],
                       [[f"{r['length']:g}"] + [f"{r[f'lower_{w}']:.1f}" for w in winds] + [f"{r['hold_10']:.0f}", f"{r['wind_limit']:.0f}"] for r in rows]))
    md += ["", "![](skirt_sweep.png)", ""]
    return "\n".join(md)


def step_raincoat(cfg):
    """下半身レインコート: 腰から垂らした布の展開時間と、風によるめくれ。"""
    rc = cfg["raincoat"]
    kw = dict(length=rc["length"], areal_density=rc["areal_density"])
    rows, keep = [], {}
    cases = [("windward", "風上側(体の前)", 1.0), ("leeward", "風下側・風が直接当たる", 1.0), ("leeward", f"風下側・体の陰(風速×{rc['wake_factor']:g})", rc["wake_factor"])]
    for wind in rc["wind_speeds"]:
        for side, label, factor in cases:
            for hem in rc["hem_masses"]:
                r = raincoat.simulate(wind, side, hem, wind_factor=factor, **kw)
                rows.append({"wind": wind, "case": label, "hem_kg_per_m": hem, "deploy_time": r["deploy_time"] if r["deploy_time"] else "", "lift_deg": r["lift_deg"], "covered_m": r["covered"]})
                keep[(wind, label, hem)] = r
    write_csv("raincoat.csv", rows)
    np.savez_compressed(OUT / "raincoat_frames.npz", **{f"{w}|{l}|{h}": r["frames"] for (w, l, h), r in keep.items()}, t=next(iter(keep.values()))["t"])

    wind = rc["wind_speeds"][-1]
    hem = rc["hem_masses"][1]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True)
    for ax, (_, label, _) in zip(axes, cases):
        r = keep[(wind, label, hem)]
        for i in np.linspace(0, len(r["t"]) - 1, 9).astype(int):
            ax.plot(r["frames"][i, :, 0], r["frames"][i, :, 1], color=plt.cm.viridis(i / len(r["t"])), lw=1.5)
        ax.add_patch(plt.Rectangle((-raincoat.LEG_HALF, 0), 2 * raincoat.LEG_HALF, raincoat.WAIST_Z, color="#bbbbbb"))
        ax.set_title(label, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, 1.0)
        ax.set_ylim(0, 1.2)
        ax.set_xlabel("x [m]  (風 →)")
    axes[0].set_ylabel("高さ [m]")
    fig.suptitle(f"腰から垂らした布の動き(風速 {wind} m/s、裾の錘 {hem * 1000:g} g/m、色は時間の経過)")
    save_figure(fig, OUT / "raincoat_deploy.png")

    md = ["## 7. 下半身レインコートの展開", "",
          f"腰のベルトに巻いた布(長さ {rc['length']:g} m、面密度 {rc['areal_density'] * 1000:g} g/m²)を解放したときの動き。2次元・奥行き 1 m あたり。"
          "「覆える長さ」は 3 秒後に腰から下へ届いている長さ。", ""]
    md.append(md_table(["風速 [m/s]", "布の位置", "裾の錘 [g/m]", "展開時間 [s]", "裾のめくれ角 [°]", "覆える長さ [m]"],
                       [[r["wind"], r["case"], f"{r['hem_kg_per_m'] * 1000:g}", f"{r['deploy_time']:.2f}" if r["deploy_time"] != "" else "展開せず", f"{r['lift_deg']:.0f}", f"{r['covered_m']:.2f}"] for r in rows]))
    md += ["", "![](raincoat_deploy.png)", ""]
    return "\n".join(md)


STEPS = {"wetting": step_wetting, "flow": step_flow, "airjet": step_airjet, "flight": step_flight, "structure": step_structure, "skirt": step_skirt, "raincoat": step_raincoat}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config" / "default.yaml"))
    ap.add_argument("--only", nargs="*", choices=list(STEPS), help="実行するステップ(省略時は全部)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    setup_japanese_font()
    OUT.mkdir(exist_ok=True)
    for name in args.only or list(STEPS):
        t0 = time.time()
        print(f"[{name}] 開始", flush=True)
        section = STEPS[name](cfg)
        (OUT / f"section_{name}.md").write_text(section, encoding="utf-8")
        print(f"[{name}] 完了 {time.time() - t0:.0f}s", flush=True)
    parts = [(OUT / f"section_{n}.md").read_text(encoding="utf-8") for n in STEPS if (OUT / f"section_{n}.md").exists()]
    header = "# 新しい傘を考える — シミュレーション結果(自動生成)\n\nこのファイルは `run.py` が生成する。考察は README.md を参照。\n"
    (OUT / "report.md").write_text(header + "\n" + "\n".join(parts), encoding="utf-8")
    print(f"レポート: {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
