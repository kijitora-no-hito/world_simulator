"""Blender の中で動かすスクリプト: 濡れ方の計算結果(人体と傘のメッシュ、雨の軌跡)を3D CGの連番 PNG にする。

    blender -b --python blender_wet3d.py -- <scene.json> <出力フォルダ>

scene.json は make_video.py が書き出す。人体の三角形の色は、濡れ方モデルが出した面ごとの受水量。
雨の線は「雨の来る方向の直線が、最初に傘・体・地面のどれかに当たるまで」を動く(計算と同じ直進モデル)。
"""

import json
import math
import os
import sys

import bpy
import numpy as np

scene_path, out_dir = sys.argv[sys.argv.index("--") + 1:][:2]
out_dir = os.path.abspath(out_dir)
os.makedirs(out_dir, exist_ok=True)
data = json.load(open(scene_path, encoding="utf-8"))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def tri_mesh(name, tris, colors):
    """三角形の集まり (M,3,3) と面ごとの色 (M,3) からメッシュを作る。"""
    tris = np.asarray(tris, dtype=float)
    verts = tris.reshape(-1, 3)
    faces = np.arange(len(verts)).reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    col = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    rgba = np.concatenate([np.repeat(np.asarray(colors, dtype=float), 3, axis=0), np.ones((len(verts), 1))], axis=1)
    col.data.foreach_set("color", rgba.ravel())
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def box(name, x0, x1, y0, y1, z0, z1, color):
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    quads = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    tris = [[c[q[0]], c[q[1]], c[q[2]]] for q in quads] + [[c[q[0]], c[q[2]], c[q[3]]] for q in quads]
    return tri_mesh(name, tris, [color] * len(tris))


tri_mesh("body", data["body"]["tris"], data["body"]["colors"])
umb = np.asarray(data["umbrella"]["tris"], dtype=float)
tri_mesh("umbrella", np.concatenate([umb, umb[:, ::-1]]), [data["umbrella"]["color"]] * (2 * len(umb)))  # 裏面も見えるよう両面
p0, p1 = data["shaft"]
box("shaft", p0[0] - 0.012, p0[0] + 0.012, p0[1] - 0.012, p0[1] + 0.012, p0[2], p1[2], (0.8, 0.8, 0.8))
box("ground", -6, 6, -6, 6, -0.02, 0.0, (0.16, 0.19, 0.22))
for k in range(-6, 7):  # 地面の目盛り(1 m 間隔)
    box(f"gx{k}", k - 0.008, k + 0.008, -6, 6, 0.0, 0.004, (0.3, 0.35, 0.4))
    box(f"gy{k}", -6, 6, k - 0.008, k + 0.008, 0.0, 0.004, (0.3, 0.35, 0.4))

# 雨の線: 進行方向に細長い十字の板。毎フレーム頂点を動かす
starts = np.asarray(data["rain"]["starts"], dtype=float)
ends = np.asarray(data["rain"]["ends"], dtype=float)
n = len(starts)
path = ends - starts
dist = np.linalg.norm(path, axis=1)
direction = path / dist[:, None]
speed = data["rain"]["speed"] * data["rain"]["slow"]
streak = data["rain"]["streak"]
side1 = np.cross(direction, [0.0, 1.0, 0.0])
side1 /= np.linalg.norm(side1, axis=1, keepdims=True)
side2 = np.cross(direction, side1)
w = 0.006
rain_mesh = bpy.data.meshes.new("rain")
faces = []
for i in range(n):
    b = i * 8
    faces += [(b, b + 1, b + 2, b + 3), (b + 4, b + 5, b + 6, b + 7)]
rain_mesh.from_pydata([(0, 0, 0)] * (n * 8), [], faces)
col = rain_mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
col.data.foreach_set("color", np.tile([0.62, 0.84, 1.0, 1.0], n * 8))
rain_obj = bpy.data.objects.new("rain", rain_mesh)
scene.collection.objects.link(rain_obj)
phase = np.asarray(data["rain"]["phase"], dtype=float)


def set_rain(t):
    s = (phase * dist + speed * t) % dist  # 始点からの距離
    head = starts + direction * s[:, None]
    tail = starts + direction * np.maximum(s - streak, 0.0)[:, None]
    quads = np.empty((n, 8, 3))
    for k, side in enumerate((side1, side2)):
        quads[:, 4 * k + 0] = tail - side * w
        quads[:, 4 * k + 1] = tail + side * w
        quads[:, 4 * k + 2] = head + side * w
        quads[:, 4 * k + 3] = head - side * w
    rain_mesh.vertices.foreach_set("co", quads.ravel())
    rain_mesh.update()


scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light = "STUDIO"
sh.color_type = "VERTEX"
sh.show_shadows = True
sh.shadow_intensity = 0.35
sh.show_cavity = True
sh.show_object_outline = False
sh.show_backface_culling = False
scene.display.render_aa = "8"
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x, scene.render.resolution_y = data["size"]
scene.render.resolution_percentage = 100

cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 42
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
target = np.array([-0.1, 0.0, 1.0])
frames = data["n_frames"]
for f in range(frames):
    t = f / data["fps"]
    u = f / frames
    az = math.radians(data["camera"]["az0"] + (data["camera"]["az1"] - data["camera"]["az0"]) * 0.5 * (1 - math.cos(2 * math.pi * u)))  # 行って戻る(ループする)
    el = math.radians(data["camera"]["elev"])
    r = data["camera"]["dist"]
    pos = target + r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    cam.location = pos.tolist()
    d = target - pos
    cam.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0.0, math.atan2(d[1], d[0]) - math.pi / 2)
    set_rain(t)
    scene.render.filepath = os.path.join(out_dir, f"{f:04d}.png")
    bpy.ops.render.render(write_still=True)
print("wet3d done", frames)
