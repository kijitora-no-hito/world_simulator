"""Blender の中で動かすスクリプト: 解説役の3Dモデルを、台本のタイムラインに合わせて連番 PNG(透過)に描画する。

    blender -b --python common/video/blender_narrator.py -- <model.vrm/glb> <rig.json> <timeline.json> <出力フォルダ>

timeline.json: {"fps", "size": [幅, 高さ], "frames": [描画するフレーム番号...], "cues": [{"t", "pose", "expr"}...],
                "mouth": [フレームごとの口の開き 0..1]}
ポーズは「腕の骨が向く方向」で指定し、セリフの切り替わりで 0.3 秒かけて補間する。口はナレーションの音量、まばたきは一定間隔。
動きは控えめにする(上下に弾む・話すたびにうなずく、といった動きは視聴の邪魔になるので入れない)。体の揺れは rig の "sway" で調整する。
"""

import json
import math
import os
import shutil
import sys

import bpy
from mathutils import Matrix, Vector

model, rig_path, timeline_path, out_dir = sys.argv[sys.argv.index("--") + 1:][:4]
rig = json.load(open(rig_path, encoding="utf-8"))
tl = json.load(open(timeline_path, encoding="utf-8"))
out_dir = os.path.abspath(out_dir)
os.makedirs(out_dir, exist_ok=True)

# ---------------------------------------------------------------- 読み込み
bpy.ops.wm.read_factory_settings(use_empty=True)
src = model
if not model.lower().endswith((".glb", ".gltf")):  # VRM は glTF バイナリなので拡張子だけ変えて読む
    src = os.path.join(out_dir, "_model.glb")
    shutil.copyfile(model, src)
bpy.ops.import_scene.gltf(filepath=src, bone_heuristic="TEMPERANCE")
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
face = max((o for o in meshes if o.data.shape_keys), key=lambda o: len(o.data.shape_keys.key_blocks))
keys = face.data.shape_keys.key_blocks
if rig["mouth"] not in keys:
    # 取り込みで表情の名前が落ちることがあるので、glTF の JSON から順番どおりに付け直す
    import struct

    raw = open(src, "rb").read()
    (json_len,) = struct.unpack("<I", raw[12:16])
    gltf = json.loads(raw[20:20 + json_len])
    names = max(((m.get("extras") or m["primitives"][0].get("extras") or {}).get("targetNames", []) for m in gltf["meshes"]), key=len)
    print("shape keys:", [k.name for k in keys][:6], "->", names[:5])
    for i, name in enumerate(names):
        keys[i + 1].name = name
arm.rotation_mode = "XYZ"
base_rot = (arm.rotation_euler[0], arm.rotation_euler[1], arm.rotation_euler[2] + math.pi)  # VRM0 は奥向きなので手前へ向ける
arm.rotation_euler = base_rot

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"   # 陰影なしでテクスチャの色をそのまま出す(速い。モデルはもともと unlit)
scene.display.shading.light = "FLAT"
scene.display.shading.color_type = "TEXTURE"
scene.display.shading.show_object_outline = False
scene.display.render_aa = "8"
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x, scene.render.resolution_y = tl["size"]
scene.render.resolution_percentage = 100
world = bpy.data.worlds.new("w")
scene.world = world

# 身長から画角を決める(正投影、正面から)
bpy.context.view_layer.update()
zs = [(o.matrix_world @ Vector(c)).z for o in meshes for c in o.bound_box]
height = max(zs) - min(zs)
crop = rig["crop"]
z0, z1 = min(zs) + crop["bottom"] * height, min(zs) + crop["top"] * height
cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = max(z1 - z0, (z1 - z0) * tl["size"][0] / tl["size"][1])
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
cam.location = (0.0, -10.0, 0.5 * (z0 + z1))
cam.rotation_euler = (math.radians(90), 0, 0)
scene.camera = cam

B = rig["bones"]
pb = arm.pose.bones


def update():
    bpy.context.view_layer.update()


def aim(name, direction):
    """骨が世界座標の direction を向くように回す(骨の付け根は動かさない)。"""
    bone = pb[name]
    M = arm.matrix_world @ bone.matrix
    cur = (M.to_3x3() @ Vector((0, 1, 0))).normalized()
    q = cur.rotation_difference(Vector(direction).normalized())
    loc = M.to_translation()
    bone.matrix = arm.matrix_world.inverted() @ (Matrix.Translation(loc) @ q.to_matrix().to_4x4() @ Matrix.Translation(-loc) @ M)
    update()


def turn(name, pitch, roll, yaw):
    """骨を世界座標の軸まわりに回す [度]。pitch=うなずき、roll=かしげ、yaw=左右。"""
    bone = pb[name]
    M = arm.matrix_world @ bone.matrix
    loc = M.to_translation()
    R = Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Rotation(math.radians(roll), 4, "Y") @ Matrix.Rotation(math.radians(pitch), 4, "X")
    bone.matrix = arm.matrix_world.inverted() @ (Matrix.Translation(loc) @ R @ Matrix.Translation(-loc) @ M)
    update()


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def blend(a, b, f):
    return [a[i] + (b[i] - a[i]) * f for i in range(len(a))]


def state_at(t):
    """時刻 t のポーズ(方向ベクトル群)・表情の重み・セリフ開始からの経過。"""
    cues = tl["cues"]
    i = max(k for k, c in enumerate(cues) if c["t"] <= t) if t >= cues[0]["t"] else 0
    cur = cues[i]
    prev = cues[i - 1] if i > 0 else cur
    f = smooth((t - cur["t"]) / 0.3)
    p0, p1 = rig["poses"][prev["pose"]], rig["poses"][cur["pose"]]
    pose = {k: blend(p0[k], p1[k], f) for k in p1}
    e0, e1 = rig["expressions"][prev["expr"]], rig["expressions"][cur["expr"]]
    expr = {k: e0.get(k, 0.0) + (e1.get(k, 0.0) - e0.get(k, 0.0)) * f for k in set(e0) | set(e1)}
    return pose, expr, cur, t - cur["t"]


def apply(frame):
    t = frame / tl["fps"]
    pose, expr, cue, local = state_at(t)
    mouth = tl["mouth"][min(frame, len(tl["mouth"]) - 1)]
    for bone in pb:
        bone.matrix_basis = Matrix.Identity(4)
    amp = rig.get("sway", 0.0)   # ゆっくりした体の揺れの大きさ(0 で静止)
    sway = amp * math.sin(t * 0.9)
    arm.rotation_euler = (base_rot[0], base_rot[1], base_rot[2] + math.radians(rig["yaw_deg"] + 1.0 * sway))
    update()
    hp = pose["head"]
    turn(B["spine"], 0, 0.8 * sway, 0)
    turn(B["head"], hp[0], hp[1] + 1.0 * sway, hp[2])
    wave = 0.0
    for side in ("l", "r"):
        u, lo = pose["upper_" + side], pose["lower_" + side]
        aim(B["upper_" + side], (u[0], u[1], u[2] + wave))
        aim(B["lower_" + side], (lo[0], lo[1], lo[2] + wave))
    for k in keys:
        k.value = 0.0
    for name, w in expr.items():
        if name in keys:
            keys[name].value = w
    keys[rig["mouth"]].value = min(1.0, mouth)
    if cue["expr"] not in rig["eyes_closed"]:
        phase = (t + 0.37 * math.sin(t * 0.6)) % 3.4
        keys[rig["blink"]].value = max(keys[rig["blink"]].value, 1.0 if phase < 0.09 else 0.0)
    update()


done = 0
for frame in tl["frames"]:
    path = os.path.join(out_dir, f"{frame:05d}.png")
    if os.path.exists(path) and not tl.get("overwrite", True):
        continue
    apply(frame)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    done += 1
    if done % 100 == 0:
        print(f"narrator {done}/{len(tl['frames'])}", flush=True)
print(f"narrator done: {done} frames")
