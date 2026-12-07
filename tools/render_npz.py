r"""Render meshes given as .npz (v, f, optional luv per-corner UVs) with Blender, background mode.

spec.json: {"meshes": [{"npz": path, "albedo": png?, "normal": png?, "rough": png?, "metal": png?, "color": [r,g,b]?,
                        "alpha": 1.0}],
            "views": ["front","side","back","left", "three"], "out": "<prefix>", "engine": "WORKBENCH"|"CYCLES",
            "size": [w,h], "target": [x,y,z]?, "dist": float?, "ortho": float? , "cull": true}
Writes <out>_<view>.png per view. Game frame: z up, character faces +Y, so the FRONT camera sits on +Y looking -Y.
Run: blender -b --factory-startup -P render_npz.py -- spec.json
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

spec = json.load(open(sys.argv[sys.argv.index("--") + 1:][0]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
allv = []
for i, m in enumerate(spec["meshes"]):
    d = np.load(m["npz"])
    V = d["v"].astype(np.float64)
    F = d["f"].astype(np.int64)
    allv.append(V)
    me = bpy.data.meshes.new("m%d" % i)
    me.from_pydata([tuple(x) for x in V], [], [tuple(int(k) for k in t) for t in F])
    if "luv" in d.files:
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", d["luv"].astype(np.float32).ravel())
    me.shade_smooth()
    ob = bpy.data.objects.new("m%d" % i, me)
    sc.collection.objects.link(ob)
    mat = bpy.data.materials.new("mat%d" % i)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    col = m.get("color", [0.6, 0.6, 0.6])
    bsdf.inputs["Base Color"].default_value = (col[0], col[1], col[2], 1)
    mat.diffuse_color = (col[0], col[1], col[2], 1)
    if spec.get("cull", True):
        mat.use_backface_culling = True

    def img(key, cs):
        im = bpy.data.images.load(m[key])
        im.colorspace_settings.name = cs
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = im
        return n
    if m.get("albedo"):
        nt.links.new(img("albedo", "sRGB").outputs[0], bsdf.inputs["Base Color"])
    if m.get("rough"):
        nt.links.new(img("rough", "Non-Color").outputs[0], bsdf.inputs["Roughness"])
    if m.get("metal"):
        nt.links.new(img("metal", "Non-Color").outputs[0], bsdf.inputs["Metallic"])
    if m.get("normal"):
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(img("normal", "Non-Color").outputs[0], nm.inputs["Color"])
        nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
    ob.data.materials.append(mat)

A = np.concatenate(allv)
lo, hi = A.min(0), A.max(0)
tgt = Vector(spec.get("target", list((lo + hi) / 2)))
ext = float(max(hi - lo))
ortho = spec.get("ortho", ext * 1.15)

eng = spec.get("engine", "WORKBENCH")
sc.render.engine = "BLENDER_WORKBENCH" if eng == "WORKBENCH" else "CYCLES"
if eng == "WORKBENCH":
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "TEXTURE" if any(m.get("albedo") for m in spec["meshes"]) else "MATERIAL"
    sh.show_backface_culling = spec.get("cull", True)
    sh.show_cavity = True
else:
    sc.cycles.samples = spec.get("samples", 48)
    sc.cycles.use_denoising = True
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.32, 0.33, 0.35, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.9
    for loc, en in (((3, 4, 5), 4.0), ((-4, -2, 3), 2.0), ((0, -5, 2), 2.5)):
        ld = bpy.data.lights.new("sun", "SUN")
        ld.energy = en
        lo_ = bpy.data.objects.new("sun", ld)
        sc.collection.objects.link(lo_)
        lo_.location = loc
        lo_.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
sc.render.resolution_x, sc.render.resolution_y = spec.get("size", [700, 900])
sc.render.film_transparent = False
cam_d = bpy.data.cameras.new("cam")
cam_d.type = "ORTHO"
cam_d.ortho_scale = ortho
cam_d.clip_end = 10000
cam = bpy.data.objects.new("cam", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
dirs = {"front": (0, 1, 0), "back": (0, -1, 0), "side": (1, 0, 0), "left": (-1, 0, 0), "three": (0.7, 0.7, 0.15),
        "top": (0, 0.01, 1), "below": (0, 0.01, -1)}
dist = spec.get("dist", ext * 4)
for v in spec.get("views", ["front", "side", "back"]):
    dv = Vector(dirs[v]).normalized()
    cam.location = tgt + dv * dist
    cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = spec["out"] + "_" + v + ".png"
    bpy.ops.render.render(write_still=True)
print("RENDERED", spec["out"])
