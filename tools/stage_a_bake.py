r"""Stage A (Blender, background): Meshy GLB -> game-budget mesh with our own UVs and baked PBR maps.

Per piece: import the textured GLB (Meshy 7.5 geometry, 2K PBR maps), keep it as the high-poly source, make a low-poly copy
by collapse decimation to the piece's triangle budget, give the low poly its own UV layout (smart project), and bake from
the high poly onto it with Cycles selected-to-active:
    albedo   - the high poly's base colour (wired to emission, EMIT bake)
    rough    - the glTF ORM map's G channel (roughness), EMIT bake
    metal    - the ORM map's B channel (metallic), EMIT bake
    normal   - tangent-space NORMAL bake: the high poly's geometry AND its own normal map, onto the low poly
    ao       - AO bake on the high poly (selected-to-active), for RMAOS blue
Pairs (gauntlets, greaves, pauldrons) are split into a left and a right object by the side of each loose part; both
share one atlas. Output, per piece, in <out>\<piece>\: low.blend (objects low_L / low_R or low), albedo.png, rough.png,
metal.png, normal.png (OpenGL / Blender convention, +Y), ao.png, stats.json.

Run: blender -b --factory-startup -P stage_a_bake.py -- <glb> <out dir> <piece> <tri budget> <pair 0|1> [tex px]
"""
import json
import math
import os
import sys

import bmesh
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT, PIECE, BUDGET, PAIR = argv[0], argv[1], argv[2], int(argv[3]), argv[4] == "1"
PX = int(argv[5]) if len(argv) > 5 else 2048
D = os.path.join(OUT, PIECE)
os.makedirs(D, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
hi = [o for o in bpy.data.objects if o.type == "MESH"][0]
hi.name = "high"
bpy.ops.object.select_all(action="DESELECT")
for o in list(bpy.data.objects):
    if o.type != "MESH":
        bpy.data.objects.remove(o)
# apply the import transform so the data is in object space = world space
bpy.context.view_layer.objects.active = hi
hi.select_set(True)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mat = hi.active_material

# ---------------------------------------------------------------- low poly
low = hi.copy()
low.data = hi.data.copy()
low.name = "low"
bpy.context.collection.objects.link(low)
bpy.ops.object.select_all(action="DESELECT")
low.select_set(True)
bpy.context.view_layer.objects.active = low
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.remove_doubles(threshold=1e-5)
bpy.ops.object.mode_set(mode="OBJECT")
n0 = sum(len(p.vertices) - 2 for p in low.data.polygons)
m = low.modifiers.new("dec", "DECIMATE")
m.decimate_type = "COLLAPSE"
m.ratio = min(1.0, BUDGET / n0)
m.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier="dec")
# drop Meshy's UVs from the low poly; ours are made below
while low.data.uv_layers:
    low.data.uv_layers.remove(low.data.uv_layers[0])
low.data.uv_layers.new(name="UVMap")
n1 = sum(len(p.vertices) - 2 for p in low.data.polygons)

# split a pair by the side of each loose part (centroid x)
objs = [low]
if PAIR:
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bm.verts.ensure_lookup_table()
    # loose parts
    seen = set()
    side = {}
    for v in bm.verts:
        if v.index in seen:
            continue
        stack = [v]
        part = []
        seen.add(v.index)
        while stack:
            x = stack.pop()
            part.append(x)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen:
                    seen.add(y.index)
                    stack.append(y)
        cx = sum(p.co.x for p in part) / len(part)
        for p in part:
            side[p.index] = cx
    bm.free()
    # split by faces whose vertices' parts lie on +x (bmesh, no selection-mode guesswork)
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bm.verts.ensure_lookup_table()
    pos = bmesh.new()
    neg = bmesh.new()
    mp = {}
    mn = {}
    for f in bm.faces:
        tgt, m_ = (pos, mp) if side[f.verts[0].index] > 0 else (neg, mn)
        vs = []
        for v in f.verts:
            if v.index not in m_:
                m_[v.index] = tgt.verts.new(v.co)
            vs.append(m_[v.index])
        tgt.faces.new(vs)
    bm.free()
    objs = []
    for nm, b in (("low_xneg", neg), ("low_xpos", pos)):
        me = bpy.data.meshes.new(nm)
        b.to_mesh(me)
        b.free()
        ob = bpy.data.objects.new(nm, me)
        bpy.context.collection.objects.link(ob)
        objs.append(ob)
    bpy.data.objects.remove(low)
    print("PAIR split", [len(o.data.polygons) for o in objs])

# UVs: one shared atlas for all low objects, charted and packed by xatlas (system Python). Blender's smart project cut the
# decimated Meshy surface into thousands of tiny islands (27-38% coverage, vertex count doubled) - 2026-12-06 helmet test.
import subprocess  # noqa: E402

import numpy as np  # noqa: E402

arr = {"n": len(objs)}
for i, o in enumerate(objs):
    me = o.data
    v = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    f = np.zeros(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", f)
    arr["v%d" % i] = v.reshape(-1, 3)
    arr["f%d" % i] = f.reshape(-1, 3)
np.savez(os.path.join(D, "xa_in.npz"), **arr)
r = subprocess.run(["py", "-3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "xatlas_uv.py"),
                    os.path.join(D, "xa_in.npz"), os.path.join(D, "xa_out.npz"), str(PX)], capture_output=True, text=True)
print(r.stdout, r.stderr)
if r.returncode:
    raise SystemExit("xatlas failed")
xa = np.load(os.path.join(D, "xa_out.npz"))
for i, o in enumerate(objs):
    V = arr["v%d" % i][xa["vmap%d" % i]]
    F = xa["f%d" % i]
    UV = xa["uv%d" % i]
    me = bpy.data.meshes.new(o.name)
    me.from_pydata([tuple(x) for x in V], [], [tuple(int(k) for k in t) for t in F])
    uvl = me.uv_layers.new(name="UVMap")
    lv = np.zeros(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", lv)
    uvl.data.foreach_set("uv", UV[lv].astype(np.float32).ravel())
    # weld the seam copies back together: UVs live per loop, so the seams stay in the UVs while the surface (and its
    # smooth normals, which the tangent-space bake and the game must share) is continuous
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    o.data = me
    nv = len(me.vertices)
    Vw = np.zeros(nv * 3, np.float32)
    me.vertices.foreach_get("co", Vw)
    Fw = np.zeros(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", Fw)
    LUV = np.zeros(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", LUV)
    np.savez(os.path.join(D, "low_%s.npz" % o.name), v=Vw.reshape(-1, 3), f=Fw.reshape(-1, 3), luv=LUV.reshape(-1, 3, 2))

# ---------------------------------------------------------------- bake setup
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 1
sc.render.bake.use_selected_to_active = True
sc.render.bake.use_cage = False
dims = list(hi.dimensions)
sc.render.bake.cage_extrusion = 0.012 * max(dims)
sc.render.bake.max_ray_distance = 0.03 * max(dims)
sc.render.bake.margin = 8

nt = mat.node_tree
bsdf = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"][0]
out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
imgs = [n for n in nt.nodes if n.type == "TEX_IMAGE"]
basecol = [n for n in imgs if any(l.to_socket.name == "Base Color" for l in n.outputs[0].links)][0]
orm = [n for n in imgs if any(l.to_node.type == "SEPARATE_COLOR" for l in n.outputs[0].links)][0]
sep = nt.nodes.new("ShaderNodeSeparateColor")
nt.links.new(orm.outputs[0], sep.inputs[0])
emit = nt.nodes.new("ShaderNodeEmission")

# target images on the low objects' material
lowmat = bpy.data.materials.new("lowbake")
lowmat.use_nodes = True
tgt = lowmat.node_tree.nodes.new("ShaderNodeTexImage")
for o in objs:
    o.data.materials.clear()
    o.data.materials.append(lowmat)
lowmat.node_tree.nodes.active = tgt


def bake(name, kind, colorspace, src=None):
    img = bpy.data.images.new(name, PX, PX, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    tgt.image = img
    if src is not None:
        nt.links.new(src, emit.inputs["Color"])
        nt.links.new(emit.outputs[0], out.inputs["Surface"])
    else:
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bpy.ops.object.select_all(action="DESELECT")
    hi.select_set(True)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        # one bake per active object, same image (the second fills its own islands)
        for o in objs:
            bpy.context.view_layer.objects.active = o
            for x in objs:
                x.select_set(x is o)
            hi.select_set(True)
            bpy.ops.object.bake(type=kind, save_mode="INTERNAL", use_clear=(o is objs[0]))
    else:
        bpy.ops.object.bake(type=kind, save_mode="INTERNAL", use_clear=True)
    img.filepath_raw = os.path.join(D, name + ".png")
    img.file_format = "PNG"
    img.save()
    print("BAKED", name)


bake("albedo", "EMIT", "sRGB", basecol.outputs[0])
bake("rough", "EMIT", "Non-Color", sep.outputs["Green"])
bake("metal", "EMIT", "Non-Color", sep.outputs["Blue"])
sc.render.bake.normal_space = "TANGENT"
bake("normal", "NORMAL", "Non-Color")
sc.cycles.samples = 64
bake("ao", "AO", "Non-Color")

# save the low poly scene (high removed to keep it small)
bpy.data.objects.remove(hi)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(D, "low.blend"))
st = dict(piece=PIECE, source=os.path.basename(GLB), tris_source=n0, tris_low=n1,
          objects={o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs},
          dims=list(dims), px=PX)
json.dump(st, open(os.path.join(D, "stats.json"), "w"), indent=1)
print("STAGEA", json.dumps(st))
