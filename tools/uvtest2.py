"""Measure: Meshy's own UVs kept through collapse decimation, with seam vertices locked or not."""
import sys

import bmesh
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, BUDGET = argv[0], int(argv[1])


def measure(o, tag):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    uv = bm.loops.layers.uv.active
    keys = set()
    big = 0
    loose = 0
    for f in bm.faces:
        us = [l[uv].uv.copy() for l in f.loops]
        for l in f.loops:
            keys.add((l.vert.index, round(l[uv].uv.x, 5), round(l[uv].uv.y, 5)))
        span = max(max(abs(a.x - b.x), abs(a.y - b.y)) for a in us for b in us)
        if span > 0.05:
            big += 1
    # loose parts
    seen = set()
    for v in bm.verts:
        if v.index in seen:
            continue
        loose += 1
        st = [v]
        seen.add(v.index)
        while st:
            x = st.pop()
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen:
                    seen.add(y.index)
                    st.append(y)
    print("UVTEST2 %s verts %d faces %d uvverts %d faces_spanning>0.05 %d loose %d" % (tag, len(bm.verts), len(bm.faces), len(keys), big, loose))
    bm.free()


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
hi = [o for o in bpy.data.objects if o.type == "MESH"][0]
measure(hi, "high")
for lock in (False, True):
    lo = hi.copy()
    lo.data = hi.data.copy()
    bpy.context.collection.objects.link(lo)
    if lock:
        bm = bmesh.new()
        bm.from_mesh(lo.data)
        uv = bm.loops.layers.uv.active
        seam = set()
        for e in bm.edges:
            if len(e.link_faces) != 2:
                seam.update(v.index for v in e.verts)
                continue
            f1, f2 = e.link_faces
            for v in e.verts:
                a = [l[uv].uv for l in f1.loops if l.vert == v][0]
                b = [l[uv].uv for l in f2.loops if l.vert == v][0]
                if (a - b).length > 1e-5:
                    seam.add(v.index)
        bm.free()
        vg = lo.vertex_groups.new(name="keep")
        allv = set(range(len(lo.data.vertices)))
        vg.add(list(allv - seam), 1.0, "REPLACE")
        print("UVTEST2 seam verts", len(seam))
    m = lo.modifiers.new("dec", "DECIMATE")
    m.ratio = BUDGET / len(lo.data.polygons)
    m.use_collapse_triangulate = True
    if lock:
        m.vertex_group = "keep"
        m.vertex_group_factor = 1000
    bpy.context.view_layer.objects.active = lo
    bpy.ops.object.modifier_apply(modifier="dec")
    measure(lo, "lock" if lock else "free")
