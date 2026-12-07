import math
import sys

import bmesh
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=argv[0])
objs = [o for o in bpy.data.objects if o.type == "MESH"]
for ang in (66, 80, 89):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(ang), island_margin=0.003, area_weight=0.0)
    bpy.ops.uv.pack_islands(margin=0.003, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    tot_split = 0
    area = 0
    for o in objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        uv = bm.loops.layers.uv.active
        keys = set()
        for f in bm.faces:
            for l in f.loops:
                keys.add((l.vert.index, round(l[uv].uv.x, 5), round(l[uv].uv.y, 5)))
            co = [l[uv].uv for l in f.loops]
            area += abs((co[1].x - co[0].x) * (co[2].y - co[0].y) - (co[2].x - co[0].x) * (co[1].y - co[0].y)) / 2
        tot_split += len(keys) - len(bm.verts)
        bm.free()
    print("UVTEST angle", ang, "extra verts", tot_split, "coverage %.3f" % area)
