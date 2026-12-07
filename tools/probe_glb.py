import bpy, sys, os, json
src = sys.argv[sys.argv.index("--")+1]
out = {}
for f in sorted(os.listdir(src)):
    if not f.endswith(".glb"): continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(src, f))
    info = []
    for o in bpy.data.objects:
        if o.type != 'MESH': continue
        me = o.data
        bb = [o.matrix_world @ __import__('mathutils').Vector(c) for c in o.bound_box]
        mn = [min(v[i] for v in bb) for i in range(3)]; mx = [max(v[i] for v in bb) for i in range(3)]
        mats = []
        for m in me.materials:
            imgs = []
            if m and m.use_nodes:
                for n in m.node_tree.nodes:
                    if n.type == 'TEX_IMAGE' and n.image:
                        imgs.append((n.image.name, list(n.image.size), [l.to_node.name+"."+l.to_socket.name for l in n.outputs[0].links]))
            mats.append((m.name if m else None, imgs))
        info.append(dict(name=o.name, verts=len(me.vertices), tris=sum(len(p.vertices)-2 for p in me.polygons), uv=[u.name for u in me.uv_layers], bbmin=mn, bbmax=mx, mats=mats))
    out[f] = info
print("JSON" + json.dumps(out))
