r"""Stage C: write the game meshes and the BodySlide projects from the stage B fits.

py -3 export_nif.py <out_root> [piece ...]

For each body (HIMBO = male "m", CBBE 3BA = female "f") and each piece, from work\standalone\fit\<body>\<piece>_<side>.npz:
  <out_root>\std\meshes\armor\ArmorOfYsgramor\<m|f>\<piece>_0.nif / _1.nif   game meshes, standard shader
  <out_root>\std\meshes\armor\ArmorOfYsgramor\<piece>_go.nif                 ground mesh (unskinned, male fit)
  <out_root>\std\CalienteTools\BodySlide\...                                  BodySlide project (base NIF + OSD + OSP + group)
The PBR variant (<out_root>\pbr\...) is the same files with every armour shader swapped for the plain TruePBR block
(pbr_convert.py). The cuirass carries the body shape (the body's own mesh, weights and skin shader, as vanilla does).

Slider data: every slider of the body's reference set is moved onto the armour by an inverse-distance blend of the 10
nearest reference vertices (Outfit Studio's conform), with no search radius so far parts (cloak hem, pauldron rims)
follow the nearest body part instead of tearing loose. _0/_1 = base + the preset's slider values at weight 0 / 1
(HIMBO "HIMBO Default"; CBBE 3BA "- Zeroed Sliders -", i.e. the set defaults), invert honoured, as BodySlide builds.
"""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

import bodies
import cloak_smp
import common as C
from nifly import NifFile, P

PIECES = ["helmet", "cuirass", "gauntlets", "boots", "pauldrons", "cloak"]
BODY_DIR = {"himbo": "m", "cbbe": "f"}
BODY_LABEL = {"himbo": "HIMBO", "cbbe": "CBBE 3BA"}
BODY_GROUPS = {"himbo": ["HIMBO"], "cbbe": ["CBBE", "3BA", "CBBE 3BA"]}
PRESET = {"himbo": ("HIMBO.xml", "HIMBO Default"), "cbbe": (None, "- Zeroed Sliders -")}
HIMBO_PRESETS = os.path.join(bodies.HIMBO, "SliderPresets", "HIMBO.xml")
MESH_REL = r"armor\ArmorOfYsgramor"
TEX_REL = r"textures\armor\ArmorOfYsgramor"
SHAPE = {"helmet": "Ysgramor Helmet", "cuirass": "Ysgramor Cuirass", "gauntlets": "Ysgramor Gauntlet",
         "boots": "Ysgramor Boot", "pauldrons": "Ysgramor Pauldron", "cloak": "Ysgramor Cloak"}
SIDE = {"R": " R", "L": " L", "C": "", "U": " Undersuit", "S": " Straps", "B": " Brooches"}
ENV_MAP = r"textures\cubemaps\Chitin_e_ebony.dds"
K_BLEND = 10


def fail(msg):
    raise SystemExit("export_nif: " + msg)


# ------------------------------------------------------------------ transforms
def tbuf(rot, trans, scale=1.0):
    t = P.TransformBuf()
    t.store(list(trans), [list(r) for r in rot], [scale] * 3)
    return t


def node_xf(ref, bone):
    for d in (ref, ref.get("body"), ref.get("head")):
        if d is not None and bone in d["nodes"]:
            return d["nodes"][bone]
    if bone in EXTRA_BONES:
        return EXTRA_BONES[bone]
    fail("no transform for bone %s" % bone)


ROOT_BONE = "NPC Root [Root]"
EXTRA_BONES = {ROOT_BONE: dict(rot=np.eye(3), trans=np.zeros(3), scale=1.0)}
BONE_PARENT = {}
SMP_XML = r"SKSE\Plugins\hdtSkinnedMeshConfigs\ArmorOfYsgramor\cloak.xml"


def set_cape_bones(ref, bones):
    """cape bones: world-aligned frames at their rest positions, parented in the NIF (FSMP attaches them under their
    parent's skeleton node)"""
    for name, p, parent, _ in bones:
        EXTRA_BONES[name] = dict(rot=np.eye(3), trans=np.asarray(p, float), scale=1.0)
        BONE_PARENT[name] = parent
    ref["_cape"] = bones


# ------------------------------------------------------------------ geometry helpers
def split_uv_seams(V, F, luv):
    """welded verts + per-corner UVs -> split verts (one per (vertex, uv)), per-vertex uv, new faces, map to welded"""
    corner_v = F.reshape(-1)
    corner_uv = np.round(luv.reshape(-1, 2), 6)
    keys = np.concatenate([corner_v[:, None].astype(np.float64), corner_uv], 1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    src = uniq[:, 0].astype(np.int64)
    uv = uniq[:, 1:]
    return src, uv, inv.reshape(-1, 3)


def vnormals(V, F):
    return bodies.vertex_normals(V, F)


class Blend:
    def __init__(self, ref_pts, q, k=K_BLEND):
        d, i = cKDTree(ref_pts).query(q, k=k)
        w = 1.0 / (d * d + 1e-4)
        self.i, self.w = i, w / w.sum(1, keepdims=True)

    def __call__(self, vals):
        return np.einsum("nk,nkc->nc", self.w, vals[self.i])


# ------------------------------------------------------------------ presets
def preset_values(body, ref, big):
    vals = {}
    for a, _ in ref["sliders"]:
        vals[a["name"]] = float(a.get("big" if big else "small", 0) or 0)
    fname, pname = PRESET[body]
    if fname:
        tree = ET.parse(HIMBO_PRESETS)
        p = [x for x in tree.getroot().iter("Preset") if x.get("name") == pname][0]
        for s in p.iter("SetSlider"):
            if s.get("size") == ("big" if big else "small"):
                vals[s.get("name")] = float(s.get("value"))
    return vals


def morph(base, diffs, attribs, vals):
    X = base.copy()
    for a, D in zip(attribs, diffs):
        v = vals.get(a["name"], 0.0) / 100.0
        if a.get("invert") == "true":
            v = 1.0 - v
        if v and D is not None:
            X = X + D * v
    return X


# ------------------------------------------------------------------ shapes of one piece
def piece_shapes(piece, body, ref):
    """[(shape name, dict(V, F, UV, N, wi, ww, names, part, diffs list aligned to ref sliders or None, kind))]"""
    fd = os.path.join(C.FIT, body)
    out = []
    for sd in C.SIDES:
        p = os.path.join(fd, "%s_%s.npz" % (piece, sd))
        if not os.path.isfile(p):
            continue
        z = np.load(p)
        V, F, luv = z["v"].astype(np.float64), z["f"].astype(np.int64), z["luv"]
        src, uv, F2 = split_uv_seams(V, F, luv)
        Vs = V[src]
        N = vnormals(V, F)[src]
        diffs = None
        if piece != "helmet":
            bl = Blend(ref["V"], V)
            diffs = [bl(D)[src] for _, D in ref["sliders"]]
        wi, ww, names = z["wi"], z["ww"], [str(x) for x in z["names"]]
        if piece == "cloak" and sd == "C":           # only the cape hangs from the physics bones
            bones, wi, ww, names = cloak_smp.rig(V, F, ref, wi, ww, names)
            set_cape_bones(ref, bones)
        out.append((SHAPE[piece] + SIDE[sd], dict(V=Vs, F=F2, UV=uv, N=N, wi=wi[src], ww=ww[src],
                                                   names=names, part=z["part"],
                                                   diffs=diffs, kind="armour", tex=C.tex_of(piece, sd))))
    if piece == "cloak":
        arm = [np.load(os.path.join(fd, f))["v"].astype(np.float64) for f in sorted(os.listdir(fd))
               if f.split("_")[0] in ("cuirass", "pauldrons", "boots") and f.endswith(".npz")]
        if not arm:
            fail("the cloak's collision body needs the cuirass, pauldron and greave fits on %s" % body)
        out.append(("VirtualBody", cloak_smp.proxy(ref, armour=np.concatenate(arm))))
        g = cloak_smp.GROUND
        out.append(("VirtualGround", dict(V=g["V"], F=g["F"], UV=np.zeros((4, 2)), N=np.tile([0, 0, 1.0], (4, 1)),
                                          wi=np.zeros((4, 4), int), ww=np.tile([1.0, 0, 0, 0], (4, 1)),
                                          names=[ROOT_BONE], part=np.full(2, 46),
                                          diffs=[np.zeros((4, 3)) for _ in ref["sliders"]], kind="proxy")))
    if not out:
        fail("no fit for %s on %s - run fit_all.py first" % (piece, body))
    if piece == "cuirass":
        B = ref["body"]
        d, i = cKDTree(ref["V"]).query(B["V"])
        if d.max() > 0.5:
            fail("the %s body shape does not lie on its reference (max %.2f)" % (body, d.max()))
        # the skin under the undersuit is never seen: those body triangles are left out (no depth fighting 0.25 under
        # the leather). A body vertex counts as covered when its reference vertex is INSIDE the undersuit (every
        # reference triangle round it is in the undersuit), so the cut edge stays under the leather.
        T, keep_t = B["T"], np.ones(len(B["T"]), bool)
        up = os.path.join(fd, "cuirass_U.npz")
        if os.path.isfile(up):
            cov = np.zeros(len(ref["V"]), bool)
            cov[np.load(up)["src"]] = True
            bad = np.zeros(len(ref["V"]), bool)
            RT = ref["T"]
            for j in range(3):
                bad[RT[~cov[RT].all(1), j]] = True
            inner = cov & ~bad
            keep_t = ~inner[i][T].all(1)
        nb = len(B["bones"])
        order = np.argsort(-B["W"], axis=1)[:, :4]
        ww = np.take_along_axis(B["W"], order, 1)
        ww /= np.maximum(ww.sum(1, keepdims=True), 1e-9)
        ptris = np.asarray(B["partition_tris"])
        out.append((B["name"], dict(V=B["V"], F=T[keep_t], UV=B["UV"], N=B["N"], wi=order, ww=ww, names=B["bones"],
                                    part=None, parts_src=(B["partitions"], ptris[keep_t] if len(ptris) else ptris),
                                    diffs=[D[i] for _, D in ref["sliders"]], kind="body")))
        if nb == 0:
            fail("body has no bones")
    return out


# ------------------------------------------------------------------ NIF writing
_body_shader_cache = {}


def body_shader(body):
    """shader properties + textures of the body's own in-game mesh"""
    if body not in _body_shader_cache:
        sp = bodies.SPEC[body]
        nf = NifFile(os.path.join(sp["root"], sp["body"]))
        s = [x for x in nf.shapes if x.name == sp["body_shape"]][0]
        props = P.NiShaderBuf()
        import ctypes
        ctypes.memmove(ctypes.byref(props), ctypes.byref(s.shader.properties), ctypes.sizeof(props))
        tex = dict(s.shader.textures)
        _body_shader_cache[body] = (props, tex, nf)
    return _body_shader_cache[body]


def set_armour_shader(sh, piece, double_sided):
    """piece: the texture set's name (the piece's own, or undersuit / brooch)"""
    pr = sh.shader.properties
    pr.Shader_Type = 1                      # EnvironmentMap, as vanilla ebony
    pr.Shader_Flags_1 = 0x82400383           # vanilla ebony armour: Specular, Skinned, Env_Mapping, ZBuffer, Remappable...
    pr.Shader_Flags_2 = 0x00008001 | (0x10 if double_sided else 0)
    pr.Glossiness = 30.0
    pr.Spec_Str = 1.0
    pr.Spec_Color = P.VECTOR3(0.75, 0.78, 0.9) if hasattr(P, "VECTOR3") else pr.Spec_Color
    pr.Env_Map_Scale = 1.0
    pr.Alpha = 1.0
    pr.UV_Scale_U = pr.UV_Scale_V = 1.0
    sh.set_texture("Diffuse", r"%s\%s.dds" % (TEX_REL, piece))
    sh.set_texture("Normal", r"%s\%s_n.dds" % (TEX_REL, piece))
    sh.set_texture("EnvMap", ENV_MAP)
    sh.set_texture("EnvMask", r"%s\%s_m.dds" % (TEX_REL, piece))
    sh.save_shader_attributes()


def set_body_shader(sh, body):
    import ctypes
    props, tex, _ = body_shader(body)
    ctypes.memmove(ctypes.byref(sh.shader.properties), ctypes.byref(props), ctypes.sizeof(props))
    sh.shader.properties.textureSetID = P.NODEID_NONE if hasattr(P, "NODEID_NONE") else 0xFFFFFFFF
    for slot, path in tex.items():
        if path and slot != "RootMaterialPath":
            sh.set_texture(slot, path)
    sh.save_shader_attributes()


def write_nif(path, shapes, ref, piece, X_of, skinned=True):
    """shapes: piece_shapes output; X_of(shape dict) -> vertex positions to write"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nf = NifFile()
    nf.initialize("SKYRIMSE", path)
    for name, d in shapes:
        X = X_of(d)
        N = d["N"] if X is d["V"] else vnormals_split(X, d)
        uvs = [(float(u), float(1.0 - v)) for u, v in d["UV"]] if d["kind"] == "armour" else [(float(u), float(v)) for u, v in d["UV"]]
        sh = nf.createShapeFromData(name, [tuple(map(float, x)) for x in X], [tuple(map(int, t)) for t in d["F"]],
                                    uvs, [tuple(map(float, x)) for x in N])
        if d["kind"] == "body":
            set_body_shader(sh, ref["_body"])
        elif d["kind"] == "armour":
            set_armour_shader(sh, d.get("tex", piece), double_sided=piece in ("cloak",))
        else:
            # kind "proxy": no shader at all - an SMP collision shape that never draws (as the Sons of Skyrim cape's);
            # the shader link pynifly makes is cut after saving (unlink_proxy_shaders)
            pass
        if not skinned:
            continue
        sh.skin()
        sh.transform = tbuf(np.eye(3), [0, 0, 0])
        sh.set_global_to_skin(tbuf(np.eye(3), [0, 0, 0]))
        used = set(int(x) for x, w in zip(d["wi"].ravel(), d["ww"].ravel()) if w > 1e-4)
        for j in list(used):                       # a parented bone needs its parent chain in the file first
            b = d["names"][j]
            while b in BONE_PARENT:
                b = BONE_PARENT[b]
                if b in d["names"]:
                    used.add(d["names"].index(b))
        used = sorted(used, key=lambda j: (d["names"][j] in BONE_PARENT, d["names"][j]))
        names = [d["names"][j] for j in used]
        for b in names:
            n = node_xf(ref, b)
            if b in BONE_PARENT:
                pn = node_xf(ref, BONE_PARENT[b])
                Rp = np.asarray(pn["rot"])
                lrot = Rp.T @ np.asarray(n["rot"])
                ltr = Rp.T @ (np.asarray(n["trans"]) - np.asarray(pn["trans"])) / pn["scale"]
                sh.add_bone(b, tbuf(lrot, ltr, n["scale"] / pn["scale"]), BONE_PARENT[b])
            else:
                sh.add_bone(b, tbuf(n["rot"], n["trans"], n["scale"]))
        for b, j in zip(names, used):
            n = node_xf(ref, b)
            R = np.asarray(n["rot"])
            sh.set_skin_to_bone_xform(b, tbuf(R.T, -R.T @ np.asarray(n["trans"]) / n["scale"], 1.0 / n["scale"]))
            m = (d["wi"] == j) & (d["ww"] > 1e-4)
            vi, ki = np.nonzero(m)
            sh.setShapeWeights(b, [(int(v), float(d["ww"][v, k])) for v, k in zip(vi, ki)])
        if d["kind"] == "body":
            ids, ptris = d["parts_src"]
            parts = [P.SkyPartition(part_id=int(p), namedict=nf.dict) for p in ids]
            sh.set_partitions(parts, [int(x) for x in ptris])
        else:
            pid = int(d["part"][0])
            sh.set_partitions([P.SkyPartition(part_id=pid, namedict=nf.dict)], [0] * len(d["F"]))
    if skinned and any(d["kind"] == "proxy" for _, d in shapes):
        P.NiStringExtraData.New(nf, name="HDT Skinned Mesh Physics Object", string_value=SMP_XML, parent=nf.root)
    nf.save()
    proxies = [n for n, d in shapes if d["kind"] == "proxy"]
    if proxies:
        unlink_proxy_shaders(path, proxies)
    return path


def unlink_proxy_shaders(path, names):
    import niflib
    n = niflib.Nif(path)
    done = 0
    for b, t in enumerate(n.btypes):
        if t == "BSTriShape" and n.name(b) in names:
            refs, _ = n.ref_offsets(b)
            shader_off = refs[-2]
            import struct
            struct.pack_into("<i", n.blocks[b], shader_off, -1)
            done += 1
    if done != len(names):
        fail("%s: unlinked %d of %d proxy shaders" % (path, done, len(names)))
    n.save(path)


HSF = 69.99125   # Skyrim havok scale


def write_go(path, shapes, piece):
    """ground model laid out as the vanilla ones (armor\\nordplate\\cuirass_go.nif): the BSFadeNode ROOT '<Piece>GO'
    carries the bhkCollisionObject (box rigid body, CLUTTER) and the unskinned armour shapes are its direct children,
    recentred so the piece lies about the origin. 1.0.0 hung the collision on a child NiNode under the root; in game
    the dropped cuirass and cloak then stayed in the air where they were dropped (test 2026-12-06, frame 21) - the
    engine moves a dropped reference by the ROOT's rigid body."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    allv = np.concatenate([d["V"] for _, d in shapes])
    lo, hi = allv.min(0), allv.max(0)
    ctr = (lo + hi) / 2
    nf = NifFile()
    nf.initialize("SKYRIMSE", path, root_type="BSFadeNode", root_name=piece.capitalize() + "GO")
    node = nf.rootNode
    for name, d in shapes:
        X = d["V"] - ctr
        uvs = [(float(u), float(1.0 - v)) for u, v in d["UV"]]
        sh = nf.createShapeFromData(name, [tuple(map(float, x)) for x in X], [tuple(map(int, t)) for t in d["F"]],
                                    uvs, [tuple(map(float, x)) for x in d["N"]], parent=node)
        set_armour_shader(sh, d.get("tex", piece), double_sided=piece in ("cloak",))
        sh.shader.properties.Shader_Flags_1 &= ~0x2
        sh.save_shader_attributes()
    half = (hi - lo) / 2 / HSF
    bp = P.bhkBoxShapeProps()
    bp.bufType = P.PynBufferTypes.bhkBoxShapeBufType
    bp.bhkMaterial = 2229413539          # as the vanilla armour ground meshes
    bp.bhkRadius = 0.05
    bp.bhkDimensions[0], bp.bhkDimensions[1], bp.bhkDimensions[2] = [float(x) for x in half]
    box = nf.add_shape(bp)
    rb = P.bhkRigidBodyProps()
    rb.bufType = P.PynBufferTypes.bhkRigidBodyBufType
    rb.shapeID = box.id
    rb.collisionFilter_layer = rb.collisionFilterCopy_layer = 4      # CLUTTER
    rb.broadPhaseType = 1
    rb.worldObjCapFlags = 2147483648
    rb.collisionResponse = rb.collisionResponse2 = 1
    rb.processContactCallbackDelay = rb.processContactCallbackDelay2 = 65535
    rb.rotation[3] = 1.0
    mass = 15.0
    a, b, c = [float(2 * x) for x in half]
    inert = [mass * (b * b + c * c) / 12, mass * (a * a + c * c) / 12, mass * (a * a + b * b) / 12]
    for k, v in enumerate(inert):
        rb.inertiaMatrix[k * 5] = v
    rb.mass = mass
    rb.linearDamping, rb.angularDamping = 0.099609375, 0.0498046875
    rb.timeFactor = rb.gravityFactor = 1.0
    rb.friction, rb.restitution = 0.5, 0.4
    rb.maxLinearVelocity, rb.maxAngularVelocity = 104.4, 31.57
    rb.penetrationDepth = 0.15
    rb.motionSystem, rb.deactivatorType, rb.solverDeactivation, rb.qualityType = 3, 1, 2, 4
    rb.numShapeKeysInContactPointProps = 3
    col = node.add_collision(None, flags=129)
    col.add_body(rb)
    nf.save()
    return path


def vnormals_split(X, d):
    return bodies.vertex_normals(X, d["F"])


def write_osd(p, D):
    import struct
    out = bytearray(b"\x00DSO") + struct.pack("<II", 1, len(D))
    for name, (idx, vec) in D.items():
        e = name.encode("latin-1")
        if len(e) > 255 or len(idx) > 65535:
            fail("osd entry %s too large" % name)
        out += bytes([len(e)]) + e + struct.pack("<H", len(idx))
        rec = np.zeros(len(idx), dtype=np.dtype([("i", "<u2"), ("v", "<f4", 3)]))
        rec["i"] = idx
        rec["v"] = vec
        out += rec.tobytes()
    open(p, "wb").write(bytes(out))


def check_limits(shapes, piece, body):
    for name, d in shapes:
        if len(d["V"]) > 65535 or len(d["F"]) > 65535:
            fail("%s %s shape %s over the 65,535 limit (%d v, %d t)" % (body, piece, name, len(d["V"]), len(d["F"])))


def build(out_root, pieces):
    report = []
    for body in ("himbo", "cbbe"):
        ref = bodies.load(body)
        ref["_body"] = body
        attribs = [a for a, _ in ref["sliders"]]
        v0 = preset_values(body, ref, False)
        v1 = preset_values(body, ref, True)
        g = BODY_DIR[body]
        lab = BODY_LABEL[body]
        bs = os.path.join(out_root, "std", "CalienteTools", "BodySlide")
        sets_el = ET.Element("SliderSetInfo", version="1")
        members = []
        for piece in pieces:
            shapes = piece_shapes(piece, body, ref)
            check_limits(shapes, piece, body)
            md = os.path.join(out_root, "std", "meshes", MESH_REL, g)

            def X0(d):
                return d["V"] if d["diffs"] is None else morph(d["V"], d["diffs"], attribs, v0)

            def X1(d):
                return d["V"] if d["diffs"] is None else morph(d["V"], d["diffs"], attribs, v1)

            p0 = write_nif(os.path.join(md, piece + "_0.nif"), shapes, ref, piece, X0)
            p1 = write_nif(os.path.join(md, piece + "_1.nif"), shapes, ref, piece, X1)
            if body == "himbo":
                arm = [(n, d) for n, d in shapes if d["kind"] == "armour"]
                write_go(os.path.join(out_root, "std", "meshes", MESH_REL, piece + "_go.nif"), arm, piece)
            if piece == "cloak":
                xp = os.path.join(out_root, "core", SMP_XML)
                os.makedirs(os.path.dirname(xp), exist_ok=True)
                cloak_smp.write_xml(xp, ref["_cape"])
            ntri = sum(len(d["F"]) for _, d in shapes if d["kind"] == "armour")
            report.append("%s %s: %s tris (armour), shapes %s" % (lab, piece, ntri, [n for n, _ in shapes]))
            if piece == "helmet":
                continue
            # BodySlide project: base NIF (reference pose = slider zero), OSD of every slider with data
            nm = "Armor of Ysgramor - %s - %s" % ("HIMBO" if body == "himbo" else "CBBE", piece.capitalize())
            members.append(nm)
            sd = os.path.join(bs, "ShapeData", "Armor of Ysgramor", ("HIMBO" if body == "himbo" else "CBBE"), piece)
            write_nif(os.path.join(sd, piece + ".nif"), shapes, ref, piece, lambda d: d["V"])
            D = {}
            datas = {a["name"]: [] for a in attribs}
            for sname, d in shapes:
                for a, dd in zip(attribs, d["diffs"]):
                    nz = np.where(np.abs(dd).max(axis=1) > 1e-5)[0]
                    if len(nz) == 0:
                        continue
                    key = sname + a["name"]
                    D[key] = (nz, dd[nz])
                    datas[a["name"]].append((key, sname, piece + ".osd\\" + key))
            write_osd(os.path.join(sd, piece + ".osd"), D)
            ss = ET.SubElement(sets_el, "SliderSet", name=nm)
            ET.SubElement(ss, "DataFolder").text = os.path.join("Armor of Ysgramor", ("HIMBO" if body == "himbo" else "CBBE"), piece)
            ET.SubElement(ss, "SourceFile").text = piece + ".nif"
            ET.SubElement(ss, "OutputPath").text = os.path.join("meshes", MESH_REL, g)
            ET.SubElement(ss, "OutputFile", GenWeights="true").text = piece
            for sname, _ in shapes:
                ET.SubElement(ss, "Shape", target=sname).text = sname
            for a in attribs:
                if datas[a["name"]]:
                    sl = ET.SubElement(ss, "Slider", **a)
                    for key, tgt, txt in datas[a["name"]]:
                        ET.SubElement(sl, "Data", name=key, target=tgt, local="true").text = txt
        if members:
            os.makedirs(os.path.join(bs, "SliderSets"), exist_ok=True)
            ET.indent(sets_el, "    ")
            label = "Armor of Ysgramor - " + ("HIMBO" if body == "himbo" else "CBBE")
            ET.ElementTree(sets_el).write(os.path.join(bs, "SliderSets", label + ".osp"), encoding="utf-8", xml_declaration=True)
            gd = os.path.join(bs, "SliderGroups")
            os.makedirs(gd, exist_ok=True)
            ge = ET.Element("SliderGroups")
            for gname in [label] + BODY_GROUPS[body]:
                e = ET.SubElement(ge, "Group", name=gname)
                for m in members:
                    ET.SubElement(e, "Member", name=m)
            ET.indent(ge, "    ")
            ET.ElementTree(ge).write(os.path.join(gd, label + ".xml"), encoding="utf-8", xml_declaration=True)
    for r in report:
        print(r)
    return report


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2:] or PIECES)
