r"""The two reference bodies the armour is fitted to, read from the Njordlinger instance (read-only, never shipped as-is).

HIMBO (male)  - reference: HIMBO's "HIMBO Ref - Merged Body (Vanilla Flat)" (body + hands + feet, ConversionSets\HIMBO Ref.osp)
               body shape for the cuirass: HIMBO Body\Vanilla\Vanilla Nude.nif ("HIMBO - Body")
               head: HIMBO Res\Head\HeadNord.nif (helmet fit only)
CBBE 3BA (female) - reference: "CBBE 3BA Ref" (RefTemplates\CBBE 3BA\CBBE 3BA Reference.osp)
               body shape for the cuirass: SE 3BBB Amazing\SE 3BBB Body Amazing v2.nif ("3BA")

load(name) -> dict with V (n,3), T (m,3), N (vertex normals), W (n, nbones) dense weights, bones (names), s2b {bone:
TransformBuf}, nodes {bone: global xform as 4x4}, sliders [(attrib dict, dense diff (n,3))], body_shape {...}.
Cached as a pickle beside this file's work folder.
"""
import os
import pickle
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nifly import NifFile  # noqa: E402

NJ = os.environ.get("YSG_MODS", r"D:\modlists\Njordlinger\mods")   # an MO2 mods folder holding HIMBO and CBBE 3BA
HIMBO = os.path.join(NJ, "Highly Improved Male Body Overhaul (HIMBO)", "CalienteTools", "BodySlide")
CBBE = os.path.join(NJ, "CBBE 3BA", "CalienteTools", "BodySlide")
CACHE = os.path.join(os.environ.get("YSG_WORK", os.path.join(HERE, "..", "_work")), "bodies")

SPEC = {
    "himbo": dict(root=HIMBO, osp=os.path.join("ConversionSets", "HIMBO Ref.osp"), set="HIMBO Ref - Merged Body (Vanilla Flat)",
                  body=os.path.join("ShapeData", "HIMBO Body", "Vanilla", "Vanilla Nude.nif"), body_shape="HIMBO - Body",
                  head=os.path.join("ShapeData", "HIMBO Res", "Head", "HeadNord.nif")),
    "cbbe": dict(root=CBBE, osp=os.path.join("RefTemplates", "CBBE 3BA", "CBBE 3BA Reference.osp"), set="CBBE 3BA Ref",
                 body=os.path.join("ShapeData", "SE 3BBB Amazing", "SE 3BBB Body Amazing v2.nif"), body_shape="3BA",
                 head=None),
}


def read_osd(p):
    import struct
    b = open(p, "rb").read()
    if b[:4] != b"\x00DSO":
        raise SystemExit("%s is not an .osd" % p)
    _, n = struct.unpack_from("<II", b, 4)
    q = 12
    D = {}
    for _ in range(n):
        L = b[q]
        name = b[q + 1:q + 1 + L].decode("latin-1")
        q += 1 + L
        k = struct.unpack_from("<H", b, q)[0]
        q += 2
        arr = np.frombuffer(b, dtype=np.dtype([("i", "<u2"), ("v", "<f4", 3)]), count=k, offset=q)
        q += 14 * k
        D[name] = (arr["i"].astype(np.int64), arr["v"].astype(np.float64))
    return D


def vertex_normals(V, T):
    N = np.zeros_like(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for j in range(3):
        np.add.at(N, T[:, j], fn)
    L = np.linalg.norm(N, axis=1, keepdims=True)
    L[L == 0] = 1
    return N / L


def xf_to_mat(t):
    M = np.eye(4)
    M[:3, :3] = np.array(t.rotation, np.float64).reshape(3, 3) if not hasattr(t.rotation, "__len__") or len(t.rotation) != 3 \
        else np.array([list(r) for r in t.rotation], np.float64)
    M[:3, :3] *= t.scale
    M[:3, 3] = list(t.translation)
    return M


def shape_data(path, shape_name=None):
    nf = NifFile(path)
    s = [x for x in nf.shapes if shape_name is None or x.name == shape_name][0]
    V = np.array(s.verts, np.float64)
    T = np.array(s.tris, np.int64)
    UV = np.array(s.uvs, np.float64)
    bones = list(s.bone_names)
    W = np.zeros((len(V), len(bones)))
    for b, lst in s.bone_weights.items():
        j = bones.index(b)
        for vi, w in lst:
            W[vi, j] = w
    s2b = {b: s.get_shape_skin_to_bone(b) for b in bones}
    nodes = {}
    for b in bones:
        n = nf.nodes.get(b)
        if n is not None:
            nodes[b] = n.global_transform
    parts = [p.id for p in s.partitions]
    ptris = list(s.partition_tris) if parts else []
    return dict(V=V, T=T, UV=UV, N=vertex_normals(V, T), W=W, bones=bones, s2b=s2b, nodes=nodes, name=s.name,
                partitions=parts, partition_tris=ptris)


def load(name):
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, name + ".pkl")
    if os.path.isfile(cp):
        return pickle.load(open(cp, "rb"))
    sp = SPEC[name]
    root = sp["root"]
    tree = ET.parse(os.path.join(root, sp["osp"]))
    ss = [s for s in tree.getroot().iter("SliderSet") if s.get("name") == sp["set"]][0]
    sd = os.path.join(root, "ShapeData", ss.findtext("DataFolder"))
    ref = shape_data(os.path.join(sd, ss.findtext("SourceFile")))
    osd = read_osd(os.path.join(sd, os.path.splitext(ss.findtext("SourceFile"))[0] + ".osd"))
    sliders = []
    for sl in ss.findall("Slider"):
        if sl.get("uv") == "true" or sl.get("zap") == "true":
            continue
        d = sl.find("Data")
        if d is None:
            continue
        ent = osd.get(d.text.split("\\")[-1])
        D = np.zeros((len(ref["V"]), 3))
        if ent is not None:
            D[ent[0]] = ent[1]
        sliders.append((dict(sl.attrib), D))
    ref["sliders"] = sliders
    ref["body"] = shape_data(os.path.join(root, sp["body"]), sp["body_shape"])
    ref["head"] = shape_data(os.path.join(root, sp["head"])) if sp["head"] else None
    # serialisable copies of the transforms (pynifly buffers do not pickle)
    for d in (ref, ref["body"], ref["head"]):
        if d is None:
            continue
        d["s2b"] = {b: _xf(t) for b, t in d["s2b"].items()}
        d["nodes"] = {b: _xf(t) for b, t in d["nodes"].items()}
    pickle.dump(ref, open(cp, "wb"))
    return ref


def _xf(t):
    rot = np.array([[t.rotation[i][j] for j in range(3)] for i in range(3)], np.float64)
    return dict(rot=rot, trans=np.array(list(t.translation), np.float64), scale=float(t.scale))


if __name__ == "__main__":
    for nm in sys.argv[1:] or ["himbo", "cbbe"]:
        r = load(nm)
        print(nm, len(r["V"]), "sliders", len(r["sliders"]), "body", r["body"]["name"], len(r["body"]["V"]),
              "bones", len(r["bones"]), "head", None if r["head"] is None else len(r["head"]["V"]))
        print("  body bones", len(r["body"]["bones"]), "parts", set(r["body"]["partitions"]))
        print("  sliders", [a["name"] for a, _ in r["sliders"]][:60])
