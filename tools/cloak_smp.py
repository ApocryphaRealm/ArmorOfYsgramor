r"""Faster HDT-SMP (FSMP) rig for the cloak, laid out like the Sons of Skyrim cape (a working cape config in the
modlist): chains of cape bones hanging from NPC Spine2 [Spn2]; the first row is kinematic (mass 0, follows the spine),
the rows below are dynamic and joined to the bone above by a generic constraint with world-aligned frames (swing about
x the most, sideways about y a little, twist about z least). Collision: the cloak itself (per-triangle) against a
coarse copy of the body ("VirtualBody", no shader so it never draws) skinned to the body bones, plus a ground plane.

rig(V, F, ref, wi, ww, names) -> (bones [(name, global pos, parent, kinematic)], new wi, ww, names)
proxy(ref) -> shape dict for "VirtualBody" (vertex clustering of the reference body's torso, hips, thighs, upper arms)
write_xml(path, bones)
"""
import numpy as np
from scipy.spatial import cKDTree

SPINE2 = "NPC Spine2 [Spn2]"
N_COLS = 5               # spread evenly over the cape's own width (angle round the body, 0 = straight behind)
N_ROWS = 5
TOP_DROP = 4.0            # first (kinematic) row this far below the cape's top edge
BLEND_DROP = (6.0, 1.5)   # spine weights above top - BLEND_DROP[1], cape weights below top - BLEND_DROP[0]
CENTRE = np.array([0.0, -2.0])


def bone_name(c, r):
    return "YsgCape %02d %d" % (c + 1, r + 1)


def theta(V):
    d = V[:, :2] - CENTRE
    return np.degrees(np.arctan2(d[:, 0], -d[:, 1]))


def rig(V, F, ref, wi, ww, names):
    """(owner, 2026-12-06 21:48) the cloak hangs from the upper back only, so the chains are spread over its own width
    (1.0.0 put two of the five round at the front of the chest, at +-110 degrees). The band above the first row keeps
    the body's spine weights, so the top edge rides the upper back with or without physics."""
    th0 = theta(V)
    top = V[:, 2].max()
    zb = V[:, 2].min() + 1.0
    TOP_Z = top - TOP_DROP
    BLEND = (top - BLEND_DROP[0], top - BLEND_DROP[1])
    rows = np.linspace(TOP_Z, zb, N_ROWS)
    # the cape narrows towards its top: a column is a FRACTION of the cape's angular width at each height, so the five
    # chains stay apart at the top row too (a fixed angle put two top bones within a unit of each other)
    zs = np.linspace(zb - 1.0, top, 40)
    ea, eb = [], []
    for z in zs:
        m = np.abs(V[:, 2] - z) < 2.5
        ea.append(np.percentile(th0[m], 3) if m.sum() > 5 else np.nan)
        eb.append(np.percentile(th0[m], 97) if m.sum() > 5 else np.nan)
    ea, eb = np.array(ea), np.array(eb)
    ok = ~np.isnan(ea)
    ea, eb = np.interp(zs, zs[ok], ea[ok]), np.interp(zs, zs[ok], eb[ok])
    a_z, b_z = np.interp(V[:, 2], zs, ea), np.interp(V[:, 2], zs, eb)
    th = (th0 - a_z) / np.maximum(b_z - a_z, 1e-6)           # 0 .. 1 across the cape
    COLS = list(np.linspace(0.08, 0.92, N_COLS))
    bones = []
    pos = {}
    for c, tc in enumerate(COLS):
        for r, zr in enumerate(rows):
            m = (np.abs(th - tc) < 0.08) & (np.abs(V[:, 2] - zr) < 2.5)
            if m.sum() < 3:
                m = (np.abs(th - tc) < 0.15) & (np.abs(V[:, 2] - zr) < 5)
            p = V[m].mean(0) if m.any() else V[np.argmin(np.abs(th - tc) * 50 + np.abs(V[:, 2] - zr))]
            pos[(c, r)] = p
            bones.append((bone_name(c, r), p, SPINE2 if r == 0 else bone_name(c, r - 1), r == 0))
    # cape weights: linear between the two bracketing rows and the two nearest columns
    n = len(V)
    allnames = list(names)
    for b, *_ in bones:
        allnames.append(b)
    if SPINE2 not in allnames:
        allnames.append(SPINE2)
    idx = {b: i for i, b in enumerate(allnames)}
    W = np.zeros((n, len(allnames)))
    for k in range(wi.shape[1]):
        np.add.at(W, (np.arange(n), wi[:, k]), ww[:, k])
    C = np.zeros_like(W)
    tcl = np.clip(th, COLS[0], COLS[-1])
    ci = np.clip(np.searchsorted(COLS, tcl) - 1, 0, len(COLS) - 2)
    ct = (tcl - np.array(COLS)[ci]) / (np.array(COLS)[ci + 1] - np.array(COLS)[ci])
    zc = np.clip(V[:, 2], rows[-1], rows[0])
    ri = np.clip(np.searchsorted(-rows, -zc) - 1, 0, N_ROWS - 2)
    rt = (rows[ri] - zc) / (rows[ri] - rows[ri + 1])
    for dc, wc in ((0, 1 - ct), (1, ct)):
        for dr, wr in ((0, 1 - rt), (1, rt)):
            cols = [idx[bone_name(c + dc, r + dr)] for c, r in zip(ci, ri)]
            np.add.at(C, (np.arange(n), cols), wc * wr)
    t = np.clip((V[:, 2] - BLEND[0]) / (BLEND[1] - BLEND[0]), 0, 1)[:, None]
    M = t * W + (1 - t) * C
    order = np.argsort(-M, axis=1)[:, :4]
    w4 = np.take_along_axis(M, order, 1)
    w4 /= np.maximum(w4.sum(1, keepdims=True), 1e-9)
    return bones, order, w4, allnames


def proxy(ref, cell=3.0, armour=None, inset=1.0):
    """VirtualBody: the body's torso, hips, thighs, legs and upper arms clustered to `cell` units. With `armour` (points
    of the fitted cuirass, pauldrons and greaves) every torso / hip / thigh vertex of the proxy is moved out to the ARMOURED
    outline (the outermost of body and armour in its height-angle bin, less `inset`), so the cloak collides with the
    armour it hangs over and cannot fall back inside it (owner, 2026-12-06)."""
    from landmarks import bone_group
    V, T, W = ref["V"], ref["T"], ref["W"]
    grp = np.array([bone_group(b) for b in ref["bones"]])
    dom = grp[W.argmax(1)]
    keep = np.isin(dom, ["torso", "thigh", "leg"]) | ((dom == "arm") & (V[:, 2] > 95))
    keep &= V[:, 2] > 40
    key = np.floor(V / cell).astype(np.int64)
    _, cl = np.unique(key, axis=0, return_inverse=True)
    cl = cl.ravel()
    kc = np.unique(cl[keep])
    remap = -np.ones(cl.max() + 1, np.int64)
    remap[kc] = np.arange(len(kc))
    cnt = np.zeros(len(kc))
    P = np.zeros((len(kc), 3))
    sel = keep
    np.add.at(P, remap[cl[sel]], V[sel])
    np.add.at(cnt, remap[cl[sel]], 1)
    P /= cnt[:, None]
    TT = remap[cl[T]]
    ok = (TT >= 0).all(1) & keep[T].all(1)
    TT = TT[ok]
    ok = (TT[:, 0] != TT[:, 1]) & (TT[:, 1] != TT[:, 2]) & (TT[:, 0] != TT[:, 2])
    TT = np.unique(np.sort(TT[ok], 1), axis=0)
    # weights and slider diffs from the nearest original vertex
    _, near = cKDTree(V).query(P)
    if armour is not None:
        import fit
        from fit_all import body_sel, slice_centers
        tors = (dom[near] != "arm")
        cf = slice_centers(V[body_sel(ref, ["torso"])], np.arange(30, 126, 1.0))
        Bh = np.concatenate([V[keep & (dom != "arm")], armour])
        look = fit.hull_table(Bh, cf, float(Bh[:, 2].min()), float(Bh[:, 2].max()))
        h, r, rp = look(P)
        grow = tors & (h > 0) & (r < h - inset)
        P[grow, :2] += rp[grow] / np.maximum(r[grow], 1e-6)[:, None] * (h[grow] - inset - r[grow])[:, None]
    order = np.argsort(-W[near], axis=1)[:, :4]
    w4 = np.take_along_axis(W[near], order, 1)
    w4 /= np.maximum(w4.sum(1, keepdims=True), 1e-9)
    diffs = [D[near] for _, D in ref["sliders"]]
    from bodies import vertex_normals
    return dict(V=P, F=TT, UV=np.zeros((len(P), 2)), N=vertex_normals(P, TT), wi=order, ww=w4, names=list(ref["bones"]),
                part=np.full(len(TT), 46), diffs=diffs, kind="proxy")


GROUND = dict(V=np.array([[-300.0, -300.0, -0.5], [300.0, -300.0, -0.5], [300.0, 300.0, -0.5], [-300.0, 300.0, -0.5]]),
              F=np.array([[0, 1, 2], [0, 2, 3]]))


def write_xml(path, bones):
    kin = [b for b, _, _, k in bones if k]
    dyn = [b for b, _, _, k in bones if not k]
    L = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<system xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="description.xsd">',
         '\t<!-- Armor of Ysgramor - cloak. Kinematic first row on NPC Spine2, dynamic rows below. -->',
         '\t<per-triangle-shape name="VirtualGround">', '\t\t<margin>5</margin>', '\t\t<penetration>1</penetration>',
         '\t\t<tag>VirtualGround</tag>', '\t\t<no-collide-with-tag>VirtualBody</no-collide-with-tag>',
         '\t\t<no-collide-with-tag>VirtualGround</no-collide-with-tag>', '\t</per-triangle-shape>',
         '\t<bone-default name="kinematic">', '\t\t<restitution>1</restitution>', '\t</bone-default>',
         '\t<bone name="%s" template="kinematic"/>' % SPINE2]
    L += ['\t<bone name="%s" template="kinematic"/>' % b for b in kin]
    L += ['\t<bone-default name="mass">', '\t\t<mass>0.05</mass>', '\t\t<inertia x="1" y="1" z="1"/>',
          '\t\t<centerOfMassTransform>', '\t\t\t<basis x="0" y="0" z="0" w="1"/>', '\t\t\t<origin x="0" y="0" z="0"/>',
          '\t\t</centerOfMassTransform>', '\t\t<linearDamping>0.6</linearDamping>', '\t\t<angularDamping>0.7</angularDamping>',
          '\t\t<friction>0.5</friction>', '\t\t<restitution>0.2</restitution>', '\t</bone-default>']
    L += ['\t<bone name="%s" template="mass"/>' % b for b in dyn]
    L += ['\t<generic-constraint-default>', '\t\t<frameInA>', '\t\t\t<basis x="0" y="0" z="0" w="1"/>',
          '\t\t\t<origin x="0" y="0" z="0"/>', '\t\t</frameInA>', '\t\t<useLinearReferenceFrameA>false</useLinearReferenceFrameA>',
          '\t\t<linearLowerLimit x="0" y="0" z="0"/>', '\t\t<linearUpperLimit x="0" y="0" z="0"/>',
          '\t\t<angularLowerLimit x="-0.45" y="-0.12" z="-0.15"/>', '\t\t<angularUpperLimit x="0.45" y="0.12" z="0.15"/>',
          '\t\t<linearStiffness x="0" y="0" z="0"/>', '\t\t<angularStiffness x="0" y="0" z="0"/>',
          '\t\t<linearDamping x="0" y="0" z="0"/>', '\t\t<angularDamping x="0" y="0" z="0"/>',
          '\t\t<linearEquilibrium x="0" y="0" z="0"/>', '\t\t<angularEquilibrium x="0" y="0" z="0"/>',
          '\t</generic-constraint-default>']
    for c in range(N_COLS):
        L.append('\t<constraint-group>')
        for r in range(1, N_ROWS):
            L.append('\t\t<generic-constraint bodyA="%s" bodyB="%s"></generic-constraint>' % (bone_name(c, r), bone_name(c, r - 1)))
        L.append('\t</constraint-group>')
    # margins as in the Sons of Skyrim cape (cape 1, body 0.1). 1.0.0 had 0.4 + 1 with the cloak only 1.0 off the
    # body, so the cloak started the simulation already inside the collision margin everywhere it touched the back.
    L += ['\t<per-triangle-shape name="Ysgramor Cloak">', '\t\t<margin>1</margin>', '\t\t<penetration>0.5</penetration>',
          '\t\t<tag>YsgCloak</tag>', '\t\t<no-collide-with-tag>YsgCloak</no-collide-with-tag>', '\t</per-triangle-shape>',
          '\t<per-triangle-shape name="VirtualBody">', '\t\t<margin>0.1</margin>', '\t\t<penetration>0.5</penetration>',
          '\t\t<tag>VirtualBody</tag>', '\t\t<no-collide-with-tag>VirtualBody</no-collide-with-tag>',
          '\t\t<no-collide-with-tag>VirtualGround</no-collide-with-tag>', '\t</per-triangle-shape>', '</system>', '']
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(L))
