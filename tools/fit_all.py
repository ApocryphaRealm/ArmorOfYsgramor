r"""Stage B driver: place + fit + weight every piece on one body; writes fit\<body>\<piece>_<side>.npz and a report.

python fit_all.py <himbo|cbbe> [piece ...]
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import common as C
import fit
from fit import groups_of, push_out, radial_fit, weights

HEAD = "NPC Head [Head]"


def slice_centers(B, zs, half=1.5):
    cs = []
    for z in zs:
        s = B[np.abs(B[:, 2] - z) < half]
        cs.append(((s[:, 0].min() + s[:, 0].max()) / 2, (s[:, 1].min() + s[:, 1].max()) / 2) if len(s) > 3 else (np.nan, np.nan))
    cs = np.array(cs)
    ok = ~np.isnan(cs[:, 0])
    for j in range(2):
        cs[:, j] = np.interp(zs, zs[ok], cs[ok, j])
    return lambda z: np.stack([np.interp(z, zs, cs[:, 0]), np.interp(z, zs, cs[:, 1])], 1)


def frame_to(o, u):
    """rotation taking world z onto unit vector u (rows = new axes): local = (P - o) @ R.T"""
    z = u / np.linalg.norm(u)
    x = np.cross([0, 1.0, 0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def body_sel(ref, groups, side=0, zmin=None, zmax=None):
    bg = groups_of(ref)
    dom = bg[ref["W"].argmax(1)]
    m = np.isin(dom, groups)
    if side:
        m &= np.sign(ref["V"][:, 0]) == side
    if zmin is not None:
        m &= ref["V"][:, 2] >= zmin
    if zmax is not None:
        m &= ref["V"][:, 2] <= zmax
    return np.where(m)[0]


def allow(groups):
    def f(b):
        from landmarks import bone_group
        return bone_group(b) in groups
    return f


def armour_normals(V, F):
    return fit.bodies.vertex_normals(V, F)


def fit_piece(piece, body, ref, done):
    objs, rep, _ = fit.run(piece, body)
    out = {}
    V_ref, N_ref = ref["V"], ref["N"]
    for k, o in objs.items():
        sd = fit.side_name(k)
        sgn = {"R": 1, "L": -1, "C": 0}[sd]
        V, F = o["v"], o["f"]
        part = np.full(len(F), fit.piece_partition(piece))
        if piece == "helmet":
            head = ref["head"] if ref["head"] is not None else fit.bodies.load("himbo")["head"]
            if body == "cbbe":
                # one helmet for both: the female head is smaller - shrink about the head centre
                hc = (head["V"].min(0) + head["V"].max(0)) / 2
                V = hc + (V - hc) * 0.96
            V, b0, b1, b2 = push_out(V, head["V"], head["N"], 0.45, radius=1.2)
            rep.append("helmet push: %d inside before, %d after, %d under half clearance" % (b0, b1, b2))
            names = [HEAD]
            wi = np.zeros((len(V), 4), int)
            ww = np.zeros((len(V), 4))
            ww[:, 0] = 1
        elif piece == "cuirass":
            bi = np.concatenate([body_sel(ref, ["torso", "thigh"]), body_sel(ref, ["arm"], zmin=103)])
            B = V_ref[bi]
            zs = np.arange(60, 122, 1.0)
            cf = slice_centers(V_ref[body_sel(ref, ["torso"])], zs)
            V, kmin, kmax = radial_fit(V, B, cf, (67, 114), 0.7, 2.0, kmin=0.75, kmax=1.35)
            rep.append("cuirass radial k %.2f..%.2f" % (kmin, kmax))
            bi2 = np.concatenate([body_sel(ref, ["torso", "thigh"]), body_sel(ref, ["arm"], zmin=96)])
            V, b0, b1, b2 = push_out(V, V_ref[bi2], N_ref[bi2], 0.5)
            rep.append("cuirass push: %d inside before, %d after, %d under half clearance" % (b0, b1, b2))
            names, wi, ww = weights(V, ref, allow(["torso", "thigh", "arm"]), sym_below=(70, 52, 9.0))
            # arm bones only where the vest reaches over the shoulder
        elif piece == "cloak":
            bi2 = np.concatenate([body_sel(ref, ["torso", "thigh"]), body_sel(ref, ["arm"], zmin=98)])
            V, b0, b1, b2 = push_out(V, V_ref[bi2], N_ref[bi2], 1.0, radius=2.5)
            rep.append("cloak push: %d inside before, %d after" % (b0, b1))
            if "cuirass" in done:
                cv = np.concatenate([d["v"] for d in done["cuirass"].values()])
                cn = np.concatenate([armour_normals(d["v"], d["f"]) for d in done["cuirass"].values()])
                V, b0, b1, b2 = push_out(V, cv, cn, 0.5, radius=2.5, rounds=4)
                rep.append("cloak over cuirass: %d inside before, %d after" % (b0, b1))
            # open the front and the bottom: Meshy made the cloak a closed solid
            cen = V[F].mean(1)
            fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
            zb = V[:, 2].min()
            keep = ~(((cen[:, 1] > -1.5) & (cen[:, 2] < 103.0)) | ((cen[:, 2] < zb + 2.0) & (fn[:, 2] < -0.6)))
            F = F[keep]
            o["luv"] = o["luv"][keep]
            used = np.unique(F)
            remap = -np.ones(len(V), int)
            remap[used] = np.arange(len(used))
            V = V[used]
            F = remap[F]
            rep.append("cloak front/bottom cut: kept %d of %d triangles" % (keep.sum(), len(keep)))
            names, wi, ww = weights(V, ref, allow(["torso", "thigh", "arm"]), sym_below=(72, 30, 30.0))
        elif piece == "gauntlets":
            n = ref["nodes"]
            el = n["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
            wr = n["NPC %s Hand [%sHnd]" % (sd, sd)]["trans"]
            R = frame_to(wr, el - wr)
            bi = body_sel(ref, ["hand", "arm"], side=sgn)
            Bl = (V_ref[bi] - wr) @ R.T
            Vl = (V - wr) @ R.T
            zs = np.arange(-16, 14, 1.0)
            cf = slice_centers(Bl, zs, 1.0)
            Vl, kmin, kmax = radial_fit(Vl, Bl, cf, (-3, Vl[:, 2].max() - 0.5), 0.5, 1.4, kmin=0.8, kmax=1.6, dz=1.0, dang=15)
            V = Vl @ R + wr
            rep.append("%s gauntlet radial k %.2f..%.2f" % (sd, kmin, kmax))
            V, b0, b1, b2 = push_out(V, V_ref[bi], N_ref[bi], 0.3, radius=0.8)
            rep.append("%s gauntlet push: %d inside before, %d after" % (sd, b0, b1))
            names, wi, ww = weights(V, ref, allow(["hand", "arm"]))
        elif piece == "boots":
            bi = body_sel(ref, ["leg", "foot", "thigh"], side=sgn)
            zs = np.arange(0, 70, 1.0)
            cf = slice_centers(V_ref[body_sel(ref, ["leg", "thigh"], side=sgn)], zs)
            V, kmin, kmax = radial_fit(V, V_ref[bi], cf, (14, V[:, 2].max() - 0.5), 0.6, 1.6, kmin=0.8, kmax=1.3)
            rep.append("%s boot radial k %.2f..%.2f" % (sd, kmin, kmax))
            V, b0, b1, b2 = push_out(V, V_ref[bi], N_ref[bi], 0.4, radius=1.2)
            rep.append("%s boot push: %d inside before, %d after" % (sd, b0, b1))
            names, wi, ww = weights(V, ref, allow(["leg", "foot", "thigh"]))
        elif piece == "pauldrons":
            bi = np.concatenate([body_sel(ref, ["torso"], zmin=95), body_sel(ref, ["arm"], zmin=85)])
            obs_v = [V_ref[bi]]
            obs_n = [N_ref[bi]]
            for other in ("cuirass", "cloak"):
                if other in done:
                    for d in done[other].values():
                        m = d["v"][:, 2] > 90
                        obs_v.append(d["v"][m])
                        obs_n.append(armour_normals(d["v"], d["f"])[m])
            V, b0, b1, b2 = push_out(V, np.concatenate(obs_v), np.concatenate(obs_n), 0.5, radius=2.0)
            rep.append("%s pauldron push: %d inside before, %d after" % (sd, b0, b1))
            names, wi, ww = weights(V, ref, allow(["torso", "arm"]))
        out[sd] = dict(v=V, f=F, luv=o["luv"], wi=wi, ww=ww, names=names, part=part)
    return out, rep


ORDER = ["cuirass", "cloak", "pauldrons", "helmet", "gauntlets", "boots"]


def main(body, pieces):
    ref = fit.bodies.load(body)
    od = os.path.join(C.FIT, body)
    os.makedirs(od, exist_ok=True)
    done = {}
    report = {}
    for piece in ORDER:
        if pieces and piece not in pieces:
            # load an earlier fit as an obstacle if it exists
            fs = [f for f in os.listdir(od) if f.startswith(piece + "_") and f.endswith(".npz")]
            if fs:
                done[piece] = {f: dict(np.load(os.path.join(od, f))) for f in fs}
            continue
        out, rep = fit_piece(piece, body, ref, done)
        done[piece] = out
        for sd, d in out.items():
            np.savez(os.path.join(od, "%s_%s.npz" % (piece, sd)), v=d["v"].astype(np.float32), f=d["f"], luv=d["luv"],
                     wi=d["wi"], ww=d["ww"].astype(np.float32), names=np.array(d["names"]), part=d["part"])
        report[piece] = rep
        print(piece, rep)
    rp = os.path.join(od, "fit-report.json")
    old = json.load(open(rp)) if os.path.isfile(rp) else {}
    old.update(report)
    json.dump(old, open(rp, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
