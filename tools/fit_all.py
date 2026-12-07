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
BOOT = dict(kmax=1.7, crotch_z=56.0, inner_x=-1.0)
CLOAK = dict(clr=2.5, cell=1.5, tilts=(-14.0, 14.0, 1.0), mid_x=9.0)
FAULD = dict(front_top=73.5, front_y=4.0, axis_z=62.0, back_top=79.0, scale=1.3, side_deg=36.0, clr_mid=1.3, clr_side=0.8,
             radius=3.0)
GLOVE = dict(cut=-1.0, glove_up=3.0, glove_off=0.3, glove_uv="leather", min_frag=0.02)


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


def rear_fauld(V, F, luv, ref, extra_obs=()):
    """1.0.0 left the buttocks bare (in-game test, 2026-12-06): Meshy's cuirass has a leather tabard hanging from the
    belt at the FRONT only. Copy that tabard (with its rings) three times round the back - one straight behind, one
    each side at FAULD["side_deg"] - hang them from the back of the belt, and push them out over the buttocks along the
    torso radius. Rotations only (no mirror), so the copies keep their winding and their UVs."""
    cen = V[F].mean(1)
    sel = (cen[:, 2] < FAULD["front_top"]) & (cen[:, 1] > FAULD["front_y"])
    Ff = F[sel]
    used = np.unique(Ff)
    if not len(used):
        return V, F, luv, "rear fauld: no front tabard found"
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    Vf, Ftab, Ltab = V[used], remap[Ff], luv[sel]
    zs = np.arange(30, 126, 1.0)
    cf = slice_centers(V_ref_torso(ref), zs)
    cx, cy = cf(np.array([FAULD["axis_z"]]))[0]
    lift = FAULD["back_top"] - Vf[:, 2].max()
    B = np.concatenate([ref["V"][body_sel(ref, ["torso", "thigh"])]] + list(extra_obs))
    newV, newF, newL = [V], [F], [luv]
    n0 = len(V)
    for deg, clr in ((180.0, FAULD["clr_mid"]), (180.0 - FAULD["side_deg"], FAULD["clr_side"]),
                     (180.0 + FAULD["side_deg"], FAULD["clr_side"])):
        R = fit.rot([0, 0, 1], deg)
        P = (Vf - [cx, cy, 0]) @ R.T + [cx, cy, lift]
        tz = P[:, 2].max()
        P = (P - [cx, cy, tz]) * FAULD["scale"] + [cx, cy, tz]     # uniform, about the top centre
        P, *_ = fit.hull_push(P, B, cf, clr, radius=FAULD["radius"])
        newV.append(P)
        newF.append(Ftab + n0)
        newL.append(Ltab)
        n0 += len(P)
    V = np.concatenate(newV)
    return V, np.concatenate(newF), np.concatenate(newL), \
        "rear fauld: front tabard (%d triangles) copied 3x behind at 180 and 180+-%.0f deg, top at z %.1f" % (
            len(Ftab), FAULD["side_deg"], FAULD["back_top"])


def rigid_clear(V, B, P):
    """tilt about x through the top edge, then move straight back (-y) until no vertex is within P["clr"] in front of
    the back-most obstacle point of its (x, z) cell (cells dilated by one). Picks the tilt with the least mean gap down
    the middle of the back. Rigid: the shape is not changed."""
    c = P["cell"]
    kx = np.floor(B[:, 0] / c).astype(int)
    kz = np.floor(B[:, 2] / c).astype(int)
    ymin = {}
    for x_, z_, y_ in zip(kx, kz, B[:, 1]):
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k = (x_ + dx, z_ + dz)
                if y_ < ymin.get(k, 1e9):
                    ymin[k] = y_
    top = V[:, 2].max()
    piv = np.array([0.0, V[V[:, 2] > top - 1.0, 1].mean(), top])
    best = None
    for t in np.arange(*P["tilts"]):
        W = (V - piv) @ fit.rot([1, 0, 0], t).T + piv
        lim = np.array([ymin.get((int(np.floor(x / c)), int(np.floor(z / c))), np.nan) for x, z in W[:, [0, 2]]])
        has = ~np.isnan(lim)
        need = np.max(W[has, 1] - (lim[has] - P["clr"]))
        W[:, 1] -= need
        gap = lim - W[:, 1]
        mid = has & (np.abs(W[:, 0]) < P["mid_x"])
        score = np.nanmean(gap[mid])
        if best is None or score < best[0]:
            best = (score, t, need, W, gap, has)
    score, t, need, W, gap, has = best
    prof = []
    for z in (110, 100, 90, 80, 70, 60, 50, 40):
        m = has & (np.abs(W[:, 0]) < P["mid_x"]) & (np.abs(W[:, 2] - z) < 2)
        prof.append("z%d %.1f" % (z, np.nanmin(gap[m]) if m.any() else np.nan))
    return W, "cloak rigid: tilt %.0f deg, moved back %.1f, min gap %.2f (clr %.1f); gap down the middle of the back %s" % (
        t, -need, np.nanmin(gap[has]), P["clr"], ", ".join(prof))


def V_ref_torso(ref):
    return ref["V"][body_sel(ref, ["torso"])]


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
            V, F, o["luv"], msg = rear_fauld(V, F, o["luv"], ref, [d["v"] for d in done.get("boots", {}).values()])
            part = np.full(len(F), fit.piece_partition(piece))
            rep.append(msg)
            names, wi, ww = weights(V, ref, allow(["torso", "thigh", "arm"]), sym_below=(70, 52, 9.0))
            # arm bones only where the vest reaches over the shoulder
        elif piece == "cloak":
            # Hung from the upper back BEHIND the pauldrons, to below the knee, NOT stretched (owner, 2026-12-06
            # 21:48). place_cloak kept Meshy's back panel at a uniform scale; here it is only moved RIGIDLY: a tilt
            # about the x axis through its top edge, then straight back until every vertex clears the back-most of
            # body, cuirass (with its rear fauld), pauldrons and greaves in its (x, z) cell by CLOAK["clr"]. The tilt
            # that leaves the smallest gap down the middle of the back wins. 1.0.x pushed every vertex out on its own
            # (hull_push), which is what stretched it.
            obs = [V_ref[body_sel(ref, ["torso", "thigh", "leg"], zmin=20)], V_ref[body_sel(ref, ["arm"], zmin=98)]]
            for other in ("cuirass", "pauldrons", "boots"):
                if other in done:
                    obs += [d["v"] for d in done[other].values()]
            B = np.concatenate(obs)
            V, msg = rigid_clear(V, B, CLOAK)
            rep.append(msg)
            names, wi, ww = weights(V, ref, allow(["torso"]))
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
            V, F, luv, src, msg = fit.glove(V, F, o["luv"], ref, sd, GLOVE)
            o["luv"] = luv
            part = np.full(len(F), fit.piece_partition(piece))
            rep.append(msg)
            names, wi, ww = weights(V, ref, allow(["hand", "arm"]))
            # the glove is the body's hand: its weights are the body's own, not a blend of neighbours (fingers)
            g = src >= 0
            ok = np.array([n_ in names for n_ in ref["bones"]])
            Wg = ref["W"][src[g]][:, ok]
            top = np.argsort(-Wg, 1)[:, :4]
            tw = np.take_along_axis(Wg, top, 1)
            tw[tw < 0.01] = 0
            tw /= np.maximum(tw.sum(1, keepdims=True), 1e-9)
            wi[g], ww[g] = top, tw
        elif piece == "boots":
            bi = body_sel(ref, ["leg", "foot", "thigh"], side=sgn)
            zs = np.arange(0, 80, 1.0)
            cf = slice_centers(V_ref[body_sel(ref, ["leg", "thigh"], side=sgn)], zs)
            V, kmin, kmax = radial_fit(V, V_ref[bi], cf, (14, V[:, 2].max() - 0.5), 0.6, 1.6, kmin=0.8, kmax=BOOT["kmax"])
            rep.append("%s boot radial k %.2f..%.2f" % (sd, kmin, kmax))
            # the thigh plate stops short of the crotch on the inner side (the two plates would meet there)
            cen = V[F].mean(1)
            lc = cf(cen[:, 2])[:, 0]
            keep = ~((cen[:, 2] > BOOT["crotch_z"]) & ((cen[:, 0] - lc) * sgn < BOOT["inner_x"]))
            comp = fit.components(F[keep], len(V))           # and the slivers the cut leaves
            ids, cnt = np.unique(comp, return_counts=True)
            small = set(ids[cnt < 0.01 * keep.sum()])
            kk = np.where(keep)[0]
            keep[kk[np.array([c in small for c in comp])]] = False
            if (~keep).any():
                F = F[keep]
                o["luv"] = o["luv"][keep]
                used = np.unique(F)
                remap = -np.ones(len(V), int)
                remap[used] = np.arange(len(used))
                V = V[used]
                F = remap[F]
                part = np.full(len(F), fit.piece_partition(piece))
            rep.append("%s boot inner-thigh cut above z %.0f: %d triangles" % (sd, BOOT["crotch_z"], (~keep).sum()))
            bi2 = np.concatenate([body_sel(ref, ["leg", "foot", "thigh"]), body_sel(ref, ["torso"], zmax=80)])
            V, b0, b1, b2 = push_out(V, V_ref[bi2], N_ref[bi2], 0.4, radius=1.5)
            rep.append("%s boot push: %d inside before, %d after" % (sd, b0, b1))
            names, wi, ww = weights(V, ref, allow(["leg", "foot", "thigh"]))
        elif piece == "pauldrons":
            bi = np.concatenate([body_sel(ref, ["torso"], zmin=95), body_sel(ref, ["arm"], zmin=85)])
            obs_v = [V_ref[bi]]
            obs_n = [N_ref[bi]]
            for other in ("cuirass",):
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


ORDER = ["boots", "cuirass", "pauldrons", "cloak", "helmet", "gauntlets"]   # the rear fauld goes over the greaves' thigh plates, the cloak over everything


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
