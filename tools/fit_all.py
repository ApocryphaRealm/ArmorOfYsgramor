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
import layers
from fit import groups_of, push_out, radial_fit, weights

HEAD = "NPC Head [Head]"
BOOT = dict(kmax=1.7, crotch_z=56.0, inner_x=-1.0)
CLOAK = dict(clr=2.5, cell=1.5, tilts=(-14.0, 14.0, 1.0), mid_x=9.0, drape_clr=1.3, side_clr=2.3, pin=3.0, iters=2000, env_sigma=4.0)
FAULD = dict(front_top=73.5, front_y=4.0, axis_z=62.0, back_top=79.0, scale=1.3, side_deg=36.0, clr_mid=1.3, clr_side=0.8,
             radius=3.0)
GLOVE = dict(cut=-1.0, glove_up=3.0, glove_off=0.45, glove_uv="leather", min_frag=0.02, cuff_top=12.5)
PAULDRON = dict(z0=4.0, top_gap=3.0, clr_min=0.7, clr_max=1.6, kmin=0.4)
FASTEN = dict(neck_z=117.0, brooch_x=7.5, brooch_z=106.0, brooch_r=2.2, back_x=9.5, back_drop=2.0, clr=0.35, centre=(-3.0, 104.0),
              width=4.0, stations=48, across=4, uv_scale=0.08)
# black leather sleeves and trousers under the armour (owner, 2026-12-06 22:12), part of the cuirass (slot 32)
UNDER = dict(neck_z=116.0, leg_z=17.0, boot_gap=0.6, wrist_up=1.0, off=0.25, uv_scale=0.08)
# steel plates on the back of the hand and on each finger segment, one bone each, so the fingers articulate
PLATES = dict(shrink=0.86, wrist_gap=1.0, dorsal=0.2, lift=0.95, lift_in=0.5, uv_scale=0.35)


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


def ymin_grid(B, c):
    """back-most (smallest y) obstacle point per (x, z) cell of size c, dilated by one cell; NaN where there is none"""
    ix = np.floor(B[:, 0] / c).astype(int)
    iz = np.floor(B[:, 2] / c).astype(int)
    x0, z0 = ix.min() - 2, iz.min() - 2
    G = np.full((ix.max() - x0 + 3, iz.max() - z0 + 3), np.inf)
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            np.minimum.at(G, (ix - x0 + dx, iz - z0 + dz), B[:, 1])
    G[np.isinf(G)] = np.nan

    def look(X):
        i = np.floor(X[:, 0] / c).astype(int) - x0
        k = np.floor(X[:, 2] / c).astype(int) - z0
        ok = (i >= 0) & (i < G.shape[0]) & (k >= 0) & (k < G.shape[1])
        out = np.full(len(X), np.nan)
        out[ok] = G[i[ok], k[ok]]
        return out
    return look


def drape_bend(V, F, B, P):
    """Hang the cloak panel ON the back like cloth (Main Agent review, 2026-12-06: hung rigidly it stood off the back
    like a sign, flared 18 units behind the calves). Bending is allowed, stretching is not:
    1. the panel's spine (the middle of its inner face, smoothed) is re-hung on a new curve of the SAME arc length that
       follows the armour's back-most outline less P["drape_clr"] down to its most protruding point and falls
       straight down below it - the lower envelope a hanging cloth takes. Each horizontal level of the panel moves
       with its spine point (a bend along horizontal lines);
    2. then a cloth relaxation restores every edge to its length in the uniformly scaled panel (position-based, the
       way cloth solvers do it), with the top band pinned on the back and every vertex kept P["side_clr"] behind the
       armour, so the sides curl round where they meet it instead of cutting in.
    The report carries the edge-length check."""
    look = ymin_grid(B, P["cell"])
    z0 = V[:, 2].copy()
    top, bot = z0.max(), z0.min()
    mid = np.abs(V[:, 0]) < P["mid_x"]
    lv = np.arange(np.floor(bot), np.ceil(top) + 1.0, 1.0)
    my = np.array([V[mid & (np.abs(z0 - z) < 0.75), 1].max() if (mid & (np.abs(z0 - z) < 0.75)).any() else np.nan
                   for z in lv])
    ok = ~np.isnan(my)
    spine = np.poly1d(np.polyfit(lv[ok], my[ok], 3))                     # smooth inner face down the middle
    ys = spine(lv)
    seg = np.hypot(np.diff(ys), np.diff(lv))
    s_of = np.concatenate([[0.0], np.cumsum(seg[::-1])])[::-1]          # arc length from the top
    zt = np.arange(top, top - 1.6 * (top - bot) - 2.0, -0.25)
    xs = np.arange(-P["mid_x"], P["mid_x"] + 0.01, P["cell"])
    req = np.array([np.nanmin(look(np.stack([xs, np.zeros_like(xs), np.full_like(xs, z)], 1)))
                    if np.isfinite(look(np.stack([xs, np.zeros_like(xs), np.full_like(xs, z)], 1))).any() else np.nan
                    for z in zt]) - P["drape_clr"]
    okr = ~np.isnan(req)
    req = np.interp(zt, zt[okr][::-1], req[okr][::-1])
    env = np.minimum.accumulate(req)                                    # straight down below the protrusions
    from scipy.ndimage import gaussian_filter1d
    env = gaussian_filter1d(env, P["env_sigma"] / 0.25, mode="nearest")   # round the corners: a cloth bends, it does not crease
    S = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(env), np.diff(zt)))])
    s_v = np.interp(z0, lv, s_of)
    W = V.copy()
    # each level turns with its spine point by the change of the spine's slope (the kinematics of a bend), so the
    # parts of the panel that face sideways turn in their own plane instead of being sheared
    ang_old = np.arctan(np.polyder(spine)(z0))                          # spine lean from vertical, old
    dydz_new = np.gradient(env, zt)
    ang_new = np.arctan(np.interp(s_v, S, dydz_new))
    da = ang_new - ang_old
    off = V[:, 1] - spine(z0)                                           # offset from the spine, along y
    W[:, 1] = np.interp(s_v, S, env) + off * np.cos(da)
    W[:, 2] = np.interp(s_v, S, zt) - off * np.sin(da)
    # cloth relaxation back to the panel's own edge lengths
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    L = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)
    pin = z0 > top - P["pin"]
    Wp = W[pin].copy()
    cnt = np.bincount(E.ravel(), minlength=len(V)).astype(float)[:, None]
    for it in range(P["iters"]):
        d = W[E[:, 1]] - W[E[:, 0]]
        ln = np.linalg.norm(d, axis=1)
        corr = ((ln - L) / np.maximum(ln, 1e-9))[:, None] * d * 0.5
        acc = np.zeros_like(W)
        np.add.at(acc, E[:, 0], corr)
        np.add.at(acc, E[:, 1], -corr)
        W += 1.6 * acc / np.maximum(cnt, 1)
        lim = look(W)
        bad = np.isfinite(lim) & (W[:, 1] > lim - P["side_clr"])
        W[bad, 1] = lim[bad] - P["side_clr"]
        W[pin] = Wp
    d = W[E[:, 1]] - W[E[:, 0]]
    r = np.linalg.norm(d, axis=1) / np.maximum(L, 1e-9)
    r = r[L > 1e-3]
    lim = look(W)
    gap = np.where(np.isfinite(lim), lim - W[:, 1], np.inf)
    prof = []
    for z in (110, 100, 90, 80, 70, 60, 50, 40):
        m = (np.abs(W[:, 0]) < P["mid_x"]) & (np.abs(W[:, 2] - z) < 2) & np.isfinite(gap)
        prof.append("z%d %.1f" % (z, gap[m].min() if m.any() else np.nan))
    return W, ("cloak drape: spine re-hung on the armour's back outline (clearance %.1f) and straight down below it, "
               "then relaxed to its own edge lengths (%d iterations); top z %.1f, hem z %.1f; edge length / panel's: "
               "median %.4f, 99%% within %.3f..%.3f, min %.3f max %.3f; min gap to the armour %.2f; gap down the middle "
               "%s" % (P["drape_clr"], P["iters"], W[:, 2].max(), W[:, 2].min(), np.median(r), np.percentile(r, 0.5),
                       np.percentile(r, 99.5), r.min(), r.max(), gap.min(), ", ".join(prof)))


def clear_undersuit(V, done, clr, radius=1.0):
    """push armour vertices out of the undersuit (cuirass_U) where they lie over its INSIDE (not past its open edges
    at the wrist, neck and ankle): returns V, vertices inside before, after"""
    U = done.get("cuirass", {}).get("U")
    if U is None:
        U = done.get("cuirass", {}).get("cuirass_U.npz")
    if U is None:
        return V, 0, 0
    Uv, Uf = U["v"], U["f"]
    wid = layers.weld_ids(Uv)                  # seams of the body are not edges of the suit
    Wf = wid[Uf]
    E = np.sort(np.concatenate([Wf[:, [0, 1]], Wf[:, [1, 2]], Wf[:, [2, 0]]]), 1)
    _, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    ew = np.zeros(wid.max() + 1, bool)
    ew[E[cnt[inv.ravel()] == 1].ravel()] = True
    edge = ew[wid]
    near = cKDTree(Uv[edge]).query(V)[0] if edge.any() else np.full(len(V), 1e9)
    sel = np.where(near > 2.0)[0]
    if not len(sel):
        return V, 0, 0
    Vs, b0, b1, _ = push_out(V[sel], Uv, armour_normals(Uv, Uf), clr, radius=radius)
    V = V.copy()
    V[sel] = Vs
    return V, b0, b1


def exact_weights(ref, src, allowed_fn):
    """the body's own weights at body vertices src (layers made from the body surface), top 4, renormalised"""
    ok = np.array([allowed_fn(b) for b in ref["bones"]])
    names = [b for b, o in zip(ref["bones"], ok) if o]
    Wg = ref["W"][src][:, ok]
    top = np.argsort(-Wg, 1)[:, :4]
    tw = np.take_along_axis(Wg, top, 1)
    tw[tw < 0.01] = 0
    tw /= np.maximum(tw.sum(1, keepdims=True), 1e-9)
    return names, top, tw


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
            # the undersuit: its own shape (own texture set), weighted exactly as the body under it
            layers.leather_textures()
            Vu, Fu, Lu, src = layers.undersuit(ref, UNDER)
            if "boots" in done:                       # under the greaves the leg is the greave's: no leather there
                bv = np.concatenate([d["v"] for d in done["boots"].values()])
                dk = cKDTree(bv).query(Vu)[0]
                kt = ~(dk[Fu] < UNDER["boot_gap"]).any(1)
                used = np.unique(Fu[kt])
                rm = -np.ones(len(Vu), int)
                rm[used] = np.arange(len(used))
                Vu, Fu, Lu, src = Vu[used], rm[Fu[kt]], Lu[kt], src[used]
                rep.append("undersuit: %d triangles left out where a greave lies within %.1f of it" % ((~kt).sum(), UNDER["boot_gap"]))
            nu, wu, wwu = exact_weights(ref, src, allow(["torso", "thigh", "arm", "leg", "hand", "foot"]))
            out["U"] = dict(v=Vu, f=Fu, luv=Lu, wi=wu, ww=wwu, names=nu, part=np.full(len(Fu), 32), src=src)
            rep.append("undersuit: %d triangles (sleeves to %.1f above the wrist, trousers down to z %.0f), off %.2f" % (
                len(Fu), UNDER["wrist_up"], UNDER["leg_z"], UNDER["off"]))
        elif piece == "cloak":
            # Hung from the upper back BEHIND the pauldrons, to below the knee, NOT stretched (owner, 2026-12-06
            # 21:48). place_cloak kept Meshy's back panel at a uniform scale; here it is only moved RIGIDLY: a tilt
            # about the x axis through its top edge, then straight back until every vertex clears the back-most of
            # body, cuirass (with its rear fauld), pauldrons and greaves in its (x, z) cell by CLOAK["clr"]. The tilt
            # that leaves the smallest gap down the middle of the back wins. 1.0.x pushed every vertex out on its own
            # (hull_push), which is what stretched it.
            obs = [V_ref[body_sel(ref, ["torso", "thigh", "leg"], zmin=20)], V_ref[body_sel(ref, ["arm"], zmin=85)]]
            for other in ("cuirass", "pauldrons", "boots"):
                if other in done:
                    obs += [d["v"] for d in done[other].values()]
            B = np.concatenate(obs)
            V, msg = drape_bend(V, F, B, CLOAK)
            rep.append(msg)
            names, wi, ww = weights(V, ref, allow(["torso"]))
            # fastening: a strap from each top corner over the shoulder to a brooch on the chest (under the pauldrons)
            layers.brooch_textures()
            cu = [d for d in done["cuirass"].values()]
            cuV = np.concatenate([d["v"] for d in cu])
            cuN = np.concatenate([armour_normals(d["v"], d["f"]) for d in cu])
            obs = np.concatenate([cuV, V_ref[body_sel(ref, ["torso"], zmin=95, zmax=FASTEN["neck_z"])], V])
            SV, SF, SL, BV, BF, BL = [], [], [], [], [], []
            for sg in (1, -1):
                xf = sg * FASTEN["brooch_x"]
                near = (np.abs(cuV[:, 0] - xf) < 0.8) & (np.abs(cuV[:, 2] - FASTEN["brooch_z"]) < 0.8)
                yf = cuV[near, 1].max()
                fr = near & (cuV[:, 1] > yf - 0.6)
                nrm = cuN[fr].mean(0)
                nrm /= np.linalg.norm(nrm)
                p_front = np.array([xf, yf, FASTEN["brooch_z"]]) + nrm * FASTEN["clr"]
                # on the cape's top edge, no further out than its corner (less half the strap)
                band = V[V[:, 2] > V[:, 2].max() - FASTEN["back_drop"] - 3.0]
                edge = min(band[:, 0].max(), -band[:, 0].min())          # the same on both sides
                xb = sg * min(FASTEN["back_x"], edge - FASTEN["width"] / 2)
                ztop = V[np.abs(V[:, 0] - xb) < 1.0, 2].max()
                zb = ztop - FASTEN["back_drop"]
                cb = np.where(np.abs(V[:, 0] - xb) < 1.5)[0]
                cb = cb[np.argsort(np.abs(V[cb, 2] - zb))[:6]]                # the cape's outer face at that height
                p_back = np.array([xb, V[cb, 1].min() - FASTEN["clr"], zb])
                v, f, l = layers.strap(p_back, p_front, obs, FASTEN)
                SF.append(f + sum(len(x) for x in SV))
                SV.append(v)
                SL.append(l)
                v, f, l = layers.brooch(p_front + nrm * 0.12, nrm, np.array([0, 0, 1.0]), FASTEN["brooch_r"])
                BF.append(f + sum(len(x) for x in BV))
                BV.append(v)
                BL.append(l)
                rep.append("%s strap from the cape's top (%.1f %.1f %.1f) over the shoulder to a brooch at (%.1f %.1f %.1f)" % (
                    "R" if sg > 0 else "L", *p_back, *p_front))
            for key, VV, FF, LL in (("S", SV, SF, SL), ("B", BV, BF, BL)):
                Vx, Fx, Lx = np.concatenate(VV), np.concatenate(FF), np.concatenate(LL)
                nx, wx, wwx = weights(Vx, ref, allow(["torso"]))
                out[key] = dict(v=Vx, f=Fx, luv=Lx, wi=wx, ww=wwx, names=nx, part=np.full(len(Fx), 46))
        elif piece == "gauntlets":
            n = ref["nodes"]
            el = n["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
            wr = n["NPC %s Hand [%sHnd]" % (sd, sd)]["trans"]
            R = frame_to(wr, el - wr)
            bi = body_sel(ref, ["hand", "arm"], side=sgn)
            Bl = (V_ref[bi] - wr) @ R.T
            Vl = (V - wr) @ R.T
            # longer up the forearm (owner, 2026-12-06 22:12): the cuff above the wrist is stretched along the arm
            top = Vl[:, 2].max()
            k = GLOVE["cuff_top"] / top
            Vl[:, 2] = np.where(Vl[:, 2] > 0, Vl[:, 2] * k, Vl[:, 2])
            rep.append("%s gauntlet cuff stretched x%.2f along the forearm, top %.1f -> %.1f above the wrist" % (
                sd, k, top, GLOVE["cuff_top"]))
            zs = np.arange(-16, 16, 1.0)
            cf = slice_centers(Bl, zs, 1.0)
            Vl, kmin, kmax = radial_fit(Vl, Bl, cf, (-3, Vl[:, 2].max() - 0.5), 0.5, 1.4, kmin=0.8, kmax=1.6, dz=1.0, dang=15)
            V = Vl @ R + wr
            rep.append("%s gauntlet radial k %.2f..%.2f" % (sd, kmin, kmax))
            V, b0, b1, b2 = push_out(V, V_ref[bi], N_ref[bi], 0.3, radius=0.8)
            rep.append("%s gauntlet push: %d inside before, %d after" % (sd, b0, b1))
            V, u0, u1 = clear_undersuit(V, done, 0.2, radius=0.8)
            rep.append("%s gauntlet off the sleeve: %d inside before, %d after" % (sd, u0, u1))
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
            # steel plates, one bone each (knuckles, finger segments, back of the hand)
            Vp, Fp, Lp, Bp = layers.hand_plates(ref, sd, PLATES, o["luv"])
            for b in set(Bp):
                if b not in names:
                    names.append(b)
            wip = np.zeros((len(Vp), 4), int)
            wwp = np.zeros((len(Vp), 4))
            wip[:, 0] = [names.index(b) for b in Bp]
            wwp[:, 0] = 1.0
            F = np.concatenate([F, Fp + len(V)])
            V = np.concatenate([V, Vp])
            o["luv"] = np.concatenate([o["luv"], Lp])
            wi, ww = np.concatenate([wi, wip]), np.concatenate([ww, wwp])
            part = np.full(len(F), fit.piece_partition(piece))
            rep.append("%s hand plates: %d triangles on %d bones" % (sd, len(Fp), len(set(Bp))))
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
            # the arm INSIDE the stack of lames (owner, 2026-12-06 22:12: "the layered steel shoulder pieces are
            # actually where the arms are"): in the upper arm's own frame (z from the elbow up to the shoulder) the
            # lames are drawn in radially, per level and angle round the arm, until their inner face sits
            # PAULDRON["clr"] off the arm (with its sleeve) - they wrap the outside of the deltoid and upper arm
            n = ref["nodes"]
            ua = n["NPC %s UpperArm [%sUar]" % (sd, sd)]["trans"]
            fa = n["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
            R = frame_to(fa, ua - fa)
            L = float(np.linalg.norm(ua - fa))
            ba = body_sel(ref, ["arm"], side=sgn)
            Bl = (V_ref[ba] - fa) @ R.T
            Bl = Bl[(Bl[:, 2] > 0) & (Bl[:, 2] < L + 2)]
            Vl = (V - fa) @ R.T
            zs = np.arange(0, L + 2, 1.0)
            cf = slice_centers(Bl, zs, 1.0)
            zr = (PAULDRON["z0"], L - PAULDRON["top_gap"])
            Vl, kmin, kmax = radial_fit(Vl, Bl, cf, zr, PAULDRON["clr_min"], PAULDRON["clr_max"], kmin=PAULDRON["kmin"],
                                        kmax=1.3, dz=1.0, dang=15)
            V = Vl @ R + fa
            rep.append("%s pauldron wrapped on the arm: radial k %.2f..%.2f over %.1f..%.1f up from the elbow" % (
                sd, kmin, kmax, zr[0], zr[1]))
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
            V, u0, u1 = clear_undersuit(V, done, 0.2, radius=1.2)
            rep.append("%s pauldron off the sleeve: %d inside before, %d after" % (sd, u0, u1))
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
                     wi=d["wi"], ww=d["ww"].astype(np.float32), names=np.array(d["names"]), part=d["part"],
                     **({"src": d["src"]} if "src" in d else {}))
        report[piece] = rep
        print(piece, rep)
    rp = os.path.join(od, "fit-report.json")
    old = json.load(open(rp)) if os.path.isfile(rp) else {}
    old.update(report)
    json.dump(old, open(rp, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
