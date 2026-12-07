r"""Stage B: place, fit and weight each armour piece on a reference body (himbo | cbbe).

Input: stageA\<piece>\low_<obj>.npz (Meshy frame: z up, faces -Y, ~1.9 units). Output: fit\<body>\<piece>_<side>.npz with
v, f, luv (per-corner UVs), wi/ww (4 bone indices + weights per vertex), bones, part (per-triangle partition id),
and report lines (scale, clipping before/after, clearance stats).

Placement is per piece (PLACE below). Fitting:
  radial  - (cuirass, helmet) the inner surface is brought to [clr_min, clr_max] off the body, bin by bin around the
            body's vertical axis (2-unit heights x 10-degree sectors), the factor smoothed over neighbouring bins;
  push    - every vertex closer than clr_min to the allowed body vertices (or inside) is pushed out along the body
            normal; the displacement is smoothed over the armour (so plates move whole and keep their thickness),
            repeated until no vertex is left inside.
Weights: inverse-distance blend of the 6 nearest allowed body vertices' weights, top 4 kept; flaps below the pelvis get
the left/right-symmetric thigh weights so a centre flap follows both legs evenly.
"""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import common as C
import bodies
from landmarks import bone_group

ROT180 = np.diag([-1.0, -1.0, 1.0])


def load_low(piece):
    d = os.path.join(C.STAGE_A, piece)
    out = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("low_") and f.endswith(".npz") and not f.startswith("low_low.blend"):
            z = np.load(os.path.join(d, f))
            out[f[4:-4]] = dict(v=z["v"].astype(np.float64) @ ROT180.T, f=z["f"].astype(np.int64), luv=z["luv"])
    return out


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def align(a1, a2, b1, b2):
    """rotation taking orthonormal frame (a1, a2) to (b1, b2)"""
    def frame(u, v):
        u = u / np.linalg.norm(u)
        v = v - u * (u @ v)
        v /= np.linalg.norm(v)
        return np.stack([u, v, np.cross(u, v)], 1)
    return frame(b1, b2) @ frame(a1, a2).T


# ---------------------------------------------------------------- body subsets

def groups_of(ref):
    return np.array([bone_group(b) for b in ref["bones"]])


def body_subset(ref, allowed, zmin=None):
    bg = groups_of(ref)
    dom = bg[ref["W"].argmax(1)]
    m = np.isin(dom, allowed)
    if zmin is not None:
        m &= ref["V"][:, 2] >= zmin
    return np.where(m)[0]


def signed_dist(P, B, BN, tree=None):
    tree = tree or cKDTree(B)
    _, i = tree.query(P)
    return np.einsum("nc,nc->n", P - B[i], BN[i]), i


def smooth_field(P, X, radius, iters=1):
    tree = cKDTree(P)
    nb = tree.query_ball_point(P, radius)
    for _ in range(iters):
        Y = np.zeros_like(X)
        for k, idx in enumerate(nb):
            w = np.exp(-np.sum((P[idx] - P[k]) ** 2, 1) / (radius * radius / 2))
            Y[k] = (X[idx] * w[:, None]).sum(0) / w.sum()
        X = Y
    return X


def push_out(V, B, BN, clr, radius=1.6, rounds=8, extra=0.15):
    tree = cKDTree(B)
    before = None
    for r in range(rounds):
        d, i = signed_dist(V, B, BN, tree)
        bad = d < clr
        if before is None:
            before = int((d < 0).sum())
        if not bad.any():
            break
        D = np.zeros_like(V)
        D[bad] = BN[i[bad]] * (clr - d[bad] + extra)[:, None]
        # smooth, then keep at least the needed push on violating vertices
        S = smooth_field(V, D, radius)
        mag_need = np.linalg.norm(D, axis=1)
        mag_s = np.linalg.norm(S, axis=1)
        scale = np.where(bad & (mag_s < mag_need), mag_need / np.maximum(mag_s, 1e-6), 1.0)
        V = V + S * np.minimum(scale, 4.0)[:, None]
    d, _ = signed_dist(V, B, BN, tree)
    return V, before, int((d < 0).sum()), int((d < clr * 0.5).sum())


def radial_fit(V, B, center_fn, zr, clr_min, clr_max, kmin=0.7, kmax=1.4, dz=2.0, dang=10.0):
    """bring the armour's inner surface to [clr_min, clr_max] off body points B per (height, angle) bin"""
    def polar(P):
        c = center_fn(P[:, 2])
        rel = P[:, :2] - c
        return np.hypot(rel[:, 0], rel[:, 1]), np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360, c
    zs = np.arange(zr[0], zr[1] + dz, dz)
    na = int(360 / dang)
    rb, ab, _ = polar(B)
    ra, aa, ca = polar(V)
    K = np.ones((len(zs), na))
    Wt = np.zeros((len(zs), na))
    for iz, z in enumerate(zs):
        mb = np.abs(B[:, 2] - z) < dz * 0.75
        mv = np.abs(V[:, 2] - z) < dz * 0.75
        if not mb.any() or not mv.any():
            continue
        for ia in range(na):
            a0 = ia * dang
            sb = mb & (np.abs(((ab - a0 + 180) % 360) - 180) < dang * 0.75)
            sv = mv & (np.abs(((aa - a0 + 180) % 360) - 180) < dang * 0.75)
            if sb.sum() < 2 or sv.sum() < 2:
                continue
            rbody = np.percentile(rb[sb], 95)
            rin = np.percentile(ra[sv], 3)
            if rin < 1e-3:
                continue
            if rin < rbody + clr_min:
                K[iz, ia] = (rbody + clr_min) / rin
            elif rin > rbody + clr_max:
                K[iz, ia] = (rbody + clr_max) / rin
            Wt[iz, ia] = 1.0
    K = np.clip(K, kmin, kmax)
    # normalised smoothing over the bins that had data (z: gaussian 1.5 bins, angle: circular 1 bin)
    from scipy.ndimage import gaussian_filter
    num = gaussian_filter((K - 1) * Wt, sigma=(1.5, 1.2), mode=("nearest", "wrap"))
    den = gaussian_filter(Wt, sigma=(1.5, 1.2), mode=("nearest", "wrap"))
    Ks = 1 + np.where(den > 0.05, num / np.maximum(den, 1e-6), 0)
    # bilinear lookup per vertex
    fz = np.clip((V[:, 2] - zs[0]) / dz, 0, len(zs) - 1.001)
    fa = aa / dang
    iz0 = np.floor(fz).astype(int)
    ia0 = np.floor(fa).astype(int) % na
    tz = fz - iz0
    ta = fa - np.floor(fa)
    ia1 = (ia0 + 1) % na
    iz1 = np.minimum(iz0 + 1, len(zs) - 1)
    k = (Ks[iz0, ia0] * (1 - tz) * (1 - ta) + Ks[iz1, ia0] * tz * (1 - ta) + Ks[iz0, ia1] * (1 - tz) * ta + Ks[iz1, ia1] * tz * ta)
    inside = (V[:, 2] >= zr[0]) & (V[:, 2] <= zr[1])
    # fade out over 4 units outside the z range
    edge = np.clip(1 - np.maximum(zr[0] - V[:, 2], V[:, 2] - zr[1]) / 4.0, 0, 1)
    k = 1 + (k - 1) * np.where(inside, 1.0, edge)
    out = V.copy()
    out[:, :2] = ca + (V[:, :2] - ca) * k[:, None]
    return out, float(Ks.min()), float(Ks.max())


def hull_table(B, center_fn, z0, z1, dz=1.0, dang=4.0, grow=1):
    """outermost radius of the points B around the torso axis, per (height, angle) bin, dilated by `grow` bins;
    bins with no point hold 0. Returns a lookup P -> radius."""
    from scipy.ndimage import maximum_filter
    zs = np.arange(z0, z1 + dz, dz)
    na = int(round(360 / dang))
    c = center_fn(B[:, 2])
    rel = B[:, :2] - c
    r = np.hypot(rel[:, 0], rel[:, 1])
    a = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360
    iz = np.clip(np.round((B[:, 2] - z0) / dz).astype(int), 0, len(zs) - 1)
    ia = (np.floor(a / dang).astype(int)) % na
    H = np.zeros((len(zs), na))
    np.maximum.at(H, (iz, ia), r)
    H = maximum_filter(H, size=(2 * grow + 1, 2 * grow + 1), mode=("nearest", "wrap"))

    def look(P):
        cp = center_fn(P[:, 2])
        rp = P[:, :2] - cp
        ap = np.degrees(np.arctan2(rp[:, 1], rp[:, 0])) % 360
        jz = np.clip(np.round((P[:, 2] - z0) / dz).astype(int), 0, len(zs) - 1)
        ja = (np.floor(ap / dang).astype(int)) % na
        out = H[jz, ja]
        out[(P[:, 2] < z0 - dz) | (P[:, 2] > z1 + dz)] = 0
        return out, np.hypot(rp[:, 0], rp[:, 1]), rp
    return look


def hull_push(V, B, center_fn, clr, radius=2.5, rounds=8, extra=0.2):
    """push every vertex radially (about the torso axis) out past the outermost obstacle in its bin by clr; the push
    is smoothed over the mesh so plates move whole, but never below what a vertex needs. Additive and local: a part
    that already clears the armour is not moved (1.0.x's per-bin SCALING flared the whole mantle when one collar
    vertex in the bin was inside)."""
    look = hull_table(B, center_fn, float(B[:, 2].min()), float(B[:, 2].max()))
    before = None
    for _ in range(rounds):
        h, r, rp = look(V)
        need = np.where(h > 0, h + clr - r, 0)
        bad = need > 0
        if before is None:
            before = int(bad.sum())
        if not bad.any():
            break
        u = np.zeros_like(V)
        u[:, :2] = rp / np.maximum(r, 1e-6)[:, None]
        D = u * (np.maximum(need, 0) + np.where(bad, extra, 0))[:, None]
        S = smooth_field(V, D, radius)
        mag_need = np.linalg.norm(D, axis=1)
        mag_s = np.linalg.norm(S, axis=1)
        scale = np.where(bad & (mag_s < mag_need), mag_need / np.maximum(mag_s, 1e-6), 1.0)
        V = V + S * np.minimum(scale, 6.0)[:, None]
    h, r, _ = look(V)
    return V, before, int(((h > 0) & (r < h)).sum()), int(((h > 0) & (r < h + clr * 0.5)).sum())


def weights(V, ref, allowed_bones_fn, K=6, sym_below=None):
    bones = ref["bones"]
    ok = np.array([allowed_bones_fn(b) for b in bones])
    W = ref["W"][:, ok]
    names = [b for b, o in zip(bones, ok) if o]
    has = W.sum(1) > 0.5
    idxs = np.where(has)[0]
    tree = cKDTree(ref["V"][idxs])
    d, i = tree.query(V, k=K)
    w = 1.0 / (d * d + 0.05)
    w /= w.sum(1, keepdims=True)
    Wv = np.einsum("nk,nkb->nb", w, W[idxs][i])
    if sym_below is not None:
        # mirror partner of each bone name (L <-> R)
        def mirror(n):
            for a, b in ((" L ", " R "), (" R ", " L "), ("[L", "[R"), ("[R", "[L")):
                if a in n:
                    return n.replace(a, b, 1)
            return n
        mi = [names.index(mirror(n)) if mirror(n) in names else j for j, n in enumerate(names)]
        Vm = V * np.array([-1, 1, 1])
        dm, im = tree.query(Vm, k=K)
        wm = 1.0 / (dm * dm + 0.05)
        wm /= wm.sum(1, keepdims=True)
        Wm = np.einsum("nk,nkb->nb", wm, W[idxs][im])[:, mi]
        z0, z1, xc = sym_below
        t = np.clip((z0 - V[:, 2]) / max(z0 - z1, 1e-3), 0, 1) * np.clip(1 - np.abs(V[:, 0]) / xc, 0, 1)
        Wv = Wv * (1 - 0.5 * t[:, None]) + Wm * (0.5 * t[:, None])
    top = np.argsort(-Wv, 1)[:, :4]
    tw = np.take_along_axis(Wv, top, 1)
    tw[tw < 0.01] = 0
    tw /= np.maximum(tw.sum(1, keepdims=True), 1e-9)
    return names, top, tw


def piece_partition(piece):
    return {"helmet": 131, "cuirass": 32, "gauntlets": 33, "boots": 37, "pauldrons": 57, "cloak": 46}[piece]


# ---------------------------------------------------------------- per piece placement

def bb(V):
    return V.min(0), V.max(0)


def ray_hits(V, F, o, d):
    """sorted distances t > 0 at which the ray o + t d meets triangles (V, F) - Moller-Trumbore, vectorised"""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-9
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    tv = o - v0
    u = np.einsum("ij,ij->i", tv, p) * inv
    q = np.cross(tv, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    return np.sort(t[m])


def place_helmet(objs, ref, P):
    """smallest uniform scale at which no helmet vertex above the brow sits inside the head (with clearance), the dome's
    inner top resting clr_top above the head's top"""
    o = objs["low"]
    V0 = o["v"]
    head = ref["head"] if ref["head"] is not None else bodies.load("himbo")["head"]
    H, HN = head["V"], head["N"]
    hc = (H.min(0) + H.max(0)) / 2
    htop = H[:, 2].max()
    tree = cKDTree(H)
    best = None
    F = o["f"]
    hback = H[:, 1].min()
    for s in np.arange(P["smin"], P["smax"], 0.25):
        V = V0 * s
        lo, hi = bb(V)
        xc = (lo[0] + hi[0]) / 2
        V = V + np.array([hc[0] - xc, 0, 0])
        # the cavity: first surface above the rim's centre going up = the dome's inner top; first surface behind it
        # going back = the inner back wall
        rim = V[V[:, 2] < lo[2] + 0.2 * (hi[2] - lo[2])]
        org = np.array([hc[0], (rim[:, 1].min() + rim[:, 1].max()) / 2, rim[:, 2].max()])
        up = ray_hits(V, F, org, np.array([0, 0, 1.0]))
        if not len(up):
            continue
        V = V + np.array([0, 0, htop + P["clr_top"] - (org[2] + up[0])])
        org2 = np.array([hc[0], org[1], htop - 6.0])
        back = ray_hits(V, F, org2, np.array([0, -1.0, 0]))
        if len(back):
            V = V + np.array([0, (hback - P["clr_back"]) - (org2[1] - back[0]), 0])
        d, i = signed_dist(V, H, HN, tree)
        dome = (V[:, 2] > P["brow_z"]) & (np.linalg.norm(V - H[i], axis=1) < 6)
        bad = int((d[dome] < P["clr"]).sum())
        if bad <= P.get("tolerate", 15):
            best = (s, V, bad)
            break
    if best is None:
        raise SystemExit("helmet: no scale in range fits the head")
    o["v"] = best[1]
    return ["helmet scale %.2f, %d dome vertices under clearance" % (best[0], best[2])]


def place_simple(objs, ref, P):
    """uniform scale to a target height or width, then translate the bbox to a target (cuirass, cloak)"""
    o = objs["low"]
    V = o["v"]
    lo, hi = bb(V)
    s = P["width"] / (hi[0] - lo[0]) if "width" in P else P["height"] / (hi[2] - lo[2])
    V = V * s
    lo, hi = bb(V)
    t = np.array([-(lo[0] + hi[0]) / 2, P["yc"] - (lo[1] + hi[1]) / 2, P["top"] - hi[2]])
    o["v"] = V + t
    return ["scale %.3f, size %s" % (s, np.round(hi - lo, 1))]




def uv_charts(F, luv):
    """connected UV islands: triangles joined across an edge whose two corner UVs match on both sides"""
    par = np.arange(len(F))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    seen = {}
    for t, tri in enumerate(F):
        for j in range(3):
            a, b = int(tri[j]), int(tri[(j + 1) % 3])
            ua, ub_ = luv[t, j], luv[t, (j + 1) % 3]
            key = (a, b) if a < b else (b, a)
            uv = (tuple(np.round(ua, 5)), tuple(np.round(ub_, 5))) if a < b else (tuple(np.round(ub_, 5)), tuple(np.round(ua, 5)))
            if key in seen:
                t2, uv2 = seen[key]
                if uv2 == uv:
                    r1, r2 = find(t), find(t2)
                    if r1 != r2:
                        par[r1] = r2
            else:
                seen[key] = (t, uv)
    return np.array([find(t) for t in range(len(F))])


def transfer_uv(Vd, Fd, Vs, Fs, luv_s):
    """per-corner UVs for mesh d from the nearest surface of mesh s, every corner of a d triangle taken from ONE UV
    island of s (so no d triangle straddles an atlas seam and smears)"""
    bary = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1 / 3, 1 / 3, 1 / 3],
                     [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    P = np.einsum("bk,tkd->tbd", bary, Vs[Fs]).reshape(-1, 3)
    U = np.einsum("bk,tkd->tbd", bary, luv_s).reshape(-1, 2)
    ch = np.repeat(uv_charts(Fs, luv_s), len(bary))
    tree = cKDTree(P)
    cen = Vd[Fd].mean(1)
    tch = ch[tree.query(cen)[1]]
    out = np.zeros((len(Fd), 3, 2))
    for c in np.unique(tch):
        sel = ch == c
        tr = cKDTree(P[sel])
        Uc = U[sel]
        ts = np.where(tch == c)[0]
        k = min(3, int(sel.sum()))
        d, i = tr.query(Vd[Fd[ts]].reshape(-1, 3), k=k)
        if k == 1:
            uv = Uc[i]
        else:
            w = 1.0 / (d * d + 1e-4)
            w /= w.sum(1, keepdims=True)
            uv = np.einsum("nk,nkd->nd", w, Uc[i])
        out[ts] = uv.reshape(-1, 3, 2)
    return out


def leather_patch(piece, luv, size=96):
    """the most even non-metal square of the piece's own atlas that lies wholly inside a UV island: (u0, v0, du)"""
    from PIL import Image, ImageDraw
    a = os.path.join(C.STAGE_A, piece)
    A = np.asarray(Image.open(os.path.join(a, "albedo.png")).convert("RGB")).astype(float) / 255
    M = np.asarray(Image.open(os.path.join(a, "metal.png")).convert("L")).astype(float) / 255
    N = np.asarray(Image.open(os.path.join(a, "normal.png")).convert("RGB")).astype(float) / 255
    H, Wd = M.shape
    cov = Image.new("L", (Wd, H), 0)
    d = ImageDraw.Draw(cov)
    for t in luv:
        d.polygon([(u * Wd, (1 - v) * H) for u, v in t], fill=255)
    cov = np.asarray(cov) > 0
    lum = A.mean(2)
    best = None
    for y in range(0, H - size, 16):
        for x in range(0, Wd - size, 16):
            if not cov[y:y + size, x:x + size].all() or M[y:y + size, x:x + size].max() >= 0.3:
                continue
            sc = lum[y:y + size, x:x + size].std() + 0.2 * N[y:y + size, x:x + size].std()
            if best is None or sc < best[0]:
                best = (sc, x, y)
    if best is None:
        raise SystemExit("no leather patch found in the %s atlas" % piece)
    _, x, y = best
    # keep a 10% margin inside the square so bilinear filtering and mips stay on leather
    m = 0.1 * size
    return ((x + m) / Wd, 1 - (y + size - m) / H, (size - 2 * m) / Wd)


def components(F, nv):
    par = np.arange(nv)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b, c in F:
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                par[rx] = ry
    return np.array([find(t[0]) for t in F])


def glove(V, F, luv, ref, sd, P):
    """Replace the hand part of a placed gauntlet with a glove shaped as the body's own hand.

    The owner (2026-12-06, 1.0.0 proofs): "It looks like the hands are on the wrong part of the body" - the Meshy
    gauntlet is a closed fist, so it covered the wrist and the back of the hand while the body's open hand hung out
    below it. In game slot 33 hides the body's hands entirely, so the gauntlet has to BE the hand. Kept: the gauntlet
    from P["cut"] units below the wrist joint upward (the cuff). Added: the body's hand surface (every triangle whose
    three vertices are hand/finger-weighted) moved out along its normals by P["glove_off"], textured from the nearest
    surface of the placed gauntlet (one UV island per triangle), and weighted exactly as the body's hand.
    Returns V, F, luv and the indices of the glove's vertices in the body (-1 for gauntlet vertices)."""
    from landmarks import bone_group
    sgn = 1 if sd == "R" else -1
    n = ref["nodes"]
    el = n["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
    wr = n["NPC %s Hand [%sHnd]" % (sd, sd)]["trans"]
    ax = (el - wr) / np.linalg.norm(el - wr)
    bg = np.array([bone_group(b) for b in ref["bones"]])
    dom = bg[ref["W"].argmax(1)]
    zl = (ref["V"] - wr) @ ax
    side = np.sign(ref["V"][:, 0]) == sgn
    # the hand, and the forearm up to P["glove_up"] above the wrist joint so the glove runs on under the cuff
    ih = np.where(side & ((dom == "hand") | ((dom == "arm") & (zl < P.get("glove_up", 0)))))[0]
    T = ref["T"]
    ht = T[np.isin(T, ih).all(1)]
    used = np.unique(ht)
    remap = -np.ones(len(ref["V"]), int)
    remap[used] = np.arange(len(used))
    Vg = ref["V"][used] + ref["N"][used] * P["glove_off"]
    Fg = remap[ht]
    if P.get("glove_uv") == "leather":
        # the gauntlet's own leather, laid on by a flat projection across the back of the hand
        u0, v0, du = leather_patch("gauntlets", luv)
        lat = np.cross(ax, [0, 1.0, 0])
        lat /= np.linalg.norm(lat)
        L = Vg - wr
        a1, a2 = L @ ax, L @ lat
        sc = du / max(np.ptp(a1), np.ptp(a2))
        uv = np.stack([u0 + (a1 - a1.min()) * sc, v0 + (a2 - a2.min()) * sc], 1)
        luv_g = uv[Fg]
    else:
        luv_g = transfer_uv(Vg, Fg, V, F, luv)
    # cuff: gauntlet triangles above the cut, without the small fragments the cut leaves of the fist's plates
    zc = (V[F].mean(1) - wr) @ ax
    keep = zc > -P["cut"]
    comp = components(F[keep], len(V))
    ids, cnt = np.unique(comp, return_counts=True)
    small = set(ids[cnt < P.get("min_frag", 0.02) * keep.sum()])
    kk = np.where(keep)[0]
    keep[kk[np.array([c in small for c in comp])]] = False
    Fk = F[keep]
    uk = np.unique(Fk)
    rk = -np.ones(len(V), int)
    rk[uk] = np.arange(len(uk))
    Vk = V[uk]
    Fk = rk[Fk]
    Vo = np.concatenate([Vk, Vg])
    Fo = np.concatenate([Fk, Fg + len(Vk)])
    luv_o = np.concatenate([luv[keep], luv_g])
    src = np.concatenate([-np.ones(len(Vk), int), used])
    return Vo, Fo, luv_o, src, "%s glove: %d body hand triangles, cuff kept %d of %d triangles" % (
        sd, len(Fg), keep.sum(), len(F))


def pca_axes(V):
    c = V.mean(0)
    w, U = np.linalg.eigh(np.cov((V - c).T))
    return c, U[:, ::-1], w[::-1]          # columns: largest variance first


def side_name(k):
    # after the 180-degree turn, the Meshy -x object sits at +x: the game's RIGHT side (left = -x)
    return {"low_xneg": "R", "low_xpos": "L", "low": "C"}[k]


def place_gauntlets(objs, ref, P):
    rep = []
    bg = groups_of(ref)
    dom = bg[ref["W"].argmax(1)]
    for k, o in objs.items():
        sd = side_name(k)
        sgn = 1 if sd == "R" else -1
        V = o["v"]
        c = V.mean(0)
        zlo, zhi = V[:, 2].min(), V[:, 2].max()
        ftip = V[V[:, 2] < zlo + 0.08 * (zhi - zlo)].mean(0)
        fcuf = V[V[:, 2] > zhi - 0.08 * (zhi - zlo)].mean(0)
        ax = (fcuf - ftip) / np.linalg.norm(fcuf - ftip)     # fingertips -> cuff (the Meshy gauntlets stand cuff up)
        back = np.array([0, 1.0, 0]) - ax * ax[1]            # back of the hand faces +Y after the turn
        nodes = ref["nodes"]
        el = nodes["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
        wr = nodes["NPC %s Hand [%sHnd]" % (sd, sd)]["trans"]
        H = ref["V"][(dom == "hand") & (np.sign(ref["V"][:, 0]) == sgn)]
        ub = (el - wr) / np.linalg.norm(el - wr)
        tip = H[np.argsort((H - wr) @ ub)[:max(5, len(H) // 40)]].mean(0)   # fingertip end of the hand
        hc, HU, _ = pca_axes(H)
        nb = HU[:, 2] * (1 if HU[0, 2] * sgn > 0 else -1)                  # back of the hand: outward (lateral)
        nb = nb - ub * (ub @ nb)
        R = align(ax, back, ub, nb)
        Vr = (V - c) @ R.T
        proj = Vr @ ub
        Lg = proj.max() - proj.min()
        Lt = (wr - tip) @ ub + P["cuff"] * np.linalg.norm(el - wr) + P["tip_over"]
        s = Lt / Lg
        Vr = Vr * s
        proj = Vr @ ub
        g_tip = Vr[proj < proj.min() + 0.08 * (proj.max() - proj.min())].mean(0)
        Vr = Vr + (tip - ub * P["tip_over"] - g_tip)
        # perpendicular centring on the arm over the covered length
        proj = (Vr - tip) @ ub
        Bc = ref["V"][np.isin(dom, ["hand", "arm"]) & (np.sign(ref["V"][:, 0]) == sgn)]
        bp = (Bc - tip) @ ub
        cov = (bp > 4) & (bp < proj.max() - 1)
        gp = (proj > 4) & (proj < proj.max() - 1)
        off = Bc[cov].mean(0) - Vr[gp].mean(0)
        off -= ub * (ub @ off)
        Vr = Vr + off
        # roll about the forearm axis: the guessed back-of-hand direction is unreliable, so search the
        # roll that best encloses the body hand (mean distance from body hand vertices to the gauntlet)
        from scipy.spatial import cKDTree
        piv = Vr[gp].mean(0)
        best = None
        for deg in range(0, 360, 10):
            Rr = rot(ub, deg)
            Vt = (Vr - piv) @ Rr.T + piv
            d = cKDTree(Vt).query(H)[0]
            sc = float(np.mean(d))
            if best is None or sc < best[0]:
                best = (sc, deg, Vt)
        Vr = best[2]
        proj = (Vr - tip) @ ub
        gp = (proj > 4) & (proj < proj.max() - 1)
        off = Bc[cov].mean(0) - Vr[gp].mean(0)
        off -= ub * (ub @ off)
        Vr = Vr + off
        o["v"] = Vr
        rep.append("%s gauntlet scale %.2f length %.1f roll %d (hand dist %.2f)" % (sd, s, Lt, best[1], best[0]))
    return rep


def place_boots(objs, ref, P):
    rep = []
    bg = groups_of(ref)
    dom = bg[ref["W"].argmax(1)]
    for k, o in objs.items():
        sd = side_name(k)
        sgn = 1 if sd == "R" else -1
        V = o["v"]
        Fz = ref["V"][(dom == "foot") & (np.sign(ref["V"][:, 0]) == sgn)]
        flen = Fz[:, 1].max() - Fz[:, 1].min()
        lo, hi = bb(V)
        sole = V[V[:, 2] < lo[2] + 0.06 * (hi[2] - lo[2])]
        blen = sole[:, 1].max() - sole[:, 1].min()
        s = (flen + P["len_add"]) / blen
        V = V * s
        lo, hi = bb(V)
        sole = V[V[:, 2] < lo[2] + 0.06 * (hi[2] - lo[2])]
        fsole = Fz[Fz[:, 2] < Fz[:, 2].min() + 1.5]
        t = np.array([(fsole[:, 0].min() + fsole[:, 0].max()) / 2 - (sole[:, 0].min() + sole[:, 0].max()) / 2,
                      (Fz[:, 1].min() + Fz[:, 1].max()) / 2 + P["dy"] - (sole[:, 1].min() + sole[:, 1].max()) / 2,
                      Fz[:, 2].min() + P["sole_z"] - lo[2]])
        V = V + t
        # Heights: 1.0.0 scaled the whole greave uniformly by the foot's length, which left the knee cop on the
        # shin and the thigh plate on the knee (owner, 2026-12-06: "the knees are way lower than they should be,
        # and the thigh section of the armor should be covering the thighs up to the ... waist"). Now the height
        # is mapped piecewise: the foot and ankle keep the foot's scale, the knee cop's centre (found as the most
        # forward bulge in the middle of the greave) goes to the body's knee, and the top rim goes to P["top"].
        z = V[:, 2]
        zl, zh = z.min(), z.max()
        mid = (z > zl + 0.45 * (zh - zl)) & (z < zl + 0.7 * (zh - zl))
        bins = np.linspace(zl + 0.45 * (zh - zl), zl + 0.7 * (zh - zl), 13)
        fy = [V[mid & (np.abs(z - b) < (bins[1] - bins[0]))][:, 1].max() for b in bins]
        zk = float(bins[int(np.argmax(fy))])
        knee = ref["nodes"]["NPC %s Calf [%sClf]" % (sd, sd)]["trans"][2] + P["knee_above_joint"]
        za = min(P["ankle_z"], zk - 1)
        src = [zl, za, zk, zh]
        dst = [zl, za, knee, P["top"]]
        V[:, 2] = np.interp(z, src, dst)
        # lean the whole greave onto the leg: each height's centre follows the leg's centre at that height
        L = ref["V"][np.isin(dom, ["leg", "thigh"]) & (np.sign(ref["V"][:, 0]) == sgn)]
        zs = np.arange(P["ankle_z"], P["top"] + 1, 2.0)
        off = np.zeros((len(zs), 2))
        for i, zz in enumerate(zs):
            lb = L[np.abs(L[:, 2] - zz) < 1.5]
            vb = V[np.abs(V[:, 2] - zz) < 1.5]
            if len(lb) > 3 and len(vb) > 3:
                off[i] = (lb[:, :2].min(0) + lb[:, :2].max(0)) / 2 - (vb[:, :2].min(0) + vb[:, :2].max(0)) / 2
        from scipy.ndimage import gaussian_filter1d
        off = gaussian_filter1d(off, 1.5, axis=0, mode="nearest")
        w = np.clip((V[:, 2] - P["ankle_z"]) / 6.0, 0, 1)           # the foot stays where the sole put it
        V[:, 0] += w * np.interp(V[:, 2], zs, off[:, 0])
        V[:, 1] += w * np.interp(V[:, 2], zs, off[:, 1]) * P["follow_y"]
        o["v"] = V
        rep.append("%s boot scale %.2f, knee cop %.2f -> z %.1f, top -> %.1f" % (sd, s, zk, knee, P["top"]))
    return rep


def place_cloak(objs, ref, P):
    """The cloak hangs from the upper back, BEHIND the pauldrons, to below the knee, and is not stretched (owner,
    2026-12-06 21:48). Meshy made a closed mantle that wraps the neck and shoulders; keep only its back part (triangles
    behind raw y = P["cut"], in the model's own units) and scale it UNIFORMLY so it runs from `top` to `bottom`. No
    per-axis scale and no per-vertex push here: fit_all only moves it rigidly (tilt about x, then straight back) to clear
    the armour. The neck collar and its shoulder spike (above `collar` of the model's height) go too: they were the
    part that wrapped the neck."""
    o = objs["low"]
    V, F, luv = o["v"], o["f"], o["luv"]
    lo, hi = bb(V)
    cen = V[F].mean(1)
    keep = (cen[:, 1] < P["cut"]) & (cen[:, 2] < lo[2] + P["collar"] * (hi[2] - lo[2]))
    comp = components(F[keep], len(V))
    ids, cnt = np.unique(comp, return_counts=True)
    small = set(ids[cnt < 0.01 * keep.sum()])
    kk = np.where(keep)[0]
    keep[kk[np.array([c in small for c in comp])]] = False
    F, luv = F[keep], luv[keep]
    used = np.unique(F)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    s = (P["top"] - P["bottom"]) / (V[:, 2].max() - V[:, 2].min())
    V = V * s
    lo2, hi2 = bb(V)
    V = V + np.array([-(lo2[0] + hi2[0]) / 2, -hi2[1] + P["back_y"], P["top"] - hi2[2]])
    o["v"], o["f"], o["luv"] = V, F, luv
    return ["cloak: kept the back %d of %d triangles (raw y < %.2f), uniform scale %.2f, size %s" % (
        keep.sum(), len(keep), P["cut"], s, np.round(V.max(0) - V.min(0), 1))]


def place_pauldrons(objs, ref, P):
    """Each pauldron is set in the frame of its own upper arm (owner, 2026-12-06 21:48: "the layered plates going down
    the side of the arm not down the bicep"). Meshy stands the pauldron with its layered face towards +Y and its cap on
    top. Here its up axis runs up the arm (elbow -> shoulder), its face points out of the arm's LATERAL side
    (perpendicular to the arm and to the body's forward axis, so the lames stack shoulder-to-elbow down the outside of
    the arm) and its cap sits `above` the shoulder joint. `twist` turns it about the arm axis (+ = face a little
    forward), `tilt` leans the cap in over the top of the shoulder."""
    rep = []
    nodes = ref["nodes"]
    for k, o in objs.items():
        sd = side_name(k)
        sgn = 1 if sd == "R" else -1
        ua = nodes["NPC %s UpperArm [%sUar]" % (sd, sd)]["trans"]
        fa = nodes["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
        a = (fa - ua) / np.linalg.norm(fa - ua)          # down the arm
        up = -a
        lat = np.cross([0.0, 1.0, 0.0], a)
        lat /= np.linalg.norm(lat)
        if lat[0] * sgn < 0:
            lat = -lat                                   # out of the arm's outer side
        lat = rot(up, sgn * P["twist"]) @ lat
        u = np.cross(lat, up)
        M = np.stack([u, lat, up], 1)                    # columns: where raw x, raw y (face), raw z (up) go
        M = rot(u, -P["tilt"]) @ M                       # u is mirrored between the sides already
        V = o["v"]
        lo, hi = bb(V)
        s = P["width"] / (hi[0] - lo[0])
        V = ((V - (lo + hi) / 2) * s) @ M.T
        # cap top `above` the shoulder joint along the arm, plate centred `out` from the arm axis on the lateral side
        V = V - up * (V @ up).max() - lat * (V @ lat).mean() - u * (V @ u).mean()
        V = V + ua + up * P["above"] + lat * P["out"] + u * P["fwd"] * (-sgn)
        o["v"] = V
        rep.append("%s pauldron scale %.2f, arm %s, face %s, twist %.0f, tilt %.0f" % (
            sd, s, np.round(a, 2), np.round(M[:, 1], 2), P["twist"], P["tilt"]))
    return rep


PLACE = {
    "helmet": (place_helmet, dict(smin=18.5, smax=18.6, clr_top=0.8, clr_back=0.8, brow_z=121.0, clr=0.4, tolerate=10 ** 6)),
    "cuirass": (place_simple, dict(width=31.5, yc=-1.5, top=117.5)),
    "cloak": (place_cloak, dict(cut=-0.10, collar=0.76, top=114.0, bottom=30.0, back_y=-14.0)),
    "gauntlets": (place_gauntlets, dict(cuff=0.62, tip_over=0.6)),
    "boots": (place_boots, dict(len_add=2.2, dy=0.6, sole_z=-0.25, ankle_z=7.0, knee_above_joint=3.0, top=74.0, follow_y=1.0)),
    "pauldrons": (place_pauldrons, dict(width=17.0, twist=0.0, tilt=10.0, above=6.0, out=3.0, fwd=0.0)),
}


def run(piece, body, P=None):
    ref = bodies.load(body)
    objs = load_low(piece)
    fn, defaults = PLACE[piece]
    P = dict(defaults, **(P or {}))
    rep = fn(objs, ref, P)
    return objs, rep, ref
