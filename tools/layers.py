r"""Layers built from the body's own surface: they carry the body's exact weights, so they bend with it.

undersuit(ref, P)          black leather sleeves and trousers worn under the armour (owner, 2026-12-06 22:12: "add
                           black leather pants going underneath the armor so that it doesn't show the skin, and add
                           sleeves to the chest piece that run into the gloves")
hand_plates(ref, sd, P)    steel plates on the back of a gloved hand and on every finger segment, each plate weighted
                           to ONE bone, so the fingers articulate joint by joint like vanilla gauntlets
metal_patch / patch_uv     texture squares of a piece's atlas and a triplanar projection into them

Each returns (V, F, luv per corner, src) where src[i] is the body vertex a layer vertex came from (-1 = none) and,
for the plates, the bone name each vertex is bound to.
"""
import numpy as np

import fit
from fit import pca_axes
from landmarks import bone_group


def patch(piece, luv, metal):
    """(u0, v0, du): the most even square of the piece's atlas that is metal (metal=True) or not"""
    if not metal:
        return fit.leather_patch(piece, luv)
    import os
    from PIL import Image, ImageDraw
    import common as C
    a = os.path.join(C.STAGE_A, piece)
    A = np.asarray(Image.open(os.path.join(a, "albedo.png")).convert("RGB")).astype(float) / 255
    M = np.asarray(Image.open(os.path.join(a, "metal.png")).convert("L")).astype(float) / 255
    H, Wd = M.shape
    cov = Image.new("L", (Wd, H), 0)
    d = ImageDraw.Draw(cov)
    for t in luv:
        d.polygon([(u * Wd, (1 - v) * H) for u, v in t], fill=255)
    cov = np.asarray(cov) > 0
    lum = A.mean(2)
    size = 32
    best = None
    for y in range(0, H - size, 8):
        for x in range(0, Wd - size, 8):
            if not cov[y:y + size, x:x + size].all() or M[y:y + size, x:x + size].mean() < 0.8:
                continue
            sc = lum[y:y + size, x:x + size].std() - 0.3 * lum[y:y + size, x:x + size].mean()
            if best is None or sc < best[0]:
                best = (sc, x, y)
    if best is None:
        raise SystemExit("no metal patch found in the %s atlas" % piece)
    _, x, y = best
    m = 0.1 * size
    return ((x + m) / Wd, 1 - (y + size - m) / H, (size - 2 * m) / Wd)


def patch_uv(V, F, pt, scale):
    """per-corner UVs: each triangle projected along its dominant normal axis (triplanar), world units * scale,
    wrapped into the patch square pt = (u0, v0, du) - the patch is plain, so the wrap seams do not show"""
    u0, v0, du = pt
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ax = np.abs(n).argmax(1)
    pairs = np.array([[1, 2], [0, 2], [0, 1]])[ax]
    P = V[F]                                                  # (t, 3, 3)
    a = np.take_along_axis(P, pairs[:, None, :].repeat(3, 1), 2) * scale
    # wrap each triangle as a whole into [0, 1) so it never straddles the patch edge
    base = np.floor(a.min(1, keepdims=True))
    a = a - base
    a = np.clip(a / np.maximum(a.max(axis=(1, 2), keepdims=True), 1.0), 0, 1)
    return np.stack([u0 + a[..., 0] * du, v0 + a[..., 1] * du], -1)


def plate_uv(V, F, pt):
    """one continuous planar projection of a whole plate (along its mean normal), fitted into the patch square"""
    u0, v0, du = pt
    c = V.mean(0)
    _, U, _ = pca_axes(V)
    a = (V - c) @ U[:, :2]
    a = (a - a.min(0)) / max(np.ptp(a, 0).max(), 1e-6)
    uv = np.stack([u0 + a[:, 0] * du, v0 + a[:, 1] * du], 1)
    return uv[F]


def weld_ids(V, tol=1e-4):
    """one id per position: the reference body is split along its UV seams (the same point twice)"""
    _, ids = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_inverse=True)
    return ids.ravel()


def submesh(ref, keep_v, off):
    """the kept body triangles moved out along the normals; normals are averaged across the body's UV seams first, so
    the two copies of a seam point move together and the layer does not crack open along the seam"""
    T = ref["T"]
    t = T[keep_v[T].all(1)]
    used = np.unique(t)
    remap = -np.ones(len(ref["V"]), int)
    remap[used] = np.arange(len(used))
    N = ref["N"][used]
    w = weld_ids(ref["V"][used])
    acc = np.zeros((w.max() + 1, 3))
    np.add.at(acc, w, N)
    N = acc[w] / np.maximum(np.linalg.norm(acc[w], axis=1, keepdims=True), 1e-12)
    return ref["V"][used] + N * off, remap[t], used


def leather_textures(size=512, seed=7):
    """the undersuit's own texture set, written to stage A as piece "undersuit": tileable black leather (periodic
    noise, so the triplanar UVs may run past 0..1 and wrap without a seam) - albedo, normal, rough, metal, ao"""
    import os
    from PIL import Image
    import common as C
    d = os.path.join(C.STAGE_A, "undersuit")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(size)
    k = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)

    def noise(lo, hi):
        sp = np.fft.fft2(rng.standard_normal((size, size)))
        sp *= (k > lo) & (k < hi)
        n = np.real(np.fft.ifft2(sp))
        return n / (np.abs(n).max() + 1e-9)
    mott = noise(0.002, 0.02)                  # broad wear
    grain = noise(0.08, 0.45)                  # pebbled grain
    crease = noise(0.02, 0.06)
    h = 0.55 * grain + 0.25 * np.abs(crease) + 0.2 * mott
    base = np.array([0.050, 0.044, 0.040])
    alb = base[None, None, :] * (1.0 + 0.25 * mott[..., None] + 0.12 * grain[..., None])
    gy, gx = np.gradient(h)
    st = 6.0
    n = np.stack([-gx * st, gy * st, np.ones_like(h)], -1)     # OpenGL green-up, as the stage A bakes
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rough = 0.62 + 0.10 * grain - 0.08 * np.abs(mott)
    ao = 0.92 + 0.08 * h / np.abs(h).max()

    def put(a, name, mode):
        a = np.clip(np.round(a * 255), 0, 255).astype(np.uint8)
        Image.fromarray(a, mode).save(os.path.join(d, name + ".png"))
    put(alb, "albedo", "RGB")
    put(n * 0.5 + 0.5, "normal", "RGB")
    put(rough, "rough", "L")
    put(np.zeros_like(h), "metal", "L")
    put(ao, "ao", "L")
    return d


def triplanar_uv(V, F, scale):
    """per-corner UVs, each triangle projected along its dominant normal axis, in world units * scale; for a
    tileable texture (no wrapping into a patch)"""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ax = np.abs(n).argmax(1)
    pairs = np.array([[1, 2], [0, 2], [0, 1]])[ax]
    P = V[F]
    return np.take_along_axis(P, pairs[:, None, :].repeat(3, 1), 2) * scale


def undersuit(ref, P):
    """the body from the neckline down: arms to P["wrist_up"] above the wrist joint (under the glove's cuff), legs
    down to P["leg_z"] (inside the boots), offset P["off"] along the normals; hands, feet, neck and head left out.
    Returns V, F, luv, src (the body vertex of each undersuit vertex)."""
    V, W = ref["V"], ref["W"]
    bg = np.array([bone_group(b) for b in ref["bones"]])
    dom = bg[W.argmax(1)]
    headish = np.array([("Head" in b or "Neck" in b) for b in ref["bones"]])
    keep = np.isin(dom, ["torso", "thigh", "leg", "arm"]) & (W[:, headish].sum(1) < 0.2) & (V[:, 2] < P["neck_z"])
    keep &= V[:, 2] > P["leg_z"]
    for sd in ("R", "L"):
        n = ref["nodes"]
        el = n["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
        wr = n["NPC %s Hand [%sHnd]" % (sd, sd)]["trans"]
        ax = (el - wr) / np.linalg.norm(el - wr)
        side = np.sign(V[:, 0]) == (1 if sd == "R" else -1)
        keep &= ~(side & (dom == "arm") & (((V - wr) @ ax) < P["wrist_up"]))
    Vs, Fs, src = submesh(ref, keep, P["off"])
    return Vs, Fs, triplanar_uv(Vs, Fs, P["uv_scale"]), src


def hand_plates(ref, sd, P, luv_atlas):
    """plates on the back of the hand and on each finger segment. A segment's plate is the glove's back-of-finger
    surface that is (almost) wholly that bone's (weight > P["solid"]), so joints stay open between plates; it is
    lifted P["lift"] off the glove and given a rim down to P["lift_in"], and bound to that bone alone."""
    V, W, N = ref["V"], ref["W"], ref["N"]
    bones = ref["bones"]
    n = ref["nodes"]
    hand = "NPC %s Hand [%sHnd]" % (sd, sd)
    wr = n[hand]["trans"]
    el = n["NPC %s Forearm [%sLar]" % (sd, sd)]["trans"]
    ax = (el - wr) / np.linalg.norm(el - wr)
    sgn = 1 if sd == "R" else -1
    side = np.sign(V[:, 0]) == sgn
    # the back of the hand: the hand's thinnest direction (PCA), turned outward, away from the body
    bg = np.array([bone_group(x) for x in bones])
    H = V[side & (bg[W.argmax(1)] == "hand")]
    _, HU, _ = pca_axes(H)
    back = HU[:, 2] * (1 if HU[0, 2] * sgn > 0 else -1)
    back = back - ax * (back @ ax)
    back /= np.linalg.norm(back)
    pt = patch("gauntlets", luv_atlas, metal=True)
    T = ref["T"]
    seg = [b for b in bones if b == hand or ("Finger" in b and (" %s " % sd) in b)]
    si = np.array([bones.index(b) for b in seg])
    tri_side = side[T].all(1) & (W[T][:, :, si].sum(2) > 0.5).all(1)          # wholly on this hand
    Wt = W[T][:, :, si].sum(1)                                                 # (m, segments)
    dom_t = Wt.argmax(1)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    cen = V[T].mean(1)
    outV, outF, outL, outB = [], [], [], []
    for k, b in enumerate(seg):
        dirn = back
        if "Finger0" in b:                     # the thumb: its back is its own outer face
            tv = V[side & (W[:, si[k]] > 0.5)]
            if len(tv) > 3:
                _, TU, _ = pca_axes(tv)
                dirn = TU[:, 2] * (1 if TU[:, 2] @ back > 0 else -1)
        sel = tri_side & (dom_t == k) & ((fn @ dirn) > P["dorsal"])
        if b == hand:
            sel &= ((cen - wr) @ ax) < -P["wrist_gap"]                         # leave the wrist free to bend
        t = T[sel]
        if len(t) < 1:
            continue
        used = np.unique(t)
        remap = -np.ones(len(V), int)
        remap[used] = np.arange(len(used))
        Ft = remap[t]
        c = V[used].mean(0)
        Vb = c + (V[used] - c) * P["shrink"]          # a little smaller than its segment: open joints between plates
        Vo = Vb + N[used] * P["lift"]
        Vi = Vb + N[used] * P["lift_in"]
        # rim: boundary edges of the plate, joined down to the inner copy
        E = np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]])
        key = np.sort(E, 1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        bnd = E[cnt[inv.ravel()] == 1]
        m = len(Vo)
        rim = np.concatenate([np.stack([bnd[:, 1], bnd[:, 0], bnd[:, 0] + m], 1),
                              np.stack([bnd[:, 1], bnd[:, 0] + m, bnd[:, 1] + m], 1)])
        Vp = np.concatenate([Vo, Vi])
        Fp = np.concatenate([Ft, rim])
        base = sum(len(x) for x in outV)
        outV.append(Vp)
        outF.append(Fp + base)
        outL.append(plate_uv(Vp, Fp, pt))
        outB += [b] * len(Vp)
    return np.concatenate(outV), np.concatenate(outF), np.concatenate(outL), outB


# ---------------------------------------------------------------- cloak fastening: straps over the shoulders, brooches
# The owner (2026-12-06 22:12): "we just have 2 pins that bind the cloak to the chest piece, and then the pauldrons can
# go over the top of it". The cape keeps hanging from the upper back; a leather strap runs from each top corner of it
# up over the shoulder (between the neck and the pauldron) and down the chest to a round silver brooch.

def brooch_textures(size=256):
    """the brooches' own texture set (stage A piece "brooch"): a silver disc, a dark inlaid ring of blue runes, a
    raised boss - read radially, as the brooch's UVs are a flat disc projection (centre 0.5, 0.5, rim at 0.5)"""
    import os
    from PIL import Image, ImageDraw
    import common as C
    d = os.path.join(C.STAGE_A, "brooch")
    os.makedirs(d, exist_ok=True)
    yy, xx = (np.mgrid[0:size, 0:size] + 0.5) / size - 0.5
    r = np.hypot(xx, yy) / 0.5                         # 0 centre .. 1 rim
    silver = np.array([0.66, 0.68, 0.72])
    ring = (r > 0.42) & (r < 0.74)
    alb = np.tile(silver, (size, size, 1))
    alb[ring] = [0.10, 0.11, 0.13]                     # blackened inlay band
    metal = np.where(ring, 0.2, 1.0)
    rough = np.where(ring, 0.55, 0.28)
    # runes: Elder Futhark-like strokes round the band, drawn in glow blue
    glyph = Image.new("L", (size, size), 0)
    g = ImageDraw.Draw(glyph)
    rng = np.random.default_rng(3)
    n = 14
    for k in range(n):
        a = 2 * np.pi * k / n
        c = np.array([0.5 + 0.29 * np.cos(a), 0.5 + 0.29 * np.sin(a)]) * size
        t = np.array([-np.sin(a), np.cos(a)])       # along the ring
        q = np.array([np.cos(a), np.sin(a)])         # across it (radial)
        h, w = 0.06 * size, 0.025 * size
        stem = [c - q * h, c + q * h]
        g.line([tuple(stem[0]), tuple(stem[1])], fill=255, width=max(2, size // 90))
        for _ in range(rng.integers(1, 3)):
            s0 = c + q * h * rng.uniform(-1, 1)
            s1 = s0 + t * w * rng.choice([-1, 1]) + q * h * rng.uniform(-0.6, 0.6)
            g.line([tuple(s0), tuple(s1)], fill=255, width=max(2, size // 90))
    gl = np.asarray(glyph).astype(float) / 255 * ring
    alb = alb * (1 - gl[..., None]) + np.array([0.38, 0.72, 0.95]) * gl[..., None]
    # height: boss, ring recess, rim bead, glyph engraving
    h = np.clip(1 - r / 0.3, 0, 1) ** 0.5 * 0.8 - ring * 0.3 + np.exp(-((r - 0.88) / 0.06) ** 2) * 0.5 - gl * 0.15
    gy, gx = np.gradient(h)
    nrm = np.stack([-gx * 18, gy * 18, np.ones_like(h)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    ao = 0.75 + 0.25 * (h - h.min()) / max(np.ptp(h), 1e-6)

    def put(a, name, mode):
        a = np.clip(np.round(a * 255), 0, 255).astype(np.uint8)
        Image.fromarray(a, mode).save(os.path.join(d, name + ".png"))
    put(alb, "albedo", "RGB")
    put(nrm * 0.5 + 0.5, "normal", "RGB")
    put(rough, "rough", "L")
    put(metal, "metal", "L")
    put(ao, "ao", "L")
    return d


def brooch(centre, normal, up, R, seg=32):
    """a round brooch: a turned profile (back plate, rim bead, recessed rune band, domed boss) about `normal`,
    radius R; UVs a flat disc projection into the brooch texture"""
    n = normal / np.linalg.norm(normal)
    e1 = up - n * (up @ n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    prof = np.array([(0.0, 0.42), (0.18, 0.40), (0.30, 0.32), (0.42, 0.24), (0.74, 0.24), (0.84, 0.34),
                     (0.92, 0.36), (1.0, 0.26), (1.0, 0.06), (0.9, 0.0)]) * [R, R]
    V, uv = [], []
    for r, h in prof:
        for k in range(seg):
            a = 2 * np.pi * k / seg
            d = np.cos(a) * e1 + np.sin(a) * e2
            V.append(centre + d * r + n * h)
            uv.append((0.5 + 0.5 * r / R * np.cos(a), 0.5 + 0.5 * r / R * np.sin(a)))
    V.append(centre + n * prof[0, 1])                  # front pole
    uv.append((0.5, 0.5))
    V.append(centre + n * 0.0)                         # back pole
    uv.append((0.5, 0.5))
    V, uv = np.array(V), np.array(uv)
    F = []
    for i in range(len(prof) - 1):
        for k in range(seg):
            a, b = i * seg + k, i * seg + (k + 1) % seg
            c, d = a + seg, b + seg
            F += [(a, c, b), (b, c, d)]
    fp, bp = len(V) - 2, len(V) - 1
    last = (len(prof) - 1) * seg
    for k in range(seg):
        F.append((fp, k, (k + 1) % seg))
        F.append((bp, last + (k + 1) % seg, last + k))
    F = np.array(F)
    # outward winding: the front pole's triangles face +n
    t = F[0]
    if np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]) @ n < 0:
        F = F[:, ::-1]
    return V, F, uv[F]


def strap(p_back, p_front, obstacles, P):
    """a leather strap from p_back (on the cape's top edge) up over the shoulder and down to p_front (under the
    brooch): in the (y, z) plane about P["centre"], at each angle it clears the obstacles near its x by P["clr"],
    smoothed; P["width"] wide along x. Returns V, F, luv (tileable leather UVs)."""
    from scipy.ndimage import gaussian_filter1d
    cy, cz = P["centre"]

    def ang(p):
        return np.arctan2(p[2] - cz, p[1] - cy)
    a0, a1 = ang(p_back), ang(p_front)
    if a0 < 0:
        a0 += 2 * np.pi
    if a1 < 0:
        a1 += 2 * np.pi
    # the strap goes the way OVER the top (through +z, angle pi/2)
    if not (min(a0, a1) <= np.pi / 2 <= max(a0, a1)):
        a1 -= 2 * np.pi
    m = P["stations"]
    A = np.linspace(a0, a1, m)
    X = np.linspace(p_back[0], p_front[0], m)
    r0 = np.hypot(p_back[1] - cy, p_back[2] - cz)
    r1 = np.hypot(p_front[1] - cy, p_front[2] - cz)
    Rr = np.linspace(r0, r1, m)
    oy, oz = obstacles[:, 1] - cy, obstacles[:, 2] - cz
    orad = np.hypot(oy, oz)
    oang = np.arctan2(oz, oy)
    for i in range(1, m - 1):
        d = np.abs(((oang - A[i] + np.pi) % (2 * np.pi)) - np.pi)
        s = (d < 0.06) & (np.abs(obstacles[:, 0] - X[i]) < P["width"] / 2 + 0.5)
        if s.any():
            Rr[i] = max(Rr[i], orad[s].max() + P["clr"])
    Rs = gaussian_filter1d(Rr, 1.5, mode="nearest")
    Rr = np.maximum(Rs, Rr)                             # smoothing never sinks it back into the armour
    Rr[0], Rr[-1] = r0, r1
    C = np.stack([X, cy + Rr * np.cos(A), cz + Rr * np.sin(A)], 1)
    k = P["across"]
    w = np.linspace(-P["width"] / 2, P["width"] / 2, k)
    V = (C[:, None, :] + w[None, :, None] * np.array([1.0, 0, 0])).reshape(-1, 3)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    UV = np.stack(np.broadcast_arrays(s[:, None] * P["uv_scale"], w[None, :] * P["uv_scale"]), -1).reshape(-1, 2)
    F = []
    for i in range(m - 1):
        for j in range(k - 1):
            a, b = i * k + j, i * k + j + 1
            F += [(a, b, a + k), (b, b + k, a + k)]
    F = np.array(F)
    # face outward (away from the centre line)
    t = F[len(F) // 2]
    out = V[t].mean(0) - np.array([V[t].mean(0)[0], cy, cz])
    if np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]) @ out < 0:
        F = F[:, ::-1]
    return V, F, UV[F]
