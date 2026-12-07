r"""Render proofs: every piece and the full set on HIMBO and CBBE 3BA, textured (Cycles, the baked PBR maps), front /
side / back, cull on (what the game draws). Writes work\standalone\proof\<body>_<piece>.jpg and <body>_set.jpg, plus
the FOMOD pictures when asked.

py -3 proof.py [himbo|cbbe ...] [--pieces a,b] [--fomod <fomod images dir>]
"""
import os
import sys

import numpy as np

import bodies
import common as C

PIECES = ["helmet", "cuirass", "gauntlets", "boots", "pauldrons", "cloak"]
SKIN = [0.72, 0.56, 0.47]


def body_mesh(body, ref):
    p = os.path.join(C.PROOF, "_mesh", "%s_body.npz" % body)
    if not os.path.isfile(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        C.save_mesh(p, ref["V"], ref["T"])
    out = [dict(npz=p, color=SKIN)]
    head = ref.get("head") or (bodies.load("himbo")["head"] if body == "cbbe" else None)
    if head is not None:
        hp = os.path.join(C.PROOF, "_mesh", "%s_head.npz" % body)
        if not os.path.isfile(hp):
            V = head["V"]
            if body == "cbbe":                      # the HIMBO head, shrunk as the CBBE helmet was, so the helmet sits on something
                c = (V.min(0) + V.max(0)) / 2
                V = c + (V - c) * 0.96
            C.save_mesh(hp, V, head["T"])
        out.append(dict(npz=hp, color=SKIN))
    return out


def piece_meshes(body, piece):
    fd = os.path.join(C.FIT, body)
    out = []
    for sd in C.SIDES:
        f = os.path.join(fd, "%s_%s.npz" % (piece, sd))
        if not os.path.isfile(f):
            continue
        z = np.load(f)
        p = os.path.join(C.PROOF, "_mesh", "%s_%s_%s.npz" % (body, piece, sd))
        C.save_mesh(p, z["v"], z["f"], z["luv"])
        a = os.path.join(C.STAGE_A, C.tex_of(piece, sd))
        out.append(dict(npz=p, albedo=os.path.join(a, "albedo.png"), normal=os.path.join(a, "normal.png"),
                        rough=os.path.join(a, "rough.png"), metal=os.path.join(a, "metal.png")))
    return out


def frame(meshes):
    vs = np.concatenate([np.load(m["npz"])["v"] for m in meshes])
    lo, hi = vs.min(0), vs.max(0)
    return [float(x) for x in (lo + hi) / 2], float(max(hi - lo)) * 1.2 + 4


def shoot(body, name, pieces, views=("front", "side", "back"), size=(600, 760)):
    ref = bodies.load(body)
    arm = []
    for p in pieces:
        arm += piece_meshes(body, p)
    tgt, ext = frame(arm)
    out = os.path.join(C.PROOF, "_png", "%s_%s" % (body, name))
    paths = C.render(body_mesh(body, ref) + arm, out, views=views, engine="CYCLES", target=tgt, ortho=ext,
                     size=list(size), cull=True, samples=32)
    sheet = os.path.join(C.PROOF, "%s_%s.jpg" % (body, name))
    C.sheet(paths, sheet, labels=["%s %s - %s" % (body.upper(), name, v) for v in views], h=size[1])
    print(sheet)
    return paths


def main(argv):
    os.makedirs(os.path.join(C.PROOF, "_mesh"), exist_ok=True)
    bodies_ = [a for a in argv if a in ("himbo", "cbbe")] or ["himbo", "cbbe"]
    pieces = PIECES
    if "--pieces" in argv:
        pieces = argv[argv.index("--pieces") + 1].split(",")
    for b in bodies_:
        for p in pieces:
            shoot(b, p, [p])
        if pieces == PIECES:
            shoot(b, "set", PIECES)
    if "--fomod" in argv:
        d = argv[argv.index("--fomod") + 1]
        os.makedirs(d, exist_ok=True)
        from PIL import Image
        for b in ("himbo", "cbbe"):
            p = os.path.join(C.PROOF, "_png", "%s_set_front.png" % b)
            Image.open(p).convert("RGB").save(os.path.join(d, "%s_set.jpg" % b), quality=88)


if __name__ == "__main__":
    main(sys.argv[1:])
