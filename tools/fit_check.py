"""Render a piece on a body: python fit_check.py <piece> <body> <place|fit> [views] -> fit/check/<body>_<piece>_<stage>.jpg"""
import os
import sys

import numpy as np

import common as C
import fit


def body_npz(ref, body, which):
    p = os.path.join(C.FIT, "check", "%s_%s.npz" % (body, which))
    if not os.path.isfile(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        d = ref if which == "ref" else ref[which]
        C.save_mesh(p, d["V"], d["T"])
    return p


def main(piece, body, stage, views=("front", "side", "back")):
    if stage == "place":
        objs, rep, ref = fit.run(piece, body)
        meshes = {k: dict(v=o["v"], f=o["f"], luv=o["luv"]) for k, o in objs.items()}
    else:
        ref = fit.bodies.load(body)
        meshes = {}
        for f in os.listdir(os.path.join(C.FIT, body)):
            if f.startswith(piece + "_") and f.endswith(".npz"):
                z = np.load(os.path.join(C.FIT, body, f))
                meshes[f[len(piece) + 1:-4]] = dict(v=z["v"], f=z["f"], luv=z["luv"])
        rep = []
    ms = [dict(npz=body_npz(ref, body, "ref"), color=[0.75, 0.55, 0.45])]
    if piece == "helmet" and ref.get("head") is not None:
        ms.append(dict(npz=body_npz(ref, body, "head"), color=[0.75, 0.55, 0.45]))
    for k, m in meshes.items():
        p = os.path.join(C.FIT, "check", "%s_%s_%s_%s.npz" % (body, piece, stage, k))
        C.save_mesh(p, m["v"], m["f"], m["luv"])
        ms.append(dict(npz=p, albedo=os.path.join(C.STAGE_A, piece, "albedo.png")))
    out = os.path.join(C.FIT, "check", "%s_%s_%s" % (body, piece, stage))
    allv = np.concatenate([m["v"] for m in meshes.values()])
    lo, hi = allv.min(0), allv.max(0)
    tgt = [float(x) for x in (lo + hi) / 2]
    ext = float(max(hi - lo)) * 1.25 + 4
    paths = C.render(ms, out, views=views, target=tgt, ortho=ext, size=[600, 700], cull=False)
    C.sheet(paths, out + ".jpg", labels=list(views), h=600)
    print(rep, out + ".jpg")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("front", "side", "back"))
