r"""Silhouette proof that the cloak is not stretched: the raw Meshy mantle (whole) and the back panel the mod keeps from
it, both at the cloak's own uniform scale, beside the fitted cloak on the body. Back view (laid out left-right) and side
view (laid out front-back), bottoms level.

py -3 cloak_vs_raw.py <himbo|cbbe>   -> proof\cloak_vs_raw_<body>.jpg
"""
import os
import sys

import numpy as np

import common as C
import fit
import proof


def main(body):
    ref = fit.bodies.load(body)
    raw = fit.load_low("cloak")["low"]
    objs, rep, _ = fit.run("cloak", body)
    s = float(rep[0].split("uniform scale ")[1].split(",")[0])
    d = np.load(os.path.join(C.FIT, body, "cloak_C.npz"))
    a = os.path.join(C.STAGE_A, "cloak")
    tex = dict(albedo=os.path.join(a, "albedo.png"), normal=os.path.join(a, "normal.png"),
               rough=os.path.join(a, "rough.png"), metal=os.path.join(a, "metal.png"))
    zb = float(d["v"][:, 2].min())

    def at(V, off):
        V = V - [V[:, 0].mean(), V[:, 1].mean(), V[:, 2].min() - zb]
        return V + off

    paths = []
    for view, axis in (("back", 0), ("side", 1)):
        off = np.zeros(3)
        meshes = []
        for name, V, F, luv, k in (("raw", raw["v"] * s, raw["f"], raw["luv"], 1),
                                   ("panel", objs["low"]["v"], objs["low"]["f"], objs["low"]["luv"], -1)):
            o = np.zeros(3)
            o[axis] = 70.0 * k * (1 if axis == 0 else -1)
            mp = os.path.join(C.PROOF, "_mesh", "cvr_%s_%s_%s.npz" % (body, name, view))
            C.save_mesh(mp, at(V, o), F, luv)
            meshes.append(dict(npz=mp, **tex))
        mp = os.path.join(C.PROOF, "_mesh", "cvr_%s_fitted.npz" % body)
        C.save_mesh(mp, d["v"], d["f"], d["luv"])
        meshes.append(dict(npz=mp, **tex))
        png = os.path.join(C.PROOF, "_png", "cvr_%s_%s" % (body, view))
        paths += C.render(proof.body_mesh(body, ref) + meshes, png, views=[view], engine="CYCLES",
                          target=[0.0, -5.0, 85.0], ortho=270.0, size=[1100, 640], cull=True, samples=24)
    sheet = os.path.join(C.PROOF, "cloak_vs_raw_%s.jpg" % body)
    C.sheet(paths, sheet, labels=[
        "%s back: kept back panel (uniform scale %.1f) | fitted cloak on the body | whole raw Meshy mantle, same scale"
        % (body.upper(), s),
        "%s side: whole raw mantle | fitted cloak on the body | kept back panel - all at the same scale" % body.upper()],
        h=640)
    print(sheet)


if __name__ == "__main__":
    main(sys.argv[1])
