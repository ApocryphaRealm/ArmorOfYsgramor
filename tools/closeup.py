r"""Close-up renders of the hands and shoulders on one body, from a fit folder (default the current fit).

py -3 closeup.py <himbo|cbbe> <out prefix> [--fit <fit dir>] [--engine CYCLES|WORKBENCH] [--what hands,shoulders,shoulderside,sleeve,clasp,cloak,legs,knee,rear]
Writes <out prefix>_<what>.jpg sheets (front / side / back / three-quarter), body + the piece(s) for that region.
"""
import os
import sys

import numpy as np

import bodies
import common as C
import proof

REGION = {"hands": (["gauntlets"], "R"), "shoulders": (["pauldrons", "cuirass"], None),
          "clasp": (["cloak", "cuirass", "pauldrons"], None), "cloak": (["cloak", "cuirass", "pauldrons", "boots"], None),
          "legs": (["boots", "cuirass"], None), "knee": (["boots"], "R"),
          "rear": (["cuirass", "boots"], None), "shoulderside": (["pauldrons", "cuirass"], None),
          "sleeve": (["gauntlets", "cuirass", "pauldrons", "boots"], None)}


def main(argv):
    body = argv[0]
    out = argv[1]
    fitdir = argv[argv.index("--fit") + 1] if "--fit" in argv else C.FIT
    engine = argv[argv.index("--engine") + 1] if "--engine" in argv else "CYCLES"
    whats = argv[argv.index("--what") + 1].split(",") if "--what" in argv else ["hands", "shoulders"]
    ref = bodies.load(body)
    for what in whats:
        pieces, only = REGION[what]
        arm = []
        for p in pieces:
            for sd in C.SIDES:
                f = os.path.join(fitdir, body, "%s_%s.npz" % (p, sd))
                if not os.path.isfile(f) or (only and sd != only):
                    continue
                z = np.load(f)
                mp = os.path.join(C.PROOF, "_mesh", "cu_%s_%s_%s_%s.npz" % (os.path.basename(out), body, p, sd))
                C.save_mesh(mp, z["v"], z["f"], z["luv"])
                a = os.path.join(C.STAGE_A, C.tex_of(p, sd))
                arm.append(dict(npz=mp, albedo=os.path.join(a, "albedo.png"), normal=os.path.join(a, "normal.png"),
                                rough=os.path.join(a, "rough.png"), metal=os.path.join(a, "metal.png")))
        if what == "hands":
            vs = np.concatenate([np.load(m["npz"])["v"] for m in arm])
            lo, hi = vs.min(0), vs.max(0)
            tgt = [float(x) for x in (lo + hi) / 2]
            ext = float(max(hi - lo)) * 1.5 + 4
            views = ["front", "side", "back", "left"]
        elif what == "legs":
            tgt = [0.0, -1.0, 45.0]
            ext = 95.0
            views = ["front", "side", "back", "three"]
        elif what == "knee":
            tgt = [11.0, -1.0, 40.0]
            ext = 42.0
            views = ["front", "side", "back", "three"]
        elif what == "rear":                    # the hips from behind, without the cloak (rear fauld)
            tgt = [0.0, -2.0, 66.0]
            ext = 48.0
            views = ["back", "side", "three", "left"]
        elif what == "shoulderside":            # the pauldron from the side: lames down the outside of the arm
            tgt = [0.0, -3.0, 100.0]
            ext = 40.0
            views = ["side", "left", "front", "back"]
        elif what == "sleeve":                  # the right arm: sleeve from the shoulder into the gauntlet's cuff
            tgt = [22.0, -2.0, 88.0]
            ext = 44.0
            views = ["front", "side", "back", "three"]
        elif what == "cloak":
            tgt = [0.0, -4.0, 85.0]
            ext = 80.0
            views = ["front", "side", "back", "three"]
        else:                                   # shoulders, clasp
            tgt = [0.0, -2.0, 108.0]
            ext = 46.0
            views = ["front", "side", "back", "three"]
        png = os.path.join(C.PROOF, "_png", "cu_%s_%s_%s" % (os.path.basename(out), body, what))
        paths = C.render(proof.body_mesh(body, ref) + arm, png, views=views, engine=engine, target=tgt, ortho=ext,
                         size=[560, 560], cull=True, samples=24)
        sheet = "%s_%s.jpg" % (out, what)
        C.sheet(paths, sheet, labels=["%s %s - %s" % (body.upper(), what, v) for v in views], h=560)
        print(sheet)


if __name__ == "__main__":
    main(sys.argv[1:])
