"""Print body measurements used to place each armour piece (torso slices, head, hands, legs)."""
import sys

import numpy as np

import common  # noqa: F401  (sets YSG_WORK)
import bodies

GROUPS = {
    "torso": ["Pelvis", "Spine", "Spine1", "Spine2", "Clavicle", "Neck", "Belly", "Butt", "Breast", "Thigh", "Head",
              "Pussy", "Anus", "Clitoral", "FrontThigh", "RearThigh"],
    "arm": ["UpperArm", "Forearm", "UpperarmTwist", "ForearmTwist"],
    "hand": ["Hand", "Finger"],
    "leg": ["Calf", "RearCalf"],
    "foot": ["Foot", "Toe"],
}


def bone_group(b):
    key = b.replace("NPC ", "").split(" [")[0]
    key = key.replace("L ", "").replace("R ", "").replace("LB ", "").replace("RB ", "").replace("LT ", "").replace("RT ", "")
    for g, names in GROUPS.items():
        for n in names:
            if key.startswith(n) or key == n:
                if n == "Thigh" and key.startswith("Thigh"):
                    return "torso" if False else "thigh"
                return g
    return "other"


def dominant(ref):
    bi = ref["W"].argmax(1)
    return np.array([bone_group(ref["bones"][i]) for i in bi]), bi


if __name__ == "__main__":
    for nm in sys.argv[1:] or ["himbo", "cbbe"]:
        r = bodies.load(nm)
        V = r["V"]
        g, _ = dominant(r)
        print("==", nm, {k: int((g == k).sum()) for k in set(g)})
        t = V[(g == "torso")]
        for z in range(60, 126, 5):
            s = t[np.abs(t[:, 2] - z) < 1.5]
            if len(s):
                print("  torso z%3d  x %6.1f..%5.1f  y %6.1f..%5.1f" % (z, s[:, 0].min(), s[:, 0].max(), s[:, 1].min(), s[:, 1].max()))
        a = V[g == "arm"]
        print("  arm z range", a[:, 2].min().round(1), a[:, 2].max().round(1), "x", a[:, 0].min().round(1), a[:, 0].max().round(1))
        h = V[g == "hand"]
        L = h[h[:, 0] < 0]
        print("  L hand bb", L.min(0).round(1), L.max(0).round(1))
        f = V[g == "foot"]
        Lf = f[f[:, 0] < 0]
        print("  L foot bb", Lf.min(0).round(1), Lf.max(0).round(1))
        lg = V[g == "leg"]
        Ll = lg[lg[:, 0] < 0]
        print("  L calf bb", Ll.min(0).round(1), Ll.max(0).round(1))
        th = V[g == "thigh"]
        print("  thigh z", th[:, 2].min().round(1), th[:, 2].max().round(1))
        if r["head"] is not None:
            H = r["head"]["V"]
            print("  head bb", H.min(0).round(1), H.max(0).round(1))
        for b in ["NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", "NPC L Hand [LHnd]", "NPC L Thigh [LThg]", "NPC L Calf [LClf]",
                  "NPC L Foot [Lft ]", "NPC Neck [Neck]", "NPC Head [Head]", "NPC Spine2 [Spn2]", "NPC L Clavicle [LClv]"]:
            if b in r["nodes"]:
                print("  node %-24s" % b, r["nodes"][b]["trans"].round(2))
