"""Read back NIFs we wrote: py -3 nif_check.py <nif> [...] - shapes, counts, skin, partitions, shader flags, textures."""
import sys

import numpy as np

from nifly import NifFile


def check(path):
    nf = NifFile(path)
    bad = []
    print(path)
    for s in nf.shapes:
        V = np.array(s.verts)
        pr = s.shader.properties
        f1, f2 = pr.Shader_Flags_1, pr.Shader_Flags_2
        bones = list(s.bone_names) if s.has_skin_instance or True else []
        parts = [p.id for p in s.partitions]
        tex = {k: v for k, v in s.shader.textures.items() if v}
        skinned = len(bones) > 0
        wsum = None
        if skinned:
            acc = np.zeros(len(V))
            for b, lst in s.bone_weights.items():
                for vi, w in lst:
                    acc[vi] += w
            wsum = (acc.min(), acc.max())
            if acc.min() < 0.99:
                bad.append("%s: %d vertices with weight sum < 0.99" % (s.name, (acc < 0.99).sum()))
            if not f1 & 0x2:
                bad.append("%s: skinned but SLSF1 Skinned is off" % s.name)
        print("  %-22s v %6d t %6d bones %2d parts %s type %d f1 %08x f2 %08x wsum %s" % (
            s.name, len(V), len(s.tris), len(bones), parts, pr.Shader_Type, f1, f2,
            None if wsum is None else "%.3f..%.3f" % wsum))
        print("    tex", tex)
        print("    bbox", V.min(0).round(1), V.max(0).round(1))
    for b in bad:
        print("  BAD", b)
    return bad


if __name__ == "__main__":
    allbad = []
    for p in sys.argv[1:]:
        allbad += check(p)
    sys.exit(1 if allbad else 0)
