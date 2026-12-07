import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nifly import NifFile  # noqa: E402

for p in sys.argv[1:]:
    nf = NifFile(p)
    print("==", p)
    for s in nf.shapes:
        V = np.array(s.verts)
        print(" shape", s.name, len(V), "tris", len(s.tris), "bones", len(s.bone_names), "skinned", s.has_skin_instance,
              "bb", V.min(0).round(1), V.max(0).round(1))
        try:
            print("  g2s", list(s.global_to_skin.translation))
        except Exception as e:
            print("  g2s ?", e)
        try:
            print("  parts", [pp.id for pp in s.partitions][:12])
        except Exception as e:
            print("  parts ?", e)
        print("  bones", s.bone_names[:90])
        bw = s.bone_weights
        print("  weighted bones", len(bw), sum(len(v) for v in bw.values()))
    for nm in ["NPC Head [Head]", "NPC Spine2 [Spn2]", "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", "NPC L Hand [LHnd]",
               "NPC L Calf [LClf]", "NPC L Foot [Lft ]", "NPC Pelvis [Pelv]", "NPC L Clavicle [LClv]", "NPC Neck [Neck]"]:
        n = nf.nodes.get(nm)
        if n:
            g = n.global_transform
            print("  node", nm, [round(x, 2) for x in g.translation])
