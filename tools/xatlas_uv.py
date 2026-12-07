"""xatlas charting + packing for one or more meshes into ONE shared atlas.

in.npz:  n (number of meshes), v<i> (Nx3 float), f<i> (Mx3 int)
out.npz: vmap<i> (K, index into v<i> for each new vertex), f<i> (Mx3 into the new vertices), uv<i> (Kx2, 0..1)
"""
import sys

import numpy as np
import xatlas

src, dst, res = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2048
d = np.load(src)
n = int(d["n"])
atlas = xatlas.Atlas()
for i in range(n):
    atlas.add_mesh(d["v%d" % i].astype(np.float32), d["f%d" % i].astype(np.uint32))
co = xatlas.ChartOptions()
co.max_iterations = 4
po = xatlas.PackOptions()
po.resolution = res
po.padding = 6
po.bilinear = True
po.rotate_charts = True
atlas.generate(co, po)
out = {}
for i in range(n):
    vmap, idx, uv = atlas[i]
    out["vmap%d" % i] = vmap
    out["f%d" % i] = idx
    out["uv%d" % i] = uv
np.savez(dst, **out)
print("XATLAS charts %d atlas %dx%d utilization %s" % (atlas.chart_count, atlas.width, atlas.height,
                                                        atlas.utilization))
