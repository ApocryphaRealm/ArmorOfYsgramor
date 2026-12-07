"""Shared paths and helpers for the Armor of Ysgramor build tools."""
import json
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WORK = os.environ.get("YSG_WORK", r"D:\Claude output\4. plans\ysgramor-armour-build-20261114\work\standalone")
os.environ["YSG_WORK"] = WORK
STAGE_A = os.path.join(WORK, "stageA")
FIT = os.path.join(WORK, "fit")
PROOF = os.path.join(WORK, "proof")
# fit file sides: R / L / C the piece itself; U the undersuit (cuirass), S the cloak's straps, B its brooches
SIDES = "RLCUSB"
SIDE_TEX = {"U": "undersuit", "S": "undersuit", "B": "brooch"}


def tex_of(piece, side):
    """the texture set a fit file's shape uses (stage A folder / texture name)"""
    return SIDE_TEX.get(side, piece)


BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


def blender(script, *args, log=None):
    cmd = [BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, script), "--"] + [str(a) for a in args]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if log:
        open(log, "w", encoding="utf-8").write(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit("blender %s failed (%s):\n%s" % (script, r.returncode, (r.stdout + r.stderr)[-3000:]))
    return r.stdout


def render(meshes, out, views=("front", "side", "back"), engine="WORKBENCH", **kw):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    spec = dict(meshes=meshes, out=out, views=list(views), engine=engine, **kw)
    sp = out + "_spec.json"
    json.dump(spec, open(sp, "w"), indent=1)
    blender("render_npz.py", sp)
    return [out + "_" + v + ".png" for v in views]


def sheet(paths, out, labels=None, h=700):
    from PIL import Image, ImageDraw
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
    W = sum(im.width for im in ims)
    s = Image.new("RGB", (W, h + (28 if labels else 0)), (30, 30, 30))
    x = 0
    d = ImageDraw.Draw(s)
    for i, im in enumerate(ims):
        s.paste(im, (x, 28 if labels else 0))
        if labels:
            d.text((x + 8, 6), labels[i], fill=(230, 230, 230))
        x += im.width
    s.save(out, quality=88)
    return out


def save_mesh(path, V, F, luv=None, **extra):
    d = dict(v=np.asarray(V, np.float32), f=np.asarray(F, np.int64))
    if luv is not None:
        d["luv"] = np.asarray(luv, np.float32)
    d.update(extra)
    np.savez(path, **d)
    return path
