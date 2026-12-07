r"""Stage D: the two texture sets from the stage A bakes (2048 px), written with texconv.

py -3 make_textures.py <out_root>

standard  <out_root>\std\textures\armor\ArmorOfYsgramor\<piece>.dds      diffuse (albedo x soft AO)   BC7
                                                         <piece>_n.dds    normal (DirectX, green down) + specular in alpha  BC7
                                                         <piece>_m.dds    environment mask (metal x gloss)  BC1
PBR       <out_root>\pbr\textures\pbr\armor\ArmorOfYsgramor\<piece>.dds        albedo  BC7 sRGB
                                                                 <piece>_n.dds      normal (DirectX)  BC7
                                                                 <piece>_rmaos.dds  R rough, G metal, B AO, A specular 0.5  BC7
Blender bakes tangent normals OpenGL style (green up); the game reads DirectX style, so green is flipped (as our Truly
Nordic tools do). The NIF UVs are written v-flipped, so the images are used as saved (row 0 = top).
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

import common as C

PIECES = ["helmet", "cuirass", "gauntlets", "boots", "pauldrons", "cloak", "undersuit", "brooch"]   # + the two made by layers.py
TEXCONV = [os.environ.get("TEXCONV", ""), r"D:\Modlists\Njordlinger\tools\Skyking Toolkit\runtime\texconv.exe"]


def texconv():
    for c in TEXCONV:
        if c and os.path.isfile(c):
            return c
    raise SystemExit("texconv.exe not found - set TEXCONV")


def load(piece, kind, mode):
    p = os.path.join(C.STAGE_A, piece, kind + ".png")
    return np.asarray(Image.open(p).convert(mode), np.float32) / 255.0


def save(a, p, mode):
    a = np.clip(np.round(a * 255), 0, 255).astype(np.uint8)
    Image.fromarray(a, mode).save(p)


def conv(png, dest, fmt, srgb=False):
    os.makedirs(dest, exist_ok=True)
    args = [texconv(), "-nologo", "-y", "-f", fmt, "-m", "0", "-o", dest] + (["-srgb"] if srgb else []) + [png]
    r = subprocess.run(args, capture_output=True, text=True)
    out = os.path.join(dest, os.path.splitext(os.path.basename(png))[0] + ".dds")
    if r.returncode or not os.path.isfile(out):
        raise SystemExit("texconv failed on %s: %s %s" % (png, r.stdout[-400:], r.stderr[-400:]))
    return out


def build(out_root):
    work = os.path.join(out_root, "_texwork")
    os.makedirs(work, exist_ok=True)
    std = os.path.join(out_root, "std", "textures", "armor", "ArmorOfYsgramor")
    pbr = os.path.join(out_root, "pbr", "textures", "pbr", "armor", "ArmorOfYsgramor")
    rep = []
    for piece in PIECES:
        alb = load(piece, "albedo", "RGB")
        rough = load(piece, "rough", "L")
        metal = load(piece, "metal", "L")
        ao = load(piece, "ao", "L")
        nrm = load(piece, "normal", "RGB")
        nrm[..., 1] = 1.0 - nrm[..., 1]                    # OpenGL -> DirectX
        gloss = 1.0 - rough
        # standard
        diff = alb * (0.55 + 0.45 * ao)[..., None]
        spec = np.clip(gloss ** 1.5 * (0.35 + 0.65 * metal), 0, 1)
        envm = np.clip(metal * (0.25 + 0.75 * gloss), 0, 1)
        save(diff, os.path.join(work, piece + ".png"), "RGB")
        save(np.concatenate([nrm, spec[..., None]], -1), os.path.join(work, piece + "_n.png"), "RGBA")
        save(np.repeat(envm[..., None], 3, -1), os.path.join(work, piece + "_m.png"), "RGB")
        conv(os.path.join(work, piece + ".png"), std, "BC7_UNORM")
        conv(os.path.join(work, piece + "_n.png"), std, "BC7_UNORM")
        conv(os.path.join(work, piece + "_m.png"), std, "BC1_UNORM")
        # PBR
        pw = os.path.join(work, "pbr")
        os.makedirs(pw, exist_ok=True)
        save(alb, os.path.join(pw, piece + ".png"), "RGB")
        save(nrm, os.path.join(pw, piece + "_n.png"), "RGB")
        rmaos = np.stack([rough, metal, ao, np.full_like(ao, 0.5)], -1)
        save(rmaos, os.path.join(pw, piece + "_rmaos.png"), "RGBA")
        conv(os.path.join(pw, piece + ".png"), pbr, "BC7_UNORM_SRGB", srgb=True)
        conv(os.path.join(pw, piece + "_n.png"), pbr, "BC7_UNORM")
        conv(os.path.join(pw, piece + "_rmaos.png"), pbr, "BC7_UNORM")
        rep.append("%s %dpx metal %.0f%% mean rough %.2f" % (piece, alb.shape[1], 100 * (metal > 0.5).mean(), rough.mean()))
    for r in rep:
        print(r)


if __name__ == "__main__":
    build(sys.argv[1])
