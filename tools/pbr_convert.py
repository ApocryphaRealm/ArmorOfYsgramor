r"""Make the PBR variant's meshes: copy <root>\std\{meshes,CalienteTools} to <root>\pbr\ and give every armour shape the
plain Community Shaders TruePBR shader block (data\truepbr_plain_shader.bin, the block Truly Nordic ships:
BSLightingShaderProperty type 0, SLSF2 bit 23) with texture slots 0 albedo / 1 normal / 5 RMAOS under
textures\pbr\armor\ArmorOfYsgramor\. Skinned and Double_Sided are carried over per shape; the body shape is left alone.

py -3 pbr_convert.py <root>
"""
import os
import shutil
import struct
import sys

import niflib

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = open(os.path.join(HERE, "data", "truepbr_plain_shader.bin"), "rb").read()
_F1, _F2 = struct.unpack_from("<II", TEMPLATE, 16)
assert struct.unpack_from("<I", TEMPLATE, 0)[0] == 0 and _F2 & 0x00800000
KEEP_F1 = 0x00000002
KEEP_F2 = 0x00000010
OLD = "textures\\armor\\armorofysgramor\\"
NEW = "textures\\pbr\\armor\\ArmorOfYsgramor\\"


def _texset(n, sh):
    ts = n.i32(sh, n.ref_offsets(sh)[0][-1])
    if ts < 0:
        return ts, []
    blk = n.blocks[ts]
    k = struct.unpack_from("<I", blk, 0)[0]
    q = 4
    out = []
    for _ in range(k):
        L = struct.unpack_from("<I", blk, q)[0]
        out.append(blk[q + 4:q + 4 + L].decode("latin-1"))
        q += 4 + L
    return ts, out


def _texset_block(paths):
    b = struct.pack("<I", len(paths))
    for p in paths:
        e = p.encode("latin-1")
        b += struct.pack("<I", len(e)) + e
    return bytearray(b)


def convert_file(p):
    n = niflib.Nif(p)
    conv = 0
    for b, t in enumerate(n.btypes):
        if t != "BSLightingShaderProperty":
            continue
        ts, paths = _texset(n, b)
        if not paths or not paths[0].lower().startswith(OLD):
            continue
        o = n.net_end(b, 4, [], [])
        f1, f2 = struct.unpack_from("<II", n.blocks[b], o)
        name_idx = n.i32(b, 4)
        blk = bytearray(TEMPLATE)
        struct.pack_into("<i", blk, 4, name_idx)
        struct.pack_into("<II", blk, 16, _F1 | (f1 & KEEP_F1), _F2 | (f2 & KEEP_F2))
        n.blocks[b] = blk
        struct.pack_into("<i", n.blocks[b], n.ref_offsets(b)[0][-1], ts)
        stem = os.path.splitext(paths[0].split("\\")[-1])[0]
        n.blocks[ts] = _texset_block([NEW + stem + ".dds", NEW + stem + "_n.dds", "", "", "", NEW + stem + "_rmaos.dds", "", "", ""])
        conv += 1
    if conv:
        n.save(p)
    return conv


def verify_file(p):
    n = niflib.Nif(p)
    bad = []
    for b, t in enumerate(n.btypes):
        if t != "BSLightingShaderProperty":
            continue
        _, paths = _texset(n, b)
        if not paths:
            continue
        if paths[0].lower().startswith(OLD):
            bad.append("%s: shader still on %s" % (p, paths[0]))
        if paths[0].startswith(NEW):
            typ = struct.unpack_from("<I", n.blocks[b], 0)[0]
            used = [i for i, x in enumerate(paths) if x]
            if typ != 0 or used != [0, 1, 5]:
                bad.append("%s: type %d slots %s" % (p, typ, used))
    return bad


def main(root):
    src, dst = os.path.join(root, "std"), os.path.join(root, "pbr")
    for d in ("meshes", "CalienteTools"):
        if os.path.isdir(os.path.join(dst, d)):
            shutil.rmtree(os.path.join(dst, d))
        shutil.copytree(os.path.join(src, d), os.path.join(dst, d))
    files = shaders = 0
    bad = []
    for dp, _, fs in os.walk(dst):
        for f in fs:
            if f.lower().endswith(".nif"):
                p = os.path.join(dp, f)
                c = convert_file(p)
                files += 1 if c else 0
                shaders += c
                bad += verify_file(p)
    print("pbr: %d files, %d shaders converted" % (files, shaders))
    if bad:
        raise SystemExit("pbr verify refused:\n  " + "\n  ".join(bad[:30]))


if __name__ == "__main__":
    main(sys.argv[1])
