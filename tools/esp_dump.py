"""Dump our plugin's records: py -3 esp_dump.py <esp> [TYPE ...]"""
import struct
import sys


def walk(b, out, depth=0):
    i = 0
    while i + 24 <= len(b):
        t = b[i:i + 4]
        size = struct.unpack_from("<I", b, i + 4)[0]
        if t == b"GRUP":
            walk(b[i + 24:i + size], out, depth + 1)
            i += size
            continue
        fl, fid = struct.unpack_from("<II", b, i + 8)
        fv = struct.unpack_from("<H", b, i + 20)[0]
        body = b[i + 24:i + 24 + size]
        subs = []
        j = 0
        while j + 6 <= len(body):
            st = body[j:j + 4]
            sz = struct.unpack_from("<H", body, j + 4)[0]
            subs.append((st, body[j + 6:j + 6 + sz]))
            j += 6 + sz
        out.append((t, fid, fl, fv, subs))
        i += 24 + size


def show(v):
    if len(v) > 1 and v[-1:] == b"\x00" and all(32 <= c < 127 for c in v[:-1]):
        return repr(v[:-1].decode())
    if len(v) == 4:
        return "0x%08X (%g)" % (struct.unpack("<I", v)[0], struct.unpack("<f", v)[0])
    return v.hex() if len(v) <= 40 else v[:40].hex() + "... (%d)" % len(v)


def main(p, types):
    d = open(p, "rb").read()
    out = []
    walk(d, out)
    for t, fid, fl, fv, subs in out:
        if types and t.decode() not in types:
            continue
        print("%s 0x%08X flags 0x%X form %d" % (t.decode(), fid, fl, fv))
        for st, v in subs:
            print("   %s %s" % (st.decode(), show(v)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
