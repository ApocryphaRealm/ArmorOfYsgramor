r"""Before / after sheets for a fit revision: old on the LEFT, new on the RIGHT.

py -3 before_after.py <before proof dir> <tag> ["<label of the before column>"]
  writes proof\compare_<tag>_<body>_set.jpg   - the full set, rows front / side / back, columns before | after
         proof\compare_<tag>_<body>_closeups.jpg - one row per close-up region (clasp, cloak, shoulderside, shoulders, sleeve, hands, legs, rear, knee):
                                               before sheet | after sheet
Inputs: <before dir>\<body>_set.jpg (the earlier proof sheets), proof\<body>_set.jpg (current), and the close-up
sheets proof\before_<body>_<what>.jpg / proof\after_<body>_<what>.jpg written by closeup.py.
"""
import os
import sys

from PIL import Image, ImageDraw

import common as C

LABEL = 34


def panels(sheet, n):
    im = Image.open(sheet).convert("RGB")
    top = 28                                      # the sheet's own label strip
    w = im.width // n
    return [im.crop((i * w, top, (i + 1) * w, im.height)) for i in range(n)]


def labelled(im, text, colour):
    out = Image.new("RGB", (im.width, im.height + LABEL), (24, 24, 24))
    out.paste(im, (0, LABEL))
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, im.width, LABEL - 4), fill=colour)
    d.text((10, 10), text, fill=(255, 255, 255))
    return out


def grid(rows, out):
    W = sum(c.width for c in rows[0])
    H = sum(r[0].height for r in rows)
    g = Image.new("RGB", (W + 8, H + 4 * len(rows)), (60, 60, 60))
    y = 0
    for r in rows:
        x = 0
        for c in r:
            g.paste(c, (x, y))
            x += c.width + 8
        y += r[0].height + 4
    g.save(out, quality=90)
    print(out)


def main(before_dir, tag, before_label="1.0.0 as tested"):
    for body in ("himbo", "cbbe"):
        old = panels(os.path.join(before_dir, "%s_set.jpg" % body), 3)
        new = panels(os.path.join(C.PROOF, "%s_set.jpg" % body), 3)
        rows = []
        for v, a, b in zip(("front", "side", "back"), old, new):
            rows.append([labelled(a, "BEFORE (%s) - %s %s" % (before_label, body.upper(), v), (120, 40, 40)),
                         labelled(b, "AFTER (fit revision) - %s %s" % (body.upper(), v), (40, 100, 50))])
        grid(rows, os.path.join(C.PROOF, "compare_%s_%s_set.jpg" % (tag, body)))
        rows = []
        for what in ("clasp", "cloak", "shoulderside", "shoulders", "sleeve", "hands", "legs", "rear", "knee"):
            a = os.path.join(C.PROOF, "before_%s_%s.jpg" % (body, what))
            b = os.path.join(C.PROOF, "after_%s_%s.jpg" % (body, what))
            if not (os.path.isfile(a) and os.path.isfile(b)):
                continue
            ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
            h = 300
            ia = ia.resize((int(ia.width * h / ia.height), h))
            ib = ib.resize((int(ib.width * h / ib.height), h))
            rows.append([labelled(ia, "BEFORE - %s %s" % (body.upper(), what), (120, 40, 40)),
                         labelled(ib, "AFTER - %s %s" % (body.upper(), what), (40, 100, 50))])
        grid(rows, os.path.join(C.PROOF, "compare_%s_%s_closeups.jpg" % (tag, body)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
