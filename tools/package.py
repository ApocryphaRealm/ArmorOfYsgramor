#!/usr/bin/env python3
r"""Assemble the FOMOD package of Armor of Ysgramor from the build stage.

    py -3 package.py [<out root>]

The version is read from the repo's VERSION file (written by version-gate, never by hand). The stage is
build\stage\ as the other tools leave it:
    core\           ArmorOfYsgramor.esp, Scripts\*.pex, SKSE\Plugins\hdtSkinnedMeshConfigs\...   (build_plugin.py,
                    compile-papyrus, export_nif.py)
    nocompanions\   the optional plugin                                                           (build_plugin.py)
    std\            meshes, textures, CalienteTools - standard textures                          (export_nif.py, make_textures.py)
    pbr\            the same with True PBR shaders and textures\pbr\                              (pbr_convert.py, make_textures.py)
Package:
    <out root>\Armor of Ysgramor <V>\
        fomod\info.xml (version stamped), fomod\ModuleConfig.xml, fomod\images\*.jpg
        Common\        plugin, scripts and their sources, SMP XML, README.txt, NOTICE.md, LICENSE.txt
        Standard\      std\
        PBR\           pbr\
        NoCompanions\  the optional plugin
"""
import os
import re
import shutil
import sys
import xml.dom.minidom

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE = os.path.join(REPO, "build", "stage")
OUT_ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\Claude output\7. current test builds\Skyrim - Armor of Ysgramor"

ver = open(os.path.join(REPO, "VERSION"), encoding="utf-8").read().strip()
if not re.fullmatch(r"\d+\.\d+\.\d+", ver):
    sys.exit("VERSION holds %r, not X.Y.Z" % ver)
pkg = os.path.join(OUT_ROOT, "Armor of Ysgramor %s" % ver)
if os.path.exists(pkg):
    shutil.rmtree(pkg)


def copytree(src, dst):
    if not os.path.isdir(src):
        sys.exit("missing stage folder: " + src)
    shutil.copytree(src, dst, dirs_exist_ok=True)


common = os.path.join(pkg, "Common")
copytree(os.path.join(STAGE, "core"), common)
os.makedirs(os.path.join(common, "Source", "Scripts"), exist_ok=True)
for n in os.listdir(os.path.join(REPO, "scripts", "source")):
    if n.endswith(".psc"):
        shutil.copy2(os.path.join(REPO, "scripts", "source", n), os.path.join(common, "Source", "Scripts", n))
readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
readme = re.sub(r"(?m)^Version \d+\.\d+\.\d+", "Version " + ver, readme)
open(os.path.join(common, "README.txt"), "w", encoding="utf-8", newline="\r\n").write(readme)
shutil.copy2(os.path.join(REPO, "NOTICE.md"), os.path.join(common, "NOTICE.md"))
shutil.copy2(os.path.join(REPO, "LICENSE"), os.path.join(common, "LICENSE.txt"))

copytree(os.path.join(STAGE, "std"), os.path.join(pkg, "Standard"))
copytree(os.path.join(STAGE, "pbr"), os.path.join(pkg, "PBR"))
copytree(os.path.join(STAGE, "nocompanions"), os.path.join(pkg, "NoCompanions"))

fom = os.path.join(pkg, "fomod")
copytree(os.path.join(REPO, "fomod"), fom)
info = open(os.path.join(fom, "info.xml"), encoding="utf-8").read()
info = re.sub(r"<Version>[^<]*</Version>", "<Version>%s</Version>" % ver, info)
open(os.path.join(fom, "info.xml"), "w", encoding="utf-8").write(info)
for x in ("info.xml", "ModuleConfig.xml"):
    xml.dom.minidom.parse(os.path.join(fom, x))          # raises on malformed XML

# every folder the installer names must exist and be non-empty; every image must exist
mc = open(os.path.join(fom, "ModuleConfig.xml"), encoding="utf-8").read()
for src in re.findall(r'source="([^"]+)"', mc):
    p = os.path.join(pkg, src)
    if not (os.path.isdir(p) and any(os.scandir(p))):
        sys.exit("installer names a missing or empty folder: " + src)
for img in re.findall(r'<image path="([^"]+)"', mc):
    if not os.path.isfile(os.path.join(pkg, img)):
        sys.exit("installer names a missing image: " + img)

total = 0
for d, _, fs in os.walk(pkg):
    for f in fs:
        total += os.path.getsize(os.path.join(d, f))
print("built %s  (%d files, %.1f MB)" % (pkg, sum(len(fs) for _, _, fs in os.walk(pkg)), total / 1048576))
