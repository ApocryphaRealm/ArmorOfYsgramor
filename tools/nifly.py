"""Load PyNifly's standalone NIF library (the Blender add-on's pyn package) outside Blender."""
import os
import sys

PYNIFLY = os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender", "5.2", "scripts", "addons", "io_scene_nifly")
sys.path.insert(0, PYNIFLY)
from pyn.pynifly import NifFile  # noqa: E402
from pyn import pynifly as P  # noqa: E402,F401

NifFile.Load(os.path.join(PYNIFLY, "NiflyDLL.dll"))
