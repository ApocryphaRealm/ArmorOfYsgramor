#!/usr/bin/env python3
r"""Build ArmorOfYsgramor.esp (and the optional "ArmorOfYsgramor - No Companions requirement.esp") from scratch.

    py -3 build_plugin.py <out dir for the main plugin> <out dir for the optional plugin>

One master, Skyrim.esm. ESL-flagged; every form id of ours is in 0x800-0xFFF. Nothing of the game's is overridden:
the build refuses a plugin that carries any world-type record of a master (walk_output).

THE ARMOUR - six ARMO + six ARMA, cloned from Skyrim.esm's own Ebony pieces so every structural subrecord (keywords,
sounds, races, priorities, weight-slider flags, impact data) is vanilla's; what changes is named here:
    helmet, cuirass, gauntlets, boots   Ebony stats as vanilla (rating, weight, value, ArmorHeavy, ArmorMaterialEbony)
    pauldrons (slot 57)                 cloned from the Ebony gauntlets, ArmorGauntlets keyword removed, rating 8, weight 4
    cloak (slot 46)                     cloned from the Ebony cuirass, ArmorCuirass keyword removed, rating 3, weight 3
  The helmet claims Hair, LongHair, Circlet and Ears (31 41 42 43) so long hair is hidden (lesson carried over from the
  project's Ysgramor's Armor addon, 2026-11-11). Localized strings in the vanilla records (FULL, DESC) are replaced by
  our own zstrings / dropped; texture-hash subrecords (MO*T) are dropped with the vanilla paths they described.
  Meshes: armor\ArmorOfYsgramor\m|f\<piece>_1.nif (HIMBO / CBBE 3BA), world model armor\ArmorOfYsgramor\<piece>_go.nif.
  First person: the third-person mesh for cuirass and gauntlets and boots, none for helmet, pauldrons and cloak.

RECIPES - forge (Ebony Smithing perk AND owning the piece already) and armour table (1 ebony ingot), conditions built
byte-for-byte as Skyrim.esm's RecipeArmorEbonyCuirass / TemperArmorEbonyCuirass (verify_conditions refuses otherwise).

THE TOMB - the logic of the project's Ysgramor's Armor addon, rebuilt on our own records:
    QUST AOY_TombQuest     start-game enabled; ArmorOfYsgramorTombQuest polls every 5 s and, once Glory of the Dead
                           (C06) is complete (or the seal global is 0), lays the body in the sarcophagus and fades the
                           lid and one bridge cage piece away while the player is in the tomb. Alias 0 "Player"
                           (forced PlayerRef) runs ArmorOfYsgramorTombPlayer, which re-arms the poll on every load.
    CELL AOY_HoldingCell   an interior of our own, never visited; ACHR AOY_YsgramorCorpseRef waits there (starts dead,
                           persistent, initially disabled, vanilla's saved ragdoll pose).
    NPC_ AOY_YsgramorCorpse  a clone of TreasCorpseDraugrMale named Ysgramor, wearing helmet, cuirass, gauntlets, boots
                           and pauldrons (OTFT AOY_YsgramorOutfit); the cloak lies in his inventory.
    ARMA x5 (draugr)       each worn piece also has an armature whose PRIMARY race is DraugrRace (the only arrangement
                           vanilla uses to put armour on a draugr - the addon's corpse rendered naked without it).
    GLOB AOY_TombSealUntilGlory  constant, 1 here, 0 in the optional plugin (tomb open without the Companions).
Every vanilla fact the script depends on is re-read from Skyrim.esm on each build (check_tomb_facts).
"""
import math
import os
import re
import struct
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
_ESM = [os.environ.get("SKYRIM_ESM", ""), r"D:\modlists\Njordlinger\Stock Game\Data\Skyrim.esm",
        r"C:\Modlists\Apostasy\Stock Game\Data\Skyrim.esm",
        r"C:\SteamLibrary\steamapps\common\Skyrim Special Edition\Data\Skyrim.esm"]
SKYRIM_ESM = next((c for c in _ESM if c and os.path.isfile(c)), None)
PLUGIN = "ArmorOfYsgramor.esp"
OPTIONAL = "ArmorOfYsgramor - No Companions requirement.esp"
AUTHOR = b"ApocryphaRealm\x00"
FORM_VERSION = 44
HEDR_VERSION = 1.71

# ---- vanilla form ids (Skyrim.esm) - each is checked against its EditorID on every build (check_vanilla)
VANILLA = {
    "IngotEbony": 0x0005AD9D, "Leather01": 0x000DB5D2, "LeatherStrips": 0x000800E4,
    "EbonySmithing": 0x000CB412, "ArcaneBlacksmith": 0x0005218E,
    "CraftingSmithingForge": 0x00088105, "CraftingSmithingArmorTable": 0x000ADB78,
    "DraugrRace": 0x00000D53, "TreasCorpseDraugrMale": 0x0005AFA6,
}
EBONY_ARMO_EDID = {"helmet": "ArmorEbonyHelmet", "cuirass": "ArmorEbonyCuirass", "gauntlets": "ArmorEbonyGauntlets",
                   "boots": "ArmorEbonyBoots", "pauldrons": "ArmorEbonyGauntlets", "cloak": "ArmorEbonyCuirass"}
REMOVE_KW = {"pauldrons": "ArmorGauntlets", "cloak": "ArmorCuirass"}
SLOTS = {"helmet": [31, 41, 42, 43], "pauldrons": [57], "cloak": [46]}          # ARMO
# ARMA: the open-face pattern of vanilla's Steel / Iron helmets (31 + LongHair 41 + Ears 43 - the face stays; the
# Ebony helm's slot 30 is for a closed helm), so the helmet NIF's partition is 131 (SBP_131_HAIR): a partition must be
# one of the armature's slots or the shape is not drawn.
ARMA_SLOTS = {"helmet": [31, 41, 43], "pauldrons": [57], "cloak": [46]}
STATS = {"pauldrons": (8, 4.0, 260), "cloak": (3, 3.0, 150)}     # rating, weight, value (others: vanilla Ebony)
NAMES = {"helmet": "Helmet of Ysgramor", "cuirass": "Armor of Ysgramor", "gauntlets": "Gauntlets of Ysgramor",
         "boots": "Boots of Ysgramor", "pauldrons": "Pauldrons of Ysgramor", "cloak": "Cloak of Ysgramor"}
EDNAME = {"helmet": "Helmet", "cuirass": "Cuirass", "gauntlets": "Gauntlets", "boots": "Boots",
          "pauldrons": "Pauldrons", "cloak": "Cloak"}
PIECES = ["helmet", "cuirass", "gauntlets", "boots", "pauldrons", "cloak"]
WORN = ["helmet", "cuirass", "gauntlets", "boots", "pauldrons"]
FIRST_PERSON = {"cuirass", "gauntlets", "boots"}
RECIPE = {"helmet": [("IngotEbony", 3), ("LeatherStrips", 2)], "cuirass": [("IngotEbony", 5), ("LeatherStrips", 3)],
          "gauntlets": [("IngotEbony", 2), ("LeatherStrips", 1)], "boots": [("IngotEbony", 2), ("LeatherStrips", 1)],
          "pauldrons": [("IngotEbony", 2), ("LeatherStrips", 1)],
          "cloak": [("Leather01", 3), ("LeatherStrips", 2), ("IngotEbony", 1)]}
MESH = "armor\\ArmorOfYsgramor\\"

# ---- form ids of ours (ESL range), fixed so a later build never moves a record a save knows
FID = {}
OWN = 0x01000000          # our records' load-order byte inside the file: one master (Skyrim.esm) -> 01
_n = 0x800
for p in PIECES:
    FID["ARMO_" + p] = _n; _n += 1
for p in PIECES:
    FID["ARMA_" + p] = _n; _n += 1
for p in WORN:
    FID["ARMAD_" + p] = _n; _n += 1
for p in PIECES:
    FID["COBJ_" + p] = _n; _n += 1
    FID["TEMP_" + p] = _n; _n += 1
for k in ("OTFT", "NPC_", "ACHR", "QUST", "CELL", "GLOB"):
    FID[k] = _n; _n += 1
NEXT_ID = _n
FID = {k: OWN | v for k, v in FID.items()}

# ---- the tomb (Skyrim.esm facts, checked by check_tomb_facts)
TOMB_CELL, TOMB_ZONE = 0x00015254, 0x0003EC91
LID_REF, LID_BASE = 0x000AF824, 0x00034CE3
CAGE_REF, CAGE_BASE = 0x000D83AB, 0x00034019
SARC_REF, SARC_BASE = 0x00033DFE, 0x00034CE1
SARC_ORIGIN = (895.26, -358.02, -1350.99)
C06_QUEST, C06_DONE_STAGE = 0x0001CEF6, 200
PLAYER_REF = 0x00000014
CORPSE_POS = (909.66, -362.16, -1310.44)
CORPSE_ROTZ = 1.8792
RAGDOLL = os.path.join(HERE, "data", "ysgramor-corpse-ragdoll.bin")
QUEST_PSC = os.path.join(REPO, "scripts", "source", "ArmorOfYsgramorTombQuest.psc")
FLAG_PERSISTENT, FLAG_DISABLED, FLAG_STARTS_DEAD, FLAG_CONSTANT, FLAG_ESL = 0x400, 0x800, 0x200, 0x40, 0x200

VANILLA_CTDA = {
    "craft_ebony": "000000000000803fc001540012b40c00000000000000000000000000ffffffff",
    "temper_ench": "210000000000803f9302540000000000000000000000000000000000ffffffff",
    "temper_arcane": "000000000000803fc00154008e210500000000000000000000000000ffffffff",
}


# ------------------------------------------------------------------ record helpers
def sub(tag, data):
    if len(data) > 0xFFFF:
        raise SystemExit("subrecord %s too large" % tag)
    return tag + struct.pack("<H", len(data)) + data


def record(tag, formid, data, flags=0, form_version=FORM_VERSION):
    return tag + struct.pack("<IIIIHH", len(data), flags, formid, 0, form_version, 0) + data


def group(label, gtype, payload):
    return b"GRUP" + struct.pack("<I", len(payload) + 24) + label + struct.pack("<iIHH", gtype, 0, 0, 0) + payload


def zs(s):
    return s.encode("cp1252") + b"\x00"


def ctda(op, value, func, p1=0, p2=0):
    return sub(b"CTDA", struct.pack("<B3sfH2sIIiii", op, b"\x00" * 3, value, func, b"\x54\x00", p1, p2, 0, 0, -1))


def verify_conditions():
    for name, built in (("craft_ebony", ctda(0x00, 1.0, 448, VANILLA["EbonySmithing"])),
                        ("temper_ench", ctda(0x21, 1.0, 659)),
                        ("temper_arcane", ctda(0x00, 1.0, 448, VANILLA["ArcaneBlacksmith"]))):
        if built[6:].hex() != VANILLA_CTDA[name]:
            raise SystemExit("CTDA mismatch for %s" % name)


def wstr(s):
    return struct.pack("<H", len(s)) + s


def vmad_script(script, props):
    b = struct.pack("<hhH", 5, 2, 1) + wstr(script) + struct.pack("<BH", 0, len(props))
    for name, kind, value in props:
        if kind == "object":
            b += wstr(name) + struct.pack("<BB", 1, 1) + struct.pack("<HhI", 0, -1, value)
        elif kind == "int":
            b += wstr(name) + struct.pack("<BB", 3, 1) + struct.pack("<i", value)
        else:
            raise ValueError(kind)
    return b


# ------------------------------------------------------------------ reading Skyrim.esm
class Esm:
    def __init__(self, path):
        self.d = open(path, "rb").read()
        self.by_fid = {}
        self.edid = {}

    def index(self, types, want=None):
        self.want = want
        d = self.d
        off = 24 + struct.unpack_from("<I", d, 4)[0]
        while off < len(d):
            size = struct.unpack_from("<I", d, off + 4)[0]
            label = d[off + 8:off + 12]
            if label in types:
                self._walk(off + 24, off + size, 0, 0)
            off += size

    def _walk(self, off, end, gtype, glabel):
        d = self.d
        while off + 24 <= end:
            typ = d[off:off + 4]
            size = struct.unpack_from("<I", d, off + 4)[0]
            if typ == b"GRUP":
                self._walk(off + 24, off + size, struct.unpack_from("<i", d, off + 12)[0],
                           struct.unpack_from("<I", d, off + 8)[0])
                off += size
                continue
            fl, fid = struct.unpack_from("<II", d, off + 8)
            if self.want is not None and typ in (b"REFR", b"ACHR", b"PGRE", b"NAVM", b"LAND", b"PHZD") \
                    and fid not in self.want:
                off += 24 + size
                continue
            fv = struct.unpack_from("<H", d, off + 20)[0]
            data = d[off + 24:off + 24 + size]
            if fl & 0x00040000:
                data = zlib.decompress(data[4:])
            subs = []
            i = 0
            while i + 6 <= len(data):
                t = data[i:i + 4]
                sz = struct.unpack_from("<H", data, i + 4)[0]
                subs.append((t, data[i + 6:i + 6 + sz]))
                i += 6 + sz
            self.by_fid[fid] = dict(type=typ, flags=fl, fv=fv, subs=subs, gtype=gtype, glabel=glabel)
            for t, v in subs:
                if t == b"EDID":
                    self.edid[v.rstrip(b"\x00").decode("cp1252")] = fid
                    break
            off += 24 + size

    def get(self, fid, typ):
        r = self.by_fid.get(fid)
        if r is None or r["type"] != typ:
            raise SystemExit("%s 0x%08X not found in Skyrim.esm" % (typ.decode(), fid))
        return r


def check_vanilla(esm):
    for ed, fid in VANILLA.items():
        if esm.edid.get(ed) != fid:
            raise SystemExit("Skyrim.esm: %s is 0x%08X, expected 0x%08X" % (ed, esm.edid.get(ed, 0), fid))


def check_tomb_facts(esm):
    def ref(fid, base, persistent):
        r = esm.get(fid, b"REFR")
        s = dict(r["subs"])
        want_group = 8 if persistent else 9
        if struct.unpack("<I", s[b"NAME"])[0] != base or r["glabel"] != TOMB_CELL or r["gtype"] != want_group \
                or bool(r["flags"] & FLAG_PERSISTENT) != persistent:
            raise SystemExit("REFR 0x%08X is not what the tomb script expects" % fid)
        return s
    ref(LID_REF, LID_BASE, False)
    ref(CAGE_REF, CAGE_BASE, False)
    s = ref(SARC_REF, SARC_BASE, True)
    pos = struct.unpack("<3f", s[b"DATA"][:12])
    if any(abs(a - b) > 0.01 for a, b in zip(pos, SARC_ORIGIN)):
        raise SystemExit("NorSarcophagusBottom moved: %s" % (pos,))
    cur, flags = None, {}
    for t, v in esm.get(C06_QUEST, b"QUST")["subs"]:
        if t == b"INDX":
            cur = struct.unpack("<H", v[:2])[0]
        elif t == b"QSDT" and cur is not None:
            flags[cur] = v[0]
    if not flags.get(C06_DONE_STAGE, 0) & 1:
        raise SystemExit("C06 stage 200 no longer completes the quest")
    if not dict(esm.get(TOMB_ZONE, b"ECZN")["subs"])[b"DATA"][10] & 1:
        raise SystemExit("the tomb's encounter zone no longer has Never Resets")
    text = open(QUEST_PSC, encoding="utf-8").read()
    for name, value in (("BodyX", CORPSE_POS[0]), ("BodyY", CORPSE_POS[1]), ("BodyZ", CORPSE_POS[2]),
                        ("BodyAngleZ", math.degrees(CORPSE_ROTZ))):
        m = re.search(r"Float Property " + name + r" = (-?[0-9.]+) AutoReadOnly", text)
        if not m or abs(float(m.group(1)) - value) > 0.01:
            raise SystemExit("%s: %s differs from the generator" % (QUEST_PSC, name))


# ------------------------------------------------------------------ armour
def slot_bits(slots):
    b = 0
    for s in slots:
        b |= 1 << (s - 30)
    return b


def obnd(piece):
    """bounds of the ground model: the HIMBO fit, centred as write_go centres it"""
    sys.path.insert(0, HERE)
    import common as C
    vs = []
    for sd in C.SIDES:
        p = os.path.join(C.FIT, "himbo", "%s_%s.npz" % (piece, sd))
        if os.path.isfile(p):
            vs.append(np.load(p)["v"])
    V = np.concatenate(vs)
    h = (V.max(0) - V.min(0)) / 2
    h = np.ceil(h).astype(int)
    return struct.pack("<6h", -h[0], -h[1], -h[2], h[0], h[1], h[2])


def build_armour(esm):
    kw_remove = {p: esm.edid[k] for p, k in REMOVE_KW.items()}
    armo_recs, arma_recs, draugr_recs = [], [], []
    for piece in PIECES:
        src = esm.get(esm.edid[EBONY_ARMO_EDID[piece]], b"ARMO")
        src_arma_fid = [struct.unpack("<I", v)[0] for t, v in src["subs"] if t == b"MODL" and len(v) == 4][0]
        arma_src = esm.get(src_arma_fid, b"ARMA")
        # ---- ARMA (humans)
        out = []
        for t, v in arma_src["subs"]:
            if t == b"EDID":
                v = zs("AOY_%sAA" % EDNAME[piece])
            elif t in (b"BOD2", b"BODT") and piece in ARMA_SLOTS:     # vanilla ARMA (form 39/40) carry BODT
                v = struct.pack("<I", slot_bits(ARMA_SLOTS[piece])) + v[4:]
            elif t == b"MOD2":
                v = zs(MESH + "m\\%s_1.nif" % piece)
            elif t == b"MOD3":
                v = zs(MESH + "f\\%s_1.nif" % piece)
            elif t in (b"MOD4", b"MOD5", b"MO2T", b"MO3T", b"MO4T", b"MO5T", b"MO2S", b"MO3S", b"MO4S", b"MO5S"):
                continue                      # first-person paths are written fresh below; hashes go with vanilla's
            out.append((t, v))
        tags = [t for t, _ in out]
        if piece in FIRST_PERSON:
            i = tags.index(b"MOD3") + 1
            out[i:i] = [(b"MOD4", zs(MESH + "m\\%s_1.nif" % piece)), (b"MOD5", zs(MESH + "f\\%s_1.nif" % piece))]
        arma_body = b"".join(sub(t, v) for t, v in out)
        arma_recs.append(record(b"ARMA", FID["ARMA_" + piece], arma_body, form_version=arma_src["fv"]))
        if piece in WORN:
            dr = []
            for t, v in out:
                if t == b"EDID":
                    v = zs("AOY_%sDraugrAA" % EDNAME[piece])
                elif t == b"RNAM":
                    v = struct.pack("<I", VANILLA["DraugrRace"])
                elif t == b"MODL" and len(v) == 4:
                    continue
                dr.append((t, v))
            draugr_recs.append(record(b"ARMA", FID["ARMAD_" + piece], b"".join(sub(t, v) for t, v in dr),
                                      form_version=arma_src["fv"]))
        # ---- ARMO
        out = []
        modl_done = False
        for t, v in src["subs"]:
            if t == b"EDID":
                v = zs("AOY_%s" % EDNAME[piece])
            elif t == b"OBND":
                v = obnd(piece)
            elif t == b"FULL":
                v = zs(NAMES[piece])
            elif t == b"DESC":
                continue
            elif t in (b"MOD2", b"MOD4"):
                v = zs(MESH + "%s_go.nif" % piece)
            elif t in (b"MO2T", b"MO4T", b"MO2S", b"MO4S", b"ICON", b"MICO", b"ICO2", b"MIC2"):
                continue
            elif t == b"BOD2" and piece in SLOTS:
                v = struct.pack("<I", slot_bits(SLOTS[piece])) + v[4:]
            elif t == b"KWDA" and piece in kw_remove:
                ks = [k for k in struct.unpack("<%dI" % (len(v) // 4), v) if k != kw_remove[piece]]
                v = struct.pack("<%dI" % len(ks), *ks)
            elif t == b"KSIZ" and piece in kw_remove:
                kw = [vv for tt, vv in src["subs"] if tt == b"KWDA"][0]
                n = sum(1 for k in struct.unpack("<%dI" % (len(kw) // 4), kw) if k != kw_remove[piece])
                v = struct.pack("<I", n)
            elif t == b"MODL" and len(v) == 4:
                if modl_done:
                    continue
                modl_done = True
                out.append((b"MODL", struct.pack("<I", FID["ARMA_" + piece])))
                if piece in WORN:
                    out.append((b"MODL", struct.pack("<I", FID["ARMAD_" + piece])))
                continue
            elif t == b"DATA" and piece in STATS:
                v = struct.pack("<if", STATS[piece][2], STATS[piece][1])
            elif t == b"DNAM" and piece in STATS:
                v = struct.pack("<i", STATS[piece][0] * 100)
            out.append((t, v))
        if b"FULL" not in [t for t, _ in out]:
            raise SystemExit("vanilla %s had no FULL" % piece)
        armo_recs.append(record(b"ARMO", FID["ARMO_" + piece], b"".join(sub(t, v) for t, v in out),
                                form_version=src["fv"]))
    return armo_recs, arma_recs + draugr_recs


def build_recipes():
    v = VANILLA
    out = []
    for piece in PIECES:
        armo = FID["ARMO_" + piece]
        ing = [(v[k], n) for k, n in RECIPE[piece]]
        for kind in ("COBJ", "TEMP"):
            if kind == "COBJ":
                edid, items, station = "AOY_Recipe%s" % EDNAME[piece], ing, v["CraftingSmithingForge"]
                conds = [ctda(0x60, 1.0, 47, armo), ctda(0x00, 1.0, 448, v["EbonySmithing"])]
            else:
                edid, items, station = "AOY_Temper%s" % EDNAME[piece], [(v["IngotEbony"], 1)], v["CraftingSmithingArmorTable"]
                conds = [ctda(0x21, 1.0, 659), ctda(0x00, 1.0, 448, v["ArcaneBlacksmith"])]
            body = sub(b"EDID", zs(edid)) + sub(b"COCT", struct.pack("<I", len(items)))
            for item, n in items:
                body += sub(b"CNTO", struct.pack("<II", item, n))
            body += b"".join(conds) + sub(b"CNAM", struct.pack("<I", armo)) + sub(b"BNAM", struct.pack("<I", station))
            body += sub(b"NAM1", struct.pack("<H", 1))
            out.append(record(b"COBJ", FID[kind + "_" + piece], body))
    return out


# ------------------------------------------------------------------ the tomb
def build_corpse(esm):
    otft = record(b"OTFT", FID["OTFT"], sub(b"EDID", zs("AOY_YsgramorOutfit")) +
                  sub(b"INAM", b"".join(struct.pack("<I", FID["ARMO_" + p]) for p in WORN)))
    src = esm.get(VANILLA["TreasCorpseDraugrMale"], b"NPC_")
    out = []
    for t, v in src["subs"]:
        if t == b"EDID":
            v = zs("AOY_YsgramorCorpse")
        elif t == b"FULL":
            continue
        elif t == b"DOFT":
            v = struct.pack("<I", FID["OTFT"])
        elif t == b"ACBS":
            a = bytearray(v)
            struct.pack_into("<H", a, 18, struct.unpack_from("<H", a, 18)[0] & ~0x0180)
            v = bytes(a)
        elif t == b"COCT":
            v = struct.pack("<I", struct.unpack("<I", v)[0] + 1)     # the cloak joins his own inventory
        out.append((t, v))
        if t == b"CNAM":
            out.append((b"FULL", zs("Ysgramor")))
    tags = [t for t, _ in out]
    cloak = (b"CNTO", struct.pack("<Ii", FID["ARMO_cloak"], 1))
    if b"CNTO" in tags:
        out.insert(len(tags) - tags[::-1].index(b"CNTO"), cloak)
    else:
        i = tags.index(b"AIDT")
        out[i:i] = [(b"COCT", struct.pack("<I", 1)), cloak]
    tags = [t for t, _ in out]
    for need in (b"FULL", b"COCT", b"DOFT"):
        if need not in tags:
            raise SystemExit("corpse NPC_ is missing %s after cloning" % need.decode())
    npc = record(b"NPC_", FID["NPC_"], b"".join(sub(t, v) for t, v in out), form_version=src["fv"])
    ragdoll = open(RAGDOLL, "rb").read()
    if len(ragdoll) != 504:
        raise SystemExit("ragdoll blob is %d bytes, expected 504" % len(ragdoll))
    achr = record(b"ACHR", FID["ACHR"], sub(b"EDID", zs("AOY_YsgramorCorpseRef")) +
                  sub(b"NAME", struct.pack("<I", FID["NPC_"])) + sub(b"XRGD", ragdoll) +
                  sub(b"DATA", struct.pack("<6f", *CORPSE_POS, 0.0, 0.0, CORPSE_ROTZ)),
                  flags=FLAG_STARTS_DEAD | FLAG_PERSISTENT | FLAG_DISABLED)
    return otft, npc, achr


def build_quest():
    vmad = vmad_script(b"ArmorOfYsgramorTombQuest", [
        (b"GloryOfTheDead", "object", C06_QUEST),
        (b"SealUntilGloryOfTheDead", "object", FID["GLOB"]),
        (b"YsgramorsTomb", "object", TOMB_CELL),
        (b"SarcophagusBottom", "object", SARC_REF),
        (b"YsgramorBody", "object", FID["ACHR"]),
        (b"LidFormID", "int", LID_REF),
        (b"CageFormID", "int", CAGE_REF),
    ])
    vmad += struct.pack("<bH", 2, 0) + wstr(b"") + struct.pack("<H", 1)
    vmad += struct.pack("<HhI", 0, 0, FID["QUST"])
    vmad += struct.pack("<hhH", 5, 2, 1) + wstr(b"ArmorOfYsgramorTombPlayer") + struct.pack("<BH", 0, 0)
    body = (sub(b"EDID", zs("AOY_TombQuest")) + sub(b"VMAD", vmad) +
            sub(b"DNAM", struct.pack("<HBBII", 0x0011, 0, 0, 0, 0)) + sub(b"NEXT", b"") +
            sub(b"ANAM", struct.pack("<I", 1)) + sub(b"ALST", struct.pack("<I", 0)) + sub(b"ALID", zs("Player")) +
            sub(b"FNAM", struct.pack("<I", 0)) + sub(b"ALFR", struct.pack("<I", PLAYER_REF)) +
            sub(b"VTCK", struct.pack("<I", 0)) + sub(b"ALED", b""))
    return record(b"QUST", FID["QUST"], body)


def seal_global(fid, value):
    return record(b"GLOB", fid, sub(b"EDID", zs("AOY_TombSealUntilGlory")) + sub(b"FNAM", b"s") +
                  sub(b"FLTV", struct.pack("<f", value)), flags=FLAG_CONSTANT)


def holding_cell(achr):
    cell = record(b"CELL", FID["CELL"], sub(b"EDID", zs("AOY_HoldingCell")) + sub(b"DATA", struct.pack("<H", 1)))
    idx = FID["CELL"] & 0xFFFFFF
    label = struct.pack("<I", FID["CELL"])
    children = group(label, 6, group(label, 8, achr))
    return group(b"CELL", 0, group(struct.pack("<i", idx % 10), 2, group(struct.pack("<i", (idx // 10) % 10), 3,
                                                                          cell + children)))


WORLD_TYPES = {b"CELL", b"WRLD", b"REFR", b"ACHR", b"PGRE", b"PMIS", b"PHZD", b"PARW", b"PBAR", b"PBEA", b"PCON",
               b"PFLA", b"NAVM", b"LAND"}


def walk_output(blob, n_masters=1):
    total, bad, i = 0, [], 0
    while i + 24 <= len(blob):
        typ = blob[i:i + 4]
        size = struct.unpack_from("<I", blob, i + 4)[0]
        total += 1
        if typ == b"GRUP":
            t, b = walk_output(blob[i + 24:i + size], n_masters)
            total += t
            bad += b
            i += size
            continue
        fid = struct.unpack_from("<I", blob, i + 12)[0]
        if typ in WORLD_TYPES and (fid >> 24) < n_masters:
            bad.append("%s 0x%08X" % (typ.decode(), fid))
        if (fid >> 24) >= n_masters and not (0x800 <= (fid & 0xFFFFFF) <= 0xFFF):
            bad.append("%s 0x%08X outside the ESL range" % (typ.decode(), fid))
        i += 24 + size
    return total, bad


def tes4(count, next_id, desc, masters):
    body = sub(b"HEDR", struct.pack("<fiI", HEDR_VERSION, count, next_id)) + sub(b"CNAM", AUTHOR) + sub(b"SNAM", zs(desc))
    for m in masters:
        body += sub(b"MAST", zs(m)) + sub(b"DATA", struct.pack("<Q", 0))
    return record(b"TES4", 0, body, flags=FLAG_ESL)


def main(out_dir, opt_dir):
    if SKYRIM_ESM is None:
        raise SystemExit("Skyrim.esm not found - set SKYRIM_ESM")
    verify_conditions()
    esm = Esm(SKYRIM_ESM)
    print("indexing Skyrim.esm ...")
    esm.index({b"ARMO", b"ARMA", b"KYWD", b"MISC", b"PERK", b"RACE", b"NPC_", b"QUST", b"ECZN", b"CELL"},
              want={LID_REF, CAGE_REF, SARC_REF})
    check_vanilla(esm)
    check_tomb_facts(esm)
    print("  vanilla form ids and tomb facts verified")
    armo, arma = build_armour(esm)
    cobj = build_recipes()
    otft, npc, achr = build_corpse(esm)
    body = (group(b"GLOB", 0, seal_global(FID["GLOB"], 1.0)) + group(b"ARMO", 0, b"".join(armo)) +
            group(b"ARMA", 0, b"".join(arma)) + group(b"COBJ", 0, b"".join(cobj)) + group(b"OTFT", 0, otft) +
            group(b"NPC_", 0, npc) + group(b"QUST", 0, build_quest()) + holding_cell(achr))
    total, bad = walk_output(body)
    if bad:
        raise SystemExit("refused: " + ", ".join(bad))
    out = tes4(total, NEXT_ID, "Armor of Ysgramor - a heavy armour set found on Ysgramor in his tomb.", ["Skyrim.esm"]) + body
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, PLUGIN)
    open(p, "wb").write(out)
    print("wrote %s (%d bytes, %d records and groups, ids 0x800-0x%X)" % (p, len(out), total, NEXT_ID - 1))
    # optional plugin: the seal global at 0
    ob = group(b"GLOB", 0, seal_global(FID["GLOB"], 0.0))     # index 01 = its second master, our plugin
    t2, _ = walk_output(ob, n_masters=2)
    opt = tes4(t2, 0x800, "Armor of Ysgramor: open Ysgramor's tomb without the Companions questline.",
               ["Skyrim.esm", PLUGIN]) + ob
    os.makedirs(opt_dir, exist_ok=True)
    p2 = os.path.join(opt_dir, OPTIONAL)
    open(p2, "wb").write(opt)
    print("wrote %s (%d bytes)" % (p2, len(opt)))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
