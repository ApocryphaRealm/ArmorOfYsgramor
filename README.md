Armor of Ysgramor
Version 0.0.0

A new six-piece heavy armour set for Ysgramor, the first Harbinger: Helmet, Armor (cuirass), Gauntlets, Boots,
Pauldrons and Cloak of Ysgramor. A standalone mod - its only master is Skyrim.esm.

WHAT IT ADDS
- Six pieces at Ebony tier. Helmet, cuirass, gauntlets and boots carry the vanilla Ebony stats; the pauldrons
  (slot 57, armour 8, weight 4) and the cloak (slot 46, armour 3, weight 3) are extra pieces worn beside them.
- Male meshes fitted to HIMBO, female meshes fitted to CBBE 3BA, prebuilt at the default shape, with BodySlide
  projects for both bodies ("Armor of Ysgramor - HIMBO" and "Armor of Ysgramor - CBBE" in the group filter).
  The helmet is not body-dependent and has no BodySlide project.
- The cloak moves with FSMP / HDT-SMP physics and collides with the body; without SMP it hangs still.
- Two texture choices in the installer: PBR for Community Shaders (True PBR), or standard textures for any game.
- Crafting at a forge once you own the piece and have Ebony Smithing; tempering with one ebony ingot.
- The set is found in Ysgramor's Tomb: once Glory of the Dead is complete, the sarcophagus opens and Ysgramor lies
  in it wearing the set, the cloak in his inventory. The installer's "From the start" option opens the tomb without
  the Companions questline. The plugin overrides no cell, worldspace or placed reference of the game; the tomb
  is opened at run time by a small quest script.

REQUIREMENTS
- Skyrim Special Edition or Anniversary Edition.
- For the cloak's physics: FSMP (Faster HDT-SMP) and its requirements. Optional.
- For the PBR option: Community Shaders with True PBR.
- For other body shapes: BodySlide and Outfit Studio, with HIMBO and/or CBBE 3BA installed.

INSTALL
Install with a mod manager (the package is a FOMOD installer). To rebuild the meshes for your own body shape,
open BodySlide, pick the group "Armor of Ysgramor - HIMBO" or "Armor of Ysgramor - CBBE", choose your preset and
batch build.

CONSOLE
help "of Ysgramor" 4 lists the pieces and their form ids for player.additem.

SOURCE AND LICENSE
Source: https://github.com/ApocryphaRealm/ArmorOfYsgramor - the plugin and every mesh and texture are generated
by the Python tools in tools\ (see NOTICE.md for what is whose and under which terms).
