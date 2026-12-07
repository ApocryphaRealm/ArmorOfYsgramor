# Changelog - Armor of Ysgramor

## Unreleased - first release

### Added
- Six armour pieces - Helmet, Armor, Gauntlets, Boots, Pauldrons and Cloak of Ysgramor - at Ebony tier, heavy armour.
- Male meshes fitted to HIMBO and female meshes fitted to CBBE 3BA, prebuilt at the default shape (HIMBO Default,
  3BA zeroed sliders), with BodySlide projects and slider groups for both bodies.
- The cloak is an FSMP / HDT-SMP object: a 5 x 5 chain of cape bones under the spine, colliding with a hidden
  proxy of the body.
- Two texture sets in the installer: PBR for Community Shaders (True PBR) and standard textures.
- Recipes at the forge (Ebony Smithing and owning the piece) and tempering with one ebony ingot.
- Ysgramor's Tomb: once Glory of the Dead is complete, Ysgramor lies in the opened sarcophagus wearing the set, the
  cloak in his inventory; an installer option opens the tomb without the Companions questline. No cell or placed
  reference of the game is overridden.

### Fixed (before release, from the first proof renders)
- Gauntlets: the hand now sits on the hand. The model's closed fist covered the wrist while the body's open hand
  hung below it; the gauntlet is now a leather glove shaped as the body's own hand, weighted to the hand and finger
  bones, under the original cuff.
- Pauldrons cap the shoulders and follow the upper arm, their layered plates running down the outside of the arm
  from shoulder to elbow instead of lying flat on the front of the chest.
- Cloak: hangs from the upper back behind the pauldrons, to below the knee, instead of being draped over the
  shoulders and round the neck. It is the model's own back panel at one uniform scale, moved as a whole to clear the
  armour - nothing is stretched. Its SMP collision body follows the armoured outline.
- Cloak physics (first in-game test): the cloak no longer collapses into a twisted flap at the hip. It started the
  simulation inside the body's collision margin; it now starts at least 2 units clear, with the collision margins of
  a known-working FSMP cape, and its five bone chains spread across its own width at the back instead of two of them
  sitting in front of the chest.
- Armor: a rear fauld of three leather tassets, matching the front panel, now covers the buttocks.
- Dropped pieces fall to the ground: the ground models carry their collision on the root node, as the game's own
  armour ground models do, instead of floating where they were dropped.
- Armor: black leather sleeves and trousers under the plate, part of the chest piece and weighted exactly as the body
  under them, so no bare skin shows on the arms, hips, thighs or between the legs; the sleeves run down into the
  gauntlets' cuffs and the trousers into the greaves. The skin under the leather is no longer drawn.
- Pauldrons: the upper arm now sits inside the stack of lames - the plates are drawn in round the arm, level by
  level, instead of standing out beside it.
- Gauntlets: the cuff runs further up the forearm to meet the sleeve, and steel plates on the back of the hand and
  on every finger segment, each bound to its own finger bone, so the fingers bend joint by joint.
- Cloak: fastened by two round silver brooches with a band of blue runes on the front of the chest, a leather strap
  from each top corner of the cloak over the shoulder to its brooch; the cloak still hangs straight down the back
  from under the pauldrons, unstretched.
- Greaves: the knee cop sits on the knee and the thigh plate runs up the thigh to the hip, weighted to thigh, calf
  and foot so the leg bends at the knee.
