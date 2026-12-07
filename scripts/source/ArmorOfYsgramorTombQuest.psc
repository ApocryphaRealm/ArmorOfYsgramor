ScriptName ArmorOfYsgramorTombQuest Extends Quest
{Armor of Ysgramor - opens Ysgramor's sarcophagus once Glory of the Dead is complete.

 The plugin overrides no cell, worldspace or placed reference of the game (1.0.2; 1.0.1 overrode
 the tomb cell and two of its references, so any mod that edits the tomb conflicted with it). The
 tomb is changed at run time instead, by this script on a small start-game-enabled quest of the
 mod's own:

   * Ysgramor's body is a reference of this mod, kept disabled in a holding cell of its own. The
     first time the player is in the tomb with the quest complete it is moved into the sarcophagus
     and enabled, with the tomb already loaded around it. If it is ever found out of the sarcophagus
     while the player is in the tomb, it is laid back (at most ReturnsPerVisit times a visit).
   * The sarcophagus lid and one bridge cage piece are vanilla references that are not persistent,
     so they exist in memory only while the tomb is loaded. Whenever the player is in the tomb and
     the quest is complete, they are disabled (with a fade). The game keeps that in the save, and
     the tomb's encounter zone never resets.

 A player alias (ArmorOfYsgramorTombPlayer.psc) re-arms the poll on every game load, so a save
 written before the poll was first armed still opens the tomb (1.0.2).

 The check is a single update every few seconds: is Glory of the Dead complete (stage 200, the
 stage that completes it, or the completed flag - console completequest sets only the flag), and
 is the player in the tomb. It covers every way the state can arrive: the quest finishing while
 the player stands in the tomb, a save made after it finished, and the mod installed on a save that
 finished it long ago.}

Quest Property GloryOfTheDead Auto
{C06, Glory of the Dead (Skyrim.esm).}

GlobalVariable Property SealUntilGloryOfTheDead Auto
{AOY_TombSealUntilGlory, a CONSTANT global of this mod: 1 (the main plugin's value) keeps the
 tomb sealed until Glory of the Dead is complete; 0 opens it with no Companions questline. The optional
 plugin "ArmorOfYsgramor - No Companions requirement.esp" sets it to 0 (1.1.0). Constant, so its value
 is always the loaded plugins' and never one kept in a save - switching the optional plugin on or off
 applies to an existing save as well.}

Cell Property YsgramorsTomb Auto
{YsgramorsTomb01 (Skyrim.esm) - the tomb's one interior cell.}

ObjectReference Property SarcophagusBottom Auto
{NorSarcophagusBottom in the tomb (Skyrim.esm) - a PERSISTENT reference, so it can always be
 reached; the body is moved to it.}

Actor Property YsgramorBody Auto
{The mod's own Ysgramor corpse, starts dead and disabled in the mod's holding cell.}

Int Property LidFormID Auto
{The sarcophagus lid (NorSarcophagusTop) - a temporary reference, looked up only while loaded.}

Int Property CageFormID Auto
{The bridge cage piece (NorBridgeCageMid01) - likewise.}

Float Property PollSeconds = 5.0 AutoReadOnly

; The portcullis in the entrance chamber (REFR 000AB10B, Skyrim.esm, persistent, NorPortcullisSCRIPT). The game opens
; it only when Wuuthrad is placed on Ysgramor's statue (C06YsgramorStatueScript, TombDoor), and Wuuthrad comes from the
; Companions questline - so without the questline the burial chamber cannot be reached (Fable review, 2026-11-10).
Int Property TombDoorFormID = 700683 AutoReadOnly       ; 0x000AB10B

; Where the body lies, in the tomb's own coordinates: vanilla's corpse-in-sarcophagus offset, read
; from Skyrim.esm by the generator (toolsbuild_plugin.py, CORPSE_POS / CORPSE_ROTZ).
Float Property BodyX = 909.66 AutoReadOnly
Float Property BodyY = -362.16 AutoReadOnly
Float Property BodyZ = -1310.44 AutoReadOnly
Float Property BodyAngleZ = 107.67 AutoReadOnly

; The body rests up to about 55 units from the sarcophagus's origin in place; vanilla's sarcophagus
; corpses all lie within 90. A body further away than that has left the sarcophagus.
Float Property InPlaceDistance = 90.0 AutoReadOnly
Int Property ReturnsPerVisit = 3 AutoReadOnly

Bool BodyPlaced = False
Int ReturnsThisVisit = 0

Bool Function QuestComplete()
    If SealUntilGloryOfTheDead != None && SealUntilGloryOfTheDead.GetValue() == 0.0
        Return True                                 ; the No Companions requirement plugin is active
    EndIf
    If GloryOfTheDead == None
        Return False
    EndIf
    Return GloryOfTheDead.IsCompleted() || GloryOfTheDead.GetStageDone(200)
EndFunction

Function LayBody()
    YsgramorBody.Disable()
    YsgramorBody.MoveTo(SarcophagusBottom)
    YsgramorBody.SetPosition(BodyX, BodyY, BodyZ)
    YsgramorBody.SetAngle(0.0, 0.0, BodyAngleZ)
    YsgramorBody.Enable()
EndFunction

; Only called with the player in the tomb. Placed while the tomb was unloaded, the body read the right
; position until the cell's 3D loaded, then lay about 240 units away and 200 lower, 2 of 2 (combined
; run B-20261102-054301-4abb). Placed with the player in the tomb it stayed in the sarcophagus
; (B-20261025-041358-fe3f).
Function PlaceBody()
    If BodyPlaced || YsgramorBody == None || SarcophagusBottom == None
        Return
    EndIf
    LayBody()
    BodyPlaced = True
    Debug.Trace("ArmorOfYsgramorTombQuest: Ysgramor laid in his sarcophagus")
EndFunction

; The same check covers a reload or a re-entry where he falls as the cell's 3D loads. The cap stops a
; body that keeps falling being moved for ever, and it is why a corpse the player drags out comes back
; only a few times.
Function KeepBodyInPlace()
    If !BodyPlaced || YsgramorBody == None || SarcophagusBottom == None || !YsgramorBody.Is3DLoaded()
        Return
    EndIf
    If YsgramorBody.GetDistance(SarcophagusBottom) <= InPlaceDistance || ReturnsThisVisit >= ReturnsPerVisit
        Return
    EndIf
    ReturnsThisVisit += 1
    Debug.Trace("ArmorOfYsgramorTombQuest: body found " + YsgramorBody.GetDistance(SarcophagusBottom) + " from the sarcophagus - laid back, return " + ReturnsThisVisit)
    LayBody()
EndFunction

Function Remove(Int formID)
    ObjectReference ref = Game.GetForm(formID) as ObjectReference
    If ref != None && !ref.IsDisabled()
        ref.Disable(True)
        Debug.Trace("ArmorOfYsgramorTombQuest: disabled tomb reference " + formID)
    EndIf
EndFunction

Bool Function NoCompanionsMode()
    Return SealUntilGloryOfTheDead != None && SealUntilGloryOfTheDead.GetValue() == 0.0
EndFunction

; No Companions mode only: open the entrance portcullis the way its own script does when activated - mark it open
; and put it in its open state, so its OnLoad keeps it open on every later visit, and play the open animation if the
; gate is on screen. It is not disabled (vanilla disables it only after Wuuthrad is placed), so the statue's own
; Wuuthrad path still works if the player does the Companions questline after all.
Function OpenEntranceGate()
    ObjectReference gateRef = Game.GetForm(TombDoorFormID) as ObjectReference
    If gateRef == None || gateRef.IsDisabled()
        Return
    EndIf
    NorPortcullisSCRIPT gate = gateRef as NorPortcullisSCRIPT
    If gate == None || gate.isAlreadyOpen || gate.isOpening
        Return
    EndIf
    gate.isAlreadyOpen = True
    gate.GotoState("downPosition")
    If gateRef.Is3DLoaded()
        gateRef.PlayAnimation("open")
    EndIf
    Debug.Trace("ArmorOfYsgramorTombQuest: entrance portcullis opened (No Companions requirement)")
EndFunction

Function Check()
    If Game.GetPlayer().GetParentCell() != YsgramorsTomb
        ReturnsThisVisit = 0
        Return
    EndIf
    If NoCompanionsMode()
        OpenEntranceGate()
    EndIf
    If QuestComplete()
        KeepBodyInPlace()
        PlaceBody()
        Remove(LidFormID)
        Remove(CageFormID)
    EndIf
EndFunction

; The poll is (re)armed from three places: OnInit, every game load (the player alias's
; OnPlayerLoadGame, ArmorOfYsgramorTombPlayer.psc), and each update re-arming itself. Arm() is
; idempotent: RegisterForSingleUpdate REPLACES any update already pending on this quest, so arming
; twice (OnInit fires twice on a start-game-enabled quest; a load re-arms a poll that is still
; running) leaves exactly one pending update, never two chains.
;
; Why the load hook (1.0.2, combined run B-20261025-041358-fe3f): a save written a few seconds
; after New Game (Alternate Perspective's start-cell autosave) held the quest running with no
; pending update, and only OnInit armed it - so on that save the poll never ran and stage 200
; opened nothing. Every load now re-arms it.
Function Arm(String reason)
    RegisterForSingleUpdate(1.0)
    Debug.Trace("ArmorOfYsgramorTombQuest: poll armed (" + reason + ")")
EndFunction

; Alias 0 (Player, forced to PlayerRef in the plugin) carries the load hook, and the engine fills it
; when the quest starts. On a new game OnInit runs before that: a ForceRefTo from OnInit left the alias
; reading NONE after the next load (combined runs B-20261102-022403-2f04, B-20261102-033543-0bec), so
; this waits for the running quest and is only called from the poll.
Function EnsurePlayerAlias()
    If !IsRunning()
        Return
    EndIf
    ReferenceAlias player = GetAlias(0) as ReferenceAlias
    If player == None
        Debug.Trace("ArmorOfYsgramorTombQuest: player alias 0 missing - the load hook cannot run")
        Return
    EndIf
    If player.GetReference() == None
        player.ForceRefTo(Game.GetPlayer())
        Debug.Trace("ArmorOfYsgramorTombQuest: player alias was empty - filled with the player")
    EndIf
EndFunction

Event OnInit()
    Arm("OnInit")
EndEvent

Event OnUpdate()
    EnsurePlayerAlias()
    Check()
    RegisterForSingleUpdate(PollSeconds)
EndEvent
