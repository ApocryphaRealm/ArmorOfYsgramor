ScriptName ArmorOfYsgramorTombPlayer Extends ReferenceAlias
{Armor of Ysgramor - the player alias (alias 0) of AOY_TombQuest.

 Its one job is the load hook: on every game load it re-arms the quest's poll
 (ArmorOfYsgramorTombQuest.Arm), so a save written before the poll was first armed - such as an
 autosave made a few seconds after New Game - still opens Ysgramor's tomb once Glory of the Dead
 is complete. Arming is idempotent, so a load while the poll is already running changes nothing.}

Event OnPlayerLoadGame()
    ArmorOfYsgramorTombQuest tomb = GetOwningQuest() as ArmorOfYsgramorTombQuest
    If tomb == None
        Debug.Trace("ArmorOfYsgramorTombPlayer: owning quest is not ArmorOfYsgramorTombQuest - poll not re-armed")
        Return
    EndIf
    tomb.Arm("game loaded")
EndEvent
