(*
Copyright 2026 Intel Corporation

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*)
-------------------------- MODULE ConcurrentIndex -----------------------------
EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS MaxSlots, ExternalIds, MaxCompactions, PinStorage

None == 0
ASSUME /\ MaxSlots \in Nat \ {0}
       /\ ExternalIds \subseteq Nat \ {0}
       /\ IsFiniteSet(ExternalIds)
       /\ MaxCompactions \in Nat

Adders == {1, 2}
SlotNumbers == 1..MaxSlots
Phases == {"Empty", "Pending", "Valid", "Deleted"}

Slot(phase, external, ready) == [phase |-> phase, external |-> external, ready |-> ready]
EmptySlot == Slot("Empty", None, FALSE)
PendingSlot == Slot("Pending", None, FALSE)
IdleAdder == [slot |-> None, external |-> None]

VARIABLES saving, cleaning, slots, forward, anchor, adds, deleting, gate, epoch, reader
vars == <<saving, cleaning, slots, forward, anchor, adds, deleting, gate, epoch, reader>>

SlotIds == 1..Len(slots)
PhaseAt(s) == IF s \in SlotIds THEN slots[s].phase ELSE "Absent"
LiveSlots == {s \in SlotIds : PhaseAt(s) = "Valid"}
LiveIds == {e \in ExternalIds : PhaseAt(forward[e]) = "Valid"}
ActiveAdders == {a \in Adders : adds[a] # IdleAdder}

Init ==
    /\ saving = "open"
    /\ cleaning = None
    /\ slots = <<>>
    /\ forward = [e \in ExternalIds |-> None]
    /\ anchor = None
    /\ adds = [a \in Adders |-> IdleAdder]
    /\ deleting = None
    /\ gate = "open"
    /\ epoch = 0
    /\ reader = [active |-> FALSE, slot |-> None, epoch |-> 0,
                 reclaimed |-> FALSE, rebound |-> FALSE]

Reserve(a, e, s) ==
    /\ saving = "open"
    /\ gate = "open"
    /\ adds[a] = IdleAdder
    /\ s \in SlotNumbers
    /\ s = Len(slots) + 1 \/ PhaseAt(s) = "Empty"
    /\ slots' = IF s \in SlotIds THEN [slots EXCEPT ![s] = PendingSlot]
                 ELSE Append(slots, PendingSlot)
    /\ adds' = [adds EXCEPT ![a] = [slot |-> s, external |-> e]]
    /\ UNCHANGED <<saving, cleaning, forward, anchor, deleting, gate, epoch, reader>>

Associate(a) ==
    LET s == adds[a].slot
        e == adds[a].external
    IN /\ a \in ActiveAdders
       /\ deleting = None
       /\ slots[s].external = None
       /\ LET old == forward[e] IN
          IF old = None \/ PhaseAt(old) = "Deleted"
          THEN /\ slots' = [i \in SlotIds |->
                               CASE i = s -> Slot("Pending", e, FALSE)
                                 [] i = old -> [slots[i] EXCEPT !.external = None]
                                 [] OTHER -> slots[i]]
               /\ forward' = [forward EXCEPT ![e] = s]
               /\ adds' = adds
          ELSE /\ slots' = [slots EXCEPT ![s] = EmptySlot]
               /\ forward' = forward
               /\ adds' = [adds EXCEPT ![a] = IdleAdder]
       /\ UNCHANGED <<saving, cleaning, anchor, deleting, gate, epoch, reader>>

InitializeSlot(a) ==
    LET s == adds[a].slot IN
    /\ a \in ActiveAdders
    /\ slots[s].external # None
    /\ ~slots[s].ready
    /\ slots' = [slots EXCEPT ![s].ready = TRUE]
    /\ UNCHANGED <<saving, cleaning, forward, anchor, adds, deleting, gate, epoch, reader>>

ElectAnchor(a) ==
    LET s == adds[a].slot IN
    /\ a \in ActiveAdders
    /\ slots[s].ready
    /\ anchor = None
    /\ anchor' = s
    /\ UNCHANGED <<saving, cleaning, slots, forward, adds, deleting, gate, epoch, reader>>

Publish(a) ==
    LET s == adds[a].slot IN
    /\ a \in ActiveAdders
    /\ slots[s].ready
    /\ anchor # None
    /\ slots' = [slots EXCEPT ![s].phase = "Valid"]
    /\ adds' = [adds EXCEPT ![a] = IdleAdder]
    /\ UNCHANGED <<saving, cleaning, forward, anchor, deleting, gate, epoch, reader>>

\* The delete worker holds the shared translator lock while waiting for Pending.
FindDeleteTarget(e) ==
    /\ saving = "open"
    /\ gate = "open"
    /\ deleting = None
    /\ PhaseAt(forward[e]) \in {"Pending", "Valid"}
    /\ deleting' = forward[e]
    /\ UNCHANGED <<saving, cleaning, slots, forward, anchor, adds, gate, epoch, reader>>

SoftDelete ==
    /\ PhaseAt(deleting) = "Valid"
    /\ slots' = [slots EXCEPT ![deleting].phase = "Deleted"]
    /\ deleting' = None
    /\ UNCHANGED <<saving, cleaning, forward, anchor, adds, gate, epoch, reader>>

\* Consolidation erases a Deleted mapping even for a retained routing anchor.
SelectDeleted(s) ==
    /\ gate = "open" /\ saving = "open"
    /\ cleaning = None /\ PhaseAt(s) = "Deleted"
    /\ cleaning' = s
    /\ UNCHANGED <<saving, slots, forward, anchor, adds, deleting, gate, epoch, reader>>

Cleanup ==
    LET s == cleaning IN
    /\ s # None /\ deleting = None
    /\ (~PinStorage \/ (~reader.active /\ ActiveAdders = {}))
    /\ cleaning' = None
    /\ IF PhaseAt(s) = "Deleted"
       THEN /\ LET e == slots[s].external IN
               forward' = IF e = None THEN forward ELSE [forward EXCEPT ![e] = None]
            /\ slots' = [slots EXCEPT ![s] =
                           IF s = anchor THEN Slot("Deleted", None, TRUE) ELSE EmptySlot]
            /\ reader' = IF PinStorage /\ s # anchor
                          THEN [reader EXCEPT !.slot = None, !.reclaimed = FALSE]
                          ELSE IF s # anchor /\ s = reader.slot /\ reader.epoch = epoch
                          THEN [reader EXCEPT !.reclaimed = TRUE] ELSE reader
       ELSE UNCHANGED <<forward, slots, reader>>
    /\ UNCHANGED <<saving, anchor, adds, deleting, gate, epoch>>

Rename(old, fresh) ==
    /\ gate = "open" /\ saving = "open" /\ deleting = None
    /\ old \in LiveIds /\ forward[fresh] = None
    /\ forward' = [forward EXCEPT ![old] = None, ![fresh] = forward[old]]
    /\ slots' = [slots EXCEPT ![forward[old]].external = fresh]
    /\ UNCHANGED <<saving, cleaning, adds, deleting, gate, anchor, epoch, reader>>

SaveStep ==
    /\ CASE saving = "open" -> saving' = "draining"
         [] saving = "draining" -> /\ ActiveAdders = {} /\ deleting = None
                                   /\ cleaning = None /\ gate = "open"
                                   /\ saving' = "snapshot"
         [] OTHER -> saving' = "open"
    /\ UNCHANGED <<cleaning, slots, forward, anchor, adds, deleting, gate, epoch, reader>>

BeginRead ==
    /\ gate = "open"
    /\ ~reader.active
    /\ reader' = [reader EXCEPT !.active = TRUE, !.rebound = FALSE,
                                !.slot = IF reader.epoch = epoch THEN @ ELSE None,
                                !.reclaimed = IF reader.epoch = epoch THEN @ ELSE FALSE]
    /\ UNCHANGED <<saving, cleaning, slots, forward, anchor, adds, deleting, gate, epoch>>

CacheCandidate(s) ==
    /\ reader.active
    /\ s \in LiveSlots
    /\ reader' = [reader EXCEPT !.slot = s, !.epoch = epoch, !.reclaimed = FALSE]
    /\ UNCHANGED <<saving, cleaning, slots, forward, anchor, adds, deleting, gate, epoch>>

\* An iterator may retain an unreturned candidate between calls.
PauseIterator ==
    /\ reader.active
    /\ reader.slot # None
    /\ reader' = [reader EXCEPT !.active = FALSE]
    /\ UNCHANGED <<saving, cleaning, slots, forward, anchor, adds, deleting, gate, epoch>>

\* Batch translation maps the buffered internal ID through the current translator.
\* 'rebound' records a non-marker translation of a reclaimed candidate.
FinishRead ==
    /\ reader.active
    /\ reader' = [reader EXCEPT !.active = FALSE, !.slot = None, !.reclaimed = FALSE,
                      !.rebound = IF reader.slot \in SlotIds
                                  THEN reader.reclaimed /\ slots[reader.slot].external # None
                                  ELSE FALSE]
    /\ UNCHANGED <<saving, cleaning, slots, forward, anchor, adds, deleting, gate, epoch>>

CloseGate ==
    /\ saving = "open"
    /\ gate = "open"
    /\ epoch < MaxCompactions
    /\ gate' = "draining"
    /\ UNCHANGED <<saving, cleaning, slots, forward, anchor, adds, deleting, epoch, reader>>

TakeExclusive ==
    /\ cleaning = None
    /\ gate = "draining"
    /\ ActiveAdders = {}
    /\ deleting = None
    /\ ~reader.active
    /\ gate' = "exclusive"
    /\ UNCHANGED <<saving, cleaning, slots, forward, anchor, adds, deleting, epoch, reader>>

LowerOf(set) == CHOOSE h \in set : \A i \in set : h <= i

\* Each output element is its original slot number. Only listed holes may
\* receive a moved tail, but any empty tail encountered is also trimmed.
RECURSIVE Pack(_, _, _)
Pack(order, holes, empty) ==
    LET tail == Len(order) IN
    IF holes = {} THEN order
    ELSE LET hole == LowerOf(holes) IN
         IF tail < hole THEN order
         ELSE LET shorter == SubSeq(order, 1, tail - 1) IN
              IF order[tail] \in empty THEN Pack(shorter, holes, empty)
              ELSE Pack([shorter EXCEPT ![hole] = order[tail]], holes \ {hole}, empty)

FinishCompact(listed, full) ==
    LET retired == IF PhaseAt(anchor) = "Deleted" THEN {anchor} ELSE {}
        cleaned == {s \in listed \cup retired : PhaseAt(s) = "Deleted"}
        empty == cleaned \cup {s \in SlotIds : PhaseAt(s) = "Empty"}
        order == Pack([s \in SlotIds |-> s], listed, empty)
        dest(s) == CHOOSE i \in DOMAIN order : order[i] = s
        kept(s) == \E i \in DOMAIN order : order[i] = s
    IN /\ gate = "exclusive"
       /\ listed \subseteq SlotIds \ LiveSlots
       /\ IF full THEN listed = SlotIds \ LiveSlots ELSE listed # {}
       /\ slots' = [i \in DOMAIN order |-> IF order[i] \in cleaned THEN EmptySlot
                                          ELSE slots[order[i]]]
       /\ forward' = [e \in ExternalIds |->
                       IF kept(forward[e]) /\ forward[e] \notin cleaned
                       THEN dest(forward[e]) ELSE None]
       /\ IF anchor \in LiveSlots THEN anchor' = dest(anchor)
          ELSE IF LiveSlots = {} THEN anchor' = None
          ELSE anchor' \in {dest(s) : s \in LiveSlots}
       /\ gate' = "open"
       /\ epoch' = epoch + 1
       /\ UNCHANGED <<saving, cleaning, adds, deleting, reader>>

Next ==
    \/ \E a \in Adders, e \in ExternalIds, s \in SlotNumbers : Reserve(a, e, s)
    \/ \E a \in Adders : Associate(a) \/ InitializeSlot(a) \/ ElectAnchor(a) \/ Publish(a)
    \/ \E e \in ExternalIds : FindDeleteTarget(e)
    \/ SoftDelete
    \/ \E s \in SlotIds : SelectDeleted(s)
    \/ Cleanup
    \/ SaveStep
    \/ \E old, fresh \in ExternalIds : Rename(old, fresh)
    \/ BeginRead
    \/ \E s \in SlotIds : CacheCandidate(s)
    \/ PauseIterator
    \/ FinishRead
    \/ CloseGate
    \/ TakeExclusive
    \/ FinishCompact(SlotIds \ LiveSlots, TRUE)
    \/ \E listed \in SUBSET (SlotIds \ LiveSlots) : FinishCompact(listed, FALSE)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ saving \in {"open", "draining", "snapshot"}
    /\ cleaning \in SlotIds \cup {None}
    /\ Len(slots) <= MaxSlots
    /\ slots \in [SlotIds -> [phase : Phases, external : ExternalIds \cup {None},
                              ready : BOOLEAN]]
    /\ forward \in [ExternalIds -> SlotIds \cup {None}]
    /\ anchor \in SlotIds \cup {None}
    /\ adds \in [Adders -> [slot : SlotIds \cup {None}, external : ExternalIds \cup {None}]]
    /\ deleting \in SlotIds \cup {None}
    /\ gate \in {"open", "draining", "exclusive"}
    /\ epoch \in 0..MaxCompactions
    /\ reader \in [active : BOOLEAN, slot : SlotNumbers \cup {None},
                   epoch : 0..epoch, reclaimed : BOOLEAN, rebound : BOOLEAN]

TranslatorRoundTrips ==
    /\ \A e \in ExternalIds : forward[e] # None => slots[forward[e]].external = e
    /\ \A s \in SlotIds :
           /\ slots[s].external # None => forward[slots[s].external] = s
           /\ PhaseAt(s) = "Valid" => slots[s].external # None
           /\ PhaseAt(s) = "Empty" => slots[s].external = None

DeleteTargetRemainsMapped ==
    deleting # None => PhaseAt(deleting) \in {"Pending", "Valid"}
                       /\ slots[deleting].external # None

PendingHasOneOwner ==
    /\ \A a \in ActiveAdders : PhaseAt(adds[a].slot) = "Pending"
    /\ \A s \in SlotIds : PhaseAt(s) = "Pending" =>
           Cardinality({a \in ActiveAdders : adds[a].slot = s}) = 1

PublicationIsInitialized ==
    /\ \A s \in SlotIds : PhaseAt(s) \in {"Valid", "Deleted"} => slots[s].ready
    /\ IF anchor = None THEN LiveSlots = {}
       ELSE PhaseAt(anchor) # "Empty" /\ slots[anchor].ready

SnapshotStable ==
    [][saving = "snapshot" => UNCHANGED <<slots, forward, anchor, epoch>>]_vars

ExclusiveIsQuiescent ==
    gate = "exclusive" => cleaning = None /\ ActiveAdders = {} /\ deleting = None /\ ~reader.active

NoAdmissionWhileGateClosed ==
    [][gate # "open" => /\ ActiveAdders' \subseteq ActiveAdders
                        /\ (deleting = None => deleting' = None)
                        /\ (~reader.active => ~reader.active')]_vars

ActiveCacheUsesCurrentEpoch ==
    reader.active /\ reader.slot # None =>
        reader.epoch = epoch /\ reader.slot \in SlotIds

CompactionPreservesLiveIds ==
    [][epoch' # epoch => LiveIds' = LiveIds /\ Cardinality(LiveSlots') = Cardinality(LiveSlots)]_vars

PackingOK ==
    gate = "exclusive" =>
    \A listed \in SUBSET (SlotIds \ LiveSlots) :
        LET retired == IF PhaseAt(anchor) = "Deleted" THEN {anchor} ELSE {}
            empty == listed \cup retired \cup {s \in SlotIds : PhaseAt(s) = "Empty"}
            order == Pack([s \in SlotIds |-> s], listed, empty)
            kept == {order[i] : i \in DOMAIN order}
        IN /\ Cardinality(kept) = Len(order)
           /\ kept \subseteq SlotIds
           /\ SlotIds \ empty \subseteq kept
           /\ kept \intersect listed = {}
           /\ listed = SlotIds \ LiveSlots => kept = LiveSlots

\* Progress after the gatekeeper has been acquired, assuming scheduled workers
\* complete finite jobs and eventually obtain continuously available locks.
FairSpec == Spec
    /\ \A a \in Adders : WF_vars(Associate(a)) /\ WF_vars(InitializeSlot(a))
                         /\ WF_vars(ElectAnchor(a)) /\ WF_vars(Publish(a))
    /\ WF_vars(SoftDelete) /\ WF_vars(Cleanup) /\ WF_vars(FinishRead)
    /\ WF_vars(TakeExclusive) /\ WF_vars(FinishCompact(SlotIds \ LiveSlots, TRUE))
    /\ WF_vars(SaveStep)

StorageDrains == (gate = "draining") ~> (gate = "exclusive")
SaveDrains == (saving = "draining") ~> (saving = "snapshot")

NoReboundResult == ~reader.rebound
=============================================================================
