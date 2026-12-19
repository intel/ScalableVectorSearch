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
---------------------------- MODULE BuildNeighbors ---------------------------
EXTENDS Naturals
\* A singleton builder B and a non-anchor candidate P. The retained routing
\* anchor is always initialized. P can be built by another singleton add.
\* This projection permits reclaim after the old registration is removed.
CONSTANT PinBuilder
VARIABLES phase, registered, pc, snapshot, parent, unreadied, linked
vars == <<phase, registered, pc, snapshot, parent, unreadied, linked>>
Init == /\ phase = "empty" /\ registered = FALSE /\ pc = "snapshot"
        /\ snapshot = FALSE /\ parent = "none" /\ unreadied = FALSE /\ linked = "none"

CandidateLife ==
    /\ CASE phase = "empty" -> /\ phase' = "reserved" /\ registered' = FALSE
         [] phase = "reserved" -> /\ phase' = "ready" /\ UNCHANGED registered
         [] phase = "ready" /\ ~registered -> /\ registered' = TRUE /\ UNCHANGED phase
         [] phase = "ready" /\ registered -> /\ phase' = "valid" /\ UNCHANGED registered
         [] phase = "valid" /\ registered -> /\ registered' = FALSE /\ UNCHANGED phase
         [] phase = "valid" /\ ~registered -> /\ phase' = "deleted" /\ UNCHANGED registered
         [] phase = "deleted" -> /\ (~PinBuilder \/ pc \in {"snapshot","done"}) /\ phase' = "empty" /\ UNCHANGED registered
    /\ UNCHANGED <<pc, snapshot, parent, unreadied, linked>>

Eligible == phase \in {"reserved","ready","valid"}
Snapshot == /\ pc = "snapshot" /\ snapshot' = registered /\ pc' = "search"
            /\ UNCHANGED <<phase, registered, parent, unreadied, linked>>
\* The interesting branch of generate_neighbors is a pending candidate that
\* greedy search did not visit. The C++ eligible predicate reads status only.
ChooseParent ==
    /\ pc = "search"
    /\ IF snapshot /\ Eligible
       THEN /\ parent' = "candidate" /\ pc' = "distance"
       ELSE /\ parent' = "anchor" /\ pc' = "backlink"
    /\ UNCHANGED <<phase, registered, snapshot, unreadied, linked>>
ComputeDistance ==
    /\ pc = "distance" /\ unreadied' = (phase = "reserved")
    /\ pc' = "backlink"
    /\ UNCHANGED <<phase, registered, snapshot, parent, linked>>
\* Source lock covers eligibility and backlink publication. A rejected parent
\* queues B for another generate_neighbors pass with the same snapshot.
Backlink ==
    /\ pc = "backlink"
    /\ IF parent = "anchor" \/ Eligible
       THEN /\ linked' = parent /\ pc' = "done"
       ELSE /\ linked' = linked /\ pc' = "search"
    /\ UNCHANGED <<phase, registered, snapshot, parent, unreadied>>
Next == CandidateLife \/ Snapshot \/ ChooseParent \/ ComputeDistance \/ Backlink
Spec == Init /\ [][Next]_vars
BacklinkAdmitted == [][(linked # "candidate" /\ linked' = "candidate") => Eligible]_vars
ReadInitializedCandidate == ~unreadied
=============================================================================
