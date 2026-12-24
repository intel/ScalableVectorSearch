--------------------------- MODULE ReusePolicy ---------------------------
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
EXTENDS Naturals

CONSTANTS OnlineReuse, DrainOnCompact
VARIABLES slot, generation, reverse, edge, writer, cached, appended, gate
vars == <<slot, generation, reverse, edge, writer, cached, appended, gate>>

(* A deleted row has one incoming edge. Dropping the reverse entry precedes
   publication of the new forward list under the source node lock. *)
Init ==
    /\ slot = "deleted"
    /\ generation = 1
    /\ reverse = TRUE
    /\ edge = TRUE
    /\ writer = "idle"
    /\ cached = 0
    /\ appended = FALSE
    /\ gate = "open"

BeginUnlink ==
    /\ gate = "open"
    /\ writer = "idle"
    /\ slot = "deleted"
    /\ writer' = "publishing"
    /\ reverse' = FALSE
    /\ UNCHANGED <<slot, generation, edge, cached, appended, gate>>

PublishUnlink ==
    /\ writer = "publishing"
    /\ writer' = "done"
    /\ edge' = FALSE
    /\ UNCHANGED <<slot, generation, reverse, cached, appended, gate>>

PinEdge ==
    /\ gate = "open"
    /\ edge
    /\ cached = 0
    /\ cached' = 1
    /\ UNCHANGED <<slot, generation, reverse, edge, writer, appended, gate>>

ReleaseEdge ==
    /\ cached # 0
    /\ cached' = 0
    /\ UNCHANGED <<slot, generation, reverse, edge, writer, appended, gate>>

Consolidate ==
    /\ gate = "open"
    /\ slot = "deleted"
    /\ ~reverse
    /\ slot' = "empty"
    /\ UNCHANGED <<generation, reverse, edge, writer, cached, appended, gate>>

AddWithReuseFlag ==
    /\ gate = "open"
    /\ ~appended
    /\ slot = "empty"
    /\ IF OnlineReuse
          THEN /\ slot' = "live"
               /\ generation' = 2
               /\ UNCHANGED appended
          ELSE /\ appended' = TRUE
               /\ UNCHANGED <<slot, generation>>
    /\ UNCHANGED <<reverse, edge, writer, cached, gate>>

RequestCompact ==
    /\ gate = "open"
    /\ slot = "empty"
    /\ gate' = "draining"
    /\ UNCHANGED <<slot, generation, reverse, edge, writer, cached, appended>>

(* Packing a live row into the hole changes the identity at that position.
   The compactor removes the old forward edge as part of graph remapping. *)
Pack ==
    /\ gate = "draining"
    /\ ~DrainOnCompact \/ (writer # "publishing" /\ cached = 0)
    /\ gate' = "packed"
    /\ slot' = "live"
    /\ generation' = 2
    /\ edge' = FALSE
    /\ UNCHANGED <<reverse, writer, cached, appended>>

Next ==
    BeginUnlink \/ PublishUnlink \/ PinEdge \/ ReleaseEdge \/ Consolidate
    \/ AddWithReuseFlag \/ RequestCompact \/ Pack

Spec == Init /\ [][Next]_vars /\ WF_vars(PublishUnlink)
             /\ WF_vars(ReleaseEdge) /\ WF_vars(Pack)

NoReboundEdge == (edge \/ cached # 0) /\ slot = "live" => generation = 1
PackedAfterDrain == gate = "packed" => writer # "publishing" /\ cached = 0
CompactFinishes == (gate = "draining") ~> (gate = "packed")

(* Expected-failure coverage check for the exact review window. *)
NoAppendDuringUnlink ==
    ~(appended /\ slot = "empty" /\ edge /\ writer = "publishing")
=============================================================================
