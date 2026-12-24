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
----------------------------- MODULE EdgeCleanup -----------------------------
EXTENDS Naturals
CONSTANT Cleaners, SerializeCleaners
\* Projection of replace_node_locked adding S -> D. S stays live, D is a
\* non-anchor, and there is no reciprocal edge. Only R(D) can reveal S.
VARIABLES dst, writer, edge, reverse, cleanup, work
vars == <<dst, writer, edge, reverse, cleanup, work>>
Init == /\ dst = "valid" /\ writer = "start" /\ edge = FALSE /\ reverse = FALSE
        /\ cleanup = [c \in Cleaners |-> "idle"] /\ work = {}
\* Reachable after a writer publishes the incoming edge and the target is deleted.
\* Used to compose independent target rows in CleanupProgress.
DeletedWithIncoming == /\ dst = "deleted" /\ writer = "end" /\ edge = TRUE /\ reverse = TRUE
                       /\ cleanup = [c \in Cleaners |-> "idle"] /\ work = {}
Register == /\ writer = "start" /\ writer' = "check" /\ reverse' = TRUE
            /\ UNCHANGED <<dst, edge, cleanup, work>>
Check == /\ writer = "check" /\ writer' = IF dst = "valid" THEN "publish" ELSE "end"
         /\ UNCHANGED <<dst, edge, reverse, cleanup, work>>
Publish == /\ writer = "publish" /\ writer' = "end" /\ edge' = TRUE
           /\ UNCHANGED <<dst, reverse, cleanup, work>>
Delete == /\ dst = "valid" /\ dst' = "deleted"
          /\ UNCHANGED <<writer, edge, reverse, cleanup, work>>
Select(c) == /\ (~SerializeCleaners \/ (\A d \in Cleaners : cleanup[d] \in {"idle","end"}))
              /\ cleanup[c] = "idle" /\ dst = "deleted"
             /\ cleanup' = [cleanup EXCEPT ![c] = "collect"]
             /\ UNCHANGED <<dst, writer, edge, reverse, work>>
Collect(c) == /\ cleanup[c] = "collect"
              /\ work' = IF reverse THEN work \cup {c} ELSE work
              /\ cleanup' = [cleanup EXCEPT ![c] = "reset"]
              /\ UNCHANGED <<dst, writer, edge, reverse>>
Reset(c) == /\ cleanup[c] = "reset" /\ reverse' = FALSE
            /\ cleanup' = [cleanup EXCEPT ![c] = "prune"]
            /\ UNCHANGED <<dst, writer, edge, work>>
\* Production keeps the reverse list until reclamation so a retry can recollect it.
KeepReverse(c) == /\ cleanup[c] = "reset"
                  /\ cleanup' = [cleanup EXCEPT ![c] = "prune"]
                  /\ UNCHANGED <<dst, writer, edge, reverse, work>>
Prune(c) == /\ cleanup[c] = "prune"
            /\ IF c \in work THEN /\ writer \notin {"check","publish"} /\ edge' = FALSE
                              ELSE edge' = edge
            /\ cleanup' = [cleanup EXCEPT ![c] = "release"]
            /\ UNCHANGED <<dst, writer, reverse, work>>
Release(c) == /\ cleanup[c] = "release" /\ dst' = "empty"
              /\ cleanup' = [cleanup EXCEPT ![c] = "end"]
              /\ UNCHANGED <<writer, edge, reverse, work>>
ReleaseAndReset(c) == /\ cleanup[c] = "release" /\ dst' = "empty" /\ reverse' = FALSE
                      /\ cleanup' = [cleanup EXCEPT ![c] = "end"]
                      /\ UNCHANGED <<writer, edge, work>>
Next == Register \/ Check \/ Publish \/ Delete \/ \E c \in Cleaners :
           Select(c) \/ Collect(c) \/ Reset(c) \/ Prune(c) \/ Release(c)
Spec == Init /\ [][Next]_vars
NoEdgeToEmpty == dst = "empty" => ~edge
=============================================================================
