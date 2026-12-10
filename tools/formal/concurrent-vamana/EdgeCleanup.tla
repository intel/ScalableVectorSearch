----------------------------- MODULE EdgeCleanup -----------------------------
\* Copyright (C) 2026 Intel Corporation
\* SPDX-License-Identifier: Apache-2.0
EXTENDS Naturals
CONSTANT Cleaners
\* Projection of replace_node_locked adding S -> D. S stays live, D is a
\* non-anchor, and there is no reciprocal edge. Only R(D) can reveal S.
VARIABLES dst, writer, edge, reverse, cleanup, work
vars == <<dst, writer, edge, reverse, cleanup, work>>
Init == /\ dst = "valid" /\ writer = "start" /\ edge = FALSE /\ reverse = FALSE
        /\ cleanup = [c \in Cleaners |-> "idle"] /\ work = {}
Register == /\ writer = "start" /\ writer' = "check" /\ reverse' = TRUE
            /\ UNCHANGED <<dst, edge, cleanup, work>>
Check == /\ writer = "check" /\ writer' = IF dst = "valid" THEN "publish" ELSE "end"
         /\ UNCHANGED <<dst, edge, reverse, cleanup, work>>
Publish == /\ writer = "publish" /\ writer' = "end" /\ edge' = TRUE
           /\ UNCHANGED <<dst, reverse, cleanup, work>>
Delete == /\ dst = "valid" /\ dst' = "deleted"
          /\ UNCHANGED <<writer, edge, reverse, cleanup, work>>
Select(c) == /\ cleanup[c] = "idle" /\ dst = "deleted"
             /\ cleanup' = [cleanup EXCEPT ![c] = "collect"]
             /\ UNCHANGED <<dst, writer, edge, reverse, work>>
Collect(c) == /\ cleanup[c] = "collect"
              /\ work' = IF reverse THEN work \cup {c} ELSE work
              /\ cleanup' = [cleanup EXCEPT ![c] = "reset"]
              /\ UNCHANGED <<dst, writer, edge, reverse>>
Reset(c) == /\ cleanup[c] = "reset" /\ reverse' = FALSE
            /\ cleanup' = [cleanup EXCEPT ![c] = "prune"]
            /\ UNCHANGED <<dst, writer, edge, work>>
Prune(c) == /\ cleanup[c] = "prune"
            /\ IF c \in work THEN /\ writer \notin {"check","publish"} /\ edge' = FALSE
                              ELSE edge' = edge
            /\ cleanup' = [cleanup EXCEPT ![c] = "release"]
            /\ UNCHANGED <<dst, writer, reverse, work>>
Release(c) == /\ cleanup[c] = "release" /\ dst' = "empty"
              /\ cleanup' = [cleanup EXCEPT ![c] = "end"]
              /\ UNCHANGED <<writer, edge, reverse, work>>
Next == Register \/ Check \/ Publish \/ Delete \/ \E c \in Cleaners :
           Select(c) \/ Collect(c) \/ Reset(c) \/ Prune(c) \/ Release(c)
Spec == Init /\ [][Next]_vars
NoEdgeToEmpty == dst = "empty" => ~edge
=============================================================================
