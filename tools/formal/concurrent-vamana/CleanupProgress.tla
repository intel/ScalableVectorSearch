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
--------------------------- MODULE CleanupProgress ---------------------------
EXTENDS Naturals
CONSTANT Protocol, Overlap
Workers == {"A","B"}
\* X and Y initially have one incoming edge each, from different live sources.
VARIABLES dx, wx, ex, rx, cx, kx, dy, wy, ey, ry, cy, ky
xvars == <<dx, wx, ex, rx, cx, kx>>
yvars == <<dy, wy, ey, ry, cy, ky>>
vars == <<xvars, yvars>>

X == INSTANCE EdgeCleanup WITH Cleaners <- Workers, SerializeCleaners <- (Protocol = "owned"),
     dst <- dx, writer <- wx, edge <- ex, reverse <- rx, cleanup <- cx, work <- kx
Y == INSTANCE EdgeCleanup WITH Cleaners <- Workers, SerializeCleaners <- (Protocol = "owned"),
     dst <- dy, writer <- wy, edge <- ey, reverse <- ry, cleanup <- cy, work <- ky

Init == /\ X!DeletedWithIncoming /\ Y!DeletedWithIncoming
Idle(c) == /\ cx[c] \in {"idle","end"} /\ cy[c] \in {"idle","end"}
\* The serial protocol holds the call-wide mutex through the entire batch.
Finished(c) == IF c = "A" THEN dx = "empty" ELSE dy = "empty" /\ (~Overlap \/ dx = "empty")
CanSelect(c) == Protocol # "serial" \/ (\A d \in Workers \ {c} :
    (cx[d] = "idle" /\ cy[d] = "idle") \/ (Idle(d) /\ Finished(d)))
\* Shared storage protects all active pruners. Reclamation takes it exclusively.
OwnTargets == Protocol = "owned"
Pruning == \E c \in Workers :
    cx[c] \in {"collect","reset","prune"} \/ cy[c] \in {"collect","reset","prune"}
XReset(c) == IF OwnTargets THEN X!KeepReverse(c) ELSE X!Reset(c)
YReset == IF OwnTargets THEN Y!KeepReverse("B") ELSE Y!Reset("B")
XRelease(c) == IF OwnTargets THEN ~Pruning /\ X!ReleaseAndReset(c) ELSE X!Release(c)
YRelease == IF OwnTargets THEN ~Pruning /\ Y!ReleaseAndReset("B") ELSE Y!Release("B")
XStep(c) == /\ (c = "A" \/ Overlap)
            /\ ((CanSelect(c) /\ X!Select(c)) \/ X!Collect(c) \/ XReset(c)
                \/ X!Prune(c) \/ XRelease(c))
            /\ UNCHANGED yvars
YStep == /\ ((CanSelect("B") /\ Y!Select("B")) \/ Y!Collect("B") \/ YReset
             \/ Y!Prune("B") \/ YRelease)
         /\ UNCHANGED xvars
BStep == XStep("B") \/ YStep
Next == XStep("A") \/ BStep
Spec == Init /\ [][Next]_vars
NoDanglingEdge == X!NoEdgeToEmpty /\ Y!NoEdgeToEmpty

\* Freeze A after it has collected X's incoming sources, before it prunes the edge.
\* Fairness lets B take enabled steps. There is no assumption that A resumes.
PauseNext == IF cx["A"] = "prune" THEN BStep ELSE XStep("A")
PauseSpec == Init /\ [][PauseNext]_vars /\ WF_vars(PauseNext)
IndependentPruned == <> (~ey)
=============================================================================
