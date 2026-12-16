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
------------------------ MODULE CleanupSharedSource ------------------------
EXTENDS FiniteSets
CONSTANT LockSource, KeepIncoming
Targets == {"x", "y"}
VARIABLES edges, reverse, phase, pending, failed
vars == <<edges, reverse, phase, pending, failed>>

\* Both targets have the same live source. Treat each target as its cleaner.
Init == /\ edges = Targets \cup {"live"} /\ reverse = Targets
        /\ phase = [t \in Targets |-> "idle"]
        /\ pending = [t \in Targets |-> {}] /\ failed = {}

Collect(t) == /\ phase[t] = "idle" /\ t \in reverse
              /\ phase' = [phase EXCEPT ![t] = "collected"]
              /\ reverse' = IF KeepIncoming THEN reverse ELSE reverse \ {t}
              /\ UNCHANGED <<edges, pending, failed>>
Abort(t) == /\ phase[t] = "collected" /\ t \notin failed
            /\ phase' = [phase EXCEPT ![t] = "idle"]
            /\ failed' = failed \cup {t}
            /\ UNCHANGED <<edges, reverse, pending>>
Read(t) == /\ phase[t] = "collected"
           /\ (~LockSource \/ \A u \in Targets : phase[u] # "read")
           /\ phase' = [phase EXCEPT ![t] = "read"]
           /\ pending' = [pending EXCEPT ![t] = edges \ {t}]
           /\ UNCHANGED <<edges, reverse, failed>>
Commit(t) == /\ phase[t] = "read"
             /\ phase' = [phase EXCEPT ![t] = "pruned"]
             /\ edges' = pending[t]
             /\ UNCHANGED <<reverse, pending, failed>>
Reclaim(t) == /\ phase[t] = "pruned"
              /\ \A u \in Targets : phase[u] \notin {"collected", "read"}
              /\ phase' = [phase EXCEPT ![t] = "empty"]
              /\ reverse' = reverse \ {t}
              /\ UNCHANGED <<edges, pending, failed>>
Step(t) == Collect(t) \/ Abort(t) \/ Read(t) \/ Commit(t) \/ Reclaim(t)
Next == \E t \in Targets : Step(t)
Spec == Init /\ [][Next]_vars /\ \A t \in Targets : WF_vars(Step(t))
NoLostPrune == /\ "live" \in edges
               /\ \A t \in Targets : phase[t] \in {"pruned", "empty"} => t \notin edges
RetryReclaims == \A t \in Targets : (t \in failed) ~> (phase[t] = "empty")
=============================================================================
