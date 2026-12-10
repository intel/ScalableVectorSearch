---------------------------- MODULE GraphPacking -----------------------------
\* Copyright 2026 Intel Corporation
\*
\* Licensed under the Apache License, Version 2.0 (the "License");
\* you may not use this file except in compliance with the License.
\* You may obtain a copy of the License at
\*
\*     http://www.apache.org/licenses/LICENSE-2.0
\*
\* Unless required by applicable law or agreed to in writing, software
\* distributed under the License is distributed on an "AS IS" BASIS,
\* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
\* See the License for the specific language governing permissions and
\* limitations under the License.
EXTENDS Naturals, FiniteSets
CONSTANTS Nodes, Moved, Hole
ASSUME /\ IsFiniteSet(Nodes) /\ Moved \subseteq Nodes
       /\ Hole \in [Moved -> Nat] /\ {Hole[s] : s \in Moved} \intersect Nodes = {}
       /\ \A s,t \in Moved : Hole[s] = Hole[t] => s = t
FillHoles == [s \in {4,5} |-> 7-s]
Dest(s) == IF s \in Moved THEN Hole[s] ELSE s
Kept == {Dest(s) : s \in Nodes}
All == Nodes \cup Kept
VARIABLES original, graph, reverse, pc, todo, buffer, incoming
vars == <<original, graph, reverse, pc, todo, buffer, incoming>>
Init ==
    /\ original \in [Nodes -> SUBSET Nodes]
    /\ \A s \in Nodes : s \notin original[s]
    /\ graph = [s \in All |-> IF s \in Nodes THEN original[s] ELSE {}]
    \* Outgoing edges cover reciprocal pairs. The reverse index must cover
    \* every asymmetric predecessor; collect filters stale entries with has_edge.
    /\ reverse \in [Moved -> SUBSET Nodes]
    /\ \A m \in Moved : {s \in Nodes : m \in original[s] /\ s \notin original[m]}
                         \subseteq reverse[m]
    /\ pc = [m \in Moved |-> "copy"]
    /\ todo = [m \in Moved |-> original[m]]
    /\ buffer = [m \in Moved |-> {}]
    /\ incoming = [m \in Moved |-> {}]

\* Concurrent rewrites keep each neighbor position and may remap its ID.
\* Its original position is represented by d (original lists are duplicate-free).
ReadEdge(m,d) ==
    LET v == IF d \in graph[m] THEN d ELSE Dest(d) IN
    /\ pc[m] = "copy" /\ d \in todo[m]
    /\ buffer' = [buffer EXCEPT ![m] = @ \cup {Dest(v)}]
    /\ incoming' = [incoming EXCEPT ![m] = IF m \in graph[v] THEN @ \cup {v} ELSE @]
    /\ todo' = [todo EXCEPT ![m] = @ \ {d}]
    /\ UNCHANGED <<original, graph, reverse, pc>>

CopyRow(m) ==
    /\ pc[m] = "copy" /\ todo[m] = {}
    /\ graph' = [graph EXCEPT ![Hole[m]] = buffer[m]]
    /\ pc' = [pc EXCEPT ![m] = "collect"]
    /\ UNCHANGED <<original, reverse, todo, buffer, incoming>>

Collect(m) ==
    /\ pc[m] = "collect"
    /\ incoming' = [incoming EXCEPT ![m] = @ \cup {s \in reverse[m] : m \in graph[s]}]
    /\ pc' = [pc EXCEPT ![m] = "rewrite"]
    /\ UNCHANGED <<original, graph, reverse, todo, buffer>>

Rewrite(m,s) ==
    /\ pc[m] = "rewrite" /\ s \in incoming[m]
    /\ graph' = [graph EXCEPT ![s] = {Dest(d) : d \in graph[s]}]
    /\ incoming' = [incoming EXCEPT ![m] = @ \ {s}]
    /\ UNCHANGED <<original, reverse, todo, buffer, pc>>

Done(m) ==
    /\ pc[m] = "rewrite" /\ incoming[m] = {}
    /\ pc' = [pc EXCEPT ![m] = "done"]
    /\ UNCHANGED <<original, graph, reverse, todo, buffer, incoming>>

Next == \E m \in Moved :
          (\E d \in todo[m] : ReadEdge(m,d)) \/ CopyRow(m) \/ Collect(m)
          \/ (\E s \in incoming[m] : Rewrite(m,s)) \/ Done(m)
Spec == Init /\ [][Next]_vars
RemappedGraph == (\A m \in Moved : pc[m] = "done") =>
                   \A s \in Nodes : graph[Dest(s)] = {Dest(d) : d \in original[s]}
=============================================================================
