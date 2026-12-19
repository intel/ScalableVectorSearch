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
--------------------------- MODULE Publication ------------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Width, BatchSize, Workers, Guarded, EarlyCredit
ASSUME /\ Width \in Nat /\ BatchSize \in 1..(2^Width - 1)
       /\ IsFiniteSet(Workers)
Slots == 1..BatchSize
Modulus == 2^Width
VARIABLES published, counted, deleted, count, phase, target, won
vars == <<published, counted, deleted, count, phase, target, won>>
Init == /\ published = 0 /\ counted = FALSE /\ deleted = {} /\ count = 0
        /\ phase = [w \in Workers |-> "start"]
        /\ target = [w \in Workers |-> 1] /\ won = {}
Debiting == \E w \in Workers : phase[w] = "debit"
Publishing == published > 0 /\ ~counted
CanSample == ~Guarded \/ (~Publishing /\ ~Debiting)
SizeSampleExact == CanSample => count = published - Cardinality(deleted)

Publish == /\ (~EarlyCredit \/ counted)
           /\ (~Guarded \/ ~Debiting)
            /\ published < BatchSize /\ published' = published + 1
           /\ UNCHANGED <<counted, deleted, count, phase, target, won>>
Credit == /\ (EarlyCredit \/ published = BatchSize) /\ ~counted
          /\ counted' = TRUE /\ count' = (count + BatchSize) % Modulus
          /\ UNCHANGED <<published, deleted, phase, target, won>>
\* Translator mappings already exist at entry to this projection. Once past
\* the Deleted precheck, delete_entries reports success on return from delete_entry.
Lookup(w,s) == /\ phase[w] = "start" /\ s \notin deleted
               /\ phase' = [phase EXCEPT ![w] = "wait"]
               /\ target' = [target EXCEPT ![w] = s]
               /\ UNCHANGED <<published, counted, deleted, count, won>>
CompareExchange(w) ==
    LET s == target[w] IN
    /\ (~Guarded \/ (~Publishing /\ ~Debiting))
    /\ phase[w] = "wait" /\ s <= published
    /\ \A v \in Workers : phase[v] = "debit" => target[v] # s
    /\ IF s \in deleted
       THEN /\ phase' = [phase EXCEPT ![w] = IF Guarded THEN "lost" ELSE "report"] /\ UNCHANGED <<deleted, won>>
       ELSE /\ phase' = [phase EXCEPT ![w] = "debit"]
            /\ deleted' = deleted \cup {s} /\ won' = won \cup {w}
    /\ UNCHANGED <<published, counted, count, target>>
Debit(w) == /\ phase[w] = "debit" /\ phase' = [phase EXCEPT ![w] = "report"]
            /\ count' = (count + Modulus - 1) % Modulus
            /\ UNCHANGED <<published, counted, deleted, target, won>>
Report(w) == /\ phase[w] = "report" /\ phase' = [phase EXCEPT ![w] = "done"]
             /\ UNCHANGED <<published, counted, deleted, count, target, won>>
Next == Publish \/ Credit \/ \E w \in Workers :
          (\E s \in Slots : Lookup(w,s)) \/ CompareExchange(w) \/ Debit(w) \/ Report(w)
Spec == Init /\ [][Next]_vars
Debits == Cardinality({w \in won : phase[w] \in {"report","done"}})
Accounting == count = ((IF counted THEN BatchSize ELSE 0) + Modulus - Debits) % Modulus
QuiescentSize == counted /\ Debits = Cardinality(deleted) =>
                    count = BatchSize - Cardinality(deleted)
SizeFitsStorage == count <= BatchSize
ReportedDeletionWon == \A w \in Workers : phase[w] = "done" => w \in won
=============================================================================
