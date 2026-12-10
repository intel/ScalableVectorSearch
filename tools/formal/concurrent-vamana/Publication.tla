--------------------------- MODULE Publication ------------------------------
\* Copyright (C) 2026 Intel Corporation
\* SPDX-License-Identifier: Apache-2.0
EXTENDS Naturals, FiniteSets
CONSTANTS Width, BatchSize, Workers
ASSUME /\ Width \in Nat /\ BatchSize \in 1..(2^Width - 1)
       /\ IsFiniteSet(Workers)
Slots == 1..BatchSize
Modulus == 2^Width
VARIABLES published, counted, deleted, count, phase, target, won
vars == <<published, counted, deleted, count, phase, target, won>>
Init == /\ published = 0 /\ counted = FALSE /\ deleted = {} /\ count = 0
        /\ phase = [w \in Workers |-> "start"]
        /\ target = [w \in Workers |-> 1] /\ won = {}
Publish == /\ published < BatchSize /\ published' = published + 1
           /\ UNCHANGED <<counted, deleted, count, phase, target, won>>
Credit == /\ published = BatchSize /\ ~counted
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
    /\ phase[w] = "wait" /\ s <= published
    /\ \A v \in Workers : phase[v] = "debit" => target[v] # s
    /\ IF s \in deleted
       THEN /\ phase' = [phase EXCEPT ![w] = "report"] /\ UNCHANGED <<deleted, won>>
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
