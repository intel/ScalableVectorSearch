--------------------------- MODULE SlotAllocation ---------------------------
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
EXTENDS Naturals
CONSTANT MaxSlots, Workers, AtomicFallback
Absent == MaxSlots + 1
Slots == 0..(MaxSlots-1)
ASSUME MaxSlots >= 1
Min(a,b) == IF a < b THEN a ELSE b
Max(a,b) == IF a > b THEN a ELSE b
VARIABLES size, status, tail, reusable, pc, limit, pos, owned, lock
vars == <<size, status, tail, reusable, pc, limit, pos, owned, lock>>
Init == /\ size = 1 /\ tail = 1 /\ reusable = 1
        /\ status = [s \in Slots |-> IF s = 0 THEN "live" ELSE "absent"]
        /\ pc = [w \in Workers |-> "idle"] /\ limit = [w \in Workers |-> 0]
        /\ pos = limit /\ owned = [w \in Workers |-> Absent] /\ lock = {}
Begin(w) ==
    /\ pc[w] = "idle" /\ limit' = [limit EXCEPT ![w] = tail]
    /\ pc' = [pc EXCEPT ![w] = "loadReuse"] \/ pc' = [pc EXCEPT ![w] = "fallback"]
    /\ UNCHANGED <<size, status, tail, reusable, pos, owned, lock>>
LoadReuse(w) ==
    /\ pc[w] = "loadReuse" /\ pos' = [pos EXCEPT ![w] = reusable]
    /\ pc' = [pc EXCEPT ![w] = "scan"]
    /\ UNCHANGED <<size, status, tail, reusable, limit, owned, lock>>
Scan(w) ==
    LET s == pos[w] IN
    /\ pc[w] = "scan" /\ s < limit[w]
    /\ pos' = [pos EXCEPT ![w] = s+1]
    /\ IF status[s] = "empty"
       THEN /\ owned' = [owned EXCEPT ![w] = s] /\ status' = [status EXCEPT ![s] = "pending"]
            /\ pc' = [pc EXCEPT ![w] = "hint"]
       ELSE UNCHANGED <<owned, status, pc>>
    /\ UNCHANGED <<size, tail, reusable, limit, lock>>
Hint(w) ==
    /\ pc[w] = "hint" \/ (pc[w] = "scan" /\ pos[w] >= limit[w])
    /\ reusable' = Max(reusable,pos[w])
    /\ pc' = [pc EXCEPT ![w] = IF owned[w] = Absent THEN "fallback" ELSE "mapped"]
    /\ UNCHANGED <<size, status, tail, limit, pos, owned, lock>>
Acquire(w) ==
    /\ pc[w] = "fallback" /\ lock = {}
    /\ lock' = {w} /\ pos' = [pos EXCEPT ![w] = tail]
    /\ pc' = [pc EXCEPT ![w] = "inspect"]
    /\ UNCHANGED <<size, status, tail, reusable, limit, owned>>
Inspect(w) ==
    LET s == pos[w] IN
    /\ pc[w] = "inspect" /\ s < size
    /\ IF status[s] = "empty"
       THEN /\ pc' = [pc EXCEPT ![w] = "store"] /\ pos' = pos
       ELSE /\ pos' = [pos EXCEPT ![w] = s+1] /\ pc' = pc
    /\ UNCHANGED <<size, status, tail, reusable, limit, owned, lock>>
ReserveTail(w) ==
    LET s == pos[w] IN
    /\ pc[w] = "store" \/ (pc[w] = "inspect" /\ s = size /\ size < MaxSlots)
    /\ (pc[w] # "store" \/ ~AtomicFallback \/ status[s] = "empty")
    /\ size' = Max(size,s+1) /\ owned' = [owned EXCEPT ![w] = s]
    /\ status' = [status EXCEPT ![s] = "pending"]
    /\ pc' = [pc EXCEPT ![w] = "mapped"] /\ tail' = Max(tail,s+1) /\ lock' = {}
    /\ UNCHANGED <<reusable, limit, pos>>
RetryClaim(w) ==
    /\ AtomicFallback /\ pc[w] = "store" /\ status[pos[w]] # "empty"
    /\ pos' = [pos EXCEPT ![w] = @+1] /\ pc' = [pc EXCEPT ![w] = "inspect"]
    /\ UNCHANGED <<size, status, tail, reusable, limit, owned, lock>>
Complete(w) ==
    LET s == owned[w] IN
    /\ pc[w] = "mapped"
    /\ \/ /\ status' = [status EXCEPT ![s] = "live"]
          /\ pc' = [pc EXCEPT ![w] = "idle"]
          /\ owned' = [owned EXCEPT ![w] = Absent]
       \/ /\ status' = [status EXCEPT ![s] = "empty"]
          /\ pc' = [pc EXCEPT ![w] = "restoreTail"] /\ owned' = owned
    /\ UNCHANGED <<size, tail, reusable, limit, pos, lock>>
RestoreTail(w) ==
    /\ pc[w] = "restoreTail" /\ tail' = Min(tail,limit[w])
    /\ pc' = [pc EXCEPT ![w] = "restoreReuse"]
    /\ UNCHANGED <<size, status, reusable, limit, pos, owned, lock>>
RestoreReuse(w) ==
    /\ pc[w] = "restoreReuse" /\ reusable' = Min(reusable,owned[w])
    /\ pc' = [pc EXCEPT ![w] = "idle"] /\ owned' = [owned EXCEPT ![w] = Absent]
    /\ UNCHANGED <<size, status, tail, limit, pos, lock>>
\* Slot zero is the retained routing anchor. Online cleanup lowers the reuse hint.
Free(s) ==
    /\ s # 0 /\ status[s] = "live"
    /\ status' = [status EXCEPT ![s] = "empty"] /\ reusable' = Min(reusable,s)
    /\ UNCHANGED <<size, tail, pc, limit, pos, owned, lock>>
Next == (\E w \in Workers : Begin(w) \/ LoadReuse(w) \/ Scan(w) \/ Hint(w) \/ Acquire(w)
           \/ Inspect(w) \/ ReserveTail(w) \/ RetryClaim(w) \/ Complete(w) \/ RestoreTail(w) \/ RestoreReuse(w))
        \/ \E s \in Slots : Free(s)
Spec == Init /\ [][Next]_vars
Owners == {w \in Workers : pc[w] \in {"hint","mapped"}}
OneReservationPerSlot == \A a,b \in Owners : owned[a] = owned[b] => a = b
Bounds == /\ tail <= size /\ reusable <= size /\ size <= MaxSlots
          /\ \A w \in Owners : owned[w] < size
=============================================================================
