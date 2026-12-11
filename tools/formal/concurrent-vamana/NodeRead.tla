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
------------------------------ MODULE NodeRead -------------------------------
EXTENDS Naturals
CONSTANT MaxWrites, ByteCounter
Advance(s) == IF ByteCounter THEN (s + 1) % 256 ELSE s + 1
\* Read begins at even version zero of one source node. Two observed words
\* carry their writer's serial number. Every complete list has equal words.
VARIABLES writes, seq, first, second, writer, reader, left, right
vars == <<writes, seq, first, second, writer, reader, left, right>>
Init == /\ writes = 0 /\ seq = 0 /\ first = 0 /\ second = 0 /\ writer = "idle"
        /\ reader = "first" /\ left = 0 /\ right = 0
Start == /\ writer = "idle" /\ writes < MaxWrites
         /\ seq' = Advance(seq) /\ writer' = "first"
         /\ UNCHANGED <<writes, first, second, reader, left, right>>
WriteFirst == /\ writer = "first" /\ first' = writes + 1 /\ writer' = "second"
              /\ UNCHANGED <<writes, seq, second, reader, left, right>>
WriteSecond == /\ writer = "second" /\ second' = writes + 1 /\ writer' = "commit"
               /\ UNCHANGED <<writes, seq, first, reader, left, right>>
Commit == /\ writer = "commit" /\ writes' = writes + 1
          /\ seq' = Advance(seq) /\ writer' = "idle"
          /\ UNCHANGED <<first, second, reader, left, right>>
ReadFirst == /\ reader = "first" /\ reader' = "second" /\ left' = first
             /\ UNCHANGED <<writes, seq, first, second, writer, right>>
ReadSecond == /\ reader = "second" /\ reader' = "validate" /\ right' = second
              /\ UNCHANGED <<writes, seq, first, second, writer, left>>
Validate == /\ reader = "validate" /\ reader' = IF seq = 0 THEN "accepted" ELSE "retry"
            /\ UNCHANGED <<writes, seq, first, second, writer, left, right>>
Next == Start \/ WriteFirst \/ WriteSecond \/ Commit \/ ReadFirst \/ ReadSecond \/ Validate
Spec == Init /\ [][Next]_vars
AcceptedSnapshot == reader = "accepted" => left = right
=============================================================================
