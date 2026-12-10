------------------------------ MODULE NodeRead -------------------------------
\* Copyright (C) 2026 Intel Corporation
\* SPDX-License-Identifier: Apache-2.0
EXTENDS Naturals
CONSTANT MaxWrites
\* Read begins at even version zero of one source node. Two observed words
\* carry their writer's serial number. Every complete list has equal words.
VARIABLES writes, seq, first, second, writer, reader, left, right
vars == <<writes, seq, first, second, writer, reader, left, right>>
Init == /\ writes = 0 /\ seq = 0 /\ first = 0 /\ second = 0 /\ writer = "idle"
        /\ reader = "first" /\ left = 0 /\ right = 0
Start == /\ writer = "idle" /\ writes < MaxWrites
         /\ seq' = (seq + 1) % 256 /\ writer' = "first"
         /\ UNCHANGED <<writes, first, second, reader, left, right>>
WriteFirst == /\ writer = "first" /\ first' = writes + 1 /\ writer' = "second"
              /\ UNCHANGED <<writes, seq, second, reader, left, right>>
WriteSecond == /\ writer = "second" /\ second' = writes + 1 /\ writer' = "commit"
               /\ UNCHANGED <<writes, seq, first, reader, left, right>>
Commit == /\ writer = "commit" /\ writes' = writes + 1
          /\ seq' = (seq + 1) % 256 /\ writer' = "idle"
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
