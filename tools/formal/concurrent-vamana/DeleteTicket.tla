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
---------------------------- MODULE DeleteTicket -----------------------------
EXTENDS ConcurrentIndex
CONSTANT StampTicket
VARIABLES ticket, stale, acceptedStale, serial, reclaimedAt
allVars == <<vars, ticket, stale, acceptedStale, serial, reclaimedAt>>
TicketInit == Init /\ ticket = [slot |-> None, epoch |-> 0, stamp |-> 0] /\ stale = FALSE /\ serial = 0
                   /\ reclaimedAt = [s \in SlotNumbers |-> 0]
                   /\ acceptedStale = FALSE
\* The caller retains one DeleteResponse while other clients continue mutating.
Track ==
    /\ Next
    /\ LET frees == cleaning # None /\ PhaseAt(cleaning) = "Deleted"
                    /\ slots'[cleaning].phase = "Empty"
       IN IF StampTicket /\ frees
          THEN /\ serial < 2 /\ serial' = serial + 1
               /\ reclaimedAt' = [reclaimedAt EXCEPT ![cleaning] = serial + 1]
          ELSE UNCHANGED <<serial, reclaimedAt>>
    /\ IF deleting # None /\ SoftDelete /\ ticket.slot = None
       THEN /\ ticket' = [slot |-> deleting, epoch |-> epoch, stamp |-> serial] /\ stale' = FALSE
       ELSE /\ ticket' = ticket
            /\ stale' = (stale \/ (ticket.slot # None /\ ticket.epoch = epoch /\
                      PhaseAt(ticket.slot) = "Deleted" /\ PhaseAt(ticket.slot)' = "Empty"))
    /\ UNCHANGED acceptedStale
UseTicket ==
    /\ ticket.slot # None /\ ticket.epoch = epoch /\ PhaseAt(ticket.slot) = "Deleted"
    /\ (~StampTicket \/ reclaimedAt[ticket.slot] <= ticket.stamp)
    /\ SelectDeleted(ticket.slot)
    /\ acceptedStale' = stale
    /\ UNCHANGED <<ticket, stale, serial, reclaimedAt>>
TicketSpec == TicketInit /\ [][Track \/ UseTicket]_allVars
TicketStillNamesDeletion == ~acceptedStale
=============================================================================
