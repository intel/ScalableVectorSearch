---------------------------- MODULE DeleteTicket -----------------------------
\* Copyright (C) 2026 Intel Corporation
\* SPDX-License-Identifier: Apache-2.0
EXTENDS ConcurrentIndex
VARIABLES ticket, stale, acceptedStale
allVars == <<vars, ticket, stale, acceptedStale>>
TicketInit == Init /\ ticket = [slot |-> None, epoch |-> 0] /\ stale = FALSE
                   /\ acceptedStale = FALSE
\* The caller retains one DeleteResponse while other clients continue mutating.
Track ==
    /\ Next
    /\ IF deleting # None /\ SoftDelete /\ ticket.slot = None
       THEN /\ ticket' = [slot |-> deleting, epoch |-> epoch] /\ stale' = FALSE
       ELSE /\ ticket' = ticket
            /\ stale' = (stale \/ (ticket.slot # None /\ ticket.epoch = epoch /\
                      PhaseAt(ticket.slot) = "Deleted" /\ PhaseAt(ticket.slot)' = "Empty"))
    /\ UNCHANGED acceptedStale
UseTicket ==
    /\ ticket.slot # None /\ ticket.epoch = epoch /\ PhaseAt(ticket.slot) = "Deleted"
    /\ SelectDeleted(ticket.slot)
    /\ acceptedStale' = stale
    /\ UNCHANGED <<ticket, stale>>
TicketSpec == TicketInit /\ [][Track \/ UseTicket]_allVars
TicketStillNamesDeletion == ~acceptedStale
=============================================================================
