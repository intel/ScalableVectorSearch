#!/usr/bin/env bash
# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -eu

: "${TLA2TOOLS_JAR:?Set TLA2TOOLS_JAR to the TLC jar}"
# Resolve caller-relative paths before changing to the model directory.
jar=$(realpath "$TLA2TOOLS_JAR")
logs=$(mktemp -d "${TMPDIR:-/tmp}/svs-models.XXXXXXXX")
cd "$(dirname "$0")"
states=$(mktemp -d "${TMPDIR:-/tmp}/svs-tlc.XXXXXXXX")
trap 'rm -rf -- "$states"' EXIT
printf 'Logs and counterexample traces: %s\n' "$logs"

check() {
    local module=$1 config=$2 invariant=${3:-}
    local status=0 log="$logs/$config.log"
    java -Xmx2g -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers "${TLC_WORKERS:-2}" \
        -noGenerateSpecTE -metadir "$states/$config" -config "$config.cfg" "$module.tla" \
        >"$log" 2>&1 || status=$?
    if [[ -z "$invariant" && "$status" -eq 0 ]] &&
       grep -Fq 'Model checking completed. No error has been found.' "$log"; then
        printf 'PASS  %s\n' "$config"
    elif [[ -n "$invariant" && ${4:-} != temporal && "$status" -eq 12 ]] &&
         grep -Fxq "Error: Invariant $invariant is violated." "$log"; then
        printf 'TRACE %s (%s)\n' "$config" "$invariant"
    elif [[ ${4:-} == temporal && "$status" -eq 13 ]] &&
         grep -Fxq "Error: Temporal property $invariant was violated." "$log"; then
        printf 'TRACE %s (%s)\n' "$config" "$invariant"
    else
        tail -20 "$log" >&2
        printf 'Unexpected result for %s (exit %s), see %s\n' "$config" "$status" "$log" >&2
        exit 1
    fi
}

# The first query excludes every positive write count below the wrap bound.
# The second must find a wrap at the bound, keeping the exclusion non-vacuous.
z3 SequenceWrap.smt2 > "$logs/SequenceWrap.log"
if [[ $(<"$logs/SequenceWrap.log") != $'unsat\nsat' ]]; then
    echo 'Unexpected result for the 64-bit sequence counter' >&2
    exit 1
fi
printf 'PASS  SequenceWrap.smt2\n'

z3 ScanProgress.smt2 > "$logs/ScanProgress.log"
if [[ $(<"$logs/ScanProgress.log") != $'sat\nunsat' ]]; then
    echo 'Unexpected scan progress result' >&2
    exit 1
fi
printf 'PASS  ScanProgress.smt2\n'

for model in CompactionGate ConcurrentIndex; do
    lean -DwarningAsError=true "$model.lean"
    printf 'PASS  %s.lean\n' "$model"
done

check ConcurrentIndex ConcurrentIndex
if [[ ${TLC_EXTENDED:-0} == 1 ]]; then
    check ConcurrentIndex RepeatedCompaction
fi
check ConcurrentIndex Drain
check SlotAllocation SlotAllocation
check SlotAllocation AtomicFallback
check Publication Publication
check EdgeCleanup EdgeCleanup
check BuildNeighbors BuildNeighbors
check GraphPacking GraphPacking
check NodeRead NodeRead

check ConcurrentIndex SlotReuse NoReboundResult
check DeleteTicket DeleteTicket TicketStillNamesDeletion
check SlotAllocation ReservationOwnership OneReservationPerSlot
check Publication SizeBound SizeFitsStorage
check Publication DeleteResponse ReportedDeletionWon
check EdgeCleanup OverlappingCleanup NoEdgeToEmpty
check BuildNeighbors PendingCandidate ReadInitializedCandidate
check NodeRead VersionWrap AcceptedSnapshot

check Publication SizeSample SizeSampleExact
check Publication GuardedPublication
check EdgeCleanup SerialCleanup
check BuildNeighbors PinnedCandidate
check ConcurrentIndex PinnedRead
check DeleteTicket StampedTicket
check NodeRead WideCounter


check CleanupProgress UnsafeBatchCleanup NoDanglingEdge
check CleanupProgress SerialBatchCleanup
check CleanupProgress OwnedBatchCleanup
check CleanupProgress UnsafeDisjointProgress
check CleanupProgress UnsafeOverlapProgress
check CleanupProgress SerialDisjointProgress IndependentPruned temporal
check CleanupProgress SerialOverlapProgress IndependentPruned temporal
check CleanupProgress OwnedDisjointProgress
check CleanupProgress OwnedOverlapProgress

check CleanupSharedSource CleanupSharedSource
check CleanupSharedSource CleanupUnlockedSource NoLostPrune
check CleanupSharedSource CleanupLostRetry RetryReclaims temporal

check ReusePolicy CompactionOnlyReuse
check ReusePolicy ImmediateReuse NoReboundEdge
check ReusePolicy ReuseWithoutDrain NoReboundEdge
check ReusePolicy PackWithActiveWriter PackedAfterDrain
check ReusePolicy AppendDuringUnlink NoAppendDuringUnlink
