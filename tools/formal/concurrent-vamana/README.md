<!--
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
-->

# Concurrent Vamana formal models

These models describe the concurrency protocols of SVS `MutableVamanaIndex` at
revision `daeeee4`. TLA+ explores interleavings of the implementation steps.
Lean proves properties of the logical index for arbitrary finite histories and
unbounded slot and worker identifiers. The allocator, graph and accounting
checks below test assumptions that the logical index makes about those components.

## Running the checks

Put Java, Z3 and Lean 4.12.0 on PATH and set `TLA2TOOLS_JAR` to the TLC tools jar.
CI pins Lean 4.12.0 and TLA+ tools v1.8.0. Relevant pull requests run the
standard suite. A weekly scheduled run adds the four-slot compaction search.
The runner checks both Lean files and the standard TLC configurations, prints the
directory containing the full logs, and removes the temporary TLC state databases.
[TLA+ tools](https://github.com/tlaplus/tlaplus/releases) · [Lean 4.12](https://github.com/leanprover/lean4/releases/tag/v4.12.0)

```sh
cd tools/formal/concurrent-vamana
TLA2TOOLS_JAR=/path/to/tla2tools.jar ./check.sh
```

`PASS` means the checker completed the specified proof or finite search.
`TRACE` means TLC violated the named invariant or temporal property and recorded a counterexample.
Z3 checks the 64-bit counter separately with bit-vector arithmetic. The solver
must return `unsat` below the wrap bound and `sat` at the bound.
For exhaustive search, `ScanProgress.smt2` checks a growing dataset. The old
loop guard allows an active iteration to revisit the same offset (for example,
one row at entry and two after an append). With the snapshot guard every active
iteration reduces the remaining row count. This integer model assumes positive
batch size, representable endpoint addition and completion of each individual batch.
The runner checks the TLC exit code and the name of the violated property. To examine a proposed
fix, run its configuration directly. Once the old counterexample disappears,
run the surrounding positive checks and update the expected result in
`check.sh`. For example, the two commands below compare the current allocator
with a fallback scan that claims a slot using compare-and-exchange.

```sh
run=$(mktemp -d)
java -cp "$TLA2TOOLS_JAR" tlc2.TLC -noGenerateSpecTE -metadir "$run/current" \
  -config ReservationOwnership.cfg SlotAllocation.tla
java -cp "$TLA2TOOLS_JAR" tlc2.TLC -noGenerateSpecTE -metadir "$run/cas" \
  -config AtomicFallback.cfg SlotAllocation.tla
```

## What each model checks

| Model | C++ path and checked contract |
| --- | --- |
| [ConcurrentIndex](ConcurrentIndex.tla) | `add_points` claims, maps, initializes, elects an anchor and publishes. A duplicate reservation rolls back. Delete may wait for a pending insertion while holding the translator lock. Cleanup removes stale translations and retains a deleted routing anchor. Rename moves a live mapping. Search or an iterator may hold a candidate through translation or across calls. Save drains writers, and compaction drains all storage holders. Both compaction overloads remap slots, advance the epoch and retain the live IDs. [dynamic_index.h](../../../include/svs/concurrent/dynamic_index.h) · [iterator.h](../../../include/svs/concurrent/iterator.h) |
| [SlotAllocation](SlotAllocation.tla) | The singleton fast scan snapshots the tail limit, loads the reuse hint and claims with CAS. The fallback checks a slot then stores Pending under the allocator mutex. Failed association frees the slot and lowers the two hints in separate steps. Checks physical bounds and competing reservations. [add_points](../../../include/svs/concurrent/dynamic_index.h) |
| [Publication](Publication.tla) | One batch publishes each Valid status before its single size credit. Each deleter prechecks, waits, attempts the node-locked CAS, debits on success and returns its report. Checks modular accounting and the final live count, including competing deleters. [add_points and delete_entries](../../../include/svs/concurrent/dynamic_index.h) |
| [DeleteTicket](DeleteTicket.tla) | Extends the core actions with a retained single-slot `DeleteResponse`. The caller can submit it after another client deletes, cleans or reuses the slot. Selection checks the current epoch and Deleted status. [consolidate_edges_of](../../../include/svs/concurrent/dynamic_index.h) |
| [EdgeCleanup](EdgeCleanup.tla) | A source writer registers a new edge before checking eligibility and publishing under its node lock. Cleaners select a non-anchor target, collect and reset reverse edges, prune under the source lock, then release the slot. Checks that a live source has no edge to the freed target. [graph.h](../../../include/svs/concurrent/graph.h) · [consolidate.h](../../../include/svs/concurrent/consolidate.h) |
| [BuildNeighbors](BuildNeighbors.tla) | A singleton builder snapshots the initialized pending registry, chooses a candidate, reads data for distance, then attempts a source-locked backlink. A deleted parent can force a retry. Checks admission during publication and readiness of the selected candidate across slot reuse. [vamana_build.h](../../../include/svs/concurrent/vamana_build.h) · [graph.h](../../../include/svs/concurrent/graph.h) |
| [GraphPacking](GraphPacking.tla) | Two tail moves copy outgoing neighbors, discover incoming neighbors through reciprocal and reverse edges, and remap rows under source locks. TLC starts from every directed loop-free graph on three occupied slots and every reverse map satisfying the asymmetric-edge coverage contract for the two moved nodes. The final graph must equal the original graph under the relocation. [compact_locked](../../../include/svs/concurrent/dynamic_index.h) · [reverse_edges.h](../../../include/svs/concurrent/reverse_edges.h) |
| [NodeRead](NodeRead.tla) | A serialized writer updates two adjacency words under the eight-bit node seqlock. A reader samples both and validates its starting version. Checks that every accepted pair came from one completed write. [seqlock.h](../../../include/svs/lib/concurrency/seqlock.h) · [greedy_search.h](../../../include/svs/concurrent/greedy_search.h) |

The default core search reaches 695,459 distinct states with three slots, two
external IDs, two adders, one deleter, one cleaner, one reader and at most one
compaction. The allocator uses zero-based C++ slot numbers. The core uses
one-based slots and reserves zero for absence. Local worker IDs, graph vertex
numbers and counter widths belong to their respective configurations. Set `TLC_EXTENDED=1` when running `check.sh`
to include four slots and two successive full or targeted compactions.

`Drain.cfg` additionally checks that once either gate has closed, the exclusive
holder eventually acquires it. This assumes weak fairness for finishing an
admitted operation and taking a continuously available lock. Time spent
acquiring the gatekeeper itself is outside that claim.

## Counterexamples and repair obligations

| Configuration | Observable failure and what a repair must establish |
| --- | --- |
| [ReservationOwnership](ReservationOwnership.cfg) | A duplicate add rolls back and lowers the tail. A fast scan retains the older, larger limit. Both scans can now inspect the same empty slot. The fast CAS succeeds between the fallback's check and store, and both adders claim ownership. The bounded [atomic fallback variant](AtomicFallback.cfg) retries a lost claim and preserves single ownership. |
| [SlotReuse](SlotReuse.cfg) | A search selects a non-anchor slot. Delete, cleanup and reuse occur before translation, in one compaction epoch. The translator returns a replacement ID with the previous vector's distance. Preserve vector identity from scoring through translation, including cached iterator candidates. |
| [DeleteTicket](DeleteTicket.cfg) | A retained delete response passes the epoch and Deleted checks after the slot is reclaimed, reused and deleted again. If a response must identify its original deletion, it needs an identity check that survives same-epoch reuse. |
| [OverlappingCleanup](OverlappingCleanup.cfg) | One cleaner collects the only incoming source and resets the reverse list. A second cleaner sees an empty list and releases the slot before the first prunes the edge. Reclamation must wait for the prune work associated with the target. The one-cleaner configuration checks the same writer/cleaner handshake. |
| [SizeBound](SizeBound.cfg) | A delete sees a newly Valid slot before the batch add credits the live count. Its debit wraps zero, so a concurrent `size()` can exceed storage capacity. The final credit restores the correct quiescent count. The fixture uses an eight-bit unsigned count to make the wrapped value readable. |
| [DeleteResponse](DeleteResponse.cfg) | Two deleters pass the precheck for one mapped slot. Only one CAS changes its state, yet the losing call reports a successful deletion. Couple the count and response entry to the CAS outcome. |
| [PendingCandidate](PendingCandidate.cfg) | A builder snapshots a registered, initialized slot. Another client later reuses it. The replacement is Pending and passes the eligibility test before its new vector is ready. Preserve the candidate’s incarnation and data readiness through the distance read. |
| [VersionWrap](VersionWrap.cfg) | During one reader attempt, 128 completed writes on the same node return the byte to its original even value. Validation can accept words from different revisions. A version-based repair needs a bound on writes during a read or a protocol that prevents this ambiguity. |

For the search case, a local C++ probe used an inline pool to pause after the
batch produced internal IDs and before translation. Searching the old vector
returned ID 100 at squared L2 distance 0. With the overlap, it returned ID 200
at distance 0. The replacement's actual squared L2 distance was 1,000,000.
The other seven rows are model counterexamples.

## Checking the repairs

The runner preserves the baseline counterexamples and also checks the following
protocol changes with the same bounds as their baseline configurations.

| Configuration | Repair and observable property |
| --- | --- |
| AtomicFallback | The fallback allocator claims the slot by CAS. Each reservation has one owner. |
| GuardedPublication | The final publication loop and each successful deletion hold the live-count mutex through accounting. A size sample taken outside those critical sections equals the number of Valid slots. Only the winning deletion reports success. SizeSample reproduces the intermediate repair that credited two still-Pending entries before publication. |
| SerialCleanup | Two cleaners may request the same target. One cleaner owns selection through reclamation, preserving the incoming-edge invariant. |
| PinnedCandidate | Reclamation waits for a builder that holds shared storage across snapshot, scoring and backlink insertion. A chosen candidate has initialized data at scoring. |
| PinnedRead | Reclamation drains active readers and builders. An iterator drops cached candidates on the next entry after reclamation, represented by clearing its paused cache. |
| StampedTicket | Reclamation records a per-slot serial and the ticket records its issue serial. The two-slot configuration allows up to two reclamations and checks that a reused slot cannot be selected by a retained ticket. |
| WideCounter | Over the same 128 writes as VersionWrap, the 64-bit counter is represented by its exact unwrapped value (at most 256). |

The publication model exposes individual slot transitions to other observers.
Only the size sample and competing status writers are serialized. Separate API
calls can still observe different index states.

## Lean theorems and scope

* `indexMappingsUnique` proves that each mapped external ID belongs to at most
  one slot after any reachable index history. This includes pending mappings,
  displaced tombstones, rename, rollback and compaction.
* `compactPreservesLive` proves both directions of live-ID preservation over
  any finite sequence of tombstone clearances and tail-to-empty-hole moves.
  `reachableGatesSafe` and `snapshotStable` prove storage exclusion and
  stability of the saved slot table, anchor and epoch.
* `activeCacheCurrent` proves epoch validation for a resumed reader.
  `epochAloneAllowsReuse` gives a same-epoch counterexample. `validatedVector`
  proves a candidate repair under explicit assumptions that reuse advances a
  nonwrapping slot generation, compaction advances the epoch, and an unchanged
  stamp retains the vector. The C++ index currently uses the epoch.
* `pruneRemovesIncoming` proves the incoming-edge cleanup obligation given
  reverse-edge coverage. `remapAdjacency` and `remapPreservesStorage` specify
  the graph expected after relocation.
* `equalByteBelowWrap` and `byteWrap` establish the arithmetic boundary for
  seqlock validation at any starting version. The standalone gate proof also
  allows arbitrarily many shared storage holders.
  [ConcurrentIndex.lean](ConcurrentIndex.lean) · [CompactionGate.lean](CompactionGate.lean)

The core treats a reservation as exclusive, represents one vector per add, and
makes each translator mutation and exclusive compaction body atomic. The focused
models open those steps at the source boundaries listed above. GraphPacking
starts after deletion pruning, requires a consistent reverse index at entry,
and groups each reverse-list collection into one step. NodeRead uses
sequentially consistent word accesses. The model suite covers the concurrency
protocol of the single-vector index. ANN ranking and recall, SIMD and vector
arithmetic, C++ weak-memory and object-lifetime rules, exception recovery beyond
reservation rollback, file encoding/loading, and the multi-label wrapper remain
outside the proof. There is no machine-checked refinement from C++ to either
formal language.

## Executable experiments

The [experiments](experiments) directory exercises an SVS checkout selected at
configure time. The reference, geometry and recovery oracles use squared L2.
The formal CI job runs TLC, Lean and Z3. The following experiments run separately.

| Source | Property checked |
| --- | --- |
| [histories.cpp](experiments/histories.cpp) and [check_histories.py](experiments/check_histories.py) | Three threads issue add, delete, has_id and size. The checker searches for a sequential explanation consistent with call intervals, results and the final set. |
| [reference.cpp](experiments/reference.cpp) | A sequential map tracks live IDs and vectors through insertion, deletion, rename, consolidation and compaction. Each step compares size, ID enumeration and the distance to the returned neighbor. |
| [geometry.cpp](experiments/geometry.cpp) | Rename and distance-preserving coordinate transforms retain squared L2. Exact top-k distances must match brute force. Graph results must have distinct live IDs and the distances to their vectors. |
| [recovery.cpp](experiments/recovery.cpp) | The original index and the index restored from a native stream must match the map after subsequent mutations. A rejected batch must preserve observable state and allow a corrected retry. |
| [vector-publication.cpp](experiments/vector-publication.cpp) | One writer initializes three coordinates before publishing Valid. A reader observing that publication must see all three. Weakening either side of release/acquire must produce a modeled data race. |
| [memory.cpp](experiments/memory.cpp) | Checks single-coordinate publication and consistency of a two-word seqlock read. Its negative control removes the fences and must admit an inconsistent snapshot. |

From the model checkout, set SVS_SOURCE_DIR to the absolute path of the
implementation checkout. The exact-search experiments require the fix in #524
(tested on 437f1d5). For the two memory models set RELACY_SOURCE_DIR to a local
checkout of dvyukov/relacy at 8fa4178d8c1c4106cd941d17da1e26b2cc9e377b.
The history checker requires Python 3.10 or later.

```sh
models=tools/formal/concurrent-vamana/experiments
cmake -S "$models" -B build-experiments -DCMAKE_BUILD_TYPE=Release \
  -DSVS_SOURCE_DIR="$SVS_SOURCE_DIR" -DRELACY_SOURCE_DIR="$RELACY_SOURCE_DIR"
cmake --build build-experiments --target histories reference geometry recovery memory vector-publication -j4
./build-experiments/histories > histories.tsv
python3 "$models/check_histories.py" histories.tsv
./build-experiments/reference
./build-experiments/geometry
./build-experiments/recovery
./build-experiments/memory
./build-experiments/vector-publication
```

The history checker exits with a failure if a recorded history has no legal ordering.
Real scheduling varies between runs. Each Relacy executable exits successfully only
when the positive model passes and its deliberately weakened controls produce the
expected diagnostic. The publication models cover a single use of a slot.

## Independent cleanup progress

[CleanupProgress.tla](CleanupProgress.tla) composes two instances of EdgeCleanup.
Each deleted slot starts with one live incoming edge from a distinct source.
Cleaner A collects the incoming sources for X. Cleaner B requests Y, or both X and Y.
The safety runs let both callers advance. The progress runs pause A immediately
before pruning X and check that B eventually removes the incoming edge to Y.
Weak fairness applies to the remaining enabled steps, so scheduling alone
cannot starve B. Returning from the entire call is outside this progress property.

| Protocol | No edge to a freed slot | Progress on independent Y, disjoint / overlapping batch |
| --- | --- | --- |
| Uncoordinated | Counterexample | Pass / pass |
| Call-wide mutex | Pass | Counterexample / counterexample |
| One cleaner per target | Pass | Pass / pass |

The ownership variant matches the C++ claim, prune and reclaim phases. B skips
X while A owns it. Reverse entries remain available until reclamation, and
reclamation requires every active pruner to drop its shared storage lock.
Slot reuse, compaction, exceptions, shared incoming sources and thread pool
scheduling are outside this projection.
The C++ regression in #524 pauses A before its pruning job and observes the actual
incoming edge to Y after B's pruning job.

[CleanupSharedSource.tla](CleanupSharedSource.tla) adds a shared incoming
source and an interruption after collection. Each read/commit pair owns that
source's node lock. The unlocked control can restore an edge from a stale
adjacency snapshot. An interrupted cleaner releases its claim and leaves the
reverse record available. The bounded model allows one interruption per target
and checks that fair retries reclaim both interrupted targets. A control that
clears reverse records during collection loses this retry path. The C++ regression
also checks that an insertion cannot reuse the interrupted slot until retry.

The optional cleanup benchmark uses 4,096 deleted targets with distinct incoming
sources, fixed batches of 16, and one concurrent batch-search caller. It compares
the default four-thread native pool with a caller-inline pool at 1, 2, 4 and 8
cleaners. Each row reports uniquely reclaimed slots per second, search p99 in
microseconds, and the number of searches in that sample. These are end-to-end
workload numbers. The pools differ in both dispatch and internal parallelism.

```sh
cmake --build build-experiments --target cleanup-pools -j4
./build-experiments/cleanup-pools
```

## Slot reuse policy from review

[ReusePolicy.tla](ReusePolicy.tla) models the reverse-edge removal and forward
publication as separate steps. It follows one deleted slot, one source writer,
one cached edge, one append and one compaction. Generation tags represent object
identity at the physical slot. The model abstracts the packed row and graph
remapping. It assumes that a reader holding a cached edge participates in the
storage gate. It does not model the centroid calculation in #525.

| Configuration | Expected TLC result |
| --- | --- |
| CompactionOnlyReuse | The #525 append policy preserves edge identity and packs only after holders drain. Requested compaction finishes under weak fairness. |
| ImmediateReuse | A forward edge still names the old generation when insertion reuses its slot. |
| ReuseWithoutDrain | A cached edge can survive packing and resolve to the replacement row. |
| PackWithActiveWriter | Packing overlaps a writer that has removed the reverse entry but has yet to publish. |
| AppendDuringUnlink | The #525 profile reaches the review window with a published old forward edge and a successful tail append. The deliberately false invariant makes the runner require this witness. |

The Lean theorem `sharedHolderPreventsRebinding` shows that any positive number
of shared holders prevents a generation change in the abstract gate protocol.
The C++ connection depends on the corresponding operations holding the real
storage guard throughout the lifetime of their cached references.

To derive scenarios for a changed reuse policy, identify where a reference is
captured, when a slot becomes logically empty, and which action gives that
position a new identity. Pause the holder at each publication boundary, run the
allocation or packing step, and check the identity when the holder resumes.
The cleanup ownership, overlap and retry configurations remain in the runner.
