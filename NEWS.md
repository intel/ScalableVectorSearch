# SVS 0.6.0 Release Notes

## Additions and Changes

* Range search in the core Vamana index classes, also in the C API via the batch iterator; LVQ and LeanVec set radii on their primary distances (#507, #480)

* In-graph top-k filtered search in `[Mutable]VamanaIndex` and orchestrators, now used by the C API and the C++ runtime (#489, #516)

* Grouped search (`IDGrouper`): `search` and `range_search` return at most one result per group, with `k` counting groups (#466)

* Search cancellation: cancel predicate and completion flag for filtered search, a cancellation callback in the C API, and partial results from cancelled searches (LVQ/LeanVec re-rank the candidates found so far) (#502, #484, #483)

* Primary-only LeanVec storage (`LeanVecLVQ4PrimaryOnly`, `LeanVecLVQ8PrimaryOnly`) in the C++ runtime and `LeanDataset` (#338)

* C API: `SVS_SYNC_KIND_FINE_GRAIN` backed by the concurrent dynamic index, `svs_index_load_stream_dynamic_ex`, search buffer capacity exposed, filter hit rate judged during the search only, and an OpenMP-disabled build (#418, #477, #486, #519)

* C API now ships as a conda package; binaries include LICENSE and THIRD-PARTY-PROGRAMS

* Concurrent dynamic index: save without consolidate/compact, refactored compaction, fixed writer starvation on the compact mutex (#470, #487, #424)

* Faster search-buffer insertion (branchless binary search) and dense internal-to-external ID translation (#464, #447)

* Fixed a race when adding back-edges, `find_medioid` returning an element that fails the predicate, region isolation on consolidation, and visited-set reset on batch-search resume (#479, #448, #512, #437)

* Fixed build with GCC 16.2 (#397)
