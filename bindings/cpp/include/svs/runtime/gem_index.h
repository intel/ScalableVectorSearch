/*
 * Copyright 2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <svs/runtime/api_defs.h>

#include <cstddef>
#include <cstdint>
#include <iosfwd>

namespace svs {
// Declared, not included: the fp16 build overloads take only a pointer, so this header
// stays free of core-library headers. Must match svs/lib/float16.h's declarations.
namespace float16 {
class Float16;
}
using Float16 = float16::Float16;

namespace runtime {
SVS_DECLARE_NAMESPACE_VERSION(0) {

/// Parameters for `GemTrainingData::build`. `num_centroids`/`num_sample_passages` mirror
/// `GemBuildParameters`'s fields of the same name: 0 selects the core library's own
/// default (colbert_num_partitions/colbert_sample_size).
struct GemTrainingParameters {
    size_t num_centroids = 0;
    size_t num_sample_passages = 0;
    uint32_t seed = 42;
    size_t num_threads = 0; // 0: omp_get_max_threads(), as GemBuildParameters does
};

/// A GEM codebook trained once, independent of any index, so `GemIndex::build` can skip
/// training when given one. Not defined in training.h: that header is built without GEM
/// (gated by SVS_RUNTIME_ENABLE_GEM, which also requires MKL).
struct SVS_RUNTIME_API GemTrainingData {
    virtual ~GemTrainingData();

    /// `tokens`/`offsets`: same CSR layout as `GemIndex::build`'s.
    static Status build(
        GemTrainingData** training_data,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        const GemTrainingParameters& = {}
    ) noexcept;

    /// As above, but training runs on `pool` and the runtime starts no thread.
    /// `pool` is borrowed for this call only; `GemTrainingParameters::num_threads` is
    /// ignored.
    static Status build(
        GemTrainingData** training_data,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        ThreadPoolInterface& pool,
        const GemTrainingParameters& = {}
    ) noexcept;

    /// As the two overloads above, with fp16 tokens (`svs::Float16`), widened to fp32 on
    /// read: the same codebook as their fp32 widening, without an fp32 copy.
    static Status build(
        GemTrainingData** training_data,
        size_t dim,
        size_t n_docs,
        const Float16* tokens,
        const size_t* offsets,
        const GemTrainingParameters& = {}
    ) noexcept;
    static Status build(
        GemTrainingData** training_data,
        size_t dim,
        size_t n_docs,
        const Float16* tokens,
        const size_t* offsets,
        ThreadPoolInterface& pool,
        const GemTrainingParameters& = {}
    ) noexcept;

    static Status destroy(GemTrainingData* training_data) noexcept;

    virtual Status save(std::ostream& out) const noexcept = 0;
    static Status load(GemTrainingData** training_data, std::istream& in) noexcept;

    virtual size_t num_centroids() const noexcept = 0;
    virtual size_t dimensions() const noexcept = 0;
};

/// Transport-simplex pivot start `QEmd` uses while building the graph. Both choices find
/// the same optimum; they differ only in pivot count, not graph quality.
enum class GemTransportStart { NorthWest, CheapestRow };

/// Pair-cache sizing of one graph build and its counts so far. The predicted hit rate is
/// calibrated on MS MARCO passage builds only.
struct GemPairCacheStatistics {
    size_t budget_bytes = 0;
    size_t slots = 0;
    double slots_per_doc = 0.0;
    double predicted_hit_rate = 0.0;
    uint64_t lookups = 0;
    uint64_t hits = 0;
};

/// Cumulative pair-cache counts once `inserted_fraction` of the documents had their
/// first-pass graph insert; `target_fraction` is the 1, 2, 5, 10, 25 or 50% mark it serves.
struct GemPairCacheReading {
    double target_fraction = 0.0;
    double inserted_fraction = 0.0;
    uint64_t lookups = 0;
    uint64_t hits = 0;
};

/// Receives build statistics during `GemIndex::build`, on the thread that called it. With
/// `qemd_pair_cache` off, no method is called. The build never acts on what it reports.
struct SVS_RUNTIME_API_INTERFACE GemBuildObserver {
    /// Before graph construction; `lookups` and `hits` are 0.
    virtual void pair_cache_sized(const GemPairCacheStatistics&) noexcept {}
    virtual void pair_cache_reading(const GemPairCacheReading&) noexcept {}
    /// After graph construction, with the whole build's counts.
    virtual void pair_cache_finished(const GemPairCacheStatistics&) noexcept {}
    virtual ~GemBuildObserver() = default;
};

/// The predicted hit rate of `GemPairCacheStatistics` for `slots_per_doc` slots per
/// document over `n_docs` documents.
SVS_RUNTIME_API double
gem_pair_cache_predicted_hit_rate(double slots_per_doc, size_t n_docs) noexcept;

/// Smallest `qemd_pair_cache_gib`, unrounded, whose predicted hit rate over `n_docs`
/// documents reaches `hit_rate`; +infinity if no budget does, since the cache holds at most
/// a fixed number of slots per document.
SVS_RUNTIME_API double
gem_pair_cache_gib_for_hit_rate(double hit_rate, size_t n_docs) noexcept;

/// Parameters for `GemIndex::build`. See `GEM_MILVUS_DESIGN.md`'s "Layer 1" for the
/// pipeline each field feeds: codebook training, graph construction, and the optional
/// router.
struct GemBuildParameters {
    size_t num_centroids = 0;             // 0: auto, 2^floor(log2(16*sqrt(tokens)))
    size_t graph_max_degree = 24;         // R
    size_t construction_window_size = 80; // L
    float alpha = 1.2f;
    size_t prune_to = 0;                // 0: R - 4
    size_t max_candidate_pool_size = 0; // 0: 3L
    GemTransportStart start = GemTransportStart::NorthWest;
    bool build_router = true;   // train and save a GemRouter for search-time routing
    bool route_inserts = false; // route graph inserts too (GEM-style); off keeps the
                                // reference graph
    uint32_t seed = 42;
    bool keep_tokens_for_rerank =
        false; // opt-in: keeps tokens, at token_precision, for the AMX MaxSim re-rank
    GemTokenPrecision token_precision =
        GemTokenPrecision::BF16; // read only when keep_tokens_for_rerank is set
    size_t num_threads = 0;      // 0: omp_get_max_threads(), as the IVF runtime does
    // Read only by the GemTrainingData build: a from-scratch build has no codebook to
    // refine. 0 (default) skips refine.
    size_t codebook_refine_epochs = 0;
    // qEMD lower-bound skip aggressiveness for search and prune: 0 disables it. Not
    // saved with the index, like `start`.
    float qemd_skip_s = 0.0f;
    // Caches exact qEMD solves during the graph build only. Not saved with the index.
    bool qemd_pair_cache = false;
    // Pair cache memory budget in GiB, fractions allowed, held for the graph build only;
    // read only when `qemd_pair_cache` is set. Must be positive.
    double qemd_pair_cache_gib = 8;
    // Borrowed for the build() call only; null reports nothing.
    GemBuildObserver* observer = nullptr;
};

/// Parameters for `GemIndex::search`. `native_rerank` is rejected with
/// `INVALID_ARGUMENT` unless the index was built with `keep_tokens_for_rerank`.
struct GemSearchParameters {
    size_t search_window_size = 1000; // W. Clamped up to k
    size_t router_nprobe = 4;         // coarse clusters per query token; 0: fixed entry
                                      // point only
    bool native_rerank = false;
};

/// What happened to the qEMD distance requests of one graph-build phase: each is skipped
/// by the lower bound, answered by the pair cache, or solved.
struct GemQemdPhaseAccount {
    uint64_t requests = 0;
    uint64_t skipped_bound = 0;
    uint64_t cache_hits = 0;
    uint64_t solved = 0;
    /// requests == skipped_bound + cache_hits + solved; false means a request path went
    /// uncounted.
    bool identity_holds = true;
};

/// qEMD requests of the graph build, per phase: candidate evaluation in greedy search
/// (`search`), robust prune (`prune`), and every other call (`other`).
struct GemQemdAccount {
    GemQemdPhaseAccount search;
    GemQemdPhaseAccount prune;
    GemQemdPhaseAccount other;
};

/// Runtime GEM (quantized multi-vector / late-interaction) index: a Vamana graph over
/// per-document token sets, searched with the quantized Chamfer distance (qCH). See
/// `GEM_MILVUS_DESIGN.md`'s "Layer 1" for the serialization layout and build pipeline.
struct SVS_RUNTIME_API GemIndex {
    /// `tokens`: fp32, row-major, `offsets[n_docs]` tokens of `dim` floats; `offsets` has
    /// `n_docs + 1` entries, `offsets[0] == 0`.
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;

    /// As above, but every build step runs on `pool` and the runtime starts no thread.
    /// `pool` is borrowed for this call only; `GemBuildParameters::num_threads` is ignored.
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        ThreadPoolInterface& pool,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;

    /// As the first build(), but from a codebook already trained by `GemTrainingData`:
    /// no k-means runs. `training_data` must not be null, its dimensions() must match
    /// `dim`, and its num_centroids() must match `build_params.num_centroids` unless that
    /// is 0 (auto); any mismatch returns INVALID_ARGUMENT naming both values.
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        const GemTrainingData* training_data,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;

    /// As above, but every build step runs on `pool` and the runtime starts no thread.
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        const GemTrainingData* training_data,
        ThreadPoolInterface& pool,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;

    /// The four overloads above, with fp16 tokens (`svs::Float16`, IEEE binary16, same
    /// CSR layout). Every step widens a token to fp32 when it reads it, so the index is
    /// the one their fp32 widening builds, and no fp32 copy of the tokens is made.
    /// `tokens` is read until build() returns, as in the fp32 overloads.
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const Float16* tokens,
        const size_t* offsets,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const Float16* tokens,
        const size_t* offsets,
        ThreadPoolInterface& pool,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const Float16* tokens,
        const size_t* offsets,
        const GemTrainingData* training_data,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;
    static Status build(
        GemIndex** index,
        size_t dim,
        size_t n_docs,
        const Float16* tokens,
        const size_t* offsets,
        const GemTrainingData* training_data,
        ThreadPoolInterface& pool,
        const GemBuildParameters& = {},
        const GemSearchParameters& default_search = {}
    ) noexcept;

    static Status destroy(GemIndex* index) noexcept;

    /// Scores are qChamfer distances, smaller is closer. `labels` are doc ordinals.
    /// Padding when fewer than `k` results exist: `label = size_t(-1)`,
    /// `distance = +inf`.
    virtual Status search(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t k,
        float* distances,
        size_t* labels,
        const GemSearchParameters* = nullptr,
        IDFilter* = nullptr
    ) const noexcept = 0;

    virtual Status save(std::ostream& out) const noexcept = 0;
    static Status load(GemIndex** index, std::istream& in) noexcept;

    virtual size_t size() const noexcept = 0; // docs
    virtual size_t dimensions() const noexcept = 0;
    virtual size_t num_centroids() const noexcept = 0; // K, for the report
    virtual size_t get_memory_usage() const noexcept = 0;
    /// The build's qEMD request account; every count is zero for an index that was loaded.
    virtual GemQemdAccount qemd_account() const noexcept = 0;

    virtual ~GemIndex();
};

/// Exact flat MaxSim index: the tier served for GEM segments too small for a graph to pay
/// for itself. Holds every document's tokens verbatim and scores each query by brute-force
/// MaxSim (`svs::distance::MaxSim<float>`); no training, no graph, no router.
struct SVS_RUNTIME_API GemFlatIndex {
    /// `tokens`/`offsets`: same CSR layout as `GemIndex::build`'s. Copies the tokens into
    /// an owned fp32 store; `tokens`/`offsets` are not retained past this call.
    static Status build(
        GemFlatIndex** index,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets
    ) noexcept;

    /// As above, but the store is quantized to `token_precision` instead of kept exact
    /// fp32, matching `GemBuildParameters::token_precision`'s memory/precision trade.
    static Status build(
        GemFlatIndex** index,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        GemTokenPrecision token_precision
    ) noexcept;

    static Status destroy(GemFlatIndex* index) noexcept;

    /// Scores are `-MaxSim` (smaller is closer), matching `GemIndex`'s native-rerank
    /// convention. Padding when fewer than `k` results exist: `label = size_t(-1)`,
    /// `distance = +inf`. Single-threaded per call: the host parallelises across calls.
    virtual Status search(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t k,
        float* distances,
        size_t* labels,
        IDFilter* = nullptr
    ) const noexcept = 0;

    virtual Status save(std::ostream& out) const noexcept = 0;
    /// Fails with `INVALID_ARGUMENT` if `in` holds a `GemIndex` stream rather than a
    /// `GemFlatIndex` one.
    static Status load(GemFlatIndex** index, std::istream& in) noexcept;

    virtual size_t size() const noexcept = 0; // docs
    virtual size_t dimensions() const noexcept = 0;
    virtual size_t get_memory_usage() const noexcept = 0;

    virtual ~GemFlatIndex();
};

} // SVS_DECLARE_NAMESPACE_VERSION(0)
} // namespace runtime
} // namespace svs
