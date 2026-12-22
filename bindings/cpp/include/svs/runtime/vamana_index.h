/*
 * Copyright 2025 Intel Corporation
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
#include <svs/runtime/training.h>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace svs {
namespace runtime {
SVS_DECLARE_NAMESPACE_VERSION(0) {
namespace detail {
struct VamanaBuildParameters {
    size_t graph_max_degree = Unspecify<size_t>();
    size_t prune_to = Unspecify<size_t>();
    float alpha = Unspecify<float>();
    size_t construction_window_size = Unspecify<size_t>();
    size_t max_candidate_pool_size = Unspecify<size_t>();
    OptionalBool use_full_search_history = Unspecify<bool>();
};

struct VamanaSearchParameters {
    size_t search_window_size = Unspecify<size_t>();
    size_t search_buffer_capacity = Unspecify<size_t>();
    size_t prefetch_lookahead = Unspecify<size_t>();
    size_t prefetch_step = Unspecify<size_t>();
    // Minimum filter hit rate to continue a filtered search; below it the search
    // returns empty results. Unspecified means never give up.
    // Without a grouper, filtered search is applied inside the graph search and returns
    // the neighbors found, which may be fewer than k (missing entries are
    // {SIZE_MAX, +inf}). A row can be short even when k or more ids pass the filter,
    // because the search is approximate. The filter is called from search threads and
    // must not throw: an exception thrown by it aborts the process. With filter_stop > 0
    // the hit rate is that of all ids the search checks, over all queries of the call,
    // judged once at least max(k, 200, 1/filter_stop) ids per concurrently searched query
    // were checked; when it falls below filter_stop every row is returned empty. Smaller
    // searches can only give up on the pre-search sample (filter_estimate_batch). With a
    // grouper, the batch iterator is used.
    float filter_stop = Unspecify<float>();
    // Enable pre-search filter sampling to estimate hit rate before graph traversal.
    // Uses a random sample of IDs to trigger early exit (and, with a grouper, to set
    // the initial batch size). Ignored when filter_stop <= 0 and no grouper is given.
    OptionalBool filter_estimate_batch = Unspecify<bool>();
};
} // namespace detail

struct MemoryBreakdown {
    size_t graph_bytes = 0;
    size_t data_bytes = 0;
    size_t metadata_bytes = 0;
    size_t reverse_edges_bytes = 0;

    size_t total() const {
        return graph_bytes + data_bytes + metadata_bytes + reverse_edges_bytes;
    }
};

// Abstract interface for Vamana-based indices.
struct SVS_RUNTIME_API VamanaIndex {
    virtual ~VamanaIndex();

    using BuildParams = detail::VamanaBuildParameters;
    using SearchParams = detail::VamanaSearchParameters;

    struct DynamicIndexParams {
        size_t blocksize_exp = 30;
    };

    virtual Status add(size_t n, const float* x) noexcept = 0;
    virtual Status reset() noexcept = 0;

    virtual Status search(
        size_t n,
        const float* x,
        size_t k,
        float* distances,
        size_t* labels,
        const SearchParams* params = nullptr,
        IDFilter* filter = nullptr
    ) const noexcept = 0;

    virtual Status range_search(
        size_t n,
        const float* x,
        float radius,
        const ResultsAllocator& results,
        const SearchParams* params = nullptr,
        IDFilter* filter = nullptr
    ) const noexcept = 0;

    // Compute distance between stored vector `id` and `query` (dim floats).
    virtual Status
    get_distance(size_t id, const float* query, float* distance) const noexcept = 0;

    // Reconstruct `n` vectors by ID into `output` buffer (n * dim floats).
    virtual Status reconstruct_at(size_t n, const size_t* ids, float* output) noexcept = 0;

    // Utility function to check storage kind support
    static Status check_storage_kind(StorageKind storage_kind) noexcept;

    // Static constructors and destructors
    static Status build(
        VamanaIndex** index,
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        const VamanaIndex::BuildParams& params = VamanaIndex::BuildParams{},
        const VamanaIndex::SearchParams& default_search_params = VamanaIndex::SearchParams{}
    ) noexcept;

    /// As above, but the graph build that the first `add()` call triggers runs on `pool`.
    /// `pool` is borrowed until that `add()` call returns and may be destroyed after it;
    /// later searches run on a pool the runtime owns.
    static Status build(
        VamanaIndex** index,
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        ThreadPoolInterface& pool,
        const VamanaIndex::BuildParams& params = VamanaIndex::BuildParams{},
        const VamanaIndex::SearchParams& default_search_params = VamanaIndex::SearchParams{}
    ) noexcept;

    static Status destroy(VamanaIndex* index) noexcept;

    virtual Status save(std::ostream& out) const noexcept = 0;

    // Return the index memory usage in bytes.
    virtual size_t get_memory_usage() const noexcept = 0;

    // Return the bytes allocated by each index component.
    virtual Status get_memory_breakdown(MemoryBreakdown* out) const noexcept = 0;

    static Status load(
        VamanaIndex** index, std::istream& in, MetricType metric, StorageKind storage_kind
    ) noexcept;

    // Grouped search: one element per group, `k` counts groups, a null `grouper` is
    // the ungrouped search. No defaults, so the existing overloads stay unambiguous.
    // Not virtual: a new virtual here shifts every slot DynamicVamanaIndex declares.
    // Returns NOT_IMPLEMENTED with a grouper on an index the library did not create.
    Status search(
        size_t n,
        const float* x,
        size_t k,
        float* distances,
        size_t* labels,
        const SearchParams* params,
        IDFilter* filter,
        IDGrouper* grouper
    ) const noexcept;

    // Grouped range search: the best element of each group within the radius.
    Status range_search(
        size_t n,
        const float* x,
        float radius,
        const ResultsAllocator& results,
        const SearchParams* params,
        IDFilter* filter,
        IDGrouper* grouper
    ) const noexcept;

    // Load from a memory-mapped file.
    // The file is expected to be in the format produced by save().
    static Status map_to_file(
        VamanaIndex** index, const char* path, MetricType metric, StorageKind storage_kind
    ) noexcept;

    // Load from a memory buffer.
    // The buffer is expected to be in the format produced by save().
    static Status map_to_memory(
        VamanaIndex** index,
        void* data,
        size_t size,
        MetricType metric,
        StorageKind storage_kind,
        size_t* read_bytes = nullptr
    ) noexcept;
};

struct SVS_RUNTIME_API VamanaIndexLeanVec : public VamanaIndex {
    // Specialization to build LeanVec-based Vamana index with specified leanvec dims
    static Status build(
        VamanaIndex** index,
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        size_t leanvec_dims,
        const VamanaIndex::BuildParams& params = {},
        const VamanaIndex::SearchParams& default_search_params = {}
    ) noexcept;

    // Specialization to build LeanVec-based Vamana index with provided training data
    static Status build(
        VamanaIndex** index,
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        const LeanVecTrainingData* training_data,
        const VamanaIndex::BuildParams& params = {},
        const VamanaIndex::SearchParams& default_search_params = {}
    ) noexcept;
};

/// Element type of the per-query PQ distance lookup table. `Auto` picks the widest type
/// whose table fits half the per-core L2; FP16 and UInt8 approximate the FP32 distances.
enum class PQTableType { Auto, FP32, FP16, UInt8 };

struct PQParameters {
    /// Dimensions per subspace; must divide the index dimensionality.
    size_t subspace_width = Unspecify<size_t>();
    /// Centroids per subspace, at most 256 (one byte per code). Unspecified means 256.
    size_t num_centroids = Unspecify<size_t>();
    PQTableType table_type = PQTableType::Auto;
    /// Path to a codebook pretrained offline (`quantization::pq::Codebooks::save_raw`'s
    /// format). Empty (default): train from the data passed to the first `add()` call, as
    /// before.
    std::string codebook_path;
    /// Content id (`quantization::pq::Codebooks::codebook_id`) the file at
    /// `codebook_path` must have; the build fails before the graph build on a mismatch.
    /// 0 (default): not checked.
    uint64_t expected_codebook_id = 0;
};

// Static Vamana over product-quantized codes (StorageKind::PQ). Requires a runtime built
// with SVS_RUNTIME_ENABLE_PQ; otherwise every entry point returns NOT_IMPLEMENTED.
struct SVS_RUNTIME_API VamanaIndexPQ : public VamanaIndex {
    static Status build(
        VamanaIndex** index,
        size_t dim,
        MetricType metric,
        const PQParameters& pq_params,
        const VamanaIndex::BuildParams& params = {},
        const VamanaIndex::SearchParams& default_search_params = {}
    ) noexcept;

    /// As above, but the PQ compress and the static Vamana build that the first `add()`
    /// call triggers both run on `pool`. `pool` is borrowed until that `add()` call
    /// returns and may be destroyed after it; later searches run on a pool the runtime
    /// owns.
    static Status build(
        VamanaIndex** index,
        size_t dim,
        MetricType metric,
        const PQParameters& pq_params,
        ThreadPoolInterface& pool,
        const VamanaIndex::BuildParams& params = {},
        const VamanaIndex::SearchParams& default_search_params = {}
    ) noexcept;

    // The table type is not part of the saved index, so every load names it.
    static Status load(
        VamanaIndex** index, std::istream& in, MetricType metric, PQTableType table_type
    ) noexcept;

    static Status map_to_memory(
        VamanaIndex** index,
        void* data,
        size_t size,
        MetricType metric,
        PQTableType table_type,
        size_t* read_bytes = nullptr
    ) noexcept;

    /// Content hash of the codebook `index` was built with (see
    /// `quantization::pq::Codebooks::codebook_id`), whether trained or loaded from
    /// `PQParameters::codebook_path`. A caller that shares a per-query PQ lookup table
    /// across segments (one process, several PQ indexes built from the same codebook
    /// path) uses this to key the shared table and to catch a segment built from a
    /// different codebook file before it scores against the wrong table. A loaded index
    /// (`load()`/`map_to_memory()`) reports the id of the codebook stored in its file,
    /// the same id as after the `build()` that wrote it.
    static Status get_codebook_id(VamanaIndex* index, uint64_t* id) noexcept;

    /// Builds the per-query PQ asymmetric-distance lookup table for `index`'s codebook
    /// against `query` (length `query_dim`, must equal `index`'s dimensionality) into
    /// `*table` (resized to `num_subspaces * num_centroids`). `expected_codebook_id`
    /// (0 = skip) is checked against `index`'s own id first (see `get_codebook_id`) and
    /// the call fails instead of building a table from an unexpected codebook. A caller
    /// sharing this table across several PQ indexes built from the same `codebook_path`
    /// (e.g. once per query instead of once per segment) builds it once and reuses the
    /// result for every index with the same id.
    static Status build_table(
        VamanaIndex* index,
        const float* query,
        size_t query_dim,
        uint64_t expected_codebook_id,
        std::vector<float>* table
    ) noexcept;
};
} // SVS_DECLARE_NAMESPACE_VERSION(0)
} // namespace runtime
} // namespace svs
