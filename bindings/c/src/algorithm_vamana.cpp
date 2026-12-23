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
#include "algorithm_vamana.hpp"

#include "dispatcher_concurrent_vamana.hpp"
#include "dispatcher_dynamic_vamana.hpp"
#include "dispatcher_vamana.hpp"
#include "error.hpp"
#include "index.hpp"
#include "index_builder.hpp"
#include "index_vamana.hpp"
#include "storage.hpp"
#include "threadpool.hpp"
#include "types_support.hpp"

#include <svs/core/distance.h>
#include <svs/index/vamana/build_params.h>
#include <svs/index/vamana/dynamic_index.h>
#include <svs/index/vamana/index.h>
#include <svs/lib/neighbor.h>
#include <svs/orchestrators/dynamic_vamana.h>
#include <svs/orchestrators/vamana.h>

#include <algorithm>
#include <cassert>
#include <memory>
#include <shared_mutex>
#include <stdexcept>
#include <utility>

namespace svs::c_runtime {

namespace {
// FINE_GRAIN is served by the concurrent index; other kinds by the regular one.
bool uses_concurrent_index(svs_sync_kind_t sync_kind) {
    return sync_kind == SVS_SYNC_KIND_FINE_GRAIN;
}

std::shared_ptr<DynamicIndex> make_dynamic_index(
    const IndexBuilder& builder, svs::DynamicVamana&& index, svs_sync_kind_t sync_kind
) {
    if (uses_concurrent_index(sync_kind)) {
        return std::make_shared<ConcurrentIndexVamana>(
            builder, std::move(index), sync_kind
        );
    }
    return std::make_shared<DynamicIndexVamana>(builder, std::move(index), sync_kind);
}

template <typename SearchBufferType>
size_t estimate_search_memory_vamana(
    const AlgorithmVamana& algorithm,
    const IndexBuilder& builder,
    size_t num_queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter
) {
    if (search_params && search_params->type != algorithm.type) {
        throw std::invalid_argument("Search parameters type does not match algorithm type");
    }

    auto vamana_search_params = std::static_pointer_cast<AlgorithmVamana::SearchParams>(
        search_params ? search_params : algorithm.get_default_search_params()
    );

    auto params = vamana_search_params->get_search_parameters();
    size_t buffer_size =
        std::max(params.buffer_config_.get_total_capacity(), num_neighbors);

    // Extra per-worker heap allocated only by filtered searches (via
    // filtered_topk_search() and its per-worker BatchIterator).
    size_t filter_overhead = 0;
    if (id_filter != nullptr) {
        // filtered_topk_search() sizes its first batch to gather enough raw
        // candidates to leave ~num_neighbors survivors after filtering, then adds
        // the default batch-iterator headroom.
        size_t candidates = num_neighbors;
        const double rate = id_filter->filter_rate();
        if (rate > 0.0) {
            const double needed = static_cast<double>(num_neighbors) / rate;
            // A very low filter rate blows up the candidate buffer, which becomes the
            // Vamana search window and makes search() prohibitively slow. Reject such
            // configurations instead of returning a huge, unrepresentative estimate.
            // The cap is a heuristic: search windows beyond ~1M nodes are impractical.
            constexpr size_t MAX_FILTERED_CANDIDATES = 1'000'000;
            if (needed > static_cast<double>(MAX_FILTERED_CANDIDATES)) {
                throw std::invalid_argument(
                    "Filter rate is too low: the estimated candidate buffer would "
                    "exceed the practical search-window limit and make search "
                    "prohibitively slow"
                );
            }
            candidates = static_cast<size_t>(needed);
        }
        buffer_size =
            svs::ITERATOR_EXTRA_BUFFER_CAPACITY_DEFAULT + std::max(buffer_size, candidates);

        // Per-worker BatchIterator allocations bounded by buffer_size:
        //   results_: a batch of candidate neighbors (id + distance).
        //   yielded_: a node-based unordered_set<uint32_t> (stored key + next
        //             pointer per node, plus one bucket pointer per node).
        const size_t yielded_per_node = sizeof(uint32_t) + 2 * sizeof(void*);
        filter_overhead = buffer_size * (sizeof(svs::Neighbor<size_t>) + yielded_per_node);

        // filtered_topk_search() allocates one per-query count vector which total size
        // is num_queries * sizeof(size_t), but it is negligible for estimation.
    }

    // The 'fixed' query distance functor may add up to ~3 * dimension * sizeof(float)
    // per buffer, but that is negligible for estimation and intentionally ignored.
    const size_t per_buffer_size = SearchBufferType::estimate_memory_footprint(
                                       svs::index::vamana::SearchBufferConfig{buffer_size},
                                       params.search_buffer_visited_set_
                                   ) +
                                   filter_overhead;

    const auto threads_num = builder.pool_builder.get_threads_num();
    assert(threads_num > 0 && "Thread pool must have at least one thread");
    const size_t buffers_num = std::min(threads_num, num_queries);

    return per_buffer_size * buffers_num;
}
} // namespace

std::shared_ptr<Index>
AlgorithmVamana::create(const IndexBuilder& builder, IndexSource source) const {
    return std::make_shared<IndexVamana>(
        builder,
        dispatch_vamana_index_create(
            build_params,
            std::move(source),
            builder.storage.get(),
            to_distance_type(builder.distance_metric),
            builder.pool_builder.build(),
            builder.allocator_builder,
            builder.get_logger()
        )
    );
}

std::shared_ptr<DynamicIndex> AlgorithmVamana::create_dynamic(
    const IndexBuilder& builder, DynamicIndexSource source, const DynamicIndexParams& params
) const {
    auto create = uses_concurrent_index(params.sync_kind)
                      ? &dispatch_concurrent_vamana_index_create
                      : &dispatch_dynamic_vamana_index_create;
    return make_dynamic_index(
        builder,
        create(
            build_params,
            std::move(source),
            builder.storage.get(),
            to_distance_type(builder.distance_metric),
            builder.pool_builder.build(params.sync_kind),
            builder.allocator_builder,
            params.block_params,
            builder.get_logger()
        ),
        params.sync_kind
    );
}

std::shared_ptr<Index> AlgorithmVamana::copy(
    const IndexBuilder& builder, const std::shared_ptr<Index>& src_index
) const {
    const auto vamana_index = std::dynamic_pointer_cast<IndexVamana>(src_index);
    if (vamana_index == nullptr) {
        throw std::invalid_argument("Source index must be a valid Vamana index.");
    }

    return std::make_shared<IndexVamana>(
        builder,
        dispatch_vamana_index_copy(
            build_params,
            vamana_index->index,
            src_index->get_builder().storage.get(),
            builder.storage.get(),
            to_distance_type(builder.distance_metric),
            builder.pool_builder.build(),
            builder.allocator_builder,
            builder.get_logger()
        )
    );
}

std::shared_ptr<DynamicIndex> AlgorithmVamana::copy_dynamic(
    const IndexBuilder& builder,
    const std::shared_ptr<Index>& src_index,
    const DynamicIndexParams& params
) const {
    const auto vamana_index = std::dynamic_pointer_cast<DynamicIndexVamana>(src_index);
    if (vamana_index == nullptr) {
        throw std::invalid_argument("Source index must be a valid Dynamic Vamana index.");
    }

    const auto* src_storage = src_index->get_builder().storage.get();
    const bool src_concurrent =
        std::dynamic_pointer_cast<ConcurrentIndexVamana>(vamana_index) != nullptr;
    const bool dst_concurrent = uses_concurrent_index(params.sync_kind);

    // The concurrent index may be updated under the shared lock, so reading its whole
    // state needs the exclusive one.
    std::shared_lock<std::shared_mutex> src_read_lock;
    DynamicIndex::WriteLock src_write_lock;
    if (src_concurrent) {
        src_write_lock = vamana_index->write_lock();
    } else {
        src_read_lock = vamana_index->read_lock();
    }

    auto copied = (src_concurrent || dst_concurrent)
                      ? dispatch_concurrent_vamana_index_copy(
                            build_params,
                            vamana_index->index,
                            src_concurrent,
                            src_storage,
                            builder.storage.get(),
                            dst_concurrent,
                            to_distance_type(builder.distance_metric),
                            builder.pool_builder.build(params.sync_kind),
                            builder.allocator_builder,
                            params.block_params,
                            builder.get_logger()
                        )
                      : dispatch_dynamic_vamana_index_copy(
                            build_params,
                            vamana_index->index,
                            src_storage,
                            builder.storage.get(),
                            to_distance_type(builder.distance_metric),
                            builder.pool_builder.build(params.sync_kind),
                            builder.allocator_builder,
                            params.block_params,
                            builder.get_logger()
                        );
    return make_dynamic_index(builder, std::move(copied), params.sync_kind);
}

svs::index::vamana::MemoryBreakdown AlgorithmVamana::estimate_memory(
    const IndexBuilder& builder, size_t num_vectors, const DynamicIndexParams* dynamic
) const {
    if (dynamic == nullptr) {
        return dispatch_vamana_memory_estimate(
            build_params,
            num_vectors,
            builder.dimension,
            builder.storage.get(),
            to_distance_type(builder.distance_metric)
        );
    }
    auto estimate = uses_concurrent_index(dynamic->sync_kind)
                        ? &dispatch_concurrent_vamana_memory_estimate
                        : &dispatch_dynamic_vamana_memory_estimate;
    return estimate(
        build_params,
        num_vectors,
        builder.dimension,
        builder.storage.get(),
        to_distance_type(builder.distance_metric),
        dynamic->block_params
    );
}

size_t AlgorithmVamana::estimate_search_memory(
    const IndexBuilder& builder,
    size_t num_queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const DynamicIndexParams* dynamic
) const {
    // Cmp template parameter can be ignored - it is not used in the memory estimation.
    if (dynamic == nullptr) {
        return estimate_search_memory_vamana<svs::index::vamana::SearchBuffer<uint32_t>>(
            *this, builder, num_queries, num_neighbors, search_params, id_filter
        );
    }
    return estimate_search_memory_vamana<svs::index::vamana::MutableBuffer<uint32_t>>(
        *this, builder, num_queries, num_neighbors, search_params, id_filter
    );
}

} // namespace svs::c_runtime
