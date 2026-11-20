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

#include "index_vamana.hpp"

#include "algorithm.hpp"
#include "filtered_search.hpp"
#include "index.hpp"
#include "index_builder.hpp"

#include <svs/concepts/data.h>
#include <svs/concurrent/dynamic_index.h>
#include <svs/core/query_result.h>
#include <svs/lib/misc.h>
#include <svs/orchestrators/dynamic_vamana.h>
#include <svs/orchestrators/vamana.h>

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace svs::c_runtime {

/////////////////////////////////
// IndexVamana Implementation
IndexVamana::IndexVamana(const IndexBuilder& builder, svs::Vamana&& index)
    : Index(std::make_unique<IndexBuilder>(builder))
    , index(std::move(index)) {
    // Apply default search parameters to the index
    auto algorithm_parameters = std::static_pointer_cast<AlgorithmVamana::SearchParams>(
        this->builder->algorithm->get_default_search_params()
    );
    assert(
        algorithm_parameters && "Default search parameters must be set for the algorithm."
    );
    auto params = this->index.get_search_parameters();
    algorithm_parameters->apply_to(params);
    this->index.set_search_parameters(params);
}

// The core search marks empty slots with the largest size_t.
static_assert(
    invalid_id == svs::index::vamana::concurrent::no_external_id,
    "Empty-slot marker differs from the core's"
);

namespace {
// Move the entries that hold a real ID to the front of each row (IDs and distances
// together, as the CSR exporter consumes each row's counted prefix) and set the per-row
// found counts. Slots left empty (fewer than k live points, a concurrent consolidation or
// a cancelled search) hold `invalid_id`.
void compact_found(
    svs::QueryResult<size_t>& results, std::vector<size_t>& found_per_query
) {
    for (size_t i = 0; i < results.n_queries(); ++i) {
        size_t found = 0;
        for (size_t j = 0; j < results.n_neighbors(); ++j) {
            const auto id = results.index(i, j);
            if (id == invalid_id) {
                continue;
            }
            if (found != j) {
                results.index(i, found) = id;
                results.distance(i, found) = results.distance(i, j);
            }
            ++found;
        }
        found_per_query[i] = found;
    }
}
// Result of a search that was cancelled before it started: no neighbors for any query.
std::pair<svs::QueryResult<size_t>, std::vector<size_t>>
cancelled_before_start(size_t num_queries, size_t num_neighbors) {
    auto results = svs::QueryResult<size_t>(num_queries, num_neighbors);
    set_empty_result(results);
    return {std::move(results), std::vector<size_t>(num_queries, 0)};
}
} // namespace

std::pair<svs::QueryResult<size_t>, std::vector<size_t>> IndexVamana::search(
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel,
    std::atomic<bool>* hit_rate_stopped
) {
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);
    auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    // Checked after the arguments are validated, so an invalid call reports its own error.
    if (cancel()) {
        return cancelled_before_start(queries.size(), num_neighbors);
    }

    if (id_filter == nullptr) {
        index.search(results.view(), queries, params, cancel);
        auto found_neighbors_per_query = std::vector<size_t>(queries.size(), num_neighbors);
        compact_found(results, found_neighbors_per_query);
        return {std::move(results), std::move(found_neighbors_per_query)};
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, index.size() - 1);
    auto sample_generator = [&]() -> size_t { return dist(rng); };

    auto batch_hint =
        std::max(num_neighbors, params.buffer_config_.get_search_window_size());

    auto found_neighbors_per_query = filtered_topk_search(
        index,
        results,
        queries,
        batch_hint,
        id_filter,
        sample_generator,
        cancel,
        hit_rate_stopped
    );
    return {std::move(results), std::move(found_neighbors_per_query)};
}

void IndexVamana::search_range(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter
) {
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, index.size() - 1);
    auto sample_generator = [&]() -> size_t { return dist(rng); };

    filtered_range_search(
        index,
        out_results,
        queries,
        radius,
        max_results,
        to_distance_type(builder->distance_metric),
        params,
        id_filter,
        sample_generator
    );
}

void IndexVamana::set_num_threads(size_t num_threads) {
    builder->pool_builder.resize(num_threads);
    index.set_threadpool(builder->pool_builder.build());
}

/////////////////////////////////////
// DynamicIndexVamana Implementation
DynamicIndexVamana::DynamicIndexVamana(
    const IndexBuilder& builder, svs::DynamicVamana&& index, svs_sync_kind_t sync_kind
)
    : DynamicIndex(std::make_unique<IndexBuilder>(builder), sync_kind)
    , index(std::move(index)) {
    track_id_range(lib::as_span(this->index.all_ids()));

    // Apply default search parameters to the index
    auto algorithm_parameters = std::static_pointer_cast<AlgorithmVamana::SearchParams>(
        this->builder->algorithm->get_default_search_params()
    );
    assert(
        algorithm_parameters && "Default search parameters must be set for the algorithm."
    );
    auto params = this->index.get_search_parameters();
    algorithm_parameters->apply_to(params);
    this->index.set_search_parameters(params);
}

std::function<size_t()> DynamicIndexVamana::make_sample_generator() const {
    std::mt19937 rng(42);
    const size_t lo = min_id.load(std::memory_order_relaxed);
    const size_t hi = std::max(lo, max_id.load(std::memory_order_relaxed));
    std::uniform_int_distribution<size_t> dist(lo, hi);
    // DynamicVamana index IDs provided by user and may have any values and gaps, so we
    // need to sample until we find a valid ID.
    // The most reliable way would be get all IDs and sample from them, but that may be
    // expensive for large indexes. So we sample from the range of IDs and check if they
    // exist in the index. If not, we sample again. We limit the number of attempts to
    // avoid infinite loops in case of sparse IDs. The maximum number of
    // attempts is set to the ratio of the ID range to the index size, or at least 4
    // attempts. This ensures that we have a reasonable chance of finding a valid ID
    // without excessive sampling.
    // Note: (index.size() + 1) - to avoid division by zero in case the index is empty.
    const size_t max_attempts = std::max((hi - lo) / (index.size() + 1), size_t{4});

    return [this, rng, dist, max_attempts]() mutable -> size_t {
        for (size_t attempt = 0; attempt < max_attempts; ++attempt) {
            size_t id = dist(rng);
            if (index.has_id(id)) {
                return id;
            }
        }
        return invalid_id; // Return an invalid ID if no valid ID is found
    };
}

std::pair<svs::QueryResult<size_t>, std::vector<size_t>> DynamicIndexVamana::search(
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel,
    std::atomic<bool>* hit_rate_stopped
) {
    auto lock = read_lock();
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);
    auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    // Checked after the arguments are validated, so an invalid call reports its own error.
    if (cancel()) {
        return cancelled_before_start(queries.size(), num_neighbors);
    }

    if (id_filter == nullptr) {
        index.search(results.view(), queries, params, cancel);
        auto found_neighbors_per_query = std::vector<size_t>(queries.size(), num_neighbors);
        compact_found(results, found_neighbors_per_query);
        return {std::move(results), std::move(found_neighbors_per_query)};
    }

    auto batch_hint =
        std::max(num_neighbors, params.buffer_config_.get_search_window_size());

    auto found_neighbors_per_query = filtered_topk_search(
        index,
        results,
        queries,
        batch_hint,
        id_filter,
        make_sample_generator(),
        cancel,
        hit_rate_stopped
    );
    return {std::move(results), std::move(found_neighbors_per_query)};
}

void DynamicIndexVamana::search_range(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter
) {
    auto lock = read_lock();
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    filtered_range_search(
        index,
        out_results,
        queries,
        radius,
        max_results,
        to_distance_type(builder->distance_metric),
        params,
        id_filter,
        make_sample_generator()
    );
}

size_t DynamicIndexVamana::add_points(
    svs::data::ConstSimpleDataView<float> new_points, std::span<const size_t> ids
) {
    auto lock = write_lock();
    track_id_range(ids);
    auto old_size = index.size();
    index.add_points(new_points, ids);
    // TODO: This is a bit of a hack - we should ideally return the number of points
    // actually added, but for now we can just return index size change.
    return index.size() - old_size;
}

size_t DynamicIndexVamana::delete_points(std::span<const size_t> ids) {
    auto lock = write_lock();
    return delete_points_unlocked(ids);
}

void DynamicIndexVamana::track_id_range(std::span<const size_t> ids) {
    auto [min_it, max_it] = std::minmax_element(ids.begin(), ids.end());
    if (min_it != ids.end()) {
        size_t current = min_id.load();
        while (*min_it < current && !min_id.compare_exchange_weak(current, *min_it)) {}
    }
    if (max_it != ids.end()) {
        size_t current = max_id.load();
        while (*max_it > current && !max_id.compare_exchange_weak(current, *max_it)) {}
    }
}

size_t DynamicIndexVamana::delete_points_unlocked(std::span<const size_t> ids) {
    std::vector<size_t> ids_to_delete;
    ids_to_delete.reserve(ids.size());

    for (auto id : ids) {
        if (index.has_id(id)) {
            ids_to_delete.push_back(id);
        }
    }

    if (!ids_to_delete.empty()) {
        index.delete_points(svs::lib::as_const_span(ids_to_delete));
    }
    return ids_to_delete.size();
}

void DynamicIndexVamana::save(const std::filesystem::path& directory) {
    // Saving consolidates and compacts the index, so it requires exclusive access.
    auto lock = write_lock();
    index.save(directory / "config", directory / "graph", directory / "data");
}

void DynamicIndexVamana::consolidate() {
    auto lock = write_lock();
    index.consolidate();
}

size_t DynamicIndexVamana::delete_points(
    std::span<const size_t> /*ids*/, DeleteResponse& /*response*/
) {
    throw not_implemented(
        "Reporting internal IDs is only supported by FINE GRAIN dynamic indices."
    );
}

size_t DynamicIndexVamana::consolidate_edges_of(const DeleteResponse& /*response*/) {
    throw not_implemented(
        "Consolidating internal IDs is only supported by FINE GRAIN dynamic indices."
    );
}

void DynamicIndexVamana::compact(size_t batchsize) {
    auto lock = write_lock();
    // Ensure the index is consolidated before compacting.
    if (!index.is_consolidated()) {
        index.consolidate();
    }
    compact_unlocked(batchsize);
}

void DynamicIndexVamana::compact_unlocked(size_t batchsize) {
    if (batchsize == 0) {
        index.compact(); // Use default batch size
    } else {
        index.compact(batchsize);
    }
}

void DynamicIndexVamana::set_num_threads(size_t num_threads) {
    auto lock = write_lock();
    this->builder->pool_builder.resize(num_threads);
    index.set_threadpool(this->builder->pool_builder.build(sync_kind));
}

/////////////////////////////////////////
// ConcurrentIndexVamana Implementation
ConcurrentIndexVamana::ConcurrentIndexVamana(
    const IndexBuilder& builder, svs::DynamicVamana&& index, svs_sync_kind_t sync_kind
)
    : DynamicIndexVamana(builder, std::move(index), sync_kind) {}

std::pair<svs::QueryResult<size_t>, std::vector<size_t>> ConcurrentIndexVamana::search(
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel,
    std::atomic<bool>* hit_rate_stopped
) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (queries.size() > 1) {
        throw not_implemented(
            "FINE GRAIN dynamic index only supports searching one query at a time."
        );
    }
    return DynamicIndexVamana::search(
        queries, num_neighbors, search_params, id_filter, cancel, hit_rate_stopped
    );
}

void ConcurrentIndexVamana::search_range(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter
) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (queries.size() > 1) {
        throw not_implemented(
            "FINE GRAIN dynamic index only supports searching one query at a time."
        );
    }
    DynamicIndexVamana::search_range(
        out_results, queries, radius, max_results, search_params, id_filter
    );
}

size_t ConcurrentIndexVamana::add_points(
    svs::data::ConstSimpleDataView<float> new_points, std::span<const size_t> ids
) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (new_points.size() > 1) {
        throw not_implemented(
            "FINE GRAIN dynamic index only supports adding one point at a time."
        );
    }
    auto lock = read_lock();
    track_id_range(ids);
    // The size may change concurrently, so it cannot measure this call; a failed add
    // throws instead.
    index.add_points(new_points, ids);
    return ids.size();
}

size_t ConcurrentIndexVamana::delete_points(std::span<const size_t> ids) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (ids.size() > 1) {
        throw not_implemented(
            "FINE GRAIN dynamic index only supports deleting one point at a time."
        );
    }
    auto lock = read_lock();
    return delete_points_unlocked(ids);
}

size_t ConcurrentIndexVamana::delete_points(
    std::span<const size_t> ids, DeleteResponse& response
) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (ids.size() > 1) {
        throw not_implemented(
            "FINE GRAIN dynamic index only supports deleting one point at a time."
        );
    }
    auto lock = read_lock();
    return index.delete_points(ids, response);
}

size_t ConcurrentIndexVamana::consolidate_edges_of(const DeleteResponse& response) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (response.internal_ids.size() > 1) {
        throw not_implemented("FINE GRAIN dynamic index only supports consolidate_edges_of "
                              "for point at a time.");
    }
    auto lock = read_lock();
    // The index skips the consolidation if it was compacted since the delete.
    return index.consolidate_edges_of(response);
}

} // namespace svs::c_runtime
