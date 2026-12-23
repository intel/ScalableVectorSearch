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
#include "algorithm_vamana.hpp"
#include "filtered_search.hpp"
#include "index.hpp"
#include "index_builder.hpp"

#include <svs/concepts/data.h>
#include <svs/concurrent/dynamic_index.h>
#include <svs/core/query_result.h>
#include <svs/lib/misc.h>
#include <svs/orchestrators/dynamic_vamana.h>
#include <svs/orchestrators/vamana.h>

#include <cassert>
#include <filesystem>
#include <memory>
#include <numeric>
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

svs_error_code_t IndexVamana::search(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel
) {
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    return filtered_topk_search(
        index, out_results, queries, num_neighbors, params, id_filter, cancel
    );
}

svs_error_code_t IndexVamana::search_range(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel
) {
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    return filtered_range_search(
        index, out_results, queries, radius, max_results, params, id_filter, cancel
    );
}

std::vector<size_t> IndexVamana::get_all_ids() const {
    auto ids = std::vector<size_t>(index.size());
    std::iota(ids.begin(), ids.end(), size_t{0});
    return ids;
}

void IndexVamana::set_num_threads(size_t num_threads) {
    builder->pool_builder.resize(num_threads);
    index.set_threadpool(builder->pool_builder.build());
}

std::shared_ptr<Algorithm::SearchParams> IndexVamana::get_search_params() const {
    return std::make_shared<AlgorithmVamana::SearchParams>(index.get_search_parameters());
}

/////////////////////////////////////
// DynamicIndexVamana Implementation
DynamicIndexVamana::DynamicIndexVamana(
    const IndexBuilder& builder, svs::DynamicVamana&& index, svs_sync_kind_t sync_kind
)
    : DynamicIndex(std::make_unique<IndexBuilder>(builder), sync_kind)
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

svs_error_code_t DynamicIndexVamana::search(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel
) {
    auto lock = read_lock();
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    return filtered_topk_search(
        index, out_results, queries, num_neighbors, params, id_filter, cancel
    );
}

svs_error_code_t DynamicIndexVamana::search_range(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel
) {
    auto lock = read_lock();
    auto vamana_search_params =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(search_params);

    auto params = index.get_search_parameters();
    if (vamana_search_params) {
        vamana_search_params->apply_to(params);
    }

    return filtered_range_search(
        index, out_results, queries, radius, max_results, params, id_filter, cancel
    );
}

std::vector<size_t> DynamicIndexVamana::get_all_ids() const {
    auto lock = read_lock();
    return index.all_ids();
}

size_t DynamicIndexVamana::add_points(
    svs::data::ConstSimpleDataView<float> new_points, std::span<const size_t> ids
) {
    auto lock = write_lock();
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

std::shared_ptr<Algorithm::SearchParams> DynamicIndexVamana::get_search_params() const {
    auto lock = read_lock();
    return std::make_shared<AlgorithmVamana::SearchParams>(index.get_search_parameters());
}

/////////////////////////////////////////
// ConcurrentIndexVamana Implementation
ConcurrentIndexVamana::ConcurrentIndexVamana(
    const IndexBuilder& builder, svs::DynamicVamana&& index, svs_sync_kind_t sync_kind
)
    : DynamicIndexVamana(builder, std::move(index), sync_kind) {}

svs_error_code_t ConcurrentIndexVamana::search(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel
) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (queries.size() > 1) {
        throw not_implemented(
            "FINE GRAIN dynamic index only supports searching one query at a time."
        );
    }
    return DynamicIndexVamana::search(
        out_results, queries, num_neighbors, search_params, id_filter, cancel
    );
}

svs_error_code_t ConcurrentIndexVamana::search_range(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel
) {
    assert(sync_kind == SVS_SYNC_KIND_FINE_GRAIN);
    if (queries.size() > 1) {
        throw not_implemented(
            "FINE GRAIN dynamic index only supports searching one query at a time."
        );
    }
    return DynamicIndexVamana::search_range(
        out_results, queries, radius, max_results, search_params, id_filter, cancel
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
