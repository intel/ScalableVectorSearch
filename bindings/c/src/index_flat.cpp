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
#include "index_flat.hpp"

#include "algorithm.hpp"
#include "algorithm_flat.hpp"
#include "error.hpp"
#include "filtered_search.hpp"
#include "index.hpp"
#include "index_builder.hpp"
#include "search_results.hpp"
#include "types_support.hpp"

#include <svs/core/data/simple.h>
#include <svs/core/query_result.h>
#include <svs/index/vamana/index.h>
#include <svs/lib/misc.h>
#include <svs/lib/neighbor.h>
#include <svs/lib/type_traits.h>
#include <svs/orchestrators/exhaustive.h>

#include <cassert>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace svs::c_runtime {

// compact_found() drops the slots a search leaves unused by their ID. The Flat index
// fills them with this marker; `invalid_id` is defined from the std::less one.
static_assert(
    svs::type_traits::sentinel_v<svs::Neighbor<size_t>, std::greater<>>.id() == invalid_id,
    "Empty-slot marker differs from the core's"
);

IndexFlat::IndexFlat(const IndexBuilder& builder, svs::Flat&& index)
    : Index(std::make_unique<IndexBuilder>(builder))
    , index(std::move(index)) {
    auto algorithm_parameters = std::static_pointer_cast<AlgorithmFlat::SearchParams>(
        this->builder->algorithm->get_default_search_params()
    );
    assert(
        algorithm_parameters && "Default search parameters must be set for the algorithm."
    );
    this->index.set_search_parameters(algorithm_parameters->params);
}

svs_error_code_t IndexFlat::search(
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const lib::DefaultPredicate& cancel
) {
    if (id_filter != nullptr) {
        throw not_implemented("ID filter is not supported by the Flat algorithm");
    }
    auto flat_search_params =
        std::static_pointer_cast<AlgorithmFlat::SearchParams>(search_params);
    const auto params =
        flat_search_params ? flat_search_params->params : index.get_search_parameters();

    auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
    // Empty rows, for a search that does not start or is cancelled.
    auto found_neighbors_per_query = std::vector<size_t>(queries.size(), 0);

    // Checked after the arguments are validated, so an invalid call reports its own error.
    if (!cancel()) {
        index.search(results.view(), queries, params, cancel);
        // The core leaves `results` unspecified once `cancel` fired. The caller's
        // predicate latches, so this also sees a cancel that fired during the search.
        if (!cancel()) {
            compact_found(results, found_neighbors_per_query);
        }
    }
    out_results.assign(results, found_neighbors_per_query);
    return SVS_OK;
}

svs_error_code_t IndexFlat::search_range(
    SearchResults& /*out_results*/,
    svs::data::ConstSimpleDataView<float> /*queries*/,
    float /*radius*/,
    size_t /*max_results*/,
    const std::shared_ptr<Algorithm::SearchParams>& /*search_params*/,
    const IDFilterInterface* /*id_filter*/,
    const lib::DefaultPredicate& /*cancel*/
) {
    throw not_implemented("Range search is not supported by the Flat algorithm");
}

void IndexFlat::reconstruct_at(
    svs::data::SimpleDataView<float> /*dst*/, std::span<const size_t> /*ids*/
) {
    throw not_implemented("Reconstruction is not supported by the Flat algorithm");
}

svs::index::vamana::MemoryBreakdown IndexFlat::get_memory_breakdown() const {
    throw not_implemented("Memory accounting is not supported by the Flat algorithm");
}

void IndexFlat::set_num_threads(size_t num_threads) {
    builder->pool_builder.resize(num_threads);
    index.set_threadpool(builder->pool_builder.build());
}

std::shared_ptr<Algorithm::SearchParams> IndexFlat::get_search_params() const {
    return std::make_shared<AlgorithmFlat::SearchParams>(index.get_search_parameters());
}

std::vector<size_t> IndexFlat::get_all_ids() const {
    auto ids = std::vector<size_t>(index.size());
    std::iota(ids.begin(), ids.end(), size_t{0});
    return ids;
}

} // namespace svs::c_runtime
