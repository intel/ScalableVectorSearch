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

#include "svs/c/svs_c.h"

#include "search_results.hpp"
#include "types_support.hpp"

#include <svs/concepts/data.h>
#include <svs/core/filter.h>
#include <svs/core/query_result.h>
#include <svs/index/vamana/range_search.h>
#include <svs/index/vamana/search_buffer.h>
#include <svs/lib/misc.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

namespace svs::c_runtime {

/// @brief The number of filter checks to observe before judging the filter hit rate.
/// @param filter_rate The minimum required filter rate, greater than zero.
/// @param goal The target number of hits to achieve - usually is K (from TopK).
/// @param min_sample_size The minimum sample size to consider.
/// @return The sample size.
inline size_t hit_rate_sample_size(float filter_rate, size_t goal, size_t min_sample_size) {
    assert(filter_rate > 0.0f);
    return std::max({goal, min_sample_size, static_cast<size_t>(1.f / filter_rate)});
}

// Move the entries that hold a real ID to the front of each row (IDs and distances
// together, as `SearchResults::assign()` copies each row's counted prefix) and set the
// per-row found counts. Slots left empty (fewer than k live points, a concurrent
// consolidation or a search cut short) hold `invalid_id`.
inline void
compact_found(svs::QueryResult<size_t>& results, std::vector<size_t>& found_per_query) {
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

// Find, for each query, the `num_neighbors` nearest neighbors that pass the optional
// filter. Results are written into `out_results`.
//
// The filter is applied by the index itself during graph traversal. If it reports a
// selectivity estimate (`filter_rate() > 0`), the hit rate is checked on the IDs the
// search asks the filter about.
//
// The search stops once `cancel` returns true or the hit rate falls below the estimate.
// Each row then holds the neighbors found so far; queries that never started have none.
// Returns SVS_ERROR_FILTER_TOO_STRICT if the hit rate ended the search, else SVS_OK.
template <typename IndexType, typename ParamsType>
svs_error_code_t filtered_topk_search(
    IndexType& index,
    SearchResults& out_results,
    svs::data::ConstSimpleDataView<float> queries,
    size_t num_neighbors,
    const ParamsType& params,
    const IDFilterInterface* id_filter,
    const svs::lib::DefaultPredicate& cancel
) {
    // Minimum number of filter checks to judge the filter hit rate on. This is a
    // trade-off: more checks judge the rate more accurately, but let a search with a
    // filter that is too strict run longer before it stops.
    const size_t MIN_SAMPLE_SIZE = 200;

    auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
    // Empty rows, for a search that does not start.
    auto found_neighbors_per_query = std::vector<size_t>(queries.size(), 0);

    // Checked after the arguments are validated, so an invalid call reports its own error.
    if (cancel()) {
        out_results.assign(results, found_neighbors_per_query);
        return SVS_OK;
    }

    auto status = SVS_OK;
    const float filter_rate = id_filter == nullptr ? 0.0f : id_filter->filter_rate();
    if (id_filter == nullptr) {
        index.search(results.view(), queries, params, cancel);
    } else if (filter_rate <= 0.0f) {
        // Without an estimate there is no hit rate to enforce.
        index.filtered_search(
            results.view(), queries, params, cancel, std::cref(*id_filter)
        );
    } else {
        // Queries running side by side start with the same IDs around the entry points:
        // judge only after each of them had the chance to bring a sample of its own.
        const auto num_concurrent_queries =
            std::max<size_t>(std::min(queries.size(), index.get_num_threads()), 1);
        // The rate is that of all queries of this call together: accurate enough to
        // detect an overestimated rate.
        const auto hit_rate = svs::HitRateFilter{
            *id_filter,
            filter_rate,
            num_concurrent_queries *
                hit_rate_sample_size(filter_rate, num_neighbors, MIN_SAMPLE_SIZE),
            cancel};
        // A search that is cut short keeps the neighbors found so far.
        index.filtered_search(
            results.view(), queries, params, hit_rate.cancel(), hit_rate.filter()
        );
        if (hit_rate.stopped_by_hit_rate()) {
            status = SVS_ERROR_FILTER_TOO_STRICT;
        }
    }

    // A concurrent index can blank an entry in the middle of a row after the search.
    compact_found(results, found_neighbors_per_query);
    out_results.assign(results, found_neighbors_per_query);
    return status;
}

// Collect, for each query, the neighbors strictly within `radius` that pass the optional
// filter, closest first and at most `max_results` of them (0 = unlimited). Results are
// written into `results`.
//
// The filter is applied by the index itself during graph traversal. If it reports a
// selectivity estimate (`filter_rate() > 0`), the hit rate is checked as in
// `filtered_topk_search`, on the IDs the search asks the filter about.
//
// The search stops once `cancel` returns true or the hit rate falls below the estimate.
// Each row then holds the neighbors found so far; queries that never started have none.
// Returns SVS_ERROR_FILTER_TOO_STRICT if the hit rate ended the search, else SVS_OK.
template <typename IndexType, typename ParamsType>
svs_error_code_t filtered_range_search(
    IndexType& index,
    SearchResults& results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    ParamsType params,
    const IDFilterInterface* id_filter,
    const svs::lib::DefaultPredicate& cancel
) {
    // Minimum number of filter checks to judge the filter hit rate on, as in
    // `filtered_topk_search`.
    const size_t MIN_SAMPLE_SIZE = 200;

    // The search window of `params` sets the search effort and `max_results` the number
    // of results.
    const size_t limit =
        max_results == 0 ? svs::index::vamana::no_result_limit : max_results;

    // Empty rows, for a search that does not start.
    auto neighbors = svs::RangeQueryResult<size_t>(queries.size());

    // Checked after the arguments are validated, so an invalid call reports its own error.
    if (cancel()) {
        results.assign(neighbors);
        return SVS_OK;
    }

    auto status = SVS_OK;
    const float filter_rate = id_filter == nullptr ? 0.0f : id_filter->filter_rate();
    if (id_filter == nullptr) {
        index.range_search(neighbors, queries, radius, limit, params, cancel);
    } else if (filter_rate <= 0.0f) {
        // Without an estimate there is no hit rate to enforce.
        index.range_search(
            neighbors, queries, radius, limit, params, cancel, std::cref(*id_filter)
        );
    } else {
        // The hit rate is judged on enough filter checks to fill a row as well:
        // `max(max_results, MIN_SAMPLE_SIZE, 1 / filter_rate)`, where `max_results` is 0
        // without a result limit. These are checks the search makes anyway, so their
        // number has no upper limit.
        const auto min_checks =
            hit_rate_sample_size(filter_rate, max_results, MIN_SAMPLE_SIZE);
        // Queries running side by side start with the same IDs around the entry points:
        // judge only after each of them had the chance to bring a sample of its own.
        const auto num_concurrent_queries =
            std::max<size_t>(std::min(queries.size(), index.get_num_threads()), 1);
        // The rate is that of all queries of this call together.
        const auto hit_rate = svs::HitRateFilter{
            *id_filter, filter_rate, num_concurrent_queries * min_checks, cancel};
        index.range_search(
            neighbors, queries, radius, limit, params, hit_rate.cancel(), hit_rate.filter()
        );
        if (hit_rate.stopped_by_hit_rate()) {
            status = SVS_ERROR_FILTER_TOO_STRICT;
        }
    }

    results.assign(neighbors);
    return status;
}

} // namespace svs::c_runtime
