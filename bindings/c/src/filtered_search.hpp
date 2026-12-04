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
#include <svs/lib/neighbor.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace svs::c_runtime {

/// @brief Estimate the batch size for filtered search based on the number of total
/// candidates, hits, goal, hint, and limit.
/// @param total The total number of candidates.
/// @param hits The number of filter hits.
/// @param goal The target number of hits to achieve.
/// @param hint A hint for the batch size - usually based on prior knowledge.
/// @param limit The maximum allowed batch size. E.g. index size.
/// @return The estimated batch size.
inline size_t
estimate_batch_size(size_t total, size_t hits, size_t goal, size_t hint, size_t limit) {
    assert(total >= hits);
    assert(goal > 0);
    if (total == 0 || hits == 0 || hits >= goal) {
        return std::min(hint, limit);
    }
    const auto hit_rate_inv = static_cast<float>(total) / static_cast<float>(hits);
    size_t estimated = static_cast<size_t>(static_cast<float>(goal - hits) * hit_rate_inv);
    estimated = std::max(estimated, size_t{1});
    return std::min(estimated, limit);
}

/// @brief Check if the actual hit rate is sufficient based on the minimum required filter
/// rate.
/// @param total The total number of candidates.
/// @param hits The number of filter hits.
/// @param filter_rate The minimum required filter rate.
/// @return True if the hit rate is sufficient, false otherwise.
inline bool hit_rate_sufficient(size_t total, size_t hits, float filter_rate) {
    // by default, assume that the hit rate is sufficient
    if (filter_rate <= 0.0f || total == 0) {
        return true;
    }
    const auto hit_rate = static_cast<float>(hits) / static_cast<float>(total);
    return hit_rate >= filter_rate;
}

/// @brief The number of filter checks to observe before judging the filter hit rate.
/// @param filter_rate The minimum required filter rate, greater than zero.
/// @param goal The target number of hits to achieve - usually is K (from TopK).
/// @param min_sample_size The minimum sample size to consider.
/// @return The sample size.
inline size_t hit_rate_sample_size(float filter_rate, size_t goal, size_t min_sample_size) {
    assert(filter_rate > 0.0f);
    return std::max({goal, min_sample_size, static_cast<size_t>(1.f / filter_rate)});
}

/// @brief Estimate the initial batch size for filtered search based on the actual filter
/// rate by generating sample IDs and filtering them through the ID filter.
/// @param id_filter The ID filter interface.
/// @param sample_generator A function that generates sample IDs.
/// @param min_sample_size The minimum sample size to consider.
/// @param goal The target number of hits to achieve - usually is K (from TopK).
/// @param hint A hint for the batch size - usually based on prior knowledge.
/// @param limit The maximum allowed batch size. E.g. index size.
/// @return The estimated initial batch size, or 0 if the hit rate is insufficient.
inline size_t estimate_initial_batch_size(
    const IDFilterInterface* id_filter,
    std::function<size_t()> sample_generator,
    size_t min_sample_size,
    size_t goal,
    size_t hint,
    size_t limit
) {
    assert(id_filter != nullptr);
    const auto filter_rate = id_filter->filter_rate();
    if (filter_rate <= 0.0f) {
        // If filter rate is 0.0 or negative, return the `hint` as the initial batch size -
        // clamped to `limit` to avoid oversizing.
        return std::min(hint, limit);
    }

    auto sample_size = hit_rate_sample_size(filter_rate, goal, min_sample_size);
    assert(sample_size > 0);
    size_t hits = 0;
    for (size_t i = 0; i < sample_size; ++i) {
        size_t id = sample_generator();
        // Stop if the sample generator returns an invalid ID
        if (id == invalid_id) {
            sample_size = i; // Adjust sample size to the number of valid samples
            break;
        }
        if (id_filter->is_member(id)) {
            hits++;
        }
    }
    // if hit rate is less than filter_rate, return 0 - which means we should not even start
    // the search
    if (!hit_rate_sufficient(sample_size, hits, filter_rate)) {
        return 0;
    }
    return estimate_batch_size(sample_size, hits, goal, hint, limit);
}

/// @brief Pad the result with empty neighbors starting from a specific index.
/// @param result The query result to pad.
/// @param query_index The index of the query within the result.
/// @param neighbor_start The starting index of neighbors to pad.
inline void
pad_result(svs::QueryResult<size_t>& result, size_t query_index, size_t neighbor_start) {
    assert(query_index < result.n_queries());
    assert(neighbor_start <= result.n_neighbors());

    static constexpr svs::Neighbor<size_t> empty_neighbor{
        invalid_id, std::numeric_limits<float>::infinity()};

    for (size_t i = neighbor_start; i < result.n_neighbors(); ++i) {
        result.set(empty_neighbor, query_index, i);
    }
}

/// @brief Set the query result to an empty state, with all distances set to infinity and
/// all indices set to -1.
/// @param result The query result to set as empty.
inline void set_empty_result(svs::QueryResult<size_t>& result) {
    std::fill(
        result.distances().begin(),
        result.distances().end(),
        std::numeric_limits<float>::infinity()
    );
    std::fill(result.indices().begin(), result.indices().end(), invalid_id);
}

// Perform a filtered nearest-neighbor search. Results are written into `results`.
// returns a vector containing the number of neighbors found for each query.
//
// The filter is applied by the index itself during graph traversal. If it reports a
// selectivity estimate (`filter_rate() > 0`), the hit rate is checked on a sample of IDs
// before the search and on the IDs the search asks the filter about during it.
//
// The search stops once `cancel` returns true or the hit rate falls below the estimate.
// Each row then holds the neighbors found so far (the returned count), followed by
// padding; queries that never started have 0. If `hit_rate_stopped` is not null it is set
// to true when the hit rate ended the search (including the pre-search sampling exit,
// which leaves every row empty). It is only ever set, never cleared.
template <typename IndexType, typename ParamsType>
std::vector<size_t> filtered_topk_search(
    IndexType& index,
    svs::QueryResult<size_t>& results,
    svs::data::ConstSimpleDataView<float> queries,
    const ParamsType& params,
    const IDFilterInterface* id_filter,
    const std::function<size_t()>& sample_generator,
    const svs::lib::DefaultPredicate& cancel,
    std::atomic<bool>* hit_rate_stopped = nullptr
) {
    // Minimum number of samples to estimate the filter hit rate. This is a trade-off
    // between accuracy and performance. A larger sample size gives a more accurate
    // estimate of the filter hit rate, but takes longer to compute.
    const size_t MIN_SAMPLE_SIZE = 200;

    assert(id_filter != nullptr);
    assert(results.n_queries() == queries.size());

    const auto num_neighbors = results.n_neighbors();
    std::vector<size_t> found_neighbors_per_query(queries.size(), 0);

    const auto filter_rate = id_filter->filter_rate();
    if (filter_rate <= 0.0f) {
        // Without an estimate there is no hit rate to enforce.
        index.filtered_search(
            results.view(), queries, params, cancel, std::cref(*id_filter)
        );
    } else {
        const auto initial_batch_hint =
            std::max(num_neighbors, params.buffer_config_.get_search_window_size());
        auto initial_batch_size = estimate_initial_batch_size(
            id_filter,
            sample_generator,
            MIN_SAMPLE_SIZE,
            num_neighbors,
            initial_batch_hint,
            index.size()
        );
        if (initial_batch_size == 0) {
            // A zero batch size means that the hit rate of the sampled IDs is below the
            // estimate and we should not even start the search
            if (hit_rate_stopped != nullptr) {
                hit_rate_stopped->store(true, std::memory_order_relaxed);
            }
            set_empty_result(results);
            return found_neighbors_per_query;
        }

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
                hit_rate_sample_size(filter_rate, num_neighbors, MIN_SAMPLE_SIZE)};
        // Either the caller or the hit rate stops the search; the caller is told which.
        const auto hit_rate_low = hit_rate.cancel();
        const auto stop = [&]() {
            if (cancel()) {
                return true;
            }
            if (hit_rate_low()) {
                if (hit_rate_stopped != nullptr) {
                    hit_rate_stopped->store(true, std::memory_order_relaxed);
                }
                return true;
            }
            return false;
        };
        // A search that is cut short keeps the neighbors found so far.
        index.filtered_search(results.view(), queries, params, stop, hit_rate.filter());
    }

    for (size_t i = 0; i < results.n_queries(); ++i) {
        // Callers consume each row's counted prefix, and a concurrent index can
        // blank an entry in the middle of a row after the search, so move the
        // neighbors found to the front.
        size_t found = 0;
        for (size_t j = 0; j < num_neighbors; ++j) {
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
        // The index pads with its own sentinel distance; keep the padding of all
        // filtered searches identical.
        pad_result(results, i, found);
        found_neighbors_per_query[i] = found;
    }
    return found_neighbors_per_query;
}

/// @brief Check the hit rate of the ID filter on a sample of IDs.
/// @param id_filter The ID filter interface, with `filter_rate() > 0`.
/// @param sample_generator A function that generates sample IDs.
/// @param sample_size The number of IDs to sample.
/// @return False if the hit rate of the sample is below the filter rate estimate.
inline bool sample_hit_rate_sufficient(
    const IDFilterInterface* id_filter,
    const std::function<size_t()>& sample_generator,
    size_t sample_size
) {
    assert(id_filter != nullptr);
    size_t samples = 0;
    size_t hits = 0;
    for (; samples < sample_size; ++samples) {
        const size_t id = sample_generator();
        // Stop if the sample generator returns an invalid ID
        if (id == invalid_id) {
            break;
        }
        if (id_filter->is_member(id)) {
            hits++;
        }
    }
    return hit_rate_sufficient(samples, hits, id_filter->filter_rate());
}

// Collect, for each query, the neighbors strictly within `radius` that pass the optional
// filter, closest first and at most `max_results` of them (0 = unlimited). Results are
// written into `results`.
//
// The filter is applied by the index itself during graph traversal. If it reports a
// selectivity estimate (`filter_rate() > 0`), the hit rate is checked as in
// `filtered_topk_search`: on a sample of IDs before the search and on the IDs the search
// asks the filter about during it. A hit rate below the estimate stops the search: the
// rows keep the neighbors found so far and the function returns
// SVS_ERROR_FILTER_TOO_STRICT instead of SVS_OK.
template <typename IndexType, typename ParamsType>
svs_error_code_t filtered_range_search(
    IndexType& index,
    SearchResults& results,
    svs::data::ConstSimpleDataView<float> queries,
    float radius,
    size_t max_results,
    ParamsType params,
    const IDFilterInterface* id_filter,
    const std::function<size_t()>& sample_generator
) {
    // Minimum number of samples to estimate the filter hit rate, as in
    // `filtered_topk_search`.
    const size_t MIN_SAMPLE_SIZE = 200;
    // Maximum number of IDs to sample before the search: a tenth of a small index of
    // 10,000 vectors, and enough to tell a hit rate to a few percent.
    const size_t MAX_SAMPLE_SIZE = 1000;

    // The search window sets the search effort and `max_results` the number of results:
    // the buffer capacity of `params` is not used. The buffer cannot hold fewer
    // candidates than the search window, so shorter rows are cut after the search.
    const auto window = params.buffer_config_.get_search_window_size();
    params.buffer_config_ = svs::index::vamana::SearchBufferConfig{
        window,
        max_results == 0 ? svs::index::vamana::no_result_limit
                         : std::max(max_results, window)};

    // Empty rows, for a search that does not start.
    auto neighbors = svs::RangeQueryResult<size_t>(queries.size());
    auto status = SVS_OK;

    const float filter_rate = id_filter == nullptr ? 0.0f : id_filter->filter_rate();
    if (id_filter == nullptr) {
        index.range_search(neighbors, queries, radius, params);
    } else if (filter_rate <= 0.0f) {
        // Without an estimate there is no hit rate to enforce.
        index.range_search(
            neighbors,
            queries,
            radius,
            params,
            svs::lib::ReturnsFalseType{},
            std::cref(*id_filter)
        );
    } else {
        // Before the search, the hit rate is checked on a sample of
        // `max(MIN_SAMPLE_SIZE, 1 / filter_rate)` IDs: enough to expect a hit. An estimate
        // below `1 / MAX_SAMPLE_SIZE` would need a larger sample than is worth taking on
        // every call, so it is left to the check made during the search.
        const auto sample_size = hit_rate_sample_size(filter_rate, 0, MIN_SAMPLE_SIZE);
        if (sample_size <= MAX_SAMPLE_SIZE &&
            !sample_hit_rate_sufficient(id_filter, sample_generator, sample_size)) {
            // The sampled IDs pass the filter less often than estimated: do not even
            // start the search.
            status = SVS_ERROR_FILTER_TOO_STRICT;
        } else {
            // During the search, the hit rate is judged on enough filter checks to fill a
            // row as well: `max(max_results, MIN_SAMPLE_SIZE, 1 / filter_rate)`, where
            // `max_results` is 0 without a result limit. These are checks the search
            // makes anyway, so their number has no upper limit.
            const auto min_checks =
                hit_rate_sample_size(filter_rate, max_results, MIN_SAMPLE_SIZE);
            // Queries running side by side start with the same IDs around the entry
            // points: judge only after each of them had the chance to bring a sample of
            // its own.
            const auto num_concurrent_queries =
                std::max<size_t>(std::min(queries.size(), index.get_num_threads()), 1);
            // The rate is that of all queries of this call together.
            const auto hit_rate = svs::HitRateFilter{
                *id_filter, filter_rate, num_concurrent_queries * min_checks};
            // Nothing but the hit rate cancels the search.
            const bool completed = index.range_search(
                neighbors, queries, radius, params, hit_rate.cancel(), hit_rate.filter()
            );
            if (!completed) {
                status = SVS_ERROR_FILTER_TOO_STRICT;
            }
        }
    }

    results.assign(
        neighbors, max_results == 0 ? svs::index::vamana::no_result_limit : max_results
    );
    return status;
}

} // namespace svs::c_runtime
