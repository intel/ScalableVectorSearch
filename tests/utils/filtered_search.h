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

// svs
#include "svs/concepts/distance.h"
#include "svs/core/data.h"
#include "svs/core/distance.h"
#include "svs/core/query_result.h"
#include "svs/index/vamana/build_params.h"
#include "svs/index/vamana/index.h"
#include "svs/index/vamana/range_search.h"
#include "svs/index/vamana/search_buffer.h"
#include "svs/lib/exception.h"
#include "svs/lib/misc.h"
#include "svs/lib/neighbor.h"
#include "svs/lib/type_traits.h"

// tests
#include "tests/utils/test_dataset.h"

// catch2
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"

// stl
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace svs_test {

/// @brief Checks filtered search results against an exhaustive scan of the test dataset.
///
/// Row ``i`` of the dataset is labeled ``first_id + i``. Only the first ``num_queries``
/// test queries are used, to keep the scan cheap.
template <typename Distance> class FilteredSearchReference {
  public:
    /// The neighbor a filtered search writes to result slots it could not fill.
    static constexpr svs::Neighbor<size_t> padding = svs::type_traits::
        sentinel_v<svs::Neighbor<size_t>, svs::distance::compare_t<Distance>>;

    explicit FilteredSearchReference(size_t num_queries, size_t first_id = 0)
        : data_{test_dataset::data_f32()}
        , queries_{num_queries, data_.dimensions()}
        , ids_(data_.size()) {
        auto all_queries = test_dataset::queries();
        for (size_t i = 0; i < num_queries; ++i) {
            queries_.set_datum(i, all_queries.get_datum(i));
        }
        for (size_t i = 0; i < ids_.size(); ++i) {
            ids_[i] = first_id + i;
            rows_.emplace(ids_[i], i);
        }
    }

    const svs::data::SimpleData<float>& queries() const { return queries_; }

    /// The initial labels of the dataset rows, in row order.
    const std::vector<size_t>& ids() const { return ids_; }

    /// Parameters for a quick build over the test dataset with ``Distance``.
    static svs::index::vamana::VamanaBuildParameters build_parameters() {
        // Distances where larger is better need alpha below one.
        const bool smaller_is_better = svs::distance::comparator(Distance{})(0.0f, 1.0f);
        return {smaller_is_better ? 1.2f : 0.95f, 64, 10, 20, 10, true};
    }

    /// Parameters for a build over the test dataset with ``Distance`` for range searches:
    /// they return most of what they visit, so the quick build finds too little.
    static svs::index::vamana::VamanaBuildParameters range_build_parameters() {
        const bool smaller_is_better = svs::distance::comparator(Distance{})(0.0f, 1.0f);
        return {smaller_is_better ? 1.2f : 0.95f, 64, 48, 100, 48, true};
    }

    /// Recall floor for a filter passing one label in ten: such a filter makes the search
    /// look much further than the plain search does, even on a quick build.
    static constexpr double min_selective_recall = 0.9;

    /// Recall floor for a range search over a build with ``range_build_parameters``.
    static constexpr double min_range_recall = 0.85;

    /// Forget labels that were deleted from the index under test.
    void erase(std::span<const size_t> ids) {
        for (auto id : ids) {
            rows_.erase(id);
        }
    }

    /// Follow a relabel made in the index under test.
    void relabel(size_t old_id, size_t new_id) {
        auto node = rows_.extract(old_id);
        node.key() = new_id;
        rows_.insert(std::move(node));
    }

    /// @brief Require well-formed results for a search with ``filter``; return the recall.
    ///
    /// Each row must hold as many neighbors as there are live labels passing ``filter``
    /// (up to the row length), best first and each with its true distance, followed only
    /// by padding. A row of a search that was stopped early may hold fewer neighbors: pass
    /// ``complete = false``.
    template <typename Filter>
    double check(
        const svs::QueryResult<size_t>& results, const Filter& filter, bool complete = true
    ) const {
        CATCH_REQUIRE(results.n_queries() == queries_.size());
        const size_t num_neighbors = results.n_neighbors();
        const auto compare = svs::distance::comparator(Distance{});

        size_t hits = 0;
        size_t total = 0;
        auto exact = std::vector<std::pair<float, size_t>>{};
        auto seen = std::unordered_set<size_t>{};
        for (size_t q = 0; q < queries_.size(); ++q) {
            const auto query = queries_.get_datum(q);
            auto distance = Distance{};
            svs::distance::maybe_fix_argument(distance, query);
            auto true_distance = [&](size_t row) {
                return svs::distance::compute(distance, query, data_.get_datum(row));
            };

            exact.clear();
            for (const auto& [id, row] : rows_) {
                if (filter(id)) {
                    exact.emplace_back(true_distance(row), id);
                }
            }
            std::sort(exact.begin(), exact.end(), [&](const auto& a, const auto& b) {
                return compare(a.first, b.first);
            });
            exact.resize(std::min(num_neighbors, exact.size()));

            seen.clear();
            size_t found = 0;
            for (; found < num_neighbors; ++found) {
                const size_t id = results.index(q, found);
                if (id == padding.id()) {
                    break;
                }
                CATCH_INFO("query " << q << ", neighbor " << found << ", id " << id);
                CATCH_REQUIRE(filter(id));
                CATCH_REQUIRE(seen.insert(id).second);
                auto row = rows_.find(id);
                CATCH_REQUIRE(row != rows_.end());
                const float returned = results.distance(q, found);
                CATCH_REQUIRE(
                    returned ==
                    Catch::Approx(true_distance(row->second)).epsilon(1e-4).margin(1e-3)
                );
                if (found > 0) {
                    CATCH_REQUIRE(!compare(returned, results.distance(q, found - 1)));
                }
                hits += std::any_of(exact.begin(), exact.end(), [&](const auto& e) {
                    return e.second == id;
                });
            }
            CATCH_INFO("query " << q << " found " << found << " neighbors");
            CATCH_REQUIRE((!complete || found == exact.size()));
            for (size_t j = found; j < num_neighbors; ++j) {
                CATCH_REQUIRE(results.index(q, j) == padding.id());
                CATCH_REQUIRE(results.distance(q, j) == padding.distance());
            }
            total += exact.size();
        }
        return total == 0 ? 1.0 : static_cast<double>(hits) / static_cast<double>(total);
    }

    /// The results of a range search: one row of neighbors per query.
    using RangeResults = svs::RangeQueryResult<size_t>;

    /// A radius the median reference query has ``num_neighbors`` live labels within.
    float radius_for(size_t num_neighbors) const {
        const auto compare = svs::distance::comparator(Distance{});
        auto radii = std::vector<float>{};
        auto distances = std::vector<float>{};
        for (size_t q = 0; q < queries_.size(); ++q) {
            const auto query = queries_.get_datum(q);
            auto distance = Distance{};
            svs::distance::maybe_fix_argument(distance, query);
            distances.clear();
            for (const auto& [id, row] : rows_) {
                distances.push_back(
                    svs::distance::compute(distance, query, data_.get_datum(row))
                );
            }
            // The first distance outside of the radius is the radius: it is exclusive.
            auto nth = distances.begin() + num_neighbors;
            std::nth_element(distances.begin(), nth, distances.end(), compare);
            radii.push_back(*nth);
        }
        auto median = radii.begin() + radii.size() / 2;
        std::nth_element(radii.begin(), median, radii.end());
        return *median;
    }

    /// A radius no label is within.
    static float empty_radius() {
        const bool smaller_is_better = svs::distance::comparator(Distance{})(0.0f, 1.0f);
        return smaller_is_better ? 0.0f : std::numeric_limits<float>::max();
    }

    /// A radius every label is within.
    static float full_radius() {
        const bool smaller_is_better = svs::distance::comparator(Distance{})(0.0f, 1.0f);
        return smaller_is_better ? std::numeric_limits<float>::max()
                                 : std::numeric_limits<float>::lowest();
    }

    /// @brief Require well-formed results of a range search with ``filter``; return the
    /// recall.
    ///
    /// Each row must hold at most ``limit`` live labels passing ``filter``, each within
    /// ``radius`` and with its true distance, best first. The recall is taken against the
    /// ``limit`` best labels within the radius.
    template <typename Filter>
    double check_range(
        const RangeResults& results,
        float radius,
        const Filter& filter,
        size_t limit = svs::index::vamana::no_result_limit
    ) const {
        CATCH_REQUIRE(results.n_queries() == queries_.size());
        CATCH_REQUIRE(results.offsets().front() == 0);
        CATCH_REQUIRE(results.offsets().back() == results.n_results());
        const auto compare = svs::distance::comparator(Distance{});

        size_t hits = 0;
        size_t total = 0;
        auto exact = std::vector<std::pair<float, size_t>>{};
        auto seen = std::unordered_set<size_t>{};
        for (size_t q = 0; q < queries_.size(); ++q) {
            const auto query = queries_.get_datum(q);
            auto distance = Distance{};
            svs::distance::maybe_fix_argument(distance, query);
            auto true_distance = [&](size_t row) {
                return svs::distance::compute(distance, query, data_.get_datum(row));
            };

            exact.clear();
            for (const auto& [id, row] : rows_) {
                const float d = true_distance(row);
                if (compare(d, radius) && filter(id)) {
                    exact.emplace_back(d, id);
                }
            }
            std::sort(exact.begin(), exact.end(), [&](const auto& a, const auto& b) {
                return compare(a.first, b.first);
            });
            exact.resize(std::min(limit, exact.size()));

            const auto ids = results.indices(q);
            const auto distances = results.distances(q);
            CATCH_INFO("query " << q << " found " << ids.size() << " neighbors");
            CATCH_REQUIRE(ids.size() == results.n_neighbors(q));
            CATCH_REQUIRE(distances.size() == ids.size());
            CATCH_REQUIRE(ids.size() <= limit);
            seen.clear();
            for (size_t j = 0; j < ids.size(); ++j) {
                const size_t id = ids[j];
                const float returned = distances[j];
                CATCH_REQUIRE(results.index(q, j) == id);
                CATCH_REQUIRE(results.distance(q, j) == returned);
                CATCH_INFO("neighbor " << j << ", id " << id);
                CATCH_REQUIRE(filter(id));
                CATCH_REQUIRE(seen.insert(id).second);
                auto found = rows_.find(id);
                CATCH_REQUIRE(found != rows_.end());
                CATCH_REQUIRE(
                    returned ==
                    Catch::Approx(true_distance(found->second)).epsilon(1e-4).margin(1e-3)
                );
                CATCH_REQUIRE(compare(returned, radius));
                if (j > 0) {
                    CATCH_REQUIRE(!compare(returned, distances[j - 1]));
                }
                hits += std::any_of(exact.begin(), exact.end(), [&](const auto& e) {
                    return e.second == id;
                });
            }
            total += exact.size();
        }
        return total == 0 ? 1.0 : static_cast<double>(hits) / static_cast<double>(total);
    }

  private:
    svs::data::SimpleData<float> data_;
    svs::data::SimpleData<float> queries_;
    std::vector<size_t> ids_;
    std::unordered_map<size_t, size_t> rows_{};
};

/// @brief The checks every filtered search must pass on an index nothing was deleted from.
///
/// ``search(filter)`` returns the results of a filtered search for the reference queries,
/// ``unfiltered`` those of the plain search with the same parameters.
template <typename Distance, typename Search>
void check_filtered_search(
    const FilteredSearchReference<Distance>& reference,
    const Search& search,
    const svs::QueryResult<size_t>& unfiltered
) {
    const auto every_tenth = [](size_t id) { return id % 10 == 0; };
    CATCH_REQUIRE(
        reference.check(search(every_tenth), every_tenth) > reference.min_selective_recall
    );

    // A filter passing everything must not cost recall against the plain search.
    const auto accept_all = [](size_t) { return true; };
    const double unfiltered_recall = reference.check(unfiltered, accept_all);
    CATCH_REQUIRE(
        reference.check(search(accept_all), accept_all) > unfiltered_recall - 0.05
    );

    // Fewer passing labels than requested neighbors: all of them, then padding.
    const auto& ids = reference.ids();
    const auto few = [&](size_t id) {
        return id == ids[100] || id == ids[2000] || id == ids[7000];
    };
    CATCH_REQUIRE(reference.check(search(few), few) == 1.0);

    const auto none = [](size_t) { return false; };
    CATCH_REQUIRE(reference.check(search(none), none) == 1.0);
}

/// @brief The checks every search must pass when it is cancelled, on an index nothing was
/// deleted from.
///
/// ``search(cancel, filter)`` returns the results of such a search for the reference
/// queries and whether it reports all of them as run to completion.
template <typename Distance, typename Search>
void check_cancelled_search(
    const FilteredSearchReference<Distance>& reference, const Search& search
) {
    const auto never = svs::lib::ReturnsFalseType{};
    const auto unfiltered = svs::index::vamana::AcceptAll{};
    const size_t num_queries = reference.queries().size();
    auto count_empty_rows = [&](const svs::QueryResult<size_t>& results) {
        size_t count = 0;
        for (size_t q = 0; q < num_queries; ++q) {
            count += results.index(q, 0) == reference.padding.id();
        }
        return count;
    };

    const auto every_tenth = [](size_t id) { return id % 10 == 0; };
    auto [results, completed] = search(never, every_tenth);
    CATCH_REQUIRE(reference.check(results, every_tenth) > reference.min_selective_recall);
    CATCH_REQUIRE(completed);

    // The predicate does not see the search buffer, so it follows the filter instead: it
    // gives up on a filter passing nothing long before the whole graph was traversed.
    const size_t max_filter_calls = 200;
    std::atomic<size_t> filter_calls{0};
    const auto none = [&](size_t) {
        ++filter_calls;
        return false;
    };
    const auto give_up = [&]() { return filter_calls >= max_filter_calls; };
    std::tie(results, completed) = search(give_up, none);
    // Counted before the check below, which calls the filter as well.
    const size_t search_filter_calls = filter_calls;
    CATCH_REQUIRE(search_filter_calls >= max_filter_calls);
    CATCH_REQUIRE(search_filter_calls < num_queries * reference.ids().size() / 2);
    CATCH_REQUIRE(reference.check(results, none) == 1.0);
    CATCH_REQUIRE(!completed);

    // Cancelled before it starts, a query has no results: nothing tops the row up.
    const auto at_once = []() { return true; };
    std::tie(results, completed) = search(at_once, unfiltered);
    CATCH_REQUIRE(count_empty_rows(results) == num_queries);
    CATCH_REQUIRE(!completed);

    // Cancellation keeps the results of the queries in flight and leaves the queries not
    // yet started without any.
    std::atomic<size_t> cancel_calls{0};
    const auto cancel = [&]() { return ++cancel_calls > 50; };
    std::tie(results, completed) = search(cancel, unfiltered);
    reference.check(results, unfiltered, false);
    const size_t num_empty = count_empty_rows(results);
    CATCH_REQUIRE(num_empty > 0);
    CATCH_REQUIRE(num_empty < num_queries);
    CATCH_REQUIRE(!completed);
}

/// @brief The checks every range search must pass on an index nothing was deleted from.
///
/// ``search(radius, buffer_config, max_results, cancel, filter)`` returns the results of a
/// range search for the reference queries and whether it reports all of them as run to
/// completion.
template <typename Distance, typename Search>
void check_range_search(
    const FilteredSearchReference<Distance>& reference, const Search& search
) {
    using svs::index::vamana::SearchBufferConfig;
    using RangeResults = typename FilteredSearchReference<Distance>::RangeResults;
    const auto never = svs::lib::ReturnsFalseType{};
    const auto unfiltered = svs::index::vamana::AcceptAll{};
    const size_t num_queries = reference.queries().size();
    const size_t window = 100;
    // A buffer capacity equal to the search window, which does not limit the results.
    const auto window_only = SearchBufferConfig{window};
    const size_t unlimited = svs::index::vamana::no_result_limit;
    // More neighbors than the search window holds, so the search has to go on past it.
    const float radius = reference.radius_for(2 * window);
    auto longest_row = [](const RangeResults& results) {
        size_t longest = 0;
        for (size_t q = 0; q < results.n_queries(); ++q) {
            longest = std::max(longest, results.n_neighbors(q));
        }
        return longest;
    };
    auto count_empty_rows = [](const RangeResults& results) {
        size_t count = 0;
        for (size_t q = 0; q < results.n_queries(); ++q) {
            count += results.n_neighbors(q) == 0;
        }
        return count;
    };

    auto [results, completed] = search(radius, window_only, unlimited, never, unfiltered);
    CATCH_REQUIRE(
        reference.check_range(results, radius, unfiltered) > reference.min_range_recall
    );
    CATCH_REQUIRE(longest_row(results) > window);
    CATCH_REQUIRE(completed);

    // The radius is exclusive: a neighbor at exactly the radius is not returned.
    CATCH_REQUIRE(results.n_neighbors(0) > 0);
    const float nearest = results.distance(0, 0);
    std::tie(results, completed) =
        search(nearest, window_only, unlimited, never, unfiltered);
    reference.check_range(results, nearest, unfiltered);
    CATCH_REQUIRE(results.n_neighbors(0) == 0);
    CATCH_REQUIRE(completed);

    const auto every_tenth = [](size_t id) { return id % 10 == 0; };
    std::tie(results, completed) =
        search(radius, window_only, unlimited, never, every_tenth);
    CATCH_REQUIRE(
        reference.check_range(results, radius, every_tenth) > reference.min_range_recall
    );
    CATCH_REQUIRE(completed);

    // `max_results` limits a row to the nearest neighbors, below the search window as
    // well: a completed search. A larger buffer capacity does not raise the limit.
    for (const size_t limit : {window / 4, window + window / 2}) {
        CATCH_INFO("limit " << limit);
        std::tie(results, completed) = search(
            radius, SearchBufferConfig{window, 4 * window}, limit, never, unfiltered
        );
        CATCH_REQUIRE(
            reference.check_range(results, radius, unfiltered, limit) >
            reference.min_range_recall
        );
        CATCH_REQUIRE(longest_row(results) == limit);
        CATCH_REQUIRE(completed);
    }

    std::tie(results, completed) =
        search(reference.empty_radius(), window_only, unlimited, never, unfiltered);
    CATCH_REQUIRE(count_empty_rows(results) == num_queries);
    CATCH_REQUIRE(completed);

    // Fewer passing labels than the search window: the search finds all of them.
    const auto& ids = reference.ids();
    const auto few = [&](size_t id) {
        return id == ids[100] || id == ids[2000] || id == ids[7000];
    };
    const float full_radius = reference.full_radius();
    std::tie(results, completed) = search(full_radius, window_only, unlimited, never, few);
    CATCH_REQUIRE(reference.check_range(results, full_radius, few) == 1.0);
    CATCH_REQUIRE(completed);

    const auto none = [](size_t) { return false; };
    std::tie(results, completed) = search(full_radius, window_only, unlimited, never, none);
    CATCH_REQUIRE(count_empty_rows(results) == num_queries);
    CATCH_REQUIRE(completed);

    // Cancelled before it starts, a query has no results.
    const auto at_once = []() { return true; };
    std::tie(results, completed) =
        search(radius, window_only, unlimited, at_once, unfiltered);
    CATCH_REQUIRE(count_empty_rows(results) == num_queries);
    CATCH_REQUIRE(!completed);

    // Cancellation keeps the results of the queries in flight and leaves the queries not
    // yet started without any.
    std::atomic<size_t> cancel_calls{0};
    const auto cancel = [&]() { return ++cancel_calls > 50; };
    std::tie(results, completed) =
        search(radius, window_only, unlimited, cancel, unfiltered);
    reference.check_range(results, radius, unfiltered);
    const size_t num_empty = count_empty_rows(results);
    CATCH_REQUIRE(num_empty > 0);
    CATCH_REQUIRE(num_empty < num_queries);
    CATCH_REQUIRE(!completed);

    CATCH_REQUIRE_THROWS_AS(
        search(radius, SearchBufferConfig{0}, unlimited, never, unfiltered),
        svs::ANNException
    );
    CATCH_REQUIRE_THROWS_AS(
        search(radius, window_only, 0, never, unfiltered), svs::ANNException
    );
}

} // namespace svs_test
