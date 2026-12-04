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
#include "svs/index/vamana/dynamic_search_buffer.h"
#include "svs/index/vamana/search_buffer.h"
#include "svs/lib/exception.h"
#include "svs/lib/neighbor.h"

// stl
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace svs::index::vamana {

/// @brief The total buffer capacity asking a range search for every neighbor within the
/// radius, however many there are.
// The buffer computes with capacities as signed numbers.
inline constexpr size_t no_result_limit =
    static_cast<size_t>(std::numeric_limits<int64_t>::max());

/// @brief Throw ``ANNException`` if ``config`` cannot be used for a range search.
inline void check_range_search_config(const SearchBufferConfig& config) {
    if (config.get_search_window_size() == 0) {
        throw ANNEXCEPTION("A range search needs a search window of at least 1.");
    }
}

///
/// @brief The search buffer of a range search: its search ends once the search window has
/// been visited and no unvisited candidate is within the radius.
///
/// A candidate is within the radius when it is strictly closer to the query than the
/// radius: ``compare(distance, radius)``.
///
/// The search window sets the least effort of the search, as in a nearest neighbors
/// search, and the total capacity the most valid candidates kept: ``no_result_limit``
/// keeps all of those within the radius. Candidates outside of the radius are only kept
/// as far as the search window needs them.
///
/// A dataset that searches on approximate distances and corrects them afterwards may
/// search with a radius of its own, see ``set_search_radius()``, and with a larger
/// capacity: the results are still those within the radius, up to the limit given at
/// construction.
///
template <typename Idx, typename Cmp = std::less<>>
class RangeBuffer : public MutableBuffer<Idx, Cmp> {
    using base_type = MutableBuffer<Idx, Cmp>;

  public:
    using const_reference = typename base_type::const_reference;

    /// @param config The search window and the limit of valid candidates kept. A total
    ///     capacity of ``no_result_limit`` or more sets no limit.
    /// @param radius The radius of the search.
    /// @param compare Returns ``true`` if its first argument is the closer distance.
    /// @param enable_visited Whether to track the visited candidates in a set.
    ///
    /// Throws ``ANNException`` if the search window is zero.
    RangeBuffer(
        SearchBufferConfig config,
        float radius,
        Cmp compare = Cmp{},
        bool enable_visited = false
    )
        // Allocate for the search window only: the capacity may have no limit.
        : base_type{config.get_search_window_size(), std::move(compare), enable_visited}
        , radius_{radius}
        , search_radius_{radius}
        , result_limit_{std::min(config.get_total_capacity(), no_result_limit)} {
        check_range_search_config(config);
        base_type::change_maxsize(SearchBufferConfig{
            config.get_search_window_size(),
            std::min(config.get_total_capacity(), no_result_limit)});
    }

    /// @brief Return the radius of the results.
    float radius() const { return radius_; }

    /// @brief Return ``true`` if ``distance`` is within the radius.
    bool within_radius(float distance) const { return this->compare_(distance, radius_); }

    /// @brief Return the radius the search follows: ``radius()`` unless set otherwise.
    float search_radius() const { return search_radius_; }

    /// @brief Set the radius the search follows, in the distances of the candidates
    /// inserted.
    void set_search_radius(float search_radius) { search_radius_ = search_radius; }

    /// @brief Return ``true`` if ``distance`` is within the radius the search follows.
    bool within_search_radius(float distance) const {
        return this->compare_(distance, search_radius_);
    }

    /// @brief Return the most results ``append_results()`` gives.
    size_t result_limit() const { return result_limit_; }

    /// @brief Return ``true`` once the search window has been visited and no unvisited
    /// candidate is within the search radius.
    bool done() const {
        const size_t window_end =
            (this->valid() < this->target_valid_) ? this->size() : this->roi_end_;
        if (this->best_unvisited_ < window_end) {
            return false;
        }
        return this->best_unvisited_ >= this->size() ||
               !within_search_radius(this->candidates_[this->best_unvisited_].distance());
    }

    /// @brief Return the best unvisited candidate, marking it as visited.
    ///
    /// Requires ``done() == false``.
    const_reference next() {
        auto& node = this->candidates_[this->best_unvisited_];
        node.set_visited();
        ++this->best_unvisited_;
        skip_visited();
        return node;
    }

    /// @brief Sort the candidates and restore the invariants of the buffer.
    void sort() {
        base_type::sort();
        skip_visited();
    }

    /// @brief Return ``true`` if a candidate at ``distance`` need not be inserted.
    bool can_skip(float distance) const {
        if (within_search_radius(distance)) {
            return base_type::can_skip(distance);
        }
        // Outside of the radius, a candidate matters only inside the search window, which
        // ends with the last of the `target_valid_` best valid candidates.
        return this->valid() >= this->target_valid_ &&
               this->compare_(this->candidates_[this->roi_end_ - 1].distance(), distance);
    }

    /// @brief Append the candidates within the radius to ``results``, closest first and
    /// at most ``result_limit()`` of them, with their IDs passed through ``translate``.
    ///
    /// ``results`` takes them through ``results.emplace_back(id, distance)``.
    ///
    /// Requires ``cleanup()`` and, if distances were changed since, ``sort()``.
    template <typename Results, typename Translate>
    void append_results(Results& results, const Translate& translate) const {
        size_t count = 0;
        for (const auto& neighbor : this->view()) {
            if (count == result_limit_ || !within_radius(neighbor.distance())) {
                break;
            }
            results.emplace_back(translate(neighbor.id()), neighbor.distance());
            ++count;
        }
    }

  private:
    // The base class stops looking for the best unvisited candidate at the end of the
    // search window; this search goes on behind it.
    void skip_visited() {
        const size_t end = this->size();
        while (this->best_unvisited_ != end &&
               this->candidates_[this->best_unvisited_].visited()) {
            ++this->best_unvisited_;
        }
    }

    float radius_;
    float search_radius_;
    size_t result_limit_;
};

} // namespace svs::index::vamana
