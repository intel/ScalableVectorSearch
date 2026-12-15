/*
 * Copyright 2023 Intel Corporation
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

#include "svs/concepts/data.h"
#include "svs/concepts/distance.h"
#include "svs/core/distance.h"
#include "svs/lib/neighbor.h"
#include "svs/lib/type_traits.h"

#include <algorithm>
#include <functional>
#include <type_traits>

namespace svs::index::vamana::concurrent {

// Dispatch tags for pruning strategies.
struct IterativePruneStrategy {};
struct ProgressivePruneStrategy {};
struct LegacyPruneStrategy {};

// Default strategy is the iterative strategy.
template <typename Distance> struct PruneStrategy;

// Strategy for L2
template <> struct PruneStrategy<distance::DistanceL2> {
    using type = ProgressivePruneStrategy;
};

// Specialize IP to use the iterative strategy.
template <> struct PruneStrategy<distance::DistanceIP> {
    using type = IterativePruneStrategy;
};
template <> struct PruneStrategy<distance::DistanceCosineSimilarity> {
    using type = IterativePruneStrategy;
};

template <typename T> using prune_strategy_t = typename PruneStrategy<T>::type;
template <typename T> constexpr prune_strategy_t<T> prune_strategy() {
    return prune_strategy_t<T>();
}
template <typename T>
constexpr prune_strategy_t<T> prune_strategy(const T& SVS_UNUSED(dist)) {
    return prune_strategy<T>();
}

namespace detail {

template <typename I>
concept IntegerOrNeighbor = std::integral<I> || svs::NeighborLike<I>;

template <std::integral As, svs::NeighborLike N>
As construct_as(lib::Type<As>, const N& n) {
    return n.id();
}

template <svs::NeighborLike As, svs::NeighborLike N>
As construct_as(lib::Type<As>, const N& n) {
    // N.B.: Be sure to use the copy constructor for `As` to preserve any metadata
    // attached to `n`.
    return As(n);
}

} // namespace detail

///
/// @brief Sort `pool` by `cmp`, with the candidates `settled` accepts before the others.
///
/// Every prune strategy keeps the first candidate of its pool other than the node itself.
/// A list of only in-flight insertions gives the node no path from the entry point until
/// they finish, and none if they fail. Settled candidates first keep one in the list.
///
template <typename Neighbors, typename Cmp, typename Settled>
void sort_settled_first(Neighbors& pool, const Cmp& cmp, const Settled& settled) {
    auto pending = std::partition(pool.begin(), pool.end(), [&](const auto& neighbor) {
        return settled(neighbor.id());
    });
    std::sort(pool.begin(), pending, cmp);
    std::sort(pending, pool.end(), cmp);
}

/////
///// Iterative Prune Strategy
/////

enum class PruneState : uint8_t { Available, Added, Pruned, Candidate };

inline PruneState reenable(PruneState state) {
    return (state == PruneState::Candidate) ? PruneState::Available : state;
}

inline bool excluded(PruneState state) { return state != PruneState::Available; }

///
/// @brief Function to prune neighbors using MRNG rule (extended with alpha as in Vamana).
///
/// This and the two strategies below take `pool` in priority order: they keep candidates
/// in that order and test each one only against those kept before it. Callers order the
/// pool with `sort_settled_first`.
///
/// @tparam Data The full type of the given dataset.
/// @tparam Dist The distance functor use when comparing vectors.
/// @tparam Neighbors The full neighbor-type of the candidate pool.
/// @tparam I The type of the resulting index for each neighbor.
/// @tparam Alloc Allocator for the result vector.
///
template <
    data::ImmutableMemoryDataset Data,
    data::AccessorFor<Data> Accessor,
    distance::Distance<data::const_value_type_t<Data>, data::const_value_type_t<Data>> Dist,
    NeighborLike Neighbors,
    detail::IntegerOrNeighbor I,
    typename Alloc>
void heuristic_prune_neighbors(
    IterativePruneStrategy SVS_UNUSED(dispatch),
    size_t max_result_size,
    float alpha,
    const Data& dataset,
    const Accessor& accessor,
    Dist& distance_function,
    size_t current_node_id,
    const std::span<const Neighbors>& pool,
    std::vector<I, Alloc>& result
) {
    auto cmp = distance::comparator(distance_function);
    result.clear();
    if (pool.empty()) {
        return;
    }

    result.reserve(max_result_size);
    size_t poolsize = pool.size();
    if (poolsize == 0) {
        return;
    }

    auto pruned = std::vector<PruneState>(poolsize, PruneState::Available);
    // the first round
    size_t start = 0;
    while (result.size() < max_result_size && start < poolsize) {
        auto id = pool[start].id();
        if (excluded(pruned[start]) || id == current_node_id) {
            ++start;
            continue;
        }
        pruned[start] = PruneState::Added;

        // Only once we know this item needs to be processed to we retrieve
        // the corresponding data and perform preprocessing.
        const auto& query = accessor(dataset, id);
        distance::maybe_fix_argument(distance_function, query);
        result.push_back(detail::construct_as(lib::Type<I>(), pool[start]));
        for (size_t t = start + 1; t < poolsize; ++t) {
            if (pruned[t] == PruneState::Pruned) {
                continue;
            }

            const auto& candidate = pool[t];
            auto djk = distance::compute(
                distance_function, query, accessor(dataset, candidate.id())
            );

            if (cmp(djk, candidate.distance())) {
                if (cmp(alpha * djk, candidate.distance())) {
                    pruned[t] = PruneState::Pruned;
                } else {
                    pruned[t] = PruneState::Candidate;
                }
            }
        }
        ++start;
    }

    // the second round
    start = 0;
    while (result.size() < max_result_size && start < poolsize) {
        auto id = pool[start].id();
        if (pruned[start] != PruneState::Candidate || id == current_node_id) {
            ++start;
            continue;
        }

        // Only once we know this item needs to be processed to we retrieve
        // the corresponding data and perform preprocessing.
        const auto& query = accessor(dataset, id);
        distance::maybe_fix_argument(distance_function, query);

        const auto& candidate = pool[start];
        for (size_t t = 0; t < start; ++t) {
            if (pruned[t] != PruneState::Candidate) {
                continue;
            }

            auto djk = distance::compute(
                distance_function, query, accessor(dataset, pool[t].id())
            );

            if (cmp(alpha * djk, candidate.distance())) {
                pruned[start] = PruneState::Pruned;
                break;
            }
        }

        if (pruned[start] == PruneState::Candidate) {
            result.push_back(detail::construct_as(lib::Type<I>(), pool[start]));
        }
        ++start;
    }
}

template <
    data::ImmutableMemoryDataset Data,
    data::AccessorFor<Data> Accessor,
    distance::Distance<data::const_value_type_t<Data>, data::const_value_type_t<Data>> Dist,
    NeighborLike Neighbors,
    detail::IntegerOrNeighbor I,
    typename Alloc>
void heuristic_prune_neighbors(
    ProgressivePruneStrategy SVS_UNUSED(dispatch),
    size_t max_result_size,
    float alpha,
    const Data& dataset,
    const Accessor& accessor,
    Dist& distance_function,
    size_t current_node_id,
    const std::span<const Neighbors>& pool,
    std::vector<I, Alloc>& result
) {
    auto cmp = distance::comparator(distance_function);
    result.clear();
    if (pool.empty()) {
        return;
    }

    result.reserve(max_result_size);
    size_t poolsize = pool.size();
    std::vector<float> pruned(poolsize, type_traits::tombstone_v<float, decltype(cmp)>);

    float current_alpha = 1.0f;
    while (result.size() < max_result_size && !cmp(alpha, current_alpha)) {
        size_t start = 0;
        while (result.size() < max_result_size && start < poolsize) {
            auto id = pool[start].id();
            if (cmp(current_alpha, pruned[start]) || id == current_node_id) {
                ++start;
                continue;
            }
            pruned[start] = type_traits::sentinel_v<float, decltype(cmp)>;

            // Only once we know this item needs to be processed to we retrieve
            // the corresponding data and perform preprocessing.
            const auto& query = accessor(dataset, id);
            distance::maybe_fix_argument(distance_function, query);
            result.push_back(detail::construct_as(lib::Type<I>(), pool[start]));
            for (size_t t = start + 1; t < poolsize; ++t) {
                if (cmp(current_alpha, pruned[t])) {
                    continue;
                }

                const auto& candidate = pool[t];
                auto djk = distance::compute(
                    distance_function, query, accessor(dataset, candidate.id())
                );
                pruned[t] = std::max(pruned[t], candidate.distance() / djk, cmp);
            }
            ++start;
        }
        if (alpha == 1) {
            break;
        }
        current_alpha *= alpha;
    }
}

///
/// @brief Function to prune neighbors using MRNG rule (extended with alpha as in Vamana).
///
/// @tparam Data The full type of the given dataset.
/// @tparam Dist The distance functor use when comparing vectors.
/// @tparam Neighbors The full neighbor-type of the candidate pool.
/// @tparam I The type of the reusting index for each neighbor.
/// @tparam Alloc Allocator for the result vector.
///
template <
    data::ImmutableMemoryDataset Data,
    data::AccessorFor<Data> Accessor,
    distance::Distance<data::const_value_type_t<Data>, data::const_value_type_t<Data>> Dist,
    NeighborLike Neighbors,
    detail::IntegerOrNeighbor I,
    typename Alloc>
void heuristic_prune_neighbors(
    LegacyPruneStrategy SVS_UNUSED(dispatch),
    size_t max_result_size,
    float alpha,
    const Data& dataset,
    const Accessor& accessor,
    Dist& distance_function,
    size_t current_node_id,
    const std::span<const Neighbors>& pool,
    std::vector<I, Alloc>& result
) {
    auto cmp = distance::comparator(distance_function);
    result.clear();
    if (pool.empty()) {
        return;
    }

    result.reserve(max_result_size);
    size_t poolsize = pool.size();
    std::vector<bool> pruned(poolsize, false);
    size_t start = 0;

    while (result.size() < max_result_size && start < poolsize) {
        auto id = pool[start].id();
        if (pruned[start] || id == current_node_id) {
            ++start;
            continue;
        }
        pruned[start] = true;

        // Only once we know this item needs to be processed to we retrieve
        // the corresponding data and perform preprocessing.
        const auto& query = accessor(dataset, id);
        distance::maybe_fix_argument(distance_function, query);
        result.push_back(detail::construct_as(lib::Type<I>(), pool[start]));
        for (size_t t = start + 1; t < poolsize; ++t) {
            if (pruned[t]) {
                continue;
            }

            const auto& candidate = pool[t];
            auto djk = distance::compute(
                distance_function, query, accessor(dataset, candidate.id())
            );
            if (cmp(alpha * djk, candidate.distance())) {
                pruned[t] = true;
            }
        }
        ++start;
    }
}
} // namespace svs::index::vamana::concurrent
