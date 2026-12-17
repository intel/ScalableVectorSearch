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

// local
#include "svs/concurrent/graph.h"
#include "svs/concurrent/prune.h"
#include "svs/core/distance.h"
#include "svs/index/vamana/consolidate.h"
#include "svs/index/vamana/extensions.h"
#include "svs/lib/array.h"
#include "svs/lib/misc.h"
#include "svs/lib/threads.h"
#include "svs/lib/timing.h"

// external
#include "tsl/robin_set.h"

// stdlib
#include <span>
#include <unordered_set>

namespace svs::index::vamana::concurrent {

///
/// Parameters controlling aspects of the graph consolidation process.
///
/// * `update_batch_size`: Number of vertices dispatched per batch. Each source-node
///   lock is held across reading its adjacency, pruning, and committing the replacement.
///
/// * `prune_to`: The number of candidates to prune to.
///
/// * `alpha`: The pruning parameter to use when constructing a new set of neighbors for
///   vertices with at least one deleted neighbor.
///
struct ConsolidationParameters {
    size_t update_batch_size;
    size_t prune_to;
    size_t max_candidate_pool_size;
    float alpha;
};

template <std::integral I> struct ConsolidateThreadLocal {
    template <typename T> using allocator_type = threads::CacheAlignedAllocator<T>;

    // Type Aliases
    using set_type = tsl::robin_set<I, std::hash<I>, std::equal_to<I>, allocator_type<I>>;
    using neighbor_vector_type = std::vector<Neighbor<I>, allocator_type<Neighbor<I>>>;
    using walk_type = std::vector<I, allocator_type<I>>;

    // Members
    set_type all_candidates{};
    neighbor_vector_type valid_candidates{};
    std::vector<I, allocator_type<I>> final_candidates{};
    walk_type walk{};
    set_type visited{};
};

template <
    graphs::MemoryGraph Graph,
    data::ImmutableMemoryDataset Data,
    threads::ThreadPool Pool,
    typename Distance>
class GraphConsolidator {
  public:
    // Type Aliases
    using I = typename Graph::index_type;
    using graph_neighbor_container = typename Graph::const_value_type;
    using datum_type = typename Data::const_value_type;

    using Compare = typename Distance::compare;
    using scratch_type = ConsolidateThreadLocal<I>;

    using set_type = typename scratch_type::set_type;
    using neighbor_vector_type = typename scratch_type::neighbor_vector_type;
    using walk_type = typename scratch_type::walk_type;

    // Members
  private:
    Graph& graph_;
    const Data& data_;
    Pool& threadpool_;
    const Distance& distance_;
    ConsolidationParameters params_;

  public:
    // Constructor
    GraphConsolidator(
        Graph& graph,
        const Data& data,
        Pool& threadpool,
        const Distance& distance,
        const ConsolidationParameters& params
    )
        : graph_{graph}
        , data_{data}
        , threadpool_{threadpool}
        , distance_{distance}
        , params_{params} {
        // consolidate can observe an in-flight add_points that has
        // already grown `data` but not yet `graph`
        // assert(graph.n_nodes() <= data.size());
    }

    ///
    /// Collect the retained neighbors of `src`. For each removed neighbor, follow
    /// every branch through ineligible vertices and collect the eligible neighbors it
    /// reaches. An exit on one branch can lead back toward `src` while another branch
    /// is the only route to surviving vertices.
    ///
    /// @param all_candidates In-out parameter. After this function call, `all_candidates`
    ///        will contain the full set of neighbor candidate indices.
    /// @param walk Scratch: the vertices the walk visits, in level order.
    /// @param visited Scratch: the same vertices as `walk`, for lookup.
    /// @param src The vertex being processed.
    /// @param neighbors The current neighbors of the vertex being processed.
    /// @param is_deleted Callable functor returning `true` of a vertex is deleted.
    /// @param eligible Callable functor returning `true` if a vertex may get a new edge.
    ///
    template <typename Neighbors, typename Deleted, typename Eligible>
    void populate_candidates(
        set_type& all_candidates,
        walk_type& walk,
        set_type& visited,
        I src,
        const Neighbors& neighbors,
        const Deleted& is_deleted,
        const Eligible& eligible
    ) const {
        all_candidates.clear();
        for (auto dst : neighbors) {
            if (is_deleted(dst)) {
                // Erase only the last walk's vertices: clear() walks every bucket.
                for (auto v : walk) {
                    visited.erase(v);
                }
                walk.clear();
                size_t next = 0;
                for (I node = dst;;) {
                    // SeqLock retry: a concurrent consolidate may be writing node's
                    // neighbors if node is not deleted in the other consolidate's view.
                    for (;;) {
                        auto maybe_seq = graph_.seq_counters()[node].read_begin();
                        if (!maybe_seq) {
                            svs::detail::pause();
                            continue;
                        }
                        const auto& others = graph_.get_node(node);
                        // A new neighbor must be eligible: another consolidation may
                        // already have collected the in-neighbors of a claimed one.
                        for (auto other : others) {
                            if (eligible(other)) {
                                all_candidates.insert(other);
                            } else if (other != src && visited.insert(other).second) {
                                walk.push_back(other);
                            }
                        }
                        if (graph_.seq_counters()[node].read_validate(*maybe_seq)) {
                            break;
                        }
                        svs::detail::pause();
                    }
                    if (next == walk.size()) {
                        break;
                    }
                    node = walk[next++];
                }
            } else {
                all_candidates.insert(dst);
            }
        }
        // Pruning skips src, so promoting it can leave a Pending neighbor first.
        all_candidates.erase(src);
    }

    template <
        data::AccessorFor<Data> Accessor,
        typename SelfDistance,
        typename Deleted,
        typename Eligible = lib::ReturnsTrueType,
        typename Settled = lib::ReturnsTrueType>
    bool filter_candidates(
        neighbor_vector_type& valid_candidates,
        const set_type& all_candidates,
        const datum_type& src_data,
        const Accessor& accessor,
        SelfDistance& distance,
        const Deleted& is_deleted,
        const Eligible& eligible = {},
        const Settled& settled = {}
    ) const {
        distance::maybe_fix_argument(distance, src_data);
        valid_candidates.clear();
        for (auto dst : all_candidates) {
            if (is_deleted(dst)) {
                // The walk cannot collect a candidate that fails both predicates.
                // If it became ineligible, retry through its retained list.
                if (!eligible(dst)) {
                    return false;
                }
                continue;
            }

            valid_candidates.push_back(
                {dst, distance::compute(distance, src_data, accessor(data_, dst))}
            );
        }

        sort_settled_first(valid_candidates, Compare{}, settled);
        return true;
    }

    template <typename GlobalIds, typename Deleted, typename Eligible, typename Settled>
    void generate_updates(
        const GlobalIds& global_ids,
        const threads::UnitRange<size_t>& local_ids,
        ConsolidateThreadLocal<I>& tls,
        const Deleted& is_deleted,
        const Eligible& eligible,
        const Settled& settled
    ) const {
        auto& [all_candidates, valid_candidates, final_candidates, walk, visited] = tls;

        auto build_adaptor = extensions::build_adaptor(data_, distance_);

        auto accessor = build_adaptor.general_accessor();
        auto&& general_distance = build_adaptor.general_distance();

        for (auto i : local_ids) {
            I src = global_ids[i];

            // The source may have been claimed since the work set was gathered.
            auto node_lock = graph_.lock_node(src);
            if (is_deleted(src)) {
                continue;
            }

            const auto& neighbors = graph_.get_node(src);
            if (std::none_of(neighbors.begin(), neighbors.end(), is_deleted)) {
                continue;
            }

            const auto& src_data = accessor(data_, src);
            // A concurrent deletion can invalidate a candidate before publication.
            // Keep the old edges until the replacement can be published in full.
            for (;;) {
                populate_candidates(
                    all_candidates, walk, visited, src, neighbors, is_deleted, eligible
                );
                if (!filter_candidates(
                        valid_candidates,
                        all_candidates,
                        src_data,
                        accessor,
                        general_distance,
                        is_deleted,
                        eligible,
                        settled
                    )) {
                    continue;
                }
                valid_candidates.resize(
                    std::min(valid_candidates.size(), params_.max_candidate_pool_size)
                );
                heuristic_prune_neighbors(
                    prune_strategy(distance_),
                    params_.prune_to,
                    params_.alpha,
                    data_,
                    accessor,
                    general_distance,
                    src,
                    lib::as_const_span(valid_candidates),
                    final_candidates
                );
                if (graph_.try_replace_node(
                        src, lib::as_const_span(final_candidates), node_lock, eligible
                    )) {
                    break;
                }
            }
        }
    }

    ///
    /// Gather the live nodes with an edge to some deleted node in `D`.
    ///
    /// `R(d)` holds every in-neighbor of `d`, except one that drops its edge to `d` right
    /// now. A consolidation can then free `d` while that edge is still visible. This is
    /// safe: only compaction reuses a freed slot, and it waits for all writers. `R(d)` is
    /// not reset: freed slots keep their lists and `R` must match them, and a failed
    /// repair needs `R(d)` to retry.
    ///
    template <typename DeletedSet, typename Deleted>
    std::vector<I>
    gather_work_set(const DeletedSet& deleted_ids, const Deleted& is_deleted) const {
        auto* reverse_edges = graph_.reverse_edges();
        assert(reverse_edges != nullptr);

        tsl::robin_set<I> work{};
        for (auto d : deleted_ids) {
            if (!is_deleted(d)) {
                continue;
            }
            reverse_edges->collect(lib::narrow_cast<I>(d), work, is_deleted);
        }
        return std::vector<I>(work.begin(), work.end());
    }

    ///
    /// Update an explicit list of source nodes `work_ids`.
    ///
    template <typename Deleted, typename Eligible, typename Settled>
    void run_driver(
        const std::vector<I>& work_ids,
        const Deleted& is_deleted,
        const Eligible& eligible,
        const Settled& settled
    ) {
        const size_t num_work = work_ids.size();
        const size_t update_batch_size = std::min(params_.update_batch_size, num_work);
        const size_t num_threads = threadpool_.size();

        threads::SequentialTLS<ConsolidateThreadLocal<I>> tls{num_threads};

        size_t start = 0;
        while (start < num_work) {
            size_t stop = std::min(num_work, start + update_batch_size);
            auto global_ids = std::span<const I>(work_ids).subspan(start, stop - start);
            threads::UnitRange<size_t> local_range{0, global_ids.size()};
            const size_t thread_batch_size =
                std::min<size_t>(500, lib::div_round_up(global_ids.size(), num_threads));

            threads::parallel_for(
                threadpool_,
                threads::DynamicPartition{local_range, thread_batch_size},
                [&](const auto& local_ids, uint64_t tid) {
                    auto& thread_local_scratch = tls.at(tid);
                    generate_updates(
                        global_ids,
                        threads::UnitRange(local_ids),
                        thread_local_scratch,
                        is_deleted,
                        eligible,
                        settled
                    );
                }
            );

            start = stop;
        }
    }

    ///
    /// Reverse-edge-driven consolidation: process only the in-neighbors of the deleted
    /// nodes `deleted_ids`, discovered via the graph's reverse-edge index.
    /// `eligible` returns `true` if a vertex may get a new edge.
    /// With worker-local `scratch`, repair the sources inline to avoid a nested pool
    /// dispatch.
    /// `settled` selects candidates for the first position in `sort_settled_first`.
    ///
    template <
        typename DeletedSet,
        typename Deleted,
        typename Eligible,
        typename Settled = lib::ReturnsTrueType>
    void operator()(
        const DeletedSet& deleted_ids,
        const Deleted& is_deleted,
        const Eligible& eligible,
        scratch_type* scratch = nullptr,
        const Settled& settled = {}
    ) {
        auto work_ids = gather_work_set(deleted_ids, is_deleted);
        assert(int(work_ids.size()) > -1);
        if (scratch == nullptr) {
            run_driver(work_ids, is_deleted, eligible, settled);
        } else if (!work_ids.empty()) {
            generate_updates(
                std::span<const I>{work_ids},
                {0, work_ids.size()},
                *scratch,
                is_deleted,
                eligible,
                settled
            );
        }
    }

    ///
    /// Full-scan consolidation: examine every node. Used when the reverse-edge index is
    /// not available.
    ///
    template <typename Deleted> void operator()(const Deleted& is_deleted) {
        // Allocate necessary scratch space.
        threads::SequentialTLS<ConsolidateThreadLocal<I>> tls{threadpool_.size()};

        const size_t num_nodes = graph_.n_nodes();
        const size_t update_batch_size = std::min(params_.update_batch_size, num_nodes);
        const size_t thread_batch_size = 500;

        I start = 0;
        while (start < num_nodes) {
            I stop = lib::narrow_cast<I>(std::min(num_nodes, start + update_batch_size));

            // Generate updates.
            threads::UnitRange global_ids{start, stop};
            threads::parallel_for(
                threadpool_,
                threads::DynamicPartition{global_ids.eachindex(), thread_batch_size},
                [&](const auto& local_ids, uint64_t tid) {
                    auto& thread_local_scratch = tls.at(tid);
                    generate_updates(
                        global_ids,
                        threads::UnitRange(local_ids),
                        thread_local_scratch,
                        is_deleted,
                        lib::ReturnsTrueType{},
                        lib::ReturnsTrueType{}
                    );
                }
            );

            // Prepare for the next iteration.
            start = stop;
        }
    }
};

template <
    graphs::MemoryGraph Graph,
    data::ImmutableMemoryDataset Data,
    threads::ThreadPool Pool,
    typename Distance,
    typename Deleted>
void consolidate(
    Graph& graph,
    const Data& data,
    Pool& threadpool,
    size_t prune_to,
    size_t max_candidate_pool_size,
    float alpha,
    const Distance& distance,
    Deleted&& is_deleted
) {
    ConsolidationParameters params{200'000, prune_to, max_candidate_pool_size, alpha};
    auto consolidator = GraphConsolidator{graph, data, threadpool, distance, params};
    consolidator(is_deleted);
}

///
/// Reverse-edge-driven consolidation over an explicit deleted set `deleted_ids`. Requires
/// `graph.reverse_edges() != nullptr`; only the in-neighbors of `deleted_ids` are visited.
/// `eligible` returns `true` if a vertex may get a new edge.
/// See `GraphConsolidator::operator()` for the worker-local `scratch` contract.
/// `settled` selects candidates for the first position in `sort_settled_first`.
///
template <
    graphs::MemoryGraph Graph,
    data::ImmutableMemoryDataset Data,
    threads::ThreadPool Pool,
    typename Distance,
    typename DeletedSet,
    typename Deleted,
    typename Eligible,
    typename Settled = lib::ReturnsTrueType>
void consolidate(
    Graph& graph,
    const Data& data,
    Pool& threadpool,
    size_t prune_to,
    size_t max_candidate_pool_size,
    float alpha,
    const Distance& distance,
    const DeletedSet& deleted_ids,
    Deleted&& is_deleted,
    const Eligible& eligible,
    ConsolidateThreadLocal<typename Graph::index_type>* scratch = nullptr,
    const Settled& settled = {}
) {
    ConsolidationParameters params{200'000, prune_to, max_candidate_pool_size, alpha};
    auto consolidator = GraphConsolidator{graph, data, threadpool, distance, params};
    consolidator(deleted_ids, is_deleted, eligible, scratch, settled);
}

} // namespace svs::index::vamana::concurrent
