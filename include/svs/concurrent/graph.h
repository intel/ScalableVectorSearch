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

#include "svs/concurrent/blocked_data.h"
#include "svs/concurrent/graph_concepts.h"
#include "svs/concurrent/reverse_edges.h"
#include "svs/concurrent/spinlock.h"
#include "svs/core/graph/graph.h"
#include "svs/lib/algorithms.h"
#include "svs/lib/boundscheck.h"
#include "svs/lib/concurrency/atomic_span.h"
#include "svs/lib/concurrency/seqlock.h"
#include "svs/lib/misc.h"
#include "svs/lib/saveload.h"
#include "svs/lib/scopeguard.h"
#include "svs/lib/segmented_vector.h"
#include "svs/lib/threads.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

namespace svs::index::vamana::concurrent::graphs {

template <typename A, bool = data::is_blocked_v<A>> struct unwrap_blocked_allocator {
    using type = A;
};
template <typename A> struct unwrap_blocked_allocator<A, true> {
    using type = typename A::allocator_type;
};

// True if `A` can allocate every element type `ReverseEdges` needs. Type-erased
// allocators such as `AllocatorHandle` only rebind to arithmetic types.
template <typename Idx, typename A>
inline constexpr bool reverse_edges_rebindable_v = [] {
    using traits = std::allocator_traits<A>;
    using idx_alloc = typename traits::template rebind_alloc<Idx>;
    using list_alloc = typename traits::template rebind_alloc<std::vector<Idx, idx_alloc>>;
    using lock_alloc = typename traits::template rebind_alloc<SpinLock>;
    return std::is_constructible_v<idx_alloc, const A&> &&
           std::is_constructible_v<list_alloc, const A&> &&
           std::is_constructible_v<lock_alloc, const A&> &&
           std::equality_comparable<idx_alloc>;
}();

//
// We rely on an implicit layout for the graphs where length is stored inline with the
// adjacency list like:
//
// Node 0  :  Len N0 N1 N2 .... Nm
// Node 1  :  Len N0 N1 N2 .... Nm
// Node 2  :  Len N0 N1 N2 .... Nm
// ...
// Node K  :  Len N0 N1 N2 .... Nm
//
// Note that the the length variable `Len` is the same type as the adjacency list entries.
//
// In general, C++'s support for type-punning, even for trivially constructible and
// copyable types leaves quite a bit of head-scratching.
//
// The utilities developed here are meant to help with dealing with the implicit layout
// described above.
//
// Base class for packed graphs.
// Should not be used directly. Rather, one of it's derived classes should be used instead.
//
template <std::unsigned_integral Idx, data::MemoryDataset Data> class SimpleGraphBase {
    using serializer_type = svs::graphs::detail::GraphSerializer<Idx, Data>;

  public:
    using data_type = Data;

    /// The integer representation used to represent vertices in this graph.
    using index_type = Idx;
    using value_type = std::span<Idx>;
    using const_value_type = AtomicSpan<const Idx>;

    /// Type used to represent mutable adjacency lists externally.
    using reference = std::span<Idx>;
    /// Type used to represent constant adjacency lists externally.
    using const_reference = AtomicSpan<const Idx>;

    /// Base allocator underlying the adjacency storage; the reverse-edge index (when
    /// enabled) is allocated through it so its bytes are accounted the same way as the
    /// graph's own storage. Falls back to `std::allocator` if it cannot be rebound.
    using graph_base_allocator_type =
        typename unwrap_blocked_allocator<typename Data::allocator_type>::type;
    using reverse_edge_allocator_type = std::conditional_t<
        reverse_edges_rebindable_v<Idx, graph_base_allocator_type>,
        graph_base_allocator_type,
        std::allocator<Idx>>;
    using reverse_edges_type = ReverseEdges<Idx, reverse_edge_allocator_type>;

    ///
    /// @brief Construct an empty graph of the desired size.
    ///
    /// @param num_nodes The number of nodes in the graph.
    /// @param max_degree The maximum degree of the graph.
    ///
    /// Implementation notes: Requires that the memory backing the dataset for this graph
    /// is default constructible.
    ///
    explicit SimpleGraphBase(size_t num_nodes, size_t max_degree)
        : data_{num_nodes, max_degree + 1}
        , max_degree_{lib::narrow<Idx>(max_degree)}
        , seq_counters_(num_nodes)
        , node_locks_(num_nodes) {
        reset();
    }

    // TODO: Constrain template approparitely.
    template <typename Allocator>
    explicit SimpleGraphBase(
        size_t num_nodes, size_t max_degree, const Allocator& allocator
    )
        : data_{num_nodes, max_degree + 1, allocator}
        , max_degree_{lib::narrow<Idx>(max_degree)}
        , seq_counters_(num_nodes)
        , node_locks_(num_nodes) {
        reset();
    }

    explicit SimpleGraphBase(data_type data)
        : data_{std::move(data)}
        , max_degree_{lib::narrow<Idx>(data_.dimensions() - 1)}
        , seq_counters_(data_.size())
        , node_locks_(data_.size()) {}

    std::span<const Idx> raw_row(Idx i) const { return data_.get_datum(i); }

    ///
    /// @brief Return the outward adjacency list for vertex ``i``.
    ///
    /// @param i The vertex to get the ID for.
    ///
    const_reference get_node(Idx i) const {
        // Get the raw data.
        std::span<const Idx> raw_data = data_.get_datum(i);
        Idx num_neighbors = relaxed_load(raw_data.front());
        // Clamp to max_degree to safely handle torn reads of the length field.
        num_neighbors = std::min(num_neighbors, max_degree_);

        // Maybe prefetch the rest of the adjacency list.
        size_t bytes = (1 + num_neighbors) * sizeof(Idx);
        if (bytes > lib::CACHELINE_BYTES) {
            lib::prefetch(std::as_bytes(raw_data).subspan(lib::CACHELINE_BYTES));
        }
        return AtomicSpan<const Idx>(raw_data.data() + 1, num_neighbors);
    }

    ///
    /// @brief Return whether or not the adjacency list has an edge from ``src`` to ``dst``.
    ///
    /// Complexity: Linear in the maximum degree.
    ///
    bool has_edge(Idx src, Idx dst) const {
        for (;;) {
            auto maybe_seq = seq_counters_[src].read_begin();
            if (!maybe_seq) {
                svs::detail::pause();
                continue;
            }
            const auto& list = get_node(src);
            bool found = (std::find(list.begin(), list.end(), dst) != list.end());
            if (seq_counters_[src].read_validate(*maybe_seq)) {
                return found;
            }
            svs::detail::pause();
        }
    }

    ///
    /// @brief Return the current out degree of vertex ``i``.
    ///
    size_t get_node_degree(Idx i) const { return relaxed_load(data_.get_datum(i).front()); }

    ///
    /// @brief Prefetch the adjacency list for node ``i`` into the L1 cache.
    ///
    void prefetch_node(Idx i) const { data_.prefetch(i); }

    ///
    /// @brief Remove all outgoing neighbors from node ``i``.
    ///
    /// *Note*: As an implementation detail, this method doesn't mutate the actual adjacency
    /// list. Instead, it simply sets the number of neighbors to zero.
    ///
    /// `O(1)` without reverse edges. With them, ``i`` is also removed from the in-list of
    /// each old neighbor, which costs the sum of their in-degrees.
    ///
    void clear_node(Idx i) {
        std::lock_guard lock{node_locks_[i]};
        replace_node_locked(i, std::span<const Idx>{});
    }

    ///
    /// @brief Remove all edges from the graph.
    ///
    void reset() {
        for (size_t i = 0; i < n_nodes(); ++i) {
            clear_node(i);
        }
    }

    ///
    /// @brief Replace the adjacency list for vertex ``i``.
    ///
    /// @param i The vertex whose adjacency list is being modified.
    /// @param new_neighbors The new adjacency list for vertex ``i``.
    ///
    /// Takes at most ``max_degree()`` elements from ``new_neighbors``. May silently drop
    /// any excess neighbors.
    ///
    /// **Preconditions:**
    ///
    /// * All elements of ``new_neighbors`` must be between 0 and ``n_nodes()``
    /// * All elements of ``new_neighbors`` must be unique.
    ///
    void replace_node(Idx i, const std::vector<Idx>& new_neighbors) {
        replace_node(i, std::span{new_neighbors.data(), new_neighbors.size()});
    }

    /// @copydoc replace_node(Idx,const std::vector<Idx>&)
    void replace_node(Idx i, std::span<const Idx> new_neighbors) {
        replace_node_impl(i, new_neighbors);
    }

    /// @copydoc replace_node(Idx,const std::vector<Idx>&)
    void replace_node(Idx i, AtomicSpan<const Idx> new_neighbors) {
        replace_node_impl(i, new_neighbors);
    }

    /// Hold across reading, pruning, and replacing one node's adjacency.
    /// Readers still use the seqlock; it becomes odd only during publication.
    [[nodiscard]] std::unique_lock<SpinLock> lock_node(Idx i) {
        return std::unique_lock<SpinLock>{node_locks_[i]};
    }

    /// Map each neighbor of ``i`` by ``f`` in place, without changing the reverse edges.
    template <typename F> void remap_node(Idx i, const F& f) {
        static_assert(
            std::is_nothrow_invocable_r_v<Idx, const F&, Idx>,
            "A throwing mapper would leave the sequence counter odd and readers spinning."
        );
        std::lock_guard lock{node_locks_[i]};
        std::span<Idx> raw_data = data_.get_datum(i);
        const Idx size = std::min(relaxed_load(raw_data[0]), max_degree_);
        auto seq = seq_counters_[i].begin_write();
        for (Idx j = 0; j < size; ++j) {
            relaxed_store(raw_data[1 + j], f(relaxed_load(raw_data[1 + j])));
        }
        seq_counters_[i].end_write(seq);
    }

    /// Replace under an already-held source lock, without acquiring it twice.
    ///
    /// `eligible` is checked for each new neighbor after its reverse edge is recorded,
    /// and a rejected neighbor is dropped. A consolidation of that neighbor then either
    /// finds `i` in its reverse edges, or this check sees the deletion. The default
    /// accepts all neighbors.
    template <typename Eligible = lib::ReturnsTrueType>
    void replace_node(
        Idx i,
        std::span<const Idx> new_neighbors,
        [[maybe_unused]] const std::unique_lock<SpinLock>& lock,
        const Eligible& eligible = {}
    ) {
        assert(lock.owns_lock() && lock.mutex() == &node_locks_[i]);
        replace_node_locked(i, new_neighbors, eligible);
    }

    /// Attempt to publish `new_neighbors` for `i` under its source `lock`. If `eligible`
    /// rejects a new neighbor after its reverse edge is recorded, return false with the
    /// original forward and reverse edges intact so consolidation can retry the walk.
    template <typename Eligible>
    [[nodiscard]] bool try_replace_node(
        Idx i,
        std::span<const Idx> new_neighbors,
        [[maybe_unused]] const std::unique_lock<SpinLock>& lock,
        const Eligible& eligible
    ) {
        assert(lock.owns_lock() && lock.mutex() == &node_locks_[i]);
        return replace_node_locked(i, new_neighbors, eligible, OnRejection::KeepOriginal);
    }

    ///
    /// @brief Add an edge from vertex ``src`` to vertex ``dst``.
    ///
    /// @param src The source vertex.
    /// @param dst The destination vertex.
    ///
    /// @returns The number of out neighbors of ``src`` after ``dst`` is inserted.
    ///
    /// The adjacency list of ``src`` will be left unchanged if:
    /// * ``src == dst`` (no self assignment)
    /// * ``get_node_degree(src) == max_degree()`` (adjacency list is already full)
    /// * ``dst`` is already an out-neighbor of ``src``.
    ///
    AddEdgeResult add_edge(Idx src, Idx dst) {
        return add_edge(src, dst, [](Idx) { return true; });
    }

    // The eligibility check and publication share the source lock with deletion.
    // dst is the data-ready Pending insertion for which this backlink is built.
    template <typename Eligible>
    AddEdgeResult add_edge(Idx src, Idx dst, const Eligible& eligible) {
        // Don't assign a node as its own neighbor.
        if (src == dst) {
            return AddEdgeResult::AlreadyExists;
        }

        if constexpr (checkbounds_v) {
            if (dst >= n_nodes()) {
                throw ANNEXCEPTION(
                    "Trying to assign an edge to node {} when the number of nodes in the "
                    "graph is {}!",
                    dst,
                    n_nodes()
                );
            }
        }

        // Acquire lock — all reads and writes under the lock to prevent
        // concurrent writers from seeing stale state.
        std::lock_guard lock{node_locks_[src]};
        if (!eligible(src)) {
            return AddEdgeResult::Rejected;
        }

        // Check if there's room for the new node.
        std::span<Idx> raw_data = data_.get_datum(src);
        Idx current_size = raw_data.front();
        if (current_size == max_degree_) {
            return AddEdgeResult::Full;
        }

        // At this point, we know there is room.
        // Next, we need to find the position where we will insert the new edge.
        // We fuse this with redundant edge insertion detection since the insertion
        // position will also tell us where the edge would already exist.
        Idx new_size = current_size + 1;
        value_type adjacency_list = raw_data.subspan(1, new_size);

        auto begin = adjacency_list.begin();
        auto end = adjacency_list.end();

        // TODO: Replace with binary search eventually.
        // Blocking issue: legacy loaded graphs need validation of the sorted adjacency
        // lists.
        auto it = std::find(begin, end - 1, dst);
        // auto it = std::lower_bound(begin, end - 1, dst);
        if (it != end - 1 && (*it == dst)) {
            return AddEdgeResult::AlreadyExists;
        }

        // Recorded before the edge is visible, so R(dst) never misses it.
        if (reverse_edges_) {
            reverse_edges_->record(src, dst);
        }

        auto seq = seq_counters_[src].begin_write();

        // Insert at the new location using atomic stores.
        for (auto dst_it = end - 1, src_it = end - 2; dst_it != it; --dst_it, --src_it) {
            relaxed_store(*dst_it, *src_it);
        }
        relaxed_store(*it, dst);

        // Update the number of neighbors.
        relaxed_store(raw_data.front(), new_size);

        seq_counters_[src].end_write(seq);
        return AddEdgeResult::Added;
    }

    /// Return the maximum out-degree this graph is capable of containing.
    size_t max_degree() const { return max_degree_; }
    /// Return the number of vertices currently in the graph.
    size_t n_nodes() const { return data_.size(); }

    /// Return the maximum number of vertices this graph can hold without
    /// reallocating any of its underlying storage.
    size_t capacity() const {
        return std::min({data_.capacity(), seq_counters_.capacity(), node_locks_.capacity()}
        );
    }

    const data_type& get_data() const { return data_; }
    data_type& get_data() { return data_; }

    // Resizeable API
    /// Before a shrink, the caller removes every edge from or to the dropped rows, or turns
    /// recording off and fixes the reverse edges itself.
    void unsafe_resize(size_t new_size) {
        const size_t old_size = n_nodes();
        data_.resize(new_size);
        seq_counters_.resize(new_size);
        node_locks_.resize(new_size);
        if (reverse_edges_) {
            reverse_edges_->resize(new_size);
        }
        // A new row may hold garbage or an old list from before a shrink. clear_node()
        // reads the old list to update the reverse edges, so every new row starts empty.
        for (size_t i = old_size; i < new_size; ++i) {
            relaxed_store(data_.get_datum(i).front(), 0);
        }
    }
    void add_node() { unsafe_resize(n_nodes() + 1); }

    /// @brief Access the per-node sequence lock counters for concurrent read validation.
    const SeqLockArray& seq_counters() const { return seq_counters_; }

    ///
    /// @brief Enable maintenance of the per-node reverse-edge (in-neighbor) index.
    ///
    /// Off by default (null): every graph mutator hook is then a single null check, and
    /// the static index / compaction scratch graphs pay nothing. Enabled only by the
    /// dynamic index.
    ///
    void enable_reverse_edges() {
        reverse_edges_ =
            std::make_unique<reverse_edges_type>(n_nodes(), reverse_edge_allocator_());
    }

    reverse_edges_type* reverse_edges() { return reverse_edges_.get(); }
    const reverse_edges_type* reverse_edges() const { return reverse_edges_.get(); }

    ///
    /// @brief Rebuild the reverse-edge index from the current (quiescent) graph.
    ///
    /// Re-derives the full in-neighbor list of every node.
    ///
    template <threads::ThreadPool Pool> void rebuild_reverse_edges(Pool& threadpool) {
        if (!reverse_edges_) {
            return;
        }
        reverse_edges_->reset();
        threads::parallel_for(
            threadpool,
            threads::StaticPartition{threads::UnitRange<size_t>{0, n_nodes()}},
            [&](const auto& is, uint64_t /*tid*/) {
                for (auto src : is) {
                    for (auto dst : get_node(lib::narrow_cast<Idx>(src))) {
                        reverse_edges_->record(
                            lib::narrow_cast<Idx>(src), lib::narrow_cast<Idx>(dst)
                        );
                    }
                }
            }
        );
    }

    ///// Saving
    static constexpr lib::Version save_version = serializer_type::save_version;
    static constexpr std::string_view serialization_schema =
        serializer_type::serialization_schema;

    lib::SaveTable metadata() const { return serializer_type::metadata(*this); }

    template <class FileName>
    lib::SaveTable metadata(const FileName& filename, const lib::UUID& uuid) const {
        return serializer_type::metadata(*this, filename, uuid);
    }

    lib::SaveTable save(const lib::SaveContext& ctx) const {
        return serializer_type::save(*this, ctx);
    }

    void save(std::ostream& os) const { serializer_type::save(*this, os); }

  protected:
    template <lib::LazyInvocable<data_type> F, typename... Args>
    static lib::lazy_result_t<F, data_type>
    load(const lib::LoadTable& table, const F& lazy, Args&&... args) {
        return serializer_type::load(table, lazy, std::forward<Args>(args)...);
    }

    template <lib::LazyInvocable<data_type> F, typename... AllocArgs>
    static lib::lazy_result_t<F, data_type> load(
        const lib::ContextFreeLoadTable& table,
        const F& lazy,
        std::istream& is,
        AllocArgs&&... alloc_args
    ) {
        return serializer_type::load(
            table, lazy, is, std::forward<AllocArgs>(alloc_args)...
        );
    }

  private:
    // Adjacency-slot element access. Every slot is read by lock-free searches while writers
    // mutate it, so all accesses go through `std::atomic_ref` with relaxed ordering: the
    // per-node sequence-lock counters, not these individual accesses, establish the
    // ordering that makes a read consistent. Relaxed atomics compile to plain loads and
    // stores on the platforms SVS targets, so this costs nothing at runtime -- it only
    // removes the data race that would otherwise make the program ill-formed.
    //
    // `SVS_CONCURRENT_UNSAFE_PLAIN_GRAPH_ACCESS` degrades these to plain accesses. It
    // exists solely as a ThreadSanitizer negative control (see `tests/CMakeLists.txt`): a
    // clean TSan run over this graph only means something if the *same* run reports races
    // once the atomics are taken away. Never define it in a real build.
    static Idx relaxed_load(const Idx& slot) {
#if defined(SVS_CONCURRENT_UNSAFE_PLAIN_GRAPH_ACCESS)
        return slot;
#else
        return std::atomic_ref<Idx>(const_cast<Idx&>(slot)).load(std::memory_order_relaxed);
#endif
    }

    static void relaxed_store(Idx& slot, Idx value) {
#if defined(SVS_CONCURRENT_UNSAFE_PLAIN_GRAPH_ACCESS)
        slot = value;
#else
        std::atomic_ref<Idx>(slot).store(value, std::memory_order_relaxed);
#endif
    }

    template <typename Span> void replace_node_impl(Idx i, const Span& new_neighbors) {
        std::lock_guard lock{node_locks_[i]};
        replace_node_locked(i, new_neighbors);
    }

    // If a proposed neigbore was deleted during publication:
    // 1. Insertion simply drop it.
    // 2. Consolidation have to keep it and retry,
    //    overwise the only navaigation node to a graph region may be lost
    enum class OnRejection { KeepEligible, KeepOriginal };

    template <typename Span, typename Eligible = lib::ReturnsTrueType>
    bool replace_node_locked(
        Idx i,
        const Span& new_neighbors,
        const Eligible& eligible = {},
        OnRejection on_rejection = OnRejection::KeepEligible
    ) {
        std::span<Idx> raw_data = data_.get_datum(i);

        // Clamp the number of elements to copy to the maximum out degree to correctly
        // handle the case where the caller passes in too many neighbors.
        Idx elements_to_copy =
            std::min(max_degree_, lib::narrow_cast<Idx>(new_neighbors.size()));
        auto publish = [&](const auto& list, Idx size) {
            auto seq = seq_counters_[i].begin_write();
            for (Idx j = 0; j < size; ++j) {
                relaxed_store(raw_data[1 + j], list[j]);
            }
            relaxed_store(raw_data[0], size);
            seq_counters_[i].end_write(seq);
        };

        // R stays exact: a pair (i, dst) changes only in a writer of i, under the lock of
        // i. A new edge is recorded before the publish, so R(dst) never misses it. A
        // dropped edge is removed before the publish too, so a consolidation of dst can
        // free dst while the old list still points at it. This is safe: only compaction
        // reuses a freed slot, and it waits for this writer.
        if (reverse_edges_ && reverse_edges_->recording()) {
            Idx old_size = relaxed_load(raw_data[0]);
            old_size = std::min(old_size, max_degree_);

            auto in_old = [&](Idx v) {
                for (Idx j = 0; j < old_size; ++j) {
                    if (relaxed_load(raw_data[1 + j]) == v) {
                        return true;
                    }
                }
                return false;
            };
            auto in_new = [&](Idx v) {
                for (Idx k = 0; k < elements_to_copy; ++k) {
                    if (new_neighbors[k] == v) {
                        return true;
                    }
                }
                return false;
            };

            // Until publication, only the new reverse entries are provisional. Undo them
            // if eligibility or allocation prevents this replacement from completing.
            Idx recorded_end = 0;
            auto rollback = lib::make_dismissable_scope_guard([&]() noexcept {
                for (Idx k = 0; k < recorded_end; ++k) {
                    Idx dst = new_neighbors[k];
                    if (!in_old(dst)) {
                        reverse_edges_->remove(i, dst);
                    }
                }
            });

            bool rejected = false;
            for (Idx k = 0; k < elements_to_copy; ++k) {
                Idx dst = new_neighbors[k];
                if (in_old(dst))
                    continue;

                reverse_edges_->record(i, dst);
                recorded_end = k + 1;
                // The check must come after record(): see replace_node().
                if (!rejected && !eligible(dst)) {
                    if (on_rejection == OnRejection::KeepOriginal) {
                        return false;
                    }
                    rejected = true;
                }
            }

            std::vector<Idx> kept{};
            if (rejected) {
                kept.reserve(elements_to_copy);
                for (Idx k = 0; k < elements_to_copy; ++k) {
                    Idx dst = new_neighbors[k];
                    if (in_old(dst) || eligible(dst)) {
                        kept.push_back(dst);
                    } else {
                        reverse_edges_->remove(i, dst);
                    }
                }
            }
            rollback.dismiss();

            for (Idx j = 0; j < old_size; ++j) {
                Idx dst = relaxed_load(raw_data[1 + j]);
                if (!in_new(dst)) {
                    reverse_edges_->remove(i, dst);
                }
            }
            if (rejected) {
                publish(kept, lib::narrow_cast<Idx>(kept.size()));
                return true;
            }
        }

        publish(new_neighbors, elements_to_copy);
        return true;
    }

    // Recover the graph's base allocator instance for the reverse-edge index, unwrapping
    // the Blocked<> layer (Blocked derives from its base allocator) when present.
    reverse_edge_allocator_type reverse_edge_allocator_() const {
        if constexpr (!std::is_same_v<
                          reverse_edge_allocator_type,
                          graph_base_allocator_type>) {
            return reverse_edge_allocator_type{};
        } else if constexpr (data::is_blocked_v<typename Data::allocator_type>) {
            return reverse_edge_allocator_type(
                static_cast<const typename Data::allocator_type::allocator_type&>(
                    data_.get_allocator()
                )
            );
        } else {
            return reverse_edge_allocator_type(data_.get_allocator());
        }
    }

  protected:
    data_type data_;
    Idx max_degree_;
    SeqLockArray seq_counters_;
    // Grow-stable: a concurrent add_points Phase 3 backprop locks node_locks_[other]
    // lock-free while another add grows the array; segmented storage keeps existing
    // locks at stable addresses. See svs/lib/segmented_vector.h.
    lib::SegmentedVector<SpinLock> node_locks_;
    // Per-node in-neighbor index. Null (disabled) unless the owning index enables it.
    std::unique_ptr<reverse_edges_type> reverse_edges_ = nullptr;
};

/////
///// Concrete implementations.
/////

///
/// @brief Simple graph representation.
///
/// @tparam Idx The integer type used to encode vertices in this graph.
///
/// This data structure represents a graph using a single large allocation and a set maximum
/// degree. Accessing adjacency lists takes `O(1)` time. Only out-bound edges are stored.
///
template <std::unsigned_integral Idx, typename Alloc = HugepageAllocator<Idx>>
class SimpleGraph : public SimpleGraphBase<Idx, data::SimpleData<Idx, Dynamic, Alloc>> {
  public:
    using parent_type = SimpleGraphBase<Idx, data::SimpleData<Idx, Dynamic, Alloc>>;
    using data_type = typename parent_type::data_type;
    using allocator_type = Alloc;
    using parent_type::get_data;

    ///
    /// @brief Construct a new empty graph.
    ///
    /// @param num_nodes The number of nodes in the graph.
    /// @param max_degree The maximum allowable degree in the graph.
    ///
    explicit SimpleGraph(size_t num_nodes, size_t max_degree)
        : parent_type{num_nodes, max_degree} {}

    explicit SimpleGraph(size_t num_nodes, size_t max_degree, const Alloc& allocator)
        : parent_type{num_nodes, max_degree, allocator} {}

    explicit SimpleGraph(data_type data)
        : parent_type{std::move(data)} {}

    explicit SimpleGraph(parent_type&& parent)
        : parent_type(std::move(parent)) {}

    ///// Loading
    static constexpr SimpleGraph
    load(const lib::LoadTable& table, const Alloc& allocator = {}) {
        auto lazy = lib::Lazy([](data_type data) { return SimpleGraph(std::move(data)); });
        return parent_type::load(table, lazy, allocator);
    }

    template <typename... AllocArgs>
    static constexpr SimpleGraph load(
        const lib::ContextFreeLoadTable& table, std::istream& is, AllocArgs&&... alloc_args
    ) {
        auto lazy = lib::Lazy([](data_type data) { return SimpleGraph(std::move(data)); });
        return parent_type::load(table, lazy, is, std::forward<AllocArgs>(alloc_args)...);
    }

    static constexpr SimpleGraph
    load(const std::filesystem::path& path, const Alloc& allocator = {}) {
        if (data::detail::is_likely_reload(path)) {
            return lib::load_from_disk<SimpleGraph>(path, allocator);
        } else {
            return SimpleGraph(data_type::load(path, allocator));
        }
    }

    template <typename... AllocArgs>
    static constexpr SimpleGraph load(std::istream& is, AllocArgs&&... alloc_args) {
        return lib::load_from_stream<SimpleGraph>(
            is, std::forward<AllocArgs>(alloc_args)...
        );
    }
};

template <typename Idx, typename A1, typename A2>
bool operator==(const SimpleGraph<Idx, A1>& x, const SimpleGraph<Idx, A2>& y) {
    return svs::graphs::graphs_equal(x, y);
}

template <std::unsigned_integral Idx, typename Alloc = HugepageAllocator<Idx>>
class SimpleBlockedGraph
    : public SimpleGraphBase<Idx, SegmentedBlockedData<Idx, Dynamic, Alloc>> {
  public:
    using parent_type = SimpleGraphBase<Idx, SegmentedBlockedData<Idx, Dynamic, Alloc>>;
    using data_type = typename parent_type::data_type;
    using allocator_type = typename data_type::allocator_type;

    // Constructors
    SimpleBlockedGraph(size_t num_nodes, size_t max_degree)
        : parent_type{num_nodes, max_degree} {}

    SimpleBlockedGraph(size_t num_nodes, size_t max_degree, const allocator_type& allocator)
        : parent_type{num_nodes, max_degree, allocator} {}

    explicit SimpleBlockedGraph(data_type data)
        : parent_type{std::move(data)} {}

    explicit SimpleBlockedGraph(parent_type&& parent)
        : parent_type(std::move(parent)) {}

    ///// Loading
    static constexpr SimpleBlockedGraph
    load(const lib::LoadTable& table, const allocator_type& allocator = {}) {
        auto lazy =
            lib::Lazy([](data_type data) { return SimpleBlockedGraph(std::move(data)); });
        return parent_type::load(table, lazy, allocator);
    }

    static constexpr SimpleBlockedGraph load(
        const lib::ContextFreeLoadTable& table,
        std::istream& is,
        const allocator_type& allocator = {}
    ) {
        auto lazy =
            lib::Lazy([](data_type data) { return SimpleBlockedGraph(std::move(data)); });
        return parent_type::load(table, lazy, is, allocator);
    }

    static constexpr SimpleBlockedGraph
    load(const std::filesystem::path& path, const allocator_type& allocator = {}) {
        if (data::detail::is_likely_reload(path)) {
            return lib::load_from_disk<SimpleBlockedGraph>(path, allocator);
        } else {
            return SimpleBlockedGraph(data_type::load(path, allocator));
        }
    }

    static constexpr SimpleBlockedGraph
    load(std::istream& is, const allocator_type& allocator = {}) {
        return lib::load_from_stream<SimpleBlockedGraph>(is, allocator);
    }
};

} // namespace svs::index::vamana::concurrent::graphs
