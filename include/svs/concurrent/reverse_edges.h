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

#include "svs/concurrent/spinlock.h"
#include "svs/lib/segmented_vector.h"

// external
#include "tsl/robin_set.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <concepts>
#include <memory>
#include <mutex>
#include <vector>

namespace svs::index::vamana::concurrent::graphs {

///
/// @brief Per-node index of in-neighbors: `R(n)` is the list of nodes that point at `n`.
///
/// Stored as one `std::vector<Idx>` per node, indexed by node id in a grow-stable
/// `SegmentedVector`, with a per-node `SpinLock`. Every operation touches only the target
/// node's list under its own lock.
///
/// `R(n)` holds exactly the in-neighbors of `n` while no writer runs, each once and in no
/// particular order. A new edge is recorded before it is published. A dropped edge is
/// removed just before the new list is published. Consolidation reads `R(d)` to find who
/// points at a deleted node. Compaction updates it for the moved nodes.
///
template <std::unsigned_integral Idx, typename Alloc = std::allocator<Idx>>
class ReverseEdges {
  public:
    /// Per-node in-neighbor list, allocated through `Alloc` (rebound to `Idx`).
    using idx_allocator = typename std::allocator_traits<Alloc>::template rebind_alloc<Idx>;
    using list_type = std::vector<Idx, idx_allocator>;

  private:
    // Element allocators for the two segmented directories: one holds the per-node
    // `list_type` control blocks, the other the per-node `SpinLock`s.
    using list_dir_allocator =
        typename std::allocator_traits<Alloc>::template rebind_alloc<list_type>;
    using lock_dir_allocator =
        typename std::allocator_traits<Alloc>::template rebind_alloc<SpinLock>;

  public:
    explicit ReverseEdges(size_t num_nodes, const Alloc& alloc = Alloc{})
        : idx_alloc_(alloc)
        , lists_(num_nodes, list_type(idx_alloc_), list_dir_allocator(alloc))
        , locks_(num_nodes, lock_dir_allocator(alloc)) {}

    void resize(size_t new_size) {
        // New per-node lists carry the allocator via the prototype (copy-constructed into
        // each new slot, propagating the allocator through the vector's copy ctor).
        lists_.resize(new_size, list_type(idx_alloc_));
        locks_.resize(new_size);
    }

    void set_recording(bool on) { recording_.store(on, std::memory_order_release); }
    bool recording() const { return recording_.load(std::memory_order_acquire); }

    void record(Idx m, Idx n) {
        if (!recording_.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard lock{locks_[n]};
        auto& list = lists_[n];
        list.push_back(m);
    }

    void remove(Idx m, Idx n) {
        std::lock_guard lock{locks_[n]};
        auto& list = lists_[n];
        auto it = std::find(list.begin(), list.end(), m);
        if (it != list.end()) {
            *it = list.back();
            list.pop_back();
        }
    }

    template <typename Set, typename Deleted>
    void collect(Idx n, Set& out, const Deleted& is_deleted) const {
        std::lock_guard lock{locks_[n]};
        for (auto m : lists_[n]) {
            if (!is_deleted(m)) {
                out.insert(m);
            }
        }
    }

    /// Save an existing parent -> child edge for allocation-free backtracking.
    /// The caller serializes rollbacks and keeps the parent row frozen until
    /// rollback_parent(child). Removing other edges leaves the first entry intact.
    void set_rollback_parent(Idx child, Idx parent) noexcept {
        std::lock_guard lock{locks_[child]};
        auto& list = lists_[child];
        auto it = std::find(list.begin(), list.end(), parent);
        assert(it != list.end());
        std::iter_swap(list.begin(), it);
    }

    /// Return the parent saved by set_rollback_parent while its edge is protected.
    Idx rollback_parent(Idx child) const noexcept {
        std::lock_guard lock{locks_[child]};
        return lists_[child].front();
    }

    // Used by compaction while `recording` is off: they change R directly.

    /// Set R(to) to R(from), with each entry mapped by `new_id_of`.
    template <typename F> void copy_mapped(Idx from, Idx to, const F& new_id_of) {
        list_type list(idx_alloc_);
        {
            std::lock_guard lock{locks_[from]};
            list.reserve(lists_[from].size());
            for (auto m : lists_[from]) {
                list.push_back(new_id_of(m));
            }
        }
        std::lock_guard lock{locks_[to]};
        lists_[to].swap(list);
    }

    /// Map each entry of R(n) by `new_id_of`.
    template <typename F> void remap(Idx n, const F& new_id_of) {
        std::lock_guard lock{locks_[n]};
        for (auto& m : lists_[n]) {
            m = new_id_of(m);
        }
    }

    void reset_node(Idx n) {
        std::lock_guard lock{locks_[n]};
        list_type empty(idx_alloc_);
        lists_[n].swap(empty);
    }

    void reset() {
        for (size_t i = 0, imax = lists_.size(); i < imax; ++i) {
            reset_node(i);
        }
    }

    ///
    /// @brief Bytes allocated by the reverse-edge index.
    ///
    size_t memory_bytes() const {
        size_t elems = 0;
        for (size_t i = 0, imax = lists_.size(); i < imax; ++i) {
            std::lock_guard lock{locks_[i]};
            elems += lists_[i].capacity();
        }
        return lists_.capacity() * sizeof(list_type) +
               locks_.capacity() * sizeof(SpinLock) + elems * sizeof(Idx);
    }

  private:
    // Declared before lists_: the constructor's lists_ initializer reads idx_alloc_.
    idx_allocator idx_alloc_;
    lib::SegmentedVector<list_type, list_dir_allocator> lists_;
    mutable lib::SegmentedVector<SpinLock, lock_dir_allocator> locks_;
    std::atomic<bool> recording_{true};
};

} // namespace svs::index::vamana::concurrent::graphs
