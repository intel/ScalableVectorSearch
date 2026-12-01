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

#include "svs/concepts/distance.h"
#include "svs/concepts/vector_set.h"
#include "svs/core/distance/gem.h"
#include "svs/core/distance/gem_router.h"

// stl
#include <algorithm>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

namespace svs::distance {

/// Direct-mapped, lock-free cache of distances keyed on an unordered pair of addresses.
/// A lookup returns a value only when both addresses match those stored; a null address
/// never hits and is never stored.
class PairDistanceCache {
  public:
    /// Expected number of distinct pairs one graph build solves per document.
    static constexpr size_t kPairsPerDoc = 1000;
    /// Largest table `for_documents` builds: 2^27 slots of 24 bytes, 3 GiB.
    static constexpr size_t kMaxSlots = size_t{1} << 27;

    /// Table of `slots` rounded up to a power of two, at least one slot, all empty.
    explicit PairDistanceCache(size_t slots)
        : mask_{std::bit_ceil(std::max<size_t>(slots, 1)) - 1}
        , slots_{std::make_unique<Slot[]>(mask_ + 1)} {}

    /// Table size for a build over `num_documents` documents: `num_documents *
    /// kPairsPerDoc` rounded up to a power of two, at most `kMaxSlots`.
    static constexpr size_t slots_for_documents(size_t num_documents) {
        if (num_documents > kMaxSlots / kPairsPerDoc) {
            return kMaxSlots;
        }
        return std::min(
            std::bit_ceil(std::max<size_t>(num_documents * kPairsPerDoc, 1)), kMaxSlots
        );
    }

    static std::shared_ptr<PairDistanceCache> for_documents(size_t num_documents) {
        return std::make_shared<PairDistanceCache>(slots_for_documents(num_documents));
    }

    size_t size() const { return mask_ + 1; }

    /// The value last inserted for {a, b} in either order, if its slot still holds it.
    std::optional<float> find(const void* a, const void* b) const {
        auto [lo, hi] = ordered(a, b);
        if (lo == 0) {
            return std::nullopt;
        }
        const Slot& slot = slots_[index_of(lo, hi)];
        uint64_t before = slot.state.load(std::memory_order_acquire);
        if (writing(before)) {
            return std::nullopt;
        }
        uintptr_t stored_lo = slot.lo.load(std::memory_order_relaxed);
        uintptr_t stored_hi = slot.hi.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        // Unchanged state means no insert overlapped the key loads (seqlock), so key and
        // value come from one insert; a false match needs 2^31 inserts here meanwhile.
        if (slot.state.load(std::memory_order_relaxed) != before || stored_lo != lo ||
            stored_hi != hi) {
            return std::nullopt;
        }
        auto bits = static_cast<uint32_t>(before);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    /// Never waits: an insert that finds its slot mid-write by another thread is dropped.
    void insert(const void* a, const void* b, float value) {
        auto [lo, hi] = ordered(a, b);
        if (lo == 0) {
            return;
        }
        Slot& slot = slots_[index_of(lo, hi)];
        uint64_t state = slot.state.load(std::memory_order_relaxed);
        if (writing(state) || !slot.state.compare_exchange_strong(
                                  state, state + kSeqStep, std::memory_order_relaxed
                              )) {
            return;
        }
        std::atomic_thread_fence(std::memory_order_release);
        slot.lo.store(lo, std::memory_order_relaxed);
        slot.hi.store(hi, std::memory_order_relaxed);
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        uint64_t seq = (state >> 32) + 2;
        slot.state.store((seq << 32) | bits, std::memory_order_release);
    }

  private:
    // state is (sequence << 32) | value bits, and an odd sequence marks an insert in
    // progress. All-zero is empty: lo == 0 never matches, so value-init suffices.
    struct Slot {
        std::atomic<uint64_t> state;
        std::atomic<uintptr_t> lo;
        std::atomic<uintptr_t> hi;
    };
    static_assert(sizeof(Slot) == 24, "kMaxSlots' 3 GiB cap assumes 24-byte slots");
    static constexpr uint64_t kSeqStep = uint64_t{1} << 32;

    static bool writing(uint64_t state) { return ((state >> 32) & 1) != 0; }

    static std::pair<uintptr_t, uintptr_t> ordered(const void* a, const void* b) {
        auto ua = reinterpret_cast<uintptr_t>(a);
        auto ub = reinterpret_cast<uintptr_t>(b);
        return ua < ub ? std::pair{ua, ub} : std::pair{ub, ua};
    }

    size_t index_of(uintptr_t lo, uintptr_t hi) const {
        uint64_t h = (static_cast<uint64_t>(lo) ^
                      (static_cast<uint64_t>(hi) * 0x9E3779B97F4A7C15ULL)) *
                     0xBF58476D1CE4E5B9ULL;
        return static_cast<size_t>(h ^ (h >> 31)) & mask_;
    }

    size_t mask_;
    std::unique_ptr<Slot[]> slots_;
};

/// `QEmd` behind a `PairDistanceCache`, for one static graph build. Keys on each
/// document's token address, so every argument must be a view into one dataset that is
/// neither changed nor freed while this object or a copy of it is in use. Returns
/// `QEmd::compute` of the address-ordered pair, whether or not it hits.
class PairCachedQEmd {
  public:
    using compare = compare_t<QEmd>;
    static constexpr bool implicit_broadcast = implicitly_broadcastable<QEmd>();

    PairCachedQEmd(QEmd inner, std::shared_ptr<PairDistanceCache> cache)
        : inner_{std::move(inner)}
        , cache_{std::move(cache)} {}

    const QEmd& inner() const { return inner_; }
    const std::shared_ptr<const GemRouter>& router() const { return inner_.router(); }
    compare comparator() const { return distance::comparator(inner_); }

    template <svs::data::ContiguousVectorSet Sa, svs::data::ContiguousVectorSet Sb>
        requires std::unsigned_integral<typename Sa::element_type> &&
                 std::unsigned_integral<typename Sb::element_type>
    float compute(const Sa& a, const Sb& b) const {
        // An empty document's data() is the next document's address, so it never keys.
        if (a.cardinality() == 0 || b.cardinality() == 0) {
            return inner_.compute(a, b);
        }
        const void* pa = a.data();
        const void* pb = b.data();
#ifdef SVS_GEM_QEMD_COUNT
        gem_detail::qemd_counters.pair_cache_lookups.fetch_add(
            1, std::memory_order_relaxed
        );
#endif
        if (auto hit = cache_->find(pa, pb)) {
#ifdef SVS_GEM_QEMD_COUNT
            gem_detail::qemd_counters.pair_cache_hits.fetch_add(
                1, std::memory_order_relaxed
            );
#endif
            return *hit;
        }
        // The solve is not bit-symmetric, so a miss solves in address order: a later hit
        // for the swapped pair then returns exactly what its own miss would have.
        float value =
            std::less<const void*>{}(pb, pa) ? inner_.compute(b, a) : inner_.compute(a, b);
        cache_->insert(pa, pb, value);
        return value;
    }

    template <typename A, typename B>
        requires HasTwoArgLowerBound<QEmd, A, B>
    float lower_bound(const A& a, const B& b) const {
        return inner_.lower_bound(a, b);
    }

    template <typename A>
        requires ShouldFix<QEmd, A>
    void fix_argument(A a) {
        distance::maybe_fix_argument(inner_, a);
    }

#ifdef SVS_GEM_QEMD_COUNT
    template <typename A, typename B>
    void count_candidate(const A& a, const B& b, bool window_full, float worst) const {
        inner_.count_candidate(a, b, window_full, worst);
    }

    template <typename A, typename B>
    void count_prune_candidate(
        const A& a, const B& b, float pruned_t, float candidate_distance
    ) const {
        inner_.count_prune_candidate(a, b, pruned_t, candidate_distance);
    }

    static void record_prune_solve_ns(uint64_t ns) { QEmd::record_prune_solve_ns(ns); }
#endif

  private:
    QEmd inner_;
    std::shared_ptr<PairDistanceCache> cache_;
};

inline constexpr bool operator==(const PairCachedQEmd&, const PairCachedQEmd&) {
    return true;
}

} // namespace svs::distance
