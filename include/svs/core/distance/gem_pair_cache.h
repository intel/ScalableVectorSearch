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
#include "svs/core/distance/qemd_account.h"
#include "svs/lib/exception.h"

// stl
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

namespace svs::distance {

/// Lock-free, `kWays`-way set-associative cache of distances keyed on an unordered pair of
/// addresses. A lookup returns a value only when both addresses match those stored; a null
/// address never hits and is never stored. A full bucket replaces a slot that has not hit
/// since the bucket's last sweep (CLOCK-style), so pairs that keep hitting stay cached.
class PairDistanceCache {
  public:
    /// Expected number of distinct pairs one graph build solves per document.
    static constexpr size_t kPairsPerDoc = 1000;
    static constexpr size_t kWays = 8;
    static constexpr size_t kBytesPerSlot = 24;
    /// Memory `for_documents` may use unless the caller passes a budget: 8 GiB.
    static constexpr size_t kDefaultBudgetBytes = size_t{8} << 30;

    /// Table of `slots` rounded down to whole buckets, at least one bucket, all empty.
    explicit PairDistanceCache(size_t slots)
        : num_buckets_{std::max<size_t>(slots / kWays, 1)}
        , buckets_{std::make_unique<Bucket[]>(num_buckets_)} {}

    /// Table size for a build over `num_documents` documents: `num_documents *
    /// kPairsPerDoc` slots, at most what fits in `budget_bytes`, rounded down to whole
    /// buckets and at least one bucket.
    static constexpr size_t
    slots_for_documents(size_t num_documents, size_t budget_bytes = kDefaultBudgetBytes) {
        size_t budget_slots = budget_bytes / kBytesPerSlot;
        size_t wanted = num_documents > budget_slots / kPairsPerDoc
                            ? budget_slots
                            : num_documents * kPairsPerDoc;
        return std::max(wanted / kWays * kWays, kWays);
    }

    /// `slots_for_documents` per document; 0 for no documents.
    static constexpr double
    slots_per_document(size_t num_documents, size_t budget_bytes = kDefaultBudgetBytes) {
        return num_documents == 0
                   ? 0.0
                   : static_cast<double>(slots_for_documents(num_documents, budget_bytes)) /
                         static_cast<double>(num_documents);
    }

    /// Hit rate a graph build is expected to reach with `slots_per_doc` slots per document
    /// over `num_documents` documents, in [0, 1]; 0 for a NaN `slots_per_doc`. Calibrated
    /// on MS MARCO passage builds (R 24, L 80, s 0.1) only; other text or settings may
    /// differ.
    static double predicted_hit_rate(double slots_per_doc, size_t num_documents) {
        if (std::isnan(slots_per_doc)) {
            return 0.0;
        }
        double x = std::clamp(std::log2(std::max(slots_per_doc, 1.0)), 0.0, kFitPeakLog2);
        double y = std::log10(static_cast<double>(std::max<size_t>(num_documents, 1)));
        return std::clamp(kFitA + kFitB * x + kFitC * x * x + kFitD * y, 0.0, 1.0);
    }

    /// Smallest slots per document at which `predicted_hit_rate` reaches `hit_rate` for
    /// `num_documents` documents; +infinity if it never does, also for a NaN `hit_rate`.
    static double slots_per_doc_for_hit_rate(double hit_rate, size_t num_documents) {
        // The prediction is clamped to [0, 1]; +infinity would also break the root below.
        if (std::isnan(hit_rate) || hit_rate > 1.0) {
            return std::numeric_limits<double>::infinity();
        }
        if (hit_rate <= predicted_hit_rate(1.0, num_documents)) {
            return 1.0;
        }
        double y = std::log10(static_cast<double>(std::max<size_t>(num_documents, 1)));
        double constant = kFitA + kFitD * y - hit_rate;
        double discriminant = kFitB * kFitB - 4.0 * kFitC * constant;
        if (!(discriminant >= 0.0)) {
            return std::numeric_limits<double>::infinity();
        }
        // kFitC < 0, so this root is the rising branch below the peak.
        double x = (-kFitB + std::sqrt(discriminant)) / (2.0 * kFitC);
        return std::exp2(std::max(x, 0.0));
    }

    /// Smallest budget `for_documents` accepts: one bucket.
    static constexpr size_t kMinBudgetBytes = kWays * kBytesPerSlot;

    /// Throws if `budget_bytes` cannot hold one bucket.
    static std::shared_ptr<PairDistanceCache>
    for_documents(size_t num_documents, size_t budget_bytes = kDefaultBudgetBytes) {
        if (budget_bytes < kMinBudgetBytes) {
            throw ANNEXCEPTION(
                "PairDistanceCache: a budget of {} bytes is below one bucket of {} bytes",
                budget_bytes,
                kWays * kBytesPerSlot
            );
        }
        return std::make_shared<PairDistanceCache>(
            slots_for_documents(num_documents, budget_bytes)
        );
    }

    size_t size() const { return num_buckets_ * kWays; }
    size_t memory_bytes() const { return num_buckets_ * sizeof(Bucket); }

    /// Lookups and hits that `CountedPairCache` handles have reported so far.
    struct Usage {
        uint64_t lookups = 0;
        uint64_t hits = 0;
    };
    Usage usage() const {
        return {
            usage_.lookups.load(std::memory_order_relaxed),
            usage_.hits.load(std::memory_order_relaxed)};
    }
    void add_usage(Usage usage) {
        usage_.lookups.fetch_add(usage.lookups, std::memory_order_relaxed);
        usage_.hits.fetch_add(usage.hits, std::memory_order_relaxed);
    }

    /// The value last inserted for {a, b} in either order, if its bucket still holds it.
    /// A hit marks its slot as used, which protects it from the next replacement.
    std::optional<float> find(const void* a, const void* b) {
        auto [lo, hi] = ordered(a, b);
        if (lo == 0) {
            return std::nullopt;
        }
        Bucket& bucket = locate(lo, hi).bucket;
        for (size_t way = 0; way < kWays; ++way) {
            if (bucket.lo[way].load(std::memory_order_relaxed) == lo &&
                bucket.hi[way].load(std::memory_order_relaxed) == hi) {
                return read(bucket, way, lo, hi);
            }
        }
        return std::nullopt;
    }

    /// Never waits: an insert whose chosen slot another thread claims first is dropped.
    /// Takes an empty slot first, then one not used since the last sweep.
    void insert(const void* a, const void* b, float value) {
        auto [lo, hi] = ordered(a, b);
        if (lo == 0) {
            return;
        }
        auto [bucket, start] = locate(lo, hi);
        std::array<uint64_t, kWays> states;
        for (size_t way = 0; way < kWays; ++way) {
            states[way] = bucket.state[way].load(std::memory_order_relaxed);
            // A racing miss on the same pair stored it already; a second copy would
            // evict another pair for nothing.
            if (!writing(states[way]) &&
                bucket.lo[way].load(std::memory_order_relaxed) == lo &&
                bucket.hi[way].load(std::memory_order_relaxed) == hi) {
                return;
            }
        }
        size_t way = victim(bucket, states, start);
        if (way == kWays) {
            return;
        }
        uint64_t state = states[way];
        if (!bucket.state[way].compare_exchange_strong(
                state, state + kSeqStep, std::memory_order_relaxed
            )) {
            return;
        }
        std::atomic_thread_fence(std::memory_order_release);
        bucket.lo[way].store(lo, std::memory_order_relaxed);
        bucket.hi[way].store(hi, std::memory_order_relaxed);
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        uint64_t seq = (state >> kSeqShift) + 2;
        bucket.state[way].store((seq << kSeqShift) | bits, std::memory_order_release);
    }

  private:
    // h = A + B x + C x^2 + D y, x = log2 slots per doc, y = log10 documents: least squares
    // on the seven points in tests/svs/core/distances/gem.cpp, worst error 0.050.
    static constexpr double kFitA = -0.414915;
    static constexpr double kFitB = 0.199383;
    static constexpr double kFitC = -0.008497;
    static constexpr double kFitD = -0.009999;
    // The fit falls past its peak (about 3,400 slots per doc), where no data point lies.
    static constexpr double kFitPeakLog2 = -kFitB / (2.0 * kFitC);

    // state is (sequence << 33) | (used << 32) | value bits, and an odd sequence marks an
    // insert in progress. All-zero is empty: lo == 0 never matches, so value-init suffices.
    struct alignas(64) Bucket {
        std::array<std::atomic<uint64_t>, kWays> state;
        std::array<std::atomic<uintptr_t>, kWays> lo;
        std::array<std::atomic<uintptr_t>, kWays> hi;
    };
    static_assert(
        sizeof(Bucket) == kWays * kBytesPerSlot,
        "slots_for_documents' budget arithmetic assumes kBytesPerSlot per slot"
    );
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    static constexpr int kSeqShift = 33;
    static constexpr uint64_t kSeqStep = uint64_t{1} << kSeqShift;
    static constexpr uint64_t kUsed = uint64_t{1} << 32;

    struct Location {
        Bucket& bucket;
        size_t start;
    };

    static bool writing(uint64_t state) { return ((state >> kSeqShift) & 1) != 0; }
    static bool empty(uint64_t state) { return (state >> kSeqShift) == 0; }

    static std::pair<uintptr_t, uintptr_t> ordered(const void* a, const void* b) {
        auto ua = reinterpret_cast<uintptr_t>(a);
        auto ub = reinterpret_cast<uintptr_t>(b);
        return ua < ub ? std::pair{ua, ub} : std::pair{ub, ua};
    }

    // `start` varies per pair where replacement begins its scan; a fixed start would make
    // every sweep evict way 0 and keep the other ways' old pairs forever.
    Location locate(uintptr_t lo, uintptr_t hi) {
        uint64_t h = (static_cast<uint64_t>(lo) ^
                      (static_cast<uint64_t>(hi) * 0x9E3779B97F4A7C15ULL)) *
                     0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
        return {buckets_[h % num_buckets_], static_cast<size_t>(h >> 61)};
    }

    static std::optional<float>
    read(Bucket& bucket, size_t way, uintptr_t lo, uintptr_t hi) {
        std::atomic<uint64_t>& state = bucket.state[way];
        uint64_t before = state.load(std::memory_order_acquire);
        if (writing(before)) {
            return std::nullopt;
        }
        uintptr_t stored_lo = bucket.lo[way].load(std::memory_order_relaxed);
        uintptr_t stored_hi = bucket.hi[way].load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        // Seqlock: equal sequence and value bits (used bit aside) mean no insert overlapped
        // the key loads; a false match needs 2^30 inserts here meanwhile.
        if (((state.load(std::memory_order_relaxed) ^ before) & ~kUsed) != 0 ||
            stored_lo != lo || stored_hi != hi) {
            return std::nullopt;
        }
        if ((before & kUsed) == 0) {
            state.fetch_or(kUsed, std::memory_order_relaxed);
        }
        auto bits = static_cast<uint32_t>(before);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    // Way to overwrite, or kWays if every slot is mid-insert. `states` must hold the
    // slots' current states and is refreshed when a sweep clears the used bits.
    static size_t
    victim(Bucket& bucket, std::array<uint64_t, kWays>& states, size_t start) {
        size_t unused = kWays;
        for (size_t i = 0; i < kWays; ++i) {
            size_t way = (start + i) % kWays;
            if (writing(states[way])) {
                continue;
            }
            if (empty(states[way])) {
                return way;
            }
            if (unused == kWays && (states[way] & kUsed) == 0) {
                unused = way;
            }
        }
        if (unused != kWays) {
            return unused;
        }
        for (size_t way = 0; way < kWays; ++way) {
            states[way] =
                bucket.state[way].fetch_and(~kUsed, std::memory_order_relaxed) & ~kUsed;
        }
        for (size_t i = 0; i < kWays; ++i) {
            size_t way = (start + i) % kWays;
            if (!writing(states[way])) {
                return way;
            }
        }
        return kWays;
    }

    // Own cache line: every lookup reads num_buckets_ and buckets_, and a shared line
    // would bounce on each handle's add_usage.
    struct alignas(64) UsageTotals {
        std::atomic<uint64_t> lookups{0};
        std::atomic<uint64_t> hits{0};
    };

    size_t num_buckets_;
    std::unique_ptr<Bucket[]> buckets_;
    UsageTotals usage_;
};

/// Copyable handle to a shared `PairDistanceCache` that counts its own lookups and hits
/// and adds them to the cache's `usage()` every `kFlushLookups` lookups and when destroyed
/// or reassigned. A copy starts at zero, so per-thread copies rarely touch a shared line.
class CountedPairCache {
  public:
    /// Lookups between two flushes, so `usage()` lags a thread by at most this many.
    static constexpr uint64_t kFlushLookups = uint64_t{1} << 16;

    explicit CountedPairCache(std::shared_ptr<PairDistanceCache> cache)
        : cache_{std::move(cache)} {}

    CountedPairCache(const CountedPairCache& other)
        : cache_{other.cache_} {}
    CountedPairCache(CountedPairCache&& other) noexcept
        : cache_{std::move(other.cache_)}
        , lookups_{other.take(other.lookups_)}
        , hits_{other.take(other.hits_)} {}
    CountedPairCache& operator=(const CountedPairCache& other) {
        if (this != &other) {
            flush();
            cache_ = other.cache_;
        }
        return *this;
    }
    CountedPairCache& operator=(CountedPairCache&& other) noexcept {
        if (this != &other) {
            flush();
            cache_ = std::move(other.cache_);
            lookups_.store(take(other.lookups_), std::memory_order_relaxed);
            hits_.store(take(other.hits_), std::memory_order_relaxed);
        }
        return *this;
    }
    ~CountedPairCache() { flush(); }

    const std::shared_ptr<PairDistanceCache>& cache() const { return cache_; }

    std::optional<float> find(const void* a, const void* b) const {
        auto hit = cache_->find(a, b);
        if (hit) {
            bump(hits_);
        }
        if (bump(lookups_) == kFlushLookups) {
            flush();
        }
        return hit;
    }

    void insert(const void* a, const void* b, float value) const {
        cache_->insert(a, b, value);
    }

  private:
    // Load and store rather than fetch_add: a copy serves one thread, so it needs no
    // locked instruction; a copy shared across threads would only undercount.
    static uint64_t bump(std::atomic<uint64_t>& count) {
        uint64_t bumped = count.load(std::memory_order_relaxed) + 1;
        count.store(bumped, std::memory_order_relaxed);
        return bumped;
    }
    static uint64_t take(std::atomic<uint64_t>& count) {
        return count.exchange(0, std::memory_order_relaxed);
    }

    void flush() const {
        uint64_t lookups = take(lookups_);
        uint64_t hits = take(hits_);
        if (cache_ && lookups != 0) {
            cache_->add_usage({lookups, hits});
        }
    }

    std::shared_ptr<PairDistanceCache> cache_;
    mutable std::atomic<uint64_t> lookups_{0};
    mutable std::atomic<uint64_t> hits_{0};
};

/// `QEmd` behind a `PairDistanceCache`, for one static graph build. Keys on each
/// document's token address, so every argument must be a view into one dataset that is
/// neither changed nor freed while this object or a copy of it is in use. Returns
/// `QEmd::compute` of the address-ordered pair, whether or not it hits. Its lookups and
/// hits reach the cache's `usage()` in batches, and in full once every copy is destroyed.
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
        qemd_count_entry();
        // An empty document's data() is the next document's address, so it never keys.
        if (a.cardinality() == 0 || b.cardinality() == 0) {
            return inner_.solve(a, b);
        }
        const void* pa = a.data();
        const void* pb = b.data();
#ifdef SVS_GEM_QEMD_COUNT
        gem_detail::qemd_counters.pair_cache_lookups.fetch_add(
            1, std::memory_order_relaxed
        );
#endif
        if (auto hit = cache_.find(pa, pb)) {
#ifdef SVS_GEM_QEMD_COUNT
            gem_detail::qemd_counters.pair_cache_hits.fetch_add(
                1, std::memory_order_relaxed
            );
#endif
            qemd_count_cache_hit();
            return *hit;
        }
        // The solve is not bit-symmetric, so a miss solves in address order: a later hit
        // for the swapped pair then returns exactly what its own miss would have.
        float value =
            std::less<const void*>{}(pb, pa) ? inner_.solve(b, a) : inner_.solve(a, b);
        cache_.insert(pa, pb, value);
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
    CountedPairCache cache_;
};

inline constexpr bool operator==(const PairCachedQEmd&, const PairCachedQEmd&) {
    return true;
}

} // namespace svs::distance
