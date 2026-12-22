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

// stl
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace svs::distance {

/// Where a qEMD distance request comes from during a graph build: candidate evaluation in
/// greedy search, a pair in robust prune, or any other call.
enum class QemdPhase : uint8_t { search = 0, prune = 1, other = 2 };
inline constexpr size_t kQemdPhases = 3;

/// What happened to the qEMD requests of one phase. Every request is skipped by the lower
/// bound, answered by the pair cache, or solved, so `identity_holds()` is true unless a
/// request path is not counted.
struct QemdPhaseAccount {
    uint64_t requests = 0;
    uint64_t skipped_bound = 0;
    uint64_t cache_hits = 0;
    uint64_t solved = 0;

    bool identity_holds() const { return requests == skipped_bound + cache_hits + solved; }

    QemdPhaseAccount& operator+=(const QemdPhaseAccount& other) {
        requests += other.requests;
        skipped_bound += other.skipped_bound;
        cache_hits += other.cache_hits;
        solved += other.solved;
        return *this;
    }
    QemdPhaseAccount& operator-=(const QemdPhaseAccount& other) {
        requests -= other.requests;
        skipped_bound -= other.skipped_bound;
        cache_hits -= other.cache_hits;
        solved -= other.solved;
        return *this;
    }
};

/// One `QemdPhaseAccount` per `QemdPhase`.
struct QemdAccount {
    std::array<QemdPhaseAccount, kQemdPhases> phases{};

    QemdPhaseAccount& operator[](QemdPhase phase) {
        return phases[static_cast<size_t>(phase)];
    }
    const QemdPhaseAccount& operator[](QemdPhase phase) const {
        return phases[static_cast<size_t>(phase)];
    }

    bool identity_holds() const {
        return std::all_of(phases.begin(), phases.end(), [](const auto& p) {
            return p.identity_holds();
        });
    }

    QemdAccount& operator+=(const QemdAccount& other) {
        for (size_t i = 0; i < kQemdPhases; ++i) {
            phases[i] += other.phases[i];
        }
        return *this;
    }

    friend QemdAccount operator-(QemdAccount lhs, const QemdAccount& rhs) {
        for (size_t i = 0; i < kQemdPhases; ++i) {
            lhs.phases[i] -= rhs.phases[i];
        }
        return lhs;
    }
};

namespace qemd_account_detail {

enum Field : size_t { kRequests = 0, kSkippedBound, kCacheHits, kSolved, kFields };

class ThreadAccount;

// Every thread's counts: live threads by pointer, exited ones folded into `retired`.
struct Registry {
    std::mutex mutex;
    std::vector<const ThreadAccount*> live;
    QemdAccount retired;
};
// Function-local so that it is constructed before, and destroyed after, the first
// ThreadAccount that registers with it, including the main thread's.
inline Registry& registry() {
    static Registry instance;
    return instance;
}

// Only the owning thread writes, so a relaxed load and store (no locked instruction) is
// enough; the atomics make the totals reader's concurrent loads well defined.
class ThreadAccount {
  public:
    ThreadAccount() {
        auto& reg = registry();
        std::lock_guard lock{reg.mutex};
        reg.live.push_back(this);
    }
    ThreadAccount(const ThreadAccount&) = delete;
    ThreadAccount& operator=(const ThreadAccount&) = delete;
    ~ThreadAccount() {
        auto& reg = registry();
        std::lock_guard lock{reg.mutex};
        reg.retired += snapshot();
        reg.live.erase(std::find(reg.live.begin(), reg.live.end(), this));
    }

    void bump(Field field) { bump(phase, field); }
    void bump(QemdPhase p, Field field) {
        auto& count = counts_[static_cast<size_t>(p)][field];
        count.store(count.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }

    QemdAccount snapshot() const {
        QemdAccount out;
        for (size_t p = 0; p < kQemdPhases; ++p) {
            out.phases[p] = load(p);
        }
        return out;
    }

    // Plain: read and written by the owning thread only.
    QemdPhase phase = QemdPhase::other;

  private:
    QemdPhaseAccount load(size_t p) const {
        const auto& c = counts_[p];
        return {
            c[kRequests].load(std::memory_order_relaxed),
            c[kSkippedBound].load(std::memory_order_relaxed),
            c[kCacheHits].load(std::memory_order_relaxed),
            c[kSolved].load(std::memory_order_relaxed)};
    }
    std::array<std::array<std::atomic<uint64_t>, kFields>, kQemdPhases> counts_{};
};

inline ThreadAccount& thread_account() {
    thread_local ThreadAccount account;
    return account;
}

} // namespace qemd_account_detail

/// Sum of every thread's qEMD account since the process started. A build's own account is
/// the difference of two readings taken before and after it.
inline QemdAccount qemd_account_total() {
    auto& reg = qemd_account_detail::registry();
    std::lock_guard lock{reg.mutex};
    QemdAccount total = reg.retired;
    for (const auto* account : reg.live) {
        total += account->snapshot();
    }
    return total;
}

/// A request at a call site that applies the lower bound (greedy search, robust prune).
inline void qemd_count_request() {
    qemd_account_detail::thread_account().bump(qemd_account_detail::kRequests);
}
inline void qemd_count_skipped_bound() {
    qemd_account_detail::thread_account().bump(qemd_account_detail::kSkippedBound);
}
inline void qemd_count_cache_hit() {
    qemd_account_detail::thread_account().bump(qemd_account_detail::kCacheHits);
}
inline void qemd_count_solve() {
    qemd_account_detail::thread_account().bump(qemd_account_detail::kSolved);
}
/// Called on entry to an outermost qEMD `compute`: a request there is counted only outside
/// the two call sites, which count their own before applying the bound.
inline void qemd_count_entry() {
    auto& account = qemd_account_detail::thread_account();
    if (account.phase == QemdPhase::other) {
        account.bump(qemd_account_detail::kRequests);
    }
}

/// Attributes this thread's qEMD requests to `phase` until destroyed, then restores the
/// previous phase. `Enabled = false` does nothing, for distances without a lower bound.
template <bool Enabled> class QemdPhaseScope {
  public:
    explicit QemdPhaseScope(QemdPhase phase)
        : account_{qemd_account_detail::thread_account()}
        , previous_{account_.phase} {
        account_.phase = phase;
    }
    QemdPhaseScope(const QemdPhaseScope&) = delete;
    QemdPhaseScope& operator=(const QemdPhaseScope&) = delete;
    ~QemdPhaseScope() { account_.phase = previous_; }

  private:
    qemd_account_detail::ThreadAccount& account_;
    QemdPhase previous_;
};

template <> class QemdPhaseScope<false> {
  public:
    explicit QemdPhaseScope(QemdPhase) {}
};

} // namespace svs::distance
