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

// Helpers for searching with an ID filter.

// svs
#include "svs/lib/misc.h"

// stl
#include <atomic>
#include <concepts>
#include <cstddef>
#include <utility>

namespace svs {

/// @brief Tracks the share of IDs an ID filter passes during a search, to end a search
/// whose filter passes fewer IDs than expected.
///
/// Search with ``filter()`` in place of the wrapped filter and with ``cancel()`` as the
/// cancel predicate. Both may be called from any number of threads and stay valid for the
/// lifetime of this object, which cannot be copied or moved.
///
/// The counts are shared by everything searching with ``filter()``, and an ID checked
/// more than once counts each time.
///
/// @tparam Filter The wrapped filter: ``bool(size_t id)``, callable from several threads
///     at once.
/// @tparam Cancel The caller's own cancel predicate: ``bool()``, callable from several
///     threads at once.
template <typename Filter, typename Cancel = lib::ReturnsFalseType>
    requires std::predicate<const Filter&, size_t> && std::predicate<const Cancel&>
class HitRateFilter {
  public:
    /// @param filter The filter to wrap. It must outlive this object.
    /// @param min_rate The lowest acceptable share of checked IDs passing ``filter``, in
    ///     ``[0, 1]``. With zero, the rate never stops the search.
    /// @param min_calls The number of checks to see before judging the rate.
    /// @param cancel A predicate that stops the search as well, checked before the rate.
    HitRateFilter(
        const Filter& filter, float min_rate, size_t min_calls, Cancel cancel = Cancel{}
    )
        : filter_{filter}
        , cancel_{std::move(cancel)}
        , min_rate_{min_rate}
        , min_calls_{min_calls} {}

    /// @brief The filter to search with: the wrapped filter, counting each check and
    /// whether it passed.
    auto filter() const {
        return [this](size_t id) {
            calls_.fetch_add(1, std::memory_order_relaxed);
            const bool hit = filter_(id);
            if (hit) {
                hits_.fetch_add(1, std::memory_order_relaxed);
            }
            return hit;
        };
    }

    /// @brief The predicate to cancel the search with: holds while ``cancel`` holds, or
    /// once ``min_calls`` checks were made and less than ``min_rate`` of them passed.
    auto cancel() const {
        return [this]() {
            if (cancel_()) {
                return true;
            }
            // Read the calls first: a thread paused between the loads then sees too high
            // a rate; the other order gives too low a rate and stops the search falsely.
            const auto calls = calls_.load(std::memory_order_relaxed);
            const auto hits = hits_.load(std::memory_order_relaxed);
            if (calls >= min_calls_ &&
                static_cast<float>(hits) / static_cast<float>(calls) < min_rate_) {
                stopped_by_rate_.store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        };
    }

    /// @brief Whether ``cancel()`` held because of the rate, not the caller's ``cancel``.
    bool stopped_by_hit_rate() const {
        return stopped_by_rate_.load(std::memory_order_relaxed);
    }

  private:
    const Filter& filter_;
    Cancel cancel_;
    float min_rate_;
    size_t min_calls_;
    mutable std::atomic<size_t> calls_{0};
    mutable std::atomic<size_t> hits_{0};
    mutable std::atomic<bool> stopped_by_rate_{false};
};

} // namespace svs
