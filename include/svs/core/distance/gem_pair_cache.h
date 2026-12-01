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

// Direct-mapped exact-value cache for qEMD pairs repeated across robust-prune calls
// within one static build (candidate 7, notes/research/2026-12-01-vectorizable-transport-
// solver.md). Keyed on the two docs' (min, max) id-array pointers, which stay stable only
// because a static build never reallocates a doc's stored ids.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>

namespace svs::distance {

// One slot packs a 32-bit tag and a 32-bit float into one atomic word so a reader never
// sees a tag from one write paired with a value from another (no lock, no two-step CAS).
class GemPairCache {
  public:
    // 2^24 slots of 8 B each (128 MiB): sized to the measured working set of about 1,000
    // unique pairs per doc over a slice of tens of thousands of docs, see
    // pair-cache-slice-v1.
    static constexpr size_t kLogSlots = 24;
    static constexpr size_t kSlots = size_t{1} << kLogSlots;
    static constexpr uint64_t kMask = kSlots - 1;

    GemPairCache()
        : slots_{std::make_unique<std::atomic<uint64_t>[]>(kSlots)} {
        for (size_t i = 0; i < kSlots; ++i) {
            slots_[i].store(kEmptyTag, std::memory_order_relaxed);
        }
    }

    // Order-free: swapping p and q must hit the same slot, since prune revisits both
    // (p*, x) and (x, p*) across different reverse-edge passes.
    static uint64_t key(const void* p, const void* q) {
        auto up = reinterpret_cast<uint64_t>(p);
        auto uq = reinterpret_cast<uint64_t>(q);
        uint64_t lo = std::min(up, uq);
        uint64_t hi = std::max(up, uq);
        // FNV-1a over the two 8 B pointers; only the low kLogSlots bits index the table,
        // so the hash's top bits double as a collision tag that catches aliasing misses.
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](uint64_t v) {
            for (int i = 0; i < 8; ++i) {
                h ^= (v >> (8 * i)) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        };
        mix(lo);
        mix(hi);
        return h;
    }

    // Returns true and *out on a tag hit; a miss (including a false negative from a
    // colliding tag) means "solve it", never a wrong cached value.
    bool get(uint64_t full_key, float* out) {
        size_t idx = static_cast<size_t>(full_key & kMask);
        uint32_t tag = tag_of(full_key);
        uint64_t word = slots_[idx].load(std::memory_order_relaxed);
        lookups_.fetch_add(1, std::memory_order_relaxed);
        if (static_cast<uint32_t>(word >> 32) != tag) {
            return false;
        }
        uint32_t bits = static_cast<uint32_t>(word & 0xFFFFFFFFULL);
        std::memcpy(out, &bits, sizeof(bits));
        hits_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Measurement only (brief 7): lookups and hits since construction.
    uint64_t lookups() const { return lookups_.load(std::memory_order_relaxed); }
    uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }

    // A racing writer for the same slot simply overwrites; the next reader sees one
    // consistent (tag, value) pair or the other, never a mix, because both halves ride
    // in the one atomic word's single store.
    void put(uint64_t full_key, float value) {
        size_t idx = static_cast<size_t>(full_key & kMask);
        uint32_t tag = tag_of(full_key);
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        uint64_t word = (static_cast<uint64_t>(tag) << 32) | bits;
        slots_[idx].store(word, std::memory_order_relaxed);
    }

  private:
    static constexpr uint64_t kEmptyTag = 0xFFFFFFFF00000000ULL;

    static uint32_t tag_of(uint64_t full_key) {
        uint32_t tag = static_cast<uint32_t>(full_key >> kLogSlots);
        // Tag 0xFFFFFFFF would collide with the empty sentinel on a legitimate key; fold
        // it to 0 rather than special-casing the lookup path.
        return tag == 0xFFFFFFFFU ? 0U : tag;
    }

    std::unique_ptr<std::atomic<uint64_t>[]> slots_;
    std::atomic<uint64_t> lookups_{0};
    std::atomic<uint64_t> hits_{0};
};

} // namespace svs::distance
