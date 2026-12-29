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

// Include once in a dedicated test executable. The allocation operators replace
// process-wide symbols, even though the failure countdown is local to each thread.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

// An add allocates far fewer times. Reaching this means the sweep never ends.
constexpr size_t kMaxAllocations = 100'000;

// Trivial thread-locals need no dynamic initialization, so `operator new` can use them.
thread_local size_t allocations_until_failure = 0;
thread_local bool allocation_failed = false;
thread_local bool repeat_failure = false;

// Small blocks are filled with 0xFF, so a row that is read before it is written holds
// out-of-range IDs, not zeros. Large blocks are left alone to stay cheap.
constexpr size_t kPatternBytes = size_t{1} << 16;

void* counted_allocate(size_t size, size_t alignment) {
    if (allocations_until_failure != 0 && --allocations_until_failure == 0) {
        allocation_failed = true;
        if (repeat_failure) {
            allocations_until_failure = 1;
        }
        throw std::bad_alloc();
    }
    const size_t bytes = std::max<size_t>(size, 1);
    void* ptr = nullptr;
    if (alignment <= alignof(std::max_align_t)) {
        ptr = std::malloc(bytes);
    } else if (posix_memalign(&ptr, alignment, bytes) != 0) {
        ptr = nullptr;
    }
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    if (bytes <= kPatternBytes) {
        std::memset(ptr, 0xFF, bytes);
    }
    return ptr;
}

// Fail the n-th heap allocation on this thread, optionally also failing every
// later allocation until the guard is destroyed.
class FailNthAllocation {
  public:
    enum class Mode { Once, Persistent };

    explicit FailNthAllocation(size_t n, Mode mode = Mode::Once) {
        allocation_failed = false;
        repeat_failure = mode == Mode::Persistent;
        allocations_until_failure = n;
    }
    FailNthAllocation(const FailNthAllocation&) = delete;
    FailNthAllocation& operator=(const FailNthAllocation&) = delete;
    ~FailNthAllocation() { allocations_until_failure = 0; }

    bool failed() const { return allocation_failed; }
    size_t remaining() const { return allocations_until_failure; }
};

} // namespace

void* operator new(std::size_t size) {
    return counted_allocate(size, alignof(std::max_align_t));
}
// Some runtimes bypass the throwing overload for new (std::nothrow).
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return counted_allocate(size, alignof(std::max_align_t));
    } catch (const std::bad_alloc&) { return nullptr; }
}
void* operator new[](std::size_t size) {
    return counted_allocate(size, alignof(std::max_align_t));
}
void* operator new(std::size_t size, std::align_val_t alignment) {
    return counted_allocate(size, static_cast<size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return counted_allocate(size, static_cast<size_t>(alignment));
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}
