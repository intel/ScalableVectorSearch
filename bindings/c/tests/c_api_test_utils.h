// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

// C API
#include "svs/c/svs_c.h"

// Catch2
#include "catch2/catch_test_macros.hpp"

// Standard library
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// RAII wrapper that creates a unique temporary directory on construction
/// and removes it (recursively) on destruction.
class TempDir {
  public:
    TempDir() {
        auto tmp = std::filesystem::temp_directory_path();
        // Create a unique directory using a template-style approach
        std::string tmpl = (tmp / "svs_test_XXXXXX").string();
        if (::mkdtemp(tmpl.data()) == nullptr) {
            throw std::runtime_error("Failed to create temporary directory");
        }
        path_ = tmpl;
    }

    ~TempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }

    // Non-copyable
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    // Movable
    TempDir(TempDir&& other) noexcept
        : path_(std::move(other.path_)) {
        other.path_.clear();
    }
    TempDir& operator=(TempDir&& other) noexcept {
        if (this != &other) {
            if (!path_.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(path_, ec);
            }
            path_ = std::move(other.path_);
            other.path_.clear();
        }
        return *this;
    }

    const std::filesystem::path& path() const { return path_; }
    std::string string() const { return path_.string(); }

    operator const std::filesystem::path&() const { return path_; }

  private:
    std::filesystem::path path_;
};

// Helper function to generate test data
inline void
generate_test_data(std::vector<float>& data, size_t num_vectors, size_t dimension) {
    data.resize(num_vectors * dimension);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>((i * 7) % 100) / 100.0f;
    }
}

// Read an index's prefetch settings as {lookahead, step}.
inline std::pair<size_t, size_t> get_prefetch(svs_index_h index, svs_error_h error) {
    svs_search_params_h params = svs_index_get_search_params(index, error);
    CATCH_REQUIRE(params != nullptr);
    std::pair<size_t, size_t> result{};
    CATCH_REQUIRE(svs_search_params_get_prefetch_lookahead(params, &result.first, error));
    CATCH_REQUIRE(svs_search_params_get_prefetch_step(params, &result.second, error));
    CATCH_REQUIRE(svs_error_ok(error));
    svs_search_params_free(params);
    return result;
}

// generate_test_data() repeats the same few vectors; these are all distinct.
inline void generate_random_test_data(
    std::vector<float>& data, size_t num_vectors, size_t dimension, unsigned seed
) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    data.resize(num_vectors * dimension);
    for (auto& x : data) {
        x = dist(rng);
    }
}

// In-memory sink/source backing the stream interface tests, capped at `max_read` per call
// so tests can force short reads.
struct MemoryStream {
    std::vector<char> bytes;
    size_t pos = 0;
    size_t max_read = std::numeric_limits<size_t>::max();
};

inline size_t memory_stream_read(void* self, void* buf, size_t n, svs_error_h /*out_err*/) {
    auto* stream = static_cast<MemoryStream*>(self);
    size_t remaining = stream->bytes.size() - stream->pos;
    size_t to_copy = std::min({n, remaining, stream->max_read});
    std::memcpy(buf, stream->bytes.data() + stream->pos, to_copy);
    stream->pos += to_copy;
    return to_copy;
}

inline bool
memory_stream_write(void* self, const void* buf, size_t n, svs_error_h /*out_err*/) {
    auto* stream = static_cast<MemoryStream*>(self);
    const auto* src = static_cast<const char*>(buf);
    stream->bytes.insert(stream->bytes.end(), src, src + n);
    return true;
}

// Cancel interface state: counts its polls and returns true from poll number
// `cancel_after` + 1.
struct CancelState {
    std::atomic<size_t> calls{0};
    size_t cancel_after = static_cast<size_t>(-1);
};

inline bool cancel_after_polls(void* self) {
    auto* state = static_cast<CancelState*>(self);
    return state->calls.fetch_add(1) >= state->cancel_after;
}

// Sequential threadpool for testing
inline size_t sequential_tp_size(void* /*self*/) { return 1; }

inline bool sequential_tp_parallel_for(
    void* /*self*/,
    void (*func)(void*, size_t),
    void* svs_param,
    size_t n,
    svs_error_h /*out_err*/
) {
    for (size_t i = 0; i < n; ++i) {
        func(svs_param, i);
    }
    return true;
}

// Helper to calculate Euclidean distance
inline float euclidean_distance(const float* a, const float* b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

// Helper to calculate Inner Product distance
inline float inner_product_distance(const float* a, const float* b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Helper to calculate Cosine distance
inline float cosine_distance(const float* a, const float* b, size_t dim) {
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 1.0f; // Define cosine distance as 1 if either vector is zero
    }
    return dot_product / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

/// Check that a compressed-storage constructor behaved as this build should.
///
/// Previously this accepted SVS_ERROR_NOT_IMPLEMENTED unconditionally, which made
/// every LVQ/LeanVec assertion pass vacuously in a public build - the tests could
/// not distinguish "compression works" from "compression is absent". The expected
/// outcome depends on how the library was configured:
///
///   * compression compiled in  -> success, or SVS_ERROR_UNSUPPORTED_HW when the
///     host CPU lacks the required ISA. NOT_IMPLEMENTED is a failure here.
///   * compression compiled out -> exactly SVS_ERROR_NOT_IMPLEMENTED. Silently
///     succeeding would mean the build flag did not take effect.
inline bool check_storage_support(svs_storage_h storage, svs_error_h error) {
#ifdef SVS_TEST_EXPECT_LVQ_LEANVEC
    if (storage != nullptr) {
        return svs_error_ok(error) == true;
    }
    // Accept only a genuine hardware limitation, never a missing implementation.
    return svs_error_get_code(error) == SVS_ERROR_UNSUPPORTED_HW;
#else
    if (storage != nullptr) {
        svs_storage_kind_t kind;
        if (!svs_storage_get_kind(storage, &kind, NULL)) {
            return false; // Failed to get storage kind, treat as unsupported
        }
        switch (kind) {
            case SVS_STORAGE_KIND_LEANVEC:
            case SVS_STORAGE_KIND_LVQ:
                return false; // compression should not be available in a public build
            default:
                return svs_error_ok(error) == true; // Other storage kinds are fine
        }
    }
    return svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED;
#endif
}

/// True when compressed storage is expected to be usable on this host, so callers
/// can skip the build/search portion of a test that cannot run.
inline bool storage_usable(svs_storage_h storage) { return storage != nullptr; }

/// Same build-configuration contract as check_storage_support(), for the LeanVec
/// training-data constructor.
inline bool
check_training_data_support(svs_leanvec_training_data_h training_data, svs_error_h error) {
#ifdef SVS_TEST_EXPECT_LVQ_LEANVEC
    if (training_data != nullptr) {
        return svs_error_ok(error) == true;
    }
    return svs_error_get_code(error) == SVS_ERROR_UNSUPPORTED_HW;
#else
    if (training_data != nullptr) {
        return false; // LeanVec should not be available in a public build
    }
    return svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED;
#endif
}

/// True when LeanVec training data is expected to be usable on this host.
inline bool training_data_usable(svs_leanvec_training_data_h training_data) {
    return training_data != nullptr;
}

/// Memory-accounting state for a custom allocator used in tests. A single instance is
/// passed as the `self` pointer of a svs_allocator_interface; because every rebound or
/// cloned copy of the underlying allocator shares that pointer, one TrackingAllocator
/// accounts for every allocation funneled through the interface. The counters are atomic
/// because index builds allocate concurrently from multiple worker threads.
struct TrackingAllocator {
    std::atomic<size_t> live_bytes{0};    ///< Currently held bytes (allocated - freed).
    std::atomic<size_t> total_bytes{0};   ///< Cumulative bytes ever requested.
    std::atomic<size_t> peak_bytes{0};    ///< Maximum simultaneously live bytes.
    std::atomic<size_t> alloc_count{0};   ///< Number of allocate() calls.
    std::atomic<size_t> dealloc_count{0}; ///< Number of deallocate() calls.
};

/// svs_allocator_interface_ops::allocate implementation backed by a TrackingAllocator.
inline void* tracking_allocator_allocate(
    void* self, size_t size, size_t alignment, svs_error_h out_err
) {
    auto* tracker = static_cast<TrackingAllocator*>(self);
    // std::aligned_alloc requires a power-of-two alignment that is at least
    // alignof(std::max_align_t) and a size that is a multiple of that alignment.
    size_t align =
        alignment < alignof(std::max_align_t) ? alignof(std::max_align_t) : alignment;
    size_t rounded = ((size + align - 1) / align) * align;
    void* ptr = std::aligned_alloc(align, rounded);
    if (ptr == nullptr) {
        svs_error_set(
            out_err, SVS_ERROR_OUT_OF_MEMORY, "TrackingAllocator: allocation failed"
        );
        return nullptr;
    }
    tracker->total_bytes.fetch_add(size, std::memory_order_relaxed);
    size_t live = tracker->live_bytes.fetch_add(size, std::memory_order_relaxed) + size;
    // Best-effort peak update (racy under contention but only used for diagnostics).
    size_t peak = tracker->peak_bytes.load(std::memory_order_relaxed);
    while (live > peak &&
           !tracker->peak_bytes.compare_exchange_weak(peak, live, std::memory_order_relaxed)
    ) {}
    tracker->alloc_count.fetch_add(1, std::memory_order_relaxed);
    return ptr;
}

/// svs_allocator_interface_ops::deallocate implementation backed by a TrackingAllocator.
inline void tracking_allocator_deallocate(
    void* self, void* ptr, size_t size, size_t /*alignment*/
) {
    auto* tracker = static_cast<TrackingAllocator*>(self);
    tracker->live_bytes.fetch_sub(size, std::memory_order_relaxed);
    tracker->dealloc_count.fetch_add(1, std::memory_order_relaxed);
    std::free(ptr);
}

/// svs_allocator_interface_ops::allocate implementation that always fails: it reports an
/// out-of-memory error and returns nullptr. Used to verify that an allocator failure
/// aborts the build with SVS_ERROR_OUT_OF_MEMORY.
inline void* failing_allocator_allocate(
    void* /*self*/, size_t /*size*/, size_t /*alignment*/, svs_error_h out_err
) {
    svs_error_set(out_err, SVS_ERROR_OUT_OF_MEMORY, "FailingAllocator: allocation failed");
    return nullptr;
}

/// svs_allocator_interface_ops::deallocate no-op paired with failing_allocator_allocate.
inline void failing_allocator_deallocate(
    void* /*self*/, void* /*ptr*/, size_t /*size*/, size_t /*alignment*/
) {}

// If OMP is not implemented, success will be false and the error code will be
// SVS_ERROR_NOT_IMPLEMENTED. Otherwise, success should be true and the error should
// be OK.
inline bool check_openmp_support(bool success, svs_error_h error) {
#ifdef SVS_TEST_EXPECT_OPENMP
    return success && svs_error_ok(error);
#else
    return !success && svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED;
#endif
}
