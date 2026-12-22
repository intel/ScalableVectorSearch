/*
 * Copyright 2025 Intel Corporation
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

#include <svs/runtime/version.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>

#ifdef svs_runtime_EXPORTS
#define SVS_RUNTIME_API __attribute__((visibility("default")))
#define SVS_RUNTIME_API_INTERFACE // reserved for future use
#else
#define SVS_RUNTIME_API
#define SVS_RUNTIME_API_INTERFACE // reserved for future use
#endif

namespace svs {
namespace runtime {
SVS_DECLARE_NAMESPACE_VERSION(0) {
class OptionalBool {
    enum class Value : int8_t { Undef = -1, True = 1, False = 0 };
    Value value_;

  public:
    constexpr OptionalBool()
        : value_(Value::Undef) {}
    constexpr OptionalBool(bool b)
        : value_(b ? Value::True : Value::False) {}

    constexpr bool is_enabled() const { return value_ == Value::True; }
    constexpr bool is_disabled() const { return value_ == Value::False; }
    constexpr bool is_default() const { return value_ == Value::Undef; }

    friend constexpr bool operator==(const OptionalBool& lhs, const OptionalBool& rhs) {
        return lhs.value_ == rhs.value_;
    }
    friend constexpr bool operator!=(const OptionalBool& lhs, const OptionalBool& rhs) {
        return lhs.value_ != rhs.value_;
    }
};

template <typename T> struct Unspecified;
template <> struct Unspecified<size_t> {
    static constexpr size_t value = std::numeric_limits<size_t>::max();
};
template <> struct Unspecified<float> {
    static constexpr float value = std::numeric_limits<float>::infinity();
};
template <> struct Unspecified<int> {
    static constexpr int value = std::numeric_limits<int>::max();
};
template <> struct Unspecified<bool> {
    static constexpr OptionalBool value = {};
};
template <> struct Unspecified<OptionalBool> {
    static constexpr OptionalBool value = {};
};

template <typename T> constexpr auto Unspecify() { return Unspecified<T>::value; }

inline bool is_specified(const OptionalBool& value) { return !value.is_default(); }

template <typename T> bool is_specified(const T& value) {
    return value != Unspecified<T>::value;
}

inline void set_if_specified(bool& target, const OptionalBool& value) {
    if (is_specified(value)) {
        target = value.is_enabled();
    }
}

template <typename T> void set_if_specified(T& target, const T& value) {
    if (is_specified(value)) {
        target = value;
    }
}

enum class MetricType { L2, INNER_PRODUCT };

/// Precision a runtime token store keeps its tokens at. Shared by every binding that owns
/// a token store for MaxSim rerank (`MaxSimReranker`, and `GemIndex` once it adopts this).
/// `Int8` quantizes each token from fp32 with one scale (`data::ScaledInt8VectorSetData`,
/// scored with `distance::MaxSimInt8`); `BF16` rounds to bf16
/// (`distance::MaxSim<BFloat16>`).
enum class TokenPrecision { BF16, Int8 };

enum class StorageKind {
    FP32,
    FP16,
    SQI8,
    LVQ4x0,
    LVQ8x0,
    LVQ4x4,
    LVQ4x8,
    LeanVec4x4,
    LeanVec4x8,
    LeanVec8x8,
    // Primary-only LeanVec variants: only the lossy primary tier is stored, no
    // secondary (reranking) tier. Trades reranking accuracy for ~50% less memory.
    LeanVecLVQ4PrimaryOnly,
    LeanVecLVQ8PrimaryOnly,
    // Built and loaded only through `VamanaIndexPQ`: the generic factories carry no PQ
    // training parameters.
    PQ,
};

/// Element precision of a GEM token store (the kept tokens a GemIndex reranks with, or a
/// GemFlatIndex's primary store): BF16 is the default; INT8 adds one fp32 scale per token.
enum class GemTokenPrecision { BF16, INT8 };

enum class ErrorCode {
    SUCCESS = 0,
    UNKNOWN_ERROR = 1,
    INVALID_ARGUMENT = 2,
    NOT_IMPLEMENTED = 3,
    NOT_INITIALIZED = 4,
    RUNTIME_ERROR = 5
};

struct SVS_RUNTIME_API Status {
    constexpr Status(ErrorCode c = ErrorCode::SUCCESS, const char* msg = nullptr)
        : code(c)
        , message_storage_(nullptr) {
        if (msg != nullptr) {
            store_message(msg);
        }
    }

    Status(const Status& other)
        : code(other.code)
        , message_storage_(nullptr) {
        if (other.message_storage_ != nullptr) {
            store_message(other.message_storage_);
        }
    }

    Status& operator=(const Status& other) {
        if (this != &other) {
            code = other.code;
            if (message_storage_ != nullptr) {
                destroy_message();
            }
            message_storage_ = nullptr;
            if (other.message_storage_ != nullptr) {
                store_message(other.message_storage_);
            }
        }
        return *this;
    }

    Status(Status&& other) noexcept
        : code(other.code)
        , message_storage_(other.message_storage_) {
        other.message_storage_ = nullptr;
    }

    Status& operator=(Status&& other) noexcept {
        if (this != &other) {
            code = other.code;
            if (message_storage_ != nullptr) {
                destroy_message();
            }
            message_storage_ = other.message_storage_;
            other.message_storage_ = nullptr;
        }
        return *this;
    }

    constexpr ~Status() noexcept {
        if (message_storage_ != nullptr) {
            destroy_message();
        }
    }

    ErrorCode code = ErrorCode::SUCCESS;
    const char* message() const { return message_storage_ ? message_storage_ : ""; };
    constexpr bool ok() const { return code == ErrorCode::SUCCESS; }

  private:
    void store_message(const char* msg) noexcept;
    void destroy_message() noexcept;
    char* message_storage_ = nullptr;
};

constexpr Status Status_Ok{};

struct SVS_RUNTIME_API_INTERFACE IDFilter {
    virtual bool is_member(size_t id) const = 0;
    virtual ~IDFilter() = default;

    // Helper method to allow using IDFilter instances as callable objects
    bool operator()(size_t id) const { return this->is_member(id); }
};

/// A caller-owned thread pool the runtime runs its work on instead of spawning threads.
/// Mirrors `svs_threadpool_interface_ops` of the C API.
struct SVS_RUNTIME_API_INTERFACE ThreadPoolInterface {
    /// Number of workers; must be non-zero. The runtime splits work into this many parts.
    virtual size_t size() const = 0;

    /// Calls `fn(i)` exactly once for each `i` in `[0, n)`, blocks until every call has
    /// returned, then rethrows the first exception a call threw. The calls may run in any
    /// order and need not run concurrently.
    virtual void parallel_for(size_t n, const std::function<void(size_t)>& fn) = 0;

    virtual ~ThreadPoolInterface() = default;
};

// Defined when VamanaIndex::search / range_search accept an IDGrouper.
#define SVS_RUNTIME_HAVE_IDGROUPER 1

// Maps an element id to its group id; NO_GROUP means ungrouped. Must be thread-safe.
struct SVS_RUNTIME_API_INTERFACE IDGrouper {
    static constexpr size_t NO_GROUP = std::numeric_limits<size_t>::max();

    virtual size_t get_group(size_t id) const = 0;
    virtual ~IDGrouper() = default;

    // Helper method to allow using IDGrouper instances as callable objects
    size_t operator()(size_t id) const { return this->get_group(id); }
};

struct SearchResultsStorage {
    std::span<size_t> labels;
    std::span<float> distances;
};

struct SVS_RUNTIME_API_INTERFACE ResultsAllocator {
    virtual SearchResultsStorage allocate(std::span<size_t> result_counts) const = 0;
    virtual ~ResultsAllocator() = default;

    // Helper method to allow using ResultsAllocator instances as callable objects
    SearchResultsStorage operator()(std::span<size_t> result_counts) const {
        return this->allocate(result_counts);
    }
};
} // SVS_DECLARE_NAMESPACE_VERSION(0)
} // namespace runtime
} // namespace svs
